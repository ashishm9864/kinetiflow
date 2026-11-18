#!/usr/bin/env python3
"""Randomised, blinded run sheet and dilution plan for the NS1 series.

Protocol: docs/PREREG_NS1_v1.md. Generate the sheets, commit RANDOMISATION.txt
with the pre-registration, and only then start the first session.

    python scripts/make_ns1_runsheet.py --stock-ng-per-ml 1000000 \
        --out-dir data/ns1/runsheet_stage1

    # stage 2 (levels from analyze_ns1_series.py --stage2-only)
    python scripts/make_ns1_runsheet.py --stock-ng-per-ml 1000000 \
        --levels 3 10 30 --reps-per-session 3 --sessions 1 --block-prefix S \
        --exclude-codes-from data/ns1/runsheet_stage1/KEY_operator_only.csv \
        --out-dir data/ns1/runsheet_stage2

Leave out --seed: the script then draws a 128-bit seed that nobody can guess.
A typed seed (a date, a short number) can be found by trying candidates until
the cassette codes on a reader sheet match, which gives away the key.

The seed goes only into SEED_operator_only.json. RANDOMISATION.txt holds the
settings and SHA-256 fingerprints, never the seed. It fingerprints the seed file,
which pins down the key, but not the key itself: the stage-2 key has only
369,600 possible orders, so its fingerprint could be matched by trial.

Who may see what:
  SEED_operator_only.json, KEY_operator_only.csv,
  manifest_template.csv, dilution_plan.*        -> the person preparing samples only
  reader_sheet_<R>.md, human_reads_template.csv -> human readers (codes only)
  RANDOMISATION.txt                             -> everyone; commit it before the first session
  The teammate who marks ROIs works from code-named videos only.
Git ignores *_operator_only.* and manifest_template.csv under data/ns1/.

Reveal, after data collection (pre-registration Section 6):
  1. Commit the data manifest that lists every trace and summary with its SHA-256.
  2. For each stage:
       python scripts/make_ns1_runsheet.py --reveal data/ns1/runsheet_stage1 \
           --data-manifest data/ns1/manifest.csv --dest data/ns1_key/stage1
     This refuses to run unless the data manifest and RANDOMISATION.txt are committed
     and unchanged. It checks the seed file against its fingerprint, regenerates every
     file from the seed and compares them with the originals, and only then copies the
     seed and key to SEED_revealed.json and KEY_revealed.csv in --dest.
  3. Commit --dest. Anyone can then check the reveal:
       python scripts/make_ns1_runsheet.py --verify data/ns1/runsheet_stage1 \
           --revealed data/ns1_key/stage1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import secrets
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

UNIT = "ng/mL NS1"
DEFAULT_LEVELS = (1, 3, 10, 30, 100, 300, 1_000, 3_000, 10_000, 30_000, 50_000)
LETTERS = "ACDEFHJKLMNPRTUVWXY"     # no I, O, Q, S, Z, B, G
DIGITS = "23456789"                 # no 0 or 1
MIN_PIPETTE_UL = 2.0
MIN_TYPED_SEED = 2 ** 64            # smaller typed seeds can be found by trial from the reader sheets
SEED_FILE, KEY_FILE, STAMP_FILE = "SEED_operator_only.json", "KEY_operator_only.csv", "RANDOMISATION.txt"
REVEALED_NAMES = {SEED_FILE: "SEED_revealed.json", KEY_FILE: "KEY_revealed.csv"}


def make_codes(n: int, rng: np.random.Generator, exclude: Sequence[str] = ()) -> list[str]:
    taken, codes = set(exclude), []
    if n > len(LETTERS) ** 2 * len(DIGITS) ** 2 - len(taken):
        raise ValueError("Not enough distinct cassette codes")
    while len(codes) < n:
        code = "".join(rng.choice(list(LETTERS), 2)) + "".join(rng.choice(list(DIGITS), 2))
        if code not in taken:
            taken.add(code)
            codes.append(code)
    return codes


def build_runsheet(seed: int, *, sessions: int = 3, levels: Sequence[float] = DEFAULT_LEVELS,
                   reps_per_session: int = 1, blanks_per_session: int = 3, block_prefix: str = "B",
                   exclude_codes: Sequence[str] = ()) -> pd.DataFrame:
    """Randomised complete blocks: every session contains every level (and its blanks)
    in its own random order. One session = one block."""
    if sessions < 1 or reps_per_session < 1 or blanks_per_session < 0:
        raise ValueError("sessions and reps must be positive; blanks nonnegative")
    if any(level <= 0 for level in levels) or len(set(levels)) != len(levels):
        raise ValueError("levels must be distinct and positive (blanks are added separately)")
    rng = np.random.default_rng(seed)
    rows = []
    for session in range(1, sessions + 1):
        items = [0.0] * blanks_per_session + [float(level) for level in levels for _ in range(reps_per_session)]
        for position, index in enumerate(rng.permutation(len(items)), start=1):
            rows.append({"block": f"{block_prefix}{session}", "order_in_block": position,
                         "known_level": items[index]})
    sheet = pd.DataFrame(rows)
    sheet.insert(2, "cassette_code", make_codes(len(sheet), rng, exclude_codes))
    return sheet


def dilution_plan(chain_levels: Sequence[float], cassettes_per_level: Mapping[float, int], *,
                  stock_ng_per_ml: float, sample_ul: float = 60.0, margin_ul: float = 60.0) -> pd.DataFrame:
    """One fresh serial chain per session, from the highest level down.

    A level is made from the next higher level when that is at least 2x more
    concentrated, otherwise straight from the stock. Volumes are worked out from
    the bottom of the chain up, so every tube holds its cassettes, its transfer
    to the next tube and a margin. Final volumes are rounded up to 10 uL.
    """
    levels = sorted({float(level) for level in chain_levels if level > 0}, reverse=True)
    if not levels:
        raise ValueError("The chain needs at least one positive level")
    if stock_ng_per_ml <= max(levels):
        raise ValueError("The stock must be more concentrated than the top level")
    source: dict[float, float | None] = {}
    previous = None
    for level in levels:
        source[level] = previous if previous is not None and previous / level >= 2.0 else None
        previous = level
    children = {level: [child for child, parent in source.items() if parent == level] for level in levels}
    final: dict[float, float] = {}
    for level in sorted(levels):
        transfer_out = sum(final[child] * child / level for child in children[level])
        need = cassettes_per_level.get(level, 0) * sample_ul + margin_ul + transfer_out
        final[level] = 10.0 * math.ceil(need / 10.0)
    rows = []
    for level in levels:
        parent = source[level]
        parent_conc = stock_ng_per_ml if parent is None else parent
        transfer = final[level] * level / parent_conc
        if transfer < MIN_PIPETTE_UL:
            raise ValueError(f"{level:g} ng/mL needs only {transfer:.2f} uL of its source; make a documented "
                             "working stock first and pass its concentration as --stock-ng-per-ml")
        rows.append({"level_ng_per_ml": level, "source": "stock" if parent is None else f"{parent:g} ng/mL tube",
                     "source_ul": round(transfer, 1), "diluent_ul": round(final[level] - transfer, 1),
                     "final_ul": final[level], "cassettes_this_session": cassettes_per_level.get(level, 0)})
    return pd.DataFrame(rows)


def antigen_per_session_ug(plan: pd.DataFrame, stock_ng_per_ml: float) -> float:
    from_stock = plan.loc[plan.source == "stock", "source_ul"].sum()
    return float(from_stock * stock_ng_per_ml / 1e6)       # uL x ng/mL -> ug (1 uL = 1e-3 mL)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(seed: int, params: Mapping, exclude_codes: Sequence[str] = ()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run sheet and dilution plan from a seed and the settings in `params`."""
    sheet = build_runsheet(seed, sessions=params["sessions"], levels=params["levels"],
                           reps_per_session=params["reps_per_session"],
                           blanks_per_session=params["blanks_per_session"],
                           block_prefix=params["block_prefix"], exclude_codes=exclude_codes)
    per_level = {float(level): params["reps_per_session"] for level in params["levels"]}
    plan = dilution_plan(params["chain_levels"], per_level, stock_ng_per_ml=params["stock_ng_per_ml"],
                         sample_ul=params["sample_ul"])
    return sheet, plan


def write_outputs(sheet: pd.DataFrame, plan: pd.DataFrame, out_dir: Path, *, seed: int, params: Mapping,
                  exclude_codes: Sequence[str] = ()) -> list[Path]:
    """Write every file. The seed goes into SEED_operator_only.json and nowhere else."""
    readers, stock_ng_per_ml = params["readers"], params["stock_ng_per_ml"]
    out_dir.mkdir(parents=True, exist_ok=False)
    written = []
    key = out_dir / KEY_FILE
    sheet.to_csv(key, index=False)
    written.append(key)
    manifest = out_dir / "manifest_template.csv"
    pd.DataFrame({"summary_json": "", "run_id": sheet.cassette_code, "known_level": sheet.known_level,
                  "unit": UNIT, "block": sheet.block}).to_csv(manifest, index=False)
    written.append(manifest)
    reads = out_dir / "human_reads_template.csv"
    pd.DataFrame([{"run_id": code, "reader_id": reader, "read_time_min": minute, "call": ""}
                  for code in sheet.cassette_code for reader in readers for minute in (15, 20)]
                 ).to_csv(reads, index=False)
    written.append(reads)
    for reader in readers:
        path = out_dir / f"reader_sheet_{reader}.md"
        lines = [f"# Reader {reader}: NS1 cassette reads", "",
                 "Read alone. Do not look at other sheets, the phone or the sample tubes.",
                 "Look for at most 10 s at arm's length under the bench light. Write: no line / faint / clear,",
                 "or 'invalid' if there is no control line.", "",
                 "| block | order | cassette | 15:30 read | 19:30 read |", "|---|---:|---|---|---|"]
        lines += [f"| {row.block} | {row.order_in_block} | {row.cassette_code} |  |  |"
                  for row in sheet.itertuples()]
        path.write_text("\n".join(lines) + "\n")
        written.append(path)
    plan_csv, plan_md = out_dir / "dilution_plan.csv", out_dir / "dilution_plan.md"
    plan.to_csv(plan_csv, index=False)
    ug = antigen_per_session_ug(plan, stock_ng_per_ml)
    lines = ["# Dilution plan (one fresh chain per session)", "",
             f"Stock: {stock_ng_per_ml:g} ng/mL. Diluent: PBS + 1% (w/v) BSA from one batch.",
             f"Antigen drawn from the stock per session: {ug:.1f} ug (plus dead volume).",
             "Make tubes in the order shown (top level first). Mix by gentle pipetting, no vortexing.", "",
             "| level (ng/mL) | from | source uL | diluent uL | final uL | cassettes |",
             "|---:|---|---:|---:|---:|---:|"]
    lines += [f"| {row.level_ng_per_ml:g} | {row.source} | {row.source_ul:g} | {row.diluent_ul:g} | "
              f"{row.final_ul:g} | {row.cassettes_this_session} |" for row in plan.itertuples()]
    plan_md.write_text("\n".join(lines) + "\n")
    written += [plan_csv, plan_md]
    seed_file = out_dir / SEED_FILE
    seed_file.write_text(json.dumps({"seed": int(seed), "params": dict(params),
                                     "exclude_codes": list(exclude_codes)}, indent=1, sort_keys=True) + "\n")
    written.append(seed_file)
    # Public record: no seed, and no fingerprint of the key or manifest (see the module docstring).
    public = [path for path in written if path.name not in {KEY_FILE, manifest.name, SEED_FILE}]
    settings = " ".join(f"{k}={v}" for k, v in sorted(params.items())) + f" excluded_codes={len(exclude_codes)}"
    stamp = out_dir / STAMP_FILE
    stamp.write_text("\n".join(
        ["NS1 run sheet: public randomisation record. It holds no seed and no key.",
         f"settings: {settings}", "sha256 of the files that may be committed now:"]
        + [f"  {path.name}  {_sha(path)}" for path in public]
        + ["sha256 of the operator-only seed file (it fixes the key; revealed after data collection):",
           f"  {SEED_FILE}  {_sha(seed_file)}"]) + "\n")
    written.append(stamp)
    return written


# ------------------------------------------------------------ verify and reveal
def read_fingerprints(stamp: Path) -> dict[str, str]:
    return dict(line.split() for line in Path(stamp).read_text().splitlines() if line.startswith("  "))


def verify(runsheet_dir: Path, revealed_dir: Path | None = None) -> list[str]:
    """Problems found when the seed file is checked against RANDOMISATION.txt and every
    file is regenerated from it and compared with the files present. Empty = verified.

    The seed and key come from the operator-only files in `runsheet_dir`, or from the
    revealed copies in `revealed_dir` once they are committed."""
    runsheet_dir = Path(runsheet_dir)
    stamp = runsheet_dir / STAMP_FILE

    def source(name: str) -> Path:
        return Path(revealed_dir) / REVEALED_NAMES[name] if revealed_dir else runsheet_dir / name

    if not stamp.is_file():
        return [f"{stamp} is missing"]
    seed_path = source(SEED_FILE)
    if not seed_path.is_file():
        return [f"{seed_path} is missing"]
    problems = []
    if _sha(seed_path) != read_fingerprints(stamp).get(SEED_FILE):
        problems.append(f"{seed_path.name} does not match the fingerprint in {STAMP_FILE}")
    record = json.loads(seed_path.read_text())
    with tempfile.TemporaryDirectory() as tmp:
        regenerated = Path(tmp) / "regenerated"
        sheet, plan = generate(record["seed"], record["params"], record["exclude_codes"])
        write_outputs(sheet, plan, regenerated, seed=record["seed"], params=record["params"],
                      exclude_codes=record["exclude_codes"])
        for path in sorted(regenerated.iterdir()):
            original = source(path.name) if path.name in REVEALED_NAMES else runsheet_dir / path.name
            if path.name == KEY_FILE and not original.is_file():
                problems.append(f"{original} is missing")
            elif original.is_file() and original.read_bytes() != path.read_bytes():
                problems.append(f"{original.name} differs from the file regenerated from the seed")
    return problems


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)


def _require_committed(path: Path, what: str) -> None:
    path = Path(path).resolve()
    top = _git(path.parent, "rev-parse", "--show-toplevel")
    if top.returncode != 0:
        raise RuntimeError(f"{path} is not inside a git repository")
    repo, relative = Path(top.stdout.strip()), path.relative_to(Path(top.stdout.strip()).resolve())
    if _git(repo, "ls-files", "--error-unmatch", str(relative)).returncode != 0:
        raise RuntimeError(f"commit {what} ({relative}) before revealing the seed and key")
    if _git(repo, "diff", "--quiet", "HEAD", "--", str(relative)).returncode != 0:
        raise RuntimeError(f"{what} ({relative}) has uncommitted changes")


def reveal(runsheet_dir: Path, dest: Path, data_manifest: Path) -> list[Path]:
    """After data collection: copy the verified seed and key to `dest` for committing."""
    runsheet_dir = Path(runsheet_dir)
    _require_committed(data_manifest, "the data manifest")
    _require_committed(runsheet_dir / STAMP_FILE, STAMP_FILE)
    if problems := verify(runsheet_dir):
        raise RuntimeError("verification failed: " + "; ".join(problems))
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    copied = []
    for name, revealed in REVEALED_NAMES.items():
        shutil.copyfile(runsheet_dir / name, dest / revealed)
        copied.append(dest / revealed)
    return copied


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Blinded NS1 run sheet and dilution plan",
                                     epilog="See the module docstring for the reveal procedure.")
    parser.add_argument("--seed", type=int,
                        help="Leave out (recommended) to draw a 128-bit seed; a typed seed must be >= 2**64")
    parser.add_argument("--stock-ng-per-ml", type=float,
                        help="Concentration of the stock you pipette from (e.g. 1 mg/mL = 1000000)")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--sessions", type=int, default=3)
    parser.add_argument("--levels", type=float, nargs="+", default=list(DEFAULT_LEVELS))
    parser.add_argument("--chain-levels", type=float, nargs="+", default=list(DEFAULT_LEVELS),
                        help="Levels prepared in the serial chain (always the full ladder by default)")
    parser.add_argument("--reps-per-session", type=int, default=1)
    parser.add_argument("--blanks-per-session", type=int, default=3)
    parser.add_argument("--block-prefix", default="B")
    parser.add_argument("--readers", nargs="+", default=["R1", "R2", "R3"])
    parser.add_argument("--sample-ul", type=float, default=60.0)
    parser.add_argument("--exclude-codes-from", type=Path, nargs="*", default=[])
    parser.add_argument("--reveal", type=Path, metavar="RUNSHEET_DIR",
                        help="After data collection: verify, then copy the seed and key to --dest")
    parser.add_argument("--data-manifest", type=Path, help="--reveal: the committed data manifest")
    parser.add_argument("--dest", type=Path, help="--reveal: new folder for the revealed seed and key")
    parser.add_argument("--verify", type=Path, metavar="RUNSHEET_DIR",
                        help="Regenerate from the seed and compare with RANDOMISATION.txt and the files")
    parser.add_argument("--revealed", type=Path, metavar="DIR",
                        help="--verify: read the seed and key from this folder of revealed copies")
    args = parser.parse_args(argv)

    if args.verify is not None:
        problems = verify(args.verify, args.revealed)
        print("verified" if not problems else "\n".join(problems))
        return 1 if problems else 0
    if args.reveal is not None:
        if args.data_manifest is None or args.dest is None:
            parser.error("--reveal needs --data-manifest and --dest")
        try:
            copied = reveal(args.reveal, args.dest, args.data_manifest)
        except RuntimeError as exc:
            print(f"Not revealed: {exc}", file=sys.stderr)
            return 1
        for path in copied:
            print(f"revealed {path}")
        print(f"Commit {args.dest} now. Anyone can check it with --verify {args.reveal} --revealed {args.dest}")
        return 0

    if args.stock_ng_per_ml is None or args.out_dir is None:
        parser.error("--stock-ng-per-ml and --out-dir are required")
    if not set(args.levels) <= set(args.chain_levels):
        parser.error("Every cassette level must be part of the dilution chain")
    if args.seed is None:
        seed = secrets.randbits(128)
    elif args.seed < MIN_TYPED_SEED:
        parser.error("--seed is too small to stay secret: leave it out and the script draws one")
    else:
        seed = args.seed
    exclude = [code for path in args.exclude_codes_from for code in pd.read_csv(path).cassette_code]
    params = {"stock_ng_per_ml": args.stock_ng_per_ml, "sessions": args.sessions, "levels": args.levels,
              "chain_levels": args.chain_levels, "reps_per_session": args.reps_per_session,
              "blanks_per_session": args.blanks_per_session, "block_prefix": args.block_prefix,
              "readers": args.readers, "sample_ul": args.sample_ul}
    sheet, plan = generate(seed, params, exclude)
    for path in write_outputs(sheet, plan, args.out_dir, seed=seed, params=params, exclude_codes=exclude):
        print(path)
    print(f"The seed is in {args.out_dir / SEED_FILE} only. Commit {STAMP_FILE} before the first session; "
          "never commit the *_operator_only.* files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Randomised, blinded run sheet and dilution plan for the NS1 series.

Protocol: docs/PREREG_NS1_v1.md. Generate the sheets, commit RANDOMISATION.txt
with the pre-registration, and only then start the first session.

    python scripts/make_ns1_runsheet.py --seed 20261102 --stock-ng-per-ml 1000000 \
        --out-dir data/ns1/runsheet_stage1

    # stage 2 (levels from analyze_ns1_series.py --stage2-only)
    python scripts/make_ns1_runsheet.py --seed 20261115 --stock-ng-per-ml 1000000 \
        --levels 3 10 30 --reps-per-session 3 --sessions 1 --block-prefix S \
        --exclude-codes-from data/ns1/runsheet_stage1/KEY_operator_only.csv \
        --out-dir data/ns1/runsheet_stage2

Who may see what:
  KEY_operator_only.csv, manifest_template.csv, dilution_plan.*  -> the person preparing samples
  reader_sheet_<R>.md, human_reads_template.csv                   -> human readers (codes only)
  The teammate who marks ROIs works from code-named videos only.
"""
from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

UNIT = "ng/mL NS1"
DEFAULT_LEVELS = (1, 3, 10, 30, 100, 300, 1_000, 3_000, 10_000, 30_000, 50_000)
LETTERS = "ACDEFHJKLMNPRTUVWXY"     # no I, O, Q, S, Z, B, G
DIGITS = "23456789"                 # no 0 or 1
MIN_PIPETTE_UL = 2.0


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


def write_outputs(sheet: pd.DataFrame, plan: pd.DataFrame, out_dir: Path, *, seed: int, readers: Sequence[str],
                  stock_ng_per_ml: float, settings: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=False)
    written = []
    key = out_dir / "KEY_operator_only.csv"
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
    stamp = out_dir / "RANDOMISATION.txt"
    stamp.write_text("\n".join([f"seed: {seed}", f"settings: {settings}", "sha256:"]
                               + [f"  {path.name}  {_sha(path)}" for path in written]) + "\n")
    written.append(stamp)
    return written


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Blinded NS1 run sheet and dilution plan")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--stock-ng-per-ml", type=float, required=True,
                        help="Concentration of the stock you pipette from (e.g. 1 mg/mL = 1000000)")
    parser.add_argument("--out-dir", type=Path, required=True)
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
    args = parser.parse_args(argv)
    if not set(args.levels) <= set(args.chain_levels):
        parser.error("Every cassette level must be part of the dilution chain")
    exclude = [code for path in args.exclude_codes_from for code in pd.read_csv(path).cassette_code]
    sheet = build_runsheet(args.seed, sessions=args.sessions, levels=args.levels,
                           reps_per_session=args.reps_per_session, blanks_per_session=args.blanks_per_session,
                           block_prefix=args.block_prefix, exclude_codes=exclude)
    per_level = {float(level): args.reps_per_session for level in args.levels}
    plan = dilution_plan(args.chain_levels, per_level, stock_ng_per_ml=args.stock_ng_per_ml,
                         sample_ul=args.sample_ul)
    settings = " ".join(f"{k}={v}" for k, v in sorted(vars(args).items()) if k not in {"out_dir"})
    for path in write_outputs(sheet, plan, args.out_dir, seed=args.seed, readers=args.readers,
                              stock_ng_per_ml=args.stock_ng_per_ml, settings=settings):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

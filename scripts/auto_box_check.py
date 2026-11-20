#!/usr/bin/env python3
"""Check that every box sits on its line, and record orientation and position (pilot only).

    python scripts/auto_box_check.py recordings/

auto_batch.py does this automatically for new cassettes; this script fills it in for cassettes
analysed before the check existed. Results are appended to auto_batch_out/box_check.csv and the
pictures go to auto_batch_out/pictures/<video>_<slot>_boxcheck.jpg. See src/auto_boxcheck.py.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import auto_batch  # noqa: E402
import auto_sources as srcinfo  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "auto_batch_out")
    args = p.parse_args(argv)
    out = args.out.resolve()
    hashes = auto_batch._hashes(srcinfo.list_videos(args.folder.resolve()), out)
    n = auto_batch.box_check(out, hashes)
    print(f"{n} cassette(s) checked; see {out / 'box_check.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

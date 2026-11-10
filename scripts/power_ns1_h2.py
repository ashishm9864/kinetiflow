#!/usr/bin/env python3
"""Sample-size justification for H2 (reader vs unaided human reading), docs/PREREG_NS1_v1.md.

Simulates whole studies under a scenario in which the reader really is more
sensitive than people, then counts how often the pre-registered H2 rule is met:
exact McNemar p < 0.05 with more reader-only than human-only detections, and
reader blank false positives consistent with 5% (exact binomial p >= 0.05).

The endpoint model mimics the buffer-blank recordings (blank ~1.0 ± 0.5 DN) plus a
saturating, hooking dose-response. Human detection is a logistic curve in DN above
the blank; its 50% point (--human-d50) is unknown, so several values are scanned.
These are planning numbers, not predictions of the real result.

    python scripts/power_ns1_h2.py --studies 2000
"""
from __future__ import annotations

import argparse
import importlib.util
import math
from pathlib import Path

import numpy as np
from scipy import stats

_spec = importlib.util.spec_from_file_location("ns1", Path(__file__).with_name("analyze_ns1_series.py"))
ns1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ns1)

LEVELS = [1, 3, 10, 30, 100, 300, 1000, 3000, 10000, 30000, 50000]


def endpoint(level: float, rng: np.random.Generator) -> float:
    plateau = 60 * level / (level + 300) / (1 + (level / 15000) ** 2)
    return rng.normal(1.0, 0.5) + plateau * (1 - math.exp(-(2e-5 * level + 2e-3) * 870)) + rng.normal(0, 0.1)


def human_majority(delta: float, rng: np.random.Generator, d50: float, slope: float = 0.8) -> bool:
    p = 1 / (1 + math.exp(-(delta - d50) / slope))
    return sum(rng.random() < p for _ in range(3)) >= 2


def one_study(rng: np.random.Generator, d50: float, *, stage2_reps: int, stage2_blanks: int = 3,
              blanks_per_block: int = 3) -> bool:
    blanks = [endpoint(0, rng) for _ in range(3 * blanks_per_block)]
    positives = [(level, endpoint(level, rng)) for _ in range(3) for level in LEVELS]
    if stage2_reps:
        lob = ns1.limit_of_blank(blanks)
        rates = {level: float(np.mean([y > lob for m, y in positives if m == level])) for level in LEVELS}
        for level in LEVELS[-3:]:        # the hook levels are excluded from the rule
            rates.pop(level)
        chosen = ns1.stage2_levels(rates)
        blanks += [endpoint(0, rng) for _ in range(stage2_blanks)]
        positives += [(level, endpoint(level, rng)) for level in chosen for _ in range(stage2_reps)]
    lob = ns1.limit_of_blank(blanks)
    blank_mean = float(np.mean(blanks))
    test = ns1.mcnemar_exact([y > lob for _, y in positives],
                             [human_majority(y - blank_mean, rng, d50) for _, y in positives])
    false_pos = sum(blanks[i] > ns1.limit_of_blank(blanks[:i] + blanks[i + 1:]) for i in range(len(blanks)))
    fp_ok = stats.binomtest(int(false_pos), len(blanks), 0.05, alternative="greater").pvalue >= 0.05
    return test["p_two_sided"] < 0.05 and test["reader_only"] > test["human_only"] and fp_ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--studies", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--human-d50", type=float, nargs="+", default=[3.0, 4.0, 6.0])
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    designs = (("stage 1 only (42 cassettes)", 0), ("stage 1 + stage 2, 3 reps (54)", 3),
               ("stage 1 + stage 2, 5 reps (60)", 5))
    for d50 in args.human_d50:
        for label, reps in designs:
            power = np.mean([one_study(rng, d50, stage2_reps=reps) for _ in range(args.studies)])
            print(f"humans 50% at {d50:g} DN above blank | {label}: P(H2 supported) = {power:.2f}")


if __name__ == "__main__":
    main()

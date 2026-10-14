"""Prespecified synthetic-mismatch magnitude and mechanism ablation.

This study deliberately removes hierarchical day/lot effects so it isolates the
one thing synthetic data can answer: whether each learner behaves sensibly as a
known simulator mismatch is varied.  It cannot establish that the mismatch or a
gray-box advantage exists in a commercial strip.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd

import dataset as D
from evaluate import (
    RESULTS_DIR,
    _atomic_write_csv,
    _atomic_write_text,
    _frame_markdown,
    mae,
    rmse,
)
from interfaces import inputs_from_bundle
import synthetic
import train as GB


CASES = [
    ("combined", 0.0),
    ("combined", 0.25),
    ("combined", 0.5),
    ("combined", 1.0),
    ("combined", 2.0),
    ("supply", 1.0),
]
DATA_SEED = 70_000
GROUP_EFFECT_SCALE = 0.0


def run(
    epochs: int = 80,
    patience: int = 20,
    *,
    output_dir: Path = RESULTS_DIR,
) -> pd.DataFrame:
    rows = []
    for mechanism, scale in CASES:
        config = synthetic.SyntheticConfig(
            mismatch_mechanism=mechanism,
            mismatch_scale=scale,
            group_effect_scale=GROUP_EFFECT_SCALE,
            seed=DATA_SEED,
        )
        started = time.time()
        generation_failure = None
        try:
            data = synthetic.generate(config)
            roles = D.grouped_role_split(data, seed=0)
        except Exception as exc:
            generation_failure = (type(exc).__name__, str(exc))
            roles = None
        for dynamics in ("physics_only", "residual_only", "graybox"):
            row = {
                "mechanism": mechanism,
                "mismatch_scale": scale,
                "model": dynamics,
                "status": "failed" if generation_failure else "success",
                "failure_phase": "data_generation" if generation_failure else "",
                "failure_type": generation_failure[0] if generation_failure else "",
                "error": generation_failure[1] if generation_failure else "",
                "data_seed": DATA_SEED,
                "group_effect_scale": GROUP_EFFECT_SCALE,
                "requested_epochs": epochs,
                "requested_patience": patience,
                "rmse_dn": float("nan"),
                "mae_dn": float("nan"),
                "cf0_rmse_ng_ml": float("nan"),
                "cf0_mae_ng_ml": float("nan"),
                "best_validation_loss": float("nan"),
                "epochs_run": float("nan"),
            }
            if generation_failure is not None:
                rows.append(row)
                continue
            try:
                result = GB.train(
                    roles["train"], roles["validation"],
                    GB.TrainConfig(
                        dynamics=dynamics, epochs=epochs, patience=patience,
                        seed=0, tag=f"{dynamics}_{mechanism}_{scale}",
                    ),
                )
            except Exception as exc:
                row.update(
                    status="failed", failure_phase="training",
                    failure_type=type(exc).__name__, error=str(exc),
                )
                rows.append(row)
                continue
            try:
                model = result["model"]
                inputs = inputs_from_bundle(roles["test"], 60.0)
                prediction = model.predict(inputs)
                inferred = model.infer_cf0(inputs)
            except Exception as exc:
                row.update(
                    status="failed", failure_phase="prediction",
                    failure_type=type(exc).__name__, error=str(exc),
                    best_validation_loss=result["best_validation"],
                    epochs_run=result["epochs_run"],
                )
                rows.append(row)
                continue
            try:
                row.update(
                    rmse_dn=rmse(prediction, roles["test"].true_I_900),
                    mae_dn=mae(prediction, roles["test"].true_I_900),
                    cf0_rmse_ng_ml=rmse(inferred, roles["test"].C_f0),
                    cf0_mae_ng_ml=mae(inferred, roles["test"].C_f0),
                    best_validation_loss=result["best_validation"],
                    epochs_run=result["epochs_run"],
                )
            except Exception as exc:
                row.update(
                    status="failed", failure_phase="metric",
                    failure_type=type(exc).__name__, error=str(exc),
                )
            rows.append(row)
        print(
            f"mismatch {mechanism:8s} scale={scale:4.2f}: "
            f"{time.time() - started:.1f}s",
            flush=True,
        )
    frame = pd.DataFrame(rows)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_csv(frame, output_dir / "mismatch_ablation.csv")
    pivot = frame.pivot_table(
        index=["mechanism", "mismatch_scale"], columns="model", values="rmse_dn"
    ).reset_index()
    failures = frame[frame.status == "failed"][
        ["mechanism", "mismatch_scale", "model", "failure_phase", "failure_type", "error"]
    ]
    lines = [
        "# Synthetic mismatch ablation",
        "",
        "Day/lot effects are disabled here to isolate planted mismatch magnitude. Values are held-out I(900 s) endpoint RMSE in DN.",
        "",
        _frame_markdown(pivot),
        "",
        "This validates pipeline behavior only. A residual advantage on a perturbation chosen by the simulator author is not evidence that commercial hCG strips contain that perturbation.",
        "",
        "## Failure rows (unfiltered)",
        "",
        _frame_markdown(failures) if len(failures) else "No failed rows.",
        "",
    ]
    _atomic_write_text("\n".join(lines), output_dir / "mismatch_ablation.md")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    frame = run(args.epochs, args.patience, output_dir=args.output_dir)
    print(frame.to_string(index=False))
    print(f"wrote {args.output_dir / 'mismatch_ablation.csv'}")


if __name__ == "__main__":
    main()

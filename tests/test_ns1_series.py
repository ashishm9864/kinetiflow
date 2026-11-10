"""Tests for the pre-registered NS1 analysis (scripts/analyze_ns1_series.py) and the
blinded run sheet (scripts/make_ns1_runsheet.py).

Synthetic cassettes imitate the recorded buffer blanks: a 65-95 DN conjugate-front
peak, an undershoot, slow clearing to a ~1 DN blank level, plus Langmuir-like
binding whose rate rises with NS1 and whose plateau falls in a hook region.
Summaries are produced by the real pilot code (src/pilot_analysis.summarize_trace).
"""
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pilot_analysis as pilot  # noqa: E402


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ns1 = _load("ns1_series_test", "analyze_ns1_series.py")
sheet_mod = _load("ns1_runsheet_test", "make_ns1_runsheet.py")
LEVELS = sheet_mod.DEFAULT_LEVELS


def synthetic_trace(level, rng, *, flow=True, hook=True, t_front=None):
    t = np.arange(-5.0, 916.0, 1.0)
    t_front = rng.uniform(20, 40) if t_front is None else t_front
    tau = t - t_front
    pos = np.clip(tau, 0, None)
    s = rng.normal(0, 0.1, len(t))
    if flow:
        s += rng.uniform(65, 95) * np.exp(-((tau - 2.0) / 2.5) ** 2)
        s += -15.0 * (1 - np.exp(-pos / 3.0)) * np.exp(-pos / 40.0)
        s += rng.normal(1.0, 0.5) * (1 - np.exp(-pos / 120.0))
        plateau = 60.0 * level / (level + 300.0)
        if hook:
            plateau /= 1.0 + (level / 15_000.0) ** 2
        s += plateau * (1 - np.exp(-(2e-5 * level + 2e-3) * pos))
    control = -80 * np.exp(-((tau - 8.5) / 4) ** 2) + 15 * (1 - np.exp(-pos / 60)) + rng.normal(0, 0.1, len(t))
    trace = pd.DataFrame({"t_seconds": t, "video_time_s": t + 12.0, "I_raw": 200.0 - s,
                          "test_contrast_dn": s, "control_contrast_dn": control,
                          "frame_accepted": True, "grey_drift_dn": 0.0,
                          "timestamp_source": "video_decoder"})
    for region in ("test", "control", "background", "grey"):
        trace[f"{region}_clipped_fraction"] = 0.0
    return trace, t_front


def write_run(root, run_id, level, rng, **kwargs):
    folder = root / run_id
    folder.mkdir()
    trace, t_front = synthetic_trace(level, rng, **kwargs)
    summary = pilot.summarize_trace(trace, endpoint_s=900.0, early_window_s=60.0)
    trace.to_csv(folder / "trace.csv", index=False)
    summary["provenance"] = {
        "source_sha256": hashlib.sha256(run_id.encode()).hexdigest(),
        "trace_sha256": ns1.digest(folder / "trace.csv"),
        "metadata": {"run_id": run_id},
        "rois_xywh": {"test": [10, 10, 20, 8], "control": [10, 30, 20, 8],
                      "background": [45, 10, 15, 8], "grey": [70, 10, 15, 15]},
        "policy": {"endpoint_s": 900.0, "early_window_s": 60.0, "signal_polarity": 1,
                   "signal_definition": ns1.SIGNAL_DEFINITION, "endpoint_half_window_s": 5.0,
                   "sample_hz": 1.0, "max_grey_drift_dn": 3.0, "max_accepted_gap_s": 2.0}}
    (folder / "summary.json").write_text(json.dumps(summary))
    return summary, t_front


def build_study(root, *, seed=7, hook=True, blocks=3, blanks=3, levels=LEVELS):
    rng = np.random.default_rng(seed)
    manifest, reads = [], []
    for block in range(1, blocks + 1):
        for i, level in enumerate([0.0] * blanks + list(levels)):
            run_id = f"B{block}-{i:02d}"
            summary, _ = write_run(root, run_id, level, rng, hook=hook)
            manifest.append({"summary_json": f"{run_id}/summary.json", "run_id": run_id,
                             "known_level": level, "unit": ns1.UNIT, "block": f"B{block}"})
            delta = summary["endpoint"]["test_contrast_mean_dn"] - 1.0
            for reader in ("R1", "R2", "R3"):
                for minute, shift in ((15, 0.3), (20, 0.0)):
                    seen = rng.random() < 1 / (1 + math.exp(-(delta - shift - 4.0) / 0.8))
                    call = ("pos" if delta > 10 else "faint") if seen else "neg"
                    reads.append({"run_id": run_id, "reader_id": reader, "read_time_min": minute, "call": call})
    manifest_path, reads_path = root / "manifest.csv", root / "human_reads.csv"
    pd.DataFrame(manifest).to_csv(manifest_path, index=False)
    pd.DataFrame(reads).to_csv(reads_path, index=False)
    return manifest_path, reads_path


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    root = tmp_path_factory.mktemp("ns1_study")
    manifest_path, reads_path = build_study(root)
    analysis = ns1.analyze_series(ns1.read_manifest(manifest_path), ns1.read_human_reads(reads_path),
                                  n_boot=40)
    return root, manifest_path, reads_path, analysis


# ------------------------------------------------------------ unit tests
def test_limit_of_blank_matches_armbruster_formula():
    assert ns1.limit_of_blank([1.0, 2.0, 3.0]) == pytest.approx(2.0 + 1.645 * 1.0)
    with pytest.raises(ValueError):
        ns1.limit_of_blank([1.0, 2.0])


def test_limit_of_detection_uses_lowest_two_levels_above_lob():
    values = {0.0: np.array([0.0, 0.5, 1.0]), 1.0: np.array([0.4, 0.6, 0.5]),
              3.0: np.array([2.0, 3.0, 4.0]), 10.0: np.array([5.0, 7.0, 6.0]),
              30.0: np.array([20.0, 30.0, 40.0])}
    lob = 1.0
    lod, chosen = ns1.limit_of_detection(lob, values)
    assert chosen == [3.0, 10.0]
    assert lod == pytest.approx(1.0 + 1.645 * 1.0)


def test_front_detection_recovers_known_arrival():
    rng = np.random.default_rng(0)
    trace, t_front = synthetic_trace(100.0, rng, t_front=31.4)
    front = ns1.detect_front(trace.t_seconds.to_numpy(), trace.test_contrast_dn.to_numpy())
    assert front["ok"]
    assert front["t_front_s"] == pytest.approx(t_front, abs=1.0)


def test_flow_check_fails_without_a_front():
    rng = np.random.default_rng(1)
    trace, _ = synthetic_trace(100.0, rng, flow=False)
    front = ns1.detect_front(trace.t_seconds.to_numpy(), trace.test_contrast_dn.to_numpy())
    assert not front["ok"] and "no conjugate front" in front["reason"]


def test_mcnemar_exact_matches_binomial():
    result = ns1.mcnemar_exact([True] * 6 + [False], [False] * 7)
    assert (result["reader_only"], result["human_only"]) == (6, 0)
    assert result["p_two_sided"] == pytest.approx(2 * 0.5 ** 6)
    assert ns1.mcnemar_exact([True, False], [True, False])["p_two_sided"] == 1.0


def test_fleiss_kappa_textbook_example():
    counts = np.array([[0, 0, 0, 0, 14], [0, 2, 6, 4, 2], [0, 0, 3, 5, 6], [0, 3, 9, 2, 0],
                       [2, 2, 8, 1, 1], [7, 7, 0, 0, 0], [3, 2, 6, 3, 0], [2, 5, 3, 2, 2],
                       [6, 5, 2, 1, 0], [0, 2, 2, 3, 7]])
    assert ns1.fleiss_kappa(counts) == pytest.approx(0.210, abs=0.001)


def test_four_pl_round_trip():
    x = np.repeat([0.0, 1, 3, 10, 30, 100, 300, 1000], 3)
    y = ns1.four_pl(x, 1.0, 1.2, 80.0, 50.0)
    params = ns1.fit_four_pl(x, y)
    assert params["c"] == pytest.approx(80.0, rel=1e-3)
    assert ns1.inverse_four_pl(ns1.four_pl(25.0, 1.0, 1.2, 80.0, 50.0), params) == pytest.approx(25.0, rel=1e-3)
    assert math.isnan(ns1.inverse_four_pl(60.0, params))      # above the top plateau


def test_time_to_call_is_causal():
    grid = ns1.GRID_S
    mean, sd = np.zeros(len(grid)), np.full(len(grid), 0.5)
    curve = np.where(grid > 100, 5.0, 0.0)
    call = ns1.time_to_call(curve, mean, sd, t_end=850.0)
    assert call == pytest.approx(111.0)
    tampered = curve.copy()
    tampered[grid > call] = np.random.default_rng(2).normal(0, 50, int((grid > call).sum()))
    assert ns1.time_to_call(tampered, mean, sd, t_end=850.0) == call
    assert math.isnan(ns1.time_to_call(np.zeros(len(grid)), mean, sd, t_end=850.0))


def test_hook_test_requires_a_real_drop():
    rising = {1.0: np.array([1, 1.2, 0.9]), 10.0: np.array([5, 5.5, 4.8]), 100.0: np.array([20, 21, 19.0])}
    assert not ns1.hook_test(rising, 2.0)["hook_present"]
    falling = {**rising, 1000.0: np.array([40, 41, 39.0]), 10000.0: np.array([10, 11, 9.0])}
    result = ns1.hook_test(falling, 2.0)
    assert result["hook_present"] and result["hook_levels"] == [10000.0]


def test_human_ties_count_as_positive_and_majority_invalid_voids():
    reads = pd.DataFrame({"run_id": ["A", "A", "A", "B", "B", "B"],
                          "reader_id": ["R1", "R2", "R3"] * 2, "read_time_min": [20] * 6,
                          "call": ["faint", "neg", "invalid", "invalid", "invalid", "pos"]})
    calls = ns1.human_calls(reads, 20)
    assert calls["A"]["majority_positive"] and not calls["A"]["invalid"]
    assert calls["B"]["invalid"]


def test_stage2_rule_centres_on_the_readers_detection_transition():
    rates = {1.0: 0.0, 3.0: 1 / 3, 10.0: 2 / 3, 30.0: 1.0, 100.0: 1.0, 1000.0: 1.0}
    assert ns1.stage2_levels(rates) == [10.0, 30.0, 100.0]
    assert ns1.stage2_levels({1.0: 1.0, 3.0: 1.0, 10.0: 1.0, 30.0: 1.0}) == [1.0, 3.0, 10.0]
    hooked = {10.0: 0.0, 30.0: 1.0, 100.0: 1.0, 30000.0: 0.0}
    assert ns1.stage2_levels(hooked, exclude=[30000.0]) == [10.0, 30.0, 100.0]


# --------------------------------------------------------- study-level tests
def test_study_reproduces_the_planted_physics(study):
    _, _, _, analysis = study
    r = analysis["results"]
    assert r["counts"]["included"] == r["counts"]["listed"] == 3 * (3 + len(LEVELS))
    assert r["H1_dose_response"]["spearman_rho"] > 0.8
    assert r["H4_hook"]["hook_present"] and 50_000.0 in r["H4_hook"]["hook_levels"]
    assert 1.0 < r["limit_of_detection_ng_per_ml"] < 100.0
    assert r["kinetic_fraction"]["spearman_vs_level"] > 0.5
    assert r["kinetic_fraction"]["hook_auroc"] > 0.9


def test_blanks_are_not_called_early_and_high_levels_call_first(study):
    _, _, _, analysis = study
    r = analysis["results"]["H3_time_to_call"]
    assert r["blanks_called_loo"] == 0
    medians = {row["known_level"]: row["median_call_min_after_application"] for row in r["by_level"]}
    assert medians[1000.0] < medians[30.0]


def test_reader_beats_simulated_humans_without_extra_blank_false_positives(study):
    _, _, _, analysis = study
    h2 = analysis["results"]["H2_reader_vs_human"]
    mc = h2["primary_20min_majority"]
    assert mc["reader_only"] > mc["human_only"]
    assert h2["blank_false_positives"]["reader_binomial_p_vs_5pct"] >= 0.05


def test_tampered_trace_is_excluded(tmp_path):
    manifest_path, reads_path = build_study(tmp_path, blocks=1, blanks=4, levels=(10, 100, 1000, 10000))
    target = tmp_path / "B1-05" / "trace.csv"
    target.write_text(target.read_text() + "\n")
    row = ns1.read_manifest(manifest_path).query("run_id == 'B1-05'").iloc[0].to_dict()
    record = ns1.load_run(row)
    assert not record["loaded"] and "changed" in record["exclusion_reason"]


def test_same_recording_and_region_is_rejected_as_pseudoreplication(tmp_path):
    manifest_path, _ = build_study(tmp_path, blocks=1, blanks=3, levels=(10, 100, 1000))
    summary_path = tmp_path / "B1-04" / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary["provenance"]["source_sha256"] = hashlib.sha256(b"B1-03").hexdigest()
    summary_path.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="Pseudoreplication"):
        ns1.analyze_series(ns1.read_manifest(manifest_path), None, n_boot=0)


def test_policy_mismatch_is_refused(tmp_path):
    manifest_path, _ = build_study(tmp_path, blocks=1, blanks=3, levels=(10, 100, 1000))
    summary_path = tmp_path / "B1-04" / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary["provenance"]["policy"]["endpoint_s"] = 1200.0
    summary_path.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="policy differs"):
        ns1.analyze_series(ns1.read_manifest(manifest_path), None, n_boot=0)


def test_command_line_writes_auditable_outputs(study, tmp_path):
    root, manifest_path, reads_path, _ = study
    out = tmp_path / "out"
    assert ns1.main([str(manifest_path), str(reads_path), "--output-dir", str(out), "--n-boot", "40"]) == 0
    results = json.loads((out / "results.json").read_text())
    assert {"strict", "lenient", "inputs", "software"} <= set(results)
    assert results["inputs"]["manifest_sha256"] == ns1.digest(manifest_path)
    for name in ("report.md", "runs.csv", "levels.csv", "figures/dose_response.png", "figures/detection.png"):
        assert (out / name).is_file()
    with pytest.raises(SystemExit):     # never overwrite an earlier analysis
        ns1.main([str(manifest_path), str(reads_path), "--output-dir", str(out)])


# ---------------------------------------------------------------- run sheet
def test_runsheet_is_balanced_blinded_and_reproducible():
    a = sheet_mod.build_runsheet(11, sessions=3)
    b = sheet_mod.build_runsheet(11, sessions=3)
    pd.testing.assert_frame_equal(a, b)
    assert a.cassette_code.is_unique
    for _, block in a.groupby("block"):
        counts = block.known_level.value_counts()
        assert counts[0.0] == 3 and all(counts[float(level)] == 1 for level in LEVELS)
    assert not a.equals(sheet_mod.build_runsheet(12, sessions=3))
    stage2 = sheet_mod.build_runsheet(5, sessions=1, levels=[3, 10, 30], reps_per_session=3,
                                      block_prefix="S", exclude_codes=list(a.cassette_code))
    assert not set(stage2.cassette_code) & set(a.cassette_code)


def test_dilution_plan_volumes_are_pipettable_and_conserve_mass():
    plan = sheet_mod.dilution_plan(LEVELS, {float(level): 1 for level in LEVELS}, stock_ng_per_ml=1e6)
    assert (plan.source_ul >= sheet_mod.MIN_PIPETTE_UL).all() and (plan.diluent_ul >= 0).all()
    by_level = plan.set_index("level_ng_per_ml")
    for level, row in by_level.iterrows():
        parent = 1e6 if row.source == "stock" else float(row.source.split()[0])
        assert parent * row.source_ul == pytest.approx(level * row.final_ul, rel=0.01)
    assert sheet_mod.antigen_per_session_ug(plan, 1e6) < 15.0
    with pytest.raises(ValueError, match="working stock"):
        sheet_mod.dilution_plan(LEVELS, {}, stock_ng_per_ml=1e8)

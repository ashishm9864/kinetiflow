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
import subprocess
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


def test_front_locks_onto_the_conjugate_peak_when_bound_signal_ends_higher():
    """High NS1: the bound test line overtakes the conjugate peak within 300 s.
    The front must come from the first qualifying peak, not the highest point."""
    rng = np.random.default_rng(3)
    t, t_front = np.arange(-5.0, 916.0, 1.0), 27.3
    tau = t - t_front
    pos = np.clip(tau, 0, None)
    s = (40.0 * np.exp(-((tau - 2.0) / 2.5) ** 2)                      # conjugate front, 40 DN
         - 15.0 * (1 - np.exp(-pos / 3.0)) * np.exp(-pos / 40.0)        # undershoot as in the blanks
         + 120.0 * (1 - np.exp(-pos / 60.0))                            # fast binding to 120 DN
         + rng.normal(0, 0.1, len(t)))
    window = (t >= 0) & (t <= ns1.FRONT_SEARCH_S)
    near_front = window & (np.abs(tau - 2.0) <= 5.0)
    assert s[window].max() > s[near_front].max() + 50.0                # the scenario: bound signal ends higher
    front = ns1.detect_front(t, s)
    assert front["ok"]
    assert front["t_peak_s"] == pytest.approx(t_front + 2.0, abs=1.5)
    assert front["t_front_s"] == pytest.approx(t_front, abs=1.0)
    assert front["peak_dn"] < s[window].max() - 50.0


def test_front_ignores_local_maxima_below_the_amplitude_threshold():
    t = np.arange(-5.0, 400.0, 1.0)
    s = np.zeros_like(t)
    s[(t >= 10) & (t <= 12)] = [3.0, 6.0, 3.0]                         # 6 DN wiggle: not a front
    s += 50.0 * np.exp(-((t - 42.0) / 2.5) ** 2)
    front = ns1.detect_front(t, s)
    assert front["ok"] and front["t_peak_s"] == 42.0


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


def test_blank_mean_3sd_threshold_formula():
    assert ns1.blank_mean_k_sd([1.0, 2.0, 3.0]) == pytest.approx(2.0 + 3.0 * 1.0)
    with pytest.raises(ValueError):
        ns1.blank_mean_k_sd([1.0, 2.0])


def test_h2_secondary_3sd_is_reported_beside_human_blank_false_calls(study):
    root, _, reads_path, analysis = study
    r, runs = analysis["results"], analysis["runs"]
    h2 = r["H2_reader_vs_human"]
    secondary = h2["secondary_blank_mean_3sd"]
    assert secondary["in_holm_family"] is False and "p_unadjusted" in secondary["mcnemar_20min_majority"]
    assert secondary["threshold_dn"] > r["limit_of_blank_dn"]
    included = runs.loc[runs.included]
    blanks = included.loc[included.known_level == 0]
    assert secondary["threshold_dn"] == pytest.approx(blanks.endpoint_dn.mean() + 3 * blanks.endpoint_dn.std(ddof=1))
    positives = included.loc[included.known_level > 0]
    # the stricter threshold can only remove reader calls, never add them
    assert not (positives.reader_positive_3sd.astype(bool) & ~positives.reader_positive.astype(bool)).any()
    table = {(row["caller"], row["basis"]): (row["false_calls"], row["n_blanks"]) for row in h2["false_calls_on_blanks"]}
    assert table[("reader", "limit of blank, leave-one-out")] == tuple(h2["blank_false_positives"]["reader_loo"])
    assert table[("human majority", "19:30 read")] == tuple(h2["blank_false_positives"]["human_majority"])
    reads = ns1.read_human_reads(reads_path)
    for reader in ("R1", "R2", "R3"):
        for minute, label in ((15, "15:30 read"), (20, "19:30 read")):
            mine = reads.loc[(reads.reader_id == reader) & (reads.read_time_min == minute)
                             & reads.run_id.isin(blanks.run_id)]
            assert table[(f"human {reader}", label)] == (int(mine.call.isin(ns1.HUMAN_POSITIVE).sum()), len(mine))
    assert len(table) == 2 + 2 * (1 + 3)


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
    assert "blank mean + 3 SD" in (out / "report.md").read_text()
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


# ------------------------------------------------------- run sheet blinding
TYPED_SEED = 918_273_645_546_372_819_201_337    # >= 2**64, distinctive in any file


def _committed_outputs(out_dir):
    """Every output except the *_operator_only.* files, which git must ignore."""
    return [path for path in sorted(Path(out_dir).iterdir()) if "_operator_only." not in path.name]


def _seed_spellings(seed):
    return {str(seed), f"{seed:x}", f"{seed:X}", f"{seed:,}", f"{seed:_}"}


@pytest.mark.parametrize("typed", [True, False])
def test_seed_never_appears_in_a_committed_output(tmp_path, capsys, typed):
    stage1, stage2 = tmp_path / "runsheet_stage1", tmp_path / "runsheet_stage2"
    seed_args = ["--seed", str(TYPED_SEED)] if typed else []
    assert sheet_mod.main([*seed_args, "--stock-ng-per-ml", "1000000", "--out-dir", str(stage1)]) == 0
    assert sheet_mod.main(["--stock-ng-per-ml", "1000000", "--levels", "3", "10", "30",
                           "--reps-per-session", "3", "--sessions", "1", "--block-prefix", "S",
                           "--exclude-codes-from", str(stage1 / sheet_mod.KEY_FILE),
                           "--out-dir", str(stage2)]) == 0
    printed = capsys.readouterr()
    for out_dir in (stage1, stage2):
        seed = json.loads((out_dir / sheet_mod.SEED_FILE).read_text())["seed"]
        if typed and out_dir == stage1:
            assert seed == TYPED_SEED
        committed = _committed_outputs(out_dir)
        assert {sheet_mod.STAMP_FILE, "reader_sheet_R1.md", "human_reads_template.csv"} <= {p.name for p in committed}
        for path in committed:
            text = path.read_text()
            for spelling in _seed_spellings(seed):
                assert spelling not in text, f"seed found in {path.name}"
        assert "seed=" not in (out_dir / sheet_mod.STAMP_FILE).read_text()
        for spelling in _seed_spellings(seed):
            assert spelling not in printed.out + printed.err
        # the files that do hold the seed or the key are ones git ignores
        for name in (sheet_mod.SEED_FILE, sheet_mod.KEY_FILE, "manifest_template.csv"):
            repo_path = f"data/ns1/{out_dir.name}/{name}"
            assert subprocess.run(["git", "-C", str(ROOT), "check-ignore", "-q", repo_path]).returncode == 0, \
                f"{repo_path} is not ignored by git"


def test_small_typed_seeds_are_refused(tmp_path):
    with pytest.raises(SystemExit):
        sheet_mod.main(["--seed", "20261102", "--stock-ng-per-ml", "1000000", "--out-dir", str(tmp_path / "x")])
    assert not (tmp_path / "x").exists()


def test_reveal_needs_committed_data_then_verifies_from_the_revealed_files(tmp_path):
    git = ["git", "-C", str(tmp_path), "-c", "user.name=test", "-c", "user.email=test@example.invalid"]
    subprocess.run([*git, "init", "-q"], check=True)
    runsheet = tmp_path / "runsheet_stage1"
    assert sheet_mod.main(["--stock-ng-per-ml", "1000000", "--out-dir", str(runsheet)]) == 0
    manifest, dest = tmp_path / "manifest.csv", tmp_path / "ns1_key" / "stage1"
    manifest.write_text("summary_json,sha256\n")
    reveal_args = ["--reveal", str(runsheet), "--data-manifest", str(manifest), "--dest", str(dest)]
    assert sheet_mod.main(reveal_args) == 1 and not dest.exists()        # nothing committed yet
    subprocess.run([*git, "add", "manifest.csv", f"runsheet_stage1/{sheet_mod.STAMP_FILE}"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "lock"], check=True)
    assert sheet_mod.verify(runsheet) == []
    assert sheet_mod.main(reveal_args) == 0
    assert (dest / "KEY_revealed.csv").read_bytes() == (runsheet / sheet_mod.KEY_FILE).read_bytes()
    assert sheet_mod.verify(runsheet, dest) == []
    # a key edited after the fact no longer matches the seed
    key = pd.read_csv(dest / "KEY_revealed.csv")
    key.loc[0, "known_level"] = key.known_level.max() + 1.0
    key.to_csv(dest / "KEY_revealed.csv", index=False)
    assert any("KEY" in problem for problem in sheet_mod.verify(runsheet, dest))

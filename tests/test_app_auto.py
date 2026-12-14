"""Automatic boxes: the Mac finds cassettes, boxes and starts; the phone checks them; hand drawing as fallback."""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from tests.test_phone_app import (META, ROIS_A, plain_server, make_video, phone_analysis, phone_upload, status,
                                  wait_json)

import auto_detect  # noqa: E402  (phone_capture/ is on sys.path once the server module is loaded)
import auto_batch_core  # noqa: E402


def row(slot="A", **kw):
    base = {"slot": slot, "region_method": "auto", "region_confidence": 1.0, "start_s": 61.0, "start_method": "well",
            "start_flag": "", "move_type": "none", "flags": "",
            **{f"roi_{n}_xywh": " ".join(map(str, r)) for n, r in ROIS_A.items()}}
    base.update(kw)
    return base


def test_confident_detection_needs_only_ok():
    p = auto_detect.proposal_from({"video": {"setup": "newcad"}, "cassettes": [row("A"), row("B", start_s=12.0)]}, "abc")
    assert p["status"] == "done" and not p["hand_regions"] and p["hand_start"] == []
    assert [c["position"] for c in p["cassettes"]] == ["A", "B"]
    assert p["cassettes"][0]["rois"] == {n: list(r) for n, r in ROIS_A.items()}
    assert p["cassettes"][0]["reaction_start_s"] == 61.0
    assert p["cassettes"][0]["start_method"] == "the sample well getting wet"
    assert "tap OK" in p["message"]


def test_low_confidence_missing_boxes_third_slot_and_fallback_need_hand_drawing():
    low = auto_detect.proposal_from({"cassettes": [row(region_confidence=auto_batch_core.LOW_CONFIDENCE - 0.01)]}, "x")
    assert low["hand_regions"] and "not sure" in low["cassettes"][0]["hand_reasons"][0]
    edge = auto_detect.proposal_from({"cassettes": [row(region_confidence=auto_batch_core.LOW_CONFIDENCE)]}, "x")
    assert not edge["hand_regions"]                                    # the batch's own rule: below 0.3 is low
    nobox = auto_detect.proposal_from({"cassettes": [row(roi_test_xywh="", exclusion_reason="regions could not be placed")]}, "x")
    assert nobox["hand_regions"] and nobox["cassettes"][0]["rois"] is None
    third = auto_detect.proposal_from({"cassettes": [row("A"), row("B"), row("C")]}, "x")
    assert third["hand_regions"] and third["cassettes"][2]["hand_reasons"]
    fallback = auto_detect.proposal_from({"cassettes": [row(region_method="batch_regions template 'newcad' + alignment",
                                                            start_s="")]}, "x")
    assert fallback["hand_regions"] and fallback["hand_start"] == ["A"]
    failed = auto_detect.proposal_from({"error": "ValueError: no cassette found automatically", "cassettes": []}, "x")
    assert failed["status"] == "failed" and failed["hand_regions"] and "no cassette found" in failed["message"]
    none = auto_detect.proposal_from({"cassettes": []}, "x")
    assert none["hand_regions"] and "No cassette" in none["message"]


def test_start_is_taken_unrounded_from_the_batch_analysis(tmp_path):
    summary = {"provenance": {"rois_xywh": {n: list(r) for n, r in ROIS_A.items()},
                              "policy": {"reaction_start_video_s": 61.01166666666667}}}
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    p = auto_detect.proposal_from({"cassettes": [row(analysis_dir=str(tmp_path))]}, "x")
    assert p["cassettes"][0]["reaction_start_s"] == 61.01166666666667      # exactly what the batch analysed
    other = {**ROIS_A, "test": [21, 20, 40, 10]}
    summary["provenance"]["rois_xywh"] = other
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    p = auto_detect.proposal_from({"cassettes": [row(analysis_dir=str(tmp_path))]}, "x")
    assert p["cassettes"][0]["reaction_start_s"] == 61.0                    # not the same boxes: the row's value


def test_missing_start_asks_for_the_start_only_and_notes_are_kept():
    p = auto_detect.proposal_from({"cassettes": [row(start_s="", start_flag="no start: membrane never got wet"),
                                                 row("B", move_type="jump", move_flag="cassette jumped 9 px at 300 s",
                                                     flags="cassette partly outside the frame; other")]}, "x")
    assert not p["hand_regions"] and p["hand_start"] == ["A"]
    assert p["cassettes"][0]["notes"] == ["Start: no start: membrane never got wet"]
    assert "jumped" in p["cassettes"][1]["notes"][0] and p["cassettes"][1]["notes"][1].startswith("cassette partly")
    json.dumps(p, allow_nan=False)


def test_picture_names_are_checked(tmp_path):
    (tmp_path / "auto" / "0123456789ab").mkdir(parents=True)
    (tmp_path / "auto" / "0123456789ab" / "A.jpg").write_bytes(b"jpg")
    assert auto_detect.picture_path(tmp_path, "0123456789ab", "A.jpg").read_bytes() == b"jpg"
    for detect_id, name in [("0123456789ab", "../x.jpg"), ("0123456789ab", "proposal.json"), ("../../etc", "A.jpg"),
                            ("0123456789ab", "B.jpg")]:
        with pytest.raises(ValueError):
            auto_detect.picture_path(tmp_path, detect_id, name)


def test_cassette_picture_crop_stays_inside_the_frame():
    box = auto_detect.cassette_box({"test": (2, 3, 10, 30), "grey": (150, 100, 9, 9)}, 160, 120)
    x, y, w, h = box
    assert x == 0 and y == 0 and x + w <= 160 and y + h <= 120


def _wait_auto(url, run_id, timeout=120):
    return wait_json(f"{url}/api/m/runs/{run_id}",
                     lambda s: (s.get("auto_regions") or {}).get("status") in ("done", "failed"), timeout=timeout)


def test_upload_runs_the_detector_and_falls_back_to_hand_drawing_on_a_clip_without_a_cassette():
    with plain_server() as (url, temp):
        code, _, body = phone_upload(url, make_video(temp / "clip.mp4", frames=300, fps=10).read_bytes(),
                                     name="clip.mp4", token="")
        run_id = json.loads(body)["run_id"]
        settings = _wait_auto(url, run_id)
        auto = settings["auto_regions"]
        assert auto["hand_regions"] is True and auto["finished_utc"]
        assert (temp / "runs" / run_id / "original.mp4").exists()
        # boxes drawn by hand still analyse, and the Mac records that they were drawn by hand
        entry = phone_analysis(url, run_id, [{"position": "A", "rois": ROIS_A, "reaction_start_s": 2.0, "metadata": META}])
        assert entry["cassettes"][0]["status"] == "complete"
        assert entry["cassettes"][0]["regions_from"] == {"boxes": "drawn by hand", "start": "set by hand"}


def test_confirmed_automatic_boxes_are_recorded_as_automatic_and_pictures_are_served(monkeypatch):
    def fake_run(video, run_folder):
        work = Path(run_folder) / "auto" / "feedfeedfeed"
        work.mkdir(parents=True)
        ok, jpg = cv2.imencode(".jpg", np.zeros((20, 30, 3), np.uint8))
        (work / "overview.jpg").write_bytes(jpg.tobytes())
        (work / "A.jpg").write_bytes(jpg.tobytes())
        return {"status": "done", "detect_id": "feedfeedfeed", "hand_regions": False, "hand_start": [],
                "message": "Found 1 cassette.", "overview_picture": "overview.jpg",
                "cassettes": [{"position": "A", "rois": {n: list(r) for n, r in ROIS_A.items()},
                               "reaction_start_s": 2.1, "start_method": "the sample well getting wet",
                               "region_confidence": 0.9, "hand_reasons": [], "notes": [], "picture": "A.jpg"}]}
    monkeypatch.setattr(auto_detect, "run", fake_run)
    with plain_server() as (url, temp):
        code, _, body = phone_upload(url, make_video(temp / "clip.mp4", frames=300, fps=10).read_bytes(),
                                     name="clip.mp4", token="")
        run_id = json.loads(body)["run_id"]
        auto = _wait_auto(url, run_id)["auto_regions"]
        assert auto["status"] == "done" and auto["detect_id"] == "feedfeedfeed"
        code, headers, picture = status(f"{url}/api/m/runs/{run_id}/auto/feedfeedfeed/A.jpg")
        assert code == 200 and picture[:2] == b"\xff\xd8"
        assert status(f"{url}/api/m/runs/{run_id}/auto/feedfeedfeed/proposal.json")[0] == 400
        assert status(f"{url}/api/m/runs/{run_id}/auto/feedfeedfeed/B.jpg")[0] == 400
        entry = phone_analysis(url, run_id, [{"position": "A", "rois": auto["cassettes"][0]["rois"],
                                              "reaction_start_s": 2.1, "metadata": META}])
        cassette = entry["cassettes"][0]
        assert cassette["status"] == "complete"
        assert cassette["regions_from"]["boxes"] == "automatic, checked on the phone"
        assert cassette["regions_from"]["start"] == "automatic"
        assert cassette["regions_from"]["detection"] == "feedfeedfeed"
        moved = {**auto["cassettes"][0]["rois"], "test": [20, 21, 40, 10]}
        entry = phone_analysis(url, run_id, [{"position": "A", "rois": moved, "reaction_start_s": 2.1, "metadata": META}])
        assert entry["cassettes"][0]["regions_from"]["boxes"] == "drawn by hand"
        assert entry["cassettes"][0]["regions_from"]["start"] == "automatic"

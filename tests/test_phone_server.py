"""Exercise the operator upload/analysis path using a generated optical clip."""
import importlib.util
import io
import json
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("pilot_server_test", ROOT / "phone_capture" / "server.py")
server_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server_module)


@pytest.fixture
def local_server():
    with tempfile.TemporaryDirectory() as temp:
        server = server_module.PilotServer(("127.0.0.1", 0), Path(temp) / "runs")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        yield f"http://127.0.0.1:{server.server_port}", Path(temp)
        server.shutdown()
        server.server_close()


def test_upload_to_download_complete_without_disease_claim(local_server):
    url, temp = local_server
    clip = temp / "generated.avi"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 2, (160, 100))
    assert writer.isOpened()
    for i in range(80):
        frame = np.full((100, 160, 3), 200, dtype=np.uint8)
        frame[10:20, 10:30] = max(80, 200-i)
        frame[10:20, 50:70] = 100
        frame[50:70, 100:120] = 128
        writer.write(frame)
    writer.release()
    upload = Request(url + "/upload", data=clip.read_bytes(), method="POST",
                     headers={"X-Filename": clip.name})
    with urlopen(upload) as response:
        preview = json.load(response)
    assert (preview["width"], preview["height"]) == (160, 100)
    request = {"upload_id": preview["upload_id"],
               "rois": {"test": [10,10,20,10], "control": [50,10,20,10],
                        "background": [80,10,20,10], "grey": [100,50,20,20]},
               "endpoint_s": 30, "early_window_s": 10, "reaction_start_s": 0,
               "sample_hz": 1, "max_grey_drift_dn": 3,
               "metadata": {"run_id": "GENERATED-SOFTWARE-TEST", "assay": "Not an assay"}}
    with urlopen(Request(url + "/analyze", data=json.dumps(request).encode(), method="POST")) as response:
        job_id = json.load(response)["job_id"]
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        with urlopen(url + "/jobs/" + job_id) as response:
            job = json.load(response)
        if job["status"] != "running":
            break
        time.sleep(.05)
    assert job["status"] == "complete", job
    assert job["summary"]["scope"] == "optical_pilot_only_no_disease_diagnosis"
    assert job["summary"]["legacy_hcg_model_used"] is False
    with urlopen(url + job["outputs"]["trace_csv"]) as response:
        csv = response.read().decode()
    assert "test_contrast_dn" in csv
    with urlopen(url + job["outputs"]["run_bundle_zip"]) as response:
        with zipfile.ZipFile(io.BytesIO(response.read())) as bundle:
            assert {Path(name).name for name in bundle.namelist()} == {"trace.csv", "summary.json", "report.md"}
    # Correcting an ROI/time policy creates an auditable new result without
    # overwriting the completed analysis of the same original recording.
    request["early_window_s"] = 9
    with urlopen(Request(url + "/analyze", data=json.dumps(request).encode(), method="POST")) as response:
        retry_id = json.load(response)["job_id"]
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        with urlopen(url + "/jobs/" + retry_id) as response:
            retry = json.load(response)
        if retry["status"] != "running":
            break
        time.sleep(.05)
    assert retry["status"] == "complete", retry
    assert retry["outputs"]["trace_csv"] != job["outputs"]["trace_csv"]
    assert retry["summary"]["provenance"]["source_sha256"] == job["summary"]["provenance"]["source_sha256"]


def test_missing_upload_and_output_traversal_fail(local_server):
    url, _ = local_server
    with pytest.raises(HTTPError) as error:
        urlopen(Request(url + "/upload", data=b"bad", method="POST", headers={"X-Filename": "bad.txt"}))
    assert error.value.code == 400
    with pytest.raises(HTTPError) as error:
        urlopen(url + "/outputs/%2e%2e/requirements.txt")
    assert error.value.code == 404


def test_tcn_rejects_untrained_endpoint():
    from tcn_baseline import TCNForecaster
    with pytest.raises(ValueError, match="900-second"):
        TCNForecaster().predict(None, t_end=1200)

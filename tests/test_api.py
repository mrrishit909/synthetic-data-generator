from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from synth.api import app

AUTH = {"Authorization": "Bearer test-token"}


def test_studio_workflow(people: pd.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    with TestClient(app) as client:
        assert client.post("/api/scrub", json={"text": "x"}).status_code == 401
        assert client.post("/api/datasets", headers=AUTH, files={"file": ("x.txt", b"hi")}).status_code == 415
        assert client.post("/api/datasets", headers=AUTH, files={"file": ("x.csv", b"a,b\n1,2\n")}).status_code == 422
        up = client.post("/api/datasets", headers=AUTH, files={"file": ("people.csv", people.to_csv(index=False))}).json()
        assert up["profile"]["rows"] == 2000 and up["suggested_config"]["columns"]["ssn"]["role"] == "pii"
        config = {**up["suggested_config"], "epochs": 2, "rows": 300}
        bad = {**config, "epsilon": -1}
        assert client.post(f"/api/datasets/{up['id']}/runs", headers=AUTH, json=bad).status_code == 422
        assert client.post("/api/datasets/" + "0" * 32 + "/runs", headers=AUTH, json=config).status_code == 404
        run_id = client.post(f"/api/datasets/{up['id']}/runs", headers=AUTH, json=config).json()["run_id"]
        for _ in range(300):
            state = client.get(f"/api/runs/{run_id}", headers=AUTH).json()
            if state["status"] != "running":
                break
            time.sleep(0.2)
        assert state["status"] == "ready" and state["progress"] == 1.0 and state["report"]["dataset"]["synthetic_rows"] == 300
        csv = client.get(f"/api/runs/{run_id}/synthetic.csv", headers=AUTH)
        assert csv.status_code == 200 and csv.text.count("\n") == 301
        assert "Fidelity" in client.get(f"/api/runs/{run_id}/report.html", headers=AUTH).text
        assert client.get(f"/api/runs/{run_id}/secrets.txt", headers=AUTH).status_code == 404
        assert client.get("/api/runs/nope", headers=AUTH).status_code == 404

        failing = {**config, "columns": {**config["columns"], "ghost": {"role": "model"}}}
        failed_id = client.post(f"/api/datasets/{up['id']}/runs", headers=AUTH, json=failing).json()["run_id"]
        for _ in range(100):
            state = client.get(f"/api/runs/{failed_id}", headers=AUTH).json()
            if state["status"] != "running":
                break
            time.sleep(0.1)
        assert state["status"] == "failed" and "ghost" in state["error"]

        scrubbed = client.post("/api/scrub", headers=AUTH, json={"text": "Reach me at jo@corp.com or 813-555-0199."}).json()
        assert "jo@corp.com" not in scrubbed["text"] and scrubbed["replaced"] == {"email": 1, "phone": 1}
        assert client.delete(f"/api/datasets/{up['id']}", headers=AUTH).json() == {"status": "deleted"}
        assert client.delete(f"/api/datasets/{up['id']}", headers=AUTH).status_code == 404

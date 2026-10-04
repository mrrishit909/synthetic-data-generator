"""HTTP API for the studio: upload a table, get its profile and a suggested configuration, start a run, poll it,
download the synthetic table and the report. Uploaded tables hold private data: they stay on this server's disk
under DATA_DIR until deleted, and every route needs the bearer token."""
from __future__ import annotations

import asyncio
import hmac
import io
import json
import os
import re
import shutil
import uuid
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .pii import Mocker, ner_available, scrub_text
from .pipeline import RunConfig, run, suggest_config
from .profile import profile

MAX_BYTES = 50 * 1024 * 1024
app = FastAPI(title="Synthetic dataset generator")
RUNS: dict[str, dict[str, Any]] = {}          # ponytail: run status lives in memory; one process, lost on restart


def root() -> Path:
    return Path(os.environ.get("DATA_DIR", "runs"))


def auth(authorization: Annotated[str, Header()] = "") -> None:
    if not hmac.compare_digest(authorization.encode(), f"Bearer {os.environ['SYNTH_API_TOKEN']}".encode()):
        raise HTTPException(401, "missing or wrong API token")


Auth = Annotated[None, Depends(auth)]


def _dir(kind: str, ident: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", ident):
        raise HTTPException(404, f"no such {kind}")
    return root() / kind / ident


@app.post("/api/datasets")
async def upload(file: UploadFile, _: Auth) -> dict[str, Any]:
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(415, "upload a .csv file")
    content = await file.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES:
        raise HTTPException(413, "file larger than 50 MB")
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(422, f"could not read the CSV: {exc}") from exc
    if len(df) < 200 or df.shape[1] < 2:
        raise HTTPException(422, "need at least 200 rows and 2 columns")
    ident = uuid.uuid4().hex
    folder = _dir("datasets", ident)
    folder.mkdir(parents=True)
    (folder / "data.csv").write_bytes(content)
    prof = await asyncio.to_thread(profile, df)
    return {"id": ident, "filename": Path(file.filename or "").name, "profile": prof, "suggested_config": suggest_config(prof).model_dump(),
            "ner_available": ner_available()}


@app.delete("/api/datasets/{dataset_id}")
async def delete(dataset_id: str, _: Auth) -> dict[str, str]:
    folder = _dir("datasets", dataset_id)
    if not folder.exists():
        raise HTTPException(404, "no such dataset")
    shutil.rmtree(folder)
    return {"status": "deleted"}


def _work(run_id: str, csv: Path, config: RunConfig) -> None:
    state = RUNS[run_id]
    try:
        report = run(pd.read_csv(csv), config, _dir("results", run_id), lambda stage, share: state.update(stage=stage, progress=round(share, 3)))
        state.update(status="ready", report=report)
    except Exception as exc:            # the client must see "failed", not a run stuck on "running"
        state.update(status="failed", error=f"{type(exc).__name__}: {exc}"[:400])


@app.post("/api/datasets/{dataset_id}/runs", status_code=202)
async def start(dataset_id: str, config: RunConfig, _: Auth) -> dict[str, str]:
    csv = _dir("datasets", dataset_id) / "data.csv"
    if not csv.exists():
        raise HTTPException(404, "no such dataset")
    run_id = uuid.uuid4().hex
    RUNS[run_id] = {"status": "running", "stage": "queued", "progress": 0.0}
    task = asyncio.create_task(asyncio.to_thread(_work, run_id, csv, config))     # training is CPU work: off the event loop
    RUNS[run_id]["task"] = task
    return {"run_id": run_id}


@app.get("/api/runs/{run_id}")
async def status(run_id: str, _: Auth) -> dict[str, Any]:
    if run_id not in RUNS:
        saved = _dir("results", run_id) / "report.json"
        if not saved.exists():
            raise HTTPException(404, "no such run")
        return {"status": "ready", "progress": 1.0, "report": json.loads(saved.read_text())}
    return {k: v for k, v in RUNS[run_id].items() if k != "task"}


@app.get("/api/runs/{run_id}/{name}")
async def download(run_id: str, name: str, _: Auth) -> FileResponse:
    if name not in ("synthetic.csv", "report.html"):
        raise HTTPException(404, "no such file")
    path = _dir("results", run_id) / name
    if not path.exists():
        raise HTTPException(404, "not ready")
    return FileResponse(path, filename=name)


class Text(BaseModel):
    text: str = Field(max_length=200_000)


@app.post("/api/scrub")
async def scrub(body: Text, _: Auth) -> dict[str, Any]:
    """Mask personal identifiers in free text (patterns + named entities). Nothing is stored."""
    text, counts = await asyncio.to_thread(scrub_text, body.text, Mocker())
    return {"text": text, "replaced": counts, "ner_available": ner_available()}


_dist = Path(__file__).resolve().parent.parent / "web" / "dist"
if _dist.exists():  # pragma: no cover - only in the built image
    app.mount("/", StaticFiles(directory=_dist, html=True), name="web")

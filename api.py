"""
api.py — thin FastAPI wrapper over the existing engine (src/). No detection,
evidence, or diagnosis logic lives here: every endpoint reads a committed
data/*.json file as-is or calls an existing src/ function directly.

Run from the repo root: uvicorn api:app --reload --port 8000
"""

import io
import json
import os
from typing import Optional

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.analytics_tools import add_derived_columns, invalidate_cache
from src.config import (
    DETECTION_SUMMARY_PATH,
    DIAGNOSES_PATH,
    EVIDENCE_PACKS_PATH,
    INCIDENTS_PATH,
    UPLOAD_DETECTION_SUMMARY_PATH,
    UPLOAD_DIR,
    UPLOAD_EVIDENCE_PACKS_PATH,
    UPLOAD_INCIDENTS_PATH,
    UPLOAD_INJECTED_VS_DETECTED_PATH,
    UPLOAD_ANOMALIES_PATH,
    UPLOAD_TRANSACTIONS_PATH,
)
from src.detection import run_detection_pipeline
from src.evidence import build_all_evidence_packs
from src.llm_diagnosis import answer_question, diagnose_incident

app = FastAPI(title="txn-anomaly-assistant API")

# src.llm_diagnosis already calls load_dotenv() on import (line 41), so
# GEMINI_API_KEY is in os.environ by the time this module finishes importing.
_allowed_origins = ["http://localhost:3000"]
if os.environ.get("FRONTEND_ORIGIN"):
    _allowed_origins.append(os.environ["FRONTEND_ORIGIN"])

# FRONTEND_ORIGIN only covers one exact string (production). Vercel preview
# deployments each get a unique per-deploy subdomain
# (riskline-frontend-<hash>-<team>.vercel.app), so they need a pattern match
# instead of an exact one. Scoped to this project's own preview subdomains,
# not all of vercel.app.
_PREVIEW_ORIGIN_REGEX = r"^https://riskline-frontend(-[a-zA-Z0-9]+)*\.vercel\.app$"

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_origin_regex=_PREVIEW_ORIGIN_REGEX,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Dataset selector: disambiguates incidents that share IDs (I-001, I-002, ...)
# between the committed built-in demo and a live-uploaded run, without
# touching how src/detection.py assigns those IDs.
_DATASET_PATHS = {
    "built_in": {
        "incidents": INCIDENTS_PATH,
        "evidence": EVIDENCE_PACKS_PATH,
        "diagnoses": DIAGNOSES_PATH,
        "summary": DETECTION_SUMMARY_PATH,
    },
    "upload": {
        "incidents": UPLOAD_INCIDENTS_PATH,
        "evidence": UPLOAD_EVIDENCE_PACKS_PATH,
        "diagnoses": None,  # never precomputed for an uploaded run
        "summary": UPLOAD_DETECTION_SUMMARY_PATH,
    },
}


def _dataset_paths(dataset: str) -> dict:
    if dataset not in _DATASET_PATHS:
        raise HTTPException(400, f"dataset must be one of {list(_DATASET_PATHS)}")
    return _DATASET_PATHS[dataset]


def _read_json(path: Optional[str]):
    if path is None or not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _find_by_incident_id(items: Optional[list], incident_id: str) -> Optional[dict]:
    for item in items or []:
        if item.get("incident_id") == incident_id:
            return item
    return None


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/overview")
def get_overview(dataset: str = "built_in"):
    paths = _dataset_paths(dataset)
    summary = _read_json(paths["summary"])
    incidents = _read_json(paths["incidents"])
    if summary is None or incidents is None:
        raise HTTPException(
            404,
            f"no data for dataset={dataset!r}"
            + (" — run POST /api/upload first" if dataset == "upload" else ""),
        )
    return {
        "detection_summary": summary,
        "incidents": incidents,
        "gemini_configured": bool(os.environ.get("GEMINI_API_KEY")),
    }


@app.get("/api/incidents")
def list_incidents(dataset: str = "built_in"):
    paths = _dataset_paths(dataset)
    incidents = _read_json(paths["incidents"])
    if incidents is None:
        raise HTTPException(404, f"no incidents for dataset={dataset!r}")
    return incidents


@app.get("/api/incidents/{incident_id}/evidence")
def get_evidence(incident_id: str, dataset: str = "built_in"):
    paths = _dataset_paths(dataset)
    pack = _find_by_incident_id(_read_json(paths["evidence"]), incident_id)
    if pack is None:
        raise HTTPException(404, f"no evidence pack for incident_id={incident_id!r} (dataset={dataset!r})")
    return pack


@app.get("/api/incidents/{incident_id}/diagnosis")
def get_diagnosis(incident_id: str, dataset: str = "built_in"):
    paths = _dataset_paths(dataset)
    diagnosis = _find_by_incident_id(_read_json(paths["diagnoses"]), incident_id)
    if diagnosis is None:
        raise HTTPException(404, f"no precomputed diagnosis for incident_id={incident_id!r} (dataset={dataset!r})")
    return diagnosis


class DiagnoseRequest(BaseModel):
    use_llm: bool = True


@app.post("/api/incidents/{incident_id}/diagnose")
def post_diagnose(incident_id: str, body: DiagnoseRequest = DiagnoseRequest(), dataset: str = "built_in"):
    paths = _dataset_paths(dataset)
    if not os.path.exists(paths["evidence"]):
        raise HTTPException(404, f"no evidence packs for dataset={dataset!r}")
    try:
        return diagnose_incident(incident_id, use_llm=body.use_llm, evidence_pack_path=paths["evidence"])
    except ValueError as exc:
        raise HTTPException(404, str(exc))


class AskRequest(BaseModel):
    question: str
    use_llm: bool = True


@app.post("/api/incidents/{incident_id}/ask")
def post_ask(incident_id: str, body: AskRequest, dataset: str = "built_in"):
    paths = _dataset_paths(dataset)
    if not os.path.exists(paths["evidence"]):
        raise HTTPException(404, f"no evidence packs for dataset={dataset!r}")
    try:
        return answer_question(incident_id, body.question, use_llm=body.use_llm, evidence_pack_path=paths["evidence"])
    except ValueError as exc:
        raise HTTPException(404, str(exc))


@app.post("/api/upload")
async def post_upload(file: UploadFile = File(...)):
    raw = await file.read()
    df = pd.read_csv(io.BytesIO(raw))
    if df["card_present_flag"].dtype == object:
        df["card_present_flag"] = df["card_present_flag"].map(
            {"True": True, "False": False, True: True, False: False}
        )
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    os.makedirs(UPLOAD_DIR, exist_ok=True)
    df.to_parquet(UPLOAD_TRANSACTIONS_PATH, index=False)  # raw schema, same shape as transactions.parquet
    invalidate_cache()  # drop any cached built-in dataframe before evidence.py re-reads by path

    # load_transactions() normally adds these on read; run_detection_pipeline takes a
    # dataframe directly, so this in-memory copy needs the same enrichment applied.
    enriched_df = add_derived_columns(df)
    result = run_detection_pipeline(enriched_df, ground_truth=None)

    with open(UPLOAD_ANOMALIES_PATH, "w") as f:
        json.dump(result["anomalies"], f, indent=2, default=str)
    with open(UPLOAD_INCIDENTS_PATH, "w") as f:
        json.dump(result["incidents"], f, indent=2, default=str)
    with open(UPLOAD_INJECTED_VS_DETECTED_PATH, "w") as f:
        json.dump(result["injected_vs_detected"], f, indent=2, default=str)
    with open(UPLOAD_DETECTION_SUMMARY_PATH, "w") as f:
        json.dump(result["detection_summary"], f, indent=2, default=str)

    packs, evidence_warnings = build_all_evidence_packs(
        transactions_path=UPLOAD_TRANSACTIONS_PATH,
        incidents_path=UPLOAD_INCIDENTS_PATH,
        anomalies_path=UPLOAD_ANOMALIES_PATH,
        ivd_path=UPLOAD_INJECTED_VS_DETECTED_PATH,
    )
    with open(UPLOAD_EVIDENCE_PACKS_PATH, "w") as f:
        json.dump(packs, f, indent=2, default=str)

    return {
        "status": "ok",
        "pipeline_steps": [
            {"step": "File validated", "done": True},
            {"step": "Detect anomalies", "done": True},
            {"step": "Group incidents", "done": True},
            {"step": "Build evidence", "done": True},
            {"step": "Jerry ready", "done": True},
        ],
        "counts": {
            "rows": len(df),
            "segment_anomalies": len(result["anomalies"]),
            "incidents": len(result["incidents"]),
        },
        "incidents": result["incidents"],
        "detection_summary": result["detection_summary"],
        "evidence_warnings": evidence_warnings,
    }

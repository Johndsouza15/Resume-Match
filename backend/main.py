"""
backend/main.py

FastAPI service that exposes the existing, UNMODIFIED model code
(src/predict.py -> predict(resume, job_description)) over HTTP so a React
frontend can use it.

Run from the project root:
    uvicorn backend.main:app --reload --port 8000
"""

import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock

# Make the project root importable so `from src.predict import predict` works
# exactly as it does for the original Streamlit app and the pytest suite.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from src.predict import load_artifacts, predict  # model code: not modified
from src.parser import extract_text_from_pdf
from typing import Optional

MAX_PDF_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_TEXT_CHARS = 100_000
FRONTEND_DIST = Path(PROJECT_ROOT) / "frontend" / "dist"
SAMPLES_PATH = os.path.join(os.path.dirname(__file__), "samples.json")
METADATA_PATH = os.path.join(PROJECT_ROOT, "models", "model_metadata.json")
# The cached sklearn pipeline and classifier are shared by all requests.
PREDICTION_LOCK = Lock()
CORS_ORIGINS = [
    origin.strip().rstrip("/")
    for origin in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the trained model once at startup instead of on the first request.
    load_artifacts()
    yield


app = FastAPI(title="CampusPe Resume-Job Suitability API", version="1.0.0", lifespan=lifespan)

# Dev origins for the Vite server. In production the built React app is served
# from this same server (see bottom of file), so CORS is not needed there.
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class PredictRequest(BaseModel):
    resume_text: str = Field(default="", max_length=MAX_TEXT_CHARS)
    job_description: str = Field(default="", max_length=MAX_TEXT_CHARS)


def _run_prediction(resume_text: str, job_description: str) -> dict:
    try:
        with PREDICTION_LOCK:
            return predict(resume_text, job_description)
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="The prediction model is unavailable.")
    except Exception as exc:  # never leak a stack trace to the client
        raise HTTPException(status_code=500, detail=f"Prediction failed: {type(exc).__name__}")


@app.get("/api/health")
def health():
    try:
        load_artifacts()
        return {"status": "ok", "model_loaded": True}
    except Exception:
        return {
            "status": "degraded",
            "model_loaded": False,
            "detail": "The prediction model is unavailable.",
        }


@app.get("/api/model-info")
def model_info():
    """Small, safe subset of models/model_metadata.json for display in the UI."""
    if not os.path.exists(METADATA_PATH):
        raise HTTPException(status_code=404, detail="model_metadata.json not found")
    with open(METADATA_PATH, encoding="utf-8") as fh:
        meta = json.load(fh)
    return {
        "champion_model": meta.get("champion_model"),
        "feature_count": meta.get("feature_count"),
        "train_samples": meta.get("train_samples"),
        "test_samples": meta.get("test_samples"),
        "dataset_used": meta.get("dataset_used"),
        "test_metrics": meta.get("champion_test_metrics"),
    }


@app.get("/api/samples")
def samples():
    with open(SAMPLES_PATH, encoding="utf-8") as fh:
        return json.load(fh)


@app.post("/api/predict")
def predict_text(req: PredictRequest):
    """Resume as plain text + job description as plain text."""
    return _run_prediction(req.resume_text, req.job_description)


@app.post("/api/predict/pdf")
async def predict_pdf(
    resume_pdf: Optional[UploadFile] = File(default=None),
    job_description_pdf: Optional[UploadFile] = File(default=None),
    resume_text: str = Form(default="", max_length=MAX_TEXT_CHARS),
    job_description: str = Form(default="", max_length=MAX_TEXT_CHARS),
):
    """Accept text or PDF for the resume and job description through one prediction workflow."""
    if resume_pdf is None and not resume_text.strip():
        raise HTTPException(status_code=422, detail="A resume text or resume PDF is required.")
    if job_description_pdf is None and not job_description.strip():
        raise HTTPException(status_code=422, detail="A job description text or job description PDF is required.")

    async def extract_pdf(upload: UploadFile, label: str) -> str:
        try:
            filename = (upload.filename or "").lower()
            if not filename.endswith(".pdf"):
                raise HTTPException(status_code=415, detail=f"{label} must be a PDF file.")
            data = await upload.read(MAX_PDF_BYTES + 1)
            if len(data) > MAX_PDF_BYTES:
                raise HTTPException(status_code=413, detail=f"{label} is larger than the 5 MB limit.")
            if not data.startswith(b"%PDF"):
                raise HTTPException(status_code=415, detail=f"{label} is not a valid PDF.")

            text = await run_in_threadpool(extract_text_from_pdf, data)
            if text.startswith("[PDF_EXTRACTION_ERROR"):
                raise HTTPException(status_code=422, detail=f"Could not read the {label.lower()} PDF (corrupt or encrypted).")
            if not text.strip():
                raise HTTPException(
                    status_code=422,
                    detail=f"No extractable text found in the {label.lower()} PDF. It may be scanned or image-only.",
                )
            if len(text) > MAX_TEXT_CHARS:
                raise HTTPException(
                    status_code=413,
                    detail=f"Extracted text from the {label.lower()} PDF exceeds the 100,000 character limit.",
                )
            return text
        finally:
            await upload.close()

    resume_source = resume_text.strip()
    if resume_pdf is not None:
        resume_source = await extract_pdf(resume_pdf, "Resume")

    jd_source = job_description.strip()
    jd_chars = len(jd_source)
    if job_description_pdf is not None:
        jd_source = await extract_pdf(job_description_pdf, "Job description")
        jd_chars = len(jd_source)

    result = await run_in_threadpool(_run_prediction, resume_source, jd_source)
    if resume_pdf is not None:
        result["extracted_resume_chars"] = len(resume_source)
    result["extracted_job_description_chars"] = jd_chars
    return result


if FRONTEND_DIST.is_dir():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not found")
        requested_file = (FRONTEND_DIST / full_path).resolve()
        try:
            requested_file.relative_to(FRONTEND_DIST.resolve())
        except ValueError:
            requested_file = FRONTEND_DIST / "index.html"
        if full_path and requested_file.is_file():
            return FileResponse(requested_file)
        return FileResponse(FRONTEND_DIST / "index.html")
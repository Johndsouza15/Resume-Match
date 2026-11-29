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
from datetime import datetime, timezone
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

# Make the project root importable so `from src.predict import predict` works
# exactly as it does for the original Streamlit app and the pytest suite.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.predict import load_artifacts, predict  # model code: not modified
from src.parser import extract_text_from_pdf
from backend.auth import (
    consume_reset_token,
    create_reset_token,
    create_session_token,
    get_current_user,
    hash_password,
    init_auth_db,
    normalize_email,
    send_reset_email,
    validate_password,
    verify_password,
)
import sqlite3
from typing import Optional

MAX_PDF_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_TEXT_CHARS = 100_000
FRONTEND_DIST = os.path.join(PROJECT_ROOT, "frontend", "dist")
SAMPLES_PATH = os.path.join(os.path.dirname(__file__), "samples.json")
METADATA_PATH = os.path.join(PROJECT_ROOT, "models", "model_metadata.json")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the trained model once at startup instead of on the first request.
    load_artifacts()
    init_auth_db()
    from backend.auth import _connect
    with _connect() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO users (name, email, password_hash, theme, created_at) "
            "VALUES (?, ?, ?, 'light', ?)",
            ("Demo User", "demo@example.com", hash_password("Demo1234"),
             datetime.now(timezone.utc).isoformat()),
        )
    yield


app = FastAPI(title="CampusPe Resume-Job Suitability API", version="1.0.0", lifespan=lifespan)

# Dev origins for the Vite server. In production the built React app is served
# from this same server (see bottom of file), so CORS is not needed there.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    resume_text: str = Field(default="", max_length=MAX_TEXT_CHARS)
    job_description: str = Field(default="", max_length=MAX_TEXT_CHARS)


class LoginRequest(BaseModel):
    email: str
    password: str


class SignupRequest(BaseModel):
    name: str = Field(min_length=2, max_length=100)
    email: str
    password: str


class ForgotPasswordRequest(BaseModel):
    email: str


class ResetPasswordRequest(BaseModel):
    token: str
    password: str


class ThemeRequest(BaseModel):
    theme: str


def _run_prediction(resume_text: str, job_description: str) -> dict:
    try:
        return predict(resume_text, job_description)
    except FileNotFoundError as exc:  # model artifacts missing
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:  # never leak a stack trace to the client
        raise HTTPException(status_code=500, detail=f"Prediction failed: {type(exc).__name__}")


@app.post("/api/auth/signup")
def signup(req: SignupRequest):
    email = normalize_email(req.email)
    if "@" not in email or "." not in email:
        raise HTTPException(status_code=422, detail="Enter a valid email address.")
    password_error = validate_password(req.password)
    if password_error:
        raise HTTPException(status_code=422, detail=password_error)
    from backend.auth import _connect
    with _connect() as conn:
        existing = conn.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
        if existing:
            raise HTTPException(status_code=409, detail="An account already exists for this email.")
        cursor = conn.execute(
            "INSERT INTO users (name, email, password_hash, theme, created_at) VALUES (?, ?, ?, 'light', ?)",
            (req.name.strip(), email, hash_password(req.password), datetime.now(timezone.utc).isoformat()),
        )
        user_id = cursor.lastrowid
    token = create_session_token(user_id, email)
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {"id": user_id, "name": req.name.strip(), "email": email, "theme": "light"},
    }


@app.post("/api/auth/login")
def login(req: LoginRequest):
    email = normalize_email(req.email)
    from backend.auth import _connect
    with _connect() as conn:
        row = conn.execute(
            "SELECT id, name, email, password_hash, theme FROM users WHERE email = ?", (email,)
        ).fetchone()
    if not row or not verify_password(req.password, row["password_hash"]):
        raise HTTPException(status_code=401, detail="Incorrect email or password.")
    token = create_session_token(row["id"], row["email"])
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "id": row["id"],
            "name": row["name"],
            "email": row["email"],
            "theme": row["theme"],
        },
    }


@app.post("/api/auth/logout")
def logout(user=Depends(get_current_user)):
    return {"status": "ok"}


@app.get("/api/auth/me")
def me(user=Depends(get_current_user)):
    return {"user": user}


@app.patch("/api/auth/theme")
def update_theme(req: ThemeRequest, user=Depends(get_current_user)):
    if req.theme not in ("light", "dark"):
        raise HTTPException(status_code=422, detail="Theme must be light or dark.")
    from backend.auth import _connect
    with _connect() as conn:
        conn.execute("UPDATE users SET theme = ? WHERE id = ?", (req.theme, user["id"]))
    return {"theme": req.theme}


@app.post("/api/auth/forgot-password")
def forgot_password(req: ForgotPasswordRequest):
    email = normalize_email(req.email)
    from backend.auth import _connect
    with _connect() as conn:
        row = conn.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
    if row:
        token = create_reset_token(row["id"])
        frontend_url = os.getenv("FRONTEND_URL", "http://127.0.0.1:8001")
        reset_link = f"{frontend_url}/reset-password/{token}"
        try:
            send_reset_email(email, reset_link)
        except Exception:
            pass
    return {"message": "If an account exists for that email, a reset link has been sent."}


@app.post("/api/auth/reset-password")
def reset_password(req: ResetPasswordRequest):
    password_error = validate_password(req.password)
    if password_error:
        raise HTTPException(status_code=422, detail=password_error)
    if not consume_reset_token(req.token, hash_password(req.password)):
        raise HTTPException(status_code=400, detail="This reset link is invalid or has expired.")
    return {"message": "Your password has been reset. You can now sign in."}


@app.get("/api/health")
def health():
    try:
        load_artifacts()
        return {"status": "ok", "model_loaded": True}
    except Exception as exc:
        return {"status": "degraded", "model_loaded": False, "detail": str(exc)}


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
def predict_text(req: PredictRequest, user=Depends(get_current_user)):
    """Resume as plain text + job description as plain text."""
    return _run_prediction(req.resume_text, req.job_description)


@app.post("/api/predict/pdf")
async def predict_pdf(
    resume_pdf: Optional[UploadFile] = File(default=None),
    job_description_pdf: Optional[UploadFile] = File(default=None),
    resume_text: str = Form(default="", max_length=MAX_TEXT_CHARS),
    job_description: str = Form(default="", max_length=MAX_TEXT_CHARS),
    user=Depends(get_current_user),
):
    """Accept text or PDF for the resume and job description through one prediction workflow."""
    if resume_pdf is None and not resume_text.strip():
        raise HTTPException(status_code=422, detail="A resume text or resume PDF is required.")
    if job_description_pdf is None and not job_description.strip():
        raise HTTPException(status_code=422, detail="A job description text or job description PDF is required.")

    async def extract_pdf(upload: UploadFile, label: str) -> str:
        filename = (upload.filename or "").lower()
        if not filename.endswith(".pdf"):
            raise HTTPException(status_code=415, detail=f"{label} must be a PDF file.")
        data = await upload.read(MAX_PDF_BYTES + 1)
        if len(data) > MAX_PDF_BYTES:
            raise HTTPException(status_code=413, detail=f"{label} is larger than the 5 MB limit.")
        if not data.startswith(b"%PDF"):
            raise HTTPException(status_code=415, detail=f"{label} is not a valid PDF.")

        text = extract_text_from_pdf(data)
        if text.startswith("[PDF_EXTRACTION_ERROR"):
            raise HTTPException(status_code=422, detail=f"Could not read the {label.lower()} PDF (corrupt or encrypted).")
        if not text.strip():
            raise HTTPException(
                status_code=422,
                detail=f"No extractable text found in the {label.lower()} PDF. It may be scanned or image-only.",
            )
        return text

    resume_source = resume_text.strip()
    if resume_pdf is not None:
        resume_source = await extract_pdf(resume_pdf, "Resume")

    jd_source = job_description.strip()
    jd_chars = len(jd_source)
    if job_description_pdf is not None:
        jd_source = await extract_pdf(job_description_pdf, "Job description")
        jd_chars = len(jd_source)

    result = _run_prediction(resume_source, jd_source)
    if resume_pdf is not None:
        result["extracted_resume_chars"] = len(resume_source)
    result["extracted_job_description_chars"] = jd_chars
    return result


# Serve the production React build (if present) from the same server.
if os.path.isdir(FRONTEND_DIST):
    app.mount("/assets", StaticFiles(directory=os.path.join(FRONTEND_DIST, "assets")), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not found")
        candidate = os.path.join(FRONTEND_DIST, full_path)
        if full_path and os.path.isfile(candidate):
            return FileResponse(candidate)
        return FileResponse(os.path.join(FRONTEND_DIST, "index.html"))

FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"

if FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        file_path = FRONTEND_DIST / full_path
        if full_path and file_path.is_file():
            return FileResponse(file_path)
        return FileResponse(FRONTEND_DIST / "index.html")
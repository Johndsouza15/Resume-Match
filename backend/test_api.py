"""API tests. Run from project root:  python -m pytest backend/test_api.py -q"""

import io
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest
from fastapi.testclient import TestClient
from reportlab.pdfgen import canvas

from backend.main import app
from src.predict import predict

SAMPLES = json.load(open(os.path.join(os.path.dirname(__file__), "samples.json"), encoding="utf-8"))
REQUIRED_KEYS = {
    "matching_score", "suitability", "matched_skills", "missing_mandatory_requirements",
    "experience_assessment", "qualification_assessment", "prediction_explanation",
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        login = c.post("/api/auth/login", json={
            "email": "demo@example.com",
            "password": "Demo1234",
        })
        assert login.status_code == 200
        c.headers.update({"Authorization": f"Bearer {login.json()['access_token']}"})
        yield c


def test_login_rejects_bad_credentials(client):
    r = client.post("/api/auth/login", json={
        "email": "demo@example.com",
        "password": "wrong-password",
    })
    assert r.status_code == 401


def test_prediction_requires_authentication():
    with TestClient(app) as c:
        r = c.post("/api/predict", json={"resume_text": "Python", "job_description": "Python"})
        assert r.status_code == 401


def test_profile_and_theme(client):
    r = client.get("/api/auth/me")
    assert r.status_code == 200
    assert r.json()["user"]["email"] == "demo@example.com"
    r = client.patch("/api/auth/theme", json={"theme": "dark"})
    assert r.status_code == 200
    assert r.json()["theme"] == "dark"


def make_pdf(lines):
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    y = 800
    for line in lines:
        c.drawString(40, y, line)
        y -= 16
    c.save()
    return buf.getvalue()


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_model_info(client):
    r = client.get("/api/model-info")
    assert r.status_code == 200 and r.json()["champion_model"]


def test_samples(client):
    r = client.get("/api/samples")
    assert r.status_code == 200 and len(r.json()) == 4


@pytest.mark.parametrize("sample", SAMPLES, ids=[s["id"] for s in SAMPLES])
def test_api_matches_model_exactly(client, sample):
    """The API must return exactly what the untouched predict() returns."""
    r = client.post("/api/predict", json={
        "resume_text": sample["resume"], "job_description": sample["job_description"]})
    assert r.status_code == 200
    body = r.json()
    assert REQUIRED_KEYS <= body.keys()
    assert body == predict(sample["resume"], sample["job_description"])


def test_empty_inputs_return_unsuitable_not_error(client):
    r = client.post("/api/predict", json={"resume_text": "", "job_description": ""})
    assert r.status_code == 200
    assert r.json()["experience_assessment"]["status"] == "information_missing"


def test_oversized_text_rejected(client):
    r = client.post("/api/predict", json={"resume_text": "x" * 100_001, "job_description": "y"})
    assert r.status_code == 422


def test_pdf_upload_works(client):
    pdf = make_pdf([
        "Jane Doe | jane@example.com",
        "TECHNICAL SKILLS: Python, SQL, Machine Learning, Docker, Git",
        "EXPERIENCE: ML Engineer (3 years)",
        "EDUCATION: MCA (Master of Computer Applications)",
    ])
    jd = "MANDATORY REQUIREMENTS: Minimum 2 years. Mandatory Core Competencies: Python, SQL, Machine Learning. Minimum MCA or B.Tech."
    r = client.post("/api/predict/pdf", files={"resume_pdf": ("r.pdf", pdf, "application/pdf")},
                    data={"job_description": jd})
    assert r.status_code == 200
    body = r.json()
    assert REQUIRED_KEYS <= body.keys()
    assert "Python" in body["matched_skills"] or "python" in [s.lower() for s in body["matched_skills"]]
    assert body["extracted_resume_chars"] > 0


def test_non_pdf_rejected(client):
    r = client.post("/api/predict/pdf", files={"resume_pdf": ("r.pdf", b"hello world", "application/pdf")},
                    data={"job_description": "x"})
    assert r.status_code == 415


def test_corrupt_pdf_rejected(client):
    r = client.post("/api/predict/pdf", files={"resume_pdf": ("r.pdf", b"%PDF-1.4 garbage", "application/pdf")},
                    data={"job_description": "x"})
    assert r.status_code == 422


def test_blank_pdf_rejected(client):
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    c.showPage()
    c.save()
    r = client.post("/api/predict/pdf", files={"resume_pdf": ("r.pdf", buf.getvalue(), "application/pdf")},
                    data={"job_description": "x"})
    assert r.status_code == 422


def test_pdf_too_large(client):
    big = b"%PDF-1.4" + b"0" * (5 * 1024 * 1024 + 10)
    r = client.post("/api/predict/pdf", files={"resume_pdf": ("r.pdf", big, "application/pdf")},
                    data={"job_description": "x"})
    assert r.status_code == 413


def test_jd_pdf_upload_works(client):
    jd_pdf = make_pdf([
        "SOFTWARE DEVELOPER",
        "Minimum 2 years experience.",
        "Mandatory Core Competencies: Python, SQL.",
        "Educational Qualification: BE / B.Tech / M.Tech / ME / MCA",
    ])
    resume_pdf = make_pdf([
        "MCA student",
        "TECHNICAL SKILLS: Python, SQL",
    ])
    r = client.post(
        "/api/predict/pdf",
        files={
            "resume_pdf": ("resume.pdf", resume_pdf, "application/pdf"),
            "job_description_pdf": ("jd.pdf", jd_pdf, "application/pdf"),
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["qualification_assessment"]["status"] == "confirmed_match"
    assert body["experience_assessment"]["candidate_experience_years"] is None
    assert body["extracted_job_description_chars"] > 0


def test_text_resume_with_jd_pdf_works(client):
    jd_pdf = make_pdf(["PYTHON DEVELOPER", "Mandatory Core Competencies: Python"])
    r = client.post(
        "/api/predict/pdf",
        data={"resume_text": "Python developer with SQL skills.", "job_description": ""},
        files={"job_description_pdf": ("jd.pdf", jd_pdf, "application/pdf")},
    )
    assert r.status_code == 200

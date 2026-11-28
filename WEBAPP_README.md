# Web App: React frontend + FastAPI backend

The Python model (`src/`, `models/`) is **unchanged**. The backend imports
`src.predict.predict` directly; the React app talks to the backend over HTTP.

```
React (frontend/, Vite)  ──/api──▶  FastAPI (backend/main.py)  ──▶  src.predict.predict()  ──▶  models/*.joblib
```

## Requirements
Python 3.10+ and Node.js 18+.

## One-time setup
```bash
pip install -r requirements.txt -r backend/requirements.txt
cd frontend && npm install && cd ..
```

## Option A: development (hot reload), two terminals
```bash
# terminal 1 (project root)
uvicorn backend.main:app --reload --port 8000

# terminal 2
cd frontend && npm run dev          # open http://localhost:5173
```

## Option B: production-style, one server
```bash
cd frontend && npm run build && cd ..
uvicorn backend.main:app --port 8000   # open http://localhost:8000
```
FastAPI serves the built React app and the API from the same port.

## API
| Method | Path | Body | Purpose |
|---|---|---|---|
| GET | `/api/health` | none | model loaded? |
| GET | `/api/model-info` | none | champion model + test metrics |
| GET | `/api/samples` | none | 4 sample resume/JD pairs |
| POST | `/api/predict` | JSON `{resume_text, job_description}` | predict from text |
| POST | `/api/predict/pdf` | multipart `resume_pdf`, `job_description` | predict from PDF |

Response = the exact dict returned by `predict()` (PDF route adds `extracted_resume_chars`).
Interactive docs: http://localhost:8000/docs

Errors: 413 PDF > 5 MB · 415 not a PDF · 422 unreadable/blank/scanned PDF or text > 100k chars · 503 model files missing.

## Authentication

The app stores accounts in a lightweight SQLite database (`auth.db`). Passwords use PBKDF2-SHA256 with a unique per-user salt. Sessions use signed bearer tokens. The prediction endpoints require a valid bearer token.

For local setup, copy `.env.example` to `.env` and set at least `AUTH_SECRET` to a long random value. A demo account is available for local use:

- Email: `demo@example.com`
- Password: `Demo1234`

Password reset email delivery is optional. Set `SMTP_HOST`, `SMTP_PORT`, `SMTP_USE_TLS`, `SMTP_USERNAME`, `SMTP_PASSWORD`, `SMTP_FROM`, and `FRONTEND_URL` to enable reset emails. If SMTP is not configured, the API does not disclose account existence and reset delivery is unavailable until email configuration is supplied.

## Tests
```bash
python -m pytest            # original model tests (9)
python -m pytest backend    # API tests (14)
```

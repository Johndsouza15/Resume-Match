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
python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000

# terminal 2
cd frontend
npm run dev
```
Open http://localhost:5173. Vite proxies `/api` to `http://127.0.0.1:8000`.
Set `VITE_BACKEND_URL` to override that local proxy target.

## Option B: production-style, one server
```bash
cd frontend
npm run build
cd ..
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```
FastAPI serves the built React app and the API from the same origin. Leave
`VITE_API_BASE_URL` unset or empty for this deployment.

For a separately hosted frontend, set `VITE_API_BASE_URL` to the deployed
backend origin before building (for example `https://api.example.com`), and set
the backend's `CORS_ORIGINS` environment variable to the exact deployed
frontend origin (for example `https://matcher.example.com`). Do not use a
visitor's `localhost` URL as a production API address.

## API
| Method | Path | Body | Purpose |
|---|---|---|---|
| GET | `/api/health` | none | model loaded? |
| GET | `/api/model-info` | none | champion model + test metrics |
| GET | `/api/samples` | none | 4 sample resume/JD pairs |
| POST | `/api/predict` | JSON `{resume_text, job_description}` | predict from text |
| POST | `/api/predict/pdf` | multipart resume/JD text or PDF | predict from text and/or PDF |

Response = the exact dict returned by `predict()` (PDF route adds `extracted_resume_chars`).
Interactive docs: http://localhost:8000/docs

Errors: 413 PDF > 5 MB or extracted text > 100k chars · 415 not a PDF · 422
unreadable/blank/scanned PDF or invalid text · 503 model files missing.

## Access and theme

The matcher opens directly without an account. The listed API endpoints are public.
The light/dark theme selection is stored in browser `localStorage` and works
independently of an account or backend database.

## Tests
```bash
python -m pytest
```

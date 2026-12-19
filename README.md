# Deen Frame

A web app that turns a source clip into a short vertical video with an AI-written script,
narration, subtitles and publishing metadata. First focus: Islamic educational and response
videos grounded in Quran and Sahih al-Bukhari / Sahih Muslim.

Core rule: AI drafts within validated limits, the user reviews and approves, and
deterministic software (Remotion + FFmpeg) renders the video.

## Status

- [x] Phase 1: backend skeleton (FastAPI, PostgreSQL, Project model, OutputSpec, CRUD)
- [ ] Phase 1: frontend project screen
- [ ] Phase 2: media upload and inspection

## Run the backend (Windows PowerShell)

Needs Python 3.11+ and Docker Desktop.

```powershell
# 1. start the database (from the repo root)
docker compose up -d

# 2. set up Python (from backend/)
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env

# 3. run the API
uvicorn app.main:app --reload
```

Then open:
- http://localhost:8000/api/health  (should say database: ok)
- http://localhost:8000/docs  (try the endpoints in the browser)

## Run the tests

```powershell
cd backend
pytest
```

The tests use an in-memory SQLite database, so Docker is not needed for them.

## Folder layout

```
backend/    FastAPI app (flat on purpose: config, database, models, schemas, routes)
db/         database setup SQL
docker-compose.yml   PostgreSQL + pgvector
```

# Deen Frame

A web app that turns a source clip into a short vertical video with an AI-written script,
narration, subtitles and publishing metadata. First focus: Islamic educational and response
videos grounded in Quran and Sahih al-Bukhari / Sahih Muslim.

Core rule: AI drafts within validated limits, the user reviews and approves, and
deterministic software renders the video.

## Status

- [x] Phase 1: backend skeleton (FastAPI, Supabase PostgreSQL, Project model, OutputSpec, CRUD)
- [ ] Engine: clip -> transcript -> script -> narration -> rendered video (in progress)
- [ ] Frontend (kept minimal until the engine works)

## Run the backend (Windows PowerShell)

Needs Python 3.11+ and a Supabase project.

```powershell
# 1. in the Supabase SQL editor, run db/enable_pgvector.sql once

# 2. set up Python (from backend/)
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env      # then paste your Supabase DATABASE_URL into .env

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

The tests use an in-memory SQLite database, so they never touch Supabase.

## Folder layout

```
backend/    FastAPI app (flat on purpose: config, database, models, schemas, routes)
db/         SQL to run once in Supabase
```

Docker is not used for development. It will come back later when we package the app
for deployment.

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

## Run the engine (clip -> files, no website needed)

The engine lives in `backend/engine/`. Each step is a plain function, and a LangGraph
graph (`graph.py`) wires them together, stops the run if a step fails, and records a
trace (time, model, tokens, retries, errors) for every step.

Done so far: ingest (read video, extract audio) -> transcribe -> analyse (topic, claims,
suggested output types). The run then stops at the human-review checkpoint.

```powershell
cd backend
# everything fake, just to test the flow (needs only FFmpeg):
python -m engine.run path\to\clip.mp4

# real transcript with Whisper + real analysis with Groq:
pip install -r requirements-engine.txt
# put GROQ_API_KEY=... in backend\.env first (free key from console.groq.com)
python -m engine.run path\to\clip.mp4 --asr faster-whisper --llm groq
```

Results go to `storage/runs/<clip name>/`: `info.json`, `audio.wav`, `transcript.json`,
`analysis.json`, `trace.json`. The table printed at the end is the same trace.
FFmpeg must be installed and on PATH (`ffmpeg -version` should work).

How the LLM layer stays reliable (`engine/llm.py`):
- Generate -> validate -> repair: the answer must match a Pydantic schema and pass a
  meaning check (every quoted claim must really be in the transcript), otherwise the
  error is sent back to the model to fix it.
- Temporary API errors (rate limit, server trouble) are retried with exponential backoff
  and jitter. Bad API keys fail immediately.
- The LLM never sets timestamps; our code matches quotes to transcript segments.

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

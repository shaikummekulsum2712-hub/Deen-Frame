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
# 1. The app enables pgvector on startup. If your database role cannot create
#    extensions, run db/enable_pgvector.sql once in the Supabase SQL editor.

# 2. set up Python (from backend/)
cd backend
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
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
suggested output types) -> human-review checkpoint -> research (Quran + hadith evidence)
-> playbooks (how good videos answer this kind of question) -> script (a draft to review).

```powershell
cd backend
# everything fake, just to test the flow (needs only FFmpeg):
python -m engine.run path\to\clip.mp4

# real transcript with Whisper + real analysis with OpenRouter:
python -m pip install -r requirements-engine.txt
# put OPENROUTER_API_KEY=... in backend\.env first (from openrouter.ai)
python -m engine.run path\to\clip.mp4 --asr faster-whisper --llm openrouter
```

Groq is still supported: uncomment its settings in `backend/.env` and pass `--llm groq`.
Set `OPENROUTER_MODEL` in that same file to select a different OpenRouter model.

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

## Load the Quran and hadith (once, before research works)

Research looks things up in two tables (`quran_ayahs`, `hadiths`) in Supabase. The verse and
hadith text always comes from these rows, never from the LLM.

```powershell
cd backend
# 1. Quran: download two files from tanzil.net/download by hand
#    (Uthmani Arabic text, and English "Saheeh International", plain text, pipe format)
python -m loaders.load_quran --quran quran-uthmani.txt --translation en.sahih.txt
# 2. Hadith (Bukhari + Muslim) downloads itself into storage/data_cache/
python -m loaders.load_hadith
```

The app and loaders enable pgvector, create the tables, and create the vector indexes
automatically. If your database role cannot create extensions, run
`db/enable_pgvector.sql` once in the Supabase SQL editor. Each loader prints the number
of rows saved; the SQL below is an optional way to verify the counts directly in Supabase:

```sql
select count(*) from quran_ayahs; -- expect 6236
select collection, count(*) from hadiths group by collection;
```

Notes:
- Use the same `EMBED_PROVIDER` (default `fastembed`, free, runs on CPU) for loading and
  searching, otherwise searches return nonsense.
- Credits to show on screen / in the description: Quran translation "Saheeh International"
  (via Tanzil), hadith English by Muhsin Khan (Bukhari) and Abdul Hamid Siddiqui (Muslim).
  Show short quotes only and never publish the data files. `storage/` is git-ignored.
- The dataset has no hadith grades, so none are shown (we never invent them). There is also
  no tafsir loaded yet, and results say so.

## Research in two rounds

```powershell
# round 1: transcribe + analyse, then stop so you can review
python -m engine.run clip.mp4 --asr faster-whisper --llm openrouter
# round 2: pick the output type, research the claims
python -m engine.run clip.mp4 --llm openrouter --resume --output-type fact_check
```

Research picks what to look up using tool calling (search_quran, get_ayah, search_hadith,
get_hadith; max 4 calls per claim), then judges the evidence it actually retrieved. It cannot
cite an id it did not retrieve. Summary/commentary outputs skip research, and the skip shows
in the trace. Results go to `research.json`.

## Playbooks and the script step

A playbook is how a good video answers one TYPE of question: which hidden assumptions it
attacks, what it honestly concedes, which analogies it uses, how it opens and closes.

```powershell
cd backend
python -m loaders.seed_playbooks                       # 4 starter playbooks (once)
python -m pip install -r requirements-engine.txt       # includes youtube-transcript-api
python -m loaders.add_playbook "https://youtu.be/..." --llm openrouter   # learn from a video you like
python -m loaders.add_playbook captions.txt --llm openrouter             # or from a saved transcript
python -m loaders.add_playbook --list
```

- The tool reads the captions, an LLM distils the MOVES in fresh words, code rejects any run
  of 8+ copied words, you see it and say yes or no before it is saved.
- If YouTube blocks the captions, save the transcript to a .txt/.srt/.vtt file and pass that.
- A playbook's factual claims are stored for checking only. They are never used as facts.
- No matching playbook (score under `MIN_SCORE` in `engine/playbooks.py`, a starting guess to
  tune) means the general structure is used, and the script says so.

The script step (`engine/script.py`) does four things, each with its own check:
1. PLAN: verdict, hook and 3-6 points labelled fact / reasoning / belief / concession. A fact
   must cite evidence that research retrieved; short-video scripts use at most one sourced
   fact and one citation, preferring the shortest relevant source. Reasoning may add no numbers or new facts.
2. WRITE: aims for 25-30 spoken words, with a hard 40-word limit, in a confident explainer voice
   (`engine/style.py`). If the model still exceeds the limit after retries, complete sentences are
   trimmed as a fallback and the draft is flagged for review. Verses are only
   requested with a `[SHOW quran:2:256]` line, and code rejects any verse or hadith wording
   the model types itself. The video reads the database translation.
3. POLISH: a second pass for the ear. If it fails the first draft is kept and flagged.
4. AUDIT: an LLM lists sentences that state a fact nobody sourced. They land in
   `needs_review` for you. They do not block the run.

```powershell
python -m engine.run clip.mp4 --llm openrouter --resume --output-type myth_vs_fact --seconds 75
# not happy with the draft? reuse the saved research and only write the script again:
python -m engine.run clip.mp4 --llm openrouter --rewrite --output-type myth_vs_fact
```

What the script step also does now:
- **Understands the debate first.** The analysis infers who argues what (the transcript has no
  speaker labels), the main claim, the weakest point of the argument and the terms that get mixed
  up. The script is built around that.
- **Background points are allowed but flagged.** A historical or scholarly point that is not in
  our Quran/hadith data may be said, but it gets a `[VERIFY ...]` line and shows up under
  "VERIFY BEFORE PUBLISHING" in `script.txt`. You check those by hand.
- **Cutaways.** Each talk scene lists moments of the original clip to show (indexes are checked
  against the real transcript).
- **Length is a target, not a cap.** Default 90 s (`--seconds`). Only above 180 s (the Shorts
  limit) does it warn.
- **A stronger model for the script only:** set `OPENROUTER_SCRIPT_MODEL` in `.env` (pin a named
  model, the `openrouter/free` router can change models between runs). Analysis and research
  keep using `OPENROUTER_MODEL`.

Results: `script.json` (scenes with estimated seconds) and `script.txt` (to read and edit).

## Script by ChatGPT (manual mode, costs nothing)

Free API models write weak scripts, so the script step can be done by ChatGPT while everything
before it (transcript, analysis, research, playbooks) stays on a free OpenRouter or Groq model.
Only models ending in `:free` are accepted for OpenRouter (set `ALLOW_PAID_MODELS=true` to
override). Verse and hadith text always comes from our database; ChatGPT only names the id.

```powershell
# 1. run as before, but ask for the manual script step. It stops and writes chatgpt_prompt.txt
python -m engine.run clip.mp4 --llm openrouter --rewrite --output-type educational_explanation --script-mode manual
# 2. paste ALL of storage\runs\clip\chatgpt_prompt.txt into ChatGPT.
#    Save its JSON reply as storage\runs\clip\chatgpt_reply.txt
# 3. run the same command again: the reply is checked and script.txt / script.json are written
# if it finds problems it writes chatgpt_fix.txt: paste that to ChatGPT, save the new reply, run again
```

## The website (four pages)

```powershell
cd backend
python -m pip install -r requirements.txt
python -m pip install -r requirements-engine.txt
python -m uvicorn app.main:app --reload
# open http://127.0.0.1:8000
```

- `frontend/` is plain HTML, CSS and JavaScript (no build step). The same FastAPI app serves it, so there is one server.
- **1 Upload**: pick a clip, press Start, watch read / transcribe / analyse, see what the clip says. Earlier runs are listed at the bottom.
- **2 Review**: choose the reply style and length, the engine researches and writes the prompt. Copy it into ChatGPT, paste ChatGPT's JSON answer back. If the engine finds problems you get a "fix message" to send back to ChatGPT. When the answer passes you see the script.
- **3 Video**: choose the voice (edge = real, mock = silent), make the video, play it, download it, copy the description.
- **4 Assets**: upload the background and your character poses (name = pose name), delete poses, see the warnings.
- The "Working on" box at the top picks which run pages 1 to 3 show. One job runs at a time.
- The website works on the same files as the command line (`storage/runs/<name>/`). If the database is not reachable the server still starts (a warning is logged); Review needs it for playbooks.
- Files: `app/routes_runs.py`, `app/routes_assets.py`, `app/jobs.py`; `frontend/common.js` (shared), `upload.js`, `review.js`, `video.js`, `assets.js`, `start.js`.

## Voice and video (script.json -> video.mp4)

Once you are happy with `script.json` (edit it by hand if you like), one command makes the voice
and the finished 1080x1920 video:

```powershell
pip install -r requirements-engine.txt          # adds edge-tts, pillow, arabic-reshaper, python-bidi
python -m engine.run "clip.mp4" --video --tts edge
# no internet, or just testing?  --tts mock   (silent voice, same video)
# no captions?                   --no-captions
```

- `--tts edge` uses Microsoft's free online voices (needs internet while it runs; change the voice with `TTS_VOICE`).
  The audio is saved in `voice/` and reused, so running again only re-voices scenes whose text changed.
- The video is built in this order: greeting ("Assalamu alaikum. Let's look at this video first.") ->
  the moments of YOUR original clip that the script answers, played WITH their own sound -> a short bridge
  ("Alright, here is the response.") -> the reply scenes -> a closing line. Change those sentences in
  `engine/framing.py` (set `BRIDGE = ""` to skip the bridge).
- Reply scenes last as long as their real audio. Verse scenes show the Arabic with the English below and the
  narrator reads only the English. `timeline.txt` shows the whole video in order with times.
- Art goes in `storage/assets/` (the first run draws placeholders so you can see how it works):
  - `background.png`  your background, 1080x1920 (9:16)
  - `characters/<pose>.png`  one transparent PNG per pose; the FILE NAME is the pose name
    (neutral.png, explaining.png, thinking.png, pointing.png ...). `neutral` is the fallback.
    Special names: `greeting` (used for the intro), `closing` (used for the sign-off), `listening` (while the original clip plays).
  - In manual script mode, ChatGPT is shown the list of pose names and picks one per scene.
- While the reply talks, a still picture from your original clip stays at the top (the moment the scene answers, or the last one shown).
- Check your pictures before rendering: `python -m engine.check_assets` (it tells you about missing transparency, leftover placeholders, wrong sizes).
- Output in `storage/runs/<clip>/`: `video.mp4`, `description.txt` (credits and the VERIFY list), `timeline.txt`.
- The Arabic font comes from Arial / Segoe UI / DejaVu. If you see boxes instead of letters, set `FONT_PATH` in `.env`.

## Run the tests

```powershell
cd backend
pytest
```

The tests use an in-memory SQLite database, so they never touch Supabase. The vector-search
tests are skipped unless `TEST_PG_URL` points at a THROWAWAY Postgres with pgvector (those
tests drop and recreate the evidence tables, so never point it at Supabase).

## Folder layout

```
backend/    FastAPI app (flat on purpose: config, database, models, schemas, routes)
backend/loaders/  Quran + hadith loaders
db/         SQL to run once in Supabase
```

Docker is not used for development. It will come back later when we package the app
for deployment.

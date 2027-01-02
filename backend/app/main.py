# WHAT: The entry point. Builds the FastAPI app, allows the frontend to call it,
#       creates the tables on startup, and exposes the /api/health check.
# WHY:  `uvicorn app.main:app` needs one object called `app` to run.
#       The health endpoint lets us (and later Docker/monitoring) see if the API
#       and the database are alive.
# HOW:  lifespan runs once at startup (a database that is down is only logged, not fatal). CORS middleware lets the React dev server on
#       another port call this API. include_router plugs in the project routes.

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text

from app import models  # noqa: F401  (importing registers the tables on Base)
from app.config import settings
from app.database import SessionLocal, initialize_database
from app.routes_projects import router as projects_router
from app.routes_assets import router as assets_router
from app.routes_runs import router as runs_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        initialize_database()
    except Exception as e:  # the website works on files; a database that is down must not stop it from starting
        logging.warning("Database not reachable at startup (%s). Engine pages still work.", type(e).__name__)
    yield


app = FastAPI(title="Deen Frame API", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(projects_router)
app.include_router(runs_router)
app.include_router(assets_router)


@app.get("/api/health")
def health():
    # runs SELECT 1 so we know the database answers, not just that the API is up
    try:
        with SessionLocal() as db:
            db.execute(text("SELECT 1"))
        return {"status": "ok", "database": "ok"}
    except Exception:
        return {"status": "degraded", "database": "unreachable"}


# The website itself: plain HTML/CSS/JS in <repo>/frontend, served by this same app at /.
# Mounted last so the /api routes above win.
FRONTEND = Path(__file__).resolve().parents[2] / "frontend"
if FRONTEND.exists():
    app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")

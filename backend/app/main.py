# WHAT: The entry point. Builds the FastAPI app, allows the frontend to call it,
#       creates the tables on startup, and exposes the /api/health check.
# WHY:  `uvicorn app.main:app` needs one object called `app` to run.
#       The health endpoint lets us (and later Docker/monitoring) see if the API
#       and the database are alive.
# HOW:  lifespan runs once at startup. CORS middleware lets the React dev server on
#       another port call this API. include_router plugs in the project routes.

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text

from app import models  # noqa: F401  (importing registers the tables on Base)
from app.config import settings
from app.database import Base, SessionLocal, engine
from app.routes_projects import router as projects_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    yield


app = FastAPI(title="Deen Frame API", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(projects_router)


@app.get("/api/health")
def health():
    # runs SELECT 1 so we know the database answers, not just that the API is up
    try:
        with SessionLocal() as db:
            db.execute(text("SELECT 1"))
        return {"status": "ok", "database": "ok"}
    except Exception:
        return {"status": "degraded", "database": "unreachable"}

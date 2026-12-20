# WHAT: Creates the database connection (engine), the session factory, and the Base
#       class that all table models inherit from. Also provides get_db().
# WHY:  Every API route needs a database session, and each request should get its own
#       session that is always closed afterwards, even if the request crashes.
# HOW:  create_engine() opens a connection pool to the URL from config.py.
#       SessionLocal() makes a new session. get_db() is a FastAPI "dependency":
#       routes declare `db: Session = Depends(get_db)` and FastAPI calls it for us.

from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from app.config import settings

engine = create_engine(settings.database_url)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


def initialize_database(db_engine=None):
    if db_engine is None:
        db_engine = engine

    if db_engine.dialect.name == "postgresql":
        with db_engine.begin() as connection:
            connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))

    Base.metadata.create_all(bind=db_engine)

    if db_engine.dialect.name == "postgresql":
        with db_engine.begin() as connection:
            connection.execute(text(
                "CREATE INDEX IF NOT EXISTS quran_ayahs_embedding_idx "
                "ON quran_ayahs USING hnsw (embedding vector_cosine_ops)"
            ))
            connection.execute(text(
                "CREATE INDEX IF NOT EXISTS hadiths_embedding_idx "
                "ON hadiths USING hnsw (embedding vector_cosine_ops)"
            ))


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

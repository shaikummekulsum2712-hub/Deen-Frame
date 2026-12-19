# WHAT: Creates the database connection (engine), the session factory, and the Base
#       class that all table models inherit from. Also provides get_db().
# WHY:  Every API route needs a database session, and each request should get its own
#       session that is always closed afterwards, even if the request crashes.
# HOW:  create_engine() opens a connection pool to the URL from config.py.
#       SessionLocal() makes a new session. get_db() is a FastAPI "dependency":
#       routes declare `db: Session = Depends(get_db)` and FastAPI calls it for us.

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from app.config import settings

engine = create_engine(settings.database_url)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

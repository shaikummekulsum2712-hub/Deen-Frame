# WHAT: The database table definitions. Right now just one table: projects.
# WHY:  The Project is the root of everything else (media, transcript, scripts, renders
#       will all point back to a project id in later phases).
# HOW:  Each class is a table, each Column a field. output_spec is stored as JSON
#       (JSONB on PostgreSQL) because it is a nested settings object, while the things
#       we filter by (status, domain) stay normal columns.
#       Tables are created by Base.metadata.create_all() in main.py for now.
#       We will move to Alembic migrations when the schema starts changing a lot.

from datetime import datetime, timezone

from sqlalchemy import JSON, DateTime, Integer, String
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base
from app.enums import ProjectStatus

# JSONB on PostgreSQL, plain JSON on SQLite (the tests use SQLite)
JsonType = JSON().with_variant(JSONB(), "postgresql")


def now_utc():
    return datetime.now(timezone.utc)


class Project(Base):
    __tablename__ = "projects"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    # no users table yet (auth comes in Phase 11) but the column is here so
    # ownership does not need a painful migration later
    user_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    title: Mapped[str] = mapped_column(String(200))
    status: Mapped[str] = mapped_column(String(40), default=ProjectStatus.CREATED.value)
    domain: Mapped[str] = mapped_column(String(40))
    # chosen later, after the user has seen the analysis, so it starts empty
    output_type: Mapped[str | None] = mapped_column(String(40), nullable=True)
    output_spec: Mapped[dict | None] = mapped_column(JsonType, nullable=True)
    selected_character_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=now_utc, onupdate=now_utc
    )

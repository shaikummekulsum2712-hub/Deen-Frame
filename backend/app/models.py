# WHAT: The database table definitions: projects, plus the two evidence tables
#       (quran_ayahs and hadiths) that the research step searches, and the playbooks table
#       (how good videos answer a type of question).
# WHY:  The Project is the root of everything else (media, transcript, scripts, renders
#       will all point back to a project id in later phases).
# HOW:  Each class is a table, each Column a field. output_spec is stored as JSON
#       (JSONB on PostgreSQL) because it is a nested settings object, while the things
#       we filter by (status, domain) stay normal columns.
#       Tables are created by Base.metadata.create_all() in main.py for now.
#       We will move to Alembic migrations when the schema starts changing a lot.

from datetime import datetime, timezone

from pgvector.sqlalchemy import Vector
from sqlalchemy import JSON, DateTime, Integer, String, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base
from app.enums import ProjectStatus

# JSONB on PostgreSQL, plain JSON on SQLite (the tests use SQLite)
JsonType = JSON().with_variant(JSONB(), "postgresql")

# a 384-number vector on PostgreSQL (pgvector), plain JSON list on SQLite
EMBEDDING_DIM = 384
EmbeddingType = JSON().with_variant(Vector(EMBEDDING_DIM), "postgresql")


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


class QuranAyah(Base):
    """One verse. Arabic and translation are stored exactly as downloaded, never edited."""

    __tablename__ = "quran_ayahs"
    __table_args__ = (UniqueConstraint("surah", "ayah"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    surah: Mapped[int] = mapped_column(Integer)
    ayah: Mapped[int] = mapped_column(Integer)
    arabic: Mapped[str] = mapped_column(Text)
    translation: Mapped[str] = mapped_column(Text)
    translator: Mapped[str] = mapped_column(String(100))
    # search vector made from the English translation (see engine/embed.py)
    embedding: Mapped[list | None] = mapped_column(EmbeddingType, nullable=True)


class Hadith(Base):
    """One hadith from Sahih al-Bukhari or Sahih Muslim, text stored as downloaded."""

    __tablename__ = "hadiths"
    __table_args__ = (UniqueConstraint("collection", "number"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    collection: Mapped[str] = mapped_column(String(20))  # "bukhari" or "muslim"
    # text, not integer: a few Bukhari entries are numbered like "3.1"
    number: Mapped[str] = mapped_column(String(12))
    arabic: Mapped[str] = mapped_column(Text)
    english: Mapped[str] = mapped_column(Text)
    translator: Mapped[str] = mapped_column(String(100))
    # grades exactly as the dataset gives them. Both collections come with none, and we
    # never make one up.
    grades: Mapped[list] = mapped_column(JsonType, default=list)
    embedding: Mapped[list | None] = mapped_column(EmbeddingType, nullable=True)


class PlaybookRow(Base):
    """A saved playbook: the distilled structure of how a good video answers one type of
    question. Small table (dozens of rows), so it is searched in Python, no vector index."""

    __tablename__ = "playbooks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    question_type: Mapped[str] = mapped_column(String(60))
    title: Mapped[str] = mapped_column(String(200))
    source_url: Mapped[str | None] = mapped_column(String(500), nullable=True)
    playbook: Mapped[dict] = mapped_column(JsonType)  # the validated Playbook as JSON
    embedding: Mapped[list | None] = mapped_column(JsonType, nullable=True)  # list of 384 floats
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)

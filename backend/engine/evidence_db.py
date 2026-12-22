# WHAT: The only place that reads the quran_ayahs and hadiths tables: exact lookups and
#       search-by-meaning. Every function returns plain dicts in ONE shape (id, kind,
#       reference, arabic, translation, credit) so the rest of the engine does not care
#       whether a row came from the Quran or from Hadith.
# WHY:  Verse and hadith text must come from the database and nowhere else. Keeping all
#       database access here makes that rule easy to check, and easy to test.
# HOW:  get_ayah / get_hadith: normal lookups by reference.
#       search_quran / search_hadith: turn the question into a vector (embed_query), then
#       ask PostgreSQL for the nearest rows with pgvector's  <=>  (cosine distance)
#       operator. That needs PostgreSQL + pgvector, so it raises a clear error on SQLite.
#       The session is created through `database.SessionLocal` at call time so tests can
#       point it at a test database.

import re

from sqlalchemy import select, text

from app import database
from app.models import Hadith, QuranAyah
from engine.embed import embed_query
from engine.errors import EngineError

COLLECTION_NAMES = {"bukhari": "Sahih al-Bukhari", "muslim": "Sahih Muslim"}


def quran_row(r: QuranAyah) -> dict:
    return {
        "id": f"quran:{r.surah}:{r.ayah}", "kind": "quran",
        "reference": f"Quran {r.surah}:{r.ayah}",
        "arabic": r.arabic, "translation": r.translation,
        "credit": f"Arabic text: Tanzil.net. Translation: {r.translator}",
    }


def hadith_row(r: Hadith) -> dict:
    return {
        "id": f"hadith:{r.collection}:{r.number}", "kind": "hadith",
        "reference": f"{COLLECTION_NAMES[r.collection]} {r.number}",
        "arabic": r.arabic, "translation": r.english,
        "credit": f"Translation: {r.translator}",
    }


def _vector_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


def _nearest_ids(db, table: str, query: str, limit: int, where: str = "", params: dict | None = None) -> list[int]:
    if db.bind.dialect.name != "postgresql":
        raise EngineError("Searching by meaning needs PostgreSQL with pgvector (your Supabase database).")
    sql = text(
        f"SELECT id FROM {table} {where} ORDER BY embedding <=> CAST(:q AS vector) LIMIT :n"
    )  # table and where are fixed strings from this file, never user input
    values = {"q": _vector_literal(embed_query(query)), "n": limit, **(params or {})}
    return [row[0] for row in db.execute(sql, values)]


STOPWORDS = {"that", "this", "with", "from", "have", "were", "been", "they", "their", "which", "about",
             "what", "when", "would", "could", "should", "there", "these", "those", "does", "into", "than",
             "then", "them", "also", "such", "only", "very", "more", "most", "some", "speaker", "says"}


def keywords(query: str) -> list[str]:
    words = re.findall(r"[a-z]+", query.lower())
    return [w for w in dict.fromkeys(words) if len(w) > 3 and w not in STOPWORDS][:8]


def _keyword_ids(db, table: str, column: str, query: str, limit: int, where: str = "", params: dict | None = None) -> list[int]:
    """Rows containing ANY of the query's keywords, best matches first (PostgreSQL full-text search)."""
    words = keywords(query)
    if not words:
        return []
    vector = f"to_tsvector('english', {column})"
    tsquery = "to_tsquery('english', :tsq)"
    cond = f"{where} AND {vector} @@ {tsquery}" if where else f"WHERE {vector} @@ {tsquery}"
    sql = text(f"SELECT id FROM {table} {cond} ORDER BY ts_rank_cd({vector}, {tsquery}) DESC LIMIT :n")
    values = {"tsq": " | ".join(words), "n": limit, **(params or {})}  # words are letters only, so this is safe
    return [row[0] for row in db.execute(sql, values)]


def _hybrid_ids(db, table: str, column: str, query: str, limit: int, where: str = "", params: dict | None = None) -> list[int]:
    """Meaning search finds paraphrases; keyword search finds the exact words. Each alone misses things
    (the Quran words 'confirming what was before it of the Scripture' may be far from a question about
    'earlier books' in meaning). Reciprocal rank fusion merges the two ranked lists."""
    by_meaning = _nearest_ids(db, table, query, limit * 3, where, params)
    by_words = _keyword_ids(db, table, column, query, limit * 3, where, params)
    score: dict[int, float] = {}
    for ranking in (by_meaning, by_words):
        for rank, row_id in enumerate(ranking):
            score[row_id] = score.get(row_id, 0.0) + 1.0 / (60 + rank)
    return sorted(score, key=score.get, reverse=True)[:limit]


def _in_order(rows, ids):
    by_id = {r.id: r for r in rows}
    return [by_id[i] for i in ids if i in by_id]


def get_ayah(surah: int, ayah: int) -> dict | None:
    with database.SessionLocal() as db:
        r = db.scalar(select(QuranAyah).where(QuranAyah.surah == surah, QuranAyah.ayah == ayah))
        return quran_row(r) if r else None


def get_hadith(collection: str, number: str) -> dict | None:
    with database.SessionLocal() as db:
        r = db.scalar(select(Hadith).where(Hadith.collection == collection, Hadith.number == str(number)))
        return hadith_row(r) if r else None


def search_quran(query: str, limit: int = 5) -> list[dict]:
    with database.SessionLocal() as db:
        ids = _hybrid_ids(db, "quran_ayahs", "translation", query, limit)
        rows = db.scalars(select(QuranAyah).where(QuranAyah.id.in_(ids))).all()
        return [quran_row(r) for r in _in_order(rows, ids)]


def search_hadith(query: str, collection: str | None = None, limit: int = 5) -> list[dict]:
    with database.SessionLocal() as db:
        where, params = ("WHERE collection = :c", {"c": collection}) if collection else ("", {})
        ids = _hybrid_ids(db, "hadiths", "english", query, limit, where, params)
        rows = db.scalars(select(Hadith).where(Hadith.id.in_(ids))).all()
        return [hadith_row(r) for r in _in_order(rows, ids)]


def get_by_evidence_id(evidence_id: str) -> dict | None:
    """Look a row up again from its id (used to double-check evidence before it is shown)."""
    parts = evidence_id.split(":")
    try:
        if parts[0] == "quran" and len(parts) == 3:
            return get_ayah(int(parts[1]), int(parts[2]))
        if parts[0] == "hadith" and len(parts) == 3:
            return get_hadith(parts[1], parts[2])
    except ValueError:
        pass
    return None

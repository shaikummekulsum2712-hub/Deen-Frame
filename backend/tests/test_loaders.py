# WHAT: Tests for the data loaders: parsing the Tanzil pipe format, matching Arabic with
#       English, hadith number quirks, skipping empty entries, and loading into a database.
# WHY:  If a loader quietly drops or misaligns a verse, every video built on it could cite
#       the wrong text. The parsing functions are tested without any database; the
#       "load into a database" tests run on SQLite and use the fake hash vectors.
# HOW:  The sample data below is tiny and clearly fake ("TEST"). It copies the SHAPE of the
#       real files (checked against the downloaded hadith dataset on 19 Dec 2026), not
#       their content.

import json

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from app.config import settings
from app.database import Base
from app.models import Hadith, QuranAyah
from loaders import load_hadith, load_quran

TANZIL_SAMPLE = """# Tanzil sample header
# licence notes live in lines starting with a hash

1|1|TEST-ARABIC-ONE
1|2|TEST-ARABIC-TWO with a | pipe inside
not a verse line
"""


def test_parse_pipe_text_skips_comments_and_keeps_text_verbatim():
    verses = load_quran.parse_pipe_text(TANZIL_SAMPLE)
    assert verses == {(1, 1): "TEST-ARABIC-ONE", (1, 2): "TEST-ARABIC-TWO with a | pipe inside"}


def test_quran_files_that_do_not_match_are_refused():
    with pytest.raises(SystemExit):
        load_quran.build_rows({(1, 1): "a", (1, 2): "b"}, {(1, 1): "x"})


def test_clean_number():
    assert [load_hadith.clean_number(n) for n in (5, 5.0, 3.1)] == ["5", "5", "3.1"]


def hadith_file(*entries):
    return {"metadata": {"name": "TEST"}, "hadiths": [
        {"hadithnumber": n, "text": t, "grades": [], "reference": {"book": 1, "hadith": 1}} for n, t in entries
    ]}


def test_hadith_rows_join_by_number_and_skip_empty_entries():
    arabic = hadith_file((1, "TEST-AR-1"), (2, ""), (3.1, "TEST-AR-3.1"), (4, "TEST-AR-4"))
    english = hadith_file((1, "TEST EN 1"), (2, "TEST EN 2"), (3.1, "TEST EN 3.1"), (4, ""))
    rows, skipped = load_hadith.build_rows("bukhari", arabic, english)
    assert [r["number"] for r in rows] == ["1", "3.1"]
    assert skipped == 2  # number 2 has no arabic, number 4 has no english
    assert rows[0]["translator"] == "Muhsin Khan" and rows[0]["grades"] == []


def test_loading_quran_end_to_end(tmp_path, monkeypatch):
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    monkeypatch.setattr(load_quran, "engine", engine)
    monkeypatch.setattr(load_quran, "SessionLocal", sessionmaker(bind=engine, expire_on_commit=False))
    monkeypatch.setattr(settings, "embed_provider", "hash")
    (tmp_path / "ar.txt").write_text("1|1|TEST-ARABIC-1\n1|2|TEST-ARABIC-2\n", encoding="utf-8")
    (tmp_path / "en.txt").write_text("# header\n1|1|TEST english one\n1|2|TEST english two\n", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["load_quran", "--quran", str(tmp_path / "ar.txt"), "--translation", str(tmp_path / "en.txt")])
    load_quran.main()
    load_quran.main()  # running twice must replace, not duplicate
    with sessionmaker(bind=engine)() as db:
        rows = db.scalars(select(QuranAyah).order_by(QuranAyah.ayah)).all()
    assert [(r.surah, r.ayah, r.arabic, r.translation) for r in rows] == [
        (1, 1, "TEST-ARABIC-1", "TEST english one"), (1, 2, "TEST-ARABIC-2", "TEST english two")]
    assert rows[0].translator == "Saheeh International" and len(rows[0].embedding) == 384


def test_loading_hadith_end_to_end(monkeypatch):
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    monkeypatch.setattr(load_hadith, "engine", engine)
    monkeypatch.setattr(load_hadith, "SessionLocal", sessionmaker(bind=engine, expire_on_commit=False))
    monkeypatch.setattr(settings, "embed_provider", "hash")
    files = {
        "ara-bukhari": hadith_file((1, "TEST-AR-1")), "eng-bukhari": hadith_file((1, "TEST EN 1")),
        "ara-muslim": hadith_file((7, "TEST-AR-7")), "eng-muslim": hadith_file((7, "TEST EN 7")),
    }
    monkeypatch.setattr(load_hadith, "download", lambda name: files[name])
    monkeypatch.setattr("sys.argv", ["load_hadith"])
    load_hadith.main()
    with sessionmaker(bind=engine)() as db:
        rows = db.scalars(select(Hadith).order_by(Hadith.collection)).all()
    assert [(r.collection, r.number, r.translator) for r in rows] == [
        ("bukhari", "1", "Muhsin Khan"), ("muslim", "7", "Abdul Hamid Siddiqui")]

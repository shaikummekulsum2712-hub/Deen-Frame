# WHAT: Prints what is actually in your database: row counts for the Quran, hadith and playbook
#       tables, how many rows have a meaning vector, and one sample search per source.
#         python -m loaders.check_data
# WHY:  When research finds nothing for one source (every hadith search returned 0 results in a
#       real run), the cause is almost always an empty or half-loaded table. This answers that in
#       five seconds instead of guessing from the trace.
# HOW:  Plain SQL counts through the app's own database connection, then the same search
#       functions research uses. Run it after the loaders and whenever results look wrong.

from sqlalchemy import text

from app import database
from engine import evidence_db

EXPECTED = {"quran_ayahs": 6236, "hadiths": 14940}


def main():
    with database.SessionLocal() as db:
        for table, expected in EXPECTED.items():
            total = db.execute(text(f"SELECT count(*) FROM {table}")).scalar()
            vectors = db.execute(text(f"SELECT count(embedding) FROM {table}")).scalar()
            flag = "OK" if total >= expected * 0.95 and vectors == total else "PROBLEM"
            print(f"{table:<12} rows={total:<6} with_vectors={vectors:<6} (expected about {expected})  {flag}")
        try:
            print(f"{'playbooks':<12} rows={db.execute(text('SELECT count(*) FROM playbooks')).scalar()}")
        except Exception:
            print("playbooks    table missing (run: python -m loaders.seed_playbooks)")
    q = evidence_db.search_quran("confirming that which was before it of the Scripture", limit=2)
    print("\nsample Quran search ->", [r["id"] for r in q] or "NO RESULTS")
    h = evidence_db.search_hadith("intentions", limit=2)
    print("sample hadith search ->", [r["id"] for r in h] or "NO RESULTS (load them: python -m loaders.load_hadith)")


if __name__ == "__main__":
    main()

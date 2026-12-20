# WHAT: Downloads Sahih al-Bukhari and Sahih Muslim (Arabic + English) from the
#       fawazahmed0/hadith-api dataset and loads them into the hadiths table, with a
#       search vector for each hadith.
# WHY:  Same reason as the Quran: the research step looks hadith up in YOUR database
#       and shows the stored text, never text written by the LLM.
#       Facts about this dataset (checked 19 Dec 2026):
#         - the repo is under the Unlicense, but the English translations belong to their
#           translators: Muhsin Khan (Bukhari) and Abdul Hamid Siddiqui (Muslim).
#           So show SHORT quotes with the translator credited, never whole collections.
#         - it has NO per-hadith grades, so we store none and never invent one.
#         - some entries are empty (Bukhari 9, Muslim 203) and are skipped.
#         - 26 Bukhari entries are numbered like 3.1, so numbers are stored as text.
# HOW:  python -m loaders.load_hadith
#       Files are downloaded to storage/data_cache/ (git-ignored) and reused next time.
#       Running again replaces the old rows. Spot-check a few numbers against sunnah.com
#       after loading, for example Bukhari 1 should be the hadith about intentions.

import argparse
import json
import urllib.request
from pathlib import Path

from app.database import SessionLocal, engine, initialize_database
from app.models import Hadith
from engine.embed import embed_texts

BASE_URL = "https://raw.githubusercontent.com/fawazahmed0/hadith-api/1/editions/"
COLLECTIONS = {
    "bukhari": "Muhsin Khan",
    "muslim": "Abdul Hamid Siddiqui",
}
CACHE = Path("../storage/data_cache")


def clean_number(n) -> str:
    # 5 -> "5", 5.0 -> "5", 3.1 -> "3.1"
    return str(int(n)) if float(n).is_integer() else str(n)


def build_rows(collection: str, arabic: dict, english: dict) -> tuple[list[dict], int]:
    english_by_number = {clean_number(h["hadithnumber"]): h for h in english["hadiths"]}
    rows, skipped = [], 0
    for h in arabic["hadiths"]:
        number = clean_number(h["hadithnumber"])
        e = english_by_number.get(number, {})
        ar, en = (h.get("text") or "").strip(), (e.get("text") or "").strip()
        if not ar or not en:
            skipped += 1
            continue
        rows.append({
            "collection": collection, "number": number, "arabic": ar, "english": en,
            "translator": COLLECTIONS[collection],
            "grades": h.get("grades") or e.get("grades") or [],
        })
    return rows, skipped


def download(name: str) -> dict:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{name}.json"
    if not path.exists():
        print(f"Downloading {name}...")
        urllib.request.urlretrieve(BASE_URL + f"{name}.json", path)
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description="Load Bukhari and Muslim into the database")
    parser.add_argument("--batch", type=int, default=256)
    args = parser.parse_args()

    initialize_database(engine)
    with SessionLocal() as db:
        db.query(Hadith).delete()
        db.commit()
        for collection in COLLECTIONS:
            rows, skipped = build_rows(collection, download(f"ara-{collection}"), download(f"eng-{collection}"))
            print(f"{collection}: {len(rows)} hadith ready, {skipped} empty entries skipped")
            for i in range(0, len(rows), args.batch):
                chunk = rows[i : i + args.batch]
                vectors = embed_texts([r["english"] for r in chunk])
                db.add_all(Hadith(**r, embedding=v) for r, v in zip(chunk, vectors))
                db.commit()
                print(f"  loaded {min(i + args.batch, len(rows))}/{len(rows)}")
        for collection in COLLECTIONS:
            count = db.query(Hadith).filter(Hadith.collection == collection).count()
            print(f"Database contains {count} {collection} hadiths.")
    print("Done.")


if __name__ == "__main__":
    main()

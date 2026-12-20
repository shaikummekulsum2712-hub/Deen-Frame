# WHAT: Loads the Quran (Arabic + English meaning) into the quran_ayahs table, with a
#       search vector for each verse.
# WHY:  The research step looks verses up in YOUR database. The text must be loaded
#       exactly as published: the Arabic from Tanzil must stay verbatim (their licence
#       requires it), and the English is the Saheeh International translation on Tanzil.
#       The data files are NOT in this Git repo. You download them once yourself.
# HOW:  1. Go to https://tanzil.net/download, pick the Uthmani text, output "Text (with
#          aya numbers)", tick the licence box, download -> save as quran-uthmani.txt
#       2. Go to https://tanzil.net/trans, pick English "Saheeh International", download
#          -> save as en.sahih.txt
#       3. python -m loaders.load_quran --quran quran-uthmani.txt --translation en.sahih.txt
#       Both files are lines like  surah|ayah|text  (lines starting with # are the licence
#       notes and are skipped). Running it again replaces the old rows, so it is safe to
#       repeat. Credit "Tanzil.net" and "Saheeh International" wherever verses are shown.

import argparse
import re
from pathlib import Path

from app.database import SessionLocal, engine, initialize_database
from app.models import QuranAyah
from engine.embed import embed_texts

TRANSLATOR = "Saheeh International"
LINE = re.compile(r"^\s*(\d+)\|(\d+)\|(.+?)\s*$")


def parse_pipe_text(text: str) -> dict[tuple[int, int], str]:
    """Read 'surah|ayah|text' lines into {(surah, ayah): text}. Text is kept verbatim."""
    verses = {}
    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            continue
        m = LINE.match(line)
        if m:
            verses[(int(m.group(1)), int(m.group(2)))] = m.group(3)
    return verses


def build_rows(arabic: dict, english: dict) -> list[dict]:
    missing = set(arabic) ^ set(english)
    if missing:
        raise SystemExit(f"The two files do not match: {len(missing)} verses are in only one of them.")
    return [
        {"surah": s, "ayah": a, "arabic": arabic[(s, a)], "translation": english[(s, a)], "translator": TRANSLATOR}
        for (s, a) in sorted(arabic)
    ]


def main():
    parser = argparse.ArgumentParser(description="Load the Quran into the database")
    parser.add_argument("--quran", type=Path, required=True)
    parser.add_argument("--translation", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=256)
    args = parser.parse_args()

    rows = build_rows(
        parse_pipe_text(args.quran.read_text(encoding="utf-8")),
        parse_pipe_text(args.translation.read_text(encoding="utf-8")),
    )
    print(f"Read {len(rows)} verses (the Quran has 6236, so this should say 6236).")

    initialize_database(engine)
    with SessionLocal() as db:
        db.query(QuranAyah).delete()
        for i in range(0, len(rows), args.batch):
            chunk = rows[i : i + args.batch]
            vectors = embed_texts([r["translation"] for r in chunk])
            db.add_all(QuranAyah(**r, embedding=v) for r, v in zip(chunk, vectors))
            db.commit()
            print(f"  loaded {min(i + args.batch, len(rows))}/{len(rows)}")
        print(f"Database now contains {db.query(QuranAyah).count()} quran_ayahs rows.")
    print("Done.")


if __name__ == "__main__":
    main()

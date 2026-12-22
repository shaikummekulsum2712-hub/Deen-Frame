# WHAT: Command-line tool to add a playbook to the library from an example video:
#         python -m loaders.add_playbook <YouTube link or transcript file> [--llm openrouter] [--yes]
#         python -m loaders.add_playbook --list
# WHY:  The library grows by you pasting links of videos you like. The distilled playbook is
#       shown to you first and saved only if you say yes, because you are the reviewer.
# HOW:  fetch the transcript -> distill with the LLM (checked for copying) -> print it ->
#       ask "save?" -> store with a meaning vector. The table is created if it does not
#       exist yet. Needs OPENROUTER_API_KEY for --llm openrouter and DATABASE_URL (your Supabase).

import argparse

from app import database
from app.models import PlaybookRow
from engine.errors import EngineError
from engine.llm import get_llm
from engine.playbooks import distill, list_playbooks, playbook_text, save_playbook
from engine.reference import fetch_transcript


def main():
    parser = argparse.ArgumentParser(description="Add a playbook from an example video")
    parser.add_argument("source", nargs="?", help="YouTube link or a transcript file (.txt, .srt, .vtt)")
    parser.add_argument("--llm", default="openrouter", help="openrouter, groq, or mock")
    parser.add_argument("--yes", action="store_true", help="save without asking")
    parser.add_argument("--list", action="store_true", help="list saved playbooks")
    args = parser.parse_args()

    PlaybookRow.__table__.create(bind=database.engine, checkfirst=True)
    if args.list:
        for r in list_playbooks():
            print(f"{r.id:>3}  {r.question_type:<28} {r.title}  ({r.source_url or 'no source'})")
        return
    if not args.source:
        parser.error("give a link or a transcript file, or use --list")
    try:
        text = fetch_transcript(args.source)
        playbook, info = distill(text, get_llm(args.llm))
    except EngineError as e:
        print(f"Error: {e}")
        raise SystemExit(1)
    print(f"\n{playbook.title}\n" + "-" * 40)
    print(playbook_text(playbook))
    if playbook.factual_claims_made:
        print("\nFacts the speaker asserted (NOT used as facts, kept for checking):")
        for c in playbook.factual_claims_made:
            print(f"  - {c}")
    print(f"\n({info['tokens_in']}+{info['tokens_out']} tokens, {info['attempts']} attempt(s))")
    if args.yes or input("\nSave this playbook? [y/N] ").strip().lower() == "y":
        print(f"Saved as playbook #{save_playbook(playbook, source_url=args.source)}")
    else:
        print("Not saved.")


if __name__ == "__main__":
    main()

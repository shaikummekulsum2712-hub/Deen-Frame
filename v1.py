import json
import os
from pathlib import Path

import requests
from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT = Path(__file__).resolve().parent
RUN_DIR = ROOT / "storage" / "runs" / "videoplayback"
TRANSCRIPT_PATH = RUN_DIR / "transcript.json"
ANALYSIS_PATH = RUN_DIR / "analysis.json"
RESEARCH_PATH = RUN_DIR / "research.json"
OUTPUT_PATH = RUN_DIR / "response_script_v1.md"
MODEL = os.getenv("OPENROUTER_MODEL", "openrouter/free")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / "backend" / ".env", extra="ignore")

    openrouter_api_key: str = ""


def read_json(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"Required run file is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def response_text(data: dict) -> str:
    if not isinstance(data, dict):
        return ""
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return ""
    message = choices[0].get("message")
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "\n".join(
            part["text"].strip()
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str) and part["text"].strip()
        ).strip()
    return ""


def main():
    settings = Settings()
    api_key = os.getenv("OPENROUTER_API_KEY") or settings.openrouter_api_key
    if not api_key:
        raise SystemExit("Set OPENROUTER_API_KEY in the environment or backend/.env")

    transcript = read_json(TRANSCRIPT_PATH)
    analysis = read_json(ANALYSIS_PATH)
    research = read_json(RESEARCH_PATH)
    segments = transcript.get("segments", [])
    if not segments:
        raise SystemExit(f"No timestamped transcript segments found in {TRANSCRIPT_PATH}")

    verified_sources = {}
    for target in research.get("targets", []):
        for item in target.get("evidence", []):
            if item.get("stance") != "not_relevant":
                verified_sources.setdefault(item["id"], {
                    "id": item["id"],
                    "kind": item["kind"],
                    "reference": item["reference"],
                    "stance": item["stance"],
                    "translation": item.get("translation", ""),
                    "relevance_note": item.get("relevance_note", ""),
                })

    context = {
        "analysis": analysis,
        "timestamped_transcript_segments": [
            {
                "index": index,
                "start_sec": segment["start"],
                "end_sec": segment["end"],
                "text": segment["text"],
            }
            for index, segment in enumerate(segments)
        ],
        "verified_research": list(verified_sources.values()),
    }

    prompt = """Analyse the supplied video transcript and create a resourceful,
historically grounded, logically convincing response explaining why the speaker's claims
may be wrong or misleading.

Use credible evidence, historical context, relevant examples, facts, and common-sense
reasoning to challenge the argument subtly and intelligently. Explain why the reasoning
does or does not hold up; do not just contradict the speaker.

Keep the tone calm, confident, informative, engaging, and fair. Acknowledge points the
speaker gets right. Do not copy, quote, closely paraphrase, or recap the transcript.
Treat it as noisy speech recognition: do not repeat unclear names or numbers as facts.

Important points to examine:
- Distinguish using a text as evidence in a discussion from depending on it as religious
  authority.
- Examine Quran 7:157 and Deuteronomy 18:15-19 carefully.
- Explain that Deuteronomy is part of the Torah/Pentateuch and Hebrew Bible; do not confuse
  those terms. Treat Isaiah separately; it is not part of the Torah.
- Acknowledge Jewish, Christian, and Muslim interpretations where relevant; do not present
  a disputed interpretation as universally accepted.
- Correct mistakes made by either speaker when supported by the supplied evidence.
- Do not invent quotations, historical facts, scripture, or references. Cite Quran and
  hadith only with exact IDs/references in verified_research. For historical claims not
  supported by the supplied research, either omit them or mark them for human verification.

Create a 90-second response. Aim for 180-210 spoken words, plus brief pauses and original
clip cutaways. Structure it with the main claim and weakest point, a concise introduction,
grounded evidence and reasoning, a direct but subtle response, and a memorable conclusion.

Return Markdown with:
1. Main claim and its weakest point.
2. A natural 90-second narration.
3. A timestamped editing timeline covering 00:00-01:30. For each beat, show what to say
   and which original transcript segment(s) to display. Use only the supplied segment
   indexes and exact source start/end times; never invent original-clip timestamps.
4. Quranic and biblical references actually used.
5. Credible sources used, with links only when you can provide them confidently.
6. A short "Verify before publishing" note for any historical point not established by
   the supplied research.

The verified_research list is the only source of Quran/hadith evidence. Do not cite an
entry as supporting a claim if its stance or relevance_note does not support that use.
"""

    messages = [
        {
            "role": "system",
            "content": (
                "You are a careful researcher and documentary scriptwriter. "
                "Prioritize accuracy over persuasion and never fabricate sources."
            ),
        },
        {"role": "user", "content": f"{prompt}\n\nINPUT DATA:\n{json.dumps(context, ensure_ascii=False)}"},
    ]
    data = {}
    result = ""
    for attempt in range(2):
        response = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": MODEL,
                "messages": messages,
                "temperature": 0.5,
                "max_tokens": 3500,
            },
            timeout=180,
        )
        response.raise_for_status()
        data = response.json()
        result = response_text(data)
        if result:
            break
        if attempt == 0:
            messages.append({
                "role": "user",
                "content": "The previous request returned no text. Return the complete Markdown response directly.",
            })
    if not result:
        choices = data.get("choices", []) if isinstance(data, dict) else []
        choice = choices[0] if isinstance(choices, list) and choices else {}
        message = choice.get("message", {}) if isinstance(choice, dict) else {}
        finish_reason = choice.get("finish_reason", "unknown") if isinstance(choice, dict) else "unknown"
        refusal = message.get("refusal") if isinstance(message, dict) else None
        detail = f" Finish reason: {finish_reason}."
        if refusal:
            detail += f" Refusal: {refusal}"
        raise SystemExit(
            f"OpenRouter's {MODEL} route returned no text after two attempts.{detail} "
            "Try running v1.py again or selecting a specific available free model."
        )

    OUTPUT_PATH.write_text(result + "\n", encoding="utf-8")
    print(result)
    print(f"\nModel: {data.get('model', MODEL)}")
    print(f"Saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
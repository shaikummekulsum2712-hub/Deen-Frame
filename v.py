import json
import math
import re
from pathlib import Path

from openai import OpenAI
from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT = Path(__file__).resolve().parent
RUN_DIR = ROOT / "storage" / "runs" / "videoplayback"
TRANSCRIPT_PATH = RUN_DIR / "transcript.json"
ANALYSIS_PATH = RUN_DIR / "analysis.json"
RESEARCH_PATH = RUN_DIR / "research.json"
OUTPUT_PATH = RUN_DIR / "response_script.txt"
TARGET_SECONDS = 90
MIN_NARRATION_WORDS = 180
MAX_NARRATION_WORDS = 210
SPEAKING_WORDS_PER_MINUTE = 145
MAX_ATTEMPTS = 3


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / "backend" / ".env", extra="ignore")

    openrouter_api_key: str = ""
    openrouter_model: str = "openai/gpt-4o-mini"


def read_json(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"Required run file is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def research_sources(research: dict) -> list[dict]:
    sources = {}
    for target in research.get("targets", []):
        for item in target.get("evidence", []):
            if item.get("stance") != "not_relevant":
                sources.setdefault(item["id"], {
                    "id": item["id"],
                    "kind": item["kind"],
                    "reference": item["reference"],
                    "stance": item["stance"],
                    "translation": item.get("translation", ""),
                    "relevance_note": item.get("relevance_note", ""),
                })
    return list(sources.values())


def word_count(text: str) -> int:
    return len(re.findall(r"\b[\w]+(?:['’][\w]+)*\b", text))


def validate_response(result: dict, segments: list[dict], sources: list[dict]) -> int:
    if (not isinstance(result, dict) or not isinstance(result.get("main_claim"), str)
            or not result["main_claim"].strip()):
        raise ValueError("include a string field named main_claim")
    timeline = result.get("timeline")
    if not isinstance(timeline, list) or not 5 <= len(timeline) <= 10:
        raise ValueError("timeline must contain 5-10 scenes")

    segment_ids = set(range(len(segments)))
    source_ids = {source["id"] for source in sources}
    cursor = 0.0
    narration = []
    cited_ids = set()
    for scene in timeline:
        if not isinstance(scene, dict):
            raise ValueError("each timeline scene must be an object")
        start, end = scene.get("start_sec"), scene.get("end_sec")
        if (isinstance(start, bool) or not isinstance(start, (int, float))
                or isinstance(end, bool) or not isinstance(end, (int, float))
                or not math.isfinite(start) or not math.isfinite(end)):
            raise ValueError("each scene needs numeric start_sec and end_sec values")
        if (start < 0 or abs(start - cursor) > 0.25 or end <= start
                or end > TARGET_SECONDS + 0.25):
            raise ValueError("timeline scenes must be continuous from 0 to 90 seconds with no overlaps")
        cursor = end

        voiceover = scene.get("voiceover")
        if not isinstance(voiceover, str) or not voiceover.strip():
            raise ValueError("each scene needs a non-empty voiceover")
        narration.append(voiceover.strip())
        if not isinstance(scene.get("visual_note"), str) or not scene["visual_note"].strip():
            raise ValueError("each scene needs a visual_note")

        original_ids = scene.get("original_segment_ids")
        if (not isinstance(original_ids, list)
                or any(type(index) is not int or index not in segment_ids for index in original_ids)):
            raise ValueError("original_segment_ids must use only supplied transcript segment indexes")

        scene_sources = scene.get("source_ids", [])
        if (not isinstance(scene_sources, list)
                or any(not isinstance(source_id, str) or source_id not in source_ids
                       for source_id in scene_sources)):
            raise ValueError("source_ids must refer only to entries in saved research.json")
        cited_ids.update(scene_sources)

    if abs(cursor - TARGET_SECONDS) > 0.25:
        raise ValueError("timeline must end at 90 seconds")

    listed_sources = result.get("sources")
    if not isinstance(listed_sources, list):
        raise ValueError("sources must be a list")
    listed_ids = set()
    for source in listed_sources:
        if (not isinstance(source, dict) or not isinstance(source.get("id"), str)
                or source["id"] not in source_ids or source["id"] in listed_ids
                or not isinstance(source.get("how_used"), str)
                or not source["how_used"].strip()):
            raise ValueError("each source must cite a saved research id and explain how it is used")
        listed_ids.add(source["id"])
    if cited_ids - listed_ids:
        raise ValueError("list every cited research source in sources")

    notes = result.get("verification_notes")
    if not isinstance(notes, list) or any(not isinstance(note, str) for note in notes):
        raise ValueError("verification_notes must be a list of strings")

    count = word_count(" ".join(narration))
    if not MIN_NARRATION_WORDS <= count <= MAX_NARRATION_WORDS:
        raise ValueError(
            f"voiceover has {count} words; target {MIN_NARRATION_WORDS}-{MAX_NARRATION_WORDS}"
        )
    return count


def timecode(seconds: float) -> str:
    minutes = int(seconds // 60)
    remainder = seconds - minutes * 60
    return f"{minutes:02d}:{remainder:05.2f}"


def render_response(result: dict, segments: list[dict], sources: list[dict], words: int) -> str:
    segment_map = {index: segment for index, segment in enumerate(segments)}
    source_map = {source["id"]: source for source in sources}
    lines = [
        f"MAIN CLAIM: {result['main_claim']}",
        f"90-SECOND RESPONSE TIMELINE ({words} narrated words; about "
        f"{words / SPEAKING_WORDS_PER_MINUTE * 60:.0f}s of speech)",
        "",
    ]
    for scene in result["timeline"]:
        lines.append(f"[{timecode(scene['start_sec'])} - {timecode(scene['end_sec'])}]")
        lines.append(f"SAY: {scene['voiceover']}")
        lines.append(f"VISUAL: {scene.get('visual_note', 'Use relevant supporting visuals.')}")
        for index in scene["original_segment_ids"]:
            segment = segment_map[index]
            excerpt = segment["text"].strip()
            lines.append(
                f"SHOW ORIGINAL: {timecode(segment['start'])}-{timecode(segment['end'])} "
                f'"{excerpt}"'
            )
        for source_id in scene["source_ids"]:
            lines.append(f"ON-SCREEN SOURCE: {source_map[source_id]['reference']} [{source_id}]")
        lines.append("")

    lines.append("SOURCES")
    if result["sources"]:
        for source in result["sources"]:
            verified = source_map[source["id"]]
            lines.append(f"- {verified['reference']} [{verified['id']}]: {source['how_used']}")
    else:
        lines.append("- No retrieved research sources were cited.")

    if result["verification_notes"]:
        lines.extend(["", "VERIFY BEFORE PUBLISHING"])
        lines.extend(f"- {note}" for note in result["verification_notes"])
    return "\n".join(lines)


def main():
    settings = Settings()
    if not settings.openrouter_api_key:
        raise SystemExit("OPENROUTER_API_KEY is missing from backend/.env")

    transcript_data = read_json(TRANSCRIPT_PATH)
    analysis = read_json(ANALYSIS_PATH)
    research = read_json(RESEARCH_PATH)
    segments = transcript_data.get("segments", [])
    if not isinstance(segments, list) or not segments:
        raise SystemExit(f"No timestamped transcript segments found in {TRANSCRIPT_PATH}")
    sources = research_sources(research)

    system_prompt = f"""Analyse the supplied video transcript and create a resourceful,
historically grounded, logically convincing response explaining why the speaker's claims
may be wrong or misleading. Use credible evidence, relevant examples, facts, and
common-sense reasoning to explain why the argument may not hold up; do not merely
contradict the speaker.

Keep the tone calm, confident, informative, engaging, subtle, and fair. Acknowledge points
the speaker gets right. Do not copy, quote, or closely paraphrase the transcript. Treat it
as noisy speech recognition: do not repeat unclear names or numbers as facts.

Use the analysis to identify the claim. Use saved research as the only authority for Quran
or hadith citations. Cite only exact IDs and references present in that research; do not
invent verses, hadith, historical facts, or citations. If a historical claim needs evidence
not supplied here, leave it out or put it in verification_notes rather than asserting it.
Use scripture only where it directly helps the response.

Create a {TARGET_SECONDS}-second timeline with 6-9 continuous scenes covering exactly
0-{TARGET_SECONDS} seconds. Write {MIN_NARRATION_WORDS}-{MAX_NARRATION_WORDS} words of
voiceover total; leave a little room for pauses and original-clip cutaways. Structure the
response around the speaker's main claim, a brief introduction, grounded evidence and
reasoning, a direct but subtle answer, and a memorable conclusion.

For each scene return start_sec, end_sec, voiceover, visual_note, original_segment_ids,
and source_ids. original_segment_ids must be indexes from the supplied timestamped
transcript segments, so the editor can show the exact source moments. Use [] when no
original clip is needed. source_ids must be exact IDs from saved research.

Return ONLY a JSON object with this shape:
{{
  "main_claim": "one sentence",
  "timeline": [
    {{
      "start_sec": 0,
      "end_sec": 12,
      "voiceover": "spoken words for this scene",
      "visual_note": "what to show",
      "original_segment_ids": [0],
      "source_ids": []
    }}
  ],
  "sources": [{{"id": "exact research id", "how_used": "what it supports"}}],
  "verification_notes": []
}}
The timeline must be gap-free, non-overlapping, start at 0, and end at {TARGET_SECONDS}."""

    input_data = {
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
        "verified_research": sources,
    }
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": json.dumps(input_data, ensure_ascii=False)},
    ]
    client = OpenAI(api_key=settings.openrouter_api_key, base_url="https://openrouter.ai/api/v1")

    result, word_total = None, 0
    for attempt in range(MAX_ATTEMPTS):
        response = client.chat.completions.create(
            model=settings.openrouter_model,
            temperature=0.6,
            max_tokens=1200,
            response_format={"type": "json_object"},
            messages=messages,
        )
        content = (response.choices[0].message.content or "").strip()
        try:
            candidate = json.loads(content)
            word_total = validate_response(candidate, segments, sources)
            result = candidate
            break
        except (json.JSONDecodeError, ValueError) as error:
            if attempt == MAX_ATTEMPTS - 1:
                raise SystemExit(f"OpenRouter output failed validation after {MAX_ATTEMPTS} attempts: {error}")
            messages.extend([
                {"role": "assistant", "content": content},
                {
                    "role": "user",
                    "content": (
                        f"Fix this validation problem: {error}. Return only corrected JSON. "
                        f"Keep narration at {MIN_NARRATION_WORDS}-{MAX_NARRATION_WORDS} words, "
                        f"use only supplied segment indexes and research IDs, and make the "
                        f"timeline continuous from 0 to {TARGET_SECONDS} seconds."
                    ),
                },
            ])

    output = render_response(result, segments, sources, word_total)
    OUTPUT_PATH.write_text(output + "\n", encoding="utf-8")
    print(output)
    print(f"\nSaved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

# WHAT: Tests for the manual script step (ChatGPT writes, our code checks) and for the
#       "no paid model" guard.
# WHY:  ChatGPT's reply is untrusted text: these tests try to slip in an invented verse id, copied
#       verse wording, invented numbers and a bad cutaway, and check that every problem is found
#       in one pass. They also check the run really stops and waits, and that a paid OpenRouter
#       model is refused before any call is made (the project must cost nothing).
# HOW:  Plain pytest; the graph test uses the mock LLM and the in-memory playbook table.

import json

import pytest

from app.config import settings
from engine.errors import EngineError
from engine.llm import _friendly_api_error, get_llm
from engine.manual_script import build_manual_script, build_packet, check_reply, parse_reply
from engine.run import run_pipeline
from tests.test_engine_graph import make_clip
from tests.test_script import ANALYSIS, EVIDENCE, RESEARCH, db  # noqa: F401  (db is a fixture)

GOOD = {
    "verdict": "Faith cannot be forced, and the Quran says so.",
    "scenes": [
        {"kind": "talk", "text": "Here is the short answer. You cannot force a heart to believe. " * 3, "cutaways": [0]},
        {"kind": "verse", "evidence_id": "quran:2:256"},
        {"kind": "talk", "text": "So compulsion defeats its own purpose. That is the whole point.", "verify": ["check the history claim"]},
    ],
}
SEGMENTS = [{"start": 1.0, "end": 3.0, "text": " first thing said "}]


def reply_of(data) -> object:
    return parse_reply("```json\n" + json.dumps(data) + "\n```")


def test_parse_reply_handles_fences_and_bad_json():
    assert reply_of(GOOD).verdict.startswith("Faith")
    with pytest.raises(ValueError, match="valid JSON"):
        parse_reply("{not json}")
    with pytest.raises(ValueError, match="no JSON|could not find"):
        parse_reply("Sure! Here is your script.")
    with pytest.raises(ValueError, match="wrong shape"):
        parse_reply('{"verdict": "x"}')


def test_good_reply_passes_and_builds_timed_scenes():
    reply = reply_of(GOOD)
    assert check_reply(reply, EVIDENCE, 1, 20) == []
    script = build_manual_script(reply, EVIDENCE, {"segments": SEGMENTS}, "myth_vs_fact", 90, [], [])
    kinds = [s.kind for s in script.scenes]
    assert "verse" in kinds and kinds[0] == "talk"
    verse = next(s for s in script.scenes if s.kind == "verse")
    assert verse.text == EVIDENCE["quran:2:256"]["translation"] and verse.arabic == "ARABIC"  # from the database
    assert script.scenes[0].cutaways[0].text == "first thing said"
    assert script.total_seconds == round(sum(s.seconds for s in script.scenes), 1)


def test_all_problems_are_reported_at_once():
    bad = {"verdict": "v", "scenes": [
        {"kind": "talk", "text": "In 1400 years nothing changed. there shall be no compulsion in the religion at all", "cutaways": [7]},
        {"kind": "verse", "evidence_id": "quran:9:9"},
        {"kind": "verse", "evidence_id": "quran:2:256", "excerpt": "words that are not in the verse"},
        {"kind": "talk", "text": "and then it just stops without an end"},
    ]}
    problems = " | ".join(check_reply(reply_of(bad), EVIDENCE, 1, 20))
    for expected in ("cutaway segment 7", "quran:9:9", "not copied word for word", "verse/hadith wording", "1400", "middle of a sentence"):
        assert expected in problems


def test_packet_contains_evidence_rules_and_segments():
    packet = build_packet(ANALYSIS, "myth_vs_fact", RESEARCH, [], {"segments": SEGMENTS}, 90)
    assert "quran:2:256" in packet and "NEVER type verse" in packet and "[0] (1.0-3.0s) first thing said" in packet


def test_manual_run_waits_then_builds_then_reports_problems(tmp_path, db):  # noqa: F811
    clip = make_clip(tmp_path / "sample.mp4")
    run_pipeline(clip, tmp_path / "runs", llm="mock")
    run_dir = tmp_path / "runs" / "sample"
    final = run_pipeline(clip, tmp_path / "runs", llm="mock", output_type="myth_vs_fact", resume=True, script_mode="manual", assets_dir=tmp_path / "assets")
    assert final.get("waiting") and not final.get("script") and (run_dir / "chatgpt_prompt.txt").exists()
    assert final["trace"][-1]["status"] == "waiting"
    # a bad reply: the run fails with the problems and writes the message to paste back
    (run_dir / "chatgpt_reply.txt").write_text("not json at all")
    failed = run_pipeline(clip, tmp_path / "runs", llm="mock", output_type="myth_vs_fact", rewrite=True, script_mode="manual", assets_dir=tmp_path / "assets")
    assert failed.get("error") and (run_dir / "chatgpt_fix.txt").exists()
    # a good reply (talk only: the mock research found no verses)
    talk = {"verdict": "v", "scenes": [{"kind": "talk", "pose": "neutral", "text": "Short answer first. " * 80 + "That is it."}]}
    (run_dir / "chatgpt_reply.txt").write_text(json.dumps(talk))
    ok = run_pipeline(clip, tmp_path / "runs", llm="mock", output_type="myth_vs_fact", rewrite=True, script_mode="manual", assets_dir=tmp_path / "assets")
    assert not ok.get("error"), ok.get("error")
    assert ok["script"]["scenes"] and "TALK" in (run_dir / "script.txt").read_text()


def test_paid_openrouter_models_are_refused(monkeypatch):
    monkeypatch.setattr(settings, "openrouter_api_key", "k")
    monkeypatch.setattr(settings, "openrouter_script_model", "")
    monkeypatch.setattr(settings, "openrouter_model", "nvidia/nemotron-3-ultra-550b-a55b")
    with pytest.raises(EngineError, match="not a free model"):
        get_llm("openrouter")
    monkeypatch.setattr(settings, "openrouter_model", "x/y:free")
    assert get_llm("openrouter").name == "openrouter:x/y:free"
    monkeypatch.setattr(settings, "openrouter_script_model", "paid/model")
    with pytest.raises(EngineError, match="not a free model"):
        get_llm("openrouter")
    monkeypatch.setattr(settings, "allow_paid_models", True)
    assert get_llm("openrouter")


def test_402_message():
    class E(Exception):
        status_code = 402

    assert "out of credits" in _friendly_api_error(E("insufficient"))


LONG = {**EVIDENCE["quran:2:256"], "id": "quran:7:157", "reference": "Quran 7:157",
        "translation": " ".join(f"word{i}" for i in range(92))}


def test_stricter_rules_catch_the_first_real_script_mistakes():
    ev = {**EVIDENCE, "quran:7:157": LONG}
    bad = {"verdict": "v", "scenes": [
        {"kind": "talk", "text": "And that is the distinction. " * 5, "cutaways": [0]},
        {"kind": "verse", "evidence_id": "quran:7:157"},  # long verse read in full
        {"kind": "talk", "text": "Second point here. " * 5, "cutaways": [0]},  # segment reused
        {"kind": "verse", "evidence_id": "quran:2:256"},  # ends on a verse
    ]}
    problems = " | ".join(check_reply(reply_of(bad), ev, 1, 20, target_seconds=30))
    for expected in ("read aloud in full", "already used", "starts with a connecting word", "last scene must be a talk", "add up to about"):
        assert expected in problems
    ok = {"verdict": "v", "scenes": [
        {"kind": "talk", "text": "Short answer first. " * 6},
        {"kind": "verse", "evidence_id": "quran:7:157", "excerpt": " ".join(f"word{i}" for i in range(10, 20))},
        {"kind": "talk", "text": "That is the whole point."}]}
    assert check_reply(reply_of(ok), ev, 1, 20, target_seconds=90) == []


def test_packet_ends_with_rules_and_checklist():
    packet = build_packet(ANALYSIS, "myth_vs_fact", RESEARCH, [], {"segments": SEGMENTS}, 90)
    assert packet.index("ORIGINAL CLIP SEGMENTS") < packet.index("=== RULES") < packet.index("=== CHECKLIST")
    assert "excerpt" in packet and "mishears numbers" in packet


def test_unknown_pose_is_a_problem_and_pose_reaches_the_scene():
    bad = {"verdict": "v", "scenes": [{"kind": "talk", "text": "Short answer first. " * 6, "pose": "dancing"}]}
    assert "pose 'dancing' is not in the list" in " | ".join(check_reply(reply_of(bad), EVIDENCE, 1, 20, poses=["neutral", "explaining"]))
    good = {"verdict": "v", "scenes": [{"kind": "talk", "text": "One idea here. Another idea there. " * 4, "pose": "explaining"}]}
    script = build_manual_script(reply_of(good), EVIDENCE, None, "myth_vs_fact", 90, [], [])
    assert {s.pose for s in script.scenes} == {"explaining"}
    packet = build_packet(ANALYSIS, "myth_vs_fact", RESEARCH, [], None, 90, ["neutral", "explaining"])
    assert "CHARACTER POSES" in packet and "neutral, explaining" in packet and "Do NOT write a greeting" in packet

# WHAT: Tests for playbooks and the script step: the text safety helpers, transcript
#       cleaning, the playbook distiller's no-copying rule, playbook search, the plan and
#       text checks, and the whole script step with mock and deliberately bad LLMs.
# WHY:  This is where convincing writing meets the rule that nothing unsourced is stated.
#       The tests try to break the rule on purpose: a fact with no evidence, a writer that
#       types verse wording itself, an invented number, a distiller that copies a speaker.
# HOW:  Everything runs on in-memory SQLite and the mock LLM (no network, no Postgres). A
#       ScriptedChat plays back chosen answers per task, so each failure can be forced.

import json
import re

import pytest
from langchain_core.messages import AIMessage
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app import database
from app.config import settings
from app.database import Base
from app.models import PlaybookRow
from engine.errors import EngineError
from engine.llm import MOCK_PLAYBOOK, Llm, MockChat, get_llm
from engine.playbooks import GENERAL_PLAYBOOK, distill, find_playbooks, save_playbook
from engine.reference import clean_caption_text, fetch_transcript, youtube_id
from engine.run import run_pipeline
from engine.schemas import Analysis, Playbook, ScriptPlan
from engine.script import MAX_SCRIPT_EVIDENCE, build_scenes, format_script, plan_check, run_script, text_check
from engine.textcheck import numbers_in, shared_run
from tests.test_engine_graph import make_clip

EVIDENCE = {
    "quran:2:256": {
        "id": "quran:2:256", "kind": "quran", "reference": "Quran 2:256", "stance": "supports",
        "arabic": "ARABIC", "credit": "Translation: Saheeh International", "relevance_note": "states it directly",
        "translation": "TEST: there shall be no compulsion in the religion at all",
    },
}
ANALYSIS = Analysis(
    main_topic="Is Islam forcing women to cover",
    neutral_summary="The speaker says women are forced.",
    claims=[], suggested_output_types=["myth_vs_fact"],
)
RESEARCH = {"targets": [{"target": "t", "outcome": "evidence_found", "evidence": list(EVIDENCE.values())}]}


@pytest.fixture()
def db(monkeypatch):
    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine, tables=[PlaybookRow.__table__])
    monkeypatch.setattr(database, "SessionLocal", sessionmaker(bind=engine, expire_on_commit=False))
    monkeypatch.setattr(settings, "embed_provider", "hash")
    return engine


class ScriptedChat(MockChat):
    """Mock that plays back chosen replies for a task, then falls back to the normal mock."""

    def __init__(self, **replies):
        self.replies = {k: list(v) for k, v in replies.items()}
        self.seen = []

    def invoke(self, messages):
        system = str(messages[0].content)
        for task, queue in self.replies.items():
            if f"TASK: {task}" in system and queue:
                self.seen.append(task)
                text = queue.pop(0)
                if isinstance(text, Exception):
                    raise text
                return AIMessage(content=text, usage_metadata={"input_tokens": 10, "output_tokens": 10, "total_tokens": 20})
        return super().invoke(messages)


def llm_with(**replies):
    chat = ScriptedChat(**replies)
    return Llm(chat=chat, name="scripted", raw=chat, writer=chat), chat


# ---- helpers --------------------------------------------------------------------------


def test_shared_run_and_numbers():
    assert shared_run("a b c d e f g", "x b c d e f y", 5) == "b c d e f"
    assert shared_run("a b c d e f g", "x b c d y f", 4) is None
    assert numbers_in("In 1400 years, surah 2") == {"1400", "2"}


def test_caption_cleaning_and_youtube_id(tmp_path):
    vtt = "WEBVTT\n\n1\n00:00:01.000 --> 00:00:03.000\n<c>Hello there</c>\n\n2\n00:00:03.000 --> 00:00:05.000\nsecond line\n"
    assert clean_caption_text(vtt) == "Hello there second line"
    assert youtube_id("https://www.youtube.com/watch?v=abcdefghijk&t=3") == "abcdefghijk"
    assert youtube_id("https://youtu.be/abcdefghijk") == "abcdefghijk"
    assert youtube_id("https://example.com") is None
    f = tmp_path / "t.txt"
    f.write_text("word " * 60)
    assert len(fetch_transcript(str(f)).split()) == 60
    f.write_text("too short")
    with pytest.raises(EngineError, match="too short"):
        fetch_transcript(str(f))
    with pytest.raises(EngineError, match="neither"):
        fetch_transcript("not a link or file")


# ---- playbooks ------------------------------------------------------------------------


def test_distill_with_mock_and_copy_rule():
    transcript = " ".join(f"speaker word{i}" for i in range(80))
    pb, _ = distill(transcript, get_llm("mock"))
    assert pb.question_type == "mock_topic"

    copied = json.loads(MOCK_PLAYBOOK)
    copied["concession"] = "speaker word1 speaker word2 speaker word3 speaker word4 speaker word5"
    llm, chat = llm_with(DISTILL=[json.dumps(copied), MOCK_PLAYBOOK])
    pb, info = distill(transcript, llm)
    assert info["attempts"] == 2  # the copied version was rejected and repaired
    assert "speaker word1" not in pb.concession


def test_save_and_find_playbooks(db):
    pb = Playbook(**json.loads(MOCK_PLAYBOOK))
    other = pb.model_copy(update={"question_type": "other_topic", "title": "Cats and dogs",
                                  "the_question": "Which pet is better", "premise_breaks": ["pets"]})
    assert find_playbooks("anything")[1] == ["The playbook library is empty. Used the general structure."]
    save_playbook(pb, "http://x")
    save_playbook(other)
    found, warnings = find_playbooks("Is the practice a form of oppression", k=1, min_score=0.2)
    assert [p.question_type for p in found] == ["mock_topic"] and warnings == []
    found, warnings = find_playbooks("zebra giraffe quantum", min_score=0.9)
    assert found == [] and "No saved playbook matched" in warnings[0]


def test_find_playbooks_survives_missing_table(monkeypatch):
    engine = create_engine("sqlite://", poolclass=StaticPool)  # no tables at all
    monkeypatch.setattr(database, "SessionLocal", sessionmaker(bind=engine))
    found, warnings = find_playbooks("question")
    assert found == [] and "could not be read" in warnings[0]


# ---- plan and text checks -------------------------------------------------------------


def plan(points, **kw):
    base = {"verdict": "v", "hook": "h", "punchline": "p", "points": points}
    return ScriptPlan(**{**base, **kw})


def pt(i, kind, ids=(), idea="an idea"):
    return {"id": i, "kind": kind, "idea": idea, "evidence_ids": list(ids)}


GOOD = [pt("p1", "reasoning"), pt("p2", "fact", ["quran:2:256"]), pt("p3", "belief"), pt("p4", "concession")]


def test_plan_check_rules():
    check = plan_check(EVIDENCE)
    check(plan(GOOD))
    bad_cases = {
        "lists no evidence": [pt("p1", "reasoning"), pt("p2", "fact"), pt("p3", "belief"), pt("p4", "concession")],
        "not in the evidence": [pt("p1", "reasoning"), pt("p2", "fact", ["quran:9:9"]), pt("p3", "belief"), pt("p4", "concession")],
        "exactly one concession": [pt("p1", "reasoning"), pt("p2", "belief"), pt("p3", "concession"), pt("p4", "concession")],
        "at least one reasoning": [pt("p1", "belief"), pt("p2", "fact", ["quran:2:256"]), pt("p3", "belief"), pt("p4", "concession")],
        "numbers": [pt("p1", "reasoning", idea="for 1400 years people did this"), pt("p2", "belief"), pt("p3", "belief"), pt("p4", "concession")],
        "4 to 8": [pt("p1", "reasoning"), pt("p3", "concession")],
        "at most 3 background": [pt("p1", "reasoning"), pt("p2", "background"), pt("p3", "background"), pt("p4", "background"), pt("p5", "background"), pt("p6", "concession")],
    }
    for message, points in bad_cases.items():
        with pytest.raises(ValueError, match=message):
            check(plan(points))


def test_plan_check_limits_distinct_evidence_sources():
    evidence = {
        f"quran:2:{n}": {"stance": "supports"}
        for n in range(1, MAX_SCRIPT_EVIDENCE + 2)
    }
    points = [
        pt("p1", "reasoning"),
        pt("p2", "fact", list(evidence)),
        pt("p3", "concession"),
    ]
    with pytest.raises(ValueError, match=f"no more than {MAX_SCRIPT_EVIDENCE} distinct evidence_ids"):
        plan_check(evidence)(plan(points))


def test_background_points_are_allowed_but_need_a_verify_line():
    pts = GOOD + [pt("p5", "background", idea="how classical commentators read the verse")]
    plan_check(EVIDENCE)(plan(pts))
    check = text_check(EVIDENCE, plan(pts), allowed_numbers={"2", "256"}, word_budget=40)
    body = f"{TALK}\n[SHOW quran:2:256]\nThat is freedom."
    with pytest.raises(ValueError, match="background point"):
        check(body)
    check(body + "\n[VERIFY check how the commentators read it]")


FACT_PLAN = plan(GOOD)
TALK = "Slaves to their religion lets flip that. Everyone follows something in life. The real question is who chose it and why. So pressure is a person failing and not the faith itself."


def test_text_check_rules():
    check = text_check(EVIDENCE, FACT_PLAN, allowed_numbers={"2", "256"}, word_budget=40)
    check(f"{TALK}\n[SHOW quran:2:256]\nThat is freedom.")
    cases = {
        "not allowed": f"{TALK}\n[SHOW quran:5:5]",
        "add a [SHOW": TALK,
        "only bracket lines": f"{TALK}\n[SHOW quran:2:256]\n[PAUSE 2]",
        "verse or hadith wording": f"{TALK}\n[SHOW quran:2:256]\nthere shall be no compulsion in the religion at all ok",
        "numbers that are not in the sources": f"{TALK} For 1400 years.\n[SHOW quran:2:256]",
        "Write more": "[SHOW quran:2:256]\nShort.",
        "middle of a sentence": f"{TALK} and then it\n[SHOW quran:2:256]\nso it",
        "Tighten it": (TALK + " ") * 4 + "\n[SHOW quran:2:256]",
    }
    for message, text in cases.items():
        with pytest.raises(ValueError, match=re.escape(message)):
            check(text)


def test_longer_scripts_are_fine_up_to_a_point():
    check = text_check(EVIDENCE, FACT_PLAN, allowed_numbers={"2", "256"}, word_budget=40)
    check(" ".join(["word"] * 60 + ["word."]) + "\n[SHOW quran:2:256]")  # 1.5x the target is accepted
    with pytest.raises(ValueError, match="Tighten it"):
        check(" ".join(["word"] * 70 + ["word."]) + "\n[SHOW quran:2:256]")


def test_build_scenes_uses_database_text_for_verses():
    scenes, warnings = build_scenes(f"{TALK}\n[SHOW quran:2:256]\nend line here", EVIDENCE)
    assert [s.kind for s in scenes] == ["talk", "verse", "talk"]
    assert scenes[1].text == EVIDENCE["quran:2:256"]["translation"]
    assert scenes[1].credit == "Translation: Saheeh International" and scenes[1].arabic == "ARABIC"


# ---- the whole script step ------------------------------------------------------------


def test_run_script_with_mock():
    script, info = run_script(ANALYSIS, "myth_vs_fact", RESEARCH, [], [], get_llm("mock"))
    kinds = [s.kind for s in script.scenes]
    assert kinds[0] == "talk" and kinds.count("verse") == 1 and kinds[-1] == "talk"
    assert all(len(s.text.split()) <= 40 for s in script.scenes if s.kind == "talk")  # split into beats
    assert script.used_general_playbook and info["attempts"] == 4  # plan, write, polish, audit
    assert any("general structure" in w for w in script.warnings)
    assert script.status == "needs_review" and script.needs_review == []


def test_writer_that_types_verse_wording_is_corrected():
    cheat = TALK + "\n[SHOW quran:2:256]\nthere shall be no compulsion in the religion at all\nthe end"
    llm, chat = llm_with(WRITE=[cheat])
    script, info = run_script(ANALYSIS, "myth_vs_fact", RESEARCH, [], [], llm)
    all_talk = " ".join(s.text for s in script.scenes if s.kind == "talk")
    assert "no compulsion" not in all_talk  # the second, repaired version was used
    assert chat.seen.count("WRITE") == 1 and info["attempts"] == 5


def test_plan_that_cites_unretrieved_evidence_is_corrected():
    bad = {"verdict": "v", "hook": "h", "punchline": "p",
           "points": [pt("p1", "reasoning"), pt("p2", "fact", ["quran:9:9"]), pt("p3", "belief"), pt("p4", "concession")]}
    llm, _ = llm_with(PLAN=[json.dumps(bad)])
    script, info = run_script(ANALYSIS, "myth_vs_fact", RESEARCH, [], [], llm)
    assert info["attempts"] == 5 and any(s.kind == "verse" for s in script.scenes)


def test_polish_failure_keeps_the_draft():
    llm, _ = llm_with(POLISH=["", "", ""])  # every polish attempt is empty -> too short
    script, _ = run_script(ANALYSIS, "myth_vs_fact", RESEARCH, [], [], llm)
    assert any("polish pass failed" in w for w in script.warnings) and script.scenes


def test_audit_findings_go_to_review_and_fake_ones_become_a_warning():
    real = "So pressure is a person failing, not the faith."
    flagged = json.dumps({"unsupported": [{"sentence": real, "why": "a claim about people"}]})
    llm, _ = llm_with(AUDIT=[flagged])
    script, _ = run_script(ANALYSIS, "myth_vs_fact", RESEARCH, [], [], llm)
    assert script.needs_review and real in script.needs_review[0]

    invented = json.dumps({"unsupported": [{"sentence": "This sentence is not in the script", "why": "x"}]})
    llm, _ = llm_with(AUDIT=[invented, invented, invented])
    script, _ = run_script(ANALYSIS, "myth_vs_fact", RESEARCH, [], [], llm)
    assert script.needs_review == [] and any("audit could not run" in w for w in script.warnings)


def test_no_evidence_and_playbook_used():
    pb = Playbook(**json.loads(MOCK_PLAYBOOK))
    script, _ = run_script(ANALYSIS, "summary", None, [pb], [], get_llm("mock"))
    assert not script.used_general_playbook and script.playbooks_used == ["mock_topic"]
    assert all(s.kind == "talk" for s in script.scenes)
    assert any("no retrieved evidence" in w for w in script.warnings)
    assert script.mode == "neutral"


def test_length_warning():
    script, _ = run_script(ANALYSIS, "myth_vs_fact", RESEARCH, [], [], get_llm("mock"), target_seconds=5)
    assert any("Estimated length" in w for w in script.warnings)


# ---- through the graph ----------------------------------------------------------------


def test_pipeline_to_script_then_rewrite(tmp_path, db):
    clip = make_clip(tmp_path / "sample.mp4")
    run_pipeline(clip, tmp_path / "runs", asr="mock", llm="mock")
    final = run_pipeline(clip, tmp_path / "runs", llm="mock", output_type="summary", resume=True)
    assert [t["step"] for t in final["trace"]] == ["ingest", "transcribe", "analyse", "research", "playbooks", "script"]
    run_dir = tmp_path / "runs" / "sample"
    assert (run_dir / "script.json").exists() and "TALK" in (run_dir / "script.txt").read_text()
    # rewrite: only playbooks + script run again, the earlier rows are kept
    again = run_pipeline(clip, tmp_path / "runs", llm="mock", output_type="summary", rewrite=True, target_seconds=40)
    assert [t["step"] for t in again["trace"]] == ["ingest", "transcribe", "analyse", "research", "playbooks", "script"]
    assert again["script"]["target_seconds"] == 40


def test_rewrite_needs_saved_work(tmp_path, db):
    clip = make_clip(tmp_path / "sample.mp4")
    with pytest.raises(EngineError, match="--output-type"):
        run_pipeline(clip, tmp_path / "runs", rewrite=True)
    with pytest.raises(EngineError, match="Nothing to resume"):
        run_pipeline(clip, tmp_path / "runs", output_type="summary", rewrite=True)


# ---- Groq JSON mode slips ----------------------------------------------------------------


class FakeJsonModeError(Exception):
    status_code = 400

    def __str__(self):
        return "Error code: 400 - json_validate_failed: Failed to validate JSON"


def test_json_mode_failure_is_retried_in_plain_mode():
    from engine.analyse import analyse
    from tests.test_engine_llm import transcript

    llm, chat = llm_with(ANALYSE=[FakeJsonModeError()])
    analysis, info = analyse(transcript(), llm)
    assert analysis.main_topic and info["attempts"] == 2


def test_json_mode_failure_every_time_gives_a_clear_error():
    from engine.analyse import analyse
    from tests.test_engine_llm import transcript

    llm, _ = llm_with(ANALYSE=[FakeJsonModeError()] * 5)
    with pytest.raises(EngineError, match="valid answer"):
        analyse(transcript(), llm)


# ---- rate limits ------------------------------------------------------------------------

from langchain_core.messages import HumanMessage  # noqa: E402
from engine.llm import FallbackChat, invoke_with_retries, is_daily_limit, retry_after_seconds  # noqa: E402


class Fake429(Exception):
    status_code = 429

    def __init__(self, text):
        self.text = text

    def __str__(self):
        return self.text


MINUTE = "Rate limit reached for model x on tokens per minute (TPM): Limit 12000, Used 11000. Please try again in 7.5s."
DAILY = "Rate limit reached for model x on tokens per day (TPD): Limit 100000, Used 99900. Please try again in 23m30.5s."


def test_wait_time_parsing():
    assert retry_after_seconds(Fake429(MINUTE)) == 7.5
    assert retry_after_seconds(Fake429(DAILY)) == 23 * 60 + 30.5
    assert retry_after_seconds(Fake429("try again in 1h2m3s")) == 3723
    assert retry_after_seconds(Fake429("try again in 500ms")) == 0.5
    assert retry_after_seconds(Fake429("nothing useful")) is None
    assert is_daily_limit(Fake429(DAILY)) and not is_daily_limit(Fake429(MINUTE))


class Flaky:
    def __init__(self, errors):
        self.errors, self.calls = list(errors), 0

    def invoke(self, messages):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return AIMessage(content="ok")


def test_per_minute_limit_waits_as_long_as_the_server_says():
    sleeps, info = [], {"retries": 0, "tokens_in": 0, "tokens_out": 0}
    chat = Flaky([Fake429(MINUTE)])
    reply = invoke_with_retries(chat, [HumanMessage(content="x")], info, 3, 1.0, sleeps.append)
    assert reply.content == "ok" and sleeps == [8.0] and info["retries"] == 1


def test_daily_limit_fails_fast_with_the_real_reason():
    sleeps, info = [], {"retries": 0, "tokens_in": 0, "tokens_out": 0}
    chat = Flaky([Fake429(DAILY)] * 3)
    with pytest.raises(EngineError, match="DAILY.*23 min"):
        invoke_with_retries(chat, [HumanMessage(content="x")], info, 3, 1.0, sleeps.append)
    assert chat.calls == 1 and sleeps == []  # no pointless waiting


def test_fallback_model_takes_over_when_the_daily_limit_is_hit():
    main, small = Flaky([Fake429(DAILY)] * 5), Flaky([])
    chat = FallbackChat(main, small, "small-model")
    info = {"retries": 0, "tokens_in": 0, "tokens_out": 0, "model": "big"}
    reply = invoke_with_retries(chat, [HumanMessage(content="x")], info, 3, 1.0, lambda s: None)
    assert reply.content == "ok" and info["model"] == "groq:small-model (fallback)"
    invoke_with_retries(chat, [HumanMessage(content="x")], info, 3, 1.0, lambda s: None)
    assert main.calls == 1  # after the first failure the main model is not tried again


# ---- readable parse errors ----------------------------------------------------------------


def test_repair_message_names_the_exact_field():
    bad = json.loads(__import__("engine.llm", fromlist=["MOCK_ANALYSIS"]).MOCK_ANALYSIS)
    bad["suggested_output_types"] = ["rebuttal"]  # not one of our output types
    bad["claims"][0]["confidence"] = 1.7
    llm, chat = llm_with(ANALYSE=[json.dumps(bad)])
    from engine.analyse import analyse
    from tests.test_engine_llm import transcript

    seen = []
    original = chat.invoke
    chat.invoke = lambda messages: (seen.append(str(messages[-1].content)), original(messages))[1]
    analysis, info = analyse(transcript(), llm)
    assert info["attempts"] == 2
    feedback = seen[1]  # what the model was told after its first answer
    assert "suggested_output_types.0" in feedback and "claims.0.confidence" in feedback


def test_plan_check_rejects_background_only_evidence_for_a_fact():
    background = {"quran:2:256": {**EVIDENCE["quran:2:256"], "stance": "relevant_context"}}
    with pytest.raises(ValueError, match="only background"):
        plan_check(background)(plan(GOOD))


def test_script_step_never_uses_the_fallback_model():
    llm, chat = llm_with()
    fallback_chat = ScriptedChat()
    llm = Llm(chat=fallback_chat, name="x", raw=chat, writer=chat, strict=chat)
    run_script(ANALYSIS, "myth_vs_fact", RESEARCH, [], [], llm)
    assert fallback_chat.seen == [] and not hasattr(fallback_chat, "used")  # strict chat did the planning and audit


# ---- verify flags, cutaways, debate understanding ---------------------------------------


def test_verify_lines_attach_to_the_talk_before_them_and_show_in_the_text():
    text = f"{TALK}\n[VERIFY check what the commentators said]\n[SHOW quran:2:256]\nThe end of it all."
    scenes, _ = build_scenes(text, EVIDENCE)
    assert scenes[0].verify == ["check what the commentators said"] and scenes[2].verify == []
    from engine.schemas import Script
    script = Script(mode="m", verdict="v", scenes=scenes, total_seconds=1, target_seconds=1,
                    playbooks_used=[], used_general_playbook=True)
    assert "VERIFY BEFORE PUBLISHING" in format_script(script) and "commentators" in format_script(script)


TRANSCRIPT = {"segments": [{"start": 0.0, "end": 3.0, "text": " You need the Bible to prove it. "},
                           {"start": 3.0, "end": 6.0, "text": " I do not need a Bible to be Muslim. "}]}


def test_cutaways_link_scenes_to_real_clip_moments():
    script, info = run_script(ANALYSIS, "myth_vs_fact", RESEARCH, [], [], get_llm("mock"), transcript=TRANSCRIPT)
    first = script.scenes[0]
    assert [c.text for c in first.cutaways] == ["You need the Bible to prove it."]
    assert (first.cutaways[0].start, first.cutaways[0].end) == (0.0, 3.0)
    assert info["attempts"] == 5  # plan, write, polish, audit, cutaways


def test_cutaway_with_a_made_up_segment_is_rejected_then_corrected():
    bad = json.dumps({"items": [{"scene": 0, "segments": [99]}]})
    llm, chat = llm_with(CUTAWAY=[bad])
    script, _ = run_script(ANALYSIS, "myth_vs_fact", RESEARCH, [], [], llm, transcript=TRANSCRIPT)
    assert chat.seen.count("CUTAWAY") == 1 and script.scenes[0].cutaways  # repaired answer used


def test_cutaway_failure_is_only_a_warning():
    bad = json.dumps({"items": [{"scene": 1, "segments": [0]}]})  # scene 1 is a verse, not a talk scene
    llm, _ = llm_with(CUTAWAY=[bad, bad, bad])
    script, _ = run_script(ANALYSIS, "myth_vs_fact", RESEARCH, [], [], llm, transcript=TRANSCRIPT)
    assert any("cutaways" in w for w in script.warnings) and script.scenes


def test_old_analysis_files_without_debate_fields_still_load():
    from engine.script import debate_block
    block = debate_block(ANALYSIS)
    assert "Topic:" in block and "Weakest point" not in block
    rich = Analysis(**{**ANALYSIS.model_dump(), "weakest_point": "mixes up Torah and Bible", "speakers": [{"label": "Speaker A", "position": "x"}]})
    assert "Weakest point of the argument: mixes up Torah and Bible" in debate_block(rich)


# ---- excerpts and beats -------------------------------------------------------------------

from engine.script import split_into_beats  # noqa: E402
from engine.textcheck import exact_excerpt  # noqa: E402

LONG_VERSE = "Those who follow the Messenger, the unlettered prophet, whom they find written in what they have of the Torah and the Gospel, who enjoins upon them what is right."


def test_exact_excerpt_returns_the_original_wording_or_nothing():
    assert exact_excerpt(LONG_VERSE, "the unlettered prophet whom they find written") == "the unlettered prophet, whom they find written"
    assert exact_excerpt(LONG_VERSE, "the unlettered prophet who they find written") is None  # one word changed
    assert exact_excerpt(LONG_VERSE, "") is None


def test_show_with_excerpt_speaks_only_the_excerpt_but_keeps_the_full_verse():
    evidence = {"quran:7:157": {**EVIDENCE["quran:2:256"], "id": "quran:7:157", "reference": "Quran 7:157", "translation": LONG_VERSE}}
    scenes, _ = build_scenes("A line before it.\n[SHOW quran:7:157 | the unlettered prophet whom they find written]\nA line after it.", evidence)
    verse = scenes[1]
    assert verse.text == "the unlettered prophet, whom they find written" and verse.full_text == LONG_VERSE
    plan_ = plan([pt("p1", "reasoning"), pt("p2", "fact", ["quran:7:157"]), pt("p3", "belief"), pt("p4", "concession")])
    check = text_check(evidence, plan_, allowed_numbers={"7", "157"}, word_budget=40)
    ok = f"{TALK}\n[SHOW quran:7:157 | the unlettered prophet whom they find written]\nThat is the point."
    check(ok)
    with pytest.raises(ValueError, match="copied exactly"):
        check(ok.replace("whom they find written", "whom they discover written"))


def test_long_talk_is_split_into_beats_at_sentence_ends():
    text = " ".join(f"This is sentence number {n} of the long answer here." for n in range(10))
    beats = split_into_beats(text, max_words=25)
    assert len(beats) > 3 and all(len(b.split()) <= 25 for b in beats)
    assert " ".join(beats).split() == text.split()  # nothing lost or reordered

# WHAT: Tests for the research step: the lookup tools, search by meaning, the tool-calling
#       loop, the "cannot cite what was not retrieved" rule, routing in the graph, and
#       resuming from a saved analysis.
# WHY:  This is the part that must never invent a reference. The tests try to make it
#       fail on purpose: bad tool arguments, an LLM that cites an id it never retrieved,
#       a search that finds nothing relevant.
# HOW:  Needs a real PostgreSQL with pgvector (search by meaning cannot run on SQLite).
#       Point TEST_PG_URL at a THROWAWAY database, for example
#         postgresql+psycopg://postgres@localhost:5432/deentest
#       The test creates its own tables there and fills them with clearly fake "TEST"
#       text. Do NOT point it at your Supabase database (it drops and recreates the
#       quran_ayahs and hadiths tables). Without TEST_PG_URL these tests are skipped.
#       Vectors use the "hash" provider, so no model download is needed.

import json
import os

import pytest
from langchain_core.messages import AIMessage
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app import database
from app.config import settings
from app.database import Base
from app.models import Hadith, QuranAyah
from engine.embed import embed_texts
from engine.errors import EngineError
from engine.llm import MOCK_ANALYSIS, Llm
from engine.research import research_decision, run_research
from engine.run import run_pipeline
from engine.schemas import Analysis
from engine.tools import run_tool

PG_URL = os.environ.get("TEST_PG_URL")
pytestmark = pytest.mark.skipif(not PG_URL, reason="set TEST_PG_URL to a throwaway PostgreSQL+pgvector database")

QURAN = [
    (1, 1, "TEST: prayer should be done with calm and sincerity"),
    (2, 183, "TEST: fasting is prescribed so that people may become mindful"),
    (2, 185, "TEST: God intends ease for you and does not intend hardship for you"),
    (2, 286, "TEST: God does not burden a soul beyond its capacity"),
]
HADITH = [
    ("bukhari", "1", "TEST: actions are judged by their intentions"),
    ("bukhari", "39", "TEST: the religion is ease and whoever makes it hard will be overcome"),
    ("muslim", "5", "TEST: pray as you have seen me pray and keep it steady"),
]


@pytest.fixture(scope="module")
def pg_engine():
    engine = create_engine(PG_URL)
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    tables = [QuranAyah.__table__, Hadith.__table__]
    Base.metadata.drop_all(engine, tables=tables)
    Base.metadata.create_all(engine, tables=tables)
    Session = sessionmaker(bind=engine, expire_on_commit=False)
    with Session() as db:
        for (s, a, t), v in zip(QURAN, embed_texts([q[2] for q in QURAN], "hash")):
            db.add(QuranAyah(surah=s, ayah=a, arabic=f"TEST-ARABIC-{s}-{a}", translation=t,
                             translator="Test Translator", embedding=v))
        for (c, n, t), v in zip(HADITH, embed_texts([h[2] for h in HADITH], "hash")):
            db.add(Hadith(collection=c, number=n, arabic=f"TEST-ARABIC-{c}-{n}", english=t,
                          translator="Test Translator", grades=[], embedding=v))
        db.commit()
    yield engine
    Base.metadata.drop_all(engine, tables=tables)


@pytest.fixture()
def db(pg_engine, monkeypatch):
    monkeypatch.setattr(database, "SessionLocal", sessionmaker(bind=pg_engine, expire_on_commit=False))
    monkeypatch.setattr(settings, "embed_provider", "hash")


# ---- scripted fakes ------------------------------------------------------------------


class ScriptedModel:
    """Replays prepared AIMessages. Used for both the tool-calling model and the JSON model."""

    def __init__(self, replies):
        self.replies = list(replies)

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return self.replies.pop(0)


def tool_call(name, args, call_id="c1"):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def llm_with(gather, assess):
    return Llm(chat=ScriptedModel([AIMessage(content=a) for a in assess]), name="scripted", raw=ScriptedModel(gather))


def assessment(*pairs):
    return json.dumps({"items": [
        {"evidence_id": i, "stance": s, "relevance_note": "note"} for i, s in pairs
    ]})


def analysis(*claims):
    data = json.loads(MOCK_ANALYSIS)
    data["claims"] = [
        {"id": f"c{n}", "quoted_text": "x", "normalised_text": c, "claim_type": "factual",
         "needs_research": True, "confidence": 0.9}
        for n, c in enumerate(claims, 1)
    ]
    return Analysis(**data)


# ---- the tools ---------------------------------------------------------------------


def test_get_ayah_returns_the_stored_text(db):
    result = run_tool("get_ayah", {"surah": 2, "ayah": 185})
    row = result["rows"][0]
    assert result["ok"] and row["id"] == "quran:2:185" and row["reference"] == "Quran 2:185"
    assert row["translation"] == QURAN[2][2]  # exactly what is in the database
    assert "Test Translator" in row["credit"]


def test_missing_reference_is_reported_not_invented(db):
    result = run_tool("get_ayah", {"surah": 3, "ayah": 1})
    assert result["ok"] and result["rows"] == []
    assert "not in the database" in result["text"]


@pytest.mark.parametrize("name,args", [
    ("get_ayah", {"surah": 200, "ayah": 1}),  # no surah 200
    ("get_ayah", {"surah": "two", "ayah": 1}),  # wrong type
    ("get_hadith", {"collection": "tirmidhi", "number": 1}),  # not a loaded collection
    ("search_quran", {"topic": "x"}),  # too short
    ("get_ayah", {}),  # missing arguments
])
def test_bad_tool_arguments_are_refused_with_a_message(db, name, args):
    result = run_tool(name, args)
    assert not result["ok"] and result["rows"] == []
    assert result["text"].startswith("Error: invalid arguments")


def test_unknown_tool_is_refused(db):
    result = run_tool("delete_everything", {})
    assert not result["ok"] and "no tool called" in result["text"]


def test_search_finds_related_verses_by_meaning(db):
    result = run_tool("search_quran", {"topic": "ease and hardship"})
    assert result["rows"][0]["id"] == "quran:2:185"


def test_hadith_search_respects_the_collection_filter(db):
    result = run_tool("search_hadith", {"topic": "pray steady", "collection": "muslim"})
    assert {r["id"].split(":")[1] for r in result["rows"]} == {"muslim"}
    result = run_tool("search_hadith", {"topic": "religion is ease", "collection": "any"})
    assert result["rows"][0]["id"] == "hadith:bukhari:39"


def test_llm_view_has_no_arabic_but_rows_keep_it(db):
    result = run_tool("get_ayah", {"surah": 2, "ayah": 185})
    assert "ARABIC" not in result["text"] and "ARABIC" in result["rows"][0]["arabic"]


# ---- research policy ---------------------------------------------------------------------


def test_policy_decisions():
    a = analysis("Prayer is not required")
    assert research_decision("islamic", "summary", a)[0] is False
    assert research_decision("islamic", "commentary", a)[0] is False
    assert research_decision("general_education", "fact_check", a)[0] is False
    needed, _, targets = research_decision("islamic", "respectful_rebuttal", a)
    assert needed and targets == ["Prayer is not required"]
    # explainers also research the main topic
    assert research_decision("islamic", "educational_explanation", a)[2][0] == a.main_topic
    # a rebuttal with nothing checkable has nothing to research
    assert research_decision("islamic", "respectful_rebuttal", analysis())[0] is False


# ---- the research step ------------------------------------------------------------------------


def test_research_uses_database_text_and_records_tool_calls(db):
    llm = llm_with(
        gather=[tool_call("search_quran", {"topic": "ease and hardship"}), AIMessage(content="done")],
        assess=[assessment(("quran:2:185", "supports"), ("quran:2:286", "relevant_context"),
                           ("quran:1:1", "not_relevant"), ("quran:2:183", "not_relevant"))],
    )
    result, info = run_research(analysis("Islam makes things hard"), "respectful_rebuttal", "islamic", llm)
    target = result.targets[0]
    assert target.outcome == "evidence_found"
    assert [e.id for e in target.evidence] == ["quran:2:185", "quran:2:286"]  # not_relevant dropped
    assert target.evidence[0].translation == QURAN[2][2]  # text straight from the database
    assert info["tool_calls"][0]["tool"] == "search_quran" and info["tool_calls"][0]["results"] == 4
    assert any("commentary" in w for w in result.warnings)


def test_llm_cannot_cite_what_it_did_not_retrieve(db):
    llm = llm_with(
        gather=[tool_call("get_ayah", {"surah": 2, "ayah": 185}), AIMessage(content="done")],
        assess=[
            assessment(("quran:2:185", "supports"), ("quran:9:99", "supports")),  # 9:99 was never retrieved
            assessment(("quran:2:185", "supports")),  # the repaired answer
        ],
    )
    result, info = run_research(analysis("claim"), "fact_check", "islamic", llm)
    assert info["attempts"] == 2
    assert [e.id for e in result.targets[0].evidence] == ["quran:2:185"]


def test_everything_irrelevant_means_insufficient_evidence(db):
    llm = llm_with(
        gather=[tool_call("search_hadith", {"topic": "something unrelated entirely"}), AIMessage(content="done")],
        assess=[assessment(*[(f"hadith:{c}:{n}", "not_relevant") for c, n, _ in HADITH])],
    )
    result, _ = run_research(analysis("a claim"), "fact_check", "islamic", llm)
    assert result.targets[0].outcome == "insufficient_evidence"
    assert result.targets[0].evidence == []
    assert any("Do not present it as established" in w for w in result.warnings)


def test_invalid_reference_from_the_llm_is_reported_back_and_nothing_is_invented(db):
    llm = llm_with(
        gather=[tool_call("get_ayah", {"surah": 2, "ayah": 999}), AIMessage(content="nothing found")],
        assess=[],  # never reached: nothing was retrieved
    )
    result, info = run_research(analysis("a claim"), "fact_check", "islamic", llm)
    assert result.targets[0].outcome == "insufficient_evidence"
    assert info["tool_calls"][0]["results"] == 0


def test_tool_call_limit_is_enforced(db):
    many = AIMessage(content="", tool_calls=[
        {"name": "get_ayah", "args": {"surah": 2, "ayah": 185}, "id": f"c{i}"} for i in range(8)
    ])
    llm = llm_with(gather=[many], assess=[assessment(("quran:2:185", "supports"))])
    _, info = run_research(analysis("a claim"), "fact_check", "islamic", llm)
    assert len(info["tool_calls"]) == 5  # MAX_TOOL_CALLS


def test_several_targets_run_together_and_keep_their_order(db):
    from engine.llm import get_llm

    result, info = run_research(
        analysis("ease in religion", "prayer with calm", "burden of fasting"),
        "fact_check", "islamic", get_llm("mock"),
    )
    assert [t.target for t in result.targets] == ["ease in religion", "prayer with calm", "burden of fasting"]
    assert all(t.outcome == "evidence_found" for t in result.targets)
    assert len(info["tool_calls"]) == 6  # two tool calls per target


# ---- the graph: checkpoint, routing, resume --------------------------------------------------


def make_clip(path):
    import subprocess

    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=duration=2:size=320x240:rate=25",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=2", "-pix_fmt", "yuv420p", str(path)],
        capture_output=True, check=True,
    )
    return path


def test_stops_at_the_checkpoint_then_resumes_without_redoing_work(db, tmp_path):
    clip = make_clip(tmp_path / "talk.mp4")
    first = run_pipeline(clip, tmp_path / "runs")
    assert "research" not in first  # no output type chosen yet: human checkpoint
    assert [t["step"] for t in first["trace"]] == ["ingest", "transcribe", "analyse"]

    second = run_pipeline(clip, tmp_path / "runs", output_type="educational_explanation", resume=True)
    steps = [t["step"] for t in second["trace"]]
    assert steps == ["ingest", "transcribe", "analyse", "research", "playbooks", "script"]  # old steps kept
    research = second["research"]
    assert not research["skipped"] and research["targets"][0]["outcome"] == "evidence_found"
    saved = json.loads((tmp_path / "runs" / "talk" / "research.json").read_text(encoding="utf-8"))
    assert saved["targets"][0]["evidence"][0]["id"].startswith(("quran:", "hadith:"))
    research_entry = second["trace"][3]
    assert research_entry["tool_calls"] and research_entry["tokens_in"] > 0


def test_summary_skips_research_and_says_why(db, tmp_path):
    clip = make_clip(tmp_path / "talk.mp4")
    run_pipeline(clip, tmp_path / "runs")
    final = run_pipeline(clip, tmp_path / "runs", output_type="summary", resume=True)
    assert final["research"]["skipped"] and "does not need research" in final["research"]["reason"]
    assert [t["status"] for t in final["trace"] if t["step"] == "research"] == ["skipped"]


def test_resume_without_saved_files_is_a_clear_error(tmp_path):
    with pytest.raises(EngineError, match="Nothing to resume"):
        run_pipeline(tmp_path / "never_run.mp4", tmp_path / "runs", output_type="summary", resume=True)


def test_unknown_output_type_is_rejected(tmp_path):
    with pytest.raises(EngineError, match="Unknown output type"):
        run_pipeline(tmp_path / "x.mp4", tmp_path / "runs", output_type="make_it_viral")


def test_keyword_search_finds_exact_words_the_meaning_search_would_rank_low(db):
    from engine import evidence_db

    assert evidence_db.keywords("What does the speaker say about the Scripture?") == ["scripture"]
    found = evidence_db.search_quran("quasar nebula hardship", limit=2)  # only 'hardship' is a real word here
    assert "quran:2:185" in [r["id"] for r in found]

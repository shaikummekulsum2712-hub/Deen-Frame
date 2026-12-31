# WHAT: Tests for the LLM layer and the analyse step: the generate -> validate -> repair
#       loop, retries with backoff, fail-fast on bad API keys, the "quote must be in the
#       transcript" meaning check, and timestamps added by code.
# WHY:  These are the reliability rules of the engine. A fake model lets us make it fail
#       on purpose (bad JSON, invented quotes, 429 errors) and prove it recovers or stops
#       correctly, with no API key or internet needed.
# HOW:  FakeLlm replays a list of replies; an item that is an Exception is raised instead.
#       sleep is replaced by a no-op so the backoff tests run instantly.

import json
import sys
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

from engine.analyse import analyse
from engine.errors import EngineError
from engine.llm import MOCK_ANALYSIS, Llm, call_structured, call_text
from engine.schemas import Analysis
from engine.transcribe import MOCK_SEGMENTS, transcribe

NO_SLEEP = lambda seconds: None


class HttpError(Exception):
    def __init__(self, status_code):
        super().__init__(f"http {status_code}")
        self.status_code = status_code


class FakeLlm:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0
        self.last_messages = None

    def invoke(self, messages):
        self.calls += 1
        self.last_messages = messages
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return AIMessage(content=item, usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15})


def llm_with(*replies):
    fake = FakeLlm(replies)
    return Llm(chat=fake, name="fake"), fake


def transcript():
    return transcribe("x.wav", provider="mock")


# ---- generate -> validate -> repair --------------------------------------------


def test_valid_answer_passes_first_time():
    llm, fake = llm_with(MOCK_ANALYSIS)
    result, info = call_structured(llm, Analysis, "sys", "user", sleep=NO_SLEEP)
    assert result.main_topic.startswith("Whether praying")
    assert info["attempts"] == 1 and fake.calls == 1
    assert info["tokens_in"] == 10 and info["tokens_out"] == 5


def test_invalid_json_is_repaired_on_second_try():
    llm, fake = llm_with("this is not json at all", MOCK_ANALYSIS)
    result, info = call_structured(llm, Analysis, "sys", "user", sleep=NO_SLEEP)
    assert info["attempts"] == 2
    # the repair request must tell the model what was wrong
    assert "rejected" in fake.last_messages[-1].content


def test_schema_violation_is_repaired():
    bad = json.loads(MOCK_ANALYSIS)
    bad["claims"][0]["claim_type"] = "rumour"  # not an allowed value
    llm, _ = llm_with(json.dumps(bad), MOCK_ANALYSIS)
    result, info = call_structured(llm, Analysis, "sys", "user", sleep=NO_SLEEP)
    assert info["attempts"] == 2 and result.claims[0].claim_type == "opinion"


def test_gives_up_after_max_repairs_with_clear_error():
    llm, fake = llm_with("nope", "nope", "nope")
    with pytest.raises(EngineError, match="3 tries"):
        call_structured(llm, Analysis, "sys", "user", max_repairs=2, sleep=NO_SLEEP)
    assert fake.calls == 3


def test_call_text_uses_validated_fallback_after_repairs():
    fake = FakeLlm(["one two three", "one two three"])

    def check(text):
        if len(text.split()) > 2:
            raise ValueError("hard limit is two words")

    text, info = call_text(
        fake, "fake", "sys", "user", check=check, max_repairs=1,
        fallback=lambda rejected: "one two.",
    )

    assert text == "one two."
    assert fake.calls == 2 and info["fallback_used"] is True
    assert "hard limit is two words" in fake.last_messages[-1].content


# ---- retries for API failures -----------------------------------------------------


def test_rate_limit_is_retried_then_succeeds():
    llm, fake = llm_with(HttpError(429), HttpError(503), MOCK_ANALYSIS)
    result, info = call_structured(llm, Analysis, "sys", "user", sleep=NO_SLEEP)
    assert info["retries"] == 2 and fake.calls == 3


def test_bad_api_key_fails_fast_without_retrying():
    llm, fake = llm_with(HttpError(401), MOCK_ANALYSIS)
    with pytest.raises(EngineError, match="API key"):
        call_structured(llm, Analysis, "sys", "user", sleep=NO_SLEEP)
    assert fake.calls == 1


def test_retries_stop_at_the_maximum():
    llm, fake = llm_with(*[HttpError(429)] * 5)
    with pytest.raises(EngineError, match="rate limit"):
        call_structured(llm, Analysis, "sys", "user", max_retries=2, sleep=NO_SLEEP)
    assert fake.calls == 3


# ---- the analyse step -------------------------------------------------------------


def test_analyse_adds_timestamps_from_the_transcript():
    llm, _ = llm_with(MOCK_ANALYSIS)
    analysis, info = analyse(transcript(), llm)
    first, second = analysis.claims
    assert (first.start, first.end) == (MOCK_SEGMENTS[0].start, MOCK_SEGMENTS[0].end)
    assert (second.start, second.end) == (MOCK_SEGMENTS[1].start, MOCK_SEGMENTS[1].end)


def test_invented_quote_is_rejected_then_repaired():
    invented = json.loads(MOCK_ANALYSIS)
    invented["claims"][0]["quoted_text"] = "prayer was never required of anyone"  # not in the transcript
    llm, fake = llm_with(json.dumps(invented), MOCK_ANALYSIS)
    analysis, info = analyse(transcript(), llm)
    assert info["attempts"] == 2
    assert "not in the transcript" in fake.last_messages[-1].content


def test_llm_cannot_set_timestamps_itself():
    sneaky = json.loads(MOCK_ANALYSIS)
    sneaky["claims"][0]["start"] = 99.0
    sneaky["claims"][0]["end"] = 100.0
    llm, _ = llm_with(json.dumps(sneaky))
    analysis, _ = analyse(transcript(), llm)
    assert analysis.claims[0].start == 0.0


def test_duplicate_claim_ids_are_rejected():
    dup = json.loads(MOCK_ANALYSIS)
    dup["claims"][1]["id"] = "c1"
    llm, _ = llm_with(json.dumps(dup), MOCK_ANALYSIS)
    _, info = analyse(transcript(), llm)
    assert info["attempts"] == 2


def test_groq_without_key_gives_clear_error(monkeypatch):
    from app.config import settings
    from engine.llm import get_llm

    monkeypatch.setattr(settings, "groq_api_key", "")
    with pytest.raises(EngineError, match="GROQ_API_KEY"):
        get_llm("groq")


def test_openrouter_without_key_gives_clear_error(monkeypatch):
    from app.config import settings
    from engine.llm import get_llm

    monkeypatch.setattr(settings, "openrouter_api_key", "")
    with pytest.raises(EngineError, match="OPENROUTER_API_KEY"):
        get_llm("openrouter")


def test_openrouter_uses_configured_model_and_api_endpoint(monkeypatch):
    from app.config import settings
    from engine.llm import get_llm

    calls = []

    class FakeChatOpenAI:
        def __init__(self, **kwargs):
            calls.append(kwargs)

        def bind(self, **kwargs):
            return self

    monkeypatch.setattr(settings, "openrouter_api_key", "test-key")
    monkeypatch.setattr(settings, "openrouter_model", "provider/model:free")
    monkeypatch.setitem(sys.modules, "langchain_openai", SimpleNamespace(ChatOpenAI=FakeChatOpenAI))

    llm = get_llm("openrouter")

    assert llm.name == "openrouter:provider/model:free"
    assert calls[0]["api_key"] == "test-key"
    assert calls[0]["model"] == "provider/model:free"
    assert calls[0]["base_url"] == "https://openrouter.ai/api/v1"

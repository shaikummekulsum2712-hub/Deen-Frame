# WHAT: Everything about talking to an LLM: choosing the provider (mock or Groq), and
#       call_structured(), which asks for JSON that matches a Pydantic schema and does
#       generate -> validate -> repair, with retries for temporary API failures.
# WHY:  Two different problems need two different loops (lessons 2.4 and 2.9):
#         1. The model's ANSWER can be wrong or malformed -> validate, then ask it to fix it.
#         2. The API CALL can fail (rate limit, network) -> wait and retry, but never retry
#            a bad API key or a bad request, those can only fail again.
# HOW:  get_llm("groq") builds the Groq chat model in JSON mode (the API guarantees valid
#       JSON syntax). call_structured() then checks the JSON against the schema AND an
#       optional meaning-check function. If either fails, it sends the error back to the
#       model and tries again, up to max_repairs times. Needs GROQ_API_KEY in .env.
#       The "mock" provider returns a fixed answer so the whole flow runs offline.

import random
import time
from dataclasses import dataclass

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import PydanticOutputParser

from app.config import settings
from engine.errors import EngineError

# the fixed answer the mock model gives for the mock transcript
MOCK_ANALYSIS = """{
  "main_topic": "Whether praying five times a day is too hard to keep up with",
  "neutral_summary": "The speaker says some people find five daily prayers too difficult and time-consuming.",
  "claims": [
    {"id": "c1", "quoted_text": "praying five times a day is too hard",
     "normalised_text": "Praying five times a day is too hard to do.",
     "claim_type": "opinion", "needs_research": false, "confidence": 0.9},
    {"id": "c2", "quoted_text": "it takes too much time out of a busy life",
     "normalised_text": "Prayer takes too much time out of a busy life.",
     "claim_type": "opinion", "needs_research": false, "confidence": 0.85}
  ],
  "suggested_output_types": ["educational_explanation", "myth_vs_fact", "respectful_rebuttal"],
  "unclear_parts": []
}"""

# status codes that are worth retrying: rate limit and temporary server trouble
RETRY_STATUS = {429, 500, 502, 503, 504}
RETRY_ERROR_NAMES = {"APIConnectionError", "APITimeoutError", "Timeout", "ConnectError", "ReadTimeout"}


@dataclass
class Llm:
    chat: object  # anything with .invoke(messages)
    name: str  # shown in the trace


def get_llm(provider: str) -> Llm:
    if provider == "mock":
        return Llm(chat=FakeListChatModel(responses=[MOCK_ANALYSIS]), name="mock")
    if provider == "groq":
        if not settings.groq_api_key:
            raise EngineError("GROQ_API_KEY is not set. Add it to backend/.env (free key from console.groq.com).")
        from langchain_groq import ChatGroq

        # max_retries=0: we do our own visible retries below, so the trace shows them
        chat = ChatGroq(
            model=settings.groq_model, api_key=settings.groq_api_key,
            temperature=0.2, timeout=60, max_retries=0,
        )
        return Llm(chat=chat.bind(response_format={"type": "json_object"}), name=f"groq:{settings.groq_model}")
    raise EngineError(f"Unknown LLM provider: {provider}")


def _friendly_api_error(e: Exception) -> str:
    status = getattr(e, "status_code", None)
    if status in (401, 403):
        return "The API key was rejected. Check GROQ_API_KEY in backend/.env."
    if status == 429:
        return "The free-tier rate limit is still being hit after retries. Wait a minute and run again."
    if status == 400:
        return f"The API rejected the request (bad request): {str(e)[:200]}"
    return f"The LLM call failed: {type(e).__name__}: {str(e)[:200]}"


def _invoke_with_retries(chat, messages, info, max_retries, base_delay, sleep):
    for n in range(max_retries + 1):
        try:
            reply = chat.invoke(messages)
        except Exception as e:
            retryable = getattr(e, "status_code", None) in RETRY_STATUS or type(e).__name__ in RETRY_ERROR_NAMES
            if not retryable or n == max_retries:
                raise EngineError(_friendly_api_error(e))
            # exponential backoff (1s, 2s, 4s...) plus random jitter so retries don't line up
            sleep(base_delay * 2**n + random.uniform(0, base_delay))
            info["retries"] += 1
            continue
        usage = getattr(reply, "usage_metadata", None) or {}
        info["tokens_in"] += usage.get("input_tokens", 0)
        info["tokens_out"] += usage.get("output_tokens", 0)
        return reply


def call_structured(llm, schema, system, user, check=None,
                    max_repairs=2, max_retries=3, base_delay=1.0, sleep=time.sleep):
    """Return (validated_object, info). Raises EngineError if it cannot get a valid answer."""
    parser = PydanticOutputParser(pydantic_object=schema)
    messages = [
        SystemMessage(content=system + "\n\n" + parser.get_format_instructions()),
        HumanMessage(content=user),
    ]
    info = {"model": llm.name, "tokens_in": 0, "tokens_out": 0, "attempts": 0, "retries": 0}
    last_problem = ""
    for attempt in range(max_repairs + 1):
        info["attempts"] = attempt + 1
        reply = _invoke_with_retries(llm.chat, messages, info, max_retries, base_delay, sleep)
        text = reply.content
        try:
            result = parser.parse(text)  # syntax + schema check
            if check:
                check(result)  # meaning check, raises ValueError with a clear sentence
            return result, info
        except (OutputParserException, ValueError) as e:
            last_problem = str(e)[:500]
            # repair: show the model its own answer and exactly what was wrong with it
            messages.append(AIMessage(content=text))
            messages.append(HumanMessage(
                content=f"That answer was rejected: {last_problem}\nFix it and return only the corrected JSON."
            ))
    raise EngineError(f"The model could not produce a valid answer after {max_repairs + 1} tries. Last problem: {last_problem}")

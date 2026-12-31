# WHAT: Everything about talking to an LLM: choosing the provider (mock, OpenRouter, or Groq),
#       call_structured() (JSON that matches a Pydantic schema, with generate -> validate
#       -> repair), and invoke_with_retries() (backoff for temporary API failures).
#       Llm.chat is for JSON answers; Llm.raw is the plain model used for tool calling.
# WHY:  Two different problems need two different loops (lessons 2.4 and 2.9):
#         1. The model's ANSWER can be wrong or malformed -> validate, then ask it to fix it.
#         2. The API CALL can fail (rate limit, network) -> wait and retry, but never retry
#            a bad API key or a bad request, those can only fail again.
# HOW:  get_llm("openrouter") builds an OpenRouter chat model in JSON mode.
#       call_structured() then checks the JSON against the schema AND an
#       optional meaning-check function. If either fails, it sends the error back to the
#       model and tries again, up to max_repairs times. Needs OPENROUTER_API_KEY in .env.
#       The "mock" provider is a small rule-based fake (MockChat) so the whole flow, even
#       tool calling, runs offline and in tests.

import json
import random
import re
import time
from dataclasses import dataclass

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import ValidationError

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

# the fixed answer the mock model gives when asked to distill an example video
MOCK_PLAYBOOK = """{
  "question_type": "mock_topic",
  "title": "Mock playbook",
  "the_question": "Is the practice a form of oppression?",
  "verdict_style": "States plainly in the first line that the claim is mistaken.",
  "premise_breaks": ["The claim assumes choice is absent", "The claim confuses culture with religion"],
  "concession": "Admits that some people are pressured and that this is wrong.",
  "reasoning_moves": ["Everyone submits to some authority, so the question is whether it was chosen"],
  "hooks": ["Open by flipping the accusation back on the question"],
  "punchlines": ["Close with a question about who gets to decide"],
  "tone_notes": "Confident, warm, direct.",
  "factual_claims_made": []
}"""

# status codes that are worth retrying: rate limit and temporary server trouble
RETRY_STATUS = {429, 500, 502, 503, 504}
RETRY_ERROR_NAMES = {"APIConnectionError", "APITimeoutError", "Timeout", "ConnectError", "ReadTimeout"}


@dataclass
class Llm:
    chat: object  # anything with .invoke(messages); answers in JSON (used by call_structured)
    name: str  # shown in the trace
    raw: object = None  # the plain model, used for tool calling (it needs .bind_tools)
    writer: object = None  # plain model with a warmer temperature, for writing the script
    strict: object = None  # JSON-mode model that never falls back to the small model (used for the script)
    script_name: str = ""  # label for the script step's model when it differs from name


def _usage(messages, content: str) -> dict:
    # rough token counts so the mock shows realistic numbers in the trace
    tokens_in = sum(len(str(m.content)) for m in messages) // 4
    return {"input_tokens": tokens_in, "output_tokens": len(content) // 4 + 1, "total_tokens": tokens_in + len(content) // 4 + 1}


class MockChat:
    """A rule-based stand-in for an LLM. Each prompt starts with 'TASK: ...' and the mock
    answers according to that task. It is not smart, it just lets the flow run offline."""

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        system = str(messages[0].content)
        calls = []
        if "TASK: GATHER" in system:
            content = "Enough evidence gathered."
            if not any(isinstance(m, ToolMessage) for m in messages):
                target = str(messages[1].content).split("about:", 1)[-1].strip()
                content = ""
                calls = [
                    {"name": "search_quran", "args": {"topic": target}, "id": "mock_call_1"},
                    {"name": "search_hadith", "args": {"topic": target, "collection": "any"}, "id": "mock_call_2"},
                ]
        elif "TASK: ASSESS" in system:
            ids = re.findall(r"\[((?:quran|hadith):[^\]]+)\]", str(messages[-1].content))
            items = [
                {"evidence_id": i, "stance": "relevant_context",
                 "relevance_note": "Mock assessment: retrieved because its meaning matches the topic."}
                for i in ids
            ]
            content = json.dumps({"items": items})
        elif "TASK: DISTILL" in system:
            content = MOCK_PLAYBOOK
        elif "TASK: PLAN" in system:
            ids = re.findall(r"\[((?:quran|hadith):[^\]]+)\][^\n(]*\((?:supports|partially_supports|contradicts);", str(messages[1].content))  # evidence that states a point
            points = [{"id": "p1", "kind": "reasoning", "idea": "Everyone follows some authority, so the real question is whether it was chosen.", "evidence_ids": []}]
            if ids:
                points.append({"id": "p2", "kind": "fact", "idea": "The text itself speaks to this.", "evidence_ids": [ids[0]]})
            points.append({"id": "p3", "kind": "concession", "idea": "Some people do face pressure, and that is wrong.", "evidence_ids": []})
            points.append({"id": "p5", "kind": "reasoning", "idea": "A rule followed by choice is different from a rule imposed.", "evidence_ids": []})
            points.append({"id": "p4", "kind": "belief", "idea": "Muslims believe their obedience is a free choice.", "evidence_ids": []})
            content = json.dumps({"verdict": "It is a choice, not a cage.", "hook": "Slaves to their religion? Let's flip that.",
                                  "points": points, "punchline": "Choosing who you follow is called freedom."})
        elif "TASK: WRITE" in system or "TASK: POLISH" in system:
            if "TASK: POLISH" in system:
                content = str(messages[1].content).split("DRAFT:\n", 1)[-1].strip()
            else:
                plan = json.loads(str(messages[1].content).split("PLAN:\n", 1)[-1].split("\n\nEVIDENCE", 1)[0])
                lines = [plan["hook"], "Everyone follows something. The real question is who chose it."]
                for p in plan["points"]:
                    for i in p["evidence_ids"] if p["kind"] == "fact" else []:
                        lines.append(f"[SHOW {i}]")
                        lines.append("So pressure is a person failing, not the faith.")
                lines.append(plan["punchline"])
                want = int(re.search(r"About (\d+) words", str(messages[0].content)).group(1)) if "About" in str(messages[0].content) else 0
                while sum(len(l.split()) for l in lines if not l.startswith("[")) < want * 0.8:
                    lines.insert(-1, "That is the whole point, and it matters more than most people think.")
                content = "\n".join(lines)
        elif "TASK: CUTAWAY" in system:
            content = '{"items": [{"scene": 0, "segments": [0]}]}'
        elif "TASK: AUDIT" in system:
            content = '{"unsupported": []}'
        else:
            content = MOCK_ANALYSIS
        return AIMessage(content=content, tool_calls=calls, usage_metadata=_usage(messages, content))


def require_free_model(model: str):
    """Stop before any call is made if the OpenRouter model is a paid one (the project must cost nothing)."""
    if not model or settings.allow_paid_models:
        return
    if model.endswith(":free") or model == "openrouter/free":
        return
    raise EngineError(
        f"OpenRouter model '{model}' is not a free model (free ones end in ':free'), so it would use your credits. "
        "Pick a ':free' model in backend/.env (OPENROUTER_MODEL), or set ALLOW_PAID_MODELS=true if you really want to pay.")


def get_llm(provider: str) -> Llm:
    if provider == "mock":
        return Llm(chat=MockChat(), name="mock", raw=MockChat(), writer=MockChat())
    if provider == "openrouter":
        if not settings.openrouter_api_key:
            raise EngineError("OPENROUTER_API_KEY is not set. Add it to backend/.env.")
        from langchain_openai import ChatOpenAI

        model = settings.openrouter_model
        require_free_model(model)
        require_free_model(settings.openrouter_script_model)
        chat = ChatOpenAI(
            model=model, api_key=settings.openrouter_api_key,
            base_url="https://openrouter.ai/api/v1",
            temperature=0.2, timeout=60, max_retries=0,
        )
        writer = ChatOpenAI(
            model=model, api_key=settings.openrouter_api_key,
            base_url="https://openrouter.ai/api/v1",
            temperature=0.7, timeout=60, max_retries=0,
        )
        json_chat = chat.bind(response_format={"type": "json_object"})
        script_model = settings.openrouter_script_model or model
        strict, script_writer = json_chat, writer
        if script_model != model:  # a stronger model only for planning and writing the script
            big = ChatOpenAI(model=script_model, api_key=settings.openrouter_api_key,
                             base_url="https://openrouter.ai/api/v1", temperature=0.2, timeout=120, max_retries=0)
            strict = big.bind(response_format={"type": "json_object"})
            script_writer = ChatOpenAI(model=script_model, api_key=settings.openrouter_api_key,
                                       base_url="https://openrouter.ai/api/v1", temperature=0.7, timeout=120, max_retries=0)
        return Llm(
            chat=json_chat,
            strict=strict,
            name=f"openrouter:{model}",
            script_name=f"openrouter:{script_model}",
            raw=chat,
            writer=script_writer,
        )
    if provider == "groq":
        if not settings.groq_api_key:
            raise EngineError("GROQ_API_KEY is not set. Add it to backend/.env (free key from console.groq.com).")
        from langchain_groq import ChatGroq

        # max_retries=0: we do our own visible retries below, so the trace shows them
        chat = ChatGroq(
            model=settings.groq_model, api_key=settings.groq_api_key,
            temperature=0.2, timeout=60, max_retries=0,
        )
        # a warmer model for writing: low temperature is for facts, writing needs some variety
        writer = ChatGroq(
            model=settings.groq_model, api_key=settings.groq_api_key,
            temperature=0.7, timeout=60, max_retries=0,
        )
        raw, json_chat = chat, chat.bind(response_format={"type": "json_object"})  # JSON mode for structured answers
        if settings.groq_fallback_model:
            def small(temperature):
                return ChatGroq(model=settings.groq_fallback_model, api_key=settings.groq_api_key,
                                temperature=temperature, timeout=60, max_retries=0)
            name = settings.groq_fallback_model
            small_chat = small(0.2)
            raw = FallbackChat(chat, small_chat, name)
            json_chat = FallbackChat(json_chat, small_chat.bind(response_format={"type": "json_object"}), name)
        return Llm(
            chat=json_chat,
            strict=chat.bind(response_format={"type": "json_object"}),
            name=f"groq:{settings.groq_model}",
            raw=raw,  # no JSON mode here: tool calling and JSON mode do not mix
            writer=writer,
        )
    raise EngineError(f"Unknown LLM provider: {provider}")


def _friendly_api_error(e: Exception) -> str:
    status = getattr(e, "status_code", None)
    if status in (401, 403):
        return "The API key was rejected. Check the configured LLM API key in backend/.env."
    if status == 429:
        wait = retry_after_seconds(e)
        when = f" Try again in about {int(wait // 60)} min {int(wait % 60)} s." if wait else ""
        kind = "DAILY" if is_daily_limit(e) else "rate"
        return f"The LLM provider's {kind} limit was reached.{when} Provider message: {str(e)[:300]}"
    if status == 402:
        return ("The provider says you are out of credits (HTTP 402): this model is billed. Use a free model "
                "(OpenRouter ids end in ':free') or the Groq free tier. " + str(e)[:200])
    if status == 400:
        return f"The API rejected the request (bad request): {str(e)[:200]}"
    return f"The LLM call failed: {type(e).__name__}: {str(e)[:200]}"


MAX_WAIT_SECONDS = 70  # a per-minute limit clears within about a minute; longer than this is not worth waiting for


def retry_after_seconds(e: Exception) -> float | None:
    """How long the provider says to wait: Retry-After header, or a duration in its message."""
    headers = getattr(getattr(e, "response", None), "headers", None) or {}
    try:
        if headers.get("retry-after"):
            return float(headers["retry-after"])
    except (TypeError, ValueError):
        pass
    m = re.search(r"try again in ([0-9a-z.]+)", str(e))
    if not m:
        return None
    units = {"ms": 0.001, "s": 1, "m": 60, "h": 3600}
    parts = re.findall(r"(\d+(?:\.\d+)?)(ms|h|m|s)", m.group(1))
    return sum(float(n) * units[u] for n, u in parts) if parts else None


def is_daily_limit(e: Exception) -> bool:
    text = str(e).lower()
    return getattr(e, "status_code", None) == 429 and ("per day" in text or "(tpd)" in text or "(rpd)" in text)


class FallbackChat:
    """Wraps a main model and a smaller one. When the main model's DAILY free budget is used up,
    waiting does not help, so the same request goes to the smaller model for the rest of the run.
    It behaves like a normal chat model (invoke, bind, bind_tools) so the rest of the code does not care."""

    def __init__(self, primary, secondary, fallback_name: str):
        self.primary, self.secondary, self.fallback_name = primary, secondary, fallback_name
        self.used_fallback = False

    def invoke(self, messages):
        if not self.used_fallback:
            try:
                return self.primary.invoke(messages)
            except Exception as e:
                if not is_daily_limit(e):
                    raise
                self.used_fallback = True  # stay on the smaller model from now on
        return self.secondary.invoke(messages)

    def _wrap(self, method: str, *args, **kwargs):
        wrapped = FallbackChat(getattr(self.primary, method)(*args, **kwargs),
                               getattr(self.secondary, method)(*args, **kwargs), self.fallback_name)
        wrapped.used_fallback = self.used_fallback
        return wrapped

    def bind(self, **kwargs):
        return self._wrap("bind", **kwargs)

    def bind_tools(self, tools):
        return self._wrap("bind_tools", tools)


class JsonModeFailed(EngineError):
    """The provider's JSON mode refused to return the model's own answer because it was not valid JSON.
    This is the model's slip, not our request's fault, so it is worth trying again."""


def invoke_with_retries(chat, messages, info, max_retries, base_delay, sleep):
    for n in range(max_retries + 1):
        try:
            reply = chat.invoke(messages)
        except Exception as e:
            if getattr(e, "status_code", None) == 400 and ("json_validate_failed" in str(e) or "response_format" in str(e)):
                raise JsonModeFailed(f"LLM JSON mode rejected the model's output: {str(e)[:300]}")
            retryable = getattr(e, "status_code", None) in RETRY_STATUS or type(e).__name__ in RETRY_ERROR_NAMES
            wait = retry_after_seconds(e) if getattr(e, "status_code", None) == 429 else None
            if is_daily_limit(e) or (wait is not None and wait > MAX_WAIT_SECONDS):
                retryable = False  # waiting a minute will not help, tell the truth instead
            if not retryable or n == max_retries:
                raise EngineError(_friendly_api_error(e))
            if wait is not None:
                sleep(wait + 0.5)  # the server told us exactly how long: do that
            else:
                # exponential backoff (1s, 2s, 4s...) plus random jitter so retries don't line up
                sleep(base_delay * 2**n + random.uniform(0, base_delay))
            info["retries"] += 1
            continue
        if getattr(chat, "used_fallback", False):
            info["model"] = f"groq:{chat.fallback_name} (fallback)"
        usage = getattr(reply, "usage_metadata", None) or {}
        info["tokens_in"] += usage.get("input_tokens", 0)
        info["tokens_out"] += usage.get("output_tokens", 0)
        return reply


def describe_problem(e: Exception) -> str:
    """Turn a parse error into the short, specific reason: 'claims.0.confidence: Input should be
    less than or equal to 1'. The default message is dominated by the model's own answer, which hides it."""
    cause = e.__cause__ or e.__context__
    if isinstance(cause, ValidationError):
        parts = []
        for err in cause.errors()[:6]:
            where = ".".join(str(x) for x in err["loc"]) or "answer"
            got = repr(err.get("input"))
            parts.append(f"{where}: {err['msg']}" + (f" (you wrote {got[:60]})" if len(got) < 200 else ""))
        return "; ".join(parts)
    if isinstance(cause, json.JSONDecodeError):
        return f"not valid JSON ({cause.msg} at character {cause.pos})"
    text = str(e)
    return text.rsplit("Got: ", 1)[-1][:400] if "Got: " in text else text[:400]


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
    model = llm.chat
    for attempt in range(max_repairs + 1):
        info["attempts"] = attempt + 1
        try:
            reply = invoke_with_retries(model, messages, info, max_retries, base_delay, sleep)
        except JsonModeFailed as e:
            # JSON mode is strict and sometimes trips on the model's own output. Switch to the
            # plain model for the next try: the parser can pull the JSON out of normal text.
            last_problem = str(e)
            model = llm.raw or llm.chat
            messages.append(HumanMessage(content="Return ONLY one valid JSON object, no other text."))
            continue
        text = reply.content
        try:
            result = parser.parse(text)  # syntax + schema check
            if check:
                check(result)  # meaning check, raises ValueError with a clear sentence
            return result, info
        except (OutputParserException, ValueError) as e:
            last_problem = describe_problem(e)[:500]
            # repair: show the model its own answer and exactly what was wrong with it
            messages.append(AIMessage(content=text))
            messages.append(HumanMessage(
                content=f"That answer was rejected: {last_problem}\nFix it and return only the corrected JSON."
            ))
    raise EngineError(f"The model could not produce a valid answer after {max_repairs + 1} tries. Last problem: {last_problem}")


def call_text(model, name, system, user, check=None,
              max_repairs=2, max_retries=3, base_delay=1.0, sleep=time.sleep, fallback=None):
    """Like call_structured, but for free text (the script). The check function raises
    ValueError with a clear sentence; the model then gets that sentence and tries again."""
    messages = [SystemMessage(content=system), HumanMessage(content=user)]
    info = {"model": name, "tokens_in": 0, "tokens_out": 0, "attempts": 0, "retries": 0}
    last_problem = ""
    last_text = ""
    for attempt in range(max_repairs + 1):
        info["attempts"] = attempt + 1
        reply = invoke_with_retries(model, messages, info, max_retries, base_delay, sleep)
        text = str(reply.content).strip()
        last_text = text
        try:
            if check:
                check(text)
            return text, info
        except ValueError as e:
            last_problem = str(e)[:500]
            messages.append(AIMessage(content=text))
            messages.append(HumanMessage(content=f"That version was rejected: {last_problem}\nWrite it again and fix that."))
    if fallback and last_text:
        shortened = fallback(last_text)
        try:
            if check:
                check(shortened)
        except ValueError as e:
            last_problem = f"{last_problem}; sentence fallback was rejected: {e}"[:500]
        else:
            info["fallback_used"] = True
            return shortened, info
    raise EngineError(f"The model could not write an acceptable version after {max_repairs + 1} tries. Last problem: {last_problem}")


def merge_info(*infos: dict) -> dict:
    """Add up the info dicts of several LLM calls so a step with 4 calls shows one trace row."""
    first = infos[0]
    fallback = next((i["model"] for i in infos if "fallback" in i["model"]), None)
    return {
        "model": fallback or first["model"],
        "tokens_in": sum(i["tokens_in"] for i in infos),
        "tokens_out": sum(i["tokens_out"] for i in infos),
        "attempts": sum(i["attempts"] for i in infos),
        "retries": sum(i["retries"] for i in infos),
    }

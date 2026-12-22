# WHAT: Step 4 (research). For each thing that needs evidence, the LLM uses the lookup
#       tools to retrieve Quran and Hadith from the database, then judges how each
#       retrieved text relates to the topic. The result is a list of evidence items whose
#       TEXT always comes from the database.
# WHY:  This is the rule the whole project is built on: never let an LLM write a religious
#       reference. Here the LLM only (1) chooses what to look up and (2) says how a
#       retrieved text relates (supports / contradicts / context ...). It cannot add text
#       and it cannot cite anything we did not retrieve.
# HOW:  research_decision() applies the policy: which output types / domains need
#       research and what the targets are (claims, plus the main topic for explainers).
#       research_target() does the two phases for one target:
#         GATHER : tool-calling loop (LLM asks, we validate and run the tool, return the
#                  result). Capped at a few calls so it cannot run away.
#         ASSESS : structured answer (generate -> validate -> repair) where every
#                  evidence_id must be one we actually retrieved.
#       run_research() runs the targets at the same time (3 at once, so free-tier rate
#       limits are respected), and records every tool call for the trace.

import time
from concurrent.futures import ThreadPoolExecutor

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from app.enums import OutputType
from engine.llm import call_structured, invoke_with_retries
from engine.schemas import Analysis, Assessment, EvidenceItem, ResearchResult, TargetResult
from engine.tools import TOOLS, run_tool

MAX_TOOL_CALLS = 5  # per target
MAX_EVIDENCE = 10  # per target
MAX_PARALLEL = 3  # targets researched at once

NO_RESEARCH_TYPES = {OutputType.summary.value, OutputType.commentary.value}
TOPIC_TYPES = {OutputType.educational_explanation.value, OutputType.myth_vs_fact.value}

GATHER_SYSTEM = """TASK: GATHER
You find evidence in a database of the Quran (Arabic with the Saheeh International English
translation) and of Sahih al-Bukhari and Sahih Muslim.
Rules:
- Only use the tools. Never write verse or hadith text yourself and never quote from memory.
- Search the way the text itself is worded, not the way a question is worded. Good: "confirming that
  which was before it of the Scripture". Bad: "relationship of the Quran with earlier books".
  If the first search misses, try a different wording.
- Searches use both meaning and keywords, so include the distinctive words the verse would contain.
- If the target mentions a verse or chapter number, check it with get_ayah. Speech-to-text often
  garbles numbers (for example "chapter 540" may be 5:48 or 5:40), so try the plausible readings.
- To check an exact reference, use get_ayah or get_hadith. The tool tells you if it does not exist.
- Make at most 5 tool calls in total, then stop. Finding nothing relevant is an acceptable result."""

ASSESS_SYSTEM = """TASK: ASSESS
You judge how each retrieved text relates to a target statement.
Rules:
- Judge ONLY from the retrieved text shown. Do not add facts, references or interpretations
  that are not in it.
- stance is one of: supports, contradicts, partially_supports, relevant_context, not_relevant.
- Be strict. A text that only shares a word with the statement (for example it mentions "scriptures")
  is not_relevant. Use supports ONLY if the text itself states the point of the statement.
- relevance_note: one or two plain sentences saying how the text relates to the target.
- Include EVERY evidence_id shown, written exactly as shown."""


def research_decision(domain: str, output_type: str, analysis: Analysis) -> tuple[bool, str, list[str]]:
    """Return (needs_research, reason, targets)."""
    if output_type in NO_RESEARCH_TYPES:
        return False, f"'{output_type}' output does not need research.", []
    if domain != "islamic":
        return False, f"No research sources are configured for the '{domain}' domain yet.", []
    targets = [c.normalised_text for c in analysis.claims if c.needs_research]
    if output_type in TOPIC_TYPES:
        targets.insert(0, analysis.main_topic)  # explainers research the topic itself
    if not targets:
        return False, "The clip contains no checkable factual claims.", []
    return True, "", targets


def gather(llm, target: str):
    model = llm.raw.bind_tools(TOOLS)
    messages = [SystemMessage(content=GATHER_SYSTEM), HumanMessage(content=f"Find evidence about: {target}")]
    found, calls = {}, []
    info = {"tokens_in": 0, "tokens_out": 0, "retries": 0}
    for _ in range(MAX_TOOL_CALLS):  # at most this many rounds
        reply = invoke_with_retries(model, messages, info, 3, 1.0, time.sleep)
        messages.append(reply)
        if not reply.tool_calls:
            break
        for call in reply.tool_calls:
            if len(calls) >= MAX_TOOL_CALLS:
                messages.append(ToolMessage(content="Error: tool call limit reached.", tool_call_id=call["id"]))
                continue
            start = time.perf_counter()
            result = run_tool(call["name"], call["args"])
            calls.append({
                "target": target, "tool": call["name"], "args": call["args"], "ok": result["ok"],
                "results": len(result["rows"]), "seconds": round(time.perf_counter() - start, 3),
            })
            for row in result["rows"]:
                found.setdefault(row["id"], row)
            messages.append(ToolMessage(content=result["text"], tool_call_id=call["id"]))
        if len(calls) >= MAX_TOOL_CALLS:
            break
    return dict(list(found.items())[:MAX_EVIDENCE]), calls, info


def assess(llm, target: str, found: dict):
    listing = "\n".join(f"[{r['id']}] {r['reference']}: {r['translation'][:500]}" for r in found.values())
    user = f"Target statement: {target}\n\nRetrieved texts:\n{listing}"

    def check(result: Assessment):
        ids = [i.evidence_id for i in result.items]
        if len(ids) != len(set(ids)):
            raise ValueError("each evidence_id may appear only once")
        unknown = [i for i in ids if i not in found]
        if unknown:
            raise ValueError(f"these ids were not retrieved and cannot be used: {unknown}. Use only ids from the list.")
        missing = [i for i in found if i not in ids]
        if missing:
            raise ValueError(f"you left out these ids: {missing}. Include every id.")

    return call_structured(llm, Assessment, ASSESS_SYSTEM, user, check=check)


def research_target(llm, target: str):
    found, calls, gather_info = gather(llm, target)
    info = {**gather_info, "attempts": 0, "tool_calls": calls}
    if not found:
        return TargetResult(target=target, outcome="insufficient_evidence"), info
    assessment, a_info = assess(llm, target, found)
    info["tokens_in"] += a_info["tokens_in"]
    info["tokens_out"] += a_info["tokens_out"]
    info["retries"] += a_info["retries"]
    info["attempts"] = a_info["attempts"]
    evidence = [
        # text comes from the database row, judgement comes from the LLM
        EvidenceItem(**found[i.evidence_id], stance=i.stance, relevance_note=i.relevance_note)
        for i in assessment.items
        if i.stance != "not_relevant"
    ]
    outcome = "evidence_found" if evidence else "insufficient_evidence"
    return TargetResult(target=target, outcome=outcome, evidence=evidence), info


def run_research(analysis: Analysis, output_type: str, domain: str, llm):
    needed, reason, targets = research_decision(domain, output_type, analysis)
    if not needed:
        return ResearchResult(skipped=True, reason=reason), {"model": llm.name}

    # the free Groq tier allows only a few thousand tokens per minute: parallel targets would hit it
    workers = 1 if llm.name.startswith("groq") else MAX_PARALLEL
    with ThreadPoolExecutor(max_workers=workers) as pool:
        outcomes = list(pool.map(lambda t: research_target(llm, t), targets))  # keeps the order

    results = [r for r, _ in outcomes]
    infos = [i for _, i in outcomes]
    warnings = [
        "Only primary texts (Quran, Sahih al-Bukhari, Sahih Muslim) were searched. No scholarly "
        "commentary is loaded, so questions of interpretation need qualified human review.",
    ]
    for r in results:
        if r.outcome == "insufficient_evidence":
            warnings.append(f"No reliable evidence was found for: {r.target}. Do not present it as established.")
    info = {
        "model": llm.name,
        "tokens_in": sum(i["tokens_in"] for i in infos),
        "tokens_out": sum(i["tokens_out"] for i in infos),
        "attempts": max(i["attempts"] for i in infos),
        "retries": sum(i["retries"] for i in infos),
        "tool_calls": [c for i in infos for c in i["tool_calls"]],
    }
    return ResearchResult(targets=results, warnings=warnings), info

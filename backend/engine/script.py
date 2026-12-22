# WHAT: Step 6 (script). Turns the analysis, the research evidence and a playbook into the
#       spoken script, as scenes: "talk" scenes (what the narrator says) and "verse" scenes
#       (Arabic and English on screen, English read aloud, straight from the database).
# WHY:  A convincing video needs free, natural writing, but facts must stay grounded. So the
#       work is split in four, each with its own job and its own check:
#         1 PLAN   (structured): the verdict, the hook, and 3-6 points, each labelled
#                  fact / reasoning / belief / concession. A fact MUST point to evidence we
#                  retrieved. Reasoning (analogies, common sense) is free but may add no
#                  new facts or numbers. Belief is worded as what Muslims believe.
#         2 WRITE  (free text, warmer model): the spoken script following the plan. Verses
#                  are only requested with a line [SHOW quran:2:256]. The writer never
#                  writes verse or hadith wording, and code rejects it if it does.
#         3 POLISH (free text): a second pass for the ear, shorter and more natural.
#         4 AUDIT  (structured): an LLM lists any sentence that states a fact the plan did
#                  not support. Those go to you in needs_review. They do not block the run.
#       Everything an LLM could get wrong in a way that matters is checked by plain code:
#       markers, copied evidence wording, invented numbers, length.
# HOW:  run_script() does the four calls and returns a Script (scenes with seconds) plus one
#       merged trace info. Timing is words / speaking speed, an estimate until real audio
#       exists. The script is only a draft: the pipeline stops after it so you can edit.

import re
from dataclasses import replace

from engine.llm import call_structured, call_text, merge_info
from engine.playbooks import GENERAL_PLAYBOOK, playbook_text
from engine.schemas import Analysis, Audit, Script, ScriptPlan, ScriptScene
from engine.style import PERSONA, SAMPLES
from engine.textcheck import norm, numbers_in, shared_run

TALK_WORDS_PER_SECOND = 2.5
VERSE_WORDS_PER_SECOND = 2.3
VERSE_PAUSE_SECONDS = 1.0
LONG_EVIDENCE_WORDS = 60
EVIDENCE_COPY_RUN = 6  # the writer may not repeat 6 words in a row of verse or hadith wording
MAX_SCRIPT_EVIDENCE = 1
MAX_SCRIPT_FACTS = 1
MAX_TALK_WORDS = 40
TARGET_TALK_WORDS = 30
SHOW = re.compile(r"\[SHOW ((?:quran|hadith):[^\]\s]+)\]")

MODES = {
    "respectful_rebuttal": "verdict_first",
    "fact_check": "verdict_first",
    "myth_vs_fact": "verdict_first",
    "educational_explanation": "explainer",
    "commentary": "neutral",
    "summary": "neutral",
}
MODE_RULES = {
    "verdict_first": "State the verdict in the first lines. Break the question's hidden premise, make one honest concession, then close with a punchline.",
    "explainer": "Open with the answer in one direct line (never 'Ever wondered' or 'Have you ever'), explain step by step, and close with a one-line takeaway.",
    "neutral": "Be neutral: say what the clip says, with no verdict and no persuasion.",
}

PLAN_SYSTEM = """TASK: PLAN
You plan a short spoken video that answers a question. You do NOT write the script yet.
Rules:
- verdict: the answer in one plain sentence. hook: the first spoken line, about 20 words at most.
- points: 3 to 6 ordered building blocks. Each has a kind:
    fact        a statement that needs a source. It MUST list evidence_ids copied from the evidence list.
    reasoning   logic, an analogy or common sense. It must add NO new facts, names, dates, numbers or statistics.
    belief      what Muslims believe or why they hold it, worded as belief ("Muslims believe ...").
    concession  one honest point the other side gets right. Include exactly ONE.
- Include at least one reasoning point.
- Include no more than {max_facts} fact point; keep the answer concise.
- Never claim proof for belief-level questions (God, revelation, prophethood). Give the reasons believers give.
- Never invent history, statistics, quotes or scholar names. If it is not in the evidence list, it is not a fact.
- A fact point may only claim what its cited text actually says. Read the evidence text: if it does not
  state the point, do not cite it for that point.
- Use no more than {max_evidence} distinct evidence_ids across the plan. Prefer the shortest directly
  relevant source; do not choose a source just because it is short.
- The reference playbook shows STRUCTURE only. Do not reuse any facts from it.
Mode: {mode_rules}"""

WRITE_SYSTEM = """TASK: WRITE
You write the spoken script for a short vertical video, following the plan in order.
{persona}
Rules:
- Facts: state only what the plan's fact points say. To show a verse or hadith, put a line
  [SHOW quran:2:256] on its own line where it should appear. The video displays and reads it.
  NEVER write verse or hadith wording yourself, in quotes or as a close paraphrase.
- Reasoning points: write freely in your own words, but add no numbers, dates, names or statistics.
- Belief points: word them as what Muslims believe.
- Aim for {target_words} spoken words or fewer and never exceed {max_words}. [SHOW] lines do not count.
- Keep each spoken line concise; remove filler and repeated ideas.
- {mode_rules}
{samples}
Reference playbook (structure and moves only, never its facts):
{playbook}"""

POLISH_SYSTEM = """TASK: POLISH
You edit a spoken script so it sounds natural when read aloud.
Rules:
- Keep every [SHOW ...] line exactly as it is, in the same order.
- Keep the meaning. Add no new facts, names, dates, numbers or statistics.
- Shorter sentences, direct "you", natural rhythm, one strong closing line. Cut filler.
- Aim for {target_words} spoken words or fewer and never exceed {max_words}."""

AUDIT_SYSTEM = """TASK: AUDIT
You audit a spoken script. List every sentence that states a FACT (history, science, statistics,
what a person said or did, what a text says) that is not covered by a supported fact point in the plan.
Analogies, common-sense reasoning, opinions, belief statements and questions are fine: do not list them.
Copy each sentence exactly from the script. If everything is fine, return an empty list."""


def collect_evidence(research: dict | None) -> dict:
    found = {}
    for target in (research or {}).get("targets", []):
        for item in target["evidence"]:
            if item["stance"] != "not_relevant":
                found.setdefault(item["id"], item)
    return found


def evidence_listing(evidence: dict, with_text: bool = True) -> str:
    if not evidence:
        return "none retrieved"
    lines = []
    for i, e in sorted(evidence.items(), key=lambda pair: len(pair[1].get("translation", "").split())):
        text = f" ({e['stance']}; {e['relevance_note']}): {e['translation'][:300]}" if with_text else ""
        lines.append(f"[{i}] {e['reference']}{text}")
    return "\n".join(lines)


def truncate_to_complete_sentences(text: str, max_words: int) -> str:
    lines, show_lines = [], []
    words = 0
    limit_reached = False
    for line in (line.strip() for line in text.splitlines()):
        if not line:
            continue
        if SHOW.fullmatch(line):
            if line not in show_lines:
                show_lines.append(line)
            if not limit_reached:
                lines.append(line)
            continue
        if limit_reached:
            continue
        for sentence in re.findall(r'[^.!?]+[.!?]+(?:["\']+)?', line):
            sentence = sentence.strip()
            sentence_words = len(sentence.split())
            if words + sentence_words > max_words:
                limit_reached = True
                break
            lines.append(sentence)
            words += sentence_words
    for line in show_lines:
        if line not in lines:
            lines.append(line)
    return "\n".join(lines)


def plan_check(evidence: dict):
    def check(plan: ScriptPlan):
        for p in plan.points:
            if p.kind == "fact":
                for i in p.evidence_ids:
                    if i in evidence and evidence[i]["stance"] not in ("supports", "partially_supports", "contradicts"):
                        raise ValueError(f"{p.id}: {i} is only background ({evidence[i]['stance']}), it does not state this point. Use a different source or make it a reasoning or belief point.")
        ids = [p.id for p in plan.points]
        if len(ids) != len(set(ids)):
            raise ValueError("point ids must be unique")
        evidence_ids = {i for p in plan.points for i in p.evidence_ids}
        if len(evidence_ids) > MAX_SCRIPT_EVIDENCE:
            raise ValueError(f"use no more than {MAX_SCRIPT_EVIDENCE} distinct evidence_ids; choose the strongest sources")
        if sum(p.kind == "fact" for p in plan.points) > MAX_SCRIPT_FACTS:
            raise ValueError(f"use no more than {MAX_SCRIPT_FACTS} fact point; keep the script concise")
        if not 3 <= len(plan.points) <= 6:
            raise ValueError("use 3 to 6 points")
        if sum(p.kind == "concession" for p in plan.points) != 1:
            raise ValueError("include exactly one concession point")
        if not any(p.kind == "reasoning" for p in plan.points):
            raise ValueError("include at least one reasoning point")
        for p in plan.points:
            if p.kind == "fact" and not p.evidence_ids:
                raise ValueError(f"{p.id} is a fact but lists no evidence_ids. Cite evidence, or make it a reasoning or belief point.")
            for i in p.evidence_ids:
                if i not in evidence:
                    raise ValueError(f"{p.id}: '{i}' is not in the evidence list. Use only ids that are shown.")
            if p.kind in ("reasoning", "concession") and numbers_in(p.idea):
                raise ValueError(f"{p.id}: reasoning and concession points must not contain numbers or dates.")
    return check


def text_check(evidence: dict, plan: ScriptPlan, allowed_numbers: set[str], word_budget: int):
    fact_ids = {i for p in plan.points if p.kind == "fact" for i in p.evidence_ids}

    def check(text: str):
        shown, talk_lines = [], []
        for line in (l.strip() for l in text.splitlines()):
            if not line:
                continue
            m = SHOW.fullmatch(line)
            if m:
                if m.group(1) not in evidence:
                    raise ValueError(f"[SHOW {m.group(1)}] is not allowed. Use only: {', '.join(evidence) or 'none'}.")
                shown.append(m.group(1))
            elif line.startswith("["):
                raise ValueError("the only bracket lines allowed are [SHOW id] lines.")
            else:
                talk_lines.append(line)
        missing = fact_ids - set(shown)
        if missing:
            raise ValueError(f"add a [SHOW id] line where the script uses: {', '.join(sorted(missing))}")
        talk = " ".join(talk_lines)
        for item in evidence.values():
            hit = shared_run(item["translation"], talk, EVIDENCE_COPY_RUN)
            if hit:
                raise ValueError(f"you wrote verse or hadith wording ('{hit}'). Remove it and use a [SHOW id] line instead.")
        extra = numbers_in(talk) - allowed_numbers
        if extra:
            raise ValueError(f"the script contains numbers that are not in the sources: {', '.join(sorted(extra))}. Remove them.")
        words = len(talk.split())
        if words < max(20, int(word_budget * 0.6)):
            raise ValueError(f"the script has only {words} words but should be about {word_budget}. Write more.")
        if talk_lines and talk_lines[-1][-1] not in ".!?\"'":
            raise ValueError("the script ends in the middle of a sentence. Finish it with a closing line.")
        if words > word_budget:
            target_words = min(TARGET_TALK_WORDS, word_budget)
            raise ValueError(
                f"Your previous draft has {words} spoken words. Rewrite it in {target_words} words or fewer "
                f"(hard limit {word_budget}); cut adjectives, examples, and repeated ideas."
            )

    return check


def build_scenes(text: str, evidence: dict) -> tuple[list[ScriptScene], list[str]]:
    scenes, buf, warnings = [], [], []

    def flush():
        if buf:
            spoken = " ".join(buf)
            scenes.append(ScriptScene(kind="talk", text=spoken, seconds=round(len(spoken.split()) / TALK_WORDS_PER_SECOND, 1)))
            buf.clear()

    for line in (l.strip() for l in text.splitlines()):
        if not line:
            continue
        m = SHOW.fullmatch(line)
        if not m:
            buf.append(line)
            continue
        flush()
        e = evidence[m.group(1)]
        words = len(e["translation"].split())
        if words > LONG_EVIDENCE_WORDS:
            warnings.append(f"{e['reference']} is long ({words} words) when read aloud. Consider trimming the scene by hand.")
        scenes.append(ScriptScene(
            kind="verse", text=e["translation"], evidence_id=e["id"], reference=e["reference"],
            arabic=e["arabic"], credit=e["credit"],
            seconds=round(words / VERSE_WORDS_PER_SECOND + VERSE_PAUSE_SECONDS, 1),
        ))
    flush()
    return scenes, warnings


def run_script(analysis: Analysis, output_type: str, research: dict | None, playbooks: list,
               playbook_warnings: list[str], llm, target_seconds: int = 75):
    llm = replace(llm, chat=llm.strict or llm.chat)  # script quality matters: never use the small fallback model
    mode = MODES.get(output_type, "verdict_first")
    evidence = collect_evidence(research)
    used_general = not playbooks
    playbooks = playbooks or [GENERAL_PLAYBOOK]
    playbook_block = "\n\n".join(playbook_text(p) for p in playbooks)
    question = analysis.main_topic + "\n" + "\n".join(f"- {c.normalised_text}" for c in analysis.claims[:8])
    allowed = set()
    for e in evidence.values():
        allowed |= numbers_in(e["reference"] + " " + e["translation"])
    allowed |= numbers_in(question)

    # 1 PLAN
    user = (f"QUESTION AND CLAIMS:\n{question}\n\nEVIDENCE (the only facts you may use):\n{evidence_listing(evidence)}\n\n"
            f"REFERENCE PLAYBOOK (structure only):\n{playbook_block}")
    plan, info_plan = call_structured(
        llm, ScriptPlan,
        PLAN_SYSTEM.format(
            mode_rules=MODE_RULES[mode],
            max_evidence=MAX_SCRIPT_EVIDENCE,
            max_facts=MAX_SCRIPT_FACTS,
        ),
        user, check=plan_check(evidence))

    word_budget = MAX_TALK_WORDS

    # 2 WRITE
    writer = llm.writer or llm.raw
    check = text_check(evidence, plan, allowed, word_budget)
    required_show_ids = list(dict.fromkeys(
        i for p in plan.points if p.kind == "fact" for i in p.evidence_ids
    ))
    required_show_lines = "\n".join(f"[SHOW {i}]" for i in required_show_ids) or "None"
    write_user = (f"PLAN:\n{plan.model_dump_json(indent=1)}\n\n"
                  f"EVIDENCE (for context only, the video shows the text, you must not repeat it):\n{evidence_listing(evidence)}"
                  f"\n\nMANDATORY [SHOW] LINES (copy each exact line once, on its own line, after the relevant fact):\n"
                  f"{required_show_lines}")

    def trim_if_over_budget(text: str) -> str:
        talk = " ".join(line for line in text.splitlines() if not SHOW.fullmatch(line.strip()))
        if len(talk.split()) <= word_budget:
            return text
        return truncate_to_complete_sentences(text, word_budget)

    draft, info_write = call_text(
        writer, llm.name, WRITE_SYSTEM.format(persona=PERSONA, target_words=TARGET_TALK_WORDS,
                                              max_words=word_budget,
                                              mode_rules=MODE_RULES[mode],
                                              samples=SAMPLES, playbook=playbook_block),
        write_user, check=check,
        fallback=trim_if_over_budget)

    # 3 POLISH (if it fails we keep the draft and say so, the draft is already valid)
    warnings = list(playbook_warnings)
    if info_write.get("fallback_used"):
        warnings.append("The writer exceeded the word limit after retries; the draft was trimmed at a sentence boundary. Review its flow.")
    infos = [info_plan, info_write]
    try:
        final, info_polish = call_text(
            writer, llm.name, POLISH_SYSTEM.format(
                target_words=TARGET_TALK_WORDS, max_words=word_budget),
            f"DRAFT:\n{draft}", check=check)
        infos.append(info_polish)
    except Exception as e:
        final = draft
        warnings.append(f"The polish pass failed, so this is the first draft: {e}")

    # 4 AUDIT (a failed audit is a warning, never a crash)
    needs_review = []
    try:
        talk_only = "\n".join(l for l in final.splitlines() if not SHOW.fullmatch(l.strip()))
        script_norm = norm(talk_only)

        def audit_check(a: Audit):
            for u in a.unsupported:
                if norm(u.sentence) not in script_norm:
                    raise ValueError("every sentence must be copied exactly from the script.")

        audit, info_audit = call_structured(
            llm, Audit, AUDIT_SYSTEM,
            f"PLAN:\n{plan.model_dump_json(indent=1)}\n\nSCRIPT:\n{talk_only}", check=audit_check)
        infos.append(info_audit)
        needs_review = [f"{u.sentence}  [{u.why}]" for u in audit.unsupported]
    except Exception as e:
        warnings.append(f"The audit could not run, so check facts by hand: {e}")

    scenes, scene_warnings = build_scenes(final, evidence)
    warnings += scene_warnings
    total = round(sum(s.seconds for s in scenes), 1)
    if total > target_seconds * 1.3 or total > 180:
        warnings.append(f"Estimated length is {total}s but the target is {target_seconds}s (Shorts max is 180s).")
    if used_general and not playbook_warnings:
        warnings.append("No matching playbook was found, so the general structure was used.")
    if not evidence:
        warnings.append("There is no retrieved evidence, so this script contains no sourced facts.")

    script = Script(
        mode=mode, verdict=plan.verdict, scenes=scenes, total_seconds=total, target_seconds=target_seconds,
        playbooks_used=[p.question_type for p in playbooks], used_general_playbook=used_general,
        needs_review=needs_review, warnings=warnings,
    )
    return script, merge_info(*infos)


def format_script(script: Script) -> str:
    """Plain text version for reviewing and editing by hand."""
    lines, t = [f"VERDICT: {script.verdict}", f"({script.total_seconds}s estimated, target {script.target_seconds}s)", ""], 0.0
    for s in script.scenes:
        stamp = f"[{int(t // 60):02d}:{int(t % 60):02d}]"
        if s.kind == "verse":
            lines.append(f"{stamp} VERSE  {s.reference}  (credit: {s.credit})\n        {s.text}")
        else:
            lines.append(f"{stamp} TALK   {s.text}")
        t += s.seconds
    if script.needs_review:
        lines += ["", "CHECK THESE SENTENCES (the audit could not support them):"] + [f"  - {n}" for n in script.needs_review]
    if script.warnings:
        lines += ["", "NOTES:"] + [f"  - {w}" for w in script.warnings]
    return "\n".join(lines)

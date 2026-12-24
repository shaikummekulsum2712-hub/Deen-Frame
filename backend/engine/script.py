# WHAT: Step 6 (script). Turns the analysis, the research evidence and a playbook into the
#       spoken script, as scenes: "talk" scenes (what the narrator says) and "verse" scenes
#       (Arabic and English on screen, English read aloud, straight from the database).
#       Each talk scene also lists moments of the ORIGINAL clip to cut away to.
# WHY:  A convincing video needs free, natural writing, but facts must stay grounded, and the
#       person publishing has no scholar to check. So the work is split into steps, each with
#       its own job and its own check:
#         1 PLAN   (structured): verdict, hook and 4-8 points, each labelled
#                  fact        needs evidence we retrieved (a verse or hadith)
#                  reasoning   logic, analogy, common sense; no new facts or numbers
#                  belief      worded as what Muslims believe
#                  background  a historical or scholarly point that is NOT in our sources. It
#                              may be said, but is flagged [VERIFY] so a human checks it
#                  concession  one honest point the other side gets right
#         2 WRITE  (free text, warmer model): the spoken script. Verses are only requested
#                  with [SHOW quran:2:256]; code rejects verse or hadith wording the model
#                  types itself. Every background point must be followed by [VERIFY note].
#         3 POLISH (free text): a second pass for the ear.
#         4 AUDIT  (structured): lists sentences that state a fact nobody sourced -> needs_review.
#         5 CUTAWAYS (structured): picks which original-clip segments to show under each talk
#                  scene. Indexes are checked against the real transcript.
#       The script can be as long as it needs to be: length is a target, not a hard cap
#       (warning only above the 180 s Shorts limit).
# HOW:  run_script() does the calls and returns a Script (scenes with estimated seconds) plus
#       one merged trace info. Timing is words / speaking speed, an estimate until real audio
#       exists. The run stops after this step so a human can review and edit the draft.

import re
from dataclasses import replace

from engine.llm import call_structured, call_text, merge_info
from engine.playbooks import GENERAL_PLAYBOOK, playbook_text
from engine.schemas import Analysis, Audit, Cutaway, Cutaways, Script, ScriptPlan, ScriptScene
from engine.style import PERSONA, SAMPLES
from engine.textcheck import exact_excerpt, norm, numbers_in, shared_run

TALK_WORDS_PER_SECOND = 2.5
VERSE_WORDS_PER_SECOND = 2.3
VERSE_PAUSE_SECONDS = 1.0
LONG_EVIDENCE_WORDS = 60
EVIDENCE_COPY_RUN = 6  # the writer may not repeat 6 words in a row of verse or hadith wording
MAX_SCRIPT_EVIDENCE = 4
MAX_BACKGROUND = 3
MIN_WORD_RATIO = 0.6  # the script may be a bit shorter than the target
MAX_WORD_RATIO = 1.6  # and much longer: longer is fine
SHORTS_LIMIT_SECONDS = 180
MAX_CUTAWAY_SEGMENTS = 120  # transcript segments shown to the cutaway step
SHOW = re.compile(r"\[SHOW ((?:quran|hadith):[^\]\s|]+)(?: \| ([^\]]+))?\]")
MAX_SCENE_WORDS = 35  # long talk is split into scenes of about this size, one beat each
SPOKEN_EXCERPT_WORDS = 25  # planning estimate for a verse read aloud when it is excerpted
VERIFY = re.compile(r"\[VERIFY ([^\]]+)\]")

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
You plan a spoken video for a Muslim educational channel that answers a clip. You do NOT write the script yet.
First decide which side's claims need answering (usually the challenge to Islam, but a weak or mistaken point
made by the Muslim speaker deserves an honest correction too). The input says who argues what, the weakest
point of the argument and the terms that get mixed up: build the answer around them.
Rules:
- verdict: the answer in one plain sentence. hook: the first spoken line, about 20 words at most.
- points: 4 to 8 ordered building blocks. Each has a kind:
    fact        a statement that needs a source. It MUST list evidence_ids copied from the evidence list.
    reasoning   logic, an analogy or common sense. It must add NO new facts, names, dates, numbers or statistics.
    belief      what Muslims believe or why they hold it, worded as belief ("Muslims believe ...").
    background  a historical or scholarly point that is NOT in the evidence list (for example what a classical
                commentator said, or how a text is structured). It is allowed, but a human will verify it, so
                use at most {max_background}, keep each one specific and well established, and never invent.
    concession  one honest point the other side gets right. Include exactly ONE.
- Include at least one reasoning point.
- Use no more than {max_evidence} distinct evidence_ids across the plan. Prefer verses that directly state the point.
- Never claim proof for belief-level questions (God, revelation, prophethood). Give the reasons believers give.
- Never invent history, statistics, quotes or scholar names as facts. If it is not in the evidence list it is
  not a fact point: make it a background point (flagged for checking) or leave it out.
- A fact point may only claim what its cited text actually says. If the text does not state the point, do not cite it.
- The reference playbook shows STRUCTURE only. Do not reuse any facts from it.
Mode: {mode_rules}"""

WRITE_SYSTEM = """TASK: WRITE
You write the spoken script for a short vertical video, following the plan in order.
{persona}
Rules:
- Facts: state only what the plan's fact points say. To show a verse or hadith, put a line
  [SHOW quran:2:256] on its own line where it should appear. The video displays and reads it.
  NEVER write verse or hadith wording yourself, in quotes or as a close paraphrase.
- A long verse should not be read whole. Show the full text on screen but read only the part that makes
  your point: [SHOW quran:7:157 | the exact words copied from the evidence text]. Copy those words exactly.
- If you say what a verse or hadith states, it needs its own [SHOW] line. Do not state sourced content without one.
- End with the plan's punchline, in your own words: one memorable closing line.
- Reasoning points: write freely in your own words, but add no numbers, dates, names or statistics.
- Belief points: word them as what Muslims believe.
- Background points: say them plainly and carefully, then put a line [VERIFY what to check] directly after.
  Every background point needs one such line. Never put a verse or hadith number in digits in the speech.
- About {words} words of spoken text (the [SHOW] and [VERIFY] lines do not count). A little longer is fine,
  but every line must earn its place.
- {mode_rules}
{samples}
Reference playbook (structure and moves only, never its facts):
{playbook}"""

POLISH_SYSTEM = """TASK: POLISH
You edit a spoken script so it sounds natural when read aloud.
Rules:
- Keep every [SHOW ...] and [VERIFY ...] line exactly as it is, in the same order.
- Keep the meaning. Add no new facts, names, dates, numbers or statistics.
- Shorter sentences, direct "you", natural rhythm, one strong closing line. Cut filler.
- Stay at about {words} words of spoken text."""

AUDIT_SYSTEM = """TASK: AUDIT
You audit a spoken script. List every sentence that states a FACT (history, science, statistics,
what a person said or did, what a text says) that is not covered by a supported fact point in the plan.
Sentences of a 'background' point are expected and already flagged for checking: do not list them.
Analogies, common-sense reasoning, opinions, belief statements and questions are fine: do not list them.
Copy each sentence exactly from the script. If everything is fine, return an empty list."""

CUTAWAY_SYSTEM = """TASK: CUTAWAY
You are the editor of a response video. For each TALK scene, choose up to 3 segments of the ORIGINAL clip
(by their index) that the scene is answering, so the editor can show the exact moment. Choose only segments
the scene really responds to, in the order they were said. A scene that answers nothing in particular gets none.
Use only scene numbers and segment indexes from the input."""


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
    for i, e in evidence.items():
        text = f" ({e['stance']}; {e['relevance_note']}): {e['translation'][:300]}" if with_text else ""
        lines.append(f"[{i}] {e['reference']}{text}")
    return "\n".join(lines)


def debate_block(analysis: Analysis) -> str:
    lines = [f"Topic: {analysis.main_topic}"]
    if analysis.main_claim:
        lines.append(f"Main claim to answer: {analysis.main_claim}")
    if analysis.weakest_point:
        lines.append(f"Weakest point of the argument: {analysis.weakest_point}")
    if analysis.terms_to_clarify:
        lines.append("Terms that get mixed up: " + "; ".join(analysis.terms_to_clarify))
    for s in analysis.speakers:
        lines.append(f"{s.label} argues: {s.position}")
    lines.append("Claims:")
    lines += [f"- {c.normalised_text}" for c in analysis.claims[:8]]
    if analysis.unclear_parts:
        lines.append("Unclear parts of the transcript (do not state these as facts): " + "; ".join(analysis.unclear_parts))
    return "\n".join(lines)


def plan_check(evidence: dict):
    def check(plan: ScriptPlan):
        for p in plan.points:
            if p.kind == "fact":
                for i in p.evidence_ids:
                    if i in evidence and evidence[i]["stance"] not in ("supports", "partially_supports", "contradicts"):
                        raise ValueError(f"{p.id}: {i} is only background ({evidence[i]['stance']}), it does not state this point. Use a different source or make it a reasoning, belief or background point.")
        ids = [p.id for p in plan.points]
        if len(ids) != len(set(ids)):
            raise ValueError("point ids must be unique")
        evidence_ids = {i for p in plan.points for i in p.evidence_ids}
        if len(evidence_ids) > MAX_SCRIPT_EVIDENCE:
            raise ValueError(f"use no more than {MAX_SCRIPT_EVIDENCE} distinct evidence_ids; choose the strongest sources")
        if not 4 <= len(plan.points) <= 8:
            raise ValueError("use 4 to 8 points")
        if sum(p.kind == "concession" for p in plan.points) != 1:
            raise ValueError("include exactly one concession point")
        if not any(p.kind == "reasoning" for p in plan.points):
            raise ValueError("include at least one reasoning point")
        if sum(p.kind == "background" for p in plan.points) > MAX_BACKGROUND:
            raise ValueError(f"use at most {MAX_BACKGROUND} background points")
        for p in plan.points:
            if p.kind == "fact" and not p.evidence_ids:
                raise ValueError(f"{p.id} is a fact but lists no evidence_ids. Cite evidence, or make it a reasoning, belief or background point.")
            for i in p.evidence_ids:
                if i not in evidence:
                    raise ValueError(f"{p.id}: '{i}' is not in the evidence list. Use only ids that are shown.")
            if p.kind in ("reasoning", "concession", "background") and numbers_in(p.idea):
                raise ValueError(f"{p.id}: reasoning, concession and background points must not contain numbers or dates.")
    return check


def text_check(evidence: dict, plan: ScriptPlan, allowed_numbers: set[str], word_budget: int):
    fact_ids = {i for p in plan.points if p.kind == "fact" for i in p.evidence_ids}
    n_background = sum(p.kind == "background" for p in plan.points)

    def check(text: str):
        shown, verifies, talk_lines = [], [], []
        for line in (l.strip() for l in text.splitlines()):
            if not line:
                continue
            m = SHOW.fullmatch(line)
            v = VERIFY.fullmatch(line)
            if m:
                if m.group(1) not in evidence:
                    raise ValueError(f"[SHOW {m.group(1)}] is not allowed. Use only: {', '.join(evidence) or 'none'}.")
                if m.group(2) and not exact_excerpt(evidence[m.group(1)]["translation"], m.group(2)):
                    raise ValueError(f"the words after | in [SHOW {m.group(1)} | ...] are not copied exactly from the evidence text. Copy a stretch of it word for word, or drop the excerpt.")
                shown.append(m.group(1))
            elif v:
                verifies.append(v.group(1))
            elif line.startswith("["):
                raise ValueError("the only bracket lines allowed are [SHOW id] and [VERIFY note] lines.")
            else:
                talk_lines.append(line)
        missing = fact_ids - set(shown)
        if missing:
            raise ValueError(f"add a [SHOW id] line where the script uses: {', '.join(sorted(missing))}")
        if len(verifies) < n_background:
            raise ValueError(f"the plan has {n_background} background point(s); put a [VERIFY what to check] line after each one.")
        talk = " ".join(talk_lines)
        for item in evidence.values():
            hit = shared_run(item["translation"], talk, EVIDENCE_COPY_RUN)
            if hit:
                raise ValueError(f"you wrote verse or hadith wording ('{hit}'). Remove it and use a [SHOW id] line instead.")
        extra = numbers_in(talk) - allowed_numbers
        if extra:
            raise ValueError(f"the script contains numbers that are not in the sources: {', '.join(sorted(extra))}. Write them as words or remove them.")
        words = len(talk.split())
        if words < max(20, int(word_budget * MIN_WORD_RATIO)):
            raise ValueError(f"the script has only {words} words but should be about {word_budget}. Write more.")
        if talk_lines and talk_lines[-1][-1] not in ".!?\"'":
            raise ValueError("the script ends in the middle of a sentence. Finish it with a closing line.")
        if words > word_budget * MAX_WORD_RATIO:
            raise ValueError(f"the script has {words} words but should be about {word_budget}. Tighten it.")

    return check


def split_into_beats(text: str, max_words: int = MAX_SCENE_WORDS) -> list[str]:
    """Cut a block of speech into short scenes at sentence ends, so each beat can get its own visuals."""
    sentences = re.findall(r"[^.!?]+[.!?]+[\"']*|[^.!?]+$", text)
    beats, current = [], ""
    for sentence in (s.strip() for s in sentences):
        if not sentence:
            continue
        if current and len((current + " " + sentence).split()) > max_words:
            beats.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        beats.append(current)
    return beats


def build_scenes(text: str, evidence: dict) -> tuple[list[ScriptScene], list[str]]:
    scenes, buf, notes, warnings = [], [], [], []

    def flush():
        if buf:
            beats = split_into_beats(" ".join(buf))
            for n, beat in enumerate(beats):
                scenes.append(ScriptScene(kind="talk", text=beat, verify=list(notes) if n == len(beats) - 1 else [],
                                          seconds=round(len(beat.split()) / TALK_WORDS_PER_SECOND, 1)))
            buf.clear()
            notes.clear()

    for line in (l.strip() for l in text.splitlines()):
        if not line:
            continue
        v = VERIFY.fullmatch(line)
        if v:
            notes.append(v.group(1))  # belongs to the talk lines just before it
            continue
        m = SHOW.fullmatch(line)
        if not m:
            buf.append(line)
            continue
        flush()
        e = evidence[m.group(1)]
        spoken = exact_excerpt(e["translation"], m.group(2)) if m.group(2) else None
        spoken = spoken or e["translation"]
        words = len(spoken.split())
        if words > LONG_EVIDENCE_WORDS:
            warnings.append(f"{e['reference']} is long ({words} words) when read aloud. Consider showing only an excerpt.")
        scenes.append(ScriptScene(
            kind="verse", text=spoken, evidence_id=e["id"], reference=e["reference"],
            arabic=e["arabic"], credit=e["credit"],
            full_text=e["translation"] if spoken != e["translation"] else None,
            seconds=round(words / VERSE_WORDS_PER_SECOND + VERSE_PAUSE_SECONDS, 1),
        ))
    flush()
    return scenes, warnings


def add_cutaways(scenes: list[ScriptScene], transcript: dict, llm) -> dict:
    """Ask which original-clip moments each talk scene answers, then check every index."""
    segments = transcript.get("segments", [])[:MAX_CUTAWAY_SEGMENTS]
    if not segments:
        return {"model": llm.name, "tokens_in": 0, "tokens_out": 0, "attempts": 0, "retries": 0}

    def check(result: Cutaways):
        for item in result.items:
            if not (0 <= item.scene < len(scenes)) or scenes[item.scene].kind != "talk":
                raise ValueError(f"scene {item.scene} is not a talk scene. Use only the talk scene numbers shown.")
            if len(item.segments) > 3:
                raise ValueError("at most 3 segments per scene")
            for s in item.segments:
                if not 0 <= s < len(segments):
                    raise ValueError(f"segment {s} does not exist. Use only the indexes shown.")

    talk = "\n".join(f"[{i}] {s.text}" for i, s in enumerate(scenes) if s.kind == "talk")
    clip = "\n".join(f"[{i}] ({s['start']:.1f}-{s['end']:.1f}s) {s['text']}" for i, s in enumerate(segments))
    result, info = call_structured(llm, Cutaways, CUTAWAY_SYSTEM, f"TALK SCENES:\n{talk}\n\nORIGINAL CLIP SEGMENTS:\n{clip}", check=check)
    for item in result.items:
        scenes[item.scene].cutaways = [
            Cutaway(start=segments[s]["start"], end=segments[s]["end"], text=segments[s]["text"].strip())
            for s in sorted(set(item.segments))
        ]
    return info


def run_script(analysis: Analysis, output_type: str, research: dict | None, playbooks: list,
               playbook_warnings: list[str], llm, target_seconds: int = 90, transcript: dict | None = None):
    llm = replace(llm, chat=llm.strict or llm.chat)  # script quality matters: never use the small fallback model
    name = llm.script_name or llm.name
    mode = MODES.get(output_type, "verdict_first")
    evidence = collect_evidence(research)
    used_general = not playbooks
    playbooks = playbooks or [GENERAL_PLAYBOOK]
    playbook_block = "\n\n".join(playbook_text(p) for p in playbooks)
    question = debate_block(analysis)
    allowed = set()
    for e in evidence.values():
        allowed |= numbers_in(e["reference"] + " " + e["translation"])
    allowed |= numbers_in(question)

    # 1 PLAN
    user = (f"WHAT THE CLIP IS ABOUT:\n{question}\n\nEVIDENCE (the only sourced facts you may use):\n{evidence_listing(evidence)}\n\n"
            f"REFERENCE PLAYBOOK (structure only):\n{playbook_block}")
    plan, info_plan = call_structured(
        llm, ScriptPlan,
        PLAN_SYSTEM.format(mode_rules=MODE_RULES[mode], max_evidence=MAX_SCRIPT_EVIDENCE, max_background=MAX_BACKGROUND),
        user, check=plan_check(evidence))
    info_plan["model"] = name

    # how many words are left for talking once the verses are read aloud
    verse_seconds = sum(
        min(len(evidence[i]["translation"].split()), SPOKEN_EXCERPT_WORDS) / VERSE_WORDS_PER_SECOND + VERSE_PAUSE_SECONDS
        for i in {i for p in plan.points if p.kind == "fact" for i in p.evidence_ids})
    word_budget = max(60, int((target_seconds - verse_seconds) * TALK_WORDS_PER_SECOND))

    # 2 WRITE
    writer = llm.writer or llm.raw
    check = text_check(evidence, plan, allowed, word_budget)
    write_user = (f"PLAN:\n{plan.model_dump_json(indent=1)}\n\n"
                  f"EVIDENCE (for context only, the video shows the text, you must not repeat it):\n{evidence_listing(evidence)}")
    draft, info_write = call_text(
        writer, name, WRITE_SYSTEM.format(persona=PERSONA, words=word_budget, mode_rules=MODE_RULES[mode],
                                          samples=SAMPLES, playbook=playbook_block),
        write_user, check=check)

    # 3 POLISH (if it fails we keep the draft and say so, the draft is already valid)
    warnings = list(playbook_warnings)
    infos = [info_plan, info_write]
    try:
        final, info_polish = call_text(
            writer, name, POLISH_SYSTEM.format(words=word_budget), f"DRAFT:\n{draft}", check=check)
        infos.append(info_polish)
    except Exception as e:
        final = draft
        warnings.append(f"The polish pass failed, so this is the first draft: {e}")

    # 4 AUDIT (a failed audit is a warning, never a crash)
    needs_review = []
    try:
        talk_only = "\n".join(l for l in final.splitlines() if not SHOW.fullmatch(l.strip()) and not VERIFY.fullmatch(l.strip()))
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

    # 5 CUTAWAYS (optional: needs the transcript; a failure is a warning)
    if transcript:
        try:
            infos.append(add_cutaways(scenes, transcript, llm))
        except Exception as e:
            warnings.append(f"Could not pick original-clip cutaways: {e}")

    total = round(sum(s.seconds for s in scenes), 1)
    if total > SHORTS_LIMIT_SECONDS:
        warnings.append(f"Estimated length is {total}s, over the {SHORTS_LIMIT_SECONDS}s Shorts limit. Shorten it or split it into two videos.")
    elif total > target_seconds * MAX_WORD_RATIO:
        warnings.append(f"Estimated length is {total}s but the target is {target_seconds}s.")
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
    verify = []
    for s in script.scenes:
        stamp = f"[{int(t // 60):02d}:{int(t % 60):02d}]"
        if s.kind == "verse":
            lines.append(f"{stamp} VERSE  {s.reference}  (credit: {s.credit})\n        {s.text}")
            if s.full_text:
                lines.append(f"        (full verse on screen: {s.full_text})")
        else:
            lines.append(f"{stamp} TALK   {s.text}")
            for c in s.cutaways:
                lines.append(f"        SHOW ORIGINAL {c.start:.1f}-{c.end:.1f}s: \"{c.text}\"")
            verify += s.verify
        t += s.seconds
    if verify:
        lines += ["", "VERIFY BEFORE PUBLISHING (not from our sources, a human must check):"] + [f"  - {v}" for v in verify]
    if script.needs_review:
        lines += ["", "CHECK THESE SENTENCES (the audit could not support them):"] + [f"  - {n}" for n in script.needs_review]
    if script.warnings:
        lines += ["", "NOTES:"] + [f"  - {w}" for w in script.warnings]
    return "\n".join(lines)

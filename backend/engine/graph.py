# WHAT: The LangGraph workflow. It wires the step functions (ingest -> transcribe ->
#       analyse -> research -> playbooks -> script) into one graph that shares a state dictionary and records
#       a trace.
# WHY:  The steps stay plain functions you can read and test alone. LangGraph adds what
#       they should not each handle themselves: passing state between steps, stopping the
#       whole run when one step fails, and (next) branching by output type and pausing for
#       human review. Later steps are added by writing a function and adding two lines here.
# HOW:  1. State is a typed dict. "trace" is a list that LangGraph appends to (the
#          operator.add part), so every step's trace entry is kept.
#       2. build_graph() defines each step as a small function, adds it with add_node(),
#          and connects them with edges. After every step a "conditional edge" checks
#          state["error"]; if set, the run goes straight to END.
#       3. After analyse the graph STOPS unless an output_type was chosen: that is the
#          human checkpoint where the user reviews the claims and picks the output.
#          Run again with output_type (and the saved analysis) and it continues.
#       4. A routing function then decides by policy: research, or skip_research (summary
#          and commentary outputs, non-Islamic domains, nothing checkable). A skip is
#          recorded in the trace too, so you can see WHY research did not run.
#       5. The START edge also routes: if the state already holds research (rewrite) it
#          jumps to the playbooks step, if it only holds an analysis (resume) to the routing
#          step, so earlier work is never repeated. Rewrites are common (drafts get
#          rejected), so redoing only the script must be cheap.
#       6. --video starts at the voice step with the saved script: voice (TTS, real audio lengths)
#          then render (FFmpeg). Nothing before it is repeated.
#       7. After research (or its skip) come playbooks (find how good videos answer this
#          type of question, no LLM) and script (plan, write, polish, audit). The run ends
#          there: the script is a draft for the human to review and edit.
#       Big data (the transcript) is stored as plain dicts in state and as files in the
#       run folder, never as media blobs in the state.

import json
import operator
from pathlib import Path
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from engine.analyse import analyse
from app.config import settings
from engine.errors import EngineError
from engine.llm import get_llm
from engine.media import extract_audio, probe
from engine.playbooks import find_playbooks
from engine.research import research_decision, run_research
from engine.schemas import Analysis, Playbook, ResearchResult, Script, ScriptScene, Transcript
from engine.manual_script import build_manual_script, build_packet, check_reply, fix_message, parse_reply, word_budget
from engine.cards import ensure_assets
from engine.framing import build_timeline, format_timeline
from engine.render import run_render
from engine.tts import run_voice
from engine.script import MAX_SCRIPT_EVIDENCE, collect_evidence, format_script, run_script
from engine.trace import traced
from engine.transcribe import transcribe


class State(TypedDict, total=False):
    clip: str
    run_dir: str
    info: dict
    audio: str
    transcript: dict
    analysis: dict
    output_type: str  # chosen by the user after reviewing the analysis
    research: dict
    playbooks: list
    playbook_warnings: list
    script: dict
    target_seconds: int
    script_mode: str  # "auto" (the LLM writes it) or "manual" (you paste it to ChatGPT and back)
    make_video: bool  # set by --video: voice + render the saved script
    timeline: list  # the whole video in order: greeting, original-clip moments, bridge, reply, closing
    video: str
    waiting: str  # set when the run stopped to wait for you (manual mode)
    error: str
    trace: Annotated[list, operator.add]


def go_on_or_end(next_step: str):
    # used as a conditional edge: stop the whole run if the last step set an error
    return lambda state: END if state.get("error") else next_step


def route_after_analysis(state: State, domain: str = "islamic"):
    # the human checkpoint and the research policy, in one place
    if state.get("error") or not state.get("output_type"):
        return END
    needed, _, _ = research_decision(domain, state["output_type"], Analysis(**state["analysis"]))
    return "research" if needed else "skip_research"


def build_graph(asr: str = "mock", llm_provider: str = "mock", domain: str = "islamic", tts: str = "mock",
                captions: bool = True, assets_dir: Path = Path("../storage/assets"), video: bool = False):
    llm = get_llm("mock" if video else llm_provider)  # voice + render need no LLM  # fails early with a clear message if the key is missing

    @traced("ingest")
    def ingest_step(state: State):
        run_dir = Path(state["run_dir"])
        run_dir.mkdir(parents=True, exist_ok=True)
        clip = Path(state["clip"])
        info = probe(clip)
        (run_dir / "info.json").write_text(info.model_dump_json(indent=2), encoding="utf-8")
        audio = extract_audio(clip, run_dir / "audio.wav")
        return {"info": info.model_dump(), "audio": str(audio)}

    @traced("transcribe")
    def transcribe_step(state: State):
        transcript = transcribe(Path(state["audio"]), provider=asr)
        run_dir = Path(state["run_dir"])
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "transcript.json").write_text(transcript.model_dump_json(indent=2), encoding="utf-8")
        return {"transcript": transcript.model_dump(), "_info": {"model": asr}}

    @traced("analyse")
    def analyse_step(state: State):
        transcript = Transcript(**state["transcript"])
        analysis, info = analyse(transcript, llm, domain=domain)
        (Path(state["run_dir"]) / "analysis.json").write_text(
            analysis.model_dump_json(indent=2), encoding="utf-8")
        return {"analysis": analysis.model_dump(mode="json"), "_info": info}

    @traced("research")
    def research_step(state: State):
        result, info = run_research(Analysis(**state["analysis"]), state["output_type"], domain, llm)
        (Path(state["run_dir"]) / "research.json").write_text(
            result.model_dump_json(indent=2), encoding="utf-8")
        return {"research": result.model_dump(mode="json"), "_info": info}

    @traced("research")
    def skip_research_step(state: State):
        _, reason, _ = research_decision(domain, state["output_type"], Analysis(**state["analysis"]))
        result = ResearchResult(skipped=True, reason=reason)
        (Path(state["run_dir"]) / "research.json").write_text(
            result.model_dump_json(indent=2), encoding="utf-8")
        return {"research": result.model_dump(mode="json"), "_info": {"status": "skipped", "error": None}}

    @traced("playbooks")
    def playbooks_step(state: State):
        analysis = Analysis(**state["analysis"])
        question = analysis.main_topic + ". " + " ".join(c.normalised_text for c in analysis.claims[:8])
        found, warnings = find_playbooks(question)
        return {"playbooks": [p.model_dump() for p in found], "playbook_warnings": warnings,
                "_info": {"model": settings.embed_provider}}

    def manual_script_step(state: State):
        # manual mode: write the prompt for ChatGPT, or check the reply you saved
        run_dir = Path(state["run_dir"])
        analysis = Analysis(**state["analysis"])
        playbooks = [Playbook(**p) for p in state.get("playbooks", [])]
        target = state.get("target_seconds", 90)
        reply_path = run_dir / "chatgpt_reply.txt"
        if not reply_path.exists():
            pose_names = list(ensure_assets(Path(assets_dir))[1])  # makes placeholder poses on a first run
            packet = build_packet(analysis, state["output_type"], state.get("research"), playbooks,
                                  state.get("transcript"), target, pose_names)
            (run_dir / "chatgpt_prompt.txt").write_text(packet, encoding="utf-8")
            return {"waiting": f"Open {run_dir / 'chatgpt_prompt.txt'}, paste all of it into ChatGPT, save ChatGPT's reply "
                               f"as {reply_path}, then run the same command again.",
                    "_info": {"status": "waiting", "model": "chatgpt (manual)"}}
        evidence = collect_evidence(state.get("research"))
        segments = state.get("transcript", {}).get("segments", [])
        try:
            reply = parse_reply(reply_path.read_text(encoding="utf-8"))
            problems = check_reply(reply, evidence, len(segments), word_budget(evidence, target), target,
                                  list(ensure_assets(Path(assets_dir))[1]))
        except ValueError as e:
            reply, problems = None, [str(e)]
        if problems:
            (run_dir / "chatgpt_fix.txt").write_text(fix_message(problems), encoding="utf-8")
            raise EngineError("ChatGPT's reply has problems:\n  - " + "\n  - ".join(problems) +
                              f"\nPaste {run_dir / 'chatgpt_fix.txt'} to ChatGPT, save its new reply over chatgpt_reply.txt, run again.")
        script = build_manual_script(reply, evidence, state.get("transcript"), state["output_type"], target,
                                     playbooks, state.get("playbook_warnings", []))
        (run_dir / "script.json").write_text(script.model_dump_json(indent=2), encoding="utf-8")
        (run_dir / "script.txt").write_text(format_script(script), encoding="utf-8")
        return {"script": script.model_dump(mode="json"), "_info": {"model": "chatgpt (manual)"}}

    @traced("script")
    def script_step(state: State):
        if state.get("script_mode") == "manual":
            return manual_script_step(state)
        script, info = run_script(
            Analysis(**state["analysis"]), state["output_type"], state.get("research"),
            [Playbook(**p) for p in state.get("playbooks", [])], state.get("playbook_warnings", []),
            llm, state.get("target_seconds", 90), state.get("transcript"))
        run_dir = Path(state["run_dir"])
        (run_dir / "script.json").write_text(script.model_dump_json(indent=2), encoding="utf-8")
        (run_dir / "script.txt").write_text(format_script(script), encoding="utf-8")
        return {"script": script.model_dump(mode="json"), "_info": info}

    @traced("voice")
    def voice_step(state: State):
        run_dir = Path(state["run_dir"])
        script = Script(**state["script"])
        _, poses, _ = ensure_assets(Path(assets_dir))
        clip = Path(state["clip"])
        timeline = build_timeline(script, probe(clip).duration if clip.exists() else None, set(poses))
        timeline, info = run_voice(timeline, run_dir / "voice", tts)
        (run_dir / "timeline.json").write_text(json.dumps([s.model_dump(mode="json") for s in timeline], indent=2), encoding="utf-8")
        (run_dir / "timeline.txt").write_text(format_timeline(timeline), encoding="utf-8")  # the video in order, real timings
        return {"timeline": [s.model_dump(mode="json") for s in timeline], "_info": info}

    @traced("render")
    def render_step(state: State):
        path, info = run_render([ScriptScene(**s) for s in state["timeline"]], state["script"]["verdict"],
                                Path(state["clip"]), Path(state["run_dir"]), Path(assets_dir), captions)
        return {"video": str(path), "_info": info}

    def route(state: State):
        return route_after_analysis(state, domain)

    graph = StateGraph(State)
    graph.add_node("ingest", ingest_step)
    graph.add_node("transcribe", transcribe_step)
    graph.add_node("analyse", analyse_step)
    graph.add_node("research", research_step)
    graph.add_node("skip_research", skip_research_step)
    graph.add_node("playbooks", playbooks_step)
    graph.add_node("script", script_step)
    graph.add_node("voice", voice_step)
    graph.add_node("render", render_step)

    paths = ["research", "skip_research", END]
    # resume: if an analysis is already in the state, skip straight to the routing step
    def start_at(s):
        if s.get("make_video"):  # the script is saved and approved: only voice and render are left
            return "voice"
        if s.get("research"):  # rewrite: research is already saved, redo only the script
            return "playbooks"
        return route(s) if s.get("analysis") else "ingest"

    graph.add_conditional_edges(START, start_at, ["ingest", "playbooks", "voice", *paths])
    graph.add_conditional_edges("ingest", go_on_or_end("transcribe"), ["transcribe", END])
    graph.add_conditional_edges("transcribe", go_on_or_end("analyse"), ["analyse", END])
    graph.add_conditional_edges("analyse", route, paths)
    graph.add_conditional_edges("research", go_on_or_end("playbooks"), ["playbooks", END])
    graph.add_conditional_edges("skip_research", go_on_or_end("playbooks"), ["playbooks", END])
    graph.add_conditional_edges("playbooks", go_on_or_end("script"), ["script", END])
    graph.add_edge("script", END)  # human script review: the run stops here
    graph.add_conditional_edges("voice", go_on_or_end("render"), ["render", END])
    graph.add_edge("render", END)
    return graph.compile()

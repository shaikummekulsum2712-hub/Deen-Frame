# WHAT: The LangGraph workflow. It wires the step functions (ingest -> transcribe ->
#       analyse -> research) into one graph that shares a state dictionary and records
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
#       5. The START edge also routes: if the state already holds an analysis (resume),
#          it jumps straight to the routing step, so earlier work is never repeated.
#       Big data (the transcript) is stored as plain dicts in state and as files in the
#       run folder, never as media blobs in the state.

import operator
from pathlib import Path
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from engine.analyse import analyse
from engine.llm import get_llm
from engine.media import extract_audio, probe
from engine.research import research_decision, run_research
from engine.schemas import Analysis, ResearchResult, Transcript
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


def build_graph(asr: str = "mock", llm_provider: str = "mock", domain: str = "islamic"):
    llm = get_llm(llm_provider)  # fails early with a clear message if the key is missing

    @traced("ingest")
    def ingest_step(state: State):
        run_dir = Path(state["run_dir"])
        run_dir.mkdir(parents=True, exist_ok=True)
        clip = Path(state["clip"])
        info = probe(clip)
        (run_dir / "info.json").write_text(info.model_dump_json(indent=2))
        audio = extract_audio(clip, run_dir / "audio.wav")
        return {"info": info.model_dump(), "audio": str(audio)}

    @traced("transcribe")
    def transcribe_step(state: State):
        transcript = transcribe(Path(state["audio"]), provider=asr)
        (Path(state["run_dir"]) / "transcript.json").write_text(transcript.model_dump_json(indent=2))
        return {"transcript": transcript.model_dump(), "_info": {"model": asr}}

    @traced("analyse")
    def analyse_step(state: State):
        transcript = Transcript(**state["transcript"])
        analysis, info = analyse(transcript, llm, domain=domain)
        (Path(state["run_dir"]) / "analysis.json").write_text(analysis.model_dump_json(indent=2))
        return {"analysis": analysis.model_dump(mode="json"), "_info": info}

    @traced("research")
    def research_step(state: State):
        result, info = run_research(Analysis(**state["analysis"]), state["output_type"], domain, llm)
        (Path(state["run_dir"]) / "research.json").write_text(result.model_dump_json(indent=2))
        return {"research": result.model_dump(mode="json"), "_info": info}

    @traced("research")
    def skip_research_step(state: State):
        _, reason, _ = research_decision(domain, state["output_type"], Analysis(**state["analysis"]))
        result = ResearchResult(skipped=True, reason=reason)
        (Path(state["run_dir"]) / "research.json").write_text(result.model_dump_json(indent=2))
        return {"research": result.model_dump(mode="json"), "_info": {"status": "skipped", "error": None}}

    def route(state: State):
        return route_after_analysis(state, domain)

    graph = StateGraph(State)
    graph.add_node("ingest", ingest_step)
    graph.add_node("transcribe", transcribe_step)
    graph.add_node("analyse", analyse_step)
    graph.add_node("research", research_step)
    graph.add_node("skip_research", skip_research_step)

    paths = ["research", "skip_research", END]
    # resume: if an analysis is already in the state, skip straight to the routing step
    graph.add_conditional_edges(START, lambda s: route(s) if s.get("analysis") else "ingest", ["ingest", *paths])
    graph.add_conditional_edges("ingest", go_on_or_end("transcribe"), ["transcribe", END])
    graph.add_conditional_edges("transcribe", go_on_or_end("analyse"), ["analyse", END])
    graph.add_conditional_edges("analyse", route, paths)
    graph.add_edge("research", END)  # script writing comes next
    graph.add_edge("skip_research", END)
    return graph.compile()

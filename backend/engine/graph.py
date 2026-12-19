# WHAT: The LangGraph workflow. It wires the step functions (ingest -> transcribe ->
#       analyse) into one graph that shares a state dictionary and records a trace.
# WHY:  The steps stay plain functions you can read and test alone. LangGraph adds what
#       they should not each handle themselves: passing state between steps, stopping the
#       whole run when one step fails, and (next) branching by output type and pausing for
#       human review. Later steps are added by writing a function and adding two lines here.
# HOW:  1. State is a typed dict. "trace" is a list that LangGraph appends to (the
#          operator.add part), so every step's trace entry is kept.
#       2. build_graph() defines each step as a small function, adds it with add_node(),
#          and connects them with edges. After every step a "conditional edge" checks
#          state["error"]; if set, the run goes straight to END.
#       3. The graph stops after analyse: that is the human checkpoint where the user
#          reviews the transcript, claims and suggested output types.
#       Big data (the transcript) is stored as plain dicts in state and as files in the
#       run folder, never as media blobs in the state.

import operator
from pathlib import Path
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from engine.analyse import analyse
from engine.llm import get_llm
from engine.media import extract_audio, probe
from engine.schemas import Transcript
from engine.trace import traced
from engine.transcribe import transcribe


class State(TypedDict, total=False):
    clip: str
    run_dir: str
    info: dict
    audio: str
    transcript: dict
    analysis: dict
    error: str
    trace: Annotated[list, operator.add]


def go_on_or_end(next_step: str):
    # used as a conditional edge: stop the whole run if the last step set an error
    return lambda state: END if state.get("error") else next_step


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

    graph = StateGraph(State)
    graph.add_node("ingest", ingest_step)
    graph.add_node("transcribe", transcribe_step)
    graph.add_node("analyse", analyse_step)

    graph.add_edge(START, "ingest")
    graph.add_conditional_edges("ingest", go_on_or_end("transcribe"), ["transcribe", END])
    graph.add_conditional_edges("transcribe", go_on_or_end("analyse"), ["analyse", END])
    graph.add_edge("analyse", END)  # human review checkpoint comes after this
    return graph.compile()

# WHAT: The command-line runner. Builds the graph, runs it on one clip, saves the trace,
#       and prints the per-step table (time, model, tokens, retries, tool calls, errors).
# WHY:  We want to run the engine and inspect every stage without the website. The same
#       trace.json is what the "how this was made" panel will show later.
#       The run happens in two rounds because a human decides in between:
#         round 1: python -m engine.run clip.mp4
#                  -> ingest, transcribe, analyse, then STOPS so you can review analysis.json
#         round 2: python -m engine.run clip.mp4 --resume --output-type educational_explanation
#                  -> loads the saved transcript + analysis (nothing is redone) and
#                     continues with research, playbooks and script (a draft to review).
#         redo : python -m engine.run clip.mp4 --rewrite --output-type myth_vs_fact
#                  -> reuses the saved research and only writes the script again.
# HOW:  --asr mock|faster-whisper   --llm mock|openrouter|groq   --domain islamic
#       video: python -m engine.run clip.mp4 --video --tts edge   (voice + FFmpeg render of the saved script.json)
#       --script-mode manual: the script step writes chatgpt_prompt.txt and stops; paste it into
#       ChatGPT, save the JSON reply as chatgpt_reply.txt, run again (a bad reply writes chatgpt_fix.txt).
#       Output goes to storage/runs/<clip name>/ : info.json, audio.wav, transcript.json,
#       analysis.json, research.json, script.json, script.txt, trace.json (a resumed run adds to the old trace).

import argparse
import json
from pathlib import Path

from app.enums import OutputType
from engine.errors import EngineError
from engine.graph import build_graph
from engine.trace import format_trace


def run_pipeline(clip: Path, out_root: Path, asr: str = "mock", llm: str = "mock",
                 domain: str = "islamic", output_type: str | None = None, resume: bool = False,
                 rewrite: bool = False, target_seconds: int = 90, script_mode: str = "auto",
                 video: bool = False, tts: str = "mock", captions: bool = True, assets_dir: Path = Path("../storage/assets")) -> dict:
    valid_types = [t.value for t in OutputType]
    if output_type and output_type not in valid_types:
        raise EngineError(f"Unknown output type '{output_type}'. Choose one of: {', '.join(valid_types)}")
    clip = Path(clip).resolve()
    run_dir = (Path(out_root) / clip.stem).resolve()
    state = {"clip": str(clip), "run_dir": str(run_dir)}
    old_trace = []
    if video:  # voice + render the saved script (review and edit script.json first if you like)
        resume = True
        script_path = run_dir / "script.json"
        if not script_path.exists():
            raise EngineError(f"No script to turn into a video: {script_path} is missing. Make the script first.")
        state["script"] = json.loads(script_path.read_text(encoding="utf-8"))
        state["make_video"] = True
    if rewrite:  # redo only the script: reuse everything saved before it
        resume = True
        if not output_type:
            raise EngineError("--rewrite needs --output-type, the same one used for the research.")
    state["target_seconds"] = target_seconds
    state["script_mode"] = script_mode
    if resume:
        for key in (() if video else ("transcript", "analysis")):
            path = run_dir / f"{key}.json"
            if not path.exists():
                raise EngineError(f"Nothing to resume: {path} is missing. Run the clip once without --resume first.")
            state[key] = json.loads(path.read_text(encoding="utf-8"))
        if rewrite:
            research_path = run_dir / "research.json"
            if not research_path.exists():
                raise EngineError(f"Nothing to rewrite: {research_path} is missing. Run once with --resume --output-type first.")
            state["research"] = json.loads(research_path.read_text(encoding="utf-8"))
        trace_path = run_dir / "trace.json"
        old_trace = json.loads(trace_path.read_text(encoding="utf-8")) if trace_path.exists() else []
    if output_type:
        state["output_type"] = output_type

    graph = build_graph(asr=asr, llm_provider=llm, domain=domain, tts=tts, captions=captions,
                        assets_dir=assets_dir, video=video)
    final = graph.invoke(state)
    # a step that ran again replaces its old row (e.g. an earlier "research skipped")
    new_steps = {t["step"] for t in final.get("trace", [])}
    final["trace"] = [t for t in old_trace if t["step"] not in new_steps] + final.get("trace", [])
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "trace.json").write_text(json.dumps(final["trace"], indent=2), encoding="utf-8")
    final["run_dir"] = str(run_dir)
    return final


def print_research(research: dict):
    if research.get("skipped"):
        print(f"\nResearch skipped: {research['reason']}")
        return
    for t in research["targets"]:
        print(f"\nResearch target: {t['target']}  [{t['outcome']}]")
        for e in t["evidence"]:
            print(f"  - {e['reference']} ({e['stance']}): {e['relevance_note']}")
    for w in research["warnings"]:
        print(f"\nNote: {w}")


def print_script(script: dict):
    from engine.schemas import Script
    from engine.script import format_script

    print("\n" + format_script(Script(**script)))


def main():
    parser = argparse.ArgumentParser(description="Run the Deen Frame engine on a clip")
    parser.add_argument("clip", type=Path)
    parser.add_argument("--asr", default="mock", help="mock or faster-whisper")
    parser.add_argument("--llm", default="mock", help="mock, openrouter, or groq")
    parser.add_argument("--domain", default="islamic")
    parser.add_argument("--output-type", default=None, help="chosen after reviewing the analysis")
    parser.add_argument("--resume", action="store_true", help="reuse the saved transcript and analysis")
    parser.add_argument("--rewrite", action="store_true", help="redo only the script (reuses saved research)")
    parser.add_argument("--seconds", type=int, default=90, help="target video length in seconds")
    parser.add_argument("--script-mode", default="auto", choices=["auto", "manual"],
                        help="auto: the LLM writes the script. manual: you paste a prompt into ChatGPT and save its reply")
    parser.add_argument("--video", action="store_true", help="turn the saved script.json into the voice and the finished video")
    parser.add_argument("--tts", default="mock", help="mock (silent, for testing) or edge (free online voice)")
    parser.add_argument("--no-captions", action="store_true", help="leave the captions out of the video")
    parser.add_argument("--assets", type=Path, default=Path("../storage/assets"), help="folder for background.png and character.png")
    parser.add_argument("--out", type=Path, default=Path("../storage/runs"))
    args = parser.parse_args()
    try:
        final = run_pipeline(args.clip, args.out, args.asr, args.llm, args.domain, args.output_type, args.resume,
                             args.rewrite, args.seconds, args.script_mode,
                             args.video, args.tts, not args.no_captions, args.assets)
    except EngineError as e:
        print(f"Error: {e}")
        raise SystemExit(1)
    print(format_trace(final["trace"]))
    if final.get("error"):
        raise SystemExit(1)
    if final.get("video"):
        from engine.framing import format_timeline
        from engine.schemas import ScriptScene

        print("\n" + format_timeline([ScriptScene(**s) for s in final["timeline"]]))
        print(f"\nVIDEO: {final['video']}\nCredits and things to verify: {final['run_dir']}/description.txt")
    elif final.get("waiting"):
        print_research(final["research"])
        print(f"\nWAITING FOR YOU: {final['waiting']}")
    elif final.get("script"):
        print_research(final["research"])
        print_script(final["script"])
        print(f"\nFiles are in {final['run_dir']} (edit script.txt / script.json, or re-run with --rewrite)")
        print("Next: voice (coming next).")
    elif final.get("research"):
        print_research(final["research"])
    else:
        print(f"\nTopic: {final['analysis']['main_topic']}")
        print(f"Files are in {final['run_dir']}")
        print("Next: review analysis.json, then re-run with --resume --output-type <type>.")


if __name__ == "__main__":
    main()

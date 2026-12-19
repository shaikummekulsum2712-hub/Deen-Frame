# WHAT: The command-line runner. Builds the graph, runs it on one clip, saves the trace,
#       and prints the per-step table (time, model, tokens, retries, errors).
# WHY:  We want to run the engine and inspect every stage without the website. The same
#       trace.json is what the "how this was made" panel will show later.
# HOW:  python -m engine.run path/to/clip.mp4 --asr mock --llm mock
#       --asr  : mock or faster-whisper        --llm : mock or groq
#       Output goes to storage/runs/<clip name>/ : info.json, audio.wav, transcript.json,
#       analysis.json, trace.json.

import argparse
import json
from pathlib import Path

from engine.errors import EngineError
from engine.graph import build_graph
from engine.trace import format_trace


def run_pipeline(clip: Path, out_root: Path, asr: str = "mock", llm: str = "mock", domain: str = "islamic") -> dict:
    clip = Path(clip)
    run_dir = Path(out_root) / clip.stem
    graph = build_graph(asr=asr, llm_provider=llm, domain=domain)
    final = graph.invoke({"clip": str(clip), "run_dir": str(run_dir)})
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "trace.json").write_text(json.dumps(final["trace"], indent=2))
    final["run_dir"] = str(run_dir)
    return final


def main():
    parser = argparse.ArgumentParser(description="Run the Deen Frame engine on a clip")
    parser.add_argument("clip", type=Path)
    parser.add_argument("--asr", default="mock", help="mock or faster-whisper")
    parser.add_argument("--llm", default="mock", help="mock or groq")
    parser.add_argument("--out", type=Path, default=Path("../storage/runs"))
    args = parser.parse_args()
    try:
        final = run_pipeline(args.clip, args.out, asr=args.asr, llm=args.llm)
    except EngineError as e:
        print(f"Error: {e}")
        raise SystemExit(1)
    print(format_trace(final["trace"]))
    if final.get("error"):
        raise SystemExit(1)
    topic = final["analysis"]["main_topic"]
    print(f"\nTopic: {topic}")
    print(f"Files are in {final['run_dir']}")
    print("Next: review the analysis, then choose an output type (human checkpoint).")


if __name__ == "__main__":
    main()

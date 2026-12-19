# WHAT: The command-line runner for the engine. Runs the steps in order for one clip and
#       saves each step's result as a file in a run folder.
# WHY:  We want to get a video out and inspect every stage, without needing the website.
#       Each step saves a file, so a failed step can be fixed and re-run without
#       redoing the earlier ones (and without paying for them again).
# HOW:  python -m engine.run path/to/clip.mp4 --provider mock
#       Output goes to storage/runs/<clip name>/ : info.json, audio.wav, transcript.json.
#       New steps are added by writing one function and adding it to run_pipeline().

import argparse
from pathlib import Path

from engine.media import EngineError, extract_audio, probe
from engine.transcribe import transcribe


def run_pipeline(clip: Path, out_root: Path, provider: str = "mock") -> Path:
    run_dir = out_root / clip.stem
    run_dir.mkdir(parents=True, exist_ok=True)

    print("[1/2] Reading media info and extracting audio...")
    info = probe(clip)
    (run_dir / "info.json").write_text(info.model_dump_json(indent=2))
    audio = extract_audio(clip, run_dir / "audio.wav")

    print(f"[2/2] Transcribing with '{provider}'...")
    transcript = transcribe(audio, provider=provider)
    (run_dir / "transcript.json").write_text(transcript.model_dump_json(indent=2))

    print(f"Done. Files are in {run_dir}")
    return run_dir


def main():
    parser = argparse.ArgumentParser(description="Run the Deen Frame engine on a clip")
    parser.add_argument("clip", type=Path)
    parser.add_argument("--provider", default="mock", help="mock or faster-whisper")
    parser.add_argument("--out", type=Path, default=Path("../storage/runs"))
    args = parser.parse_args()
    try:
        run_pipeline(args.clip, args.out, args.provider)
    except EngineError as e:
        print(f"Error: {e}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()

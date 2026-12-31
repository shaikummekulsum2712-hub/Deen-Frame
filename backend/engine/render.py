# WHAT: Step 8 (render). Builds the finished vertical video (1080x1920 MP4) from the script, the
#       scene audio, the original clip and the pictures drawn by cards.py. Also writes
#       description.txt (credits + the things a human must still verify).
# WHY:  This is the product: script text becomes something you can upload. Every scene becomes
#       its own short video segment first, then the segments are joined. One segment per scene
#       keeps FFmpeg commands small, errors easy to locate, and lets us later re-render a single
#       scene. All segments use identical settings, so joining is a cheap copy.
# HOW:  Per scene (the scene's length = its real audio length + a short pause):
#         talk scene   background, big bobbing character, caption pieces (neo-brutalist boxes)
#                      timed across the audio. If the scene has cutaways, the matching moments of
#                      the ORIGINAL clip play (muted) in the top 45% under an "ORIGINAL CLIP" tag,
#                      and the character moves to the lower part.
#         verse scene  background and the verse card: Arabic on top, English below, credit at the
#                      bottom. The English is what the narrator reads.
#       All text is drawn by cards.py as PNGs and laid over the video with FFmpeg's overlay filter.
#       Then: concat all segments, verify the result with ffprobe, remove temporary files.
#       Commands are lists passed to subprocess (never a shell string), so paths with spaces work.

import shutil
import subprocess
from pathlib import Path

from PIL import Image

from engine.cards import H, W, caption_chunks, caption_png, ensure_assets, tag_png, verse_card_png
from engine.errors import EngineError
from engine.media import probe
from engine.schemas import Script, ScriptScene

CLIP_H = 864  # the original clip takes the top 45% of the frame
PAD_SECONDS = 0.25  # a short breath after each scene's audio
FPS = 30
CORAL = "#FF8D7A"


def ffmpeg(args: list[str]):
    if shutil.which("ffmpeg") is None:
        raise EngineError("ffmpeg is not installed or not on PATH. Install FFmpeg first.")
    result = subprocess.run(["ffmpeg", "-y", "-v", "error", "-nostdin", *args], capture_output=True, text=True)
    if result.returncode != 0:
        tail = "\n".join(result.stderr.strip().splitlines()[-5:])
        raise EngineError(f"ffmpeg failed: {tail}")


def cutaway_video(clip: Path, cutaways: list, duration: float, out: Path) -> Path:
    """Cut the chosen moments out of the original clip, join them, then freeze or trim to the scene length."""
    chains = [
        f"[0:v]trim=start={c.start:.3f}:end={c.end:.3f},setpts=PTS-STARTPTS,fps={FPS},"
        f"scale={W}:{CLIP_H}:force_original_aspect_ratio=increase,crop={W}:{CLIP_H},setsar=1[v{k}]"
        for k, c in enumerate(cutaways)]
    joined = "".join(f"[v{k}]" for k in range(len(cutaways))) + f"concat=n={len(cutaways)}:v=1:a=0[c]"
    tail = f"[c]tpad=stop_mode=clone:stop_duration={duration:.3f},trim=duration={duration:.3f},setpts=PTS-STARTPTS[out]"
    ffmpeg(["-i", str(clip), "-filter_complex", ";".join(chains + [joined, tail]), "-map", "[out]", "-an",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", str(out)])
    return out


class SceneBuilder:
    """Collects the inputs and filters of one scene's FFmpeg command."""

    def __init__(self, length: float):
        self.length, self.inputs, self.filters, self.last, self.count = length, [], [], "base", 0

    def still(self, path: Path) -> int:
        """Add a picture that lasts the whole scene. Returns its input number."""
        self.inputs += ["-loop", "1", "-framerate", str(FPS), "-t", f"{self.length:.3f}", "-i", str(path)]
        self.count += 1
        return self.count - 1

    def video(self, path: Path) -> int:
        """Add a video or audio file as is. Returns its input number."""
        self.inputs += ["-i", str(path)]
        self.count += 1
        return self.count - 1

    def overlay(self, index: int, x: str, y: str, enable: str | None = None, pre: str = ""):
        label = f"v{len(self.filters)}"
        src = f"[{index}:v]"
        if pre:
            self.filters.append(f"{src}{pre}[p{label}]")
            src = f"[p{label}]"
        extra = f":enable='{enable}'" if enable else ""
        self.filters.append(f"[{self.last}]{src}overlay=x={x}:y={y}{extra}[{label}]")
        self.last = label


def render_scene(n: int, scene: ScriptScene, clip: Path, tmp: Path, background: Path, character: Path,
                 captions: bool) -> Path:
    length = round(scene.seconds + PAD_SECONDS, 3)
    b = SceneBuilder(length)
    bg = b.still(background)
    b.filters.append(f"[{bg}:v]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},setsar=1[base]")
    ch = b.still(character)

    if scene.kind == "verse":
        card = verse_card_png(scene.reference, scene.arabic or "", scene.full_text or scene.text, scene.credit or "",
                              tmp / f"verse_{n}.png")
        card_h = Image.open(card).height
        b.overlay(b.still(card), "0", str((H - card_h) // 2 - 40))
    else:
        has_cut = bool(scene.cutaways) and clip.exists()
        if has_cut:
            clip_video = cutaway_video(clip, scene.cutaways, length, tmp / f"cut_{n}.mp4")
            b.overlay(b.video(clip_video), "0", "0")
            b.overlay(b.still(tag_png("ORIGINAL CLIP", tmp / "tag.png", CORAL)), "24", "24")
            char_h, char_y = 640, H - 640 - 30
            cap_y = CLIP_H + 40
        else:
            char_h, char_y = 1000, H - 1000 - 20
            cap_y = 1300
        # the character gently bobs while the narrator talks
        b.overlay(ch, "(W-w)/2", f"{char_y}+10*sin(5*t)", pre=f"scale=-1:{char_h}")
        if captions:
            chunks = caption_chunks(scene.text)
            weights = [max(1, len(c)) for c in chunks]
            total, t = sum(weights), 0.0
            for i, (chunk, weight) in enumerate(zip(chunks, weights)):
                start, end = t, t + scene.seconds * weight / total
                t = end
                last = i == len(chunks) - 1
                png = caption_png(chunk, tmp / f"cap_{n}_{i}.png")
                b.overlay(b.still(png), "0", str(cap_y),
                          enable=f"between(t,{start:.2f},{(length if last else end):.2f})")

    audio = b.video(Path(scene.audio))
    b.filters.append(f"[{b.last}]format=yuv420p[vout]")
    b.filters.append(f"[{audio}:a]apad=whole_dur={length:.3f}[aout]")
    out = tmp / f"scene_{n:02d}.mp4"
    ffmpeg([*b.inputs, "-filter_complex", ";".join(b.filters), "-map", "[vout]", "-map", "[aout]",
            "-t", f"{length:.3f}", "-r", str(FPS), "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-ac", "2", str(out)])
    return out


def write_description(script: Script, path: Path):
    credits = sorted({s.credit for s in script.scenes if s.credit})
    verify = [v for s in script.scenes for v in s.verify]
    lines = [script.verdict, "", "Sources:"] + [f"- {s.reference}" for s in script.scenes if s.kind == "verse"]
    lines += ["", "Credits:"] + [f"- {c}" for c in credits]
    if verify:
        lines += ["", "VERIFY BEFORE PUBLISHING (not from our sources; delete this section after checking):"] + [f"- {v}" for v in verify]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_render(script: Script, clip: Path, run_dir: Path, assets_dir: Path, captions: bool = True) -> tuple[Path, dict]:
    if any(not s.audio or not Path(s.audio).exists() for s in script.scenes):
        raise EngineError("Some scenes have no audio yet. Run the voice step first (--video does both).")
    background, character, placeholders = ensure_assets(assets_dir)
    tmp = run_dir / "render_tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        segments = [render_scene(n, s, Path(clip), tmp, background, character, captions) for n, s in enumerate(script.scenes)]
        listing = tmp / "segments.txt"
        listing.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in segments), encoding="utf-8")
        video = run_dir / "video.mp4"
        ffmpeg(["-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", "-movflags", "+faststart", str(video)])
        info = probe(video)
        if (info.width, info.height) != (W, H) or not info.has_audio:
            raise EngineError(f"The finished video looks wrong: {info.width}x{info.height}, audio={info.has_audio}.")
        write_description(script, run_dir / "description.txt")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    note = f"{len(segments)} scenes, {info.duration:.1f}s, {W}x{H}" + (" (placeholder art: put your own PNGs in storage/assets)" if placeholders else "")
    return video, {"model": "ffmpeg", "status": "ok", "attempts": 1, "retries": 0, "note": note}

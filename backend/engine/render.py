# WHAT: Step 8 (render). Builds the finished vertical video (1080x1920 MP4) from the timeline
#       (greeting, original-clip moments, bridge, reply scenes, closing), the scene audio and the
#       pictures drawn by cards.py. Also writes description.txt (credits + things to verify).
# WHY:  This is the product: script text becomes something you can upload. Every scene becomes
#       its own short video segment first, then the segments are joined. One segment per scene
#       keeps FFmpeg commands small, errors easy to locate, and lets us later re-render a single
#       scene. All segments use identical settings, so joining is a cheap copy.
# HOW:  Per scene (a talk/verse scene lasts as long as its real audio + a short pause):
#         claim scene  the original clip's moment with ITS OWN sound: the clip fills the top 45%
#                      (a blurred copy behind it if it is not the same shape), the character
#                      waits below under an "ORIGINAL CLIP" tag.
#         talk scene   background, the scene's character pose, captions timed across the audio, and
#                      a still picture from the original clip at the top (the moment being answered).
#         verse scene  background and the verse card: Arabic on top, English below, credit at the
#                      bottom. The English is what the narrator reads.
#       All text is drawn by cards.py as PNGs and laid over the video with FFmpeg's overlay filter.
#       Then: concat all segments, verify the result with ffprobe, remove temporary files.
#       Commands are lists passed to subprocess (never a shell string), so paths with spaces work.

import shutil
import subprocess
from pathlib import Path

from PIL import Image

from engine.cards import CLIP_H, H, W, caption_chunks, caption_png, clip_area_png, ensure_assets, pick_pose, tag_png, verse_card_png
from engine.errors import EngineError
from engine.media import probe
from engine.schemas import Script, ScriptScene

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

    def silence(self) -> int:
        """A silent stereo audio input, for a clip that has no sound track."""
        self.inputs += ["-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo"]
        self.count += 1
        return self.count - 1

    def overlay_label(self, label_in: str, x: str, y: str):
        """Overlay a video made inside the filter graph (not an input file)."""
        label = f"v{len(self.filters)}"
        self.filters.append(f"[{self.last}][{label_in}]overlay=x={x}:y={y}[{label}]")
        self.last = label

    def overlay(self, index: int, x: str, y: str, enable: str | None = None, pre: str = ""):
        label = f"v{len(self.filters)}"
        src = f"[{index}:v]"
        if pre:
            self.filters.append(f"{src}{pre}[p{label}]")
            src = f"[p{label}]"
        extra = f":enable='{enable}'" if enable else ""
        self.filters.append(f"[{self.last}]{src}overlay=x={x}:y={y}{extra}[{label}]")
        self.last = label


def render_claim(n: int, scene: ScriptScene, clip: Path, has_audio: bool, tmp: Path, background: Path,
                 pose: Path) -> Path:
    """A moment of the original clip, with its own sound, on top; background and a waiting character below."""
    c = scene.cutaways[0]
    length = round(c.end - c.start, 3)
    b = SceneBuilder(length)
    bg = b.still(background)
    b.filters.append(f"[{bg}:v]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},setsar=1[base]")
    ch = b.still(pose)
    src = b.video(clip)
    b.filters.append(
        f"[{src}:v]trim=start={c.start:.3f}:end={c.end:.3f},setpts=PTS-STARTPTS,fps={FPS},split[a][b];"
        f"[b]scale={W}:{CLIP_H}:force_original_aspect_ratio=increase,crop={W}:{CLIP_H},boxblur=25:3[bb];"
        f"[a]scale={W}:{CLIP_H}:force_original_aspect_ratio=decrease[aa];"
        f"[bb][aa]overlay=(W-w)/2:(H-h)/2[clipv]")
    b.overlay_label("clipv", "0", "0")
    b.overlay(b.still(tag_png("ORIGINAL CLIP", tmp / "tag.png")), "24", "24")
    b.overlay(ch, "(W-w)/2", str(H - 640 - 30), pre="scale=-1:640")
    if has_audio:
        b.filters.append(f"[{src}:a]atrim=start={c.start:.3f}:end={c.end:.3f},asetpts=PTS-STARTPTS,apad=whole_dur={length:.3f}[aout]")
    else:
        silent = b.silence()
        b.filters.append(f"[{silent}:a]atrim=duration={length:.3f}[aout]")
    return encode(b, length, tmp / f"scene_{n:02d}.mp4")


def encode(b: "SceneBuilder", length: float, out: Path) -> Path:
    b.filters.append(f"[{b.last}]format=yuv420p[vout]")
    ffmpeg([*b.inputs, "-filter_complex", ";".join(b.filters), "-map", "[vout]", "-map", "[aout]",
            "-t", f"{length:.3f}", "-r", str(FPS), "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-ac", "2", str(out)])
    return out


def clip_still(clip: Path, second: float, tmp: Path) -> Path:
    """One picture from the original clip, laid into the top area. Made once per second value."""
    out = tmp / f"still_{int(second * 100)}.png"
    if not out.exists():
        raw = tmp / "raw_frame.png"
        ffmpeg(["-ss", f"{second:.2f}", "-i", str(clip), "-frames:v", "1", str(raw)])
        clip_area_png(raw, out)
    return out


def render_scene(n: int, scene: ScriptScene, tmp: Path, background: Path, poses: dict, captions: bool,
                 clip: Path | None = None) -> Path:
    length = round(scene.seconds + PAD_SECONDS, 3)
    b = SceneBuilder(length)
    bg = b.still(background)
    b.filters.append(f"[{bg}:v]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},setsar=1[base]")

    if scene.kind == "verse":
        card = verse_card_png(scene.reference, scene.arabic or "", scene.full_text or scene.text, scene.credit or "",
                              tmp / f"verse_{n}.png")
        card_h = Image.open(card).height
        b.overlay(b.still(card), "0", str((H - card_h) // 2 - 40))
    else:
        if scene.frame_at is not None and clip is not None and clip.exists():
            b.overlay(b.still(clip_still(clip, scene.frame_at, tmp)), "0", "0")  # what is being answered, at the top
            b.overlay(b.still(tag_png("FROM THE CLIP", tmp / "tag2.png")), "24", "24")
        pose = pick_pose(poses, scene.pose)
        b.overlay(b.still(pose), "(W-w)/2", str(H - 1000 - 20), pre="scale=-1:1000")
        if captions:
            chunks = caption_chunks(scene.text)
            weights = [max(1, len(c)) for c in chunks]
            total, t = sum(weights), 0.0
            for i, (chunk, weight) in enumerate(zip(chunks, weights)):
                start, end = t, t + scene.seconds * weight / total
                t = end
                last = i == len(chunks) - 1
                png = caption_png(chunk, tmp / f"cap_{n}_{i}.png")
                b.overlay(b.still(png), "0", "1300",
                          enable=f"between(t,{start:.2f},{(length if last else end):.2f})")

    audio = b.video(Path(scene.audio))
    b.filters.append(f"[{audio}:a]apad=whole_dur={length:.3f}[aout]")
    return encode(b, length, tmp / f"scene_{n:02d}.mp4")


def write_description(scenes: list[ScriptScene], verdict: str, path: Path):
    credits = sorted({s.credit for s in scenes if s.credit})
    verify = [v for s in scenes for v in s.verify]
    lines = [verdict, "", "Sources:"] + [f"- {s.reference}" for s in scenes if s.kind == "verse"]
    lines += ["", "Credits:"] + [f"- {c}" for c in credits]
    if verify:
        lines += ["", "VERIFY BEFORE PUBLISHING (not from our sources; delete this section after checking):"] + [f"- {v}" for v in verify]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_render(scenes: list[ScriptScene], verdict: str, clip: Path, run_dir: Path, assets_dir: Path,
               captions: bool = True) -> tuple[Path, dict]:
    if any(s.kind != "claim" and (not s.audio or not Path(s.audio).exists()) for s in scenes):
        raise EngineError("Some scenes have no audio yet. Run the voice step first (--video does both).")
    background, poses, placeholders = ensure_assets(assets_dir)
    clip = Path(clip)
    if any(s.kind == "claim" for s in scenes) and not clip.exists():
        raise EngineError(f"The original clip is needed for the claim part but was not found: {clip}")
    clip_has_audio = probe(clip).has_audio if clip.exists() else False
    tmp = run_dir / "render_tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        segments = []
        for n, s in enumerate(scenes):
            if s.kind == "claim":
                segments.append(render_claim(n, s, clip, clip_has_audio, tmp, background, pick_pose(poses, "listening")))
            else:
                segments.append(render_scene(n, s, tmp, background, poses, captions, clip))
        listing = tmp / "segments.txt"
        listing.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in segments), encoding="utf-8")
        video = run_dir / "video.mp4"
        ffmpeg(["-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", "-movflags", "+faststart", str(video)])
        info = probe(video)
        if (info.width, info.height) != (W, H) or not info.has_audio:
            raise EngineError(f"The finished video looks wrong: {info.width}x{info.height}, audio={info.has_audio}.")
        write_description(scenes, verdict, run_dir / "description.txt")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    note = f"{len(segments)} scenes, {info.duration:.1f}s, {W}x{H}" + (" (placeholder art: see storage/assets)" if placeholders else "")
    return video, {"model": "ffmpeg", "status": "ok", "attempts": 1, "retries": 0, "note": note}

# WHAT: Builds the final TIMELINE of the video around the script: a greeting, the moments of the
#       ORIGINAL clip that make the claim (played with their own sound), a short bridge, then
#       the script's reply scenes, then a closing line.
# WHY:  A response video works like a conversation: first the viewer hears what is being
#       answered, then the answer. The script (script.json) stays the pure reply; this file
#       adds everything around it, so the script is never touched and re-running is safe.
# HOW:  build_timeline() returns a new list of scenes:
#         intro  -> claim scenes -> bridge -> the script's scenes -> outro
#       The claim moments are the cutaways the script step picked (the moments each reply
#       answers). They are sorted by time, padded a little so no word is cut, and joined when
#       they are close together. Edit the sentences below to change the greeting and closing.
#       While the reply talks, a still picture from the original clip stays at the top: the moment
#       the current scene answers, or the last one shown (frame_at = second of the clip).
#       If the script has no cutaways, there is no claim part and the intro is only the greeting.

from engine.schemas import Cutaway, Script, ScriptScene

INTRO = "Assalamu alaikum. Let's look at this video first."
INTRO_NO_CLIP = "Assalamu alaikum."
BRIDGE = "Alright, here is the response."  # set to "" to skip it
OUTRO = "That's it for today. If this was useful, share it with someone who needs it. Jazakallahu khairan for watching, and Assalamu alaikum."

PAD_BEFORE = 0.3  # seconds kept before a chosen moment so the first word is not clipped
PAD_AFTER = 0.5
JOIN_GAP = 1.5  # moments closer than this are played as one piece


def claim_ranges(script: Script, clip_seconds: float | None) -> list[Cutaway]:
    """The moments of the original clip to play, in the order they were said."""
    found = sorted((c for s in script.scenes for c in s.cutaways), key=lambda c: c.start)
    ranges: list[Cutaway] = []
    for c in found:
        start = max(0.0, c.start - PAD_BEFORE)
        end = c.end + PAD_AFTER
        if clip_seconds:
            end = min(end, clip_seconds)
        if end - start < 0.5:
            continue
        if ranges and start - ranges[-1].end <= JOIN_GAP:
            last = ranges[-1]
            if c.text.strip() not in last.text:
                last.text = f"{last.text} {c.text.strip()}".strip()
            last.end = max(last.end, end)
        else:
            ranges.append(Cutaway(start=round(start, 2), end=round(end, 2), text=c.text.strip()))
    return ranges


def _talk(text: str, role: str, pose: str | None) -> ScriptScene:
    return ScriptScene(kind="talk", text=text, seconds=0, role=role, pose=pose)


def build_timeline(script: Script, clip_seconds: float | None, pose_names: set[str] | None = None) -> list[ScriptScene]:
    poses = pose_names or set()
    greeting = "greeting" if "greeting" in poses else None
    closing = "closing" if "closing" in poses else greeting
    claims = claim_ranges(script, clip_seconds)
    timeline = [_talk(INTRO if claims else INTRO_NO_CLIP, "intro", greeting)]
    for c in claims:
        timeline.append(ScriptScene(kind="claim", text=c.text, seconds=round(c.end - c.start, 2), cutaways=[c]))
    if claims and BRIDGE:
        timeline.append(_talk(BRIDGE, "bridge", None))
    shown = (claims[0].start + claims[0].end) / 2 if claims else None  # the picture on screen at the start of the reply
    for s in script.scenes:
        if s.cutaways:  # this scene answers a particular moment: show a picture from it
            shown = (s.cutaways[0].start + s.cutaways[0].end) / 2
        timeline.append(s.model_copy(deep=True, update={"audio": None, "frame_at": round(shown, 2) if shown is not None and s.kind == "talk" else None}))
    timeline.append(_talk(OUTRO, "outro", closing))
    return timeline


def format_timeline(scenes: list[ScriptScene]) -> str:
    """The video in order, with start times: what the viewer will see and hear."""
    lines, t = [], 0.0
    for s in scenes:
        stamp = f"[{int(t // 60):02d}:{int(t % 60):02d}]"
        if s.kind == "claim":
            c = s.cutaways[0]
            lines.append(f"{stamp} ORIGINAL CLIP {c.start:.1f}-{c.end:.1f}s (their audio): \"{s.text}\"")
        elif s.kind == "verse":
            lines.append(f"{stamp} VERSE  {s.reference}: {s.text}")
        else:
            label = (s.role or "reply").upper()
            pose = f"  (pose: {s.pose})" if s.pose else ""
            lines.append(f"{stamp} {label:<6} {s.text}{pose}")
        t += s.seconds
    lines.append(f"Total: about {int(t)}s")
    return "\n".join(lines)

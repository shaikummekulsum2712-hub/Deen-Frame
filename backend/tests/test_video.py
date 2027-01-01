# WHAT: Tests for the voice step (tts.py), the picture drawing (cards.py) and the video render
#       (render.py), including one real end-to-end run: saved script -> voice -> 1080x1920 MP4.
# WHY:  Rendering fails in quiet ways (wrong size, no sound, text running off the card, audio
#       and picture out of step). These tests check the finished file with ffprobe instead of
#       trusting that "ffmpeg exited without an error" means the video is right.
# HOW:  The mock voice makes silent audio of the estimated length, so no internet is needed;
#       FFmpeg and Pillow are real. edge-tts itself cannot be tested offline.

import json

import pytest
from PIL import Image

from app.config import settings
from engine.cards import H, W, caption_chunks, caption_png, ensure_assets, pick_pose, verse_card_png
from engine.errors import EngineError
from engine.framing import build_timeline, claim_ranges, format_timeline
from engine.media import probe
from engine.render import PAD_SECONDS
from engine.run import run_pipeline
from engine.schemas import Cutaway, Script, ScriptScene
from engine.tts import run_voice, spoken_text
from tests.test_engine_graph import make_clip
from tests.test_script import db  # noqa: F401  (fixture)

AR = "وَرَحْمَتِي وَسِعَتْ كُلَّ شَيْءٍ فَسَأَكْتُبُهَا لِلَّذِينَ يَتَّقُونَ"


def make_script() -> Script:
    scenes = [
        ScriptScene(kind="talk", text="Short answer first. You cannot force a heart to believe.", seconds=4,
                    cutaways=[Cutaway(start=0.2, end=1.2, text="x")]),
        ScriptScene(kind="verse", text="there shall be no compulsion in the religion", seconds=4, evidence_id="quran:2:256",
                    reference="Quran 2:256", arabic=AR, credit="Translation: Saheeh International",
                    full_text="[There shall be] no compulsion in the religion. The right course has become clear."),
        ScriptScene(kind="talk", text="That is the whole point.", seconds=2, verify=["check the history claim"]),
    ]
    return Script(mode="verdict_first", verdict="Faith cannot be forced.", scenes=scenes, total_seconds=10,
                  target_seconds=90, playbooks_used=[], used_general_playbook=True)


def test_caption_chunks_are_short_and_even():
    chunks = caption_chunks("Muslims don't need the Bible to believe that Muhammad is mentioned. The Quran already says it!")
    assert all(len(c.split()) <= 6 for c in chunks) and " ".join(chunks).count("Quran") == 1
    assert caption_chunks("") == []


def test_cards_have_the_right_size_and_long_verses_fit(tmp_path):
    cap = Image.open(caption_png("Think of it like a textbook.", tmp_path / "c.png"))
    assert cap.width == W and cap.height < 400
    long_en = "And We have revealed to you the Book in truth confirming that which preceded it. " * 12
    card = Image.open(verse_card_png("Quran 5:48", AR * 6, long_en, "credit", tmp_path / "v.png"))
    assert card.width == W and card.height <= 1400  # shrunk to fit, never taller than the screen allows


def test_placeholder_assets_are_made_once_and_not_overwritten(tmp_path):
    bg, poses, placeholders = ensure_assets(tmp_path / "assets")
    assert placeholders and Image.open(bg).size == (W, H) and set(poses) == {"neutral", "explaining"}
    assert Image.open(poses["neutral"]).mode == "RGBA"
    Image.new("RGB", (W, H), "red").save(bg)  # the user's own background
    Image.new("RGBA", (50, 80), "blue").save(tmp_path / "assets" / "characters" / "Thinking.PNG")  # and a new pose
    bg2, poses2, _ = ensure_assets(tmp_path / "assets")
    assert Image.open(bg2).getpixel((5, 5)) == (255, 0, 0) and "thinking" in poses2
    assert pick_pose(poses2, "thinking") == poses2["thinking"] and pick_pose(poses2, "nonsense") == poses2["neutral"]


def test_voice_uses_real_durations_and_reuses_unchanged_audio(tmp_path):
    scenes, info = run_voice(make_script().scenes, tmp_path / "voice", "mock")
    assert info["note"].startswith("3 new")
    for s in scenes:
        assert s.audio and abs(s.seconds - probe(s.audio).duration) < 0.05
    _, again = run_voice(make_script().scenes, tmp_path / "voice", "mock")
    assert again["note"].startswith("0 new")
    assert spoken_text("[There shall be]  no   compulsion") == "There shall be no compulsion"
    with pytest.raises(EngineError, match="Unknown TTS"):
        run_voice(make_script().scenes, tmp_path / "v2", "nope")


def test_edge_without_internet_fails_with_a_clear_message(tmp_path, monkeypatch):
    import engine.tts as tts

    monkeypatch.setattr(tts.time, "sleep", lambda s: None)
    monkeypatch.setattr(tts, "RETRIES", 2)

    class Broken:
        class Communicate:
            def __init__(self, *a, **k): pass
            async def save(self, path): raise ConnectionError("no network")

    monkeypatch.setitem(__import__("sys").modules, "edge_tts", Broken)
    with pytest.raises(EngineError, match="needs internet"):
        run_voice(make_script().scenes, tmp_path / "v", "edge")


def test_timeline_puts_the_claim_first_then_the_reply_then_the_closing():
    script = make_script()
    script.scenes[0].cutaways = [Cutaway(start=10, end=12, text="first claim"), Cutaway(start=12.5, end=14, text="second claim")]
    script.scenes[2].cutaways = [Cutaway(start=40, end=42, text="later claim")]
    timeline = build_timeline(script, 60, {"neutral", "greeting"})
    kinds = [(s.kind, s.role) for s in timeline]
    assert kinds[0] == ("talk", "intro") and timeline[0].pose == "greeting"
    assert [s.kind for s in timeline[1:3]] == ["claim", "claim"]  # the two close moments joined, the later one apart
    first = timeline[1].cutaways[0]
    assert first.start == 9.7 and first.end == 14.5 and "first claim" in timeline[1].text and "second claim" in timeline[1].text
    assert kinds[3] == ("talk", "bridge") and kinds[-1] == ("talk", "outro")
    assert [s.kind for s in timeline[4:-1]] == ["talk", "verse", "talk"]  # the script, untouched
    assert "Assalamu alaikum" in timeline[0].text and "Jazakallahu" in timeline[-1].text
    assert "ORIGINAL CLIP" in format_timeline(timeline)
    assert len(script.scenes) == 3 and script.scenes[0].role is None  # the script itself is not changed


def test_no_cutaways_means_no_claim_part():
    script = make_script()
    script.scenes[0].cutaways = []
    timeline = build_timeline(script, 60)
    assert [s.kind for s in timeline] == ["talk", "talk", "verse", "talk", "talk"]
    assert timeline[0].text == "Assalamu alaikum." and claim_ranges(script, 60) == []


def test_video_end_to_end(tmp_path, db):  # noqa: F811
    clip = make_clip(tmp_path / "sample.mp4")
    run_pipeline(clip, tmp_path / "runs", llm="mock")
    run_pipeline(clip, tmp_path / "runs", llm="mock", output_type="summary", resume=True)
    run_dir = tmp_path / "runs" / "sample"
    script = Script(**json.loads((run_dir / "script.json").read_text()))
    script.scenes = script.scenes[:2]  # keep the test quick
    script.scenes[0].cutaways = [Cutaway(start=0.2, end=1.4, text="what they said")]
    (run_dir / "script.json").write_text(script.model_dump_json())
    final = run_pipeline(clip, tmp_path / "runs", llm="mock", video=True, tts="mock", assets_dir=tmp_path / "assets")
    assert not final.get("error"), final.get("error")
    timeline = final["timeline"]
    assert [s["kind"] for s in timeline][:3] == ["talk", "claim", "talk"] and timeline[-1]["role"] == "outro"
    info = probe(final["video"])
    assert (info.width, info.height, info.has_audio) == (W, H, True) and abs(info.fps - 30) < 0.1
    expected = sum(s["seconds"] + (0 if s["kind"] == "claim" else PAD_SECONDS) for s in timeline)
    assert abs(info.duration - expected) < 0.8  # picture and sound follow the real lengths
    assert (run_dir / "description.txt").exists() and (run_dir / "timeline.txt").exists() and not (run_dir / "render_tmp").exists()
    steps = [t["step"] for t in final["trace"]]
    assert steps[-2:] == ["voice", "render"] and steps[0] == "ingest"
    assert json.loads((run_dir / "script.json").read_text())["scenes"][0].get("audio") is None  # script.json stays pure


def test_video_needs_a_saved_script(tmp_path):
    clip = make_clip(tmp_path / "sample.mp4")
    with pytest.raises(EngineError, match="No script"):
        run_pipeline(clip, tmp_path / "runs", video=True)


def test_reply_scenes_get_a_picture_from_the_clip_that_carries_forward():
    script = make_script()  # scene 0 has a cutaway at 0.2-1.2s; the verse and last scene have none
    script.scenes[2].cutaways = [Cutaway(start=10, end=14, text="later")]
    timeline = build_timeline(script, 60)
    replies = [s for s in timeline if s.role is None and s.kind != "claim"]
    assert [s.frame_at for s in replies] == [0.7, None, 12.0]  # verse scenes show the card, not a picture
    no_cut = make_script()
    no_cut.scenes[0].cutaways = []
    assert all(s.frame_at is None for s in build_timeline(no_cut, 60))


def test_check_assets_finds_the_usual_picture_problems(tmp_path):
    from engine.check_assets import check

    assert any("TIP" in line for line in check(tmp_path))  # empty folder
    ensure_assets(tmp_path)  # placeholders
    lines = " | ".join(check(tmp_path))
    assert "placeholder" in lines
    (tmp_path / "characters" / "neutral.png").unlink()
    (tmp_path / "characters" / "explaining.png").unlink()
    Image.new("RGB", (400, 600), "white").save(tmp_path / "characters" / "My Pose.png")  # no alpha, small, spaces
    Image.new("RGB", (800, 800), "white").save(tmp_path / "background.png")
    lines = " | ".join(check(tmp_path))
    for expected in ("no transparent background", "avoid spaces", "only 600px tall", "not 9:16", "no neutral.png"):
        assert expected in lines

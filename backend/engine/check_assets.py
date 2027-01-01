# WHAT: A small command that looks at YOUR pictures (background and character poses) and tells you
#       what is fine and what will look wrong in the video, before you wait for a render.
# WHY:  Most "my video looks strange" problems come from the pictures: a pose that is not
#       transparent shows a box, a small picture looks blurry, a leftover placeholder gets chosen
#       by the script writer. This finds them in one second.
# HOW:  python -m engine.check_assets            (looks in ../storage/assets)
#       python -m engine.check_assets --assets D:\art
#       It only reads files. It never creates or changes anything.

import argparse
from pathlib import Path

from PIL import Image

from engine.cards import CHARCOAL, H, W, list_poses

SPECIAL = {"neutral": "the fallback for every scene", "greeting": "the intro", "closing": "the sign-off",
           "listening": "while their clip plays"}


def check(assets_dir: Path) -> list[str]:
    """Return plain-language lines: 'OK ...', 'WARN ...' or 'TIP ...'."""
    out = []
    bg = assets_dir / "background.png"
    if not bg.exists():
        out.append(f"TIP  no background.png in {assets_dir}: a placeholder is drawn on the first run")
    else:
        img = Image.open(bg).convert("RGB")
        ratio = img.width / img.height
        if img.getpixel((5, 5)) == tuple(int(CHARCOAL[i:i + 2], 16) for i in (1, 3, 5)) and img.size == (W, H):
            out.append("WARN background.png looks like the drawn placeholder: replace it with your own picture")
        elif abs(ratio - W / H) > 0.02:
            out.append(f"WARN background.png is {img.width}x{img.height} (not 9:16): it will be cropped to fill the screen")
        elif img.width < W:
            out.append(f"WARN background.png is only {img.width}x{img.height}: it will be enlarged and look soft (use {W}x{H})")
        else:
            out.append(f"OK   background.png {img.width}x{img.height}")
    poses = list_poses(assets_dir)
    if not poses:
        out.append("TIP  no poses in characters/: placeholder poses are drawn on the first run")
    for name, path in poses.items():
        img = Image.open(path)
        notes = []
        if " " in name:
            notes.append("avoid spaces in the file name (ChatGPT must copy it exactly)")
        if img.size == (700, 1000) and name in ("neutral", "explaining"):
            notes.append("this looks like the drawn placeholder: delete it or replace it with your picture")
        if img.mode != "RGBA" or img.getchannel("A").getextrema()[0] == 255:
            notes.append("no transparent background: it will show as a rectangle")
        if img.height < 800:
            notes.append(f"only {img.height}px tall: it is shown 1000px tall, so it will look soft")
        if img.width * 1000 / img.height > W:
            notes.append("very wide: it will be wider than the screen")
        role = f" ({SPECIAL[name]})" if name in SPECIAL else ""
        out.append(f"{'WARN' if notes else 'OK  '} pose '{name}'{role} {img.width}x{img.height}" + (": " + "; ".join(notes) if notes else ""))
    if poses and "neutral" not in poses:
        out.append(f"TIP  no neutral.png: the first pose ('{next(iter(poses))}') is the fallback")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check your background and character pictures.")
    parser.add_argument("--assets", type=Path, default=Path("../storage/assets"))
    for line in check(parser.parse_args().assets):
        print(line)

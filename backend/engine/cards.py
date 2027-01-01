# WHAT: Draws every piece of TEXT and ART for the video as PNG pictures with Pillow: captions,
#       the Arabic verse card, the "ORIGINAL CLIP" tag, and placeholder background / character.
# WHY:  FFmpeg's own text drawing needs special builds to shape Arabic letters correctly.
#       Drawing the text ourselves is reliable on every computer, and the same code gives the
#       neo-brutalist look (thick ink borders, hard shadows, lime / coral / periwinkle colours).
#       Placeholders mean the whole video works before you have your own PNGs.
# HOW:  find_font() picks one font that has both Latin and Arabic letters (Arial, Segoe UI or
#       DejaVu; or set FONT_PATH in .env). Arabic is reshaped (letters joined) and put in
#       right-to-left order before drawing. Text is wrapped by measuring real pixel widths.
#       To use your own art, put background.png (9:16, 1080x1920) and character.png
#       (transparent) in storage/assets/ - they replace the placeholders.

import re
from pathlib import Path

import arabic_reshaper
from bidi.algorithm import get_display
from PIL import Image, ImageDraw, ImageFilter, ImageFont, features

from app.config import settings
from engine.errors import EngineError

W, H = 1080, 1920
INK, PAPER, LIME, CORAL, PERI, CHARCOAL = "#20251F", "#F1EEE6", "#D3ED55", "#FF8D7A", "#A8BFFA", "#222622"
FONTS = [
    "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arial.ttf",
    "/Library/Fonts/Arial Unicode.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
]
_arabic = arabic_reshaper.ArabicReshaper(configuration={"delete_harakat": False})  # keep the vowel marks of the Quran text


def find_font() -> str:
    for candidate in ([settings.font_path] if settings.font_path else []) + FONTS:
        if candidate and Path(candidate).exists():
            return candidate
    raise EngineError("No font with Arabic letters was found. Set FONT_PATH in backend/.env to a .ttf file (for example C:/Windows/Fonts/arial.ttf).")


def font(size: int) -> ImageFont.FreeTypeFont:
    # without raqm we shape Arabic ourselves, so Pillow must not try to reorder it a second time
    engine = ImageFont.Layout.RAQM if HAS_RAQM else ImageFont.Layout.BASIC
    return ImageFont.truetype(find_font(), size, layout_engine=engine)


HAS_RAQM = features.check("raqm")  # Pillow's own engine that joins Arabic letters and orders them right-to-left


def layout(text: str, arabic: bool) -> tuple[str, dict]:
    """(text to draw, extra drawing options). With raqm Pillow does the Arabic itself; without it we do it."""
    if not arabic:
        return text, {}
    if HAS_RAQM:
        return text, {"direction": "rtl", "language": "ar"}
    return get_display(_arabic.reshape(text)), {}


def wrap(draw, text: str, fnt, max_width: int, arabic: bool = False) -> list[str]:
    """Break text into lines no wider than max_width pixels (measured after Arabic shaping)."""
    lines, current = [], ""
    for word in text.split():
        trial = f"{current} {word}".strip()
        shown, kw = layout(trial, arabic)
        if current and draw.textlength(shown, font=fnt, **kw) > max_width:
            lines.append(current)
            current = word
        else:
            current = trial
    if current:
        lines.append(current)
    return lines


def _box(draw, xy, fill, radius=28, border=8, shadow=14):
    """The neo-brutalist box: a hard offset shadow, then the filled box with a thick ink border."""
    x0, y0, x1, y1 = xy
    draw.rounded_rectangle((x0 + shadow, y0 + shadow, x1 + shadow, y1 + shadow), radius, fill=INK)
    draw.rounded_rectangle(xy, radius, fill=fill, outline=INK, width=border)


def caption_chunks(text: str, max_words: int = 6) -> list[str]:
    """Split spoken text into short caption pieces, preferring to break after punctuation."""
    pieces = []
    for sentence in re.findall(r"[^.!?;:]+[.!?;:]*", text):
        words = sentence.split()
        if not words:
            continue
        parts = max(1, -(-len(words) // max_words))  # ceil
        size = -(-len(words) // parts)  # even pieces, not 6 + 1
        pieces += [" ".join(words[i:i + size]) for i in range(0, len(words), size)]
    return pieces


def caption_png(text: str, path: Path) -> Path:
    fnt = font(60)
    probe = ImageDraw.Draw(Image.new("RGBA", (W, 10)))
    lines = wrap(probe, text, fnt, 820)
    line_h = 78
    box_h = line_h * len(lines) + 60
    img = Image.new("RGBA", (W, box_h + 40), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((60, 10, W - 60, 10 + box_h), 30, fill=(20, 24, 20, 190))  # plain dark panel, white text
    for i, line in enumerate(lines):
        d.text((W // 2, 10 + 30 + i * line_h + line_h // 2), line, font=fnt, fill="white", anchor="mm")
    img.save(path)
    return path


def tag_png(text: str, path: Path, fill: str = "#FF8D7A") -> Path:
    """A small label pill, e.g. ORIGINAL CLIP."""
    fnt = font(36)
    width = int(ImageDraw.Draw(Image.new("RGBA", (10, 10))).textlength(text, font=fnt)) + 48
    img = Image.new("RGBA", (width, 76), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, width - 1, 75), 36, fill=fill)
    d.text((width // 2, 38), text, font=fnt, fill=INK, anchor="mm")
    img.save(path)
    return path


def verse_card_png(reference: str, arabic: str, english: str, credit: str, path: Path) -> Path:
    """Arabic on top, English below, the reference in a tag, the credit at the bottom. Text shrinks to fit."""
    inner, max_h = 800, 1230
    probe = ImageDraw.Draw(Image.new("RGBA", (W, 10)))
    ar_size, en_size = 74, 46
    while True:
        ar_f, en_f = font(ar_size), font(en_size)
        ar_lines = wrap(probe, arabic, ar_f, inner, arabic=True)
        en_lines = wrap(probe, english, en_f, inner)
        ar_h, en_h = int(ar_size * 1.65), int(en_size * 1.35)
        total = 120 + len(ar_lines) * ar_h + 50 + len(en_lines) * en_h + 120
        if total <= max_h or (ar_size <= 30 and en_size <= 26):
            break
        ar_size, en_size = max(30, ar_size - 3), max(26, en_size - 2)
    if total > max_h:  # still too long: cut the English with an ellipsis rather than overflow the card
        keep = max(1, (max_h - 120 - len(ar_lines) * ar_h - 50 - 120) // en_h)
        en_lines = en_lines[:keep]
        en_lines[-1] = en_lines[-1].rstrip(" ,.;") + " ..."
        total = 120 + len(ar_lines) * ar_h + 50 + len(en_lines) * en_h + 120
    img = Image.new("RGBA", (W, total + 60), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((60, 30, W - 60, 30 + total), 36, fill=(20, 24, 20, 225))  # plain dark panel, light text
    d.text((W // 2, 30 + 62), reference, font=font(44), fill="#D3ED55", anchor="mm")
    y = 30 + 120
    for line in ar_lines:
        shown, kw = layout(line, True)
        d.text((W // 2, y + ar_h // 2), shown, font=ar_f, fill="white", anchor="mm", **kw)
        y += ar_h
    y += 25
    d.line((200, y, W - 200, y), fill="#8A918A", width=3)
    y += 25
    for line in en_lines:
        d.text((W // 2, y + en_h // 2), line, font=en_f, fill="#EDEBE4", anchor="mm")
        y += en_h
    d.text((W // 2, 30 + total - 38), credit, font=font(26), fill="#9AA29A", anchor="mm")
    img.save(path)
    return path


CLIP_H = 864  # the original clip's area at the top: 45% of the frame


def clip_area_png(frame: Path, out: Path) -> Path:
    """A still picture from the original clip, fitted into the top area; a blurred copy fills the sides."""
    src = Image.open(frame).convert("RGB")
    cover = max(W / src.width, CLIP_H / src.height)
    back = src.resize((int(src.width * cover) + 1, int(src.height * cover) + 1))
    left, top = (back.width - W) // 2, (back.height - CLIP_H) // 2
    back = back.crop((left, top, left + W, top + CLIP_H)).filter(ImageFilter.GaussianBlur(25))
    fit = min(W / src.width, CLIP_H / src.height)
    front = src.resize((int(src.width * fit), int(src.height * fit)))
    back.paste(front, ((W - front.width) // 2, (CLIP_H - front.height) // 2))
    back.save(out)
    return out


DEFAULT_POSE = "neutral"


def list_poses(assets_dir: Path) -> dict[str, Path]:
    """Pose name -> picture. Every PNG in assets/characters is a pose; the file name is the pose name."""
    folder = Path(assets_dir) / "characters"
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() == ".png") if folder.exists() else []
    poses = {p.stem.lower(): p for p in files}
    old = Path(assets_dir) / "character.png"  # the single-picture layout of the first version
    if not poses and old.exists():
        poses = {DEFAULT_POSE: old}
    return poses


def _draw_placeholder(path: Path, arm: str | None, mouth: str):
    img = Image.new("RGBA", (700, 1000), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    if arm == "up":
        d.rounded_rectangle((520, 250, 640, 560), 55, fill=LIME, outline=INK, width=10)
    d.rounded_rectangle((110, 380, 590, 990), 120, fill=LIME, outline=INK, width=10)  # body
    d.ellipse((190, 40, 510, 360), fill=PAPER, outline=INK, width=10)  # head
    for x in (280, 420):
        d.ellipse((x - 16, 175, x + 16, 207), fill=INK)  # eyes
    if mouth == "smile":
        d.arc((290, 215, 410, 300), 20, 160, fill=INK, width=8)
    else:
        d.ellipse((330, 240, 370, 280), fill=INK)  # open mouth: talking
    img.save(path)


def ensure_assets(assets_dir: Path) -> tuple[Path, dict[str, Path], bool]:
    """Return (background, poses, using_placeholders). Missing art is drawn as simple placeholders.
    Your own art: storage/assets/background.png and storage/assets/characters/<pose name>.png."""
    assets_dir = Path(assets_dir)
    assets_dir.mkdir(parents=True, exist_ok=True)
    bg = assets_dir / "background.png"
    placeholders = False
    if not bg.exists():
        placeholders = True
        img = Image.new("RGB", (W, H), CHARCOAL)
        d = ImageDraw.Draw(img)
        d.ellipse((-300, 1050, 700, 2050), fill=PERI, outline=INK, width=10)
        d.ellipse((520, 80, 1280, 840), fill=CORAL, outline=INK, width=10)
        d.rectangle((0, 1700, W, H), fill=LIME)
        d.line((0, 1700, W, 1700), fill=INK, width=10)
        img.save(bg)
    poses = list_poses(assets_dir)
    if not poses:
        placeholders = True
        (assets_dir / "characters").mkdir(exist_ok=True)
        _draw_placeholder(assets_dir / "characters" / "neutral.png", None, "smile")
        _draw_placeholder(assets_dir / "characters" / "explaining.png", "up", "open")
        poses = list_poses(assets_dir)
    return bg, poses, placeholders


def pick_pose(poses: dict[str, Path], wanted: str | None, *fallbacks: str) -> Path:
    """The picture for a pose name; an unknown or empty name falls back to the first name that exists."""
    for name in (wanted, *fallbacks, DEFAULT_POSE):
        if name and name.lower() in poses:
            return poses[name.lower()]
    return next(iter(poses.values()))

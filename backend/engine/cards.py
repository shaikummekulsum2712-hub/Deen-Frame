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
from PIL import Image, ImageDraw, ImageFont, features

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
    _box(d, (60, 10, W - 74, 10 + box_h), PAPER, radius=24, border=7, shadow=12)
    for i, line in enumerate(lines):
        d.text((W // 2 - 7, 10 + 30 + i * line_h + line_h // 2), line, font=fnt, fill=INK, anchor="mm")
    img.save(path)
    return path


def tag_png(text: str, path: Path, fill: str = LIME) -> Path:
    fnt = font(38)
    width = int(ImageDraw.Draw(Image.new("RGBA", (10, 10))).textlength(text, font=fnt)) + 56
    img = Image.new("RGBA", (width + 24, 100), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    _box(d, (4, 4, 4 + width, 78), fill, radius=18, border=6, shadow=9)
    d.text((4 + width // 2, 41), text, font=fnt, fill=INK, anchor="mm")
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
    _box(d, (60, 30, W - 76, 30 + total), PAPER, radius=34, border=9, shadow=16)
    y = 30 + 120
    for line in ar_lines:
        shown, kw = layout(line, True)
        d.text((W // 2 - 8, y + ar_h // 2), shown, font=ar_f, fill=INK, anchor="mm", **kw)
        y += ar_h
    y += 25
    d.line((200, y, W - 216, y), fill=INK, width=5)
    y += 25
    for line in en_lines:
        d.text((W // 2 - 8, y + en_h // 2), line, font=en_f, fill=INK, anchor="mm")
        y += en_h
    d.text((W // 2 - 8, 30 + total - 38), credit, font=font(26), fill="#555B54", anchor="mm")
    ref = font(42)
    rw = int(d.textlength(reference, font=ref)) + 60
    _box(d, (W // 2 - 8 - rw // 2, 4, W // 2 - 8 + rw // 2, 82), LIME, radius=20, border=7, shadow=10)
    d.text((W // 2 - 8, 43), reference, font=ref, fill=INK, anchor="mm")
    img.save(path)
    return path


def ensure_assets(assets_dir: Path) -> tuple[Path, Path, bool]:
    """Return (background, character, using_placeholders). Missing files are drawn as simple placeholders."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    bg, ch = assets_dir / "background.png", assets_dir / "character.png"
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
    if not ch.exists():
        placeholders = True
        img = Image.new("RGBA", (700, 1000), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle((110, 380, 590, 990), 120, fill=LIME, outline=INK, width=10)  # body
        d.ellipse((190, 40, 510, 360), fill=PAPER, outline=INK, width=10)  # head
        for x in (280, 420):
            d.ellipse((x - 16, 175, x + 16, 207), fill=INK)  # eyes
        d.arc((290, 215, 410, 300), 20, 160, fill=INK, width=8)  # smile
        img.save(ch)
    return bg, ch, placeholders

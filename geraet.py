"""Tasten, Schalter, Lampen und Schrauben für den Retro-Stil, zusammengesetzt aus geraet.png."""
import os
from functools import lru_cache

from PIL import Image, ImageChops, ImageDraw, ImageFilter

import sprache

LOOKS = {
    "geraet": ("Gerät", "#25252a", "#303137", "#ece9e4", "#96959c", "#ffb891", "#0d0d10", True),
    "silber": ("Silber", "#c6c7cb", "#e4e4e7", "#1d1d21", "#5d5e66", "#ff8a4c", "#121215", False),
    "creme": ("Creme", "#d9cdb2", "#f0e7d2", "#2c2519", "#6f6550", "#ff7a4a", "#17130e", False),
    "nussbaum": ("Nuss", "#5a3620", "#2c211b", "#f5e6d2", "#c2a081", "#ffb454", "#110b08", True),
    "nacht": ("Nacht", "#202b45", "#2b3858", "#e6ecf8", "#92a0bd", "#7cc7ff", "#0a0e18", True),
    "funk": ("Funk", "#323d30", "#414e3d", "#e9efe0", "#9fab95", "#a4f58a", "#0b100a", True),
}
PARTS = {
    "taste": (626, 588, 240, 180),
    "taste_an": (2, 792, 240, 180),
    "mulde": (2, 304, 400, 280),
    "tiefe": (462, 792, 96, 96),
    "karte": (306, 0, 440, 300),
    "schein": (246, 792, 128, 128),
    "lampe": (966, 792, 56, 56),
    "linse": (658, 792, 64, 64),
    "schraube": (726, 792, 56, 56),
}


def look(name):
    keys = ("name", "plate", "key", "text", "muted", "accent", "well", "dark")
    return dict(zip(keys, LOOKS.get(name, LOOKS["geraet"])))


def rgb(color):
    return tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))


def mix(a, b, p):
    return "#%02x%02x%02x" % tuple(round(x + (y - x) * p) for x, y in zip(rgb(a), rgb(b)))


@lru_cache(None)
def _sheet():
    return Image.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "geraet.png")).convert("RGBA")


@lru_cache(None)
def _part(name):
    x, y, w, h = PARTS[name]
    return _sheet().crop((x, y, x + w, y + h))


def tinted(img, color, power=1.0):
    up = min(power / 0.8, 255 / max(1, *rgb(color)))
    r, g, b = (round(c * up) for c in rgb(color))
    flat = Image.new("RGBA", img.size, (r, g, b, 255))
    return ImageChops.multiply(img, flat)


@lru_cache(256)
def nine(name, w, h, corner, color=None, power=1.0, hollow=False):
    src = _part(name)
    sw, sh = src.size
    W, H, c = w * 2, h * 2, corner * 2
    d = min(c, W // 2, H // 2)
    out = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    xs, ys = [(0, c, 0, d), (c, sw - c, d, W - d), (sw - c, sw, W - d, W)], [(0, c, 0, d), (c, sh - c, d, H - d), (sh - c, sh, H - d, H)]
    for i, (x0, x1, a0, a1) in enumerate(xs):
        for j, (y0, y1, b0, b1) in enumerate(ys):
            if a1 > a0 and b1 > b0 and not (hollow and i == j == 1):
                out.paste(src.crop((x0, y0, x1, y1)).resize((a1 - a0, b1 - b0), Image.Resampling.BILINEAR), (a0, b0))
    if color:
        out = tinted(out, color, power)
    return out.resize((w, h), Image.Resampling.BOX)


@lru_cache(256)
def key(w, h, color, margin=5, down=False, glow=None, power=1.0):
    """Taste mit Schatten. Die Fläche liegt um margin eingerückt, das Bild ist w + 2 * margin breit."""
    face = nine("taste_an" if down else "taste", w + 24, h + 24, 26, color, power * (0.88 if down else 1.0))
    cut = 12 - margin
    out = face.crop((cut, cut, w + 24 - cut, h + 24 - cut))
    if glow:
        r = int(min(w, 130) * 0.8)
        shine = _part("schein").resize((2 * r, 2 * r), Image.Resampling.BILINEAR).getchannel("A").point(lambda v: int(v * 0.42))
        mask = Image.new("L", (w, h), 0)
        mask.paste(shine, (w // 2 - r, h // 2 - r))
        edge = Image.new("L", (w * 4, h * 4), 0)
        ImageDraw.Draw(edge).rounded_rectangle([12, 12, w * 4 - 13, h * 4 - 13], radius=24, fill=255)
        mask = ImageChops.multiply(mask, edge.resize((w, h), Image.Resampling.BOX).filter(ImageFilter.GaussianBlur(2)))
        out = out.copy()
        out.paste(Image.new("RGB", (w, h), glow), (margin, margin), mask)
    return out


@lru_cache(64)
def well(w, h, color, margin=5, dark=True):
    """Vertiefung mit Metallrand, gleiche Einrückung wie bei key."""
    out = Image.new("RGBA", (w + 22, h + 22), (0, 0, 0, 0))
    out.alpha_composite(nine("mulde", w + 22, h + 22, 24, hollow=True))
    big = Image.new("RGBA", (w * 4, h * 4), rgb(color) + (0,))
    ImageDraw.Draw(big).rounded_rectangle([4, 4, w * 4 - 5, h * 4 - 5], radius=28, fill=rgb(color) + (255,))
    out.alpha_composite(big.resize((w, h), Image.Resampling.BOX), (11, 11))
    cut = 11 - margin
    return out.crop((cut, cut, w + 22 - cut, h + 22 - cut))


@lru_cache(64)
def switch(w, h, pos, look_name, margin=4, hover=False):
    """Schiebeschalter, pos von 0 (aus) bis 1 (an)."""
    l = look(look_name)
    out = well(w, h, mix(l["well"], l["accent"], 0.6 * pos), margin).copy()
    kw, kh = (w - 6) // 2, h - 6
    x = margin + 3 + round((w - 6 - kw) * pos)
    grey = "#c8c8cc" if hover else "#9c9ca2"
    out.alpha_composite(key(kw, kh, grey, 3), (x - 3, margin))
    d = ImageDraw.Draw(out)
    for i in (-3, 0, 3):
        d.line([(x + kw // 2 + i, margin + 6), (x + kw // 2 + i, margin + h - 7)], fill=(70, 70, 76, 255))
    return out


@lru_cache(64)
def lamp(size, color, power=1.0):
    """Eingelassene Leuchte, power 0 ist aus."""
    ring = _part("lampe").resize((size, size), Image.Resampling.LANCZOS)
    out = ring.copy()
    if power > 0:
        r = round(size * 0.46)
        lens = tinted(_part("linse"), color, 0.95).resize((r, r), Image.Resampling.LANCZOS)
        lens.putalpha(lens.getchannel("A").point(lambda v: int(v * power)))
        out.alpha_composite(lens, ((size - r) // 2, (size - r) // 2))
    return out


@lru_cache(8)
def screw(size=20):
    return _part("schraube").resize((size, size), Image.Resampling.LANCZOS)


def spaced(text):
    return "\u200a".join(sprache.upper(text))

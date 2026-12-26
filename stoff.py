"""Tasten, Schalter und Vertiefungen der Kecks Programme: Metall mit Silberkante in den Farben des Themes."""
from functools import lru_cache

from PIL import Image, ImageChops, ImageDraw, ImageFilter

import themen

SS = 4


def rgb(color):
    return tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))


def mix(a, b, p):
    return "#%02x%02x%02x" % tuple(round(x + (y - x) * p) for x, y in zip(rgb(a), rgb(b)))


def look(name):
    keys = ("name", "plate", "key", "text", "muted", "accent", "well", "dark")
    return dict(zip(keys, themen.THEMES.get(name, themen.THEMES["dunkel"])))


def bright(color):
    r, g, b = rgb(color)
    return (0.3 * r + 0.59 * g + 0.11 * b) / 255


def ink(color):
    return "#1e130c" if bright(color) > 0.51 else "#ffffff"


def deep(plate, key):
    return key if bright(plate) > 0.6 else mix(plate, "#000000", 0.4)


def edge(color):
    return mix(color, "#000000", 0.2) if bright(color) > 0.6 else mix(color, "#ffffff", 0.24)


def _ramp(w, h, *colors):
    strip = Image.new("RGB", (1, len(colors)))
    for i, color in enumerate(colors):
        strip.putpixel((0, i), rgb(color))
    span = len(colors) - 1
    return strip.transform((1, h), Image.Transform.AFFINE, (1, 0, 0, 0, span / h, 0.5), Image.Resampling.BILINEAR).resize((w, h)).convert("RGBA")


@lru_cache(256)
def _shape(w, h, radius, grow=0.0, blur=0.0, pad=0):
    img = Image.new("L", ((w + 2 * pad) * SS, (h + 2 * pad) * SS), 0)
    a = (pad - grow) * SS
    ImageDraw.Draw(img).rounded_rectangle([a, a, (w + pad + grow) * SS - 1, (h + pad + grow) * SS - 1], radius=(radius + grow) * SS, fill=255)
    img = img.resize((w + 2 * pad, h + 2 * pad), Image.Resampling.BOX)
    return img.filter(ImageFilter.GaussianBlur(blur)) if blur else img


def _dim(mask, power):
    return mask.point(lambda v: int(v * power))


@lru_cache(256)
def key(w, h, color, margin=5, down=False, glow=None, power=1.0, radius=7):
    """Taste mit Schatten und Silberkante. Die Fläche liegt um margin eingerückt, das Bild ist w + 2 * margin breit."""
    light = bright(color) > 0.6
    out = Image.new("RGBA", (w + 2 * margin, h + 2 * margin), (0, 0, 0, 0))
    shadow = Image.new("RGBA", out.size, (0, 0, 0, 255))
    shadow.putalpha(ImageChops.offset(_dim(_shape(w, h, radius, 0.5, 1.6, margin), 0.24 if light else 0.5), 0, 1))
    out.alpha_composite(shadow)
    if glow:
        shine = Image.new("RGBA", out.size, rgb(glow) + (255,))
        shine.putalpha(_dim(_shape(w, h, radius, 1.5, 1.8, margin), 0.55))
        out.alpha_composite(shine)
    if light:
        face, rim = (mix(color, "#ffffff", 0.8), mix(color, "#000000", 0.06)), (mix(color, "#000000", 0.13), mix(color, "#000000", 0.26))
        if max(rgb(color)) - min(rgb(color)) > 24:
            face = (mix(color, "#ffffff", 0.1), mix(color, "#000000", 0.16))
    else:
        face, rim = (mix(color, "#ffffff", 0.13), mix(color, "#000000", 0.16)), (mix(color, "#ffffff", 0.46), mix(color, "#ffffff", 0.12), mix(color, "#ffffff", 0.26))
    if down:
        face = face[::-1]
    plate = _ramp(w, h, *((glow, glow) if glow else rim))
    plate.putalpha(_shape(w, h, radius))
    out.alpha_composite(plate, (margin, margin))
    b = 2 if glow else 1
    plate = _ramp(w - 2 * b, h - 2 * b, *face)
    plate.putalpha(_shape(w - 2 * b, h - 2 * b, radius - b))
    out.alpha_composite(plate, (margin + b, margin + b))
    return out


def chip(w, h, color, accent, glow=None):
    """Theme-Taste in den Farben des Themes mit Akzentpunkt rechts."""
    out = key(w, h, color, glow=glow).copy()
    dot = Image.new("RGBA", (9, 9), rgb(accent) + (255,))
    dot.putalpha(_shape(9, 9, 4.5))
    out.alpha_composite(dot, (w - 12, 5 + (h - 9) // 2))
    return out


@lru_cache(64)
def well(w, h, color, margin=5, radius=8):
    """Vertiefung mit Lichtkante unten, gleiche Einrückung wie bei key."""
    light = bright(color) > 0.6
    out = Image.new("RGBA", (w + 2 * margin, h + 2 * margin), (0, 0, 0, 0))
    rim = _ramp(w + 2, h + 2, *((mix(color, "#000000", 0.24), mix(color, "#000000", 0.1)) if light else (mix(color, "#000000", 0.6), mix(color, "#ffffff", 0.24))))
    rim.putalpha(_shape(w + 2, h + 2, radius + 1))
    out.alpha_composite(rim, (margin - 1, margin - 1))
    face = Image.new("RGBA", (w, h), rgb(color) + (255,))
    face.putalpha(_shape(w, h, radius))
    out.alpha_composite(face, (margin, margin))
    return out


@lru_cache(64)
def switch(w, h, pos, theme, margin=4, hover=False):
    """Kippschalter, pos von 0 (aus) bis 1 (an)."""
    l = look(theme) if isinstance(theme, str) else dict(zip(("plate", "accent"), theme))
    groove = mix(l["plate"], "#000000", 0.2 if bright(l["plate"]) > 0.6 else 0.55)
    out = well(w, h, mix(groove, l["accent"], pos), margin, h // 2).copy()
    size = h - 4
    grey = "#e4e4e8" if hover or bright(l["plate"]) > 0.6 else "#a4a4ac"
    out.alpha_composite(key(size, size, grey, 3, radius=size // 2), (margin - 1 + round((w - 4 - size) * pos), margin - 1))
    return out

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
def key(w, h, color, margin=5, down=False, radius=7):
    light = bright(color) > 0.6
    out = Image.new("RGBA", (w + 2 * margin, h + 2 * margin), (0, 0, 0, 0))
    shadow = Image.new("RGBA", out.size, (0, 0, 0, 255))
    shadow.putalpha(ImageChops.offset(_dim(_shape(w, h, radius, 0.5, 1.6, margin), 0.24 if light else 0.5), 0, 1))
    out.alpha_composite(shadow)
    if light:
        face, rim = (mix(color, "#ffffff", 0.8), mix(color, "#000000", 0.06)), (mix(color, "#000000", 0.13), mix(color, "#000000", 0.26))
        if max(rgb(color)) - min(rgb(color)) > 24:
            face = (mix(color, "#ffffff", 0.1), mix(color, "#000000", 0.16))
    else:
        face, rim = (mix(color, "#ffffff", 0.13), mix(color, "#000000", 0.16)), (mix(color, "#ffffff", 0.46), mix(color, "#ffffff", 0.12), mix(color, "#ffffff", 0.26))
    if down:
        face = (mix(color, "#000000", 0.16 if light else 0.62), mix(color, "#000000", 0.05 if light else 0.32))
        rim = (mix(color, "#000000", 0.34 if light else 0.75), mix(color, "#000000", 0.1) if light else mix(color, "#ffffff", 0.2))
    plate = _ramp(w, h, *rim)
    plate.putalpha(_shape(w, h, radius))
    out.alpha_composite(plate, (margin, margin))
    b = 1
    plate = _ramp(w - 2 * b, h - 2 * b, *face)
    plate.putalpha(_shape(w - 2 * b, h - 2 * b, radius - b))
    out.alpha_composite(plate, (margin + b, margin + b))
    return out


def chip(w, h, color, accent, on=False):
    out = key(w, h, color, down=on).copy()
    dot = Image.new("RGBA", (9, 9), rgb(accent) + (255,))
    dot.putalpha(_shape(9, 9, 2))
    out.alpha_composite(dot, (w - 12, 5 + (h - 9) // 2))
    if on:
        tick = Image.new("RGBA", (12 * SS, 12 * SS), rgb(accent) + (0,))
        ImageDraw.Draw(tick).line([(2 * SS, 6 * SS), (5 * SS, 9 * SS), (10 * SS, 3 * SS)], fill=rgb(accent) + (255,), width=2 * SS, joint="curve")
        out.alpha_composite(tick.resize((12, 12), Image.Resampling.BOX), (w - 30, 5 + (h - 12) // 2))
    return out


@lru_cache(64)
def well(w, h, color, margin=5, radius=8):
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
    l = look(theme) if isinstance(theme, str) else dict(zip(("plate", "accent"), theme))
    light = bright(l["plate"]) > 0.6
    groove = mix(l["plate"], "#000000", 0.2 if light else 0.55)
    out = well(w, h, groove, margin, 5).copy()
    cap, mid = w // 2 - 1, margin + h // 2
    draw = ImageDraw.Draw(out)
    draw.rectangle([margin + 8, mid - 5, margin + 11, mid + 4], fill=rgb(mix(groove, l["accent"], pos)) + (255,))
    draw.rectangle([margin + w - 11, mid - 5, margin + w - 9, mid + 4], fill=rgb(mix(groove, "#000000" if light else "#ffffff", 0.18)) + (255,))
    x = margin - 1 + round((w - 4 - cap) * pos)
    out.alpha_composite(key(cap, h - 4, "#e4e4e8" if hover or light else "#b4b4ba", 3, radius=3), (x, margin - 1))
    ImageDraw.Draw(out).rectangle([x + 2 + cap // 2, mid - 4, x + 3 + cap // 2, mid + 3], fill=(91, 92, 97, 255))
    return out

"""Rounded ASEbind icons and logo card from the source logo image.

Usage: python docs/assets/make_icons.py SOURCE_LOGO.jpg
Writes asebind_icon_round_{512,256}.png, asebind_icon_rounded_square_{512,256}.png and asebind_logo_rounded.png.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

OUT = Path(__file__).parent
BG_IN, BG_OUT, RING = (255, 255, 255), (236, 234, 227), (205, 203, 196)
S = 2048  # supersampled canvas


def clean(path: str) -> Image.Image:
    a = np.asarray(Image.open(path).convert("RGB")).astype(float)
    a[a.min(axis=2) > 225] = 255  # JPEG background -> pure white
    return Image.fromarray(a.astype(np.uint8))


def transparent_white(im: Image.Image) -> Image.Image:
    arr = np.asarray(im.convert("RGBA")).copy()
    arr[arr[..., :3].min(axis=2) > 245, 3] = 0
    return Image.fromarray(arr)


def radial(size: tuple[int, int]) -> Image.Image:
    w, h = size
    y, x = np.mgrid[0:h, 0:w]
    r = np.clip(np.hypot((x - w / 2) / (w / 2), (y - h / 2) / (h / 2)) / 1.25, 0, 1)[..., None]
    rgb = np.array(BG_IN) * (1 - r) + np.array(BG_OUT) * r
    return Image.fromarray(np.dstack([rgb, np.full((h, w, 1), 255)]).astype(np.uint8), "RGBA")


def shape(draw: ImageDraw.ImageDraw, kind: str, box: tuple, **kw) -> None:
    if kind == "circle":
        draw.ellipse(box, **kw)
    else:
        draw.rounded_rectangle(box, radius=int((box[2] - box[0]) * 0.23), **kw)


def icon(graphic: Image.Image, kind: str) -> Image.Image:
    c = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    box = (12, 12, S - 12, S - 12)
    m = Image.new("L", (S, S), 0)
    shape(ImageDraw.Draw(m), kind, box, fill=255)
    c.paste(radial((S, S)), (0, 0), m)
    ring = Image.new("L", (S, S), 0)
    shape(ImageDraw.Draw(ring), kind, box, outline=255, width=26)
    c.paste(Image.new("RGBA", (S, S), (*RING, 255)), (0, 0), ring)
    w = int(S * (0.80 if kind == "circle" else 0.86))
    h = int(w * graphic.height / graphic.width)
    c.alpha_composite(
        transparent_white(graphic.resize((w, h), Image.LANCZOS)), ((S - w) // 2, (S - h) // 2 + 10)
    )
    return c


def main(src: str) -> None:
    im = clean(src)
    gray = np.asarray(im.convert("L"))
    rows = np.where((gray < 200).sum(axis=1) > 0)[0]
    top = rows[np.where(np.diff(rows) > 20)[0][0] + 1]  # first row of the helix, below the word mark
    ys, xs = np.where(gray[top:] < 200)
    graphic = im.crop((xs.min() - 6, top + ys.min() - 6, xs.max() + 7, top + ys.max() + 7))
    for kind, name in (("circle", "asebind_icon_round"), ("square", "asebind_icon_rounded_square")):
        c = icon(graphic, kind)
        for px in (512, 256):
            c.resize((px, px), Image.LANCZOS).save(OUT / f"{name}_{px}.png", optimize=True)
    ys, xs = np.where(gray < 200)
    full = im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    pad = 110
    W, H = full.width + 2 * pad, full.height + 2 * pad
    card = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    m = Image.new("L", (W, H), 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, W - 1, H - 1), radius=170, fill=255)
    card.paste(radial((W, H)), (0, 0), m)
    ring = Image.new("L", (W, H), 0)
    ImageDraw.Draw(ring).rounded_rectangle((0, 0, W - 1, H - 1), radius=170, outline=255, width=12)
    card.paste(Image.new("RGBA", (W, H), (*RING, 255)), (0, 0), ring)
    card.alpha_composite(transparent_white(full), (pad, pad))
    card.thumbnail((900, 900), Image.LANCZOS)
    card.save(OUT / "asebind_logo_rounded.png", optimize=True)


if __name__ == "__main__":
    main(sys.argv[1])

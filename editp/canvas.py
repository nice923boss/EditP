"""Grow an image past its edges and fit it back into a page size: for text cut off at the border.

Extending repeats a strip of the image outward, so the new margin keeps the background's texture:
  mirror  the strip at the edge, reflected (continuous with the edge; the default)
  band    a strip you pick elsewhere (rows for top/bottom, columns for left/right), placed as it is right
          against the edge, then reflected copies; pick one with no text, shadow or glow in it
  color   one colour (#rrggbb), by default the median of the 8 px along that edge
Fitting scales the image to fit inside a size keeping its aspect, then reflects its edges to fill the rest.
"""
from collections.abc import Mapping, Sequence

import numpy as np
from PIL import Image

SIDES = ("top", "bottom", "left", "right")
FILLS = ("mirror", "band", "color")
EDGE_SAMPLE = 8  # px along an edge whose median is the default colour


class CanvasError(ValueError):
    """An extend or fit request that cannot be carried out; the message says why, in the UI's language."""


def tile(band: np.ndarray, n: int) -> np.ndarray:
    """n rows made of band, then band upside down, then band again...: no hard seam between copies."""
    if n <= 0:
        return band[:0]
    reps = -(-n // len(band))
    return np.concatenate([band if i % 2 == 0 else band[::-1] for i in range(reps)])[:n]


def _hex(color: str) -> np.ndarray:
    c = color.strip().lstrip("#")
    if len(c) != 6:
        raise CanvasError(f"顏色要寫成 #rrggbb：{color}")
    try:
        return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], np.uint8)
    except ValueError:
        raise CanvasError(f"顏色要寫成 #rrggbb：{color}") from None


def _grow_bottom(rgb: np.ndarray, n: int, fill: str, band: Sequence[int] | None, color: str | None,
                 side: str) -> np.ndarray:
    """rgb with n rows added under it. Every side is this one after a flip or transpose."""
    h = rgb.shape[0]
    if fill == "color":
        rgb_c = _hex(color) if color else np.median(rgb[-EDGE_SAMPLE:].reshape(-1, 3), axis=0).astype(np.uint8)
        extra = np.broadcast_to(rgb_c, (n, *rgb.shape[1:])).copy()
    elif fill == "band":
        if band is None:
            raise CanvasError(f"fill 是 band 時要給 {side} 的取樣範圍 [起, 迄]")
        extra = tile(rgb[int(band[0]):int(band[1])], n)
    else:
        extra = tile(rgb[h - min(n, h):][::-1], n)
    return np.concatenate([rgb, extra])


def extend(rgb: np.ndarray, sizes: Mapping[str, int], fill: str = "mirror",
           bands: Mapping[str, Sequence[int]] | None = None, color: str | None = None) -> np.ndarray:
    """rgb grown by sizes[side] px on each side. Top and bottom first, so left and right also cover the corners.

    bands[side] is the strip to repeat when fill is 'band', in the original image's coordinates:
    rows for top and bottom, columns for left and right.
    """
    if fill not in FILLS:
        raise CanvasError(f"fill 只能是 {'、'.join(FILLS)}：{fill}")
    unknown = set(sizes) - set(SIDES)
    if unknown:
        raise CanvasError(f"不認得的邊：{'、'.join(sorted(unknown))}（可用 {'、'.join(SIDES)}）")
    if any(int(v) < 0 for v in sizes.values()):
        raise CanvasError("延伸的像素不能是負數")
    bands = bands or {}
    h, w = rgb.shape[:2]
    for side, band in bands.items():
        if side not in SIDES or len(band) != 2:
            raise CanvasError(f"取樣範圍要寫成 {{邊: [起, 迄]}}，邊是 {'、'.join(SIDES)}")
        length = h if side in ("top", "bottom") else w
        if not 0 <= int(band[0]) < int(band[1]) <= length:
            raise CanvasError(f"{side} 的取樣範圍 {list(band)} 超出圖片（0 到 {length}）")

    def flipped(band: Sequence[int] | None, length: int) -> list[int] | None:
        """band in an image flipped end to end; the band then still reads in its own order from the edge out."""
        return None if band is None else [length - int(band[1]), length - int(band[0])]

    out = rgb
    if sizes.get("bottom", 0):
        out = _grow_bottom(out, int(sizes["bottom"]), fill, bands.get("bottom"), color, "bottom")
    if sizes.get("top", 0):  # the original rows still start at 0, so the band only needs flipping
        out = _grow_bottom(out[::-1], int(sizes["top"]), fill, flipped(bands.get("top"), len(out)),
                           color, "top")[::-1]
    t = out.transpose(1, 0, 2)
    if sizes.get("right", 0):
        t = _grow_bottom(t, int(sizes["right"]), fill, bands.get("right"), color, "right")
    if sizes.get("left", 0):
        t = _grow_bottom(t[::-1], int(sizes["left"]), fill, flipped(bands.get("left"), len(t)), color, "left")[::-1]
    return np.ascontiguousarray(t.transpose(1, 0, 2))


def fit(rgb: np.ndarray, width: int, height: int) -> tuple[np.ndarray, dict]:
    """rgb scaled to fit inside width x height (aspect kept), edges reflected to fill the rest.

    Returns the image and {scale, dx, dy}: a point (x, y) of rgb lands on (x * scale + dx, y * scale + dy).
    """
    if width < 1 or height < 1:
        raise CanvasError("目標尺寸要大於 0")
    h, w = rgb.shape[:2]
    scale = min(width / w, height / h)
    nw, nh = min(width, max(1, round(w * scale))), min(height, max(1, round(h * scale)))
    out = rgb if (nw, nh) == (w, h) else np.asarray(Image.fromarray(rgb).resize((nw, nh), Image.LANCZOS))
    left, top = (width - nw) // 2, (height - nh) // 2
    pads = ((top, height - nh - top), (left, width - nw - left), (0, 0))
    if any(p for pair in pads[:2] for p in pair):
        if min(nw, nh) < 2:
            raise CanvasError("縮小後太小，無法補邊")
        out = _reflect_pad(out, pads)
    return np.ascontiguousarray(out), {"scale": round(scale, 6), "dx": left, "dy": top}


def _reflect_pad(img: np.ndarray, pads) -> np.ndarray:
    """np.pad reflect, repeated when a margin is wider than the image (numpy refuses that in one go)."""
    out = img
    while True:
        step = tuple((min(a, out.shape[i] - 1), min(b, out.shape[i] - 1)) if i < 2 else (0, 0)
                     for i, (a, b) in enumerate(pads))
        out = np.pad(out, step, mode="reflect")
        pads = tuple((a - sa, b - sb) for (a, b), (sa, sb) in zip(pads, step))
        if not any(p for pair in pads[:2] for p in pair):
            return out

"""Text line detection with RapidOCR (PP-OCRv4 mobile, onnxruntime)."""
import logging
from functools import lru_cache
from typing import Sequence

import cv2
import numpy as np

from .geometry import Box, pad_box, quad_to_box

logging.getLogger("RapidOCR").setLevel(logging.WARNING)


@lru_cache(maxsize=1)
def _engine():
    from rapidocr import RapidOCR

    return RapidOCR()


def _run(rgb: np.ndarray) -> list[tuple[Box, str, float]]:
    res = _engine()(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))  # ndarray input is read as BGR
    if res.boxes is None:
        return []
    return [(quad_to_box(b), t, float(s)) for b, t, s in zip(res.boxes, res.txts, res.scores)]


@lru_cache(maxsize=1)
def _opencc():
    """(simplified->Taiwan traditional, traditional->simplified) converters; None without opencc."""
    try:
        from opencc import OpenCC
    except ImportError:
        return None
    return OpenCC("s2tw"), OpenCC("t2s")


def _big5(c: str) -> bool:
    try:
        c.encode("cp950")
        return True
    except UnicodeEncodeError:
        return False


def simplified_chars(text: str) -> list[str]:
    """Characters of text that are surely simplified Chinese: outside Big5 and changed by s2t (in order, no repeats).
    Big5 characters that are also simplified forms (与, 后, 台, 里) are valid traditional text and are not listed."""
    cc = _opencc()
    if cc is None:
        return []
    s2t = cc[0]
    return [c for c in dict.fromkeys(text) if not _big5(c) and s2t.convert(c) != c]


def to_traditional(texts: list[str], context: Sequence[str] = ()) -> list[str]:
    """texts with the simplified characters the OCR model reads into traditional text made traditional.

    The model was trained mostly on simplified Chinese and returns e.g. 简 for 簡; a traditional font has no glyph for
    it, and the corrected text would be wrong. Only characters outside Big5 (so never valid traditional text) change,
    and only when texts and context hold at least as many traditional-only characters as simplified ones: a
    simplified Chinese image keeps its text.
    """
    cc = _opencc()
    if cc is None:
        return list(texts)
    t2s = cc[1]
    chars = set("".join([*texts, *context]))
    simplified = len(simplified_chars("".join(chars)))
    if not simplified or sum(1 for c in chars if t2s.convert(c) != c) < simplified:
        return list(texts)
    return [traditional(t) for t in texts]


def traditional(text: str) -> str:
    """text with every surely-simplified character (see simplified_chars) made traditional, whatever the rest is."""
    cc = _opencc()
    if cc is None or not simplified_chars(text):
        return text
    s2t = cc[0]
    out = s2t.convert(text)  # phrases first: 发 is 發 in 发布 but 髮 in 理发
    if len(out) != len(text):
        out = "".join(s2t.convert(c) for c in text)
    return "".join(o if _big5(o) else n for o, n in zip(text, out))


def detect(rgb: np.ndarray) -> list[dict]:
    """Text lines in reading order: [{id, text, score, box}]."""
    found = _run(rgb)
    texts = to_traditional([text for _, text, _ in found])
    return [
        {"id": i, "text": text, "score": round(score, 3), "box": box}
        for i, ((box, _, score), text) in enumerate(zip(found, texts))
    ]


def read_region(rgb: np.ndarray, box: Box) -> str:
    """OCR text inside a user-drawn box (small regions are upscaled first)."""
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = pad_box(box, 4, w, h)
    crop = rgb[y1:y2, x1:x2]
    if crop.size == 0:
        return ""
    scale = max(1.0, 64 / max(1, crop.shape[0]))
    if scale > 1:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    crop = np.ascontiguousarray(crop)
    return "".join(text for _, text, _ in _run(crop))

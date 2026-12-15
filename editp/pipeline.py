"""Erase-and-redraw pipeline shared by the web UI and the HTTP API."""
import numpy as np

from . import inpaint, render, style
from .geometry import Box, pad_box, union_box

ERASE_PAD = 6  # a padded rectangle erases glyph halos that a glyph-shaped mask leaves behind


def auto_style(rgb: np.ndarray, box: Box, ref_text: str, new_text: str) -> dict:
    """Measure the original text in box and fit a font to it. ref_text is what the box currently says.

    ref_text can be a raw OCR misreading and new_text differs from the original, so the font is fitted
    against both and the one whose glyphs overlap the original best wins (the true text scores highest).
    """
    h, w = rgb.shape[:2]
    refs = [t for t in dict.fromkeys((ref_text.strip(), new_text.strip())) if t]
    meas = style.measure(rgb, box)
    base = {"align": "left", "dx": 0, "dy": 0, "outline": dict(style.NO_OUTLINE), "shadow": dict(style.NO_SHADOW),
            "fill": "solid", "ref_text": refs[0] if refs else "", "fit": True, "erase_row": False}
    if meas is None:
        return {
            **base, "font": "sans", "weight": 400, "size": max(8.0, (box[3] - box[1]) * 0.8), "tracking": 0,
            "color": "#ffffff", "gradient": {"angle": 0, "stops": ["#ffffff"] * style.GRADIENT_STOPS},
            "glow": {"radius": 0, "strength": 0}, "ink": list(box),
            "erase": pad_box(box, ERASE_PAD, w, h), "fit_score": 0,
        }
    fits = [{**render.fit(meas, r), "ref_text": r} for r in refs]
    fitted = max(fits, key=lambda f: f["fit_score"]) if fits else {"font": "sans", "weight": 400, "size": 12, "tracking": 0, "fit_score": 0}
    # extent covers the outline and shadow as well as the fill
    erase = union_box(pad_box(box, ERASE_PAD, w, h), pad_box(meas["extent"], meas["glow"]["radius"] + 3, w, h))
    return {**base, **fitted, "color": meas["color"], "fill": meas["fill"], "gradient": meas["gradient"],
            "glow": meas["glow"], "outline": meas["outline"], "shadow": meas["shadow"], "ink": meas["ink"], "erase": erase}


LOOK = ("font", "weight", "size", "tracking", "color", "fill", "gradient", "glow", "outline", "shadow")


def style_like(rgb: np.ndarray, box: Box, old_text: str, new_text: str, ref: dict, given: dict | None = None) -> dict:
    """Full style for new_text in box drawn with the look (LOOK keys) of ref, the auto_style of another line.

    For a line whose own measurement is unreliable: cut off at the image edge, half covered, or not there
    yet. With 'ink' in given, the text goes there and nothing is erased unless given says so; otherwise
    box is measured for where the text sits and what to erase, and only its look is replaced.
    """
    given = given or {}
    look = {k: ref[k] for k in LOOK if k in ref}
    if "ink" in given:
        return {**ref, "ref_text": new_text, "erase": None, "erase_row": False, "dx": 0, "dy": 0, "fit": False,
                "fit_score": 0, **look, **given}
    return {**auto_style(rgb, box, old_text, new_text), **look, **given}


def apply(rgb: np.ndarray, edits: list[dict], erase_cache: dict | None = None) -> tuple[np.ndarray, list[dict]]:
    """edits: [{box, old_text, new_text, style?}]. A style without 'ink' is merged over the measured one.

    Returns the result image and the full style used for each edit (send it back to re-render with tweaks).
    With style['fit'] on (the default), a line too wide for its box is drawn smaller; 'fit_size' is that size,
    None when the text fits at 'size'. With style['fit'] == 'width' the line is drawn exactly as wide as
    style['ink'], larger or smaller. style['valign'] ('top' / 'bottom', default centre) pins the new ink to
    that edge of style['ink']. A style whose 'erase' is missing or null erases nothing: the text is
    drawn over what is there (new text on a blank area).
    """
    styles = []
    for e in edits:
        given = e.get("style") or {}
        if "ink" not in given:
            given = {**auto_style(rgb, e["box"], e.get("old_text", ""), e["new_text"]), **given}
        styles.append(given)
    targets = [(list(s["erase"]), bool(s.get("erase_row"))) for s in styles if s.get("erase")]
    key = tuple((tuple(b), row) for b, row in targets)
    if not targets:
        out = rgb.copy()
    elif erase_cache is not None and key in erase_cache:
        out = erase_cache[key]
    else:
        out = inpaint.erase(rgb, [b for b, _ in targets], [row for _, row in targets])
        if erase_cache is not None:
            erase_cache.clear()
            erase_cache[key] = out
    used = []
    for e, s in zip(edits, styles):
        text = e["new_text"]
        if not text.strip():
            size = None
        elif s.get("fit") == "width":
            size = render.width_size(s, text)
        else:
            size = render.fit_size(s, text, e["box"])
        if size:  # tracking shrinks with the glyphs so the spacing keeps its look
            out = render.draw(out, {**s, "size": size, "tracking": float(s.get("tracking", 0)) * size / float(s["size"])}, text)
        elif text.strip():
            out = render.draw(out, s, text)
        used.append({**s, "fit_size": size})
    return out, used

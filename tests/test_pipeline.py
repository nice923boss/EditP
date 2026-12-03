import numpy as np
import pytest
from PIL import Image, ImageDraw

from editp import pipeline, render

if "sans" not in render.FONTS:
    pytest.skip("Noto Sans TC 未安裝", allow_module_level=True)

TEXT = "如何破解"


@pytest.fixture(scope="module")
def poster():
    img = Image.new("RGB", (400, 120), (40, 50, 70))
    ImageDraw.Draw(img).text((40, 30), TEXT, font=render.get_font("sans", 50, 600), fill=(170, 230, 240))
    return np.array(img), [30, 20, 290, 100]


@pytest.mark.parametrize("ref_text, new_text", [
    ("鼠何破解", TEXT),  # OCR misread the box; the new text happens to match the original glyphs better
    (TEXT, "如何化解"),  # the usual case: the box's true text is the better reference
])
def test_auto_style_fits_against_the_better_reference(poster, ref_text, new_text):
    rgb, box = poster
    st = pipeline.auto_style(rgb, box, ref_text, new_text)
    assert st["ref_text"] == TEXT
    assert st["font"] == "sans" and st["weight"] == 600


@pytest.mark.parametrize("text, size, weight", [("美食市集", 30, 500), ("煙火秀", 30, 500), (TEXT, 50, 600)])
def test_auto_style_matches_original_size_weight_and_spacing(text, size, weight):
    # drawn with tracking 0: a fit that is too big or too bold has to squeeze the gaps with negative tracking
    img = Image.new("RGB", (400, 120), (40, 50, 70))
    ImageDraw.Draw(img).text((40, 30), text, font=render.get_font("sans", size, weight), fill=(240, 240, 240))
    st = pipeline.auto_style(np.array(img), [30, 20, 290, 100], text, text)
    assert st["font"] == "sans" and st["weight"] == weight
    assert abs(st["size"] - size) <= 0.5
    assert abs(st["tracking"]) <= 0.6


BG = (40, 50, 70)
LONG = "如何破解這道難題"  # twice as many glyphs as the box held


@pytest.fixture
def flat_erase(monkeypatch):
    """Erase by painting the poster's background colour, so no LaMa model is needed."""
    def erase(rgb, boxes):
        out = rgb.copy()
        for x1, y1, x2, y2 in boxes:
            out[y1:y2, x1:x2] = BG
        return out
    monkeypatch.setattr(pipeline.inpaint, "erase", erase)


def _ink_columns(rgb):
    xs = np.nonzero((np.abs(rgb.astype(int) - BG).sum(-1) > 60).any(0))[0]
    return int(xs.min()), int(xs.max()) + 1


@pytest.mark.parametrize("align", ["left", "center", "right"])
def test_longer_text_shrinks_to_stay_inside_the_box(poster, flat_erase, align):
    rgb, box = poster
    st = {**pipeline.auto_style(rgb, box, TEXT, LONG), "align": align}
    out, styles = pipeline.apply(rgb, [{"box": box, "old_text": TEXT, "new_text": LONG, "style": st}])
    x1, x2 = _ink_columns(out)
    assert box[0] <= x1 and x2 <= box[2]
    assert styles[0]["size"] == st["size"]  # the measured size is kept; only the drawn size shrinks
    assert styles[0]["fit_size"] < st["size"]
    if align == "left":
        assert box[2] - x2 <= 6  # shrunk just enough to reach the box edge, not further


@pytest.mark.parametrize("fit, inside", [(True, True), (None, True), (False, False)])
def test_fit_switch(poster, flat_erase, fit, inside):
    rgb, box = poster
    st = pipeline.auto_style(rgb, box, TEXT, LONG)
    st = {k: v for k, v in st.items() if k != "fit"} if fit is None else {**st, "fit": fit}  # None: a list saved before the switch
    out, styles = pipeline.apply(rgb, [{"box": box, "old_text": TEXT, "new_text": LONG, "style": st}])
    assert (_ink_columns(out)[1] <= box[2]) == inside
    assert (styles[0]["fit_size"] is not None) == inside


def test_text_that_fits_keeps_its_size(poster, flat_erase):
    rgb, box = poster
    _, styles = pipeline.apply(rgb, [{"box": box, "old_text": TEXT, "new_text": "如何化解"}])
    assert styles[0]["fit_size"] is None

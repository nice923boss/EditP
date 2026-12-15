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
    def erase(rgb, boxes, rows=None):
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


def test_no_erase_draws_over_what_is_there(poster, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("nothing should be erased")
    monkeypatch.setattr(pipeline.inpaint, "erase", boom)
    rgb, box = poster
    st = {**pipeline.auto_style(rgb, box, TEXT, TEXT), "erase": None}
    out, styles = pipeline.apply(rgb, [{"box": [30, 100, 290, 118], "old_text": "", "new_text": "如何", "style": st}])
    assert styles[0]["erase"] is None and not np.array_equal(out, rgb)
    st.pop("erase")
    out2, _ = pipeline.apply(rgb, [{"box": box, "old_text": "", "new_text": "如何", "style": st}])
    assert np.array_equal(out, out2)  # a style with no 'erase' at all erases nothing either


@pytest.mark.parametrize("text", ["如何", "如何破解這道難題"])
def test_fit_width_draws_the_line_as_wide_as_the_ink_box(poster, flat_erase, text):
    rgb, box = poster
    st = {**pipeline.auto_style(rgb, box, TEXT, TEXT), "fit": "width"}
    out, styles = pipeline.apply(rgb, [{"box": box, "old_text": TEXT, "new_text": text, "style": st}])
    x1, x2 = _ink_columns(out)
    assert abs(x1 - st["ink"][0]) <= 2 and abs(x2 - st["ink"][2]) <= 2
    grew = styles[0]["fit_size"] > st["size"]
    assert grew == (len(text) < len(TEXT))  # two glyphs are drawn larger, eight smaller


def test_style_like_borrows_the_look_and_draws_at_the_given_ink(poster, monkeypatch):
    monkeypatch.setattr(pipeline.inpaint, "erase", lambda *a, **k: (_ for _ in ()).throw(AssertionError("erased")))
    rgb, box = poster
    ref = pipeline.auto_style(rgb, box, TEXT, TEXT)
    st = pipeline.style_like(rgb, [30, 95, 200, 119], "", "破解", ref, {"ink": [40, 98, 120, 116]})
    assert st["font"] == ref["font"] and st["size"] == ref["size"] and st["color"] == ref["color"]
    assert st["erase"] is None and st["ref_text"] == "破解" and st["ink"] == [40, 98, 120, 116]
    out, _ = pipeline.apply(rgb, [{"box": [30, 95, 200, 119], "new_text": "破解", "style": st}])
    assert not np.array_equal(out[95:120], rgb[95:120])


def test_style_like_without_ink_keeps_the_measured_place(poster):
    rgb, box = poster
    ref = {"font": "serif", "weight": 900, "size": 20.0, "color": "#ff0000", "ink": [0, 0, 1, 1], "erase": [0, 0, 1, 1]}
    st = pipeline.style_like(rgb, box, TEXT, TEXT, ref)
    own = pipeline.auto_style(rgb, box, TEXT, TEXT)
    assert (st["font"], st["weight"], st["size"], st["color"]) == ("serif", 900, 20.0, "#ff0000")
    assert st["ink"] == own["ink"] and st["erase"] == own["erase"]


@pytest.mark.parametrize("valign", ["top", "center", "bottom"])
def test_valign_pins_that_edge_of_the_new_ink(valign):
    blank = np.zeros((200, 400, 3), np.uint8) + np.array(BG, np.uint8)
    st = {"font": "sans", "weight": 600, "size": 40.0, "tracking": 0, "color": "#ffffff", "align": "left",
          "ink": [20, 60, 300, 90], "ref_text": TEXT, "valign": valign}
    out = render.draw(blank, st, TEXT)
    ys = np.nonzero((np.abs(out.astype(int) - BG).sum(-1) > 60).any(1))[0]
    top, bottom = int(ys.min()), int(ys.max()) + 1
    if valign == "top":
        assert abs(top - 60) <= 1 and bottom > 90  # 40 px glyphs hang below a 30 px box
    elif valign == "bottom":
        assert abs(bottom - 90) <= 1 and top < 60
    else:
        assert abs((top + bottom) / 2 - 75) <= 1


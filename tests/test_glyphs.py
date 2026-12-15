"""Characters the chosen font lacks are drawn with a fallback font instead of a missing-glyph box."""
import numpy as np
import pytest
from PIL import Image, ImageDraw

from editp import render

if "sans" not in render.FONTS or render.find_font("NotoSansSC-VF.ttf") is None:
    pytest.skip("Noto Sans TC／SC 未安裝", allow_module_level=True)


def _box(font) -> np.ndarray:
    img = Image.new("L", (300, 300), 0)
    ImageDraw.Draw(img).text((50, 50), render.NO_GLYPH, font=font, fill=255)
    return np.array(img)


def test_traditional_font_lacks_simplified_characters():
    path = render.FONTS["sans"][0]
    assert render.has_glyph(path, "簡") and not render.has_glyph(path, "简") and render.has_glyph(path, " ")


@pytest.mark.parametrize("tracking", [0, -2, 6])
def test_missing_characters_are_drawn_with_a_fallback_font(tracking):
    font = render.get_font("sans", 100, 900)
    runs = render._runs("剪辑研", font)
    assert [r for r, _ in runs] == ["剪", "辑", "研"] and runs[1][1].path != font.path
    alone = render.glyphs("辑", font, tracking)[0]
    box = render.ink_box(alone)
    missing = render.ink_box(_box(font))
    assert box is not None and (box[2] - box[0], box[3] - box[1]) != (missing[2] - missing[0], missing[3] - missing[1])


def test_fallback_characters_sit_on_the_same_baseline():
    font = render.get_font("sans", 100, 700)
    a, _ = render.glyphs("一辑一", font, 0)
    b, _ = render.glyphs("一輯一", font, 0)
    ink_a, ink_b = render.ink_box(a), render.ink_box(b)
    assert abs(ink_a[3] - ink_b[3]) <= 2 and abs(ink_a[1] - ink_b[1]) <= 3


def test_text_the_font_has_draws_as_before():
    font = render.get_font("sans", 60, 500)
    drawn, (ox, oy) = render.glyphs("剪輯研習", font, 0)
    img = Image.new("L", (drawn.shape[1], drawn.shape[0]), 0)
    ImageDraw.Draw(img).text((ox, oy), "剪輯研習", font=font, fill=255)
    assert np.array_equal(drawn, np.array(img))

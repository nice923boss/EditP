"""Outline, drop-shadow and gradient-fill detection on text drawn independently with PIL, and redrawing with the
measured style."""
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

from editp import pipeline, render, style

if "sans" not in render.FONTS:
    pytest.skip("Noto Sans TC 未安裝", allow_module_level=True)

TEXT = "如何破解"
SIZE, WEIGHT, AT = 80, 700, (50, 40)


def layered(bg, fill, outline=None, shadow=None, glow=None, gradient=None, text=TEXT):
    """Image of text with an optional outline (width, colour), shadow (dx, dy, colour, blur), glow (radius, colour)
    and gradient fill (start colour, end colour, "x" or "y") from one end of the glyphs to the other, and a box around
    it as OCR would give."""
    font = render.get_font("sans", SIZE, WEIGHT)
    img = Image.new("RGB", (480, 200), bg)
    w = outline[0] if outline else 0

    def alpha(at, stroke=0):
        a = Image.new("L", img.size, 0)
        ImageDraw.Draw(a).text(at, text, font=font, fill=255, stroke_width=stroke)
        return a

    if shadow:
        dx, dy, color, blur = shadow
        a = alpha((AT[0] + dx, AT[1] + dy), w)
        img.paste(Image.new("RGB", img.size, color), (0, 0), a.filter(ImageFilter.GaussianBlur(blur)) if blur else a)
    if glow:
        radius, color = glow
        a = alpha(AT).filter(ImageFilter.GaussianBlur(radius)).point(lambda v: min(255, int(v * 1.2)))
        img.paste(Image.new("RGB", img.size, color), (0, 0), a)
    ImageDraw.Draw(img).text(AT, text, font=font, fill=fill, stroke_width=w, stroke_fill=outline[1] if outline else None)
    if gradient:
        start, end, axis = gradient
        a = alpha(AT)
        g1, g2 = a.getbbox()[::2] if axis == "x" else a.getbbox()[1::2]
        t = np.clip((np.arange(img.width if axis == "x" else img.height) - g1) / (g2 - 1 - g1), 0, 1)[:, None]
        line = np.array(start) * (1 - t) + np.array(end) * t
        ramp = np.broadcast_to(line[None] if axis == "x" else line[:, None], (img.height, img.width, 3))
        img.paste(Image.fromarray(np.ascontiguousarray(ramp).round().astype(np.uint8)), (0, 0), a)
    x1, y1, x2, y2 = alpha(AT, w).getbbox()
    return np.array(img), [x1 - 4, y1 - 4, x2 + 4, y2 + 4]


def near(color: str, rgb, tol: int = 30) -> bool:
    return bool(np.abs(render.from_hex(color) - np.array(rgb)).max() <= tol)


def no_shadow(m: dict) -> bool:
    return m["shadow"]["dx"] == 0 and m["shadow"]["dy"] == 0


POSTER = dict(bg=(235, 225, 240), fill=(210, 80, 160), outline=(5, (255, 255, 255)), shadow=(6, 6, (50, 45, 50), 0))


def test_plain_text_has_no_outline_or_shadow():
    m = style.measure(*layered((40, 50, 70), (170, 230, 240)))
    assert near(m["color"], (170, 230, 240)) and m["fill"] == "solid"
    assert m["outline"]["width"] == 0 and no_shadow(m)
    assert m["extent"] == m["ink"]


@pytest.mark.parametrize("bg, fill, width, ocolor", [
    ((90, 110, 150), (240, 120, 170), 4, (255, 255, 255)),  # text_mask catches the white outline, not the fill
    ((200, 210, 220), (250, 200, 60), 3, (30, 30, 30)),  # dark outline: same, the fill is close to the background
    ((40, 50, 70), (250, 220, 80), 3, (220, 40, 40)),  # text_mask catches fill and outline together
])
def test_outline_width_and_colour(bg, fill, width, ocolor):
    m = style.measure(*layered(bg, fill, outline=(width, ocolor)))
    assert near(m["color"], fill)
    assert abs(m["outline"]["width"] - width) <= 1 and near(m["outline"]["color"], ocolor)
    assert no_shadow(m)


def test_hard_shadow_offset_and_colour():
    m = style.measure(*layered((230, 230, 235), (220, 60, 120), shadow=(5, 5, (40, 40, 40), 0)))
    assert near(m["color"], (220, 60, 120))
    assert m["outline"]["width"] == 0
    assert (m["shadow"]["dx"], m["shadow"]["dy"]) == (5, 5) and m["shadow"]["blur"] == 0
    assert near(m["shadow"]["color"], (40, 40, 40))


@pytest.mark.parametrize("dx, dy", [(5, 5), (-4, 6)])
def test_soft_shadow_is_not_read_as_an_outline(dx, dy):
    m = style.measure(*layered((230, 230, 235), (220, 60, 120), shadow=(dx, dy, (40, 40, 40), 3)))
    assert m["outline"]["width"] == 0
    assert abs(m["shadow"]["dx"] - dx) <= 1 and abs(m["shadow"]["dy"] - dy) <= 1
    assert m["shadow"]["blur"] > 0


def test_outline_and_shadow_together():
    # light background: the white outline is barely visible, so text_mask returns the fill plus the dark shadow
    m = style.measure(*layered(**POSTER))
    assert near(m["color"], POSTER["fill"]) and m["fill"] == "solid"
    assert abs(m["outline"]["width"] - 5) <= 1 and near(m["outline"]["color"], (255, 255, 255))
    assert (m["shadow"]["dx"], m["shadow"]["dy"]) == (6, 6) and near(m["shadow"]["color"], (50, 45, 50))
    x1, y1, x2, y2 = m["ink"]
    e1, e2 = m["extent"][:2], m["extent"][2:]
    assert e1[0] < x1 and e1[1] < y1 and e2[0] > x2 + 6 and e2[1] > y2 + 6  # outline all round, shadow down-right


def test_glow_is_not_read_as_an_outline_or_shadow():
    m = style.measure(*layered((20, 20, 40), (255, 255, 255), glow=(6, (120, 200, 255))))
    assert m["outline"]["width"] == 0 and no_shadow(m)
    assert m["glow"]["radius"] > 0


def test_auto_style_carries_outline_and_shadow_and_erases_them():
    rgb, box = layered(**POSTER)
    st = pipeline.auto_style(rgb, box, TEXT, "智慧行善")
    assert st["font"] == "sans" and abs(st["weight"] - WEIGHT) <= 100 and abs(st["size"] - SIZE) <= 2
    assert st["outline"]["width"] >= 4 and (st["shadow"]["dx"], st["shadow"]["dy"]) == (6, 6)
    meas = style.measure(rgb, box)
    ex, er = meas["extent"], st["erase"]
    assert er[0] <= ex[0] and er[1] <= ex[1] and er[2] >= ex[2] and er[3] >= ex[3]


def test_redrawn_text_measures_like_the_original():
    """What the user sees after replacing the text: the new text carries the same outline and shadow."""
    rgb, box = layered(**POSTER)
    st = pipeline.auto_style(rgb, box, TEXT, "智慧行善")
    blank = np.full_like(rgb, POSTER["bg"])
    m = style.measure(render.draw(blank, st, "智慧行善"), box)
    assert near(m["color"], POSTER["fill"])
    assert abs(m["outline"]["width"] - st["outline"]["width"]) <= 1 and near(m["outline"]["color"], (255, 255, 255))
    assert (m["shadow"]["dx"], m["shadow"]["dy"]) == (6, 6) and near(m["shadow"]["color"], (50, 45, 50))


PURPLE, PINK = (130, 90, 170), (235, 75, 150)


@pytest.mark.parametrize("axis, angle", [("x", 0), ("y", 90)])
def test_gradient_fill_direction_and_ends(axis, angle):
    m = style.measure(*layered((30, 35, 60), PURPLE, gradient=(PURPLE, PINK, axis)))
    assert m["fill"] == "gradient" and m["gradient"]["angle"] == angle
    stops = m["gradient"]["stops"]
    assert len(stops) == style.GRADIENT_STOPS and near(stops[0], PURPLE, 20) and near(stops[-1], PINK, 20)


def test_gradient_fill_with_outline_and_shadow():
    m = style.measure(*layered(**{**POSTER, "gradient": (PURPLE, PINK, "x")}))
    assert m["fill"] == "gradient" and near(m["gradient"]["stops"][0], PURPLE) and near(m["gradient"]["stops"][-1], PINK)
    assert abs(m["outline"]["width"] - 5) <= 1 and near(m["outline"]["color"], (255, 255, 255))
    assert (m["shadow"]["dx"], m["shadow"]["dy"]) == (6, 6)


def test_redrawn_gradient_text_keeps_the_gradient():
    rgb, box = layered(**{**POSTER, "gradient": (PURPLE, PINK, "x")})
    st = pipeline.auto_style(rgb, box, TEXT, "智慧行善")
    assert st["fill"] == "gradient"
    m = style.measure(render.draw(np.full_like(rgb, POSTER["bg"]), st, "智慧行善"), box)
    assert m["fill"] == "gradient" and m["gradient"]["angle"] == 0
    assert near(m["gradient"]["stops"][0], PURPLE) and near(m["gradient"]["stops"][-1], PINK)


def test_solid_fill_ignores_the_gradient_stops():
    st = {"font": "sans", "weight": 700, "size": 60, "tracking": 0, "color": "#ff0000", "ink": [40, 40, 100, 100],
          "fill": "solid", "gradient": {"angle": 0, "stops": ["#0000ff", "#00ff00"]}}
    out = render.draw(np.full((160, 200, 3), 255, np.uint8), st, "口").reshape(-1, 3).astype(int)
    assert ((out[:, 0] > 200) & (out[:, 1] < 60)).any() and not ((out[:, 2] > 200) & (out[:, 0] < 60)).any()


def test_draw_puts_the_shadow_behind_outline_and_fill():
    st = {"font": "sans", "weight": 700, "size": 60, "tracking": 0, "color": "#ff0000", "ink": [40, 40, 100, 100],
          "outline": {"width": 3, "color": "#00ff00"}, "shadow": {"dx": 8, "dy": 8, "color": "#0000ff", "blur": 0}}
    out = render.draw(np.full((160, 200, 3), 255, np.uint8), st, "口")
    px = out.reshape(-1, 3).astype(int)
    red = (px[:, 0] > 200) & (px[:, 1] < 60) & (px[:, 2] < 60)
    green = (px[:, 1] > 200) & (px[:, 0] < 60) & (px[:, 2] < 60)
    blue = (px[:, 2] > 200) & (px[:, 0] < 60) & (px[:, 1] < 60)
    assert red.any() and green.any() and blue.any()
    ys, xs = np.divmod(np.flatnonzero(blue), 200)
    gys, gxs = np.divmod(np.flatnonzero(green), 200)
    assert xs.max() - gxs.max() == 8 and ys.max() - gys.max() == 8  # the shadow sticks out down-right by its offset

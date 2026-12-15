"""Growing the canvas past its edges and fitting it back into a page size."""
import numpy as np
import pytest

from editp import canvas


def _ramp(h=10, w=6) -> np.ndarray:
    """Every row a different grey, every column a different red: easy to see where a pixel came from."""
    img = np.zeros((h, w, 3), np.uint8)
    img[..., 0] = np.arange(w)[None, :] * 10
    img[..., 1] = np.arange(h)[:, None] * 10
    return img


def test_tile_alternates_the_band_so_copies_meet_without_a_seam():
    band = np.arange(3)[:, None, None]
    assert canvas.tile(band, 8)[:, 0, 0].tolist() == [0, 1, 2, 2, 1, 0, 0, 1]


def test_mirror_reflects_the_edge_outward():
    img = _ramp()
    out = canvas.extend(img, {"bottom": 4})
    assert out.shape == (14, 6, 3)
    assert (out[:10] == img).all()
    assert out[10:, 0, 1].tolist() == [90, 80, 70, 60]  # row 9 again, then 8, 7, 6


def test_band_bottom_is_placed_as_it_is_then_reflected():
    out = canvas.extend(_ramp(), {"bottom": 5}, "band", {"bottom": [2, 4]})
    assert out[10:, 0, 1].tolist() == [20, 30, 30, 20, 20]


def test_band_top_ends_against_the_edge():
    out = canvas.extend(_ramp(), {"top": 3}, "band", {"top": [2, 4]})
    assert out[:4, 0, 1].tolist() == [20, 20, 30, 0]  # band rows 2, 3 sit right above row 0, a reflected copy above


def test_band_top_still_works_when_the_bottom_grows_too():
    out = canvas.extend(_ramp(), {"top": 2, "bottom": 3}, "band", {"top": [2, 4], "bottom": [5, 7]})
    assert out.shape[0] == 15
    assert out[:3, 0, 1].tolist() == [20, 30, 0]
    assert out[12:, 0, 1].tolist() == [50, 60, 60]


def test_left_and_right_use_columns_and_cover_the_corners():
    img = _ramp()
    out = canvas.extend(img, {"left": 2, "right": 3, "bottom": 1}, "band",
                        {"left": [1, 3], "right": [0, 2], "bottom": [0, 1]})
    assert out.shape == (11, 11, 3)
    assert (out[:10, 2:8] == img).all()
    assert out[0, :2, 0].tolist() == [10, 20] and out[0, 8:, 0].tolist() == [0, 10, 10]
    assert out[10, 0, 1] == 0  # the bottom row was extended first, so the corner continues it


def test_color_defaults_to_the_edge_median():
    img = np.full((20, 4, 3), 200, np.uint8)
    img[-8:] = (10, 20, 30)
    out = canvas.extend(img, {"bottom": 3}, "color")
    assert (out[20:] == (10, 20, 30)).all()
    assert (canvas.extend(img, {"top": 2}, "color", color="#ff0000")[:2] == (255, 0, 0)).all()


def test_mirror_wider_than_the_image_keeps_reflecting():
    out = canvas.extend(_ramp(h=3), {"bottom": 7})
    assert out[3:, 0, 1].tolist() == [20, 10, 0, 0, 10, 20, 20]


@pytest.mark.parametrize("kwargs, message", [
    ({"sizes": {"bottom": 2}, "fill": "blur"}, "fill"),
    ({"sizes": {"middle": 2}}, "不認得"),
    ({"sizes": {"bottom": 2}, "fill": "band"}, "取樣範圍"),
    ({"sizes": {"bottom": 2}, "fill": "band", "bands": {"bottom": [8, 12]}}, "超出"),
    ({"sizes": {"bottom": 2}, "fill": "color", "color": "red"}, "#rrggbb"),
])
def test_bad_requests_say_why(kwargs, message):
    with pytest.raises(canvas.CanvasError, match=message):
        canvas.extend(_ramp(), **kwargs)


def test_fit_scales_down_and_reflects_the_rest():
    img = np.zeros((100, 50, 3), np.uint8)
    img[:, :25] = 255
    out, m = canvas.fit(img, 60, 80)
    assert out.shape == (80, 60, 3)
    assert m == {"scale": 0.8, "dx": 10, "dy": 0}
    assert out[40, 12, 0] > 200 and out[40, 45, 0] < 50  # the white half kept its side
    assert out[40, 5, 0] > 200  # the left margin reflects the white edge


def test_fit_same_aspect_is_a_plain_resize():
    out, m = canvas.fit(_ramp(10, 6), 3, 5)
    assert out.shape == (5, 3, 3) and m == {"scale": 0.5, "dx": 0, "dy": 0}


def test_fit_reflects_margins_wider_than_the_scaled_image():
    out, m = canvas.fit(_ramp(10, 2), 20, 10)
    assert out.shape == (10, 20, 3) and m["dx"] == 9

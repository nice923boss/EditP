"""Stateless /api/file/* endpoints: each takes an image path and never touches the UI's open image."""
from collections import OrderedDict

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from editp import config, server

LINE = {"id": 0, "text": "宣導矩片", "score": 0.9, "box": [10, 10, 50, 30]}


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CONFIG_PATH", tmp_path / "config.json")
    monkeypatch.setattr(server, "_state", {"path": "ui.png"})
    monkeypatch.setattr(server, "_ocr_cache", OrderedDict())
    monkeypatch.setattr(server, "_read_cache", OrderedDict())
    monkeypatch.setattr(server, "CROP_DIR", tmp_path / "crops")
    monkeypatch.setattr(server.ocr, "detect", lambda rgb: [dict(LINE)])
    return TestClient(server.app, base_url="http://127.0.0.1")


def _img(tmp_path, name="dm.png", size=(80, 40), color=(200, 30, 30)) -> str:
    path = tmp_path / name
    Image.new("RGB", size, color).save(path)
    return str(path)


def test_lines_reads_by_path_and_leaves_the_ui_alone(api, tmp_path):
    body = api.post("/api/file/lines", json={"path": _img(tmp_path)}).json()
    assert body["width"] == 80 and body["height"] == 40 and body["read"] is False
    assert body["lines"][0]["text"] == "宣導矩片" and body["lines"][0]["box"] == [10, 10, 50, 30]
    assert server._state == {"path": "ui.png"}


def test_lines_proofread_uses_the_llm(api, tmp_path, monkeypatch):
    monkeypatch.setattr(server.llm, "read", lambda cfg, rgb, lines: [{**ln, "text": "宣導短片"} for ln in lines])
    body = api.post("/api/file/lines", json={"path": _img(tmp_path), "proofread": True}).json()
    assert body["read"] is True and body["lines"][0]["text"] == "宣導短片"


def test_missing_file_is_404(api, tmp_path):
    assert api.post("/api/file/lines", json={"path": str(tmp_path / "none.png")}).status_code == 404


def test_region_text_clamps_the_box(api, tmp_path, monkeypatch):
    monkeypatch.setattr(server.ocr, "read_region", lambda rgb, box: "補畫面")
    body = api.post("/api/file/region_text", json={"path": _img(tmp_path), "box": [-5, 2, 30, 90]}).json()
    assert body == {"box": [0, 2, 30, 40], "text": "補畫面"}
    assert api.post("/api/file/region_text", json={"path": _img(tmp_path), "box": [90, 0, 99, 9]}).status_code == 400


def test_plan_returns_boxes_and_old_text(api, tmp_path, monkeypatch):
    monkeypatch.setattr(server.llm, "read", lambda cfg, rgb, lines: lines)
    monkeypatch.setattr(server.llm, "plan", lambda cfg, rgb, lines, ins: {
        "edits": [{"id": 0, "new_text": "宣導短片"}], "reason": "錯字", "source": "llm"})
    body = api.post("/api/file/plan", json={"path": _img(tmp_path), "instruction": "修正錯字"}).json()
    assert body["edits"] == [{"id": 0, "box": [10, 10, 50, 30], "old_text": "宣導矩片", "new_text": "宣導短片"}]
    assert body["reason"] == "錯字" and server._state == {"path": "ui.png"}


def test_measure_reads_old_text_from_the_line_under_the_box(api, tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(server.pipeline, "auto_style",
                        lambda rgb, box, old, new: seen.append((box, old, new)) or {"font": "sans", "size": np.float32(20)})
    body = api.post("/api/file/measure", json={"path": _img(tmp_path), "edits": [{"box": [10, 10, 50, 30]}]}).json()
    assert body["styles"] == [{"box": [10, 10, 50, 30], "old_text": "宣導矩片", "style": {"font": "sans", "size": 20.0}}]
    assert seen == [([10, 10, 50, 30], "宣導矩片", "宣導矩片")]


def test_crop_saves_an_enlarged_region(api, tmp_path):
    body = api.post("/api/file/crop", json={"path": _img(tmp_path), "box": [10, 10, 30, 20], "pad": 2, "scale": 2}).json()
    assert (body["width"], body["height"]) == (48, 28)
    assert body["saved"].endswith("dm_10_10.png")
    assert Image.open(body["saved"]).size == (48, 28)


def test_crop_compare_stacks_before_over_after(api, tmp_path):
    before, after = _img(tmp_path), _img(tmp_path, "dm_fixed.png", color=(0, 0, 255))
    out = tmp_path / "cmp.png"
    body = api.post("/api/file/crop", json={"path": before, "box": [0, 0, 10, 10], "pad": 0, "compare": after,
                                            "output": str(out)}).json()
    px = np.array(Image.open(out))
    assert body["height"] == 10 + server.CROP_GAP + 10
    assert tuple(px[0, 0]) == (200, 30, 30) and tuple(px[-1, 0]) == (0, 0, 255)
    assert tuple(px[10, 0]) == (255, 0, 255)


def test_crop_compare_of_another_size_widens_the_narrower_crop(api, tmp_path):
    src, small = _img(tmp_path), _img(tmp_path, "small.png", size=(20, 20), color=(0, 0, 255))
    out = tmp_path / "cmp.png"
    body = api.post("/api/file/crop", json={"path": src, "box": [0, 0, 40, 10], "pad": 0, "compare": small,
                                            "output": str(out)}).json()
    assert body["box"] == [0, 0, 40, 10] and body["compare_box"] == [0, 0, 20, 10]
    px = np.array(Image.open(out))
    assert px.shape == (10 + server.CROP_GAP + 10, 40, 3)
    assert tuple(px[-1, 0]) == (0, 0, 255) and tuple(px[-1, 39]) == (server.CROP_FILL,) * 3


def test_crop_compare_box_picks_the_region_that_moved(api, tmp_path):
    src = _img(tmp_path)
    moved = tmp_path / "moved.png"
    img = Image.new("RGB", (80, 40), (0, 0, 0))
    img.paste((0, 255, 0), (50, 20, 60, 30))
    img.save(moved)
    out = tmp_path / "cmp.png"
    body = api.post("/api/file/crop", json={"path": src, "box": [0, 0, 10, 10], "pad": 0, "compare": str(moved),
                                            "compare_box": [50, 20, 60, 30], "output": str(out)}).json()
    assert body["compare_box"] == [50, 20, 60, 30]
    assert tuple(np.array(Image.open(out))[-1, 0]) == (0, 255, 0)


def test_crop_refuses_overwriting(api, tmp_path):
    src = _img(tmp_path)
    box = {"box": [0, 0, 10, 10]}
    assert api.post("/api/file/crop", json={"path": src, **box, "output": src}).status_code == 400
    same = _img(tmp_path, "same.png")
    res = api.post("/api/file/crop", json={"path": src, **box, "compare": same, "output": same})
    assert res.status_code == 400 and "對照" in res.json()["detail"]


def test_canvas_extends_then_fits_back_and_says_where_pixels_went(api, tmp_path):
    src = tmp_path / "cut.png"
    img = np.zeros((40, 80, 3), np.uint8)
    img[:, :, 1] = np.arange(40)[:, None] * 5
    Image.fromarray(img).save(src)
    out = tmp_path / "grown.png"
    body = api.post("/api/file/canvas", json={"path": str(src), "bottom": 10, "fill": "band",
                                              "bands": {"bottom": [5, 10]}, "output": str(out)}).json()
    assert (body["width"], body["height"], body["extended"]) == (80, 50, [80, 50])
    assert (body["scale"], body["dx"], body["dy"]) == (1.0, 0, 0)
    px = np.array(Image.open(out))
    assert px[40, 0, 1] == 25 and px[44, 0, 1] == 45 and px[45, 0, 1] == 45  # rows 5..9, then reflected
    fitted = api.post("/api/file/canvas", json={"path": str(out), "fit_like": str(src)}).json()
    assert (fitted["width"], fitted["height"]) == (80, 40)
    assert fitted["scale"] == 0.8 and fitted["dx"] == 8 and fitted["dy"] == 0
    assert fitted["saved"].endswith("grown_canvas.png")
    again = api.post("/api/file/canvas", json={"path": str(out), "top": 2, "fit_to": [80, 40]}).json()
    assert again["saved"].endswith("grown_canvas_2.png") and again["dy"] == round(2 * again["scale"], 2)
    assert server._state == {"path": "ui.png"}


@pytest.mark.parametrize("extra, message", [
    ({}, "延伸"),
    ({"bottom": 5, "fill": "band"}, "取樣範圍"),
    ({"bottom": 5, "fill": "band", "bands": {"bottom": [30, 50]}}, "超出"),
])
def test_canvas_bad_requests_are_400(api, tmp_path, extra, message):
    res = api.post("/api/file/canvas", json={"path": _img(tmp_path), **extra})
    assert res.status_code == 400 and message in res.json()["detail"]


def test_edit_like_measures_the_reference_box_and_passes_a_full_style(api, tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(server.pipeline, "auto_style", lambda rgb, box, old, new: {
        "font": "serif" if box == [10, 10, 50, 30] else "sans", "size": 30.0, "ink": list(box), "erase": list(box)})

    def apply(rgb, edits, cache=None):
        seen["edits"] = edits
        return rgb, [e["style"] for e in edits]
    monkeypatch.setattr(server.pipeline, "apply", apply)
    body = {"path": _img(tmp_path), "output": str(tmp_path / "out.png"), "edits": [
        {"box": [5, 32, 70, 39], "new_text": "新的一行", "like": [10, 10, 50, 30], "style": {"ink": [6, 33, 60, 39]}}]}
    res = api.post("/api/edit", json=body)
    assert res.status_code == 200, res.text
    st = seen["edits"][0]["style"]
    assert st["font"] == "serif" and st["ink"] == [6, 33, 60, 39] and st["erase"] is None
    assert "like" not in seen["edits"][0]
    bad = {**body, "edits": [{**body["edits"][0], "like": [200, 200, 300, 300]}]}
    assert api.post("/api/edit", json=bad).status_code == 400


def test_openapi_lists_every_file_endpoint(api):
    paths = api.get("/openapi.json").json()["paths"]
    for name in ("lines", "region_text", "plan", "measure", "crop", "canvas"):
        assert f"/api/file/{name}" in paths
    assert "/api/edit" in paths

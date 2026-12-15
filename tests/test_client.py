"""tools/editp_client.py: pure helpers, and the command line turning flags into requests (HTTP is covered by the server tests)."""
import sys
from pathlib import Path
from typing import ClassVar

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import editp_client as ec

LINES = [
    {"id": 0, "text": "公務影音簡易剪輯研習班", "box": [0, 0, 10, 10]},
    {"id": 1, "text": "兩天做出一支能發布的宣導矩片。", "box": [0, 20, 10, 30]},
]


def test_exact_match_reports_where_the_text_starts():
    hits = ec.match_lines(LINES, "宣導")
    assert [(h["id"], h["match"], h["start"]) for h in hits] == [(1, "exact", 10)]


def test_a_misread_typo_is_found_as_a_similar_slice():
    hits = ec.match_lines(LINES, "宣導短片")
    assert hits[0]["id"] == 1 and hits[0]["match"] == "fuzzy" and hits[0]["similarity"] == 0.75
    assert ec.replaced_text(hits[0], "宣導短片", "宣導短片") == "兩天做出一支能發布的宣導短片。"
    assert ec.match_lines(LINES, "宣導短片", fuzzy=False) == []


def test_replaced_text_keeps_the_rest_of_the_line():
    hit = ec.match_lines(LINES, "矩片")[0]
    assert ec.replaced_text(hit, "矩片", "短片") == "兩天做出一支能發布的宣導短片。"


def test_unrelated_text_finds_nothing():
    assert ec.match_lines(LINES, "颱風停班") == []


def test_best_window_on_short_text():
    assert ec.best_window("短", "短片")[0] > 0
    assert ec.best_window("", "x") == (0.0, 0)


def test_port_comes_from_config_without_reading_anything_else(tmp_path):
    (tmp_path / "config.json").write_text('{"port": 9100, "api_key": "sk-x"}', encoding="utf-8")
    assert ec._configured_port(tmp_path) == 9100
    (tmp_path / "config.json").write_text("not json", encoding="utf-8")
    assert ec._configured_port(tmp_path) == ec.DEFAULT_PORT


class FakeEditP:
    """Stands in for the HTTP client and keeps the arguments of the last call to each method."""
    calls: ClassVar[dict] = {}

    def __init__(self, root=None):
        self.base = "http://127.0.0.1:0"

    def canvas(self, *args):
        FakeEditP.calls["canvas"] = args
        return {"saved": "out.png"}

    def edit(self, *args):
        FakeEditP.calls["edit"] = args
        return {"saved": "out.png", "edits": []}


def test_canvas_command_turns_band_specs_into_a_band_fill(monkeypatch):
    monkeypatch.setattr(ec, "EditP", FakeEditP)
    assert ec.main(["canvas", "dm.png", "--bottom", "160", "--band", "bottom:3292:3322",
                              "--fit-to", "2480x3508"]) == 0
    assert FakeEditP.calls["canvas"] == ("dm.png", 0, 160, 0, 0, "band", {"bottom": [3292, 3322]}, None,
                                         [2480, 3508], None, None)
    assert ec.main(["canvas", "dm.png", "--fit-like", "orig.png"]) == 0
    assert FakeEditP.calls["canvas"][5:7] == ("mirror", None) and FakeEditP.calls["canvas"][9] == "orig.png"


def test_edit_flags_become_style_and_like(monkeypatch):
    monkeypatch.setattr(ec, "EditP", FakeEditP)
    assert ec.main(["edit", "dm.png", "--box", "1", "2", "30", "40", "--text", "新字",
                              "--like", "5", "6", "70", "80", "--fit-width", "--no-erase", "--valign", "top"]) == 0
    edit = FakeEditP.calls["edit"][1][0]
    assert edit["like"] == [5.0, 6.0, 70.0, 80.0]
    assert edit["style"] == {"fit": "width", "erase": None, "valign": "top"}

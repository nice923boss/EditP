import numpy as np
import pytest
from fastapi.testclient import TestClient

from editp import assistant, config, ocr, server

pytestmark = pytest.mark.skipif(ocr._opencc() is None, reason="opencc not installed")


def _edit(box, new, old="舊字", line_id=None, erase=None):
    return {"box": box, "old_text": old, "new_text": new, "line_id": line_id,
            "style": {"erase": erase or list(box), "ink": list(box)}}


def test_simplified_chars_skip_big5_forms():
    assert ocr.simplified_chars("简易剪辑研习班") == ["简", "辑", "习"]
    assert ocr.simplified_chars("與後台裡") == [] and ocr.simplified_chars("2028年") == []
    assert ocr.traditional("公务影音简易剪辑") == "公務影音簡易剪輯"


def test_sheets_number_and_split_the_changes():
    orig = np.zeros((400, 600, 3), np.uint8)
    result = np.full((400, 600, 3), 255, np.uint8)
    regions = [(n, [10, 10 + 30 * n, 300, 30 + 30 * n]) for n in range(1, 9)]
    out = assistant.sheets(orig, result, regions)
    assert [nums for _, nums in out] == [[1, 2, 3, 4, 5, 6], [7, 8]]
    for sheet, _ in out:
        assert sheet.shape[1] == assistant.SHEET_WIDTH and sheet.shape[0] <= assistant.SHEET_HEIGHT


def test_a_deleted_line_ocr_still_reads_is_not_clean_and_gets_a_wider_box():
    got = assistant._judge(_edit([100, 100, 200, 130], ""), "殘字", {"clean": True, "text_ok": True}, 1000, 1000)
    # half a line height (15 px) sideways, GROW (8 px) up and down
    assert not got["clean"] and got["fix"] == {"box": [85, 92, 215, 138]}
    assert got["problem"]


def test_widening_stops_short_of_the_neighbours():
    edit = {"box": [100, 100, 200, 130], "line_id": 0}
    lines = [{"id": 0, "box": [100, 100, 200, 130]},
             {"id": 1, "box": [40, 100, 95, 130]},     # left neighbour on the same row
             {"id": 2, "box": [90, 133, 210, 160]},    # the line below
             {"id": 3, "box": [120, 102, 180, 128]}]   # another reading under the edit: ignored
    assert assistant.widened(edit, lines, 1000, 1000) == [99, 92, 215, 130]


def test_simplified_new_text_is_fixed_to_traditional():
    got = assistant._judge(_edit([0, 0, 100, 30], "简易剪辑"), "简易剪辑", {"clean": True, "text_ok": True}, 500, 500)
    assert got["fix"] == {"new_text": "簡易剪輯"} and not got["traditional"] and "简" in got["problem"]


def test_ocr_match_passes_even_if_the_model_misreads():
    got = assistant._judge(_edit([0, 0, 100, 30], "2028年1月27日"), "2028年1月27日",
                           {"clean": True, "text_ok": False, "seen": "2023年"}, 500, 500)
    assert got["text_ok"] and not got["problem"] and got["fix"] == {}


def test_a_doubled_mark_ocr_misses_counts_as_leftover():
    edit = _edit([100, 100, 400, 130], "2028 年 1 月 27 日（三）、", old="2027 年 1 月 27 日（三）、")
    got = assistant._judge(edit, "2028年1月27日（三）",  # OCR drops the 、 and so cannot see the second one
                           {"before": "2027 年 1 月 27 日（三）、", "seen": "2028年1月27日（三）、、",
                            "clean": True, "text_ok": True}, 1000, 1000)
    assert not got["clean"] and not got["text_ok"] and "、" in got["problem"] and "box" in got["fix"]
    # a neighbour read in both strips is not leftover
    near = assistant._judge(_edit([0, 0, 100, 30], "聯絡窗口", old="聯終窗口"), "聯絡窗口",
                            {"before": "聯終窗口 翁", "seen": "聯絡窗口 翁", "clean": True, "text_ok": True}, 500, 500)
    assert near["clean"] and near["text_ok"] and near["fix"] == {}


def test_box_stops_growing_at_the_limit():
    lines = [{"id": 0, "box": [100, 100, 200, 130]}]
    grown = [100 - 30, 92, 200 + 30, 138]  # already a line height past the OCR box on each side
    got = assistant._judge({**_edit(grown, "新字"), "line_id": 0}, "新字",
                           {"clean": False, "text_ok": True, "problem": "有殘影"}, 1000, 1000, lines)
    assert "box" not in got["fix"] and "手動" in got["problem"]


def test_a_change_the_original_already_shows_is_dropped():
    edit = _edit([0, 0, 100, 30], "聯繫窗口", old="聯窗口")
    got = assistant._judge(edit, "聯繫窗口", {"before": "聯繫窗口 翁", "seen": "聯繫窗口 翁", "clean": False, "text_ok": True},
                           500, 500, before_ocr="聯繁窗口")
    assert got["fix"] == {"drop": True} and "OCR" in got["problem"]
    # the model echoing the expected text while the OCR of the original clearly reads the old one: kept
    kept = assistant._judge(_edit([0, 0, 100, 30], "2028年", old="2027年"), "2028年",
                            {"before": "2028年", "seen": "2028年", "clean": True, "text_ok": True},
                            500, 500, before_ocr="2027年")
    assert kept["fix"] == {} and not kept["problem"]


LINES = [{"id": 0, "text": "2027年1月27日", "box": [0, 0, 100, 20]},
         {"id": 1, "text": "共14小時", "box": [0, 30, 100, 50]},
         {"id": 2, "text": "公务影音", "box": [0, 60, 100, 80]},
         {"id": 3, "text": "研習日期", "box": [0, 90, 100, 110]}]


def test_remaining_shows_the_result_text_and_drops_flip_flops():
    seen = {}

    def plan(cfg, rgb, lines, instruction, note=""):
        seen.update(lines={ln["id"]: ln["text"] for ln in lines}, note=note)
        return {"edits": [{"id": 0, "new_text": "2027年1月27日"}, {"id": 1, "new_text": "共15小時"},
                          {"id": 3, "new_text": "上課時間"}], "reason": "r", "source": "llm"}

    edits = [{**_edit([0, 0, 100, 20], "2028年1月27日", old="2027年1月27日"), "line_id": 0}]
    extra, suggest, reason = assistant.remaining({}, None, LINES, edits, "年份改成 2028", plan)
    assert seen["lines"][0] == "2028年1月27日" and seen["note"] == assistant.RECHECK_NOTE
    ids = {e["id"]: e for e in extra}
    assert 0 not in ids  # changing the edited line back is not "still to do"
    assert ids[1]["new_text"] == "共15小時"
    assert ids[2] == {"id": 2, "new_text": "公務影音", "why": "簡體字轉繁體"} and reason == "r"
    # 共14小時 to 共15小時 is typo-sized; 研習日期 to 上課時間 rewrites a line the plan left alone
    assert 3 not in ids and suggest == [{"id": 3, "new_text": "上課時間", "why": "AI 覆核建議"}]


def test_check_combines_ocr_review_and_remaining(monkeypatch):
    monkeypatch.setattr(ocr, "read_region", lambda rgb, box: "2028年1月27日" if box[1] < 30 else "")
    orig = np.zeros((200, 300, 3), np.uint8)
    edits = [{**_edit([10, 10, 200, 30], "2028年1月27日", old="2027年1月27日"), "line_id": 0}]
    got = assistant.check({}, orig, orig.copy(), LINES[:2] + LINES[3:], edits, "年份改成 2028",
                          review=lambda cfg, sheet, exp: {1: {"seen": "2028年1月27日", "text_ok": True, "clean": True,
                                                              "traditional": True, "problem": ""}},
                          plan=lambda *a, **k: {"edits": [], "reason": "都改好了", "source": "llm"})
    assert got["passed"] and got["extra"] == [] and got["suggest"] == [] and got["items"][0]["ocr"] == "2028年1月27日"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CONFIG_PATH", tmp_path / "config.json")
    rgb = np.zeros((40, 40, 3), np.uint8)
    monkeypatch.setattr(server, "_state", {
        "path": str(tmp_path / "a.png"), "rgb": rgb, "alpha": None, "key": "k", "lines": LINES, "read": True,
        "erase_cache": {}, "result": None, "version": 0, "results": {}, "saved": [], "rendered": {}})
    return TestClient(server.app, base_url="http://127.0.0.1")


def test_check_needs_the_render_it_names(client, monkeypatch):
    assert client.post("/api/check", json={"version": 3}).status_code == 409
    calls = []
    monkeypatch.setattr(server.assistant, "check", lambda cfg, orig, result, lines, edits, ins: calls.append(edits) or {
        "items": [], "extra": [{"id": 2, "new_text": "公务", "why": "指令還沒做到"}], "reason": "", "passed": False})
    monkeypatch.setattr(server.pipeline, "apply", lambda rgb, edits, cache: (rgb.copy(), [{"erase": e["box"]} for e in edits]))
    v = client.post("/api/render", json={"edits": [{"box": [1, 1, 20, 10], "new_text": "x", "line_id": 0}]}).json()["version"]
    body = client.post("/api/check", json={"version": v, "instruction": "改"}).json()
    assert calls[0][0]["line_id"] == 0 and calls[0][0]["style"] == {"erase": [1, 1, 20, 10]}
    assert body["extra"][0]["new_text"] == "公務" and body["version"] == v


def test_check_corrects_a_misread_line_when_a_change_is_dropped(client, monkeypatch):
    monkeypatch.setattr(server.assistant, "check", lambda cfg, orig, result, lines, edits, ins: {
        "items": [{"fix": {"drop": True}}], "extra": [], "reason": "", "passed": False})
    monkeypatch.setattr(server.pipeline, "apply", lambda rgb, edits, cache: (rgb.copy(), [{} for _ in edits]))
    v = client.post("/api/render", json={"edits": [{"box": [1, 1, 20, 10], "new_text": "研習期間", "line_id": 3}]}).json()["version"]
    body = client.post("/api/check", json={"version": v}).json()
    assert [ln["text"] for ln in body["lines"]][3] == "研習期間"
    assert server._state["lines"][3]["text"] == "研習期間" and server._state["lines"][0]["text"] == "2027年1月27日"


def test_plan_output_is_made_traditional(client, monkeypatch):
    monkeypatch.setattr(server.llm, "plan", lambda cfg, rgb, lines, ins: {
        "edits": [{"id": 2, "new_text": "公务影音简易"}], "reason": "", "source": "llm"})
    body = client.post("/api/plan", json={"instruction": "修正錯字"}).json()
    assert body["edits"] == [{"id": 2, "new_text": "公務影音簡易"}]

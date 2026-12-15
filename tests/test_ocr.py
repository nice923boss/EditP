"""Simplified characters the OCR model reads into traditional text are made traditional; simplified images keep theirs."""
import pytest

from editp import ocr

if ocr._opencc() is None:
    pytest.skip("opencc 未安裝", allow_module_level=True)


def test_simplified_characters_in_a_traditional_image_become_traditional():
    lines = ["公務影音简易剪辑研習班", "終身學习類别：數位科技", "每人带走一支作品與提示词手册", "講師自己寫的剪輯工具"]
    assert ocr.to_traditional(lines) == ["公務影音簡易剪輯研習班", "終身學習類別：數位科技", "每人帶走一支作品與提示詞手冊",
                                         "講師自己寫的剪輯工具"]


def test_phrases_pick_the_right_traditional_character():
    assert ocr.to_traditional(["發佈會：理发與发言"]) == ["發佈會：理髮與發言"]


def test_characters_valid_in_traditional_text_are_kept():
    """台、后、里 are simplified forms but also traditional characters: the line keeps them as read."""
    assert ocr.to_traditional(["臺灣學習：台北后里辑"]) == ["臺灣學習：台北后里輯"]


def test_a_simplified_image_keeps_its_text():
    lines = ["这是简体中文的海报", "发布会时间：明天"]
    assert ocr.to_traditional(lines) == lines


def test_context_decides_for_a_short_region():
    """The box tool reads a few characters; the image's other lines say whether it is a traditional image."""
    assert ocr.to_traditional(["剪辑"]) == ["剪辑"]
    assert ocr.to_traditional(["剪辑"], ["公務影音研習班"]) == ["剪輯"]


def test_text_without_chinese_is_unchanged():
    assert ocr.to_traditional(["2028年1月27日（三）", "Claude"]) == ["2028年1月27日（三）", "Claude"]

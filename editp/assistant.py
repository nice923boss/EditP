"""AI assistant check of a render: is each changed line the right text, erased cleanly, traditional Chinese, and is
anything the instruction asked for still missing. Returns the fixes the page applies before rendering again."""
import difflib
import re
from collections import Counter
import unicodedata

import numpy as np
from PIL import Image, ImageDraw

from . import llm, ocr, render
from .geometry import pad_box, union_box

SHEET_WIDTH = 1200  # px; the sheet stays under llm.MAX_SIDE so the model sees it unscaled
SHEET_HEIGHT = 1600
SHEET_ITEMS = 6  # changes judged per LLM call
TEXT_HEIGHT = 64  # px a line's box is scaled to on the sheet: small text gets enlarged
LABEL_HEIGHT = 30
GAP = 14
REGION_PAD = 12  # px of the surroundings shown above and below each change
REGION_SIDE = 1.0  # line heights shown left and right: an OCR box often stops short of a last 、 or 」 left behind
GROW = 8  # px a box grows by vertically when the old text was not erased cleanly
WIDEN = 0.5  # line heights it grows by sideways (where a cut-off character sits), stopping short of other lines
WIDEN_MAX = 1.2  # line heights past the OCR box; beyond this the change is reported instead
NEIGHBOUR_GAP = 4  # px kept clear of another line's box
TYPO_SIZE = 2  # characters: a recheck may change a line the plan left alone by this much on its own (a year, a typo)
OCR_MATCH = 0.85
BG = (40, 40, 40)
LABEL = (255, 220, 90)

RECHECK_NOTE = ("注意：這張圖已經照指令修改過一次，上面的文字清單是修改後圖上的文字。"
                "只列出還沒照指令改好、或改錯的行；已經改好的行不要再列，也不要把改過的行改回原本的樣子。")


def _norm(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


def similar(a: str, b: str) -> float:
    a, b = _norm(a), _norm(b)
    return 1.0 if a == b else difflib.SequenceMatcher(None, a, b).ratio()


def _crop(rgb: np.ndarray, box: list[int], scale: float) -> Image.Image:
    img = Image.fromarray(rgb[box[1]:box[3], box[0]:box[2]])
    return img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.LANCZOS)


def _block(orig: np.ndarray, result: np.ndarray, region: list[int], n: int) -> Image.Image:
    """'#n 修改前' over the region of the original, '#n 修改後' over the same region of the result."""
    rh, rw = region[3] - region[1], region[2] - region[0]
    scale = min(max(TEXT_HEIGHT / max(rh, 1), 0.3), 4.0, (SHEET_WIDTH - 8) / max(rw, 1))
    before, after = _crop(orig, region, scale), _crop(result, region, scale)
    font = render.get_font("sans", 20, 700)
    out = Image.new("RGB", (SHEET_WIDTH, 2 * (LABEL_HEIGHT + before.height) + 4), BG)
    draw = ImageDraw.Draw(out)
    y = 0
    for label, img in ((f"#{n} 修改前", before), (f"#{n} 修改後", after)):
        draw.text((4, y + 4), label, fill=LABEL, font=font)
        out.paste(img, (4, y + LABEL_HEIGHT))
        y += LABEL_HEIGHT + img.height + 4
    return out


def sheets(orig: np.ndarray, result: np.ndarray, regions: list[tuple[int, list[int]]]) -> list[tuple[np.ndarray, list[int]]]:
    """Before/after blocks of the regions [(n, box)] stacked into sheets of at most SHEET_ITEMS each and
    SHEET_HEIGHT tall; returns [(sheet, [n, ...])]."""
    out, blocks = [], []

    def flush() -> None:
        if not blocks:
            return
        height = sum(b.height for _, b in blocks) + GAP * (len(blocks) - 1)
        sheet = Image.new("RGB", (SHEET_WIDTH, height), (90, 90, 90))
        y = 0
        for _, b in blocks:
            sheet.paste(b, (0, y))
            y += b.height + GAP
        out.append((np.array(sheet), [n for n, _ in blocks]))
        blocks.clear()

    for n, region in regions:
        block = _block(orig, result, region, n)
        used = sum(b.height + GAP for _, b in blocks)
        if blocks and (len(blocks) >= SHEET_ITEMS or used + block.height > SHEET_HEIGHT):
            flush()
        blocks.append((n, block))
    flush()
    return out


def _own_box(edit: dict, w: int, h: int) -> list[int]:
    """The change and what it erased, padded: where OCR re-reads it without picking up the neighbours."""
    erase = (edit.get("style") or {}).get("erase")
    return pad_box(union_box(edit["box"], erase) if erase else list(edit["box"]), REGION_PAD, w, h)


def _region(edit: dict, w: int, h: int) -> list[int]:
    """What the model is shown: the change with a line height of its surroundings on each side."""
    erase = (edit.get("style") or {}).get("erase")
    box = union_box(edit["box"], erase) if erase else list(edit["box"])
    side = round((box[3] - box[1]) * REGION_SIDE)
    return [max(0, box[0] - side), max(0, box[1] - REGION_PAD), min(w, box[2] + side), min(h, box[3] + REGION_PAD)]


def _overlap(a: float, b: float, c: float, d: float) -> bool:
    return min(b, d) > max(a, c)


def widened(edit: dict, lines: list[dict], w: int, h: int) -> list[int] | None:
    """The edit's box grown WIDEN line heights sideways and GROW px up and down, stopping NEIGHBOUR_GAP short of
    other lines, so the next render measures and erases the whole old text (a cut-off 、 included). None when it
    cannot grow, or would pass WIDEN_MAX line heights beyond the line's OCR box."""
    box = [int(v) for v in edit["box"]]
    bh = box[3] - box[1]
    step = max(GROW, round(bh * WIDEN))
    x0, y0, x1, y1 = box[0] - step, box[1] - GROW, box[2] + step, box[3] + GROW
    origin = box
    for ln in lines:
        b = ln["box"]
        if ln.get("id") is not None and ln.get("id") == edit.get("line_id"):
            origin = b
            continue
        if _overlap(b[0], b[2], box[0], box[2]) and _overlap(b[1], b[3], box[1], box[3]):
            continue  # a line under the edit itself (another reading of the same text)
        if _overlap(b[1], b[3], box[1], box[3]):  # same row: left or right neighbour
            if b[2] <= box[0]:
                x0 = max(x0, b[2] + NEIGHBOUR_GAP)
            elif b[0] >= box[2]:
                x1 = min(x1, b[0] - NEIGHBOUR_GAP)
        elif _overlap(b[0], b[2], box[0], box[2]):  # above or below
            if b[3] <= box[1]:
                y0 = max(y0, b[3] + NEIGHBOUR_GAP)
            elif b[1] >= box[3]:
                y1 = min(y1, b[1] - NEIGHBOUR_GAP)
    new = [max(0, min(x0, box[0])), max(0, min(y0, box[1])), min(w, max(x1, box[2])), min(h, max(y1, box[3]))]
    limit = WIDEN_MAX * (origin[3] - origin[1])
    if new == box or max(origin[0] - new[0], new[2] - origin[2]) > limit:
        return None
    return new


def _distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def already_there(edit: dict, before_seen: str, before_ocr: str) -> bool:
    """The original already shows new_text: the model reads it in the before strip, and the OCR of the original
    is no closer to the old text than to the new one (so the model is not just echoing the expected text).
    The old text was an OCR misreading (聯繫窗口 read as 聯窗口) and the change would only damage the image."""
    new, old, before = _norm(edit["new_text"]), _norm(edit.get("old_text", "")), _norm(before_seen)
    # the strip shows some of the neighbours too, so the reading may hold more than the line
    if not new or new == old or new not in before or (old and old in before):
        return False
    seen = _norm(before_ocr)
    return _distance(seen, new) <= _distance(seen, old)


def leftover(edit: dict, before_seen: str, seen: str) -> str:
    """Characters the model reads after the change beyond the new text and the neighbours it also read before
    (the before reading less the old text): an old 、 the OCR box cut off and so was never erased. OCR misses
    lone punctuation, so this comes from the model alone."""
    context = Counter(_norm(before_seen)) - Counter(_norm(edit.get("old_text", "")))
    extra = Counter(_norm(seen)) - Counter(_norm(edit["new_text"])) - context
    return "".join(extra.elements())


def _judge(edit: dict, read: str, verdict: dict | None, w: int, h: int, lines: list[dict] = (),
           before_ocr: str = "") -> dict:
    new = edit["new_text"]
    v = verdict or {}
    if already_there(edit, v.get("before", ""), before_ocr):
        return {"expected": new, "seen": v.get("seen", ""), "ocr": read, "text_ok": False, "clean": False,
                "traditional": True, "problem": f"原圖本來就是「{new}」，是 OCR 看錯，已撤銷這項修改",
                "fix": {"drop": True}, "judged": True}
    deleting = not new.strip()
    ocr_ok = not _norm(read) if deleting else similar(read, new) >= OCR_MATCH
    # OCR overrules the model only when it reads exactly the new text: it drops lone punctuation (a doubled 、)
    ocr_exact = deleting and ocr_ok or not deleting and _norm(read) == _norm(new)
    extra = leftover(edit, v.get("before", ""), v.get("seen", "")) if verdict else ""
    if ocr_exact:  # what OCR reads is right, so only what it cannot see counts: punctuation
        extra = "".join(c for c in extra if unicodedata.category(c).startswith("P"))
    text_ok = not extra and (ocr_exact or bool(v.get("text_ok", ocr_ok)))
    # a deleted line OCR still reads text in was not erased, whatever the model says
    clean = bool(v.get("clean", True)) and (ocr_ok or not deleting) and not extra
    simplified = ocr.simplified_chars(new)  # the renderer draws new_text exactly, so this is what is on the image
    problems = []
    if simplified:
        problems.append(f"有簡體字「{''.join(simplified)}」")
    if extra:
        problems.append(f"舊字沒擦乾淨，多出「{extra}」")
    if not clean:
        problems.append(v.get("problem") or "舊字沒有擦乾淨")
    if not text_ok:
        seen = v.get("seen", read)
        problems.append(f"畫出來的字看起來是「{seen}」，不是「{new}」" if seen and not deleting else
                        (v.get("problem") or "文字和預期不同"))
    fix = {}
    if simplified:
        fix["new_text"] = ocr.traditional(new)
    if not clean:
        grown = widened(edit, lines, w, h)
        if grown:
            fix["box"] = grown  # measured and erased again over the larger box
        else:
            problems.append("擦除範圍已經放到最大，請手動框選殘影再擦一次")
    return {"expected": new, "seen": v.get("seen", ""), "ocr": read, "text_ok": text_ok, "clean": clean,
            "traditional": not simplified, "problem": "；".join(dict.fromkeys(problems)), "fix": fix,
            "judged": verdict is not None}


def _lines_after(lines: list[dict], edits: list[dict]) -> tuple[list[dict], dict[int, dict]]:
    """The lines as the result shows them (edited text in, deleted lines out) and the edit of each edited line id."""
    by_line = {e["line_id"]: e for e in edits if e.get("line_id") is not None}
    after = []
    for ln in lines:
        e = by_line.get(ln["id"])
        text = e["new_text"] if e else ln["text"]
        if text.strip():
            after.append({**ln, "text": text})
    return after, by_line


def remaining(cfg: dict, result: np.ndarray, lines: list[dict], edits: list[dict], instruction: str,
              plan=None) -> tuple[list[dict], list[dict], str]:
    """(extra, suggest, reason). extra: edits [{id, new_text, why}] the result still needs: what the instruction
    asked for and the model finds undone, then lines of a traditional-Chinese image left with simplified characters.
    suggest: larger rewrites of lines the plan saw and left alone; a second opinion that contradicts the first is
    as likely a rewording as a fix (提示詞 to 指令), so it is reported, not applied."""
    after, by_line = _lines_after(lines, edits)
    out: dict[int, dict] = {}
    suggest: list[dict] = []
    reason = ""
    if instruction.strip():
        got = (plan or llm.plan)(cfg, result, after, instruction, note=RECHECK_NOTE)
        reason = got.get("reason", "")
        for e in got["edits"]:
            prev = by_line.get(e["id"])
            if prev and _norm(e["new_text"]) == _norm(prev.get("old_text", "")):
                continue  # the model flip-flopping back to the original text
            line = next((ln for ln in lines if ln["id"] == e["id"]), None)
            if not prev and line and _distance(_norm(line["text"]), _norm(e["new_text"])) > TYPO_SIZE:
                suggest.append({"id": e["id"], "new_text": e["new_text"], "why": "AI 覆核建議"})
                continue
            out[e["id"]] = {"id": e["id"], "new_text": e["new_text"], "why": "指令還沒做到"}
    texts = [ln["text"] for ln in after]
    for ln, fixed in zip(after, ocr.to_traditional(texts, texts)):
        if fixed != ln["text"] and ln["id"] not in out:
            out[ln["id"]] = {"id": ln["id"], "new_text": fixed, "why": "簡體字轉繁體"}
    return list(out.values()), [s for s in suggest if s["id"] not in out], reason


def check(cfg: dict, orig: np.ndarray, result: np.ndarray, lines: list[dict], edits: list[dict], instruction: str,
          review=None, plan=None) -> dict:
    """edits: [{box, old_text, new_text, style (the full style the render used), line_id}] as rendered into result.

    Returns {items: [per edit: expected, seen, ocr, text_ok, clean, traditional, problem, fix], extra: [{id, new_text,
    why}], suggest (same shape, not to apply on its own), reason, passed}. fix may hold new_text (made traditional), box (grown: measure and erase again over it)
    or drop (the original already shows new_text; the line's reading was wrong)."""
    h, w = orig.shape[:2]
    regions = [_region(e, w, h) for e in edits]
    reads = [ocr.read_region(result, _own_box(e, w, h)) for e in edits]
    verdicts: dict[int, dict] = {}
    for sheet, numbers in sheets(orig, result, [(i + 1, r) for i, r in enumerate(regions)]):
        verdicts.update((review or llm.review)(cfg, sheet, [(n, edits[n - 1]["new_text"], reads[n - 1]) for n in numbers]))
    items = [_judge(e, read, verdicts.get(i + 1), w, h, lines,
                    ocr.read_region(orig, e["box"]) if _norm((verdicts.get(i + 1) or {}).get("before", "")) else "")
             for i, (e, read) in enumerate(zip(edits, reads))]
    extra, suggest, reason = remaining(cfg, result, lines, edits, instruction, plan)
    passed = not extra and all(not it["problem"] for it in items)
    return {"items": items, "extra": extra, "suggest": suggest, "reason": reason, "passed": passed}

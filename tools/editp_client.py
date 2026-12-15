"""Client for the EditP local HTTP API: read, fix and replace text in images. Standard library only.

EditP listens on 127.0.0.1 (port from config.json, default 8793, or one of the next 9 when taken).
This client finds it, starts it in the background (no browser window) when it is not running, and
calls the stateless path-based endpoints, so the image open in the user's UI is never touched.
Full API reference: docs/API.md.

    from editp_client import EditP
    ep = EditP()
    hits = ep.find("D:/dm.png", "矩片")                     # lines whose text contains it
    ep.replace("D:/dm.png", "矩片", "短片", apply=True)      # redraw that line, save D:/dm_edited.png
    ep.crop("D:/dm.png", hits[0]["box"], compare="D:/dm_edited.png", scale=2)

Command line (run with --help for each command):

    python tools/editp_client.py status
    python tools/editp_client.py lines IMG [--proofread]
    python tools/editp_client.py find IMG TEXT
    python tools/editp_client.py region IMG X1 Y1 X2 Y2
    python tools/editp_client.py plan IMG "把「A」改成「B」"
    python tools/editp_client.py measure IMG X1 Y1 X2 Y2 [--old TEXT] [--new TEXT]
    python tools/editp_client.py replace IMG OLD NEW [--apply] [-o OUT]
    python tools/editp_client.py edit IMG --box X1 Y1 X2 Y2 --text NEW [--box ... --text ...] [-o OUT]
        [--like X1 Y1 X2 Y2] [--fit-width] [--valign top] [--no-erase] [--erase-row] [--style JSON]
        [--edits-file F] [--instruction TEXT] [--dry-run]
    python tools/editp_client.py crop IMG X1 Y1 X2 Y2 [--compare IMG2 [--compare-box ...]] [--scale 2] [-o OUT]
    python tools/editp_client.py canvas IMG [--bottom N] [--band bottom:Y1:Y2] [--fit-like IMG0] [-o OUT]
    python tools/editp_client.py open IMG

EditP folder: $EDITP_ROOT, else the folder this file sits in when it is <editp>/tools, else the owner's default.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_PORT = 8793
PORT_TRIES = 10  # same as app.py: the configured port and the next ones
START_TIMEOUT = 90  # seconds; the first start loads OCR and the eraser
FUZZY_MIN = 0.5  # similarity below which find() does not offer a line as a likely misreading


def _is_editp(folder: Path) -> bool:
    return (folder / "editp" / "server.py").is_file() and (folder / "app.py").is_file()


def _default_root() -> Path:
    if os.environ.get("EDITP_ROOT"):
        return Path(os.environ["EDITP_ROOT"])
    here = Path(__file__).resolve().parent.parent
    return here if _is_editp(here) else Path(r"F:\AI Project\EditP")


DEFAULT_ROOT = _default_root()


class EditPError(RuntimeError):
    """EditP answered with an error, or could not be reached or started."""


def _configured_port(root: Path) -> int:
    """Only the port is read from config.json (the file also holds the LLM key)."""
    try:
        port = int(json.loads((root / "config.json").read_text(encoding="utf-8")).get("port", DEFAULT_PORT))
    except (OSError, ValueError, TypeError):
        return DEFAULT_PORT
    return port if 1024 <= port <= 65535 else DEFAULT_PORT


def _get_json(url: str, timeout: float) -> dict | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except (OSError, ValueError):
        return None


def best_window(text: str, target: str) -> tuple[float, int]:
    """(similarity, start) of the slice of text, len(target) long, that is most like target."""
    n = len(target)
    if not n or not text:
        return 0.0, 0
    if len(text) <= n:
        return difflib.SequenceMatcher(None, text, target).ratio(), 0
    return max((difflib.SequenceMatcher(None, text[i:i + n], target).ratio(), i) for i in range(len(text) - n + 1))


def match_lines(lines: list[dict], text: str, fuzzy: bool = True) -> list[dict]:
    """Lines containing text ("exact"), else lines with a similar slice ("fuzzy", best first): OCR may
    have read a typo as a different character, so an exact search can miss the very line to fix."""
    exact = [{**ln, "match": "exact", "start": ln["text"].index(text), "similarity": 1.0}
             for ln in lines if text and text in ln["text"]]
    if exact or not fuzzy:
        return exact
    near = []
    for ln in lines:
        ratio, start = best_window(ln["text"], text)
        if ratio >= FUZZY_MIN:
            near.append({**ln, "match": "fuzzy", "start": start, "similarity": round(ratio, 2)})
    return sorted(near, key=lambda ln: -ln["similarity"])


def replaced_text(line: dict, old: str, new: str) -> str:
    """The whole line's new text: the matched slice of the line swapped for new."""
    start = line["start"]
    return line["text"][:start] + new + line["text"][start + len(old):]


class EditP:
    def __init__(self, root: str | Path | None = None, start: bool = True):
        self.root = Path(root) if root else DEFAULT_ROOT
        self.base = self._find() or (self._start() if start else None)
        if not self.base:
            raise EditPError("EditP 沒有在執行")

    def _find(self) -> str | None:
        wanted = _configured_port(self.root)
        for port in range(wanted, wanted + PORT_TRIES):
            body = _get_json(f"http://127.0.0.1:{port}/api/health", 1.5)
            if body and body.get("app") == "editp":
                return f"http://127.0.0.1:{port}"
        return None

    def _start(self) -> str:
        if not _is_editp(self.root):
            raise EditPError(f"找不到 EditP 資料夾：{self.root}（可設定環境變數 EDITP_ROOT）")
        exe = self.root / "pythonw_editp.exe"
        cmd = [str(exe), str(self.root / "launcher.py")] if exe.is_file() else [sys.executable, str(self.root / "app.py")]
        flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        subprocess.Popen(cmd + ["--no-browser"], cwd=self.root, creationflags=flags, close_fds=True,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.time() + START_TIMEOUT
        while time.time() < deadline:
            time.sleep(1)
            found = self._find()
            if found:
                return found
        log = Path.home() / ".editp" / "app.log"
        raise EditPError(f"EditP {START_TIMEOUT} 秒內沒有啟動，請看記錄檔 {log}")

    def call(self, method: str, path: str, body: dict | None = None, timeout: float = 900) -> dict:
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(self.base + path, data=data, method=method,
                                     headers={"Content-Type": "application/json; charset=utf-8"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            try:
                detail = json.loads(e.read().decode("utf-8")).get("detail", "")
            except ValueError:
                detail = ""
            raise EditPError(f"{e.code} {detail or e.reason}") from None
        except urllib.error.URLError as e:
            raise EditPError(f"連不上 EditP（{self.base}）：{e.reason}") from None

    # ---- server info ----
    def health(self) -> dict:
        return self.call("GET", "/api/health")

    def fonts(self) -> dict:
        return self.call("GET", "/api/fonts")["fonts"]

    def config(self) -> dict:
        return self.call("GET", "/api/config")  # the key comes back masked

    # ---- stateless, by path ----
    def lines(self, path: str, proofread: bool = False) -> dict:
        return self.call("POST", "/api/file/lines", {"path": str(path), "proofread": proofread})

    def find(self, path: str, text: str, proofread: bool = False, fuzzy: bool = True) -> list[dict]:
        return match_lines(self.lines(path, proofread)["lines"], text, fuzzy)

    def region_text(self, path: str, box: list[float]) -> dict:
        return self.call("POST", "/api/file/region_text", {"path": str(path), "box": list(box)})

    def plan(self, path: str, instruction: str) -> dict:
        return self.call("POST", "/api/file/plan", {"path": str(path), "instruction": instruction})

    def measure(self, path: str, edits: list[dict]) -> list[dict]:
        return self.call("POST", "/api/file/measure", {"path": str(path), "edits": edits})["styles"]

    def edit(self, path: str, edits: list[dict] | None = None, instruction: str | None = None,
             output: str | None = None, dry_run: bool = False) -> dict:
        body = {"path": str(path), "edits": edits, "instruction": instruction, "output": output, "dry_run": dry_run}
        return self.call("POST", "/api/edit", {k: v for k, v in body.items() if v is not None})

    def replace(self, path: str, old: str, new: str, proofread: bool = False, apply: bool = False,
                output: str | None = None, line_text: str | None = None) -> dict:
        """Swap old for new inside the one line that contains it and redraw that whole line.
        line_text overrides the OCR reading of the line (use it when OCR misread other characters)."""
        hits = self.find(path, old, proofread)
        if not hits:
            raise EditPError(f"找不到含「{old}」的文字行，用 lines 看全部的行，或加 --proofread 讓 LLM 校正")
        exact = [h for h in hits if h["match"] == "exact"]
        if len(exact) > 1:
            raise EditPError(f"有 {len(exact)} 行含「{old}」，請改用 edit 指定框：{[h['box'] for h in exact]}")
        line = hits[0]
        if line_text is not None and old not in line_text:
            raise EditPError(f"--line-text 裡沒有「{old}」")
        base = {**line, "text": line_text, "start": line_text.index(old)} if line_text else line
        new_line = replaced_text(base, old, new)
        edit = {"box": line["box"], "old_text": base["text"], "new_text": new_line}
        plan = {"line": {k: line[k] for k in ("id", "box", "text", "match", "similarity")}, "edit": edit, "saved": None}
        if apply:
            done = self.edit(path, [edit], output=output)
            plan["saved"] = done["saved"]
            plan["style"] = done["edits"][0].get("style") if done["edits"] else None
        return plan

    def crop(self, path: str, box: list[float], pad: int = 24, scale: float = 1.0, compare: str | None = None,
             output: str | None = None, compare_box: list[float] | None = None) -> dict:
        """compare_box: the region in the compare image, when it differs (the canvas was extended or fitted)."""
        body = {"path": str(path), "box": list(box), "pad": pad, "scale": scale, "compare": compare, "output": output,
                "compare_box": list(compare_box) if compare_box else None}
        return self.call("POST", "/api/file/crop", {k: v for k, v in body.items() if v is not None})

    def canvas(self, path: str, top: int = 0, bottom: int = 0, left: int = 0, right: int = 0, fill: str = "mirror",
               bands: dict | None = None, color: str | None = None, fit_to: list[int] | None = None,
               fit_like: str | None = None, output: str | None = None) -> dict:
        """Grow the image past its edges, then optionally fit it into fit_to [w, h] or the size of fit_like.
        The answer's scale, dx, dy map an input point (x, y) to (x * scale + dx, y * scale + dy)."""
        body = {"path": str(path), "top": top, "bottom": bottom, "left": left, "right": right, "fill": fill,
                "bands": bands, "color": color, "fit_to": fit_to, "fit_like": fit_like, "output": output}
        return self.call("POST", "/api/file/canvas", {k: v for k, v in body.items() if v is not None})

    # ---- the user's UI ----
    def ui_open(self, path: str) -> dict:
        """Open the image in the EditP page the user sees (replaces what it had open)."""
        return self.call("POST", "/api/open", {"path": str(path)})


def _print(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=1))


def _print_lines(lines: list[dict]) -> None:
    for ln in lines:
        tag = f" ({ln['match']} {ln['similarity']})" if "match" in ln else ""
        flag = " [亂碼]" if ln.get("garbled") else ""
        print(f"{ln['id']:>3}  {ln['box']}  {ln.get('score', 0):.2f}  {ln['text']}{flag}{tag}")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="editp_client", description="EditP 圖片改字 API 用戶端")
    ap.add_argument("--root", help="EditP 資料夾（預設自動判斷）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="版本、擦除引擎、字型、LLM 設定（Key 遮蔽）")
    p = sub.add_parser("lines", help="列出所有文字行與框")
    p.add_argument("image")
    p.add_argument("--proofread", action="store_true", help="讓 LLM 校正 OCR（較慢，有快取）")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("find", help="找含某段文字的行（找不到時列出相似的行）")
    p.add_argument("image")
    p.add_argument("text")
    p.add_argument("--proofread", action="store_true")
    p = sub.add_parser("region", help="辨識一個框裡的字")
    p.add_argument("image")
    p.add_argument("box", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"))
    p = sub.add_parser("plan", help="自然語言指令轉成修改清單（不畫圖）")
    p.add_argument("image")
    p.add_argument("instruction")
    p = sub.add_parser("measure", help="量測框內文字的樣式（字型、大小、顏色、描邊、陰影）")
    p.add_argument("image")
    p.add_argument("box", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"))
    p.add_argument("--old", default="", help="框內現在的字（省略時用 OCR）")
    p.add_argument("--new", help="要畫的新字，字型也會對它比對")
    p = sub.add_parser("replace", help="把某段字換掉，重畫整行（預設只預覽，加 --apply 才存檔）")
    p.add_argument("image")
    p.add_argument("old")
    p.add_argument("new")
    p.add_argument("--line-text", help="整行正確的現有文字（OCR 讀錯其他字時用）")
    p.add_argument("--proofread", action="store_true")
    p.add_argument("--apply", action="store_true")
    p.add_argument("-o", "--output")
    p = sub.add_parser("edit", help="用框座標改字，或給自然語言指令")
    p.add_argument("image")
    p.add_argument("--box", nargs=4, type=float, action="append", default=[], metavar=("X1", "Y1", "X2", "Y2"))
    p.add_argument("--text", action="append", default=[], help="每個 --box 對應一個新文字，空字串＝擦掉")
    p.add_argument("--old", action="append", default=[], help="每個 --box 框內現在的字（可省略）")
    p.add_argument("--edits-file", help="JSON 檔：[{box, new_text, old_text?, style?}]")
    p.add_argument("--style", help='套到每個 --box 的樣式覆寫 JSON，例如 \'{"weight": 700}\'（沒給 ink 時合併到量測值上）')
    p.add_argument("--erase-row", action="store_true", help="擦除時遮住整行左右的鄰字當背景，只寫回框內（改行內單字用）")
    p.add_argument("--like", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"),
                   help="沿用這個框裡文字的樣式（字型、大小、顏色、效果）；被裁切或量不準的行用")
    p.add_argument("--fit-width", action="store_true", help="字級依寬度定：新字的墨跡寬度等於原墨跡寬，可放大")
    p.add_argument("--no-erase", action="store_true", help="不擦除，直接把字畫上去（空白處加字）")
    p.add_argument("--valign", choices=("top", "center", "bottom"),
                   help="新字墨跡對齊 ink 框的上緣、中心（預設）或下緣；被裁切的行用 top")
    p.add_argument("--instruction")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("-o", "--output")
    p = sub.add_parser("crop", help="把一塊區域存成 PNG 放大檢查；--compare 上下對照修改前後")
    p.add_argument("image")
    p.add_argument("box", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"))
    p.add_argument("--pad", type=int, default=24)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--compare")
    p.add_argument("--compare-box", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"),
                   help="對照圖裡的區域（畫布延伸或縮放過時用）；預設同一個框")
    p.add_argument("-o", "--output")
    p = sub.add_parser("canvas", help="畫布往外延伸（字被邊緣裁切時），可再縮回原尺寸")
    p.add_argument("image")
    for side, word in (("top", "上"), ("bottom", "下"), ("left", "左"), ("right", "右")):
        p.add_argument(f"--{side}", type=int, default=0, help=f"往{word}延伸幾 px")
    p.add_argument("--fill", choices=("mirror", "band", "color"), default=None,
                   help="mirror＝邊緣鏡像（預設）；band＝重複指定的乾淨區帶；color＝單色")
    p.add_argument("--band", action="append", default=[], metavar="SIDE:FROM:TO",
                   help="取樣區帶，例如 bottom:3292:3322（上下延伸給列，左右給欄）；給了就用 band")
    p.add_argument("--color", help="#rrggbb（fill=color）；預設取該邊的中位色")
    p.add_argument("--fit-to", metavar="WxH", help="延伸後等比縮放並鏡像補邊到這個尺寸，例如 2480x3508")
    p.add_argument("--fit-like", metavar="IMG", help="縮回這張圖的尺寸（通常是原圖）")
    p.add_argument("-o", "--output")
    p = sub.add_parser("open", help="在使用者的 EditP 網頁開啟這張圖")
    p.add_argument("image")
    args = ap.parse_args(argv)

    try:
        ep = EditP(args.root)
        if args.cmd == "status":
            _print({"url": ep.base, **ep.health(), "fonts": ep.fonts(), "llm": ep.config()})
        elif args.cmd == "lines":
            body = ep.lines(args.image, args.proofread)
            if args.json:
                _print(body)
            else:
                print(f"{body['name']}  {body['width']}×{body['height']}  {len(body['lines'])} 行"
                      f"{'（LLM 校正）' if body['read'] else '（OCR）'}")
                _print_lines(body["lines"])
        elif args.cmd == "find":
            hits = ep.find(args.image, args.text, args.proofread)
            if not hits:
                print(f"沒有含「{args.text}」或相似的行")
                return 1
            _print_lines(hits)
        elif args.cmd == "region":
            _print(ep.region_text(args.image, args.box))
        elif args.cmd == "plan":
            _print(ep.plan(args.image, args.instruction))
        elif args.cmd == "measure":
            _print(ep.measure(args.image, [{"box": args.box, "old_text": args.old, "new_text": args.new}]))
        elif args.cmd == "replace":
            _print(ep.replace(args.image, args.old, args.new, args.proofread, args.apply, args.output, args.line_text))
        elif args.cmd == "edit":
            edits = json.loads(Path(args.edits_file).read_text(encoding="utf-8")) if args.edits_file else []
            if len(args.box) != len(args.text):
                ap.error("每個 --box 要配一個 --text")
            olds = args.old + [""] * (len(args.box) - len(args.old))
            style = {**(json.loads(args.style) if args.style else {}), **({"erase_row": True} if args.erase_row else {}),
                     **({"fit": "width"} if args.fit_width else {}), **({"erase": None} if args.no_erase else {}),
                     **({"valign": args.valign} if args.valign else {})}
            edits += [{"box": b, "new_text": t, "old_text": o, **({"style": style} if style else {}),
                       **({"like": args.like} if args.like else {})}
                      for b, t, o in zip(args.box, args.text, olds)]
            if not edits and not args.instruction:
                ap.error("要給 --box/--text、--edits-file 或 --instruction")
            out = ep.edit(args.image, edits or None, args.instruction, args.output, args.dry_run)
            if not args.dry_run:
                out.pop("lines", None)
            _print(out)
        elif args.cmd == "crop":
            _print(ep.crop(args.image, args.box, args.pad, args.scale, args.compare, args.output, args.compare_box))
        elif args.cmd == "canvas":
            try:
                bands = {side: [int(a), int(b)] for side, a, b in (spec.split(":") for spec in args.band)}
            except ValueError:
                ap.error("--band 要寫成 SIDE:FROM:TO，例如 bottom:3292:3322")
            try:
                fit_to = [int(v) for v in args.fit_to.lower().split("x")] if args.fit_to else None
            except ValueError:
                ap.error("--fit-to 要寫成 WxH，例如 2480x3508")
            if fit_to is not None and len(fit_to) != 2:
                ap.error("--fit-to 要寫成 WxH，例如 2480x3508")
            fill = args.fill or ("band" if bands else "mirror")
            _print(ep.canvas(args.image, args.top, args.bottom, args.left, args.right, fill, bands or None,
                             args.color, fit_to, args.fit_like, args.output))
        elif args.cmd == "open":
            body = ep.ui_open(args.image)
            print(f"已在 EditP 網頁開啟 {body['name']}：{ep.base}")
    except EditPError as e:
        print(f"錯誤：{e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

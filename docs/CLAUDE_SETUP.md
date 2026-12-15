# 讓 Claude 直接用 EditP 改字

Claude Code 透過 `tools/editp_client.py` 呼叫 EditP 的 HTTP API：讀圖、找字、量樣式、改字、延伸畫布、裁切對照。用戶端只用 Python 標準函式庫，伺服器沒開時會在背景自動啟動（不開瀏覽器）。

## 一次性設定

1. 照 README 安裝 EditP（`install.bat`）。
2. 把 SKILL 複製到 Claude 的技能資料夾：

   ```powershell
   Copy-Item -Recurse -Force "F:\AI Project\EditP\claude\skills\editp-text-fix" "$env:USERPROFILE\.claude\skills\"
   ```

3. EditP 不在 `F:\AI Project\EditP` 時，設定環境變數 `EDITP_ROOT` 指向它的資料夾，或每次加 `--root`。

之後對 Claude 說「用 EditP 把這張圖的『矩片』改成『短片』」之類的話，它會載入 `editp-text-fix` 照流程做。

## 指令速查

在 EditP 資料夾執行（Windows 終端機先設 `PYTHONIOENCODING=utf-8`，中文才不會亂碼）：

| 指令 | 用途 |
|---|---|
| `status` | 版本、擦除引擎、字型、LLM 設定（Key 遮蔽） |
| `lines IMG [--proofread]` | 列出所有文字行與框 |
| `find IMG TEXT` | 找含某段字的行，找不到時列相似的行 |
| `region IMG X1 Y1 X2 Y2` | 辨識一個框裡的字 |
| `plan IMG 指令` | 自然語言轉修改清單（不畫圖） |
| `measure IMG X1 Y1 X2 Y2 [--old] [--new]` | 量測樣式 |
| `replace IMG OLD NEW [--apply]` | 換掉某段字並重畫整行；不加 `--apply` 只預覽 |
| `edit IMG --box ... --text ...` | 用框座標改字；可加 `--erase-row`、`--like`、`--fit-width`、`--valign`、`--no-erase`、`--style JSON`、`--edits-file`、`--instruction`、`--dry-run` |
| `crop IMG X1 Y1 X2 Y2 [--compare IMG2] [--compare-box ...] [--scale 2]` | 存放大圖或修改前後對照 |
| `canvas IMG [--bottom N] [--band bottom:Y1:Y2] [--fit-like IMG0]` | 延伸畫布、縮回原尺寸 |
| `open IMG` | 在使用者的 EditP 網頁開啟這張圖 |

範例：

```powershell
$env:PYTHONIOENCODING = "utf-8"; python tools/editp_client.py find "D:\dm.png" "矩片"
```

```powershell
python tools/editp_client.py replace "D:\dm.png" "矩片" "短片" --apply -o "D:\dm_fixed.png"
```

```powershell
python tools/editp_client.py crop "D:\dm.png" 120 880 1400 960 --scale 2 --compare "D:\dm_fixed.png"
```

Python 內也能直接用：

```python
import sys; sys.path.insert(0, r"F:\AI Project\EditP\tools")
from editp_client import EditP
ep = EditP()
ep.replace("D:/dm.png", "矩片", "短片", apply=True, output="D:/dm_fixed.png")
```

完整端點與欄位見 [API.md](API.md)。

## 疑難排解

| 狀況 | 處理 |
|---|---|
| 輸出中文是亂碼 | 先設 `PYTHONIOENCODING=utf-8` |
| 連不上伺服器 | 執行 `start.bat`；用戶端也會自動在背景啟動，第一次要等模型載入 |
| 改完程式碼沒生效 | 伺服器要重啟：`stop.bat` 再 `start.bat` |
| `proofread` 或 `instruction` 回 502 | LLM 服務沒開或設定錯，到 EditP 網頁的設定測試連線 |

---
name: editp-text-fix
description: "用本機 EditP（F:\\AI Project\\EditP）的 HTTP API 修改圖片上的文字：錯字、簡體字、殘字、被畫布邊緣裁切的字、加字、刪字，保留原本的字型、字級、顏色、描邊、陰影。適用海報、DM、簡報截圖、AI 生成圖的文字修正。觸發語：用 EditP 改字、修圖上的錯字、這張 DM 的字錯了、圖上的字被切掉、把圖上的 A 改成 B。"
version: 1
---

# 用 EditP 修圖上的字（editp-text-fix）

EditP 流程：OCR 找字 → 量測原字樣式 → LaMa 擦除 → 用量到的樣式重畫。Claude 透過 `tools/editp_client.py` 呼叫，伺服器沒開時用戶端會自動在背景啟動。完整欄位見 `F:\AI Project\EditP\docs\API.md`。

## 紅線

1. **不覆蓋原圖**：每次輸出都用 `-o` 指定新檔名（例：`原檔名_修正.png`），或讓 EditP 自動加 `_edited`。
2. **改之前先看原圖**：OCR 常把繁體讀成簡體或形近字。判定錯字前一定 `crop` 放大後用 Read 看圖。
3. **改完一定看結果**：`crop --compare` 產生前後對照，用 Read 看過再交付。
4. **status 輸出的 API Key 是遮蔽值，也不轉述給使用者。**

## 執行方式

在 EditP 資料夾執行，Windows 先設 UTF-8：

```bash
cd "/f/AI Project/EditP" && PYTHONIOENCODING=utf-8 python tools/editp_client.py <指令> ...
```

中文 JSON（`--style`、`--edits-file`）寫成 UTF-8 檔再傳路徑，不直接寫在命令列。

## 標準流程

1. `status`：確認伺服器、擦除引擎（lama cuda／cpu 或 opencv）。
2. `lines IMG`（OCR 不準時加 `--proofread`，第一次 10 到 25 秒）或 `find IMG 文字`：取得要改的行與框。
3. `crop IMG X1 Y1 X2 Y2 --scale 3 -o 檢查.png` → Read：確認是真的錯字、看清楚字型與效果。
4. `measure IMG X1 Y1 X2 Y2 --old 原字 --new 新字`：看量到的 font、weight、size、color、outline、shadow 是否合理。
5. 改字（選一種）：
   - 整行重畫：`replace IMG 舊 新 --apply -o 輸出.png`（多行都含「舊」時會拒絕並列出各行框，改用 edit）。
   - 指定框：`edit IMG --box X1 Y1 X2 Y2 --text 新字 --old 原字 -o 輸出.png`。
   - 量錯的樣式用 `--style '{"outline":{"width":0,"color":"#000000"}}'` 覆寫（沒給 ink 時只覆寫給的欄位）。
6. `crop IMG X1 Y1 X2 Y2 --scale 2 --compare 輸出.png -o 對照.png` → Read：上為原圖、下為結果，中間洋紅線。
7. 多處修改時，每一步以上一步的輸出為輸入，最後一張才是成品。

## 情境做法

### 一行中只改一兩個字

用 `edit` 框住那幾個字，加 `--erase-row`：擦除時把整行左右的鄰字也遮住，LaMa 不會把鄰字筆畫補進洞裡，只寫回框內。框要貼齊要改的字，不碰到鄰字。

### 框的大小

擦除範圍是框外擴 6 px。框碰到邊框、圓角、圖案，會被 LaMa 補成別的形狀。優先用 `lines` 給的行框，或 `crop` 放大後量出貼齊墨跡的框。

### 量測誤判

- 淡色光暈、柔邊常被量成粗描邊：看 `crop` 後判斷，用 `--style` 把 `outline.width` 設 0 或改小。
- 字型只有 sans、serif、kai 三種可選，原圖是其他字型時寫法會不同，字級與寬度仍會對齊。

### 字被畫布邊緣裁切（例：DM 最下面一行只露出上半）

1. 檢查四邊：`crop` 圖片最上、最下、最左、最右各 150 px，看有沒有被切掉的字或框線。
2. 延伸畫布：`canvas IMG --bottom 180 --band bottom:Y1:Y2 -o 延伸.png`
   - `--band` 取一段乾淨的背景帶（30 px 左右），要避開文字、陰影、光暈、漸層轉折；先 `crop` 放大確認。
   - 純色背景用 `--fill color`；沒有好區帶時用預設 `mirror`。
3. 在延伸圖上補畫完整的字：
   `edit 延伸.png --box 擦除框 --text 完整文字 --like 參考行框 --fit-width --valign top --style '{"ink":[x1,y1,x2,y2],"erase":[x1,y1,x2,y2]}' -o 補字.png`
   - `--like`：同版面另一行樣式相同、完整可見的字（例：同色同字級的聯絡資訊行）。
   - `ink` 的 x1、x2 給原字的左右，y1 給看得到的字頂；`--valign top` 讓新字字頂貼齊 y1，y2 隨便給（不影響）。
   - `--fit-width` 讓新字寬度等於 ink 寬，與原字等寬。
   - 給 `ink` 時 like 預設不擦，所以 `erase` 要明確給，蓋住殘字。
4. 縮回原尺寸：`canvas 補字.png --fit-like 原圖 -o 成品.png`。回傳的 `scale`、`dx`、`dy` 是對應關係：原座標 (x, y) → (x*scale+dx, y*scale+dy)。
5. 對照：`crop 原圖 框 --compare 成品.png --compare-box 換算後的框`。

整張圖會等比縮小約 5%，左右以鏡像補邊；交付時跟使用者說明。

### 加字（原本沒有字的地方）

`edit IMG --box 位置 --text 新字 --no-erase --like 參考行框 --style '{"ink":[...]}'`：不擦除，照參考行的樣式畫上去。

### 刪字

`edit IMG --box 框 --text ""`：只擦不畫。

## 已知限制

- 旋轉、透視、3D 字不支援。
- 逐字不同色會被量成漸層。
- LaMa 在大片紙紋上擦除，放大很多倍才看得到略暗的矩形，原尺寸看不出。
- canvas 輸出不保留透明度。

## 交付時說明

- 改了哪幾處（原字 → 新字、位置）、輸出檔路徑。
- 看過哪些對照圖；哪些地方只看了原尺寸、沒放大。
- 有延伸畫布時，說明整張縮小的比例與補邊寬度。

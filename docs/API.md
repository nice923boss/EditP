# EditP HTTP API 參考

EditP 的每個功能都能用 HTTP 呼叫，給腳本與 Claude 使用。互動式文件在 `http://127.0.0.1:8793/docs`，機器可讀的規格在 `/openapi.json`。

## 連線

- 只聽本機 `127.0.0.1`，埠號取自 `config.json`（預設 8793，被占用時往後找 9 個）。
- Host 或 Origin 不是本機的請求一律拒絕。
- 中文 JSON 先寫成 UTF-8 檔，再用 `--data-binary @檔名` 送出，避免終端機編碼問題。
- 座標一律是原圖像素：框 `[x1, y1, x2, y2]`，左上角為原點，x2、y2 不含。
- 錯誤回 HTTP 4xx／5xx，內容是 `{"detail": "中文說明"}`。LLM 服務出錯回 502。

推薦用 `tools/editp_client.py`（只用標準函式庫）：它會找到或在背景啟動伺服器，再呼叫下面的端點。用法見 [CLAUDE_SETUP.md](CLAUDE_SETUP.md)。

## 兩類端點

| 類別 | 路徑 | 對象 |
|---|---|---|
| 無狀態（腳本、Claude 用） | `/api/file/*`、`/api/edit` | 每次呼叫用 `path` 指定圖檔；不會動到使用者網頁上開著的圖 |
| UI 用 | `/api/open`、`/api/plan`、`/api/render` 等 | 使用者網頁上目前開著的那張圖 |

## 伺服器資訊

| 端點 | 說明 |
|---|---|
| `GET /api/health` | `{ok, app, version, engine}`；`engine` 在擦除模型載入前是 `{}`，之後是 `{name, device, note}` |
| `GET /api/fonts` | `{fonts: {sans: true, serif: true, kai: false}}`：這台電腦有哪些字型；缺的字型改用 sans 畫 |
| `GET /api/config` | `{base_url, model, api_key}`，`api_key` 已遮蔽 |
| `POST /api/config` | `{base_url, model, api_key?}` 存設定；`api_key` 空白表示沿用 |
| `POST /api/config/test` | 同上欄位，測試 LLM 連線，回 `{ok, models, model_found}` |
| `POST /api/shutdown` | 結束 EditP |

## 讀圖

### `POST /api/file/lines`

```json
{"path": "D:/dm.png", "proofread": false}
```

回傳 `{path, name, width, height, read, lines}`。`lines` 依閱讀順序：`{id, text, ocr_text, score, box, garbled}`。

- `proofread: true` 讓 LLM 讀圖校正 OCR，並補上 OCR 漏掉的行。第一次約 10 到 25 秒，之後同一張圖用快取。
- OCR 常把繁體字讀成簡體或形近字（例：「機」讀成「楼」）。判斷錯字前先放大裁切看原圖。

### `POST /api/file/region_text`

```json
{"path": "D:/dm.png", "box": [100, 200, 400, 260]}
```

只對一個框做 OCR（小框會先放大），回 `{box, text}`。用來讀行偵測漏掉的字。

### `POST /api/file/plan`

```json
{"path": "D:/dm.png", "instruction": "把「矩片」改成「短片」"}
```

自然語言指令轉成修改清單，不畫圖。回 `{edits: [{id, box, old_text, new_text}], reason, source, lines}`。`source` 是 `llm`，或 `rule`（單純「A 改成 B」，沒經過 LLM）。

### `POST /api/file/measure`

```json
{"path": "D:/dm.png", "edits": [{"box": [100, 200, 400, 260], "old_text": "", "new_text": "新字"}]}
```

量測每個框的文字樣式，不畫圖。回 `{styles: [{box, old_text, style}]}`。`old_text` 空白時取框中心那行的 OCR 讀法；`new_text` 省略時等於 `old_text`。字型會同時對兩段字比對，取吻合度高的。`style` 欄位見下節，可改值後放進 `/api/edit` 的 `style`。

## 樣式（style）

| 欄位 | 說明 |
|---|---|
| `font` | `sans`（思源黑體）、`serif`（思源宋體）、`kai`（標楷體） |
| `weight` | 100 到 900 |
| `size` | 字級（px） |
| `tracking` | 字距（px，可負） |
| `color` | 填色 `#rrggbb` |
| `fill` | `solid` 或 `gradient` |
| `gradient` | `{angle, stops: [5 個 #rrggbb]}`，直線漸層 |
| `outline` | `{width, color}`，`width: 0` 表示無描邊 |
| `shadow` | `{dx, dy, color, blur}` |
| `glow` | `{radius, strength}` |
| `ink` | 原文字墨跡框，新字依它定位 |
| `align` | `left`、`center`、`right`：水平方向貼齊 `ink` 的哪一邊 |
| `valign` | `top`、`center`（預設）、`bottom`：新字墨跡貼齊 `ink` 的上緣、中心或下緣。被畫布邊緣裁切的行用 `top`，`ink` 的上緣給看得到的字頂 |
| `ref_text` | 垂直定位的參考字：它的墨跡中心對齊 `ink` 中心，讓每個字共用基線 |
| `dx`、`dy` | 定位後再位移（px） |
| `fit` | `true`（預設）：新字太寬時縮小到框內；`false`：照 `size` 畫；`"width"`：調字級讓新字墨跡寬度剛好等於 `ink` 的寬，可放大也可縮小 |
| `erase` | 擦除框；`null` 表示不擦，直接畫上去（在空白處加字）。含 `ink` 的完整樣式沒給 `erase` 也不擦；不含 `ink` 時沒給就用量到的擦除框 |
| `erase_row` | `true`：擦除時把整行左右的鄰字當背景參考，只寫回框內。改一行中的一兩個字時用，避免鄰字被補糊 |

`style` 不含 `ink` 時，它會合併到量測值上（只覆寫給的欄位）；含 `ink` 時視為完整樣式，直接照畫。

回傳的 `style` 多一個 `fit_size`：實際畫的字級；`null` 表示照 `size` 畫。

## 改字並存檔：`POST /api/edit`

| 欄位 | 說明 |
|---|---|
| `path` | 圖檔路徑 |
| `instruction` | 自然語言指令（可省略） |
| `edits` | `[{box, new_text, old_text?, style?, like?}]`；`new_text` 空字串表示刪除 |
| `output` | 輸出路徑；省略時存成 `原檔名_edited.png`，已存在時加 `_2`、`_3` |
| `dry_run` | `true` 只回傳解析結果，不畫也不存 |

- 只給 `edits` 時不呼叫 LLM，實測 3 到 9 秒；有 `instruction` 時約 25 秒。
- `old_text` 省略時用框中心那行的 OCR 讀法，作為字型比對的參考。
- 框要貼近文字，別碰到鄰字或邊框：擦除範圍是框外擴 6 px，碰到的圖案會被 LaMa 補成別的樣子。先用 `lines` 取行框。

### `like`：沿用另一行的樣式

```json
{"box": [178, 3444, 1222, 3520], "new_text": "翁先生 02-29320212 分機 558",
 "like": [1306, 2526, 1911, 2597],
 "style": {"ink": [185, 3451, 1214, 3470], "erase": [178, 3444, 1222, 3520], "fit": "width", "valign": "top"}}
```

伺服器量測 `like` 框裡那行字，取它的字型、粗細、字級、字距、顏色、漸層、描邊、陰影、光暈。用在量不準的行：被畫布邊緣裁掉一半、被遮住、或原本不存在。

- `style` 有 `ink`：新字畫在那裡，**預設不擦除**（`erase` 要自己給）。
- `style` 沒有 `ink`：量測 `box` 決定位置與擦除範圍，只換掉外觀。被裁切的行量到的 `ink` 只有看得到的那半，請自己給 `ink`。
- `like` 框太小或在圖片外回 400。

回傳 `{lines, edits, reason, source, saved}`。`edits` 每項帶實際使用的 `style`，可修改後再送一次微調。`source` 為 `explicit` 表示只有 `edits`。

## 檢查：`POST /api/file/crop`

```json
{"path": "D:/dm.png", "box": [100, 200, 400, 260], "pad": 24, "scale": 2,
 "compare": "D:/dm_edited.png", "compare_box": null, "output": "D:/check.png"}
```

把一塊區域存成 PNG（可放大，`scale` 最大 8）。給 `compare` 時，第二張圖的同一塊接在下方，中間一條洋紅線：上為修改前、下為修改後。

- 兩張圖尺寸不同時照樣對照，較窄的一塊右側補深灰。
- `compare_box`：第二張圖裡要裁的區域，畫布延伸或縮放後位置會變，用 `/api/file/canvas` 回傳的對應關係換算。預設同一個框。
- `output` 省略時存到 `~/.editp/crops/`。不能覆蓋對照的圖。
- 回 `{saved, box, compare_box, width, height}`。

## 畫布：`POST /api/file/canvas`

文字被圖片邊緣裁切時，先把畫布往外延伸，補畫完整的字，再縮回原尺寸。

| 欄位 | 說明 |
|---|---|
| `top`、`bottom`、`left`、`right` | 各邊延伸幾 px（0 到 20000） |
| `fill` | `mirror`（預設，邊緣鏡像）、`band`（重複一段乾淨的區帶）、`color`（單色） |
| `bands` | `fill: band` 時每個延伸邊的取樣範圍，例：`{"bottom": [3292, 3322]}`。上下延伸給列範圍，左右給欄範圍，座標是原圖的 |
| `color` | `fill: color` 的顏色 `#rrggbb`；省略時取那一邊的中位色 |
| `fit_to` | `[寬, 高]`：延伸後等比縮小並鏡像補邊到這個尺寸 |
| `fit_like` | 或縮到這張圖的尺寸（通常是原圖） |
| `output` | 省略時存成 `原檔名_canvas.png`，已存在時加 `_2`、`_3` |

回傳：

```json
{"saved": "D:/dm_canvas.png", "width": 2480, "height": 3508, "extended": [2480, 3685],
 "scale": 0.951967, "dx": 59.0, "dy": 0.0}
```

- `extended` 是延伸後、縮放前的尺寸。
- 輸入圖上的點 `(x, y)` 在輸出圖的位置是 `(x * scale + dx, y * scale + dy)`。延伸時 `dx`、`dy` 是左、上延伸量；只延伸不縮放時 `scale` 為 1。
- `band` 的區帶要避開陰影、光暈、漸層轉折與文字，否則會被重複出條紋。先用 `crop` 放大確認。
- 鋪排方式是區帶與它的上下翻轉交替，接縫連續。
- 輸出不保留透明度。
- 沒給任何延伸量也沒給 `fit_to`／`fit_like`、`fill` 錯誤、區帶超出圖片、顏色格式錯誤時回 400。

## UI 用端點

以使用者網頁上目前開著的圖為對象。腳本通常用不到，列出供參考：

| 端點 | 說明 |
|---|---|
| `GET /api/current` | 目前開著的圖；沒有時回 `{}` |
| `POST /api/open` | `{path}` 開圖；`path` 省略時跳出開檔視窗 |
| `POST /api/close` | 關閉目前的圖 |
| `POST /api/upload?name=` | 原始位元組上傳（拖放、貼上），存到 `圖片\EditP` 再開啟 |
| `POST /api/read` | LLM 校正目前的圖 |
| `POST /api/region_text` | `{box}` |
| `POST /api/plan` | `{instruction}` |
| `POST /api/render` | `{edits}` 套用到目前的圖 |
| `POST /api/check` | `{version, instruction?}` AI 助理檢查剛套用的結果，見下方 |
| `POST /api/restore` | `{version}` 切回某次套用結果，0 為原圖 |
| `GET /api/image` | 目前結果的圖 |
| `POST /api/save` | `{path?, dialog}` 存檔 |
| `GET /api/download` | 下載目前結果 |
| `POST /api/reveal` | `{path}` 在檔案總管顯示 |

### `POST /api/check`

`version` 要是 `/api/render` 剛回傳的版本，畫面上的結果已經換掉時回 409。每 4 處修改呼叫一次視覺模型，帶 `instruction` 時再呼叫一次解析。

| 欄位 | 說明 |
|---|---|
| `items` | 每處修改一筆：`expected`、`seen`（模型讀到的）、`ocr`（重新 OCR 的讀法）、`text_ok`、`clean`、`traditional`、`problem`（通過時為空字串）、`fix` |
| `items[].fix` | `{}` 表示不用改；`new_text`：改成這個繁體字；`box`：用這個放大的框重新量樣式與擦除；`drop: true`：原圖本來就是新文字，撤銷這項 |
| `extra` | `[{id, new_text, why}]` 指令還沒做到、或要轉繁體的行，應加進清單再套用 |
| `suggest` | 同 `extra` 的格式，模型覆核時想改、但與原文差 3 個字以上的行；只供參考，不要自動套用 |
| `reason` | 覆核說明 |
| `passed` | `items` 都沒有問題且 `extra` 為空（不看 `suggest`） |
| `lines` | 目前的文字行；`drop` 的那行讀法已改正 |
| `version` | 檢查的版本 |

## 典型流程

1. `lines`（必要時 `proofread`）找到要改的行與框。
2. `crop` 放大看原圖，確認是真的錯字，不是 OCR 誤讀。
3. `measure` 看量到的樣式是否合理（字型、顏色、描邊）。
4. `edit` 改字，輸出到新檔，不覆蓋原圖。
5. `crop --compare` 對照修改前後，用眼睛確認。

字被邊緣裁切時：`canvas` 延伸 → `edit`（`like` 一行同樣式的字、`fit: "width"`、`valign: "top"`）→ `canvas` 的 `fit_like` 縮回原尺寸 → `crop` 對照。

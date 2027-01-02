# 線性回歸實驗

把實驗夾寫進學生專案的 `線性回歸/`，並在該專案根目錄裝上 numpy、matplotlib、scikit-learn、ipykernel、ipywidgets。

只裝一次，全部的教材都在實驗夾裡：

| 檔案 | 用途 |
|---|---|
| `線性回歸.ipynb` | 實驗本，兩班共用。分成共同實驗、深入探索、延伸挑戰。沒有島也能單獨拿來上課。 |
| `委託.html` | 高麗菜猜價的委託。上半是共用的故事和資料，下半分入門班和進階班的做法。 |
| `高麗菜猜價_入門.ipynb` | 入門班的委託本 |
| `高麗菜猜價_進階.ipynb` | 進階班的委託本 |
| `market.py`、`cabbage.py` | 上面幾本用的程式，學生不用打開 |
| `data/` | 四份 csv 和考題 `cabbage_quiz.json`。`taipei2_cabbage_past.csv` 是 2021 到 2023 年的舊菜價，只用來往前翻、算欄位，不拿來訓練 |

上課的順序：

1. 老師用 `線性回歸.ipynb` 講解。入門班只做共同實驗：在共同實驗的最後一格按「執行以上的儲存格」，之後只用滑桿、按鈕和輸入框。進階班再做深入探索。
2. 學生回島上接委託。
3. 入門班打開 `高麗菜猜價_入門.ipynb`，按「全部執行」，之後只用按鈕、勾選框和輸入框。可以不讀 `委託.html`。
4. 進階班先用瀏覽器讀 `委託.html`，再打開 `高麗菜猜價_進階.ipynb`，請 AI 一次寫一格。
5. 兩班都產生 `交件檔.json`，拿到島上交。

入門班再跑一次委託本，試過的紀錄還在。按「清除紀錄」或重開核心才會清空。紀錄不存檔，重開 VS Code 要重試。

已有 `線性回歸/` 時不覆寫檔案，只補還沒有的相依。實驗夾裡少了檔案時，例如以前裝的舊版，安裝訊息會列出少了哪些。請學生把舊資料夾改名，再裝一次。沒有 `taipei2_cabbage_past.csv` 的就是舊版：只能用前 10 個交易日算得出來的欄位。

## 高麗菜猜價（老師）

開課前更新資料，在 repo 根目錄執行：

```powershell
uv run python tools/update_cabbage.py
uv run python tools/build_briefs.py
```

`update_cabbage.py` 只更新 2024 年起的 `taipei2_cabbage.csv`，不動舊菜價。

教室連不上農業部時，把更新過的 `taipei2_cabbage.csv` 發給學生，換掉實驗夾 `data/` 裡的那一份。

- 進階班可以用任何欄位，只要練習資料、考題、下一個交易日三邊都算得出來。委託本第 3 節的 `check_features` 會當場檢查，說出哪一邊算不出來。練習資料或考題缺資料時，會說缺幾天，最多列出 5 個日子。欄位最多用最近 400 個交易日，今天也算一天。用得更久而且答案因此不同時，也會說。
- 學生找來的外部資料，例如氣溫，放在 `data/外部_<名稱>.csv`，第一欄是日期。
- 考題寫了今天的日期，20 題的答案在公開的菜價裡查得到。20 題當成練習賽，看重的是下一個交易日。島的星星和排行榜不變，仍然照 20 題算。原因寫在 [`docs/adr/0003`](../docs/adr/0003-one-feature-code-for-three-sides.md)。
- 交件檔的格式：[`docs/交件檔格式.md`](../docs/交件檔格式.md)。正確和壞掉的範例檔：[`docs/交件檔範例/`](../docs/交件檔範例/)。
- 老師版：`teacher/高麗菜猜價_進階_老師版.ipynb`，裡面有成績和基準的差距。學生安裝時不會拿到。
- 重新抽考題、算成績：`tools/cabbage_quiz.py`，用法寫在檔案開頭。答案只能放在私有的 hex-island。

價格與交易量來自農業部「[農產品交易行情](https://data.gov.tw/dataset/8066)」，採用[政府資料開放授權條款－第 1 版](https://data.gov.tw/license)。

## 備案委託

`備案/尖峰負載/` 是高麗菜猜價的備案，不在套件裡，安裝時學生不會拿到。要用時：

1. 把 `備案/尖峰負載/` 整個資料夾發給學生，例如壓成 zip。
2. 學生把 `尖峰負載/` 放進自己的 `線性回歸/` 實驗夾。
3. 學生用瀏覽器打開 `尖峰負載/委託.html` 開始。

相依和線性回歸一樣，不用再裝。老師版是 `teacher/尖峰負載_老師版.ipynb`。另開一張成績表給這份委託。

```powershell
uvx --from git+https://github.com/mz038197/Machine-Learning-Lab.git@main#subdirectory=linear-regression add-linear-regression
```

本機：

```powershell
uvx --from . add-linear-regression -C <學生專案目錄>
```

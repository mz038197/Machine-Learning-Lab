# 線性回歸實驗

把實驗夾寫進學生專案的 `線性回歸/`，並在該專案根目錄裝上 numpy、matplotlib、scikit-learn、ipykernel、ipywidgets。

實驗夾裡有實驗本 `線性回歸.ipynb`、委託 `委託.html`、工作本 `高麗菜猜價.ipynb`、工作本用的小工具 `cabbage.py`，入門本 `菜市場入門.ipynb`、入門本用的程式 `market.py`，以及 `data/` 的三份 csv 和考題 `cabbage_quiz.json`。實驗本做完後，用瀏覽器打開 `委託.html` 開始。

入門班只用 `菜市場入門.ipynb`：在 VS Code 打開，按「全部執行」，之後只用滑桿和按鈕，做到產生 `交件檔.json`。不用做實驗本，也不用讀 `委託.html`。試過的設定不存檔，重開 VS Code 要重試。

已有 `線性回歸/` 時不覆寫檔案，只補還沒有的相依。

## 高麗菜猜價（老師）

開課前更新資料，在 repo 根目錄執行：

```powershell
uv run python tools/update_cabbage.py
uv run python tools/build_briefs.py
```

教室連不上農業部時，把更新過的 `taipei2_cabbage.csv` 發給學生，換掉實驗夾 `data/` 裡的那一份。

- 交件檔的格式：[`docs/交件檔格式.md`](../docs/交件檔格式.md)。正確和壞掉的範例檔：[`docs/交件檔範例/`](../docs/交件檔範例/)。
- 老師版：`teacher/高麗菜猜價_老師版.ipynb`，裡面有成績和基準的差距。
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

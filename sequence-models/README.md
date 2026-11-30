# 序列模型實驗

把實驗夾寫進學生專案的 `序列模型/`，並在該專案根目錄裝上 numpy、matplotlib、tensorflow、ipykernel。

實驗夾裡只有實驗本 `序列模型.ipynb`：訓練一個 2 層、2 頭的小型 GPT 式 Transformer，資料是寫在實驗本裡的 30 句話。實驗本最後匯出 `weights.json`，可以載入互動網頁 [Transformer 逐步拆解](https://mz038197.github.io/edu-widgets/nn/transformer.html)。網頁只認得原本的 30 句、41 個 token、2 層 2 頭的模型。

已有 `序列模型/` 時不覆寫檔案，只補還沒有的相依。不會改到已經放在同一專案裡的其他實驗夾。

```powershell
uvx --from git+https://github.com/mz038197/Machine-Learning-Lab.git@main#subdirectory=sequence-models add-sequence-models
```

本機：

```powershell
uvx --from . add-sequence-models -C <學生專案目錄>
```

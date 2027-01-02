# 考題公開，答案只放在 hex-island

> 2027-01-02：「每題的真實日期只放在 hex-island」這一點改由 [ADR 0003](0003-one-feature-code-for-three-sides.md) 取代。考題現在寫今天的日期，實驗夾也附上 2021 到 2023 年的菜價，所以學生查得到答案。答案檔仍然只放在 hex-island。

高麗菜猜價的考題隨實驗夾發給學生，所以放在本 repo。本 repo 是公開的，因此答案和每題的真實日期只放在私有的 `mz038197/hex-island` 的 `server/`，由島的後端計分。用 wrangler 執行或部署時，`.assetsignore` 讓那個資料夾不會當成網頁檔案送出。出題程式留在本 repo，亂數種子在執行時輸入，不寫進程式、文件或 commit。老師版只記總成績，不記每題的答案。

菜價本身是公開資料，所以這樣做只是不把答案交到學生手上，不是保證查不到。

## Considered Options

- **答案也放本 repo，加密或換檔名**：學生拿得到檔案，git 歷史也刪不乾淨。
- **考題和答案都放 hex-island，學生從島下載考題**：實驗本要先連上島才能做，入門班多一個步驟。

## Consequences

- 執行 hex-island 要用 wrangler。不要用 `npx serve` 這類工具，它會送出整個 repo，包含 `server/` 裡的答案。
- 重新出題時要改兩個 repo，兩邊用 `quiz_id` 對應。
- 本 repo 的舊資料和 git 歷史裡已經有的日子，不能拿來出題。（ADR 0003 之後，2021 到 2023 年的菜價也在本 repo，這一條要在重新出題時另外決定。）

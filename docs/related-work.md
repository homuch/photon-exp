# 相關的非官方實作

## kmizu/photon-plugin

- **網址：** https://github.com/kmizu/photon-plugin
- **核對的版本：** commit `e08d8d662fcbfe2752f26154cdc09b44b7290135`（v0.4.0 之後）。
- **授權：** MIT。跟上游不同，程式碼可以在註明出處後重用。本 repo 的 `e3/kvpool.py` 只參考它的設計、自己重寫，沒有複製程式碼。
- **時間：** 9 個 commit 都在 2026-12-07 02:20–14:02（+0900）之間，v0.1 到 v0.4 是同一天做出來的。
- **跟其他東西的關係：** 它自稱受 PHOTON 論文啟發，跟富士通、論文作者、上游 repo 都沒有關係。

### 做法

1. **壓縮：**
   - 原模型凍結，只在**每一層的 KV cache** 裡做壓縮。
   - 每 16 個 token 的 K/V 壓成 1 個 slot，分兩層、每層 4:1：先用 softmax 加權平均，再加上一個從 0 開始的線性修正。初始狀態就是平均池化。
   - 開頭 4 個 token、最後 64 個 token 不壓縮。
   - v0.4 起，比較遠的部分會再壓 4 倍，變成 64:1。
2. **校正（calibrate）：**
   - 前 1,280 個 token 壓縮，用後面 128 個 token 做 KL 蒸餾，老師是使用完整 KV 的原模型。這是 CLI 的預設；`calibrate_and_eval.py` 用 384 + 128。
   - 另外加一個重建項：壓縮後的 slot 要跟原始區塊的平均值 cosine 相近。
   - 只訓練 adapter，預設 100 步。
3. **長文推論：**
   - 以 512 token 為單位分段 prefill。每段看到的前文都是已經壓縮過的。
   - 原始 KV 搬到 CPU（INT8），或只記 token ID、需要時重算。
4. **取回（restore）：**
   - 問題的最後 24 個 token 先跑一次，用 value 向量的 cosine 相似度幫每個 16-token 區塊打分數。
   - 分數最高的 8 塊換回原始 KV，再開始生成。

**重點：** needle 題答得出來，靠的是第 4 步把**原始 KV 取回來**，不是靠壓縮後的表示。它的 ROADMAP 也承認，需要整份文件的摘要類任務要多取回幾塊。「KV 減少 93–98%」只算放在 GPU 上的部分；資訊本身沒有被壓縮，而是放在 CPU，或之後重算。比較像分頁，跟 InfLLM、Quest 這類「壓縮索引 + 取回原始區塊」是同一類。

### README 和它自附的結果對不起來

下表核對 README 寫的結果和 `benchmarks/*.json` 的內容：

| 項目 | README | benchmark JSON |
|---|---|---|
| Qwen2.5-1.5B needle 測試，4K、16K、32K | 全部 PASS | **三個都 miss**。輸出分別是 `archive_access_label_0000000000000000`、`000123456789`、`12345678901234567890`（`bench_qwen25_1.5b.json`） |
| v0.4 多輪對話（約 7.8K token） | 「Multi-turn PASS」 | 兩輪都 miss：`MAPle-se`、`CO9`（`bench_v04_qwen25_1.5b.json`） |
| Gemma-4-12B needle 測試 | 4K、16K、64K、100K、256K PASS；32K miss | 一致。另外 v0.4 金字塔模式的 272K 也是 miss（`bench_gemma4_12b_v04_pyramid.json`） |

README 的數字可能來自沒有 commit 的另一次執行，但從公開的檔案無法確認。

### 評測設計的問題

- **樣本太少：** 每個長度只放 1 根針，位置固定在 25%。
- **背景文字太單純：** 乾草堆是 5 段固定段落（水庫、海事帳冊、植物調查、鐵路、天文台）隨機重複。整份文件裡只有針那一句不是重複的，所以用相似度取回很容易找到。
- **針很顯眼：** 針寫成「IMPORTANT RECORD: The {label} is {code}. Remember {code} exactly.」，代碼出現兩次，問題裡也直接用了同一個 label。
- **校正資料跟測試資料一樣：**
  - 預設讀取 repo 外面的 `../emotion-ablation/` 檔案。
  - 找不到的話，改用上面那 5 段段落拼成的文字，也就是 needle 測試的乾草堆本身。
- **無法重現：** adapter 權重在 `.gitignore` 裡，沒有公開，作者實際用的校正資料也不明。
- **只有一個品質數字：**
  - `benchmark_report.json` 是 distilgpt2 在 384 token 的設定，PPL 從 61.8（完整 KV）變成 64.9（壓縮）。只保留開頭 4 個和最後 32 個 token 的話是 99.8。
  - 這是 LM 續寫的 PPL。我們在 CPU 實驗裡看到，這種指標好看的時候，檢索題照樣可以是 0/12（[experiments.md](experiments.md)）。
- **生成的範例：** 用來展示輸出的摘要題也是那 5 段段落。

### 速度數字

| 設定 | baseline TTFT | photon-plugin TTFT |
|---|---|---|
| Qwen2.5-1.5B，1K | 0.12 s | 0.77 s |
| Qwen2.5-1.5B，4K | 0.88 s | 2.74 s |
| Qwen2.5-1.5B，16K | 251.7 s（峰值 31,515 MiB） | 11.3 s；v0.4 是 3.98 s |
| Gemma-4-12B，16K | 22.6 s | 12.9 s |

- **短文會變慢：** 1K–4K 時，它的 TTFT 比 baseline 慢 1.2–6 倍。decode 最多只快 1.2 倍（16K）。
- **16K 的 baseline 本身有問題：**
  - Qwen2.5-1.5B 在 16K 時，baseline 的峰值記憶體 31.5 GB，但卡只有 24 GB，應該是溢出到共享記憶體（Windows），所以才要 252 秒。
  - **估計：** 依它設定檔裡的 28 層、2 個 KV head、head_dim 128，每個 token 的 KV 是 28 KiB，16.5K token 約 0.47 GB。所以爆掉的是沒有分段的 prefill 的中間值，不是 KV。
  - 結論：22 倍、63 倍是跟這個 baseline 比出來的。分段 prefill、保留完整 KV 的 baseline 沒有測。
- **「skipped」不等於「跑不動」：**
  - Gemma-4-12B 在 32K 以上，baseline 都標成 `skipped_vram_guard`，只是被程式的記憶體門檻跳過，不是實際 OOM。
  - **估計：** 依它設定檔，8 個 full-attention 層、1 個 KV head、head_dim 512，每個 token 16 KiB，256K token 約 4.2 GB，sliding 層另計。

### 對本 repo 有用的地方

1. **KV 空間池化當 E3 的 baseline：** `e3/kvpool.py` 依它的設計重寫，在跟 E3 相同的資料、評估集和 KV 預算下比較。這可以回答：不訓練 encoder，只在 KV cache 裡做池化，能不能保住被壓縮部分的內容。說明見 [e3/README.md](../e3/README.md#kv-池化-baselinekvpoolpy)。
2. **另一種可能的產品設計：** 「GPU 放壓縮後的 KV、原始 KV 放 CPU 或重算、查詢時取回」。這被寫進 [hypotheses.md](hypotheses.md) 的猜測 4。
3. **把精度拆開的方法：** E3 之後可以加一個「取回原始區塊」的模式，把精度拆成「靠壓縮保住的」和「靠取回的」兩部分。目前**沒有實作**。

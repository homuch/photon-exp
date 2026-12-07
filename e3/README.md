# E3：可訓練的 memory slot 能不能把被壓縮的內容帶過去？

## 為什麼做這個實驗

- **上游 repo 的做法：** 凍結原模型，把每個 chunk 的 embedding 平均成一個向量，再加一個小 sidecar。
- **前面的結果（[docs/experiments.md](../docs/experiments.md)，Qwen2.5-0.5B）：**
  - 只要觸發壓縮就是 0/12。
  - Torch 校正 600 步只讓摘要「變得無害」：檢索 NLL 是 3.32，完整 context 是 0.04。
- **E1 的結果：**
  - 凍結的模型不會自己把 chunk 摘要到固定位置。
  - embedding 平均保留了「有哪些數字」，但丟了順序，三位全對只有 6.4%。

E3 要回答兩個問題：
1. 如果**訓練**模型主動把 chunk 內容寫進少數幾個 slot（ICAE、gist token 類的做法），在 compressed 部分的 KV 縮小 8–64 倍時，能保留多少精度？
2. 需要多少訓練量？這可以拿來判斷「不需要完全重新訓練的轉換」這種說法合不合理。

## 設計

```
encoder (base + LoRA "enc")    [chunk_i: C 個原始 token][k 個可學習的 memory token]
                                → memory token 位置的最後一層 hidden state
                                → converter（RMS 正規化 + linear，初始為 identity，輸出尺度 = embedding RMS）
                                → k 個 slot（在 input embedding 空間）
decoder (凍結的 base；--decoder-lora 時加 LoRA "dec")
        prefix | 開頭原始 token | slot_1 … slot_n | 結尾原始 token | 問題 | 答案
teacher (凍結的 base，完整 context)
        prefix | 整段原始 context | 問題 | 答案
loss = CE(答案) + kd · KL(teacher ‖ student) + ae · 用 slot 重建該 chunk
```

- **Chunk 各自獨立編碼：** 跟上游的 chunker 一樣不看其他 chunk，可以整批平行跑。decoder 看得到所有 chunk 的 slot。
- **KV 縮減：** 被壓縮的部分，KV 從每 chunk C 個位置變成 k 個，壓縮比是 C/k。預設 C=64，k ∈ {8, 4, 1}，也就是 8:1、16:1、64:1。
- **Prefill 算力不會減少：** encoder 就是整個原模型，每個 chunk 都要跑完整的 forward。E3 測的是精度能不能保住，不是速度。

### 跟上游 repo、論文的差異

| | 上游 repo | PHOTON 論文 | E3 |
|---|---|---|---|
| chunk 摘要 | embedding 加權平均加 rank-16 修正，不跑 transformer | 從頭訓練的階層 encoder，每層 4:1、共兩層 | 原模型加 LoRA 讀過整個 chunk，寫進 k 個 memory token |
| 每 chunk 的向量數 | 1 | — | k（8、4、1） |
| decoder 看到的歷史 | coarse 模型最後一個 hidden state → 4 個 prefix | 階層 decoder | 所有 chunk 的 slot |
| 原始 token 視窗 | 最後 16 個 | 目前的 chunk | 最後至少 64 個，開頭可選（`--raw-head`） |
| decoder | 凍結的原模型 | 從頭訓練 | 預設凍結；`--decoder-lora` 時加 LoRA |
| 訓練 | 預設 8 步、12 筆合成資料 | 從頭 134B tokens | LoRA 1,500–4,000 步，以原模型為老師蒸餾 |

## 評估

三種條件用同一套程式：
- **`full`：** 原模型讀完整的原始 context，是上限。
- **`none`：** 把被壓縮的 chunk 直接拿掉、不放 slot。相當於上游 issue 裡的 zero_prefix。
- **`e3`：** 用訓練好的 slot。

指標：
- **`em`：** teacher-forced 完全命中。答案的每個 token，包括結束 token，都必須是 argmax。這等價於 greedy 解碼剛好產生正確答案。
- **`nll`：** 答案 token 的平均 NLL。
- **`nll_gap_closed`：** `(none − e3) / (none − full)`，也就是 E3 補回了多少 NLL 差距。
- **`by_region`：** 依答案所在位置分開統計：`raw`（落在原始視窗）、`compressed`（落在被壓縮的 chunk）、`straddle`（跨在邊界上）。**主要看 `compressed`。**
- **`slot_probe`：** 只有 write preset 才算。對 slot 做線性 probe，可以直接跟 E1 的 a1（三位全對 6.4%）比較。

評估集：

| 名稱 | 內容 |
|---|---|
| `kv_A` | 跟訓練相同的模板族。2 個 fact，問其中一個，3 位數代碼 |
| `kv_B` | **沒訓練過**的措辭、顏色和物品，用來測是不是只記住了模板 |
| `squad` | SQuAD validation。正確段落混在其他文章的段落裡，答案位置決定 region。完全命中的標準很嚴，以 NLL gap 為主 |
| `lm` | WikiText-103 validation，預測接下來 64 個 token |

## 怎麼跑

```bash
pip install -r e3/requirements.txt       # torch 請先依 CUDA 版本另外安裝
bash e3/run_e3.sh a                      # 階段 A：write（單一 chunk 能不能寫進去）
bash e3/run_e3.sh b                      # 階段 B：read（長文、held-out 模板、SQuAD、LM）
bash e3/run_e3.sh kv                     # KV 池化 baseline（見下面）
python e3/summarize.py runs/*/           # 彙整成 Markdown 表格
```

- 每個 run 寫進 `runs/<name>/`：
  - `config.json`：設定和資料統計。
  - `metrics.jsonl`：baseline、訓練過程、中途評估。
  - `final.json`：最終評估、probe 結果和幾個 greedy 輸出範例。
  - `adapter.pt`：LoRA、memory token 和 converter 的權重。
- 已完成的 run 會跳過；要重跑就刪掉該目錄。
- 環境變數：`MODEL=...` 換模型，`OUT=...` 換輸出位置。第二個參數之後的選項會傳給每個 run，例如 `bash e3/run_e3.sh b --batch-size 2 --grad-accum 4`。

**單獨跑一個 run 的範例：**

```bash
python e3/e3.py --preset read --mem-tokens 8 --out runs/b-k8
python e3/e3.py --preset read --out runs/b-k8-eval --init-from runs/b-k8/adapter.pt --steps 0   # 只評估
```

**常用選項：**

| 選項 | 作用 |
|---|---|
| `--chunk` / `--mem-tokens` | 壓縮比 C/k |
| `--raw-head` / `--raw-tail` | 開頭和結尾保留多少原始 token |
| `--mix lm:0.5,kv:0.5,squad:0` | 訓練資料比例 |
| `--kd` / `--ae` | 蒸餾和重建 loss 的權重 |
| `--decoder-lora` | decoder 也加 LoRA |
| `--ctx-min` / `--ctx-max` / `--eval-ctx` | 訓練和評估的 context 長度 |
| `--steps` / `--batch-size` / `--grad-accum` / `--lr` | 訓練量 |

### run_e3.sh 裡的實驗

| run | 問的問題 |
|---|---|
| `a-k8`、`a-k4`、`a-k1` | 一個 64-token chunk 裡的 3 位數，在 8:1、16:1、64:1 下寫得進 slot 嗎？ |
| `a-k8-noae` | 拿掉重建 loss，只靠問答訊號還寫得進去嗎？ |
| `b-k8`、`b-k4`、`b-k1` | 長文（256–1024 token）、多個 fact 時的精度，跟壓縮比的關係 |
| `b-k8-lmonly` | **只用一般文字訓練**（類似通用 calibration），檢索能力會不會自己出現？ |
| `b-k8-dec` | decoder 也調整的話，差多少？ |
| `b-k8-head` | 開頭 64 個 token 保持原始（X 貼文裡的做法） |
| `kv-a-k8`、`kv-a-k1`、`kv-b-k8`、`kv-b-k1` | KV 池化 baseline，跟 `a-k8`、`a-k1`、`b-k8`、`b-k1` 逐一對照 |

## KV 池化 baseline（`kvpool.py`）

**要回答的問題：** 不訓練 encoder，只在凍結模型的 KV cache 裡把 chunk 池化，在相同的 KV 預算下能保住多少？

**設計：** 依非官方實作 [photon-plugin](../docs/related-work.md#kmizuphoton-plugin) 的設計重寫（MIT，沒有複製程式碼）。

```
prefill  凍結的 base 讀 prefix | 開頭原始 token | 所有 chunk（一般的 causal attention），存下每層的 K/V
pool     每層的 K、V 各一個池化器：每 C/k 個 token 的 K/V → 1 個 slot
         = softmax 加權平均（打分初始為 0，也就是平均）+ 整組攤平後的線性修正（初始為 0）
decode   凍結的 base 在 [prefix | 開頭 | slot] 上讀 結尾原始 token | 問題 | 答案，位置用原本的真實位置
loss     CE + kd · KL(teacher ‖ student) + rec · (1 − cos(slot, 該組原始 K/V 的平均))
```

- **跟 E3 共用：** 參數、preset、評估集（同一個 `--seed` 抽到同樣的樣本）、`full`/`none` baseline 和指標。
- **結果：** 存在 `final.json` 的 `"kvpool"` 底下，權重存成 `kvpool.pt`。`summarize.py` 會自動辨識。
- **KV 預算：** 每個 C-token chunk 在每一層留 k 個位置，跟 `e3.py` 用同一個 `--mem-tokens` 時相同。LM 樣本另外多保留最多 4 個 sink token。
- **可訓練參數：** Qwen2.5-0.5B（24 層、head_dim 64）下，k=8 約 1.6M，k=1 約 12.6M；E3 的 LoRA 加 converter 約 9.6M。
- **step 0 就是未訓練的平均池化：** 訓練中第 0 步的評估，就是 photon-plugin 校正前的狀態。
- **專用選項：**
  - `--rec`：重建項的權重，預設 0.3，照 photon-plugin。
  - `--keep-sink`：最前面至少保留幾個原始 token，預設 4，照 photon-plugin 和 StreamingLLM。只影響 LM 樣本；問答樣本前面本來就有 chat prefix。
  - LoRA、`--ae`、`--decoder-lora`、`--probe` 這些選項會被忽略。學習率是 `--lr × --comp-lr-mult`，預設 1e-3。
- **為什麼要保留 sink（CPU 實測，未訓練）：** read preset、context 256、32 個 WikiText-103 test 樣本。
  - LM 的 NLL：`full` 2.75、`none` 2.93。
  - `--keep-sink 0` 時是 **6.53**：第一個 token 是 attention sink，被平均掉之後模型就亂了。
  - `--keep-sink 1` 和 `4` 都是 2.92，幾乎等於 `none`，也就是未訓練的平均池化沒有帶過去任何東西。`kv_A` 不受影響。
- **正確性檢查：** `python e3/check_kvpool.py`。`--mem-tokens` 等於 `--chunk` 時，每個 slot 只對應 1 個 token，池化就是恆等映射，結果必須跟 `full` 一樣。

**跟 photon-plugin 刻意不同的地方：**
- 只有一層池化，不是 4×4 兩層。
- **不取回原始區塊**：取回等於把原始 token 放回去，就不是在測壓縮了。
- 用 E3 的訓練資料，不是重複的填充段落。

**跟 E3 不一樣、要注意的地方：**
- 每個 chunk 的 K/V 是在看得到前面原始文字的情況下算出來的；E3 的 encoder 只看自己那個 chunk。所以在長文設定下，KV 池化多了一點優勢。
- prefill 時要用一般的 attention 讀完整段文字，所以這個 baseline 跟 E3 一樣，只回答精度，不回答速度。

**怎麼判讀：**
- `kv-a-k8` 的 compressed EM 如果接近 0、E3 的 `a-k8` 很高，代表「訓練寫入」是必要的，只在 KV 空間池化不夠。
- 如果兩者差不多，代表 KV 池化已經夠用，比 E3 便宜很多。
- `kv-b-*` 的 `lm` gap 可以看「LM 指標好看、檢索題不行」的情況會不會重現。

## 硬體和時間（估計值，GPU 上沒有實測）

- **預設模型：** Qwen2.5-0.5B-Instruct。在 GPU 上用 bf16，不支援 bf16 的 GPU 會退回 fp32。
- **記憶體：** 預設 batch 4、grad accumulation 2、context 最長 1024，估計一張 24 GB 的 GPU 夠用。
  - OOM 時改用 `--batch-size 2 --grad-accum 4` 或 `--ctx-max 768`。
  - 程式**不支援** gradient checkpointing，原因寫在 `lora.py` 開頭。
- **時間：** 每一步會跑三種 forward：teacher（完整 context）、encoder（所有 chunk，含 backward）、decoder（含 backward）。
  - read preset 的 4,000 步約處理 2,000 萬個 context token。
  - 0.5B 在 A100 等級的 GPU 上，估計每個 run 幾十分鐘到一兩個小時。
- **CPU 參考值：** 4 核 CPU 上，write preset 用 batch 4 約 4.4 秒一步。
- **下載：**
  - 模型約 1 GB。
  - WikiText-103 train 約 314 MB parquet。
  - SQuAD validation 1.8 MB；mix 含 squad 時另外下載 train，14 MB。
  - 如果 Hugging Face 的 Xet 下載被防火牆擋，設定 `HF_HUB_DISABLE_XET=1`。
- **大模型：** `--model Qwen/Qwen2.5-1.5B-Instruct` 這類模型也能跑，但記憶體需求會大很多，要降低 batch。其他架構要確認 `--lora-targets` 的名稱對得上。

## 怎麼判讀

**階段 A：**
- `a-k8` 的 `kv_A` 在 compressed region 的 EM 如果很高，例如 90% 以上，就表示「訓練寫入」解決了 E1 看到的問題。
- `slot_probe` 的三位全對率可以直接跟 E1 比：a1 是 6.4%，b 組是 0.1–0.3%。
- `a-k1`（64:1）是上游 repo 的壓縮比。如果 k=1 都寫得進去，上游的瓶頸主要就在「沒有訓練寫入」。

**階段 B：**
- `kv_A` 和 `kv_B` 的 compressed EM 要跟 `none`（應該接近 0）、`full`（應該接近 100%）對照。
  - 如果 kv_A 很高、kv_B 很低，表示只記住了訓練模板，不是學會壓縮。
- `b-k8-lmonly`：
  - 如果只用一般文字訓練，檢索能力也能回來，表示用一般資料做「calibration」就可能足夠。
  - 如果回不來，表示需要針對任務的資料。
- `lm` 的 `nll_gap_closed` 可以跟上游 Torch 校正的 16% 比較；`squad` 的 gap 則代表自然語言的讀解。
- **跟富士通說法的關係：**
  - k=8 時，compressed 部分的 KV 縮小 8 倍，接近「約 10 倍」的量級。
  - 如果在這個壓縮比下，用幾千步 LoRA（約 2,000 萬 token）就能保住精度，那「不完全重新訓練的轉換」對這類架構是合理的。
  - 但 E3 不是富士通的方法，只能說明這類做法可不可行。

## 限制

- 只在 CPU 上用極小設定跑過 smoke test，**GPU 上沒有實測**。batch 和記憶體的預設值都是估的。
  - CPU 上的 write preset 學習檢查只跑到第 100 步就中斷（記憶體不足）：`kv_A` 的 EM 是 0，NLL 從 4.82 降到 1.84，看不出內容有沒有寫進 slot。
- 只用 Qwen 的 chat template 測過。其他模型會透過 `apply_chat_template` 自動處理，但沒驗證。
- 檢索題是合成的。SQuAD 的完全命中標準很嚴，請以 NLL gap 為主。
- 預設只跑一個 seed，下結論前至少換 `--seed` 再跑一次。
- encoder 就是完整的原模型，所以 prefill 的算力不會減少。這個實驗只回答精度問題。

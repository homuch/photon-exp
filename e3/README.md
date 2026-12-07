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

- 只在 CPU 上用極小設定跑過（smoke test 和 200 步的學習檢查），**GPU 上沒有實測**。batch 和記憶體的預設值都是估的。
- 只用 Qwen 的 chat template 測過。其他模型會透過 `apply_chat_template` 自動處理，但沒驗證。
- 檢索題是合成的。SQuAD 的完全命中標準很嚴，請以 NLL gap 為主。
- 預設只跑一個 seed，下結論前至少換 `--seed` 再跑一次。
- encoder 就是完整的原模型，所以 prefill 的算力不會減少。這個實驗只回答精度問題。

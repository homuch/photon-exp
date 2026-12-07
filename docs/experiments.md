# CPU 實驗紀錄（Qwen2.5-0.5B-Instruct Q8_0）

**環境：**
- 硬體：Linux x86-64，4 核、15 GB RAM，沒有 GPU。
- 軟體：gcc 13.3、CMake 3.28、Python 3.13、torch 2.15（CPU）、transformers 5.26。
- 上游 commit `c3a242c`，llama.cpp `527b671`。
- 模型：`Qwen/Qwen2.5-0.5B-Instruct-GGUF` 的 `qwen2.5-0.5b-instruct-q8_0.gguf`，SHA-256 `ca59ca7f…44e`。
- 原始結果在 [`results/cpu-qwen05/`](../results/cpu-qwen05/)。
- 重現指令在 [`scripts/reproduce_cpu.sh`](../scripts/reproduce_cpu.sh)。

## 1. Build 和 smoke test

- 照 README 的 CPU 流程，llama.cpp 加上 worker 在 4 核上大約 10 分鐘編完。
- `tests/smoke.py` 跑了 7 秒，exit 0。它涵蓋：
  - 用合成的迷你模型轉換並推論；
  - 自動校正；
  - 竄改 bundle 或 cache 時會被偵測到；
  - 拒絕不合法的輸入；
  - split GGUF 合併後逐位元相同。
- 這只證明「能 build、流程能跑通」，不涉及模型品質。

## 2. PR #12：HierGen compute buffer

- 合併前 212.7305 MiB，合併後 26.2115 MiB，**完全重現**。
- 前後的 logits 一致。
- 這只是 compute buffer，不代表總記憶體下降。

## 3. 讀解診斷（上游 `tests/reading_comparison.py`，PR #4 和 #6）

| 條件 | 讀解（9 題） | 邊界（12 題） | **其中觸發壓縮的題目** |
|---|---|---|---|
| 原模型（llama-simple） | 9/9 | 12/12 | 12/12 |
| repo 預設轉換（native 自動校正） | 3/9 | 3/12 | **0/12** |
| 預設轉換加 `retrieval_tokens=32` | 3/9 | 3/12 | **0/12** |
| identity（沒有校正） | 3/9 | 3/12 | **0/12** |
| zero_prefix（摘要歸零） | 3/9 | 3/12 | **0/12** |
| Torch 校正 600 步，混合資料 | 3/9 | 3/12 | **0/12** |
| Torch 校正 600 步，只用 LM 資料 | 3/9 | 3/12 | **0/12** |

- **答對的題目：** 全都是 prompt 短到完全沒觸發壓縮的情況，等於直接用原模型在回答。
- **答錯時的輸出：**
  - 有壓縮的題目，輸出是 `||||`、`---`、空字串，或 `123`、`19` 這類錯誤數字。
  - 邊界題裡 63 token 的題目雖然沒有壓縮，回答到一半跨過 64-token 邊界後也會壞掉，這就是 PR #6 描述的現象。
- **PR 狀態：** 已 merge 的 PR 都沒有修精度。PR #4 和 #6 只新增測試；PR #6 只改了 `tests/reading_comparison.py`。

## 4. 16k token 的速度（[`speed-16k.json`](../results/cpu-qwen05/speed-16k.json)）

| | 原模型 | HierGen（預設轉換） |
|---|---|---|
| 16,401 token 的 prefill | 123.75 s | **0.97 s**（壓成 257 個 coarse 位置） |
| decode | 14.4 tok/s | 約 41 tok/s |
| 端到端 | 126.1 s | 1.72 s |

速度確實快了約 70 倍，但輸出是 ` red red … ` 加上一串空白。原因是 prompt 內容根本沒進 transformer，只被平均成一個個向量。速度數字必須跟精度一起看。

## 5. 加大校正量：Torch backend 600 步

- **設定：** chunk 64、prefix 4、rank 16。
- **校正量：** 預設的 75 倍，步數從 8 步增加到 600 步，資料從 12 筆增加到 600 筆。
- **資料：** 來自 `tools/make_calib.py`，跟測試題的模板不重疊。
- **NLL：** 驗證集回答部分的 NLL（[`nll-results.jsonl`](../results/cpu-qwen05/nll-results.jsonl)）。HierGen 走 C++ 推論路徑計算。

| 條件 | NLL（LM 型） | NLL（檢索型） |
|---|---|---|
| 原模型，完整 context（上限） | **2.94** | **0.04** |
| zero_prefix | 3.60 | 3.64 |
| identity | 5.95 | 7.52 |
| repo 預設自動校正 | 5.93 | 7.43 |
| Torch 600 步，混合資料 | 3.63 | 3.83 |
| Torch 600 步，只用 LM 資料 | **3.50** | **3.32** |

**解讀：**
1. **沒訓練過的摘要是有害的。** identity 和預設校正都比 zero_prefix 差很多（5.9 對 3.6）。
2. **訓練主要只是讓摘要「變得無害」。** 輸出從亂碼變回格式正確的數字。
3. **一般語境帶過去一點點。** 只用 LM 資料的那組，補回跟完整 context 差距的約 16%。
4. **具體事實完全沒帶過去。** 檢索型的 NLL 是 3.32，完整 context 是 0.04；壓縮題全錯。
5. **結論：** 結果跟上游 issue 一致，問題出在結構，不是校正量不夠。

## 6. E1：資訊在哪一步遺失（[`e1-results.json`](../results/cpu-qwen05/e1-results.json)）

**設定：**
- **資料：** 每個樣本是 64 個 token 的 chunk。內容是不含數字的 WikiText 句子，隨機位置插入一句「The {color} {object} is labeled with code {ddd}.」。
- **Probe：** 三位數每一位各訓練一個 10 類的 logistic regression。
- **分割：** 訓練 3000、驗證 500、測試 1000 筆。
- **機率基準：** 每一位 10%，三位全對 0.1%。

| 表示 | 內容 | 每位準確率 | 三位全對 | 預測的數字在答案裡 |
|---|---|---|---|---|
| a1 | chunk 的 embedding 平均（repo 的 identity 摘要） | 43 / 40 / 41% | 6.4% | 91% |
| a2 | coarse 模型讀完 a1 後的 hidden state | 25 / 24 / 28% | 2.0% | 61% |
| a3 | 4 組 group mean 串接（repo chunker 的上限） | 32 / 35 / 35% | 4.5% | 77% |
| b1 | 原模型讀完 chunk，最後一個 token 的 hidden state | 13 / 11 / 11% | 0.2% | 29% |
| b2–b4 | 最後一層平均、第 12 層最後一個 token、每 8 個 token 取一個 | 9–20% | 0.1–0.3% | 28–32% |
| 對照組 | 打亂標籤 | 12% | — | — |

健全性檢查（[`e1-sanity.txt`](../results/cpu-qwen05/e1-sanity.txt)）：

| 取樣位置 | 第 1 位 | 第 2 位 | 第 3 位 |
|---|---|---|---|
| 第 1 位數字本身的位置，第 1 層 | **100%** | 11% | 11% |
| 第 1 位數字本身的位置，最後一層 | **100%** | 12% | 8% |
| 數字剛讀完的下一個位置，最後一層 | 32% | 12% | 19% |
| 數字剛讀完的下一個位置，第 12 層 | 39% | 36% | **76%** |

**解讀：**
1. **凍結的原模型不會自己把前面的內容「摘要」到後面的固定位置。**
   - 資訊留在它出現的位置。
   - 到了 chunk 結尾，也就是約 50 個 token 之後，幾乎什麼都不剩。
2. **embedding 平均保留了「有哪些數字」，但丟了順序。**
   - 經過 coarse 模型這一關後，資訊又少了一部分。
   - 最後凍結的 decoder 完全用不上。
3. **資訊是逐層流失的。** chunker 先丟了順序，coarse 模型再丟一部分，最後 decoder 讀不懂。要讓摘要可用，就必須**訓練**模型主動把內容寫進摘要位置，gist token、ICAE、Activation Beacon 都是這樣做。這就是 [E3](../e3/README.md) 要測的東西。

**限制：**
- 只用了線性 probe。
- 只測了一個 0.5B 模型、一種句型。
- chunk 裡沒有問題。有問題時，模型會主動把答案搬到最後，那就是一般的回答，不是摘要。

## 7. 整體限制

- 只測了一個 0.5B 模型、一個 seed。
- 診斷題是合成題型。
- 只跑 CPU。
- Inkling 範例（17.6 GB、112 步的 sidecar）這台機器跑不動，沒有測。

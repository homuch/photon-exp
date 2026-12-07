# 上游 repo 審查：kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver

- **審查對象：** commit `c3a242c`（α1.1.1，PR #12 merge 後），2026-12-07。
- **llama.cpp：** pin 在 `527b671`（2026-12-06）。
- **實測：** 見 [experiments.md](experiments.md)。以下大部分是靜態審查，加上 CPU 上的 build 和小模型實測。

## 結論

- **它是什麼：**
  - 它不是 PHOTON 論文（arXiv 2512.20687，ACL 2026）的重現。
  - 它也不是富士通 2026-12-04 發表的「Fujitsu Kozuchi PHOTON」轉換技術，那個方法沒有公開。
  - 它是對轉換方法的一種猜測：把凍結的原模型同時當 coarse decoder 和 local decoder，再加一個很小的 sidecar。
- **安全性：**
  - Python 端寫得算謹慎。
  - 主要風險有兩個：一是載入來源不受信任的 GGUF，二是 `runtime/` 依賴不公開的 binary。
- **可重現性：**
  - 可以重現：用公開原始碼 build CLI、`tests/smoke.py`、PR #12 的 buffer 數字。
  - 無法重現：Inkling 範例的 base 重排，以及訓練 112 步的 sidecar。
- **Performance：**
  - repo 裡唯一的量化 claim（PR #12）成立。
  - 速度提升來自架構本身。但用預設轉換時，只要觸發壓縮，精度就崩掉（Qwen2.5-0.5B 上 0/12）。
- **授權：** 上游 LICENSE 只允許非商業使用，明文禁止「以商業為目的的研發」和「支援商業營運的內部使用」。

## 1. 它實際在做什麼（跟論文的差異）

| | 論文 | 這個 repo |
|---|---|---|
| 訓練 | 從頭訓練。Pile-uncopyrighted 134B tokens 跑 1 epoch，context 2048，DGX H200 | 預訓練模型凍結。sidecar 預設只用 12 筆合成資料跑 8 步；Inkling 範例跑了 112 步 |
| 壓縮比 | 每層 4:1，兩層合計 16:1 | 單層。預設 64:1，Inkling 範例 512:1 |
| Chunker | 串接後接 linear | token **embedding** 的加權平均，加上 rank-16 修正。chunk 內完全不跑 transformer（`src/hiergen_model.h`） |
| Encoder / Decoder | 各自獨立的小 transformer | 兩邊都重用整個 base model。coarse 模型最後一個 hidden state 經 converter 變成 4 個 prefix 向量，餵給 local decoder |
| Local decode | 各 chunk 平行、有 batching | 單一 session 依序產生 |
| Recursive loss | 有 | 沒有 |

**論文沒有、這個 repo 另外加的啟發式：**
- `PromptRecall`：找出問句裡的關鍵詞，把原文片段直接複製回 context（`src/convert_unlock.cpp`）。
- 保留 tool-call 片段。
- Inkling 專用的 control token。

**自動校正幾乎等於沒訓練：**
- 預設資料是 12 筆「Inventory record… package code」合成資料，8 筆訓練、4 筆驗證，跑 8 步。
- native backend 只搜尋 slope 和 gain 兩個純量，所有低秩矩陣都維持為 0。
- `auto` 模式在 Torch 無法載入時，會不聲不響地退回 native。
- 校正讓驗證 NLL 變差時（實測 5.474 → 5.630），converter 照樣打包，沒有警告。

**評估上的偏差：** 校正資料、`PromptRecall`、`tests/reading_comparison.py` 都是「從清單裡找出代碼」這類題型，用它們來評估容易高估效果。

## 2. 安全性

| 風險 | 問題 | 建議 |
|---|---|---|
| 中高 | 載入 `.photon`，等於用原生 C++ 解析不受信任的 GGUF。SHA-256 存在同一個 header 裡，只能驗證完整性，不能驗證來源，也沒有簽章。llama.cpp 被 pin 住，拿不到上游的安全修補。 | 只用可信來源的 bundle，雜湊要跟另外公布的值比對。在沒有網路的容器裡、用非 root 執行。 |
| 中 | `runtime/` 的 benchmark worker 用 `LD_PRELOAD` 掛 mmap shim，並透過 `LD_LIBRARY_PATH` 載入不公開的預編譯函式庫（`~/ShinoEngine/bin-unlock-parallel`）。`provenance.json` 只有雜湊，沒有原始碼。 | 不要執行來路不明的 binary。 |
| 中（內容） | 範例模型叫 `Inkling2-mini-unlock`。「unlock」在社群裡通常代表拒答機制被移除。 | 如果要給使用者用，需要自己加安全過濾。 |
| 低 | `photon.py` 寫死了開發者本機的 sidecar 路徑，會自動去掃。另外會掃 GGUF 所在目錄裡任何 source hash 吻合的 `*.gguf`（issue #7 也提到）。 | 一律用 `--sidecar` 明確指定。 |
| 信任度 | repo 名稱用了 Fujitsu／Kozuchi 的品牌，但它是非官方專案。整個歷史（initial commit 到 α1.1.1，加上 12 個 PR）都在 2026-12-07 同一天完成，沒有 CI，也沒有 fuzz 測試。 | 視為非常早期的實驗專案。 |

**做得好的地方：**
- chat template 用 Jinja2 的 `ImmutableSandboxedEnvironment` 渲染。
- 沒有 pickle，也沒有 `trust_remote_code`。Torch 校正用 `local_files_only=True` 載入。
- bundle 內的檔名是固定的，沒有 path traversal；header 上限 128 KiB；輸出用獨佔建立加原子性 rename。
- 原生程式有檢查 embedding 列數和 sidecar tensor 形狀的邊界。
- 每次啟動都會重新驗證 cache 的 SHA。代價是 17.6 GB 的 bundle 每次啟動都要重算雜湊。

## 3. Performance claim 盤點

| Claim | 來源與條件 | 評估 |
|---|---|---|
| KV 少 8.1–13.1 倍、throughput 高 32–45 倍、TPM 最高 475 倍；RecGen 推算最高 1,856 倍；摘要寫「10³×」 | 論文。自己從頭訓練的 600M–1.2B 模型，context 2048 | 品質有代價：WikiText PPL 在 600M 從 22.38 升到 29.91，1.2B 從 19.68 升到 23.79。架構不同，**不能套用到這個 repo** |
| 轉換後 throughput 約 10 倍，精度維持。Laguna S 2.1 快 11.4 倍、Inkling 2 Small 快 9.3 倍 | 富士通新聞稿與報導。4×B300、約 100 萬 token、多請求並行、輸入輸出比 15:1、KV 命中率 90% | 方法和精度數字都沒公開，這個 repo 也沒有對應的測試 |
| HierGen compute buffer 減少約 88%（212.73 → 26.21 MiB） | PR #12。Qwen2.5-0.5B-Instruct Q8_0，CPU，16,401 tokens | **已重現：** 212.7305 → 26.2115 MiB，前後 logits 一致。但這只是 compute buffer，不是總記憶體 |
| RTX 5090 49/49 層 offload；RTX Spark N1X 走 Vulkan | `CUDA.md`、PR #5 | 只是功能確認，文件明寫不是 benchmark |
| `runtime/` benchmark worker | 依賴不公開的 backend | 沒公布數字，也無法重現 |

## 4. 可重現性

- **可以重現：**
  - 用公開原始碼 build（CPU）。
  - `tests/smoke.py`，用合成的迷你 llama/qwen2 GGUF。
  - PR #12。
  - 隨機性大致固定：自動語料 seed 1778、torch seed 42、chat 用 temperature 0 和 seed 42。
- **無法重現：**
  - Inkling 範例的階層權重（112 步、chunk 512、prefix 16）。它的 sidecar 架構是 `inkling2_photon`，但 repo 的寫入器只會產生 `photon_hiergen`；訓練資料和腳本都不在 repo 裡。
  - `runtime/` 的 benchmark worker。
  - 論文結果，因為 repo 沒有從頭訓練的程式。
- **其他問題：**
  - numpy、jinja2、torch、transformers 都沒鎖版本。
  - Torch backend 還需要 `accelerate`，README 沒寫。
  - `src/` 和 `runtime/src/` 是兩份已經分歧的程式碼。
  - CUDA 設定只在一組特定的軟硬體組合上驗證過。

## 5. Inkling bundle 驗證（`Kiyo1130/Inkling2-mini-unlock-PHOTON`）

- **雜湊鏈：**
  - `.photon` header 裡的 base 和 hierarchy 雜湊，都跟 GitHub 的 `runtime/inkling-profile.json` 一致。
  - 整個檔案的雜湊 `c22cad7d…` 跟 HF 的 LFS etag 一致。
  - 沒有下載完整的 17.6 GB 重算。
- **`base.gguf` 跟 model card 標示的上游檔案不一樣：**

  | | `isichan-ai` 的 UD-Q4_K_XL | bundle 裡的 base.gguf |
  |---|---|---|
  | 大小 | 17,629,759,456 bytes | 17,629,760,704 bytes |
  | SHA-256 | `daf48391…` | `7899c36e…` |
  | 架構 | `inkling2`，per-layer 陣列 48 項 | `inkling2_loop`，24 項 |
  | Tensor 數 | 734 | 744 |

- **差異只是重新排列，權重沒被改：**
  - 588 個共同 tensor，抽了 80 段、每段 4 KiB，全部逐位元相同。
  - 改名的 loop tensor 抽樣比對內容也相同。
  - 2 個全域 query tensor 被拆成 12 個 `loop_msg_query`，共 48 列，每一列都能在上游找到一模一樣的。
  - 用的工具是 `tools/gguf_diff.py`、`tools/sample_compare.py`、`tools/msg_query.py`。
- **問題在於這個重排步驟沒有公開。** llama.cpp 只有從 safetensors 轉出這兩種 layout 的工具，沒有 GGUF 轉 GGUF 的版本。所以從 model card 標示的 base model 出發，用公開工具做不出這個 `base.gguf`。
- **供應鏈有四層，每一層都是不同人做的：**
  1. Thinking Machines 的 Inkling 2 Mini
  2. 作者不明的「Unlock」版
  3. `isichan-ai` 的 GGUF 量化
  4. Kiyo1130 打包成 `.photon`
- **HF repo 的狀態：** Kiyo1130 的 repo 是公開的、沒有 gating、**沒有宣告 license**。card 內文寫「This private repository」，應該是沒更新。

## 6. 建議硬體與資料

| 目標 | 硬體 | 磁碟 | 資料 |
|---|---|---|---|
| build 加 smoke test | 4 核、8 GB RAM | 約 5 GB | 不需要（合成資料） |
| 小模型轉換和診斷（本 repo 的 CPU 實驗） | 4–8 核、16 GB RAM，不需要 GPU | 約 15 GB | Qwen2.5-0.5B-Instruct Q8_0、WikiText-2 |
| Inkling 範例 | RTX 5090 32 GB、CUDA 13.0.2；系統 RAM 至少 32 GB，64 GB 比較寬裕 | NVMe 至少 60 GB | `.photon`，17.6 GB |
| 24 GB 顯卡 | 沒人驗證過。要改 `CMAKE_CUDA_ARCHITECTURES`（4090 用 89，3090 用 86） | 同上 | 同上 |
| 重現論文 | 600M 約 360 H200 GPU 小時，1.2B 約 700 H200 GPU 小時（用 6ND、MFU 40% 粗估） | Pile-uncopyrighted 數百 GB | 134B tokens |
| E3（本 repo） | 一張 24 GB 以上的 GPU，跑 0.5B | 約 5 GB | WikiText-103、SQuAD，自動下載 |

**評估建議：**
- 用同一個 GGUF 成對比較原模型和 HierGen，兩邊都用 temperature 0。速度和精度要一起報告。
- 長文能力用 RULER、LongBench，加上不同長度的 needle-in-a-haystack；困惑度用 PG-19。

## 來源

- **PHOTON 論文：** [ACL 2026](https://aclanthology.org/2026.acl-long.1778/) · [arXiv 2512.20687v2](https://arxiv.org/abs/2512.20687v2)
- **富士通：** [新聞稿（2026-12-04）](https://global.fujitsu/ja-JP/pr/news/2026/12/04-02) · [PHOTON 技術文章](https://global.fujitsu/en-global/technology/research/article/topics/202606-photon-architecture)
- **Inkling：** [Inkling 2 Mini（Thinking Machines）](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · [Kiyo1130/Inkling2-mini-unlock-PHOTON](https://huggingface.co/Kiyo1130/Inkling2-mini-unlock-PHOTON) · [isichan-ai/Inkling-2-Mini-Unlock-GGUF](https://huggingface.co/isichan-ai/Inkling-2-Mini-Unlock-GGUF)

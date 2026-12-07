# AGENTS.md

這是給在這個 repo 工作的 coding agent 看的說明。

這個 repo 做兩件事：
- 審查非官方專案 [kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver)（以下稱「上游」），並做重現實驗。
- 驗證「把既有 LLM 轉成壓縮 KV 的階層式模型，同時維持精度」可不可行。

背景先讀 `README.md`，再依需要讀 `docs/`。

## 專案地圖

| 路徑 | 內容 |
|---|---|
| `docs/review.md` | 上游審查：架構差異、安全性、performance claim、可重現性、硬體 |
| `docs/experiments.md` | 已完成的 CPU 實驗和數字（Qwen2.5-0.5B） |
| `docs/hypotheses.md` | 對富士通未公開方法的推論，以及實驗計畫的狀態 |
| `docs/related-work.md` | 其他非官方實作（photon-plugin）的核對 |
| `e3/e3.py` | E3 的訓練和評估 CLI，有 `write`、`read` 兩個 preset |
| `e3/kvpool.py` / `e3/check_kvpool.py` | KV 池化 baseline（共用 `e3.py` 的參數、評估集和指標）/ 它的正確性檢查 |
| `e3/data.py` | 樣本產生：WikiText-103 LM、合成檢索 `kv_A`/`kv_B`、SQuAD |
| `e3/lora.py` | 自己寫的多 adapter LoRA，用全域開關切換 |
| `e3/run_e3.sh` / `e3/summarize.py` | GPU 上的實驗組合 / 把結果彙整成 Markdown 表格 |
| `tools/`、`scripts/reproduce_cpu.sh` | CPU 實驗腳本，執行時要用到上游的 checkout |
| `results/<設定>/` | 已 commit 的原始結果（JSON / JSONL） |

## 固定的參考點

這些數字不要憑記憶重寫，要用的時候從 `docs/` 引用：
- 上游版本：commit `c3a242c7cd7fe75e4ad0927ea9a104b7cf719afa`（α1.1.1）。
- llama.cpp：`527b67126edabbaec810786ef4ffa98046f6e7b0`。
- CPU 工具用的模型：`qwen2.5-0.5b-instruct-q8_0.gguf`，SHA-256 `ca59ca7f…44e`。E3 用的是 HF 上的 `Qwen/Qwen2.5-0.5B-Instruct`。
- 論文摘要寫的是 **10³×**，不是 103×。KV 縮小 8.1–13.1 倍是**從頭訓練**的結果，不能拿來描述上游或 E3。

## 規則

1. **不要把上游程式碼複製進這個 repo。** 上游的授權只允許非商業使用。`tools/` 只能在執行時 import 或呼叫上游。
2. **不要 commit 大檔。** 包括 `*.gguf`、`*.photon`、`*.parquet`、`*.safetensors`、`*.pt` 和 `runs/`，這些都已經列在 `.gitignore`。
3. **速度和精度要一起報。** 精度要附上 `full`（完整 context）和 `none`（被壓縮的部分直接拿掉）兩個 baseline。檢索題主要看 `by_region.compressed`。
4. **沒跑過的東西不要寫成結果。**
   - 估計值要標明是估計。
   - GPU 上的數字要寫清楚硬體、seed、commit 和指令。
   - 只跑一個 seed 就下的結論，要標示出來。
5. **富士通的方法沒有公開。** 推論寫在 `docs/hypotheses.md`，並註明是推論。
6. **語言：** 文件用繁體中文（台灣用語），程式碼和註解用英文。

## E3 實作上的不變量

- **adapter 切換：**
  - 用 `lora.use(name)` 全域切換。`None` 就是原模型，full-context 的 teacher 和 `none` baseline 都用它。
  - `"enc"` 只用在 encoder；`"dec"` 只在 `--decoder-lora` 時存在。
- **不要開 gradient checkpointing。** backward 重算 forward 時，會套用到當下啟用的 adapter，而不是原本那一個。
- **EM 的定義：** EM 是 teacher-forced 的。答案的每個 token，**包括結束 token**，都必須是 argmax，這等價於 greedy 解碼剛好產生正確答案。不要改成只比對數字部分。
- **只在 target 位置算 logits**（`E3.run`）。不要對整個序列算 `[B, L, V]`，詞表有 15 萬，記憶體會爆。
- **`kv_B` 是 held-out 集，不能加進訓練 mix。** 評估集從 `--eval-split` 抽樣，seed 用 `seed + 1000`；訓練樣本從 `--train-split` 抽。
- **不要改 `e3.py` 既有選項的預設值、評估集的抽樣方式或指標。** GPU 上已經有用這些設定跑出來的結果，改了就不能比。新功能做成新選項（預設關閉）或新檔案。
- **`kvpool.py` 的位置：** 池化後的 slot 保留原本 key 的 RoPE，後面的 token 用**真實位置**接著讀（cache 比較短，位置不連續）。改動 cache 或位置的處理後，一定要跑 `check_kvpool.py`（它用 `--keep-sink 0`，因為保留的 sink token 也會被池化進第一個 slot，等於出現兩次）。
- **`kvpool.py` 的 `--keep-sink` 預設是 4，不要拿掉。** LM 樣本沒有 prefix，第一個 token 被池化掉後，LM NLL 會從約 2.9 變成約 6.5。
- **`kvpool.py` 不取回原始區塊。** 取回等於把原始 token 放回去，要做的話另外加一個模式，並分開報數字。
- **新增 preset 或選項時，同步更新**：`e3/README.md` 的選項表、`e3/run_e3.sh`，必要的話還有 `e3/summarize.py`。

## 驗證

這個 repo 沒有測試套件，用下面這幾項檢查代替。

每次修改後：

```bash
python -m py_compile e3/*.py tools/*.py
bash -n e3/run_e3.sh scripts/reproduce_cpu.sh
```

改了 `e3/` 的話，在 CPU 上跑 smoke test。第一次會下載約 1 GB 的模型，之後每個 run 約 1–3 分鐘。一次只跑一個：每個 run 要幾 GB 記憶體，並行時可能被系統砍掉。

```bash
python e3/e3.py --preset write --out runs/smoke-write --train-split validation --eval-split test \
  --steps 4 --batch-size 2 --grad-accum 1 --n-eval 12 --n-quick 4 --eval-every 2 --probe 60 --show 1 \
  --lm-tokens 50000 --filler-tokens 100000
python e3/e3.py --preset read --out runs/smoke-read --train-split validation --eval-split test \
  --steps 3 --batch-size 2 --grad-accum 1 --ctx-min 160 --ctx-max 256 --eval-ctx 256 --raw-tail 32 \
  --n-eval 8 --n-quick 4 --eval-every 2 --show 1 --lm-tokens 100000 --filler-tokens 100000
python e3/e3.py --preset write --out runs/smoke-load --init-from runs/smoke-write/adapter.pt --steps 0 \
  --train-split validation --eval-split test --n-eval 8 --probe 0 --show 1 --lm-tokens 50000 --filler-tokens 100000
python e3/summarize.py runs/smoke-*/
```

改了 `kvpool.py`、`check_kvpool.py`，或 `e3.py` 裡被它共用的部分（`E3` 的 `build`/`run`/`evaluate`、`parse_args`、`make_eval_sets`、`train_sample`）的話，再跑：

```bash
python e3/check_kvpool.py
python e3/kvpool.py --preset write --out runs/smoke-kv-write --train-split validation --eval-split test \
  --steps 4 --batch-size 2 --grad-accum 1 --n-eval 12 --n-quick 4 --eval-every 2 --show 1 \
  --lm-tokens 50000 --filler-tokens 100000
python e3/kvpool.py --preset read --out runs/smoke-kv-read --train-split validation --eval-split test \
  --steps 3 --batch-size 2 --grad-accum 1 --ctx-min 160 --ctx-max 256 --eval-ctx 256 --raw-tail 32 \
  --n-eval 8 --n-quick 4 --eval-every 2 --show 1 --lm-tokens 100000 --filler-tokens 100000
python e3/kvpool.py --preset write --out runs/smoke-kv-load --init-from runs/smoke-kv-write/kvpool.pt --steps 0 \
  --train-split validation --eval-split test --n-eval 8 --show 1 --lm-tokens 50000 --filler-tokens 100000
python e3/summarize.py runs/smoke-kv-*/
```

通過的標準：
- `check_kvpool.py` 每一行都是 `OK`，結束碼是 0。
- 每個 smoke 指令都能跑完，各自產生 `final.json`。
- baseline 的 `full` 在 kv 集的 EM 接近 1.0。
- `none` 在 `by_region.compressed` 的 EM 是 0。

只跑幾步的 smoke test 證明不了「學得會」，要確認這件事得跑幾百步。網路擋住 Hugging Face 的 Xet 下載時，設定 `HF_HUB_DISABLE_XET=1`。

## 紀錄新結果

- **結果檔：** 放在 `results/<設定名稱>/`，包含 `config.json`、`final.json`、`metrics.jsonl`，不要放 `adapter.pt`、`kvpool.pt`。
- **文件：**
  - 在 `docs/experiments.md` 或 `e3/README.md` 補一節，寫清楚硬體、commit、指令和結果表。可以用 `python e3/summarize.py` 產生結果表。
  - 結論有變的話，同步更新 `README.md` 的「目前的結論」和 `docs/hypotheses.md` 的實驗狀態。

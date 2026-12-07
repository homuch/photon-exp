# tools

CPU 實驗用的腳本。多數腳本會在執行時 import 上游 repo 的模組（`bundle`、`converter`、`calibration_data`）或呼叫上游的 worker（`photon-core`），所以要先照 `scripts/reproduce_cpu.sh` 準備好上游 checkout。上游程式碼沒有複製進這個 repo，原因是上游 LICENSE 限制非商業使用。

跑的時候建議加上 `python -I`。

| 腳本 | 用途 | 需要 |
|---|---|---|
| `make_calib.py` | 用 WikiText-2 產生校正資料（JSONL）。LM 型 300 筆、檢索型 300 筆；驗證集是 LM 型 40 筆、檢索型 40 筆。資料刻意避開上游測試題的模板（沒有 green locker、access code、3 位數答案） | worker、GGUF、WikiText-2 parquet |
| `make_zero_prefix.py` | 產生 issue 裡的兩個 ablation sidecar：`identity`（gain 1，等於沒校正）、`zero_prefix`（gain 1e-6，等於摘要歸零） | 上游 checkout、GGUF |
| `eval_nll.py` | 計算驗證集回答部分的 NLL。HierGen 走 `photon-core calibrate-portable`，也就是跟推論相同的 C++ 路徑；完整 context 的基準用 transformers 載入同一個 GGUF 計算 | 上游 checkout、worker、torch、transformers、accelerate |
| `summarize.py` | 彙整 `tests/reading_comparison.py` 輸出的 JSONL，統計整體答對數，以及觸發壓縮的題目答對數 | — |
| `e1_probe.py` | E1 瓶頸探針：用線性 probe 測不同 chunk 表示裡，還能不能解出 3 位數代碼 | torch、transformers、scikit-learn、WikiText-2 parquet |
| `e1_sanity.py` | E1 的健全性檢查：在數字本身的位置，以及數字剛結束的下一個位置做 probe | 同上 |
| `gguf_diff.py` | 只下載兩個 GGUF 的 header，做成 sparse 檔，再比對 metadata 和 tensor 目錄。用在 Inkling bundle 的 `base.gguf` 對上 `isichan-ai` 的 `UD-Q4_K_XL` | gguf-py |
| `sample_compare.py` | 用 HTTP range request 抽樣比對兩個檔案中相同 tensor 的位元組 | curl、`gguf_diff.py` 的輸出 |
| `msg_query.py` | 確認 bundle 每個 block 的 `loop_msg_query`，是不是由上游兩個全域 query tensor 重新排列而成 | curl、gguf-py |

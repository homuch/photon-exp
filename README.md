# photon-exp

這裡整理了兩件事：
- 對非官方專案 [kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver)（以下稱「上游」）的審查和重現實驗。
- 後續驗證「把既有 LLM 轉成階層式、壓縮 KV 的模型，同時維持精度」的實驗。

這個 repo 跟富士通、PHOTON 論文作者、上游作者都沒有關係。

## 目前的結論

1. **上游不是論文的重現，也不是富士通的官方方法。** 富士通的方法沒有公開。上游是一種猜測的實作：凍結原模型，再加一個小 sidecar（[審查](docs/review.md)）。
2. **用公開原始碼可以 build，smoke test 和 PR #12 都能重現。** Inkling 範例的 base 重排和 sidecar 訓練，則無法從公開資源重建。
3. **在 Qwen2.5-0.5B 上，速度快約 70 倍，但只要觸發壓縮，精度就是 0/12**（16k token 的 prefill 從 124 秒降到 1 秒）。各種 ablation、`retrieval_tokens=32`，以及 75 倍的 Torch 校正（600 步）都救不回來（[實驗](docs/experiments.md)）。
4. **E1 線性 probe：** 凍結的模型不會自己把 chunk 摘要到固定位置。上游的 embedding 平均保留了「有哪些數字」，但丟了順序。要可用，就必須**訓練**模型把內容寫進摘要。
5. **E3（待 GPU 執行）：** 用 LoRA 訓練模型把每個 chunk 寫進 k 個 slot，並以完整 context 的原模型為老師做蒸餾。測試在 KV 縮小 8–64 倍時能保住多少精度（[E3](e3/README.md)）。

## 目錄

| 路徑 | 內容 |
|---|---|
| [`docs/review.md`](docs/review.md) | 上游審查：架構差異、安全性、performance claim、可重現性、Inkling bundle 驗證、硬體建議 |
| [`docs/experiments.md`](docs/experiments.md) | CPU 實驗：build、PR #12、讀解診斷、速度、Torch 校正、E1 |
| [`docs/hypotheses.md`](docs/hypotheses.md) | 對官方方法的猜測、社群貼文分析、實驗計畫 |
| [`e3/`](e3/) | E3 的訓練和評估程式（PyTorch，自動下載 HF 模型和資料） |
| [`tools/`](tools/) | CPU 實驗用的腳本（需要上游 checkout） |
| [`scripts/reproduce_cpu.sh`](scripts/reproduce_cpu.sh) | 從頭重跑 CPU 實驗 |
| [`results/cpu-qwen05/`](results/cpu-qwen05/) | CPU 實驗的原始結果（JSON / JSONL） |

## 在 GPU 上跑 E3

```bash
git clone https://github.com/homuch/photon-exp && cd photon-exp
pip install -r e3/requirements.txt      # torch 請先依 CUDA 版本安裝
bash e3/run_e3.sh a                     # 階段 A：單一 chunk 的寫入測試（4 個 run）
bash e3/run_e3.sh b                     # 階段 B：長文讀解（6 個 run）
python e3/summarize.py runs/*/
```

細節、硬體估計和判讀方式見 [e3/README.md](e3/README.md)。

## 授權注意

- 上游的 LICENSE 只允許非商業使用。`tools/` 和 `scripts/` 是在執行時呼叫上游程式碼，**沒有複製**進這個 repo。使用上游程式時，請自行確認授權條件。
- `e3/` 不依賴上游程式碼。

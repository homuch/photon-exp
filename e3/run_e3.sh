#!/usr/bin/env bash
# E3 on one GPU. Usage: bash e3/run_e3.sh [a|b|kv|all]   (default: all)
# Runs are independent; delete a run directory to redo it. Summary: python e3/summarize.py runs/*/
set -euo pipefail
cd "$(dirname "$0")/.."
STAGE="${1:-all}"
MODEL="${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
OUT="${OUT:-runs}"
EXTRA=("${@:2}")

run() {
  local name="$1"; shift
  if [[ -f "$OUT/$name/final.json" ]]; then echo "skip $name (done)"; return; fi
  rm -rf "$OUT/$name"; mkdir -p "$OUT/$name"
  echo "=== $name: $*"
  python "${SCRIPT:-e3/e3.py}" --model "$MODEL" --out "$OUT/$name" "$@" "${EXTRA[@]}" 2>&1 | tee "$OUT/$name/log.txt"
}
runkv() { SCRIPT=e3/kvpool.py run "$@"; }

if [[ "$STAGE" == a || "$STAGE" == all ]]; then
  # Stage A: one 64-token chunk with a 3-digit code. Can trained slots carry it at all?
  run a-k8      --preset write --mem-tokens 8          # 8:1
  run a-k4      --preset write --mem-tokens 4          # 16:1
  run a-k1      --preset write --mem-tokens 1          # 64:1, the upstream repo's chunk ratio
  run a-k8-noae --preset write --mem-tokens 8 --ae 0   # without the reconstruction loss
fi

if [[ "$STAGE" == b || "$STAGE" == all ]]; then
  # Stage B: 256-1024 token contexts; eval on held-out template (kv_B), SQuAD and WikiText-103 LM.
  run b-k8        --preset read --mem-tokens 8
  run b-k4        --preset read --mem-tokens 4
  run b-k1        --preset read --mem-tokens 1
  run b-k8-lmonly --preset read --mem-tokens 8 --mix lm:1   # generic text only: does retrieval emerge?
  run b-k8-dec    --preset read --mem-tokens 8 --decoder-lora
  run b-k8-head   --preset read --mem-tokens 8 --raw-head 64
fi

if [[ "$STAGE" == kv || "$STAGE" == all ]]; then
  # KV-pool baseline (photon-plugin style): same data, eval sets and KV budget, but the chunk is pooled
  # inside the frozen model's KV cache instead of being written into slots by a trained encoder.
  runkv kv-a-k8 --preset write --mem-tokens 8
  runkv kv-a-k1 --preset write --mem-tokens 1
  runkv kv-b-k8 --preset read --mem-tokens 8
  runkv kv-b-k1 --preset read --mem-tokens 1
fi

python e3/summarize.py "$OUT"/*/

#!/usr/bin/env bash
# Re-run the CPU experiments in docs/experiments.md (Qwen2.5-0.5B-Instruct Q8_0, no GPU needed).
#   WORK=/path/to/workdir bash scripts/reproduce_cpu.sh
# Needs git, cmake, a C++17 compiler, Python 3.10+, ~15 GB disk, network access to github.com and huggingface.co.
# Each .photon bundle is ~650 MB and the extraction cache adds a copy per bundle.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${WORK:-$PWD/work}"
UPSTREAM_COMMIT=c3a242c7cd7fe75e4ad0927ea9a104b7cf719afa   # alpha1.1.1, merge of PR #12
BEFORE_PR12=59f82b0                                       # parent used for the PR #12 comparison
LLAMA_COMMIT=527b67126edabbaec810786ef4ffa98046f6e7b0     # pinned by upstream
GGUF_URL=https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q8_0.gguf
GGUF_SHA=ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e
WT2=https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1
mkdir -p "$WORK"/{models,data,out}
cd "$WORK"

# --- 1. upstream, llama.cpp, worker ----------------------------------------------------------
[[ -d src ]] || git clone https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver.git src
git -C src checkout -q "$UPSTREAM_COMMIT"
[[ -d llama.cpp ]] || git clone https://github.com/ggml-org/llama.cpp.git llama.cpp
git -C llama.cpp checkout -q "$LLAMA_COMMIT"
[[ -d venv ]] || python3 -m venv venv
. venv/bin/activate
pip install -q numpy jinja2 ./llama.cpp/gguf-py torch transformers accelerate pyarrow scikit-learn
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DGGML_CUDA=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF
cmake --build llama.cpp/build --target llama llama-simple --parallel
(cd src && python build.py --llama-source ../llama.cpp --llama-lib ../llama.cpp/build/bin)
(cd src && python tests/smoke.py)
WORKER="$WORK/src/.build/photon-core"
SIMPLE="$WORK/llama.cpp/build/bin/llama-simple"

# --- 2. model and data -------------------------------------------------------------------------
MODEL="$WORK/models/qwen2.5-0.5b-instruct-q8_0.gguf"
[[ -f "$MODEL" ]] || curl -sSL "$GGUF_URL" -o "$MODEL"
echo "$GGUF_SHA  $MODEL" | sha256sum -c
for f in train validation; do
  [[ -f data/wt2-$f.parquet ]] || curl -sSL "$WT2/$f-00000-of-00001.parquet" -o data/wt2-$f.parquet
done

# --- 3. PR #12 compute buffer -------------------------------------------------------------------
convert() { python src/converter.py --worker "$WORKER" convert "$MODEL" "$@"; }
[[ -f out/qwen05-auto.photon ]] || convert out/qwen05-auto.photon --sidecar-dir out/none
if [[ ! -x before-worker/photon-core ]]; then
  git -C src worktree add -q ../before "$BEFORE_PR12"
  (cd before && python build.py --llama-source ../llama.cpp --llama-lib ../llama.cpp/build/bin \
     --output ../before-worker/photon-core)
fi
python -I -c "print(' red' * 16401, end='')" > out/red16401.txt
(cd src && python tests/hiergen_buffers.py ../out/qwen05-auto.photon --baseline-worker ../before-worker/photon-core \
   --bundle-cache ../out/cache < ../out/red16401.txt)

# --- 4. speed at 16k tokens (speed only; output quality is checked below) -----------------------
"$SIMPLE" -m "$MODEL" -n 32 "$(cat out/red16401.txt)" > out/base-long.out 2> out/base-long.err
grep -E 'prompt eval time|eval time|total time' out/base-long.err
python src/converter.py --worker "$WORKER" run out/qwen05-auto.photon --bundle-cache out/cache --max-tokens 32 \
  --threads "$(nproc)" < out/red16401.txt > out/hier-long.json
cat out/hier-long.json; echo

# --- 5. bundles for the ablation / calibration comparison --------------------------------------
[[ -f out/qwen05-recall32.photon ]] || convert out/qwen05-recall32.photon --sidecar-dir out/none --retrieval-tokens 32
python -I "$HERE/tools/make_zero_prefix.py" src "$MODEL" out
for n in identity zero_prefix; do
  [[ -f out/qwen05-$n.photon ]] || convert out/qwen05-$n.photon --sidecar out/sidecar-$n.gguf --retrieval-tokens 0
done
python -I "$HERE/tools/make_calib.py" --train-parquet data/wt2-train.parquet --valid-parquet data/wt2-validation.parquet \
  --worker "$WORKER" --gguf "$MODEL" --out data/calib
for run in mixed lm; do   # 600 steps of the upstream Torch calibration backend (~75x its default budget)
  [[ -f out/qwen05-torch-$run.photon ]] || convert out/qwen05-torch-$run.photon --sidecar-dir out/none \
    --calibration-backend torch --train data/calib/train_$run.jsonl --validation data/calib/valid_mixed.jsonl \
    --steps 600 --lr 1e-3
done

# --- 6. reading / boundary diagnostics (upstream tests/reading_comparison.py) -------------------
for b in auto recall32 identity zero_prefix torch-mixed torch-lm; do
  for s in reading boundary; do
    (cd src && python tests/reading_comparison.py "$MODEL" ../out/qwen05-$b.photon --llama-simple "$SIMPLE" \
       --bundle-cache ../out/cache --suite $s) > out/$b-$s.jsonl
  done
done
python -I "$HERE/tools/summarize.py" out/*-reading.jsonl out/*-boundary.jsonl

# --- 7. response NLL through the native HierGen path vs. full context ---------------------------
python -I "$HERE/tools/eval_nll.py" --repo src --worker "$WORKER" --gguf "$MODEL" --cache out/cache \
  --valid lm=data/calib/valid_lm.jsonl --valid retrieval=data/calib/valid_retrieval.jsonl \
  --bundle zero_prefix=out/qwen05-zero_prefix.photon --bundle identity=out/qwen05-identity.photon \
  --bundle auto-native=out/qwen05-auto.photon --bundle torch-mixed=out/qwen05-torch-mixed.photon \
  --bundle torch-lm=out/qwen05-torch-lm.photon --full-context | grep '^{' | tee out/nll-results.jsonl

# --- 8. E1 bottleneck probe (~30 min on 4 cores) -------------------------------------------------
python -I "$HERE/tools/e1_probe.py" --gguf "$MODEL" --parquet data/wt2-train.parquet --out out/e1-results.json
python -I "$HERE/tools/e1_sanity.py" "$MODEL" data/wt2-train.parquet

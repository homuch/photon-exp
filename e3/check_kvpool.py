"""Sanity check for kvpool.py: with one cached token per slot the pooling is the identity at init, so the
KV-pool path must reproduce the full-context logits. This catches position and cache-layout mistakes.

  python e3/check_kvpool.py [--model Qwen/Qwen2.5-0.5B-Instruct] [--hf-cache DIR]

Prints the largest logit difference per case and exits non-zero if a case fails. Runs on CPU in fp32.
"""
import argparse
import random
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
import kvpool as K  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--hf-cache", default=None)
    p.add_argument("--tol", type=float, default=1e-3)
    args = p.parse_args()
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(args.model, cache_dir=args.hf_cache)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, cache_dir=args.hf_cache).eval()
    for param in model.parameters():
        param.requires_grad_(False)
    sampler = D.Sampler(tok, D.wikitext_articles("test", args.hf_cache), None, 60_000, 60_000, 0)
    rng = random.Random(1)
    cfg = model.config.get_text_config()
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    ok = True
    for preset, extra in (("write", []), ("read", ["--raw-tail", "32"])):
        # --keep-sink 0: kept sink tokens would also sit in the first slot, i.e. appear twice
        a = K.parse_args(["--preset", preset, "--out", "unused", "--mem-tokens", "64", "--keep-sink", "0", *extra])
        kv = K.KVModel(model, K.KVPool(cfg.num_hidden_layers, head_dim, 1), a)
        if preset == "write":
            batch = [sampler.kv_sample(rng, 64, "A", 1, (3, 3)) for _ in range(3)]
        else:  # mixed lengths -> several cache-length groups, plus an LM sample without a query
            batch = [sampler.kv_sample(rng, n, "A", 2, (3, 3)) for n in (160, 200, 256)]
            batch.append(sampler.lm_sample(rng, 200, 16))
        counts = [len(s["target"]) for s in batch]
        full = kv.run(kv.build(batch, "full")[0], counts, None)
        pooled, _ = kv.run_kv(kv.build(batch, "kvpool")[0], counts)
        diff = (full - pooled).abs().max().item()
        same_gen = kv.generate(batch[0], "full", max_new=6) == kv.generate(batch[0], "kvpool", max_new=6)
        passed = diff < args.tol and same_gen
        ok &= passed
        print(f"{preset}: max |full - kvpool| = {diff:.2e}, same greedy output: {same_gen} -> "
              f"{'OK' if passed else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

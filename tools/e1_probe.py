"""E1: where is a fact lost? Linear probes on chunk representations.

Each sample is a 64-token chunk of WikiText filler (sentences without digits) with one inserted fact
"The {color} {object} is labeled with code {ddd}." at a random token position.
Per digit position we fit a 10-way logistic-regression probe on several chunk representations:

  a1  repo summary: uniform mean of input embeddings, RMS-normalized (identity sidecar)
  a2  repo parent: base model's final hidden state after reading a1 as its only input
  a3  repo chunker ceiling: 4 group means of input embeddings concatenated (input to chunk_down)
  b1  contextual: base model reads the chunk, final-layer (post-norm) hidden at the last token
  b2  contextual: mean of final-layer hidden states over the chunk
  b3  contextual: layer-12 residual stream at the last token
  b4  contextual multi-slot: final-layer hidden at every 8th token, 8 slots concatenated

Reports held-out per-digit and exact (all three digits) accuracy; chance is 10% and 0.1%.
"""
import argparse
import json
import math
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

CHUNK = 64
COLORS = ["red", "blue", "yellow", "purple", "orange", "silver", "white", "black", "brown", "pink"]
OBJECTS = ["crate", "drawer", "cabinet", "folder", "box", "case", "bin", "trunk", "satchel", "canister"]


def filler_ids(tokenizer, parquet, limit_tokens):
    sys.path.insert(0, str(Path(__file__).parent))
    from make_calib import articles
    ids = []
    for doc in articles(parquet):
        for sentence in re.split(r"(?<=[.!?]) ", doc):
            if not re.search(r"\d", sentence):
                ids.extend(tokenizer.encode(" " + sentence, add_special_tokens=False))
        if len(ids) > limit_tokens:
            break
    return ids


def make_samples(tokenizer, filler, count, rng):
    samples = []
    for _ in range(count):
        code = rng.randint(100, 999)
        c, o = rng.choice(COLORS), rng.choice(OBJECTS)
        fact = tokenizer.encode(f" The {c} {o} is labeled with code {code}.", add_special_tokens=False)
        start = rng.randint(0, len(filler) - CHUNK)
        base = filler[start:start + CHUNK - len(fact)]
        pos = rng.randint(0, len(base))
        ids = base[:pos] + fact + base[pos:]
        assert len(ids) == CHUNK
        digits = [int(ch) for ch in str(code)]
        samples.append({"ids": ids, "digits": digits, "fact_pos": pos})
    return samples


@torch.no_grad()
def features(model, samples, scale, batch=32):
    embed = model.get_input_embeddings()
    out = {k: [] for k in ("a1", "a2", "a3", "b1", "b2", "b3", "b4")}
    for i in range(0, len(samples), batch):
        ids = torch.tensor([s["ids"] for s in samples[i:i + batch]])
        x = embed(ids).float()                                    # [B, 64, d]
        mean = x.mean(1)
        a1 = scale * mean / mean.square().mean(-1, keepdim=True).sqrt()
        a2 = model.model(inputs_embeds=a1[:, None, :]).last_hidden_state[:, -1]
        a3 = x.reshape(x.shape[0], 4, CHUNK // 4, -1).mean(2).flatten(1)
        run = model.model(input_ids=ids, output_hidden_states=True)
        last = run.last_hidden_state
        out["a1"].append(a1); out["a2"].append(a2); out["a3"].append(a3)
        out["b1"].append(last[:, -1]); out["b2"].append(last.mean(1))
        out["b3"].append(run.hidden_states[12][:, -1])
        out["b4"].append(last[:, 7::8].flatten(1))
        print(f"features {min(i + batch, len(samples))}/{len(samples)}", file=sys.stderr, flush=True)
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def probe(train_x, train_y, val_x, val_y, test_x):
    scaler = StandardScaler().fit(train_x)
    tx, vx, sx = scaler.transform(train_x), scaler.transform(val_x), scaler.transform(test_x)
    best = None
    for c in (0.003, 0.03, 0.3):
        clf = LogisticRegression(C=c, max_iter=3000).fit(tx, train_y)
        acc = (clf.predict(vx) == val_y).mean()
        if best is None or acc > best[0]:
            best = (acc, c, clf)
    return best[2].predict(sx), best[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gguf", type=Path, required=True)
    p.add_argument("--parquet", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train", type=int, default=3000)
    p.add_argument("--val", type=int, default=500)
    p.add_argument("--test", type=int, default=1000)
    a = p.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(4)
    rng = random.Random(1)
    tokenizer = AutoTokenizer.from_pretrained(str(a.gguf.parent), gguf_file=a.gguf.name)
    model = AutoModelForCausalLM.from_pretrained(str(a.gguf.parent), gguf_file=a.gguf.name,
                                                 local_files_only=True, dtype=torch.float32).eval()
    table = model.get_input_embeddings().weight
    scale = table[:512].float().square().mean().sqrt().item()   # same statistic as the repo's calibrators
    probe_digits = tokenizer.encode(" 517", add_special_tokens=False)
    print("tokenization of ' 517':", [tokenizer.decode([t]) for t in probe_digits], file=sys.stderr)

    filler = filler_ids(tokenizer, a.parquet, 400_000)
    total = a.train + a.val + a.test
    samples = make_samples(tokenizer, filler, total, rng)
    feats = features(model, samples, scale)
    y = np.array([s["digits"] for s in samples])
    pos = np.array([s["fact_pos"] for s in samples])
    tr, va, te = slice(0, a.train), slice(a.train, a.train + a.val), slice(a.train + a.val, total)

    results = {}
    for name, x in feats.items():
        preds, cs = [], []
        for d in range(3):
            pred, c = probe(x[tr], y[tr, d], x[va], y[va, d], x[te])
            preds.append(pred); cs.append(c)
        preds = np.stack(preds, 1)
        per_digit = (preds == y[te]).mean(0)
        exact = (preds == y[te]).all(1).mean()
        # Does the probe recover the digit set even when it misses the order?
        in_set = np.mean([[preds[i, d] in set(y[te][i]) for d in range(3)] for i in range(len(preds))])
        thirds = {}
        for label, lo, hi in (("early", 0, 18), ("middle", 18, 36), ("late", 36, 64)):
            m = (pos[te] >= lo) & (pos[te] < hi)
            thirds[label] = round(float((preds[m] == y[te][m]).all(1).mean()), 3) if m.any() else None
        results[name] = {"dims": int(x.shape[1]), "per_digit": [round(float(v), 3) for v in per_digit],
                         "exact": round(float(exact), 3), "pred_digit_in_true_set": round(float(in_set), 3),
                         "exact_by_fact_position": thirds, "C": cs}
        print(json.dumps({name: results[name]}), flush=True)

    # Sanity control: permuted labels on the strongest feature must fall to chance.
    perm = np.random.default_rng(0).permutation(a.train)
    pred, _ = probe(feats["b4"][tr], y[tr, 0][perm], feats["b4"][va], y[va, 0], feats["b4"][te])
    results["control_b4_permuted_digit1"] = round(float((pred == y[te, 0]).mean()), 3)
    print(json.dumps({"control_b4_permuted_digit1": results["control_b4_permuted_digit1"]}), flush=True)
    a.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()

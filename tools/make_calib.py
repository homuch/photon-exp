"""Build PHOTON calibration JSONL from WikiText-2 plus synthetic retrieval prompts.

Two kinds of rows, both {"prompt", "response"}:
  lm         plain article text followed by its true continuation (language-model objective)
  retrieval  Qwen chat prompt: a fact hidden in WikiText filler, then a question; answer is the code

Retrieval rows avoid the test templates in tests/reading_comparison.py
(no "green locker", no "access code", no "Record i:" filler, no 3-digit answers).
Rows are kept only if the worker tokenizes them with chunk <= prompt_tokens < total <= max_tokens.
"""
import argparse
import json
import random
import re
import subprocess
from pathlib import Path

import pyarrow.parquet as pq

COLORS = ["red", "blue", "yellow", "purple", "orange", "silver", "white", "black", "brown", "pink"]
OBJECTS = ["crate", "drawer", "cabinet", "folder", "box", "case", "bin", "trunk", "satchel", "canister"]
FACTS = [
    "Note: the {c} {o} is labeled with code {k}.",
    "For reference, the label on the {c} {o} reads {k}.",
    "The {c} {o} was tagged with the number {k}.",
]
QUESTIONS = [
    "What code is the {c} {o} labeled with? Reply with only the code.",
    "Which number is on the label of the {c} {o}? Answer with the number only.",
]


def clean(text):
    text = text.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    text = re.sub(r" ([,.;:!?)])", r"\1", text)
    text = re.sub(r"([(]) ", r"\1", text)
    text = text.replace(" 's", "'s").replace(" n't", "n't")
    return re.sub(r"\s+", " ", text).strip()


def articles(path):
    lines = pq.read_table(path).column("text").to_pylist()
    docs, current = [], []
    for line in lines:
        if re.fullmatch(r" = [^=].* = \n", line):
            if current:
                docs.append(clean(" ".join(current)))
            current = []
        elif line.strip() and not line.startswith(" = "):
            current.append(line)
    if current:
        docs.append(clean(" ".join(current)))
    return [d for d in docs if len(d) > 1500]


def cut_words(text, start, length):
    """Return text[start:start+length] trimmed to whole words, without a trailing space."""
    piece = text[start:start + length]
    return piece[: piece.rfind(" ")] if " " in piece else piece


def lm_rows(docs, count, rng):
    rows = []
    while len(rows) < count:
        doc = rng.choice(docs)
        plen = rng.randint(300, 3000)
        if len(doc) < plen + 400:
            continue
        start = rng.randint(0, len(doc) - plen - 400)
        start = doc.find(" ", start) + 1
        prompt = cut_words(doc, start, plen)
        rest = doc[start + len(prompt):]
        response = cut_words(rest, 0, rng.randint(120, 260))
        if prompt and response.startswith(" ") and len(response) > 40:
            rows.append({"kind": "lm", "prompt": prompt, "response": response})
    return rows


def sentences(docs, rng, count):
    doc = rng.choice(docs)
    parts = re.split(r"(?<=[.!?]) ", doc)
    start = rng.randint(0, max(0, len(parts) - count))
    return parts[start:start + count]


def retrieval_rows(docs, count, rng):
    rows = []
    while len(rows) < count:
        filler = sentences(docs, rng, rng.randint(3, 30))
        c, o = rng.choice(COLORS), rng.choice(OBJECTS)
        digits = rng.choice([2, 4, 5])
        k = str(rng.randint(10 ** (digits - 1), 10 ** digits - 1))
        fact = rng.choice(FACTS).format(c=c, o=o, k=k)
        filler.insert(rng.randint(0, len(filler)), fact)
        question = rng.choice(QUESTIONS).format(c=c, o=o)
        prompt = ("<|im_start|>user\n" + " ".join(filler) + "\n" + question
                  + "<|im_end|>\n<|im_start|>assistant\n")
        rows.append({"kind": "retrieval", "prompt": prompt, "response": k + "<|im_end|>"})
    return rows


def keep_tokenizable(rows, worker, gguf, chunk, maximum):
    """Tokenize with the PHOTON worker; drop rows that fail the boundary or length checks."""
    kept, pending = [], list(rows)
    while pending:
        raw = "".join(json.dumps({"prompt": r["prompt"], "response": r["response"]}, ensure_ascii=False) + "\n"
                      for r in pending)
        call = subprocess.run([str(worker), "tokenize-portable", str(gguf)], input=raw,
                              capture_output=True, encoding="utf-8")
        out = [json.loads(line) for line in call.stdout.splitlines()]
        for row, enc in zip(pending, out):
            if chunk <= enc["prompt_tokens"] < len(enc["ids"]) <= maximum:
                kept.append({**row, "prompt_tokens": enc["prompt_tokens"], "tokens": len(enc["ids"])})
        if call.returncode == 0:
            break
        pending = pending[len(out) + 1:]  # skip the row the worker rejected
    return kept


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-parquet", type=Path, required=True)
    p.add_argument("--valid-parquet", type=Path, required=True)
    p.add_argument("--worker", type=Path, required=True)
    p.add_argument("--gguf", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--chunk", type=int, default=64)
    p.add_argument("--max-tokens", type=int, default=1024)
    a = p.parse_args()
    rng = random.Random(20261207)
    a.out.mkdir(parents=True, exist_ok=True)
    train_docs, valid_docs = articles(a.train_parquet), articles(a.valid_parquet)
    sets = {
        "train_lm": lm_rows(train_docs, 340, rng),
        "train_retrieval": retrieval_rows(train_docs, 340, rng),
        "valid_lm": lm_rows(valid_docs, 48, rng),
        "valid_retrieval": retrieval_rows(valid_docs, 48, rng),
    }
    limits = {"train_lm": 300, "train_retrieval": 300, "valid_lm": 40, "valid_retrieval": 40}
    kept = {}
    for name, rows in sets.items():
        kept[name] = keep_tokenizable(rows, a.worker, a.gguf, a.chunk, a.max_tokens)[: limits[name]]
        toks = [r["prompt_tokens"] for r in kept[name]]
        print(f"{name}: kept {len(kept[name])}/{len(rows)}, prompt tokens min/median/max "
              f"{min(toks)}/{sorted(toks)[len(toks)//2]}/{max(toks)}")

    def write(name, rows):
        with (a.out / name).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({"prompt": r["prompt"], "response": r["response"]}, ensure_ascii=False) + "\n")

    mixed = kept["train_lm"] + kept["train_retrieval"]
    rng.shuffle(mixed)
    write("train_mixed.jsonl", mixed)
    write("train_lm.jsonl", kept["train_lm"])
    write("valid_mixed.jsonl", kept["valid_lm"] + kept["valid_retrieval"])
    write("valid_lm.jsonl", kept["valid_lm"])
    write("valid_retrieval.jsonl", kept["valid_retrieval"])


if __name__ == "__main__":
    main()

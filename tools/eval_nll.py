"""Token-weighted response NLL on validation JSONL: HierGen via the native worker vs. full-context base model.

HierGen numbers come from `photon-core calibrate-portable`, i.e. the same C++ hiergen path used at inference.
The full-context reference uses Transformers on the same GGUF (dequantized to FP32).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path


def encode(worker, gguf, rows):
    raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    call = subprocess.run([str(worker), "tokenize-portable", str(gguf)], input=raw,
                          capture_output=True, encoding="utf-8", check=True)
    return [json.loads(l) for l in call.stdout.splitlines()]


def hiergen_nll(worker, gguf, hierarchy, encoded):
    request = {"hierarchy": hierarchy, "examples": encoded}
    call = subprocess.run([str(worker), "calibrate-portable", str(gguf), "4", "cpu"],
                          input=json.dumps(request) + "\n", capture_output=True, encoding="utf-8",
                          env={"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin"})
    out = json.loads(call.stdout.splitlines()[-1])
    if "error" in out:
        raise RuntimeError(out["error"])
    return out["nll"], out["tokens"]


def full_nll(gguf, encoded):
    import torch
    from transformers import AutoModelForCausalLM
    torch.set_num_threads(4)
    model = AutoModelForCausalLM.from_pretrained(str(gguf.parent), gguf_file=gguf.name,
                                                 local_files_only=True, dtype=torch.float32).eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for row in encoded:
            ids = torch.tensor(row["ids"])[None]
            logits = model(ids).logits[0, :-1].float()
            target = ids[0, 1:]
            start = row["prompt_tokens"] - 1
            loss = torch.nn.functional.cross_entropy(logits[start:], target[start:], reduction="sum")
            total += loss.item()
            count += target[start:].numel()
    return total / count, count


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--worker", type=Path, required=True)
    p.add_argument("--gguf", type=Path, required=True)
    p.add_argument("--bundle", action="append", default=[], help="label=path.photon")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--valid", action="append", required=True, help="label=path.jsonl")
    p.add_argument("--full-context", action="store_true")
    p.add_argument("--repo", type=Path, required=True)
    a = p.parse_args()
    sys.path.insert(0, str(a.repo))
    from bundle import resolve

    sets = {}
    for item in a.valid:
        label, path = item.split("=", 1)
        rows = [json.loads(l) for l in Path(path).read_text().splitlines()]
        sets[label] = encode(a.worker, a.gguf, [{"prompt": r["prompt"], "response": r["response"]} for r in rows])
    results = {}
    for item in a.bundle:
        label, path = item.split("=", 1)
        config = resolve(Path(path), a.cache)
        for name, encoded in sets.items():
            nll, tokens = hiergen_nll(a.worker, a.gguf, config["hierarchy"], encoded)
            results[(label, name)] = nll
            print(json.dumps({"model": label, "set": name, "nll": round(nll, 4), "tokens": tokens}), flush=True)
    if a.full_context:
        for name, encoded in sets.items():
            nll, tokens = full_nll(a.gguf, encoded)
            print(json.dumps({"model": "full-context base", "set": name, "nll": round(nll, 4), "tokens": tokens}), flush=True)


if __name__ == "__main__":
    main()

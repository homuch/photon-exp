"""E3: can trained memory slots carry a compressed chunk's content to a frozen decoder?

E1 showed that a frozen model does not summarize a chunk into any fixed position by itself, and that the
upstream repo's embedding-mean summary loses digit order. E3 trains the writing step instead
(ICAE / gist-token style) and asks how much of the full-context behaviour survives.

  encoder  the base model + LoRA "enc" reads each chunk of C raw tokens followed by k learned memory
           tokens; the final hidden states at the memory positions go through a small converter and
           become k slot vectors (input-embedding space). Chunks are encoded independently, like the
           repo's chunker, so the compressed part of the KV cache is k/C of the original.
  decoder  the frozen base model (or + LoRA "dec" with --decoder-lora) reads
           prefix | raw head | slots of every chunk | raw tail | query | target
  teacher  the frozen base model with the full raw context; loss = CE(target) + kd * KL(teacher || student)
           + ae * reconstruction of one chunk from its own slots.

Baselines use the same code path: "full" (teacher) and "none" (compressed chunks dropped, no slots),
which plays the role of the upstream issue's zero_prefix condition.

Exact match is teacher-forced: every target token, including the end-of-turn token, must be the argmax
given the gold prefix. That is equivalent to greedy decoding producing exactly the gold answer.

Presets: --preset write  one 64-token chunk holding a 3-digit code; can the slots carry it at all?
         --preset read   256-1024 token contexts, LM + retrieval training, held-out template and SQuAD eval.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
import lora  # noqa: E402

PRESETS = {
    "write": dict(chunk=64, mem_tokens=8, raw_head=0, raw_tail=0, ctx_min=64, ctx_max=64, eval_ctx=64,
                  mix="kv:1", n_facts="1-1", train_digits="3-3", eval_facts=1, steps=1500,
                  eval_sets="kv_A,kv_B", probe=2500),
    "read": dict(chunk=64, mem_tokens=8, raw_head=0, raw_tail=64, ctx_min=256, ctx_max=1024, eval_ctx=1024,
                 mix="lm:0.5,kv:0.5", n_facts="1-4", train_digits="2-5", eval_facts=2, steps=4000,
                 eval_sets="lm,kv_A,kv_B,squad", probe=0),
}
MODES = ("full", "none", "e3")


def int_range(text):
    lo, _, hi = str(text).partition("-")
    return int(lo), int(hi or lo)


class Compressor(nn.Module):
    """Learned memory-token embeddings, the AE marker, and the hidden-state -> embedding converter."""

    def __init__(self, init_rows, ae_row, emb_rms):
        super().__init__()
        d, device = init_rows.shape[1], init_rows.device
        self.mem = nn.Parameter(init_rows.float().clone())
        self.ae = nn.Parameter(ae_row.float().clone()[None])
        self.proj = nn.Linear(d, d, device=device)
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(d, device=device))
            self.proj.bias.zero_()
        # fixed output scale: the input-embedding RMS; proj (identity at init) learns any rescaling
        self.register_buffer("gain", torch.tensor(float(emb_rms), device=device))

    def convert(self, h):
        h = h.float()
        h = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + 1e-6)
        return self.gain * self.proj(h)


class E3:
    def __init__(self, model, comp, args):
        self.model, self.comp, self.a = model, comp, args
        self.backbone = model.model
        self.head = model.get_output_embeddings()
        self.table = model.get_input_embeddings()
        self.device = self.table.weight.device
        self.dtype = self.table.weight.dtype
        self.dec = "dec" if args.decoder_lora else None

    def emb(self, ids):
        return self.table(torch.tensor(ids, dtype=torch.long, device=self.device))

    def layout(self, s):
        a, doc = self.a, s["doc"]
        head, rest = doc[:a.raw_head], doc[a.raw_head:]
        n = max(0, (len(rest) - a.raw_tail) // a.chunk)
        chunks = [rest[i * a.chunk:(i + 1) * a.chunk] for i in range(n)]
        tail = rest[n * a.chunk:]
        region = None
        if s["span"] is not None:
            lo, hi = len(head), len(head) + n * a.chunk
            x, y = s["span"]
            region = "raw" if (y <= lo or x >= hi) else "compressed" if (x >= lo and y <= hi) else "straddle"
        return head, chunks, tail, region

    def encode(self, chunks):
        """chunks: list of C-token lists -> slots [N, k, d] in the model dtype."""
        k = self.a.mem_tokens
        ids = torch.tensor(chunks, dtype=torch.long, device=self.device)
        mem = self.comp.mem.to(self.dtype)[None].expand(len(chunks), -1, -1)
        with lora.use("enc"):
            h = self.backbone(inputs_embeds=torch.cat([self.table(ids), mem], 1), use_cache=False).last_hidden_state
        return self.comp.convert(h[:, -k:]).to(self.dtype)

    def build(self, batch, mode, with_target=True):
        """Input embeddings ([L, d] per sample) for mode full / none / e3, plus the slots and layouts."""
        lays = [self.layout(s) for s in batch]
        slots = None
        if mode == "e3":
            chunks = [c for _, ch, _, _ in lays for c in ch]
            slots = self.encode(chunks) if chunks else None
        seqs, j = [], 0
        for s, (head, chunks, tail, _) in zip(batch, lays):
            end = s["target"] if with_target else []
            if mode == "full":
                seqs.append(self.emb(s["prefix"] + s["doc"] + s["query"] + end))
                continue
            parts = [self.emb(s["prefix"] + head)]
            if mode == "e3" and chunks:
                parts.append(slots[j:j + len(chunks)].reshape(-1, slots.shape[-1]))
                j += len(chunks)
            parts.append(self.emb(tail + s["query"] + end))
            seqs.append(torch.cat(parts))
        return seqs, slots, lays

    def hidden(self, seqs, adapter):
        lens = [x.shape[0] for x in seqs]
        x = pad_sequence(seqs, batch_first=True)
        mask = (torch.arange(x.shape[1], device=self.device)[None]
                < torch.tensor(lens, device=self.device)[:, None]).long()
        with lora.use(adapter):
            return self.backbone(inputs_embeds=x, attention_mask=mask, use_cache=False).last_hidden_state, lens

    def run(self, seqs, counts, adapter):
        """Logits [sum(counts), V] (fp32) predicting the last counts[i] tokens of each sequence."""
        h, lens = self.hidden(seqs, adapter)
        rows, cols = [], []
        for i, (n, m) in enumerate(zip(lens, counts)):
            rows += [i] * m
            cols += range(n - m - 1, n - 1)
        return self.head(h[rows, cols]).float()

    def adapter(self, mode):
        return self.dec if mode == "e3" else None

    def loss(self, batch):
        a = self.a
        seqs, slots, lays = self.build(batch, "e3")
        counts = [len(s["target"]) for s in batch]
        targets = torch.tensor([t for s in batch for t in s["target"]], device=self.device)
        seg = torch.tensor([i for i, m in enumerate(counts) for _ in range(m)], device=self.device)
        logp = F.log_softmax(self.run(seqs, counts, self.dec), -1)
        ce = -logp.gather(1, targets[:, None])[:, 0]
        kl = torch.zeros_like(ce)
        if a.kd > 0:
            with torch.no_grad():
                teacher = F.log_softmax(self.run(self.build(batch, "full")[0], counts, None), -1)
            kl = (teacher.exp() * (teacher - logp)).sum(-1)

        def per_sample(v):  # mean over each sample's target tokens, then over samples
            total = torch.zeros(len(batch), device=self.device).index_add(0, seg, v)
            return (total / torch.bincount(seg, minlength=len(batch)).clamp(min=1)).mean()

        ce_s, kl_s = per_sample(ce), per_sample(kl)
        total = ce_s + a.kd * kl_s
        ae = torch.zeros((), device=self.device)
        if a.ae > 0 and slots is not None:
            ae_seqs, ae_targets, j = [], [], 0
            for _, chunks, _, _ in lays:
                if chunks:
                    pick = random.randrange(len(chunks))
                    ae_seqs.append(torch.cat([slots[j + pick], self.comp.ae.to(self.dtype), self.emb(chunks[pick])]))
                    ae_targets += chunks[pick]
                    j += len(chunks)
            logits = self.run(ae_seqs, [a.chunk] * len(ae_seqs), self.dec)
            ae = F.cross_entropy(logits, torch.tensor(ae_targets, device=self.device))
            total = total + a.ae * ae
        return total, {"ce": ce_s.item(), "kl": kl_s.item(), "ae": ae.item()}

    @torch.no_grad()
    def evaluate(self, samples, mode, batch_size):
        nll_sum = tok = correct = 0.0
        rows = []
        for i in range(0, len(samples), batch_size):
            batch = samples[i:i + batch_size]
            seqs, _, lays = self.build(batch, mode)
            counts = [len(s["target"]) for s in batch]
            logits = self.run(seqs, counts, self.adapter(mode))
            targets = torch.tensor([t for s in batch for t in s["target"]], device=self.device)
            nll = F.cross_entropy(logits, targets, reduction="none")
            hit = logits.argmax(-1) == targets
            nll_sum += nll.sum().item()
            tok += len(targets)
            correct += hit.sum().item()
            k = 0
            for s, m, lay in zip(batch, counts, lays):
                rows.append({"em": bool(hit[k:k + m].all()), "nll": nll[k:k + m].mean().item(), "region": lay[3]})
                k += m
        out = {"n": len(rows), "nll": nll_sum / tok, "token_acc": correct / tok,
               "em": sum(r["em"] for r in rows) / len(rows)}
        regions = {}
        for name in ("raw", "compressed", "straddle"):
            sel = [r for r in rows if r["region"] == name]
            if sel:
                regions[name] = {"n": len(sel), "em": sum(r["em"] for r in sel) / len(sel),
                                 "nll": sum(r["nll"] for r in sel) / len(sel)}
        if regions:
            out["by_region"] = regions
        return out

    @torch.no_grad()
    def generate(self, sample, mode, max_new=24, stop=()):
        x = self.build([sample], mode, with_target=False)[0][0]
        out = []
        for _ in range(max_new):
            h, _ = self.hidden([x], self.adapter(mode))
            t = int(self.head(h[0, -1]).argmax())
            if t in stop:
                break
            out.append(t)
            x = torch.cat([x, self.emb([t])])
        return out


def make_eval_sets(sampler, args, squad_ok):
    rng = random.Random(args.seed + 1000)
    sets = {}
    for name in args.eval_sets.split(","):
        if name == "lm":
            sets[name] = [sampler.lm_sample(rng, args.eval_ctx, args.lm_target) for _ in range(args.n_eval)]
        elif name.startswith("kv_"):
            fam = name[3:]
            sets[name] = [sampler.kv_sample(rng, args.eval_ctx, fam, args.eval_facts, (3, 3))
                          for _ in range(args.n_eval)]
        elif name == "squad" and squad_ok:
            sets[name] = [sampler.squad_sample(rng, args.eval_ctx) for _ in range(args.n_eval)]
    return sets


def train_sample(sampler, args, rng, kinds, weights):
    kind = rng.choices(kinds, weights)[0]
    ctx = rng.randint(args.ctx_min, args.ctx_max)
    if kind == "lm":
        return sampler.lm_sample(rng, ctx, args.lm_target)
    if kind == "kv":
        return sampler.kv_sample(rng, ctx, "A", rng.randint(*int_range(args.n_facts)), int_range(args.train_digits))
    return sampler.squad_sample(rng, ctx)


def probe_slots(e3, sampler, args):
    """Linear probe on the slots of single-chunk samples (compare with E1's a1/b1..b4 features)."""
    try:
        import numpy as np
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        return {"skipped": "scikit-learn not installed"}
    rng = random.Random(args.seed + 2000)
    samples = [sampler.kv_sample(rng, args.chunk, "A", 1, (3, 3)) for _ in range(args.probe)]
    feats = []
    with torch.no_grad():
        for i in range(0, len(samples), 64):
            chunks = [s["doc"][:args.chunk] for s in samples[i:i + 64]]
            feats.append(e3.encode(chunks).float().flatten(1).cpu())
    x = torch.cat(feats).numpy()
    y = np.array([[int(c) for c in s["answer"]] for s in samples])
    cut = int(0.8 * len(samples))
    sc = StandardScaler().fit(x[:cut])
    preds = []
    for d in range(3):
        clf = LogisticRegression(C=0.03, max_iter=3000).fit(sc.transform(x[:cut]), y[:cut, d])
        preds.append(clf.predict(sc.transform(x[cut:])))
    preds = np.stack(preds, 1)
    return {"n_train": cut, "n_test": len(samples) - cut,
            "per_digit": [round(float(v), 3) for v in (preds == y[cut:]).mean(0)],
            "exact": round(float((preds == y[cut:]).all(1).mean()), 3)}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=PRESETS, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--dtype", choices=["auto", "bfloat16", "float16", "float32"], default="auto")
    p.add_argument("--device", default=None)
    p.add_argument("--hf-cache", default=None)
    p.add_argument("--seed", type=int, default=0)
    # architecture
    p.add_argument("--chunk", type=int)
    p.add_argument("--mem-tokens", type=int, help="slots per chunk; compression ratio is chunk/mem_tokens")
    p.add_argument("--raw-head", type=int, help="first N document tokens kept raw")
    p.add_argument("--raw-tail", type=int, help="at least the last N document tokens kept raw")
    p.add_argument("--decoder-lora", action="store_true", help="also adapt the decoder (default: frozen)")
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=float, default=32)
    p.add_argument("--lora-targets", default=",".join(lora.DEFAULT_TARGETS))
    # objective
    p.add_argument("--kd", type=float, default=1.0, help="weight of KL(teacher || student)")
    p.add_argument("--ae", type=float, default=0.5, help="weight of chunk reconstruction from its slots")
    # data
    p.add_argument("--mix", help="training mix, e.g. lm:0.5,kv:0.5,squad:0")
    p.add_argument("--ctx-min", type=int)
    p.add_argument("--ctx-max", type=int)
    p.add_argument("--n-facts", help="facts per training sample, e.g. 1-4")
    p.add_argument("--train-digits", help="code length range for training, e.g. 2-5")
    p.add_argument("--lm-target", type=int, default=64)
    p.add_argument("--train-split", default="train")
    p.add_argument("--eval-split", default="validation")
    p.add_argument("--max-articles", type=int, default=None)
    p.add_argument("--lm-tokens", type=int, default=20_000_000)
    p.add_argument("--filler-tokens", type=int, default=2_000_000)
    # optimisation
    p.add_argument("--steps", type=int)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--comp-lr-mult", type=float, default=5.0, help="lr multiplier for memory tokens/converter")
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--init-from", type=Path, help="adapter.pt to start from (use --steps 0 to only evaluate)")
    # evaluation
    p.add_argument("--eval-sets")
    p.add_argument("--eval-ctx", type=int)
    p.add_argument("--eval-facts", type=int)
    p.add_argument("--n-eval", type=int, default=300)
    p.add_argument("--n-quick", type=int, default=64)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--eval-batch", type=int, default=8)
    p.add_argument("--probe", type=int, help="samples for the slot probe (0 = off)")
    p.add_argument("--show", type=int, default=3, help="greedy generations to print per QA set and mode")
    args = p.parse_args(argv)
    for key, value in PRESETS[args.preset].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    return args


def main(argv=None):
    a = parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if a.dtype == "auto":
        a.dtype = "bfloat16" if device.startswith("cuda") and torch.cuda.is_bf16_supported() else "float32"
    log = (a.out / "metrics.jsonl").open("a")

    def emit(record):
        line = json.dumps(record)
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    tok = AutoTokenizer.from_pretrained(a.model, cache_dir=a.hf_cache)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype), cache_dir=a.hf_cache)
    model.to(device).eval()
    names = ["enc"] + (["dec"] if a.decoder_lora else [])
    wrapped = lora.inject(model, names, a.lora_rank, a.lora_alpha, targets=tuple(a.lora_targets.split(",")))
    table = model.get_input_embeddings().weight
    g = torch.Generator().manual_seed(a.seed)
    rows = torch.randint(0, table.shape[0], (a.mem_tokens + 1,), generator=g).to(table.device)
    sample_rows = torch.randint(0, table.shape[0], (4096,), generator=g).to(table.device)
    emb_rms = table[sample_rows].float().square().mean().sqrt().item()
    comp = Compressor(table[rows[:-1]].detach(), table[rows[-1]].detach(), emb_rms)
    if a.init_from:
        state = torch.load(a.init_from, map_location=device)
        unexpected = model.load_state_dict(state["lora"], strict=False).unexpected_keys
        if unexpected:
            raise ValueError(f"{len(unexpected)} adapter tensors do not fit this model/flags, e.g. {unexpected[0]}")
        comp.load_state_dict(state["compressor"])
    e3 = E3(model, comp, a)

    t0 = time.time()
    mix = {k: float(w) for k, w in (x.split(":") for x in a.mix.split(","))}
    kinds, weights = zip(*[(k, w) for k, w in mix.items() if w > 0])
    train_articles = D.wikitext_articles(a.train_split, a.hf_cache, a.max_articles)
    eval_articles = D.wikitext_articles(a.eval_split, a.hf_cache)
    train_squad = D.squad_rows("train", a.hf_cache) if "squad" in kinds else None
    eval_squad = D.squad_rows("validation", a.hf_cache) if "squad" in a.eval_sets.split(",") else None
    lm_tokens = a.lm_tokens if "lm" in kinds else 100_000
    train = D.Sampler(tok, train_articles, train_squad, lm_tokens, a.filler_tokens, a.seed)
    held = D.Sampler(tok, eval_articles, eval_squad, a.lm_tokens, a.filler_tokens, a.seed + 1)
    sets = make_eval_sets(held, a, eval_squad is not None)
    trainable = sum(p.numel() for n in names for p in lora.parameters(model, n)) + sum(
        p.numel() for p in comp.parameters())
    config = {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
              "device": device, "wrapped_linears": wrapped, "trainable_params": trainable, "emb_rms": emb_rms,
              "compression": a.chunk / a.mem_tokens, "train_lm_tokens": len(train.lm.ids),
              "train_filler_tokens": len(train.filler.ids), "data_seconds": round(time.time() - t0, 1),
              "eval_regions": {n: {r: sum(e3.layout(s)[3] == r for s in v) for r in ("raw", "compressed", "straddle")}
                               for n, v in sets.items() if v and v[0]["span"] is not None}}
    (a.out / "config.json").write_text(json.dumps(config, indent=1))
    emit({"event": "config", **{k: config[k] for k in ("device", "dtype", "compression", "trainable_params",
                                                        "wrapped_linears", "data_seconds", "eval_regions")}})

    baselines = {name: {m: e3.evaluate(v, m, a.eval_batch) for m in ("full", "none")} for name, v in sets.items()}
    emit({"event": "baselines", **baselines})

    def quick(step):
        res = {name: e3.evaluate(v[:a.n_quick], "e3", a.eval_batch) for name, v in sets.items()}
        emit({"event": "eval", "step": step, "n": a.n_quick, **res})

    if a.steps > 0:
        quick(0)
        optim = torch.optim.AdamW([
            {"params": [p for n in names for p in lora.parameters(model, n)], "lr": a.lr},
            {"params": list(comp.parameters()), "lr": a.lr * a.comp_lr_mult},
        ], betas=(0.9, 0.95), weight_decay=0.0)
        sched = torch.optim.lr_scheduler.LambdaLR(optim, lambda s: min(1.0, (s + 1) / a.warmup) * (
            0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, a.steps))))))
        rng = random.Random(a.seed)
        trainable_params = [p for group in optim.param_groups for p in group["params"]]
        t_start, seen = time.time(), 0
        for step in range(1, a.steps + 1):
            stats = {"ce": 0.0, "kl": 0.0, "ae": 0.0}
            for _ in range(a.grad_accum):
                batch = [train_sample(train, a, rng, kinds, weights) for _ in range(a.batch_size)]
                seen += sum(len(s["prefix"]) + len(s["doc"]) + len(s["query"]) + len(s["target"]) for s in batch)
                loss, parts = e3.loss(batch)
                (loss / a.grad_accum).backward()
                for k in stats:
                    stats[k] += parts[k] / a.grad_accum
            norm = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item()
            optim.step()
            sched.step()
            optim.zero_grad(set_to_none=True)
            if step % 25 == 0 or step == 1:
                emit({"event": "train", "step": step, **{k: round(v, 4) for k, v in stats.items()},
                      "grad_norm": round(norm, 3), "lr": sched.get_last_lr()[0], "context_tokens_seen": seen,
                      "sec_per_step": round((time.time() - t_start) / step, 3)})
            if step % a.eval_every == 0 and step < a.steps:
                quick(step)
        torch.save({"lora": lora.state_dict(model), "compressor": comp.state_dict(), "args": config},
                   a.out / "adapter.pt")

    final = {}
    for name, v in sets.items():
        res = {**baselines[name], "e3": e3.evaluate(v, "e3", a.eval_batch)}
        full, none, mine = res["full"]["nll"], res["none"]["nll"], res["e3"]["nll"]
        res["nll_gap_closed"] = (none - mine) / (none - full) if abs(none - full) > 1e-6 else None
        final[name] = res
    if a.probe:
        final["slot_probe"] = probe_slots(e3, held, a)
    end_ids = set(held.fmt.end) | ({tok.eos_token_id} if tok.eos_token_id is not None else set())
    shows = []
    for name, v in sets.items():
        if v and v[0]["kind"] != "lm":
            for s in v[:a.show]:
                shows.append({"set": name, "answer": s["answer"], "region": e3.layout(s)[3],
                              **{m: tok.decode(e3.generate(s, m, stop=end_ids)) for m in MODES}})
    final["generations"] = shows
    (a.out / "final.json").write_text(json.dumps(final, indent=1, ensure_ascii=False))
    emit({"event": "final", **{k: v for k, v in final.items() if k != "generations"}})
    log.close()


if __name__ == "__main__":
    main()

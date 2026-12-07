"""KV-pool baseline for E3: compress each chunk inside the frozen model's KV cache instead of writing slots.

The idea follows kmizu/photon-plugin (MIT; reviewed in docs/related-work.md) and is re-implemented here:

  prefill  the frozen model reads prefix | raw head | every chunk (ordinary causal attention) and caches K/V
  pool     per layer, separate K and V poolers turn each group of C/k cached tokens into one slot:
           a softmax-weighted mean (scorer initialised to zero, i.e. the plain mean) plus a linear residual
           of the flattened group (initialised to zero). Step 0 is therefore untrained mean pooling.
  decode   the frozen model reads raw tail | query | target on top of [prefix | head | slots], at the true
           positions (cached keys keep the RoPE of the positions they were computed at)
  loss     CE + kd * KL(teacher || student) on E3's own training mix, plus
           rec * (1 - cos(slot, mean of its raw group)), photon-plugin's reconstruction term

Everything else is shared with e3.py: the same arguments, presets, eval sets (same --seed => same samples),
"full"/"none" baselines and metrics. Results are stored under "kvpool" instead of "e3".
The KV budget equals e3.py with the same --mem-tokens: k slots per C-token chunk in every layer.

Like photon-plugin, at least --keep-sink (4) leading tokens stay raw. Only LM samples are affected (QA samples
start with the chat prefix); without it, pooling the first token (the attention sink) away sends LM NLL from
~2.9 to ~6.5 before training. Differences from photon-plugin, on purpose: one pooling level instead of 4x4,
no retrieval of raw blocks at query time (that would put the raw tokens back), E3's data instead of repeated
filler text. Unlike e3.py's encoder, a chunk's cached K/V has also seen the raw text before it.
"""
import argparse
import inspect
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
import e3 as E  # noqa: E402
import lora  # noqa: E402

MODES = ("full", "none", "kvpool")


class Pool(nn.Module):
    """One K or V stream of one layer: [B, H, n*g, D] -> [B, H, n, D], g cached tokens per slot."""

    def __init__(self, dim, group):
        super().__init__()
        self.group = group
        self.score = nn.Linear(dim, 1)
        self.res = nn.Linear(group * dim, dim)
        for p in (*self.score.parameters(), *self.res.parameters()):
            nn.init.zeros_(p)

    def forward(self, x):
        b, h, t, d = x.shape
        x = x.float().view(b, h, t // self.group, self.group, d)
        out = (self.score(x).softmax(-2) * x).sum(-2) + self.res(x.flatten(-2))
        rec = 1 - F.cosine_similarity(out, x.mean(-2), dim=-1)  # 0 at init
        return out, rec.mean()


class KVPool(nn.Module):
    def __init__(self, n_layers, head_dim, group):
        super().__init__()
        self.k = nn.ModuleList(Pool(head_dim, group) for _ in range(n_layers))
        self.v = nn.ModuleList(Pool(head_dim, group) for _ in range(n_layers))


class KVInputs(list):
    """Marker returned by build(mode="kvpool"): per-sample token lists for the KV-pool path."""


class KVModel(E.E3):
    def __init__(self, model, pool, args):
        super().__init__(model, None, args)
        self.pool = pool
        params = inspect.signature(self.backbone.forward).parameters
        self.cache_kw = "cache" if "cache" in params else "past_key_values"  # transformers 5.x vs 4.x

    def adapter(self, mode):
        return None

    def build(self, batch, mode, with_target=True):
        if mode != "kvpool":
            return super().build(batch, mode, with_target)
        lays = [self.layout(s) for s in batch]
        items = KVInputs()
        for s, (head, chunks, tail, _) in zip(batch, lays):
            items.append({"raw": s["prefix"] + head, "chunks": [t for c in chunks for t in c], "n": len(chunks),
                          "suffix": tail + s["query"] + (s["target"] if with_target else [])})
        return items, None, lays

    def prepare(self, items):
        """Prefill raw | chunks for items of equal lengths, pool the chunks -> (cache or None, start pos, rec)."""
        raw, n = len(items[0]["raw"]), items[0]["n"]
        total = raw + len(items[0]["chunks"])
        if total == 0:
            return None, 0, torch.zeros((), device=self.device)
        ids = torch.tensor([it["raw"] + it["chunks"] for it in items], device=self.device)
        with torch.no_grad(), lora.use(None):
            out = self.backbone(input_ids=ids, use_cache=True)
        cache = out.cache if getattr(out, "cache", None) is not None else out.past_key_values
        # attention sink: if fewer than keep_sink raw tokens precede the chunks (LM samples have no prefix),
        # keep the first chunk tokens raw as well; they are still pooled into the first slot too
        keep = raw + max(0, min(self.a.keep_sink - raw, total - raw)) if n else raw
        layers, recs = [], []
        for i, layer in enumerate(cache.layers):
            k, v = layer.keys, layer.values
            if n:
                k_slots, rk = self.pool.k[i](k[:, :, raw:])
                v_slots, rv = self.pool.v[i](v[:, :, raw:])
                k = torch.cat([k[:, :, :keep], k_slots.to(k.dtype)], 2)
                v = torch.cat([v[:, :, :keep], v_slots.to(v.dtype)], 2)
                recs += [rk, rv]
            layers.append((k, v))
        rec = torch.stack(recs).mean() if recs else torch.zeros((), device=self.device)
        return DynamicCache(ddp_cache_data=layers), total, rec

    def forward_suffix(self, cache, start, ids):
        """Hidden states [B, L, d] for suffix ids [B, L] read at positions start.. on top of the pooled cache."""
        pos = torch.arange(start, start + ids.shape[1], device=self.device)[None].expand(ids.shape[0], -1)
        with lora.use(None):
            out = self.backbone(input_ids=ids, position_ids=pos, use_cache=True, **{self.cache_kw: cache})
        return out.last_hidden_state

    def run_kv(self, items, counts):
        """Logits [sum(counts), V] in batch order, and the mean reconstruction term."""
        groups = {}
        for i, it in enumerate(items):
            if len(it["suffix"]) <= counts[i]:
                raise ValueError("kvpool needs a raw token before the target; use --raw-tail >= 1 for LM samples")
            groups.setdefault((len(it["raw"]), it["n"]), []).append(i)
        per_sample, recs = [None] * len(items), []
        for idx in groups.values():
            group = [items[i] for i in idx]
            cache, start, rec = self.prepare(group)
            recs.append(rec)
            width = max(len(it["suffix"]) for it in group)
            # right padding: under causal attention no real token sees the pads
            ids = torch.tensor([it["suffix"] + [0] * (width - len(it["suffix"])) for it in group], device=self.device)
            h = self.forward_suffix(cache, start, ids)
            for row, i in enumerate(idx):
                n, m = len(items[i]["suffix"]), counts[i]
                per_sample[i] = self.head(h[row, n - m - 1:n - 1]).float()
        return torch.cat(per_sample), torch.stack(recs).mean()

    def run(self, seqs, counts, adapter):
        if isinstance(seqs, KVInputs):
            return self.run_kv(seqs, counts)[0]
        return super().run(seqs, counts, adapter)

    def loss(self, batch):
        a = self.a
        counts = [len(s["target"]) for s in batch]
        targets = torch.tensor([t for s in batch for t in s["target"]], device=self.device)
        seg = torch.tensor([i for i, m in enumerate(counts) for _ in range(m)], device=self.device)
        logits, rec = self.run_kv(self.build(batch, "kvpool")[0], counts)
        logp = F.log_softmax(logits, -1)
        ce = -logp.gather(1, targets[:, None])[:, 0]
        kl = torch.zeros_like(ce)
        if a.kd > 0:
            with torch.no_grad():
                teacher = F.log_softmax(super().run(self.build(batch, "full")[0], counts, None), -1)
            kl = (teacher.exp() * (teacher - logp)).sum(-1)

        def per_sample(v):  # mean over each sample's target tokens, then over samples (as in e3.py)
            total = torch.zeros(len(batch), device=self.device).index_add(0, seg, v)
            return (total / torch.bincount(seg, minlength=len(batch)).clamp(min=1)).mean()

        ce_s, kl_s = per_sample(ce), per_sample(kl)
        return ce_s + a.kd * kl_s + a.rec * rec, {"ce": ce_s.item(), "kl": kl_s.item(), "rec": rec.item()}

    @torch.no_grad()
    def generate(self, sample, mode, max_new=24, stop=()):
        if mode != "kvpool":
            return super().generate(sample, mode, max_new, stop)
        it = self.build([sample], mode, with_target=False)[0][0]
        cache, pos, _ = self.prepare([it])
        if cache is None:
            cache = DynamicCache()
        ids, out = it["suffix"], []
        for _ in range(max_new):
            h = self.forward_suffix(cache, pos, torch.tensor([ids], device=self.device))
            pos += len(ids)
            t = int(self.head(h[0, -1]).argmax())
            if t in stop:
                break
            out.append(t)
            ids = [t]
        return out


def parse_args(argv=None):
    extra = argparse.ArgumentParser(add_help=False)
    extra.add_argument("--rec", type=float, default=0.3, help="weight of 1 - cos(slot, group mean)")
    extra.add_argument("--keep-sink", type=int, default=4,
                       help="keep at least this many leading tokens raw (attention sink; matters for LM samples)")
    x, rest = extra.parse_known_args(argv)
    a = E.parse_args(rest)
    a.rec, a.keep_sink = x.rec, x.keep_sink
    return a


def main(argv=None):
    a = parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.chunk % a.mem_tokens:
        raise ValueError("--chunk must be a multiple of --mem-tokens")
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
    for p in model.parameters():
        p.requires_grad_(False)
    cfg = model.config.get_text_config()
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    pool = KVPool(cfg.num_hidden_layers, head_dim, a.chunk // a.mem_tokens).to(device)
    if a.init_from:
        pool.load_state_dict(torch.load(a.init_from, map_location=device)["pool"])
    kv = KVModel(model, pool, a)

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
    sets = E.make_eval_sets(held, a, eval_squad is not None)
    config = {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
              "method": "kvpool", "device": device, "trainable_params": sum(p.numel() for p in pool.parameters()),
              "compression": a.chunk / a.mem_tokens, "train_lm_tokens": len(train.lm.ids),
              "train_filler_tokens": len(train.filler.ids), "data_seconds": round(time.time() - t0, 1),
              "eval_regions": {n: {r: sum(kv.layout(s)[3] == r for s in v) for r in ("raw", "compressed", "straddle")}
                               for n, v in sets.items() if v and v[0]["span"] is not None}}
    (a.out / "config.json").write_text(json.dumps(config, indent=1))
    emit({"event": "config", **{k: config[k] for k in ("method", "device", "dtype", "compression", "trainable_params",
                                                        "data_seconds", "eval_regions")}})

    baselines = {name: {m: kv.evaluate(v, m, a.eval_batch) for m in ("full", "none")} for name, v in sets.items()}
    emit({"event": "baselines", **baselines})

    def quick(step):
        res = {name: kv.evaluate(v[:a.n_quick], "kvpool", a.eval_batch) for name, v in sets.items()}
        emit({"event": "eval", "step": step, "n": a.n_quick, **res})

    if a.steps > 0:
        quick(0)
        params = list(pool.parameters())
        optim = torch.optim.AdamW(params, lr=a.lr * a.comp_lr_mult, betas=(0.9, 0.95), weight_decay=0.0)
        sched = torch.optim.lr_scheduler.LambdaLR(optim, lambda s: min(1.0, (s + 1) / a.warmup) * (
            0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, a.steps))))))
        rng = random.Random(a.seed)
        t_start, seen = time.time(), 0
        for step in range(1, a.steps + 1):
            stats = {"ce": 0.0, "kl": 0.0, "rec": 0.0}
            for _ in range(a.grad_accum):
                batch = [E.train_sample(train, a, rng, kinds, weights) for _ in range(a.batch_size)]
                seen += sum(len(s["prefix"]) + len(s["doc"]) + len(s["query"]) + len(s["target"]) for s in batch)
                loss, parts = kv.loss(batch)
                (loss / a.grad_accum).backward()
                for k in stats:
                    stats[k] += parts[k] / a.grad_accum
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            optim.step()
            sched.step()
            optim.zero_grad(set_to_none=True)
            if step % 25 == 0 or step == 1:
                emit({"event": "train", "step": step, **{k: round(v, 4) for k, v in stats.items()},
                      "grad_norm": round(norm, 3), "lr": sched.get_last_lr()[0], "context_tokens_seen": seen,
                      "sec_per_step": round((time.time() - t_start) / step, 3)})
            if step % a.eval_every == 0 and step < a.steps:
                quick(step)
        torch.save({"pool": pool.state_dict(), "args": config}, a.out / "kvpool.pt")

    final = {}
    for name, v in sets.items():
        res = {**baselines[name], "kvpool": kv.evaluate(v, "kvpool", a.eval_batch)}
        full, none, mine = res["full"]["nll"], res["none"]["nll"], res["kvpool"]["nll"]
        res["nll_gap_closed"] = (none - mine) / (none - full) if abs(none - full) > 1e-6 else None
        final[name] = res
    end_ids = set(held.fmt.end) | ({tok.eos_token_id} if tok.eos_token_id is not None else set())
    shows = []
    for name, v in sets.items():
        if v and v[0]["kind"] != "lm":
            for s in v[:a.show]:
                shows.append({"set": name, "answer": s["answer"], "region": kv.layout(s)[3],
                              **{m: tok.decode(kv.generate(s, m, stop=end_ids)) for m in MODES}})
    final["generations"] = shows
    (a.out / "final.json").write_text(json.dumps(final, indent=1, ensure_ascii=False))
    emit({"event": "final", **{k: v for k, v in final.items() if k != "generations"}})
    log.close()


if __name__ == "__main__":
    main()

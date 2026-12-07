"""Summarize E3 and KV-pool runs as a Markdown table: python e3/summarize.py runs/*/

For retrieval sets the main number is exact match on samples whose fact landed in the compressed part
(column "EM comp"); "gap" is the share of the NLL gap between no-memory and full context that the method
closes. The method is "e3" (e3/e3.py) or "kvpool" (e3/kvpool.py).
"""
import json
import sys
from pathlib import Path

METHODS = ("e3", "kvpool")


def pct(x):
    return "–" if x is None else f"{100 * x:.0f}%"


def main(dirs):
    rows = []
    for d in map(Path, dirs):
        if not (d / "final.json").exists():
            continue
        cfg = json.loads((d / "config.json").read_text())
        fin = json.loads((d / "final.json").read_text())
        method = cfg.get("method", "e3")
        head = (f"| {d.name} | {method} | {cfg['preset']} | {cfg['chunk']}/{cfg['mem_tokens']} | "
                f"{'yes' if cfg['decoder_lora'] and method == 'e3' else 'no'} | {cfg['mix']} | {cfg['steps']} |")
        cells = []
        for name in ("kv_A", "kv_B", "squad", "lm"):
            r = fin.get(name)
            if not r:
                cells.append("–")
                continue
            m = next(k for k in METHODS if k in r)
            if name == "lm":
                cells.append(f"{r['none']['nll']:.2f}→**{r[m]['nll']:.2f}** (full {r['full']['nll']:.2f}), "
                             f"gap {pct(r['nll_gap_closed'])}")
                continue
            comp = {k: r[k].get("by_region", {}).get("compressed") for k in ("full", "none", m)}
            em = " / ".join(pct(c["em"]) if c else "–" for c in comp.values())
            cells.append(f"{em}, gap {pct(r['nll_gap_closed'])}")
        probe = fin.get("slot_probe", {})
        cells.append(pct(probe.get("exact")) if "exact" in probe else "–")
        rows.append(head + " " + " | ".join(cells) + " |")
    print("| run | method | preset | C/k | dec LoRA | mix | steps | kv_A EM comp (full/none/method) "
          "| kv_B EM comp (full/none/method) | SQuAD EM comp (full/none/method) | LM NLL none→method "
          "| slot probe exact |")
    print("|" + "---|" * 12)
    print("\n".join(rows))


if __name__ == "__main__":
    main(sys.argv[1:])

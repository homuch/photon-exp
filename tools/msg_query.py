"""Check whether bundle per-block loop_msg_query tensors are a re-layout of upstream global query tensors."""
import json, sys, subprocess
from gguf import GGUFReader
UP = "https://huggingface.co/isichan-ai/Inkling-2-Mini-Unlock-GGUF/resolve/main/Inkling-2-Mini-Unlock-UD-Q4_K_XL.gguf"
PH = "https://huggingface.co/Kiyo1130/Inkling2-mini-unlock-PHOTON/resolve/main/Inkling2-mini-unlock-PHOTON.photon"
def fetch(url, start, length):
    r = subprocess.run(["curl", "-sS", "-m", "120", "-L", "-r", f"{start}-{start+length-1}", url], capture_output=True, check=True)
    assert len(r.stdout) == length; return r.stdout
up = {t.name: t for t in GGUFReader(sys.argv[1]).tensors}
bb = {t.name: t for t in GGUFReader(sys.argv[2]).tensors}
for n in ("loop_res_query.weight", "loop_kv_res_query.weight"):
    t = up[n]; print("upstream", n, t.tensor_type.name, list(map(int, t.shape)), int(t.n_bytes))
t = bb["blk.6.loop_msg_query.weight"]; print("bundle blk.6.loop_msg_query", t.tensor_type.name, list(map(int, t.shape)), int(t.n_bytes))
res = fetch(UP, int(up["loop_res_query.weight"].data_offset), int(up["loop_res_query.weight"].n_bytes))
kv = fetch(UP, int(up["loop_kv_res_query.weight"].data_offset), int(up["loop_kv_res_query.weight"].n_bytes))
blocks = sorted((int(n.split(".")[1]), n) for n in bb if n.endswith("loop_msg_query.weight"))
print("bundle msg_query blocks:", [b for b, _ in blocks])
k = len(res) // len(blocks)
ok_concat = ok_interleave = True
for i, (b, n) in enumerate(blocks):
    data = fetch(PH, 4096 + int(bb[n].data_offset), int(bb[n].n_bytes))
    ok_concat &= data == res[i*k:(i+1)*k] + kv[i*k:(i+1)*k]
    ok_interleave &= data == kv[i*k:(i+1)*k] + res[i*k:(i+1)*k]
print("bundle block i == res[i] ++ kv_res[i]:", ok_concat, "| == kv_res[i] ++ res[i]:", ok_interleave)
row = 2304 * 4
up_rows = {}
for label, blob in (("res", res), ("kv", kv)):
    for r in range(len(blob) // row):
        up_rows.setdefault(blob[r*row:(r+1)*row], []).append(f"{label}[{r}]")
found = missing = 0
mapping = []
for b, n in blocks:
    data = fetch(PH, 4096 + int(bb[n].data_offset), int(bb[n].n_bytes))
    rows = [up_rows.get(data[r*row:(r+1)*row]) for r in range(len(data) // row)]
    found += sum(x is not None for x in rows); missing += sum(x is None for x in rows)
    mapping.append((b, [x[0] if x else None for x in rows]))
print("bundle rows found verbatim in upstream:", found, "missing:", missing)
for b, m in mapping[:3] + mapping[-1:]:
    print("  blk", b, m)

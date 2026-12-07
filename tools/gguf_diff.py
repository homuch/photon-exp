"""Compare GGUF metadata and tensor directories from header-only sparse copies."""
import sys, os
from gguf import GGUFReader

def load(head, size, sparse):
    with open(sparse, "wb") as f:
        f.truncate(size)
        f.write(open(head, "rb").read())
    return GGUFReader(sparse)

def summary(r):
    kv = {}
    for name, field in r.fields.items():
        if name.startswith("GGUF."):
            continue
        try:
            v = field.contents()
        except Exception as e:
            v = f"<{e}>"
        kv[name] = v
    tensors = {t.name: (t.tensor_type.name, tuple(int(x) for x in t.shape), int(t.n_bytes), int(t.data_offset)) for t in r.tensors}
    return kv, tensors

up = load(sys.argv[1], int(sys.argv[2]), sys.argv[5])
bb = load(sys.argv[3], int(sys.argv[4]), sys.argv[6])
kv1, t1 = summary(up); kv2, t2 = summary(bb)
print("tensor count upstream/bundle:", len(t1), len(t2))
print("data offset upstream/bundle:", up.data_offset, bb.data_offset)
def short(v):
    s = repr(v)
    return s if len(s) < 160 else s[:160] + f"... (len {len(v) if hasattr(v,'__len__') else '?'})"
for k in sorted(set(kv1) | set(kv2)):
    a, b = kv1.get(k, "<absent>"), kv2.get(k, "<absent>")
    if a != b:
        print("KV DIFF", k, "| upstream:", short(a), "| bundle:", short(b))
only1 = sorted(set(t1) - set(t2)); only2 = sorted(set(t2) - set(t1))
print("tensors only upstream:", only1[:20], len(only1))
print("tensors only bundle:", only2[:20], len(only2))
diff = [n for n in sorted(set(t1) & set(t2)) if t1[n][:3] != t2[n][:3]]
print("common tensors with different type/shape/bytes:", len(diff))
for n in diff[:15]:
    print("  ", n, "upstream", t1[n][:3], "bundle", t2[n][:3])
# Map of absolute file offsets for later byte-range sampling
import json
json.dump({"upstream": {n: [v[3], v[2]] for n, v in t1.items()},
           "bundle": {n: [v[3], v[2]] for n, v in t2.items()}},
          open(sys.argv[7], "w"))

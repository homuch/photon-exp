"""Compare sampled byte ranges of common tensors between upstream GGUF and the bundle's base.gguf via HTTP range requests."""
import json, sys, subprocess, random, hashlib
UP = "https://huggingface.co/isichan-ai/Inkling-2-Mini-Unlock-GGUF/resolve/main/Inkling-2-Mini-Unlock-UD-Q4_K_XL.gguf"
PH = "https://huggingface.co/Kiyo1130/Inkling2-mini-unlock-PHOTON/resolve/main/Inkling2-mini-unlock-PHOTON.photon"
BASE_IN_PHOTON = 4096
o = json.load(open(sys.argv[1]))
up, bb = o["upstream"], o["bundle"]
def fetch(url, start, length):
    r = subprocess.run(["curl", "-sS", "-m", "120", "-L", "-r", f"{start}-{start+length-1}", url],
                       capture_output=True, check=True)
    assert len(r.stdout) == length, (url, start, length, len(r.stdout))
    return r.stdout
rng = random.Random(0)
common = sorted(n for n in up if n in bb)
pick = ["token_embd.weight", "output.weight"] + rng.sample(common, 28)
pick = [n for n in dict.fromkeys(pick) if n in up and n in bb]
W = 4096
same = diff = 0
for n in pick:
    (uo, size), (bo, _) = up[n], bb[n]
    for rel in sorted({0, max(0, size // 2 - W // 2), max(0, size - W)}):
        L = min(W, size - rel)
        a = fetch(UP, uo + rel, L); b = fetch(PH, BASE_IN_PHOTON + bo + rel, L)
        ok = a == b
        same += ok; diff += (not ok)
        if not ok: print("DIFF", n, rel)
print(f"common tensors sampled: {len(pick)}, ranges identical: {same}, different: {diff}")
# renamed loop tensors: test the name mapping by content
pairs = [("blk.6.loop_attn_down.weight", "blk.6.loop_q_ctrl_down.weight"),
         ("blk.6.loop_mlp_down.weight", "blk.6.loop_ffn_ctrl_down.weight"),
         ("blk.6.loop_k_gain.weight", "blk.6.loop_k_ctrl_gain.weight"),
         ("blk.17.loop_v_forget.weight", "blk.17.loop_v_ctrl_forget.weight")]
for a_name, b_name in pairs:
    (uo, size), (bo, bsize) = up[a_name], bb[b_name]
    a = fetch(UP, uo, min(W, size)); b = fetch(PH, BASE_IN_PHOTON + bo, min(W, bsize))
    print("renamed", a_name, "->", b_name, "identical first 4 KiB:", a == b)
others_up = sorted(n for n in up if n not in bb and ".loop_" not in n)
others_bb = sorted(n for n in bb if n not in up and ".loop_" not in n)
print("non-per-block upstream-only:", [(n, up[n][1]) for n in others_up])
print("non-per-block bundle-only:", [(n, bb[n][1]) for n in others_bb])

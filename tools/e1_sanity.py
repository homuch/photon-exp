"""E1 sanity check: the contextual pipeline must decode a digit from the hidden state AT that digit's position.

Also probes the final layer at the position right after the last digit (the '.' token), which is where
a causal model would naturally carry the just-read code forward.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from e1_probe import filler_ids, make_samples  # noqa: E402
import random  # noqa: E402

gguf, parquet = Path(sys.argv[1]), Path(sys.argv[2])
torch.set_num_threads(4)
tok = AutoTokenizer.from_pretrained(str(gguf.parent), gguf_file=gguf.name)
model = AutoModelForCausalLM.from_pretrained(str(gguf.parent), gguf_file=gguf.name, local_files_only=True,
                                             dtype=torch.float32).eval()
filler = filler_ids(tok, parquet, 200_000)
samples = make_samples(tok, filler, 1200, random.Random(7))
digit_ids = {tok.convert_tokens_to_ids(str(d)): d for d in range(10)}

feats = {"layer1_at_digit1": [], "final_at_digit1": [], "final_after_code": [], "layer12_after_code": []}
labels = []
with torch.no_grad():
    for i in range(0, len(samples), 32):
        batch = samples[i:i + 32]
        ids = torch.tensor([s["ids"] for s in batch])
        run = model.model(input_ids=ids, output_hidden_states=True)
        for j, s in enumerate(batch):
            pos = [k for k, t in enumerate(s["ids"]) if t in digit_ids and k >= s["fact_pos"]][:3]
            first, after = pos[0], min(pos[-1] + 1, 63)
            feats["layer1_at_digit1"].append(run.hidden_states[1][j, first].numpy())
            feats["final_at_digit1"].append(run.last_hidden_state[j, first].numpy())
            feats["final_after_code"].append(run.last_hidden_state[j, after].numpy())
            feats["layer12_after_code"].append(run.hidden_states[12][j, after].numpy())
            labels.append(s["digits"])
y = np.array(labels)
tr, te = slice(0, 900), slice(900, 1200)
for name, x in feats.items():
    x = np.stack(x)
    sc = StandardScaler().fit(x[tr])
    accs = []
    for d in range(3):
        clf = LogisticRegression(C=0.03, max_iter=3000).fit(sc.transform(x[tr]), y[tr, d])
        accs.append(round(float((clf.predict(sc.transform(x[te])) == y[te, d]).mean()), 3))
    print(name, "per-digit accuracy:", accs)

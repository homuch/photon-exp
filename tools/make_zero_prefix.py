"""Write identity and zero_prefix sidecars, mirroring the ablation described in the upstream issue.

identity:    calibrate_native initial point (slope 0, gain 1)
zero_prefix: gain 1e-6, so the prefix carries almost nothing from the compressed chunks
"""
import math
import sys
from pathlib import Path

import numpy as np
from gguf import GGUFReader, dequantize

repo, gguf_path, out_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(repo))
from calibration_data import write_sidecar
from converter import digest

chunk, prefix, rank, tail = 64, 4, 16, 16
table = next(t for t in GGUFReader(gguf_path).tensors if t.name == "token_embd.weight")
width = int(table.shape[0])
sample = dequantize(table.data[:512], table.tensor_type)
scale = math.sqrt(float(np.mean(np.square(sample, dtype=np.float64))))
source = digest(gguf_path)
config = {"chunk_size": chunk, "prefix_tokens": prefix, "rank": rank, "prompt_tail_tokens": tail, "training_steps": 1}
for name, gain in (("identity", 1.0), ("zero_prefix", 1e-6)):
    tensors = {
        "chunk_weights": np.full(chunk, 1 / chunk, dtype=np.float32),
        "chunk_down": np.zeros((rank, 4 * width), dtype=np.float32),
        "chunk_up": np.zeros((width, rank), dtype=np.float32),
        "converter_down": np.zeros((rank, width), dtype=np.float32),
        "converter_up": np.zeros((prefix * width, rank), dtype=np.float32),
        "converter_gate": np.full((prefix, width), gain, dtype=np.float32),
        "converter_bias": np.zeros((prefix, width), dtype=np.float32),
        "embedding_rms": np.array([scale], dtype=np.float32),
    }
    path = out_dir / f"sidecar-{name}.gguf"
    path.unlink(missing_ok=True)
    write_sidecar(path, source, config, {"ablation": name}, tensors)
    print(path)

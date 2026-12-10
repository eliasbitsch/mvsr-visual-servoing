# /// script
# requires-python = ">=3.10"
# dependencies = ["gguf", "numpy"]
# ///
"""Parameters of the local GGUF VLMs (host side), counted from the weight files.

    uv run scripts/count_gguf_params.py            # VS_GGUF_DIR, default C:/models/gguf

Columns (billions):
  total        every tensor element of every shard
  ple          per-layer token embeddings: a lookup table per layer (Gemma 4 / Qwen 4), read
               once per token, no matrix multiply. The model names leave it out ("35B", "E4B").
  core         total - ple: what the model name counts
  active       core with only expert_used_count of expert_count experts (mixture of experts):
               the share that is multiplied per token
  vision       the vision encoder (mmproj), counted separately
"""
import os
import sys
from pathlib import Path

from gguf import GGUFReader

GGUF_DIR = Path(os.environ.get('VS_GGUF_DIR', 'C:/models/gguf'))
MODELS = {
    'qwen4-35b-a3b': 'qwen4-35b-a3b/UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-*.gguf',
    'gemma-4-e4b': 'gemma-4-e4b/gemma-4-E4B-it-Q4_K_M.gguf',
}


def field(reader, suffix):
    for name, f in reader.fields.items():
        if name.endswith(suffix) and f.data:
            return f.parts[f.data[0]].tolist()[0]
    return None


def count(paths):
    total = experts = ple = 0
    n_exp = n_used = None
    for path in paths:
        r = GGUFReader(str(path))
        n_exp = n_exp or field(r, '.expert_count')
        n_used = n_used or field(r, '.expert_used_count')
        for t in r.tensors:
            n = int(t.n_elements)  # logical size; t.shape of a quantized tensor is storage
            total += n
            if '_exps' in t.name:
                experts += n
            elif 'per_layer_token_embd' in t.name:
                ple += n
    core = total - ple
    active = core - experts + (experts * n_used / n_exp if n_exp and n_used else experts)
    return total, ple, core, active


def main():
    print('model,total_B,ple_B,core_B,active_B,vision_B')
    for name, pattern in MODELS.items():
        folder, glob = pattern.rsplit('/', 1)
        shards = sorted((GGUF_DIR / folder).glob(glob))
        if not shards:
            print(f'{name}: no weights in {GGUF_DIR / folder}', file=sys.stderr)
            continue
        total, ple, core, active = count(shards)
        mmproj = GGUF_DIR / name / 'mmproj-F16.gguf'
        vision = count([mmproj])[0] if mmproj.exists() else float('nan')
        print(f'{name},' + ','.join(f'{v / 1e9:.2f}' for v in (total, ple, core, active, vision)))


if __name__ == '__main__':
    main()

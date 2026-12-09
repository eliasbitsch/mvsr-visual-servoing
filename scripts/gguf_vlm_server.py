#!/usr/bin/env python3
"""Serves one local GGUF vision-language model with llama.cpp (llama-server) for detector:=vlm.

Runs on the Windows host, like the host Ollama: llama.cpp's CUDA kernels crash sporadically on the
laptop's RTX 3080 Ti, the Vulkan build does not. Both VLMs of the comparison (Qwen 4, Gemma 4) go
through this one server, so their latencies come from the same runtime.

    python scripts/gguf_vlm_server.py qwen4-35b-a3b      # OpenAI API on http://localhost:8012/v1
    python scripts/gguf_vlm_server.py gemma-4-e4b

Paths: VS_GGUF_DIR (default C:/models/gguf) holds one folder per model as downloaded by
`hf download` (see README), VS_LLAMA_SERVER points to llama-server.exe.
"""
import argparse
import os
import subprocess
from pathlib import Path

PORT = 8012
GGUF_DIR = Path(os.environ.get('VS_GGUF_DIR', 'C:/models/gguf'))
LLAMA_SERVER = os.environ.get(
    'VS_LLAMA_SERVER', str(Path.home() / 'tools/llama-cpp/b13026-vulkan/llama-server.exe'))

# alias -> (weights, vision projector, extra llama-server arguments)
MODELS = {
    # MoE, 35B total / 3B active, 2-bit (unsloth UD-IQ2_XS): the experts fit the 16 GB GPU, the
    # per-layer token embedding table (11.5 GB, only looked up, not multiplied) stays in RAM
    'qwen4-35b-a3b': ('qwen4-35b-a3b/UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf',
                      'qwen4-35b-a3b/mmproj-F16.gguf',
                      ['-ot', 'per_layer_token_embd=CPU']),
    # Same 4-bit level as the gemma4:e4b tag in Ollama (Q4_K_M)
    'gemma-4-e4b': ('gemma-4-e4b/gemma-4-E4B-it-Q4_K_M.gguf',
                    'gemma-4-e4b/mmproj-F16.gguf', []),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('model', choices=sorted(MODELS))
    parser.add_argument('--ctx', type=int, default=8192,
                        help='context: one image (~1-2k tokens) plus a short JSON answer')
    parser.add_argument('--device', default=os.environ.get('VS_LLAMA_DEVICE', 'Vulkan1'),
                        help='Vulkan device of the NVIDIA GPU (llama-server --list-devices)')
    args = parser.parse_args()
    weights, mmproj, extra = MODELS[args.model]
    cmd = [LLAMA_SERVER, '-m', str(GGUF_DIR / weights), '--mmproj', str(GGUF_DIR / mmproj),
           '--device', args.device, '-ngl', '999', '-fa', 'on', '--jinja',
           '-c', str(args.ctx), '-np', '1', *extra,
           '--host', '127.0.0.1', '--port', str(PORT), '--alias', args.model]
    raise SystemExit(subprocess.call(cmd))


if __name__ == '__main__':
    main()

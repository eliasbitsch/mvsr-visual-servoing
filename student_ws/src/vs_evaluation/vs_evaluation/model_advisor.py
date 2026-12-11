"""Which foundation models fit this computer: GPU detection, recommendation, download.

Used by the live demo (notebooks/demo.py, section "Models for this computer"), so that a
teammate on a smaller GPU gets models that run there. It only suggests: the demo's default
models stay as they are.

VRAM figures: weights at the precision we run them plus about 1 GB for activations, the CUDA
context and (for VLMs) the vision encoder. Measured on the RTX 3080 Ti (16 GB) where marked;
the 4 GB figures are from the RTX 3050 runs (Philip, 20.11.: Gemma 4 E2B and Qwen3-VL 4B ran
next to SAM 2 on 4 GB), so they are tight, not padded.
"""
import json
import os
import shutil
import subprocess
import urllib.request
from dataclasses import dataclass

OLLAMA_URL = os.environ.get('VS_OLLAMA_URL', 'http://localhost:11434')


@dataclass(frozen=True)
class ModelOption:
    key: str
    label: str
    detector: str        # perception detector name
    model: str           # detector_model: HF id, Ollama tag or served VLM name
    vram_gb: float       # 0 = runs on the CPU / in the cloud
    params: str          # readable parameter count
    source: str          # 'hf', 'ollama', 'gguf' (host llama.cpp), 'cloud'
    note: str = ''


CATALOG = [
    ModelOption('dino_tiny', 'Grounding DINO tiny', 'grounding_dino', '', 2.0, '172 M', 'hf',
                'detector, ~0.5 s per call; main pipeline (measured 3080 Ti)'),
    ModelOption('dino_base', 'Grounding DINO base', 'grounding_dino',
                'IDEA-Research/grounding-dino-base', 2.5, '232 M', 'hf', 'detector'),
    ModelOption('owlv2', 'OWLv2 base', 'owlv2', '', 2.0, '155 M', 'hf',
                'detector, also by example image'),
    ModelOption('locate_anything', 'NVIDIA LocateAnything-3B', 'locate_anything', '', 9.0, '3 B', 'hf',
                'grounding VLM, 0.4-2 s per call, 8.9 GB measured; non-commercial research licence'),
    ModelOption('gemma4_e2b', 'Gemma 4 E2B (4-bit)', 'vlm', 'gemma4:e2b', 3.0, '~2 B (name)', 'ollama',
                'small VLM, ran on a 4 GB RTX 3050 with thinking off'),
    ModelOption('qwen3vl_4b', 'Qwen3-VL 4B (4-bit)', 'vlm', 'qwen3-vl:4b', 3.5, '~4 B (name)', 'ollama',
                'small VLM; on 4 GB force all layers onto the GPU '
                '(scripts/ollama/qwen3-vl-gpu-4b.Modelfile)'),
    ModelOption('gemma4_e4b_ollama', 'Gemma 4 E4B (4-bit, Ollama)', 'vlm', 'gemma4:e4b', 6.0,
                '4.7 B', 'ollama', 'VLM, thinks out loud'),
    ModelOption('qwen3vl_8b', 'Qwen3-VL 8B (4-bit)', 'vlm', 'qwen3-vl:8b-instruct', 7.0, '~8 B (name)',
                'ollama', 'VLM'),
    ModelOption('gemma4_e4b', 'Gemma 4 E4B (llama.cpp)', 'vlm', 'gemma-4-e4b', 6.0, '4.7 B', 'gguf',
                'VLM of the final comparison; host llama.cpp (scripts/gguf_vlm_server.py)'),
    ModelOption('qwen4_35b', 'Qwen 4 35B-A3B (2-bit)', 'vlm', 'qwen4-35b-a3b', 12.0,
                '36 B (3.9 B active)', 'gguf',
                'largest local VLM of the final comparison (measured 3080 Ti 16 GB)'),
    ModelOption('opus55', 'Claude Opus 5.5', 'vlm', 'claude-opus-5-5', 0.0,
                '~3.5 T (estimate)', 'cloud', 'needs the Claude CLI login; ~8 s per call'),
    ModelOption('sol62', 'GPT-6.2 Sol', 'vlm', 'gpt-6.2-sol', 0.0, 'not published', 'cloud',
                'needs the Codex CLI login; mid-size GPT model'),
]
# Default Hugging Face repo per detector, when the option names no weights variant
HF_REPOS = {'grounding_dino': 'IDEA-Research/grounding-dino-tiny',
            'owlv2': 'google/owlv2-base-patch16-ensemble',
            'locate_anything': 'nvidia/LocateAnything-3B'}
# SAM 2.1 tiny (39 M parameters, ~0.5 GB) runs next to every model as the tracker
TRACKER_VRAM_GB = 0.5


def detect_gpu():
    """{'name', 'vram_gb'} of the first NVIDIA GPU, or None (CPU only / no driver)."""
    smi = shutil.which('nvidia-smi')
    if smi:
        try:
            out = subprocess.run([smi, '--query-gpu=name,memory.total',
                                  '--format=csv,noheader,nounits'],
                                 capture_output=True, text=True, timeout=10).stdout
            return parse_nvidia_smi(out)
        except (OSError, subprocess.TimeoutExpired):
            pass
    try:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            return {'name': p.name, 'vram_gb': round(p.total_memory / 1024 ** 3, 1)}
    except ImportError:
        pass
    return None


def parse_nvidia_smi(out):
    line = out.strip().splitlines()[0] if out.strip() else ''
    if ',' not in line:
        return None
    name, mib = (x.strip() for x in line.rsplit(',', 1))
    return {'name': name, 'vram_gb': round(float(mib) / 1024, 1)}


def recommend(vram_gb, headroom_gb=0.0):
    """Options that fit: (fits, too_big). vram_gb None = no GPU (only cloud models and the
    detectors, which run on the CPU too, slowly)."""
    fits, too_big = [], []
    for m in CATALOG:
        if m.source == 'cloud':
            fits.append(m)
        elif vram_gb is None:
            (fits if m.source == 'hf' else too_big).append(m)
        elif m.vram_gb + TRACKER_VRAM_GB + headroom_gb <= vram_gb:
            fits.append(m)
        else:
            too_big.append(m)
    return fits, too_big


def default_choice(fits):
    """The largest local VLM that fits (by VRAM), plus Grounding DINO tiny if it fits."""
    local = [m for m in fits if m.source in ('ollama', 'gguf')]
    picks = [m for m in fits if m.key == 'dino_tiny']
    if local:
        picks.append(max(local, key=lambda m: m.vram_gb))
    return picks


def _get(url, body=None, timeout=5.0):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body else None,
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode()


def is_present(m):
    """True / False, or None when that cannot be checked from here (host llama.cpp, cloud)."""
    if m.source == 'hf':
        try:
            from huggingface_hub import scan_cache_dir
            repo = m.model or HF_REPOS[m.detector]
            return any(r.repo_id == repo for r in scan_cache_dir().repos)
        except Exception:
            return None
    if m.source == 'ollama':
        try:
            tags = json.loads(_get(f'{OLLAMA_URL}/api/tags'))['models']
            return any(t['name'] in (m.model, m.model + ':latest') for t in tags)
        except Exception:
            return None
    return None


def download(m):
    """Fetch the weights. Returns a short status line."""
    if m.source == 'hf':
        from huggingface_hub import snapshot_download
        repo = m.model or HF_REPOS[m.detector]
        snapshot_download(repo)
        return f'{m.label}: downloaded ({repo})'
    if m.source == 'ollama':
        # stream=false: one answer when the pull has finished (several GB: minutes)
        _get(f'{OLLAMA_URL}/api/pull', {'model': m.model, 'stream': False}, timeout=3600)
        return f'{m.label}: pulled into Ollama ({m.model})'
    if m.source == 'gguf':
        return (f'{m.label}: GGUF on the host, see scripts/gguf_vlm_server.py '
                f'(folder VS_GGUF_DIR)')
    return f'{m.label}: cloud model, nothing to download (log in to its CLI)'

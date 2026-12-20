"""Which foundation models fit this computer: GPU detection, recommendation, download.

Used by the live demo (notebooks/demo.py, section "Models for this computer"), so that a
teammate on a smaller GPU gets models that run there. It only suggests: the demo's default
models stay as they are.

VRAM figures: weights at the precision we run them plus about 1 GB for activations, the CUDA
context and (for VLMs) the vision encoder. Measured on the RTX 3080 Ti (16 GB) where marked;
the 4 GB figures are from the RTX 3050 runs (Philip, 20.11.: Gemma 4 E2B and Qwen3-VL 4B ran
next to SAM 2 on 4 GB), so they are tight, not padded.

Time per call (rtx): median on our RTX 3080 Ti Laptop GPU (16 GB). Detectors: 10 calls on
docs/sample_frame.png ("blue box", 640x480) with nothing else on the GPU (20.12.); VLMs: median
model call in the closed loop (data/eval/pipeline_timing.csv); cloud models: round trip.
"""
import json
import os
import shutil
import subprocess
import urllib.request
from dataclasses import dataclass

OLLAMA_URL = os.environ.get('VS_OLLAMA_URL', 'http://localhost:11434')
# OpenAI-compatible endpoint of detector:=vlm (README, "Attaching a VLM")
VLM_URL = os.environ.get('VS_VLM_URL', 'http://localhost:11435/v1')


def served_models(url=VLM_URL, timeout=2.0):
    """Model names the VLM endpoint serves right now; empty when none is attached.

    Local VLMs and the cloud models (Claude, GPT) are optional: without a server, or without the
    subscription behind a cloud shim, they are simply not offered and Grounding DINO, OWLv2 and
    the other detectors keep working.
    """
    try:
        with urllib.request.urlopen(url.rstrip('/') + '/models', timeout=timeout) as resp:
            data = json.load(resp)
    except (OSError, ValueError):
        return set()
    return {m.get('id', '') for m in data.get('data', [])}


def available(options, served):
    """Keep the (detector, model) options that can run: every non-VLM detector, and VLMs only
    if the endpoint serves them."""
    return {label: opt for label, opt in options.items() if opt[0] != 'vlm' or opt[1] in served}


@dataclass(frozen=True)
class ModelOption:
    key: str
    label: str
    detector: str        # perception detector name
    model: str           # detector_model: HF id, Ollama tag or served VLM name
    vram_gb: float       # 0 = runs on the CPU / in the cloud
    params: str          # readable parameter count
    source: str          # 'hf', 'ultralytics', 'ollama', 'gguf' (host llama.cpp), 'cloud'
    note: str = ''
    # Without a GPU: 'ok' (seconds per call), 'slow' (tens of seconds, the tracker carries the
    # loop), 'no' (too slow or too large for a CPU). Estimates, except where the note says measured
    cpu: str = 'no'
    alt: str = ''        # key of the next smaller option (fewer parameters / fewer bits)
    rtx: str = ''        # measured time per call on our RTX 3080 Ti ('' = not measured there)


CATALOG = [
    ModelOption('dino_tiny', 'Grounding DINO tiny', 'grounding_dino', '', 2.0, '172 M', 'hf',
                'detector, main pipeline; about 5 s per call on a 20-core CPU (measured 20.12.)',
                cpu='ok', rtx='0.29 s'),
    ModelOption('dino_base', 'Grounding DINO base', 'grounding_dino',
                'IDEA-Research/grounding-dino-base', 2.5, '232 M', 'hf', 'detector', cpu='ok',
                alt='dino_tiny', rtx='0.39 s'),
    ModelOption('owlv2', 'OWLv2 base', 'owlv2', '', 2.0, '155 M', 'hf',
                'detector, also by example image', cpu='ok', rtx='0.29 s'),
    ModelOption('florence2', 'Florence-2 base', 'florence2', 'florence-community/Florence-2-base',
                1.0, '230 M', 'hf', 'detector (phrase grounding)', cpu='ok', rtx='0.63 s'),
    ModelOption('yolo_world', 'YOLO-World v2 S', 'yolo_world', '', 1.0,
                '~13 M + CLIP text encoder (estimate)', 'ultralytics',
                'fastest open-vocabulary detector, weaker on descriptions', cpu='ok',
                rtx='0.04 s'),
    ModelOption('locate_anything', 'NVIDIA LocateAnything-3B', 'locate_anything', '', 9.0, '3.8 B',
                'hf',
                'grounding VLM, 8.9 GB measured; non-commercial research licence',
                alt='dino_base', rtx='2.4 s'),
    ModelOption('qwen3vl_2b', 'Qwen3-VL 2B (4-bit)', 'vlm', 'qwen3-vl:2b', 2.5, '~2 B (name)',
                'ollama',
                'smallest Qwen VLM', cpu='slow', alt='dino_tiny'),
    ModelOption('gemma4_e2b', 'Gemma 4 E2B (4-bit)', 'vlm', 'gemma4:e2b', 3.0, '~2 B (name)',
                'ollama',
                'small VLM, 1.8 s per call on a 4 GB RTX 3050 with thinking off', cpu='slow',
                alt='dino_tiny'),
    ModelOption('qwen3vl_4b', 'Qwen3-VL 4B (4-bit)', 'vlm', 'qwen3-vl:4b', 3.5, '~4 B (name)',
                'ollama',
                'small VLM, 1.15 s per call alone on a 4 GB RTX 3050; there force all layers onto '
                'the GPU (scripts/ollama/qwen3-vl-gpu-4b.Modelfile)', cpu='slow',
                alt='qwen3vl_2b'),
    ModelOption('gemma4_e4b_ollama', 'Gemma 4 E4B (4-bit, Ollama)', 'vlm', 'gemma4:e4b', 6.0,
                '4.7 B', 'ollama', 'VLM, thinks out loud', alt='gemma4_e2b'),
    ModelOption('qwen3vl_8b', 'Qwen3-VL 8B (4-bit)', 'vlm', 'qwen3-vl:8b-instruct', 7.0,
                '~8 B (name)',
                'ollama', 'VLM', alt='qwen3vl_4b'),
    ModelOption('gemma4_e4b', 'Gemma 4 E4B (llama.cpp)', 'vlm', 'gemma-4-e4b', 6.0, '4.7 B',
                'gguf',
                'VLM of the final comparison; host llama.cpp (scripts/gguf_vlm_server.py)',
                alt='gemma4_e2b', rtx='3.8 s'),
    ModelOption('qwen4_35b', 'Qwen 4 35B-A3B (2-bit)', 'vlm', 'qwen4-35b-a3b', 12.0,
                '36 B (3.9 B active)', 'gguf',
                'largest local VLM of the final comparison (measured 3080 Ti 16 GB)',
                alt='qwen3vl_8b',
                rtx='6.0 s'),
    ModelOption('opus55', 'Claude Opus 5.5', 'vlm', 'claude-opus-5-5', 0.0,
                '~3.5 T (estimate)', 'cloud', 'needs a Claude subscription and the logged-in CLI',
                rtx='7.9 s (cloud)'),
    ModelOption('sol62', 'GPT-6.2 Sol', 'vlm', 'gpt-6.2-sol', 0.0, 'not published', 'cloud',
                'needs a ChatGPT subscription and the logged-in Codex CLI; mid-size GPT model'),
    ModelOption('astra63', 'GPT-6.3 Astra', 'vlm', 'gpt-6.3-astra', 0.0, 'not published', 'cloud',
                'needs a ChatGPT subscription and the logged-in Codex CLI; GPT model of the final '
                'comparison', rtx='9.9 s (cloud)'),
    ModelOption('astra62', 'GPT-6.2 Astra', 'vlm', 'gpt-6.2-astra', 0.0, 'not published', 'cloud',
                'needs a ChatGPT subscription and the logged-in Codex CLI; hits the usage limit',
                rtx='10.3 s (cloud)'),
]


def menu_label(m):
    """'Grounding DINO tiny · 172 M · 0.29 s per call': the label of every model list."""
    time = f'{m.rtx} per call' if m.rtx else 'time not measured'
    return f'{m.label} · {m.params} · {time}'


def menu(keys, served=frozenset()):
    """{label: (detector, model)} for a model list; VLMs only if the endpoint serves them."""
    return available({menu_label(by_key(k)): (by_key(k).detector, by_key(k).model)
                      for k in keys}, served)


# Default Hugging Face repo per detector, when the option names no weights variant
HF_REPOS = {'grounding_dino': 'IDEA-Research/grounding-dino-tiny',
            'owlv2': 'google/owlv2-base-patch16-ensemble',
            'locate_anything': 'nvidia/LocateAnything-3B',
            'florence2': 'florence-community/Florence-2-base'}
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


def detect_hardware():
    """GPU (or None), RAM and CPU cores of this machine (inside the container: what it may use)."""
    ram_gb = None
    try:
        with open('/proc/meminfo') as fh:
            ram_gb = round(int(fh.readline().split()[1]) / 1024 ** 2, 1)  # MemTotal in kB
    except (OSError, ValueError, IndexError):
        pass
    return {'gpu': detect_gpu(), 'ram_gb': ram_gb, 'cpu_cores': os.cpu_count()}


def by_key(key):
    return next(m for m in CATALOG if m.key == key)


def runs_where(m, hw, served=frozenset()):
    """'GPU', 'CPU', 'CPU (slow)', 'cloud' or '' (does not run here) for one option."""
    if m.source == 'cloud':
        return 'cloud' if m.model in served else ''
    gpu = hw.get('gpu')
    if gpu and m.vram_gb + TRACKER_VRAM_GB <= gpu['vram_gb']:
        return 'GPU'
    # On the CPU the weights sit in RAM; keep 4 GB for simulation and ROS
    ram = hw.get('ram_gb')
    if m.cpu != 'no' and (ram is None or m.vram_gb + 4.0 <= ram):
        return 'CPU' if m.cpu == 'ok' else 'CPU (slow)'
    return ''


def plan(hw, served=frozenset()):
    """One row per model: where it runs on this machine and, if it does not, the next smaller
    option that does (fewer parameters or fewer bits)."""
    rows = []
    for m in CATALOG:
        where = runs_where(m, hw, served)
        alt, seen = '', set()
        k = m.alt
        while not where and k and k not in seen:  # walk the chain of smaller options
            seen.add(k)
            if runs_where(by_key(k), hw, served):
                alt = by_key(k).label
                break
            k = by_key(k).alt
        if not where and m.source == 'cloud':
            alt = 'not attached (README: Attaching a VLM)'
        rows.append({'key': m.key, 'model': m.label, 'parameters': m.params,
                     'GPU memory': f'~{m.vram_gb:g} GB' if m.vram_gb else '-',
                     'per call (3080 Ti)': m.rtx or 'not measured',
                     'runs here': where or 'no', 'smaller option': alt, 'note': m.note})
    return rows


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
    if m.source == 'ultralytics':
        weights = os.environ.get('VS_WEIGHTS_DIR', '.')
        return os.path.exists(os.path.join(weights, 'yolov8s-worldv2.pt'))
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
    if m.source == 'ultralytics':
        from vs_perception.detectors import DETECTORS
        DETECTORS.create(m.detector, device='cpu').load()  # Ultralytics fetches its weights itself
        return f'{m.label}: downloaded'
    if m.source == 'ollama':
        # stream=false: one answer when the pull has finished (several GB: minutes)
        _get(f'{OLLAMA_URL}/api/pull', {'model': m.model, 'stream': False}, timeout=3600)
        return f'{m.label}: pulled into Ollama ({m.model})'
    if m.source == 'gguf':
        return (f'{m.label}: GGUF on the host, see scripts/gguf_vlm_server.py '
                f'(folder VS_GGUF_DIR)')
    return f'{m.label}: cloud model, nothing to download (log in to its CLI)'

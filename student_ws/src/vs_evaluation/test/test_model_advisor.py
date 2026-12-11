"""Model recommendation by GPU memory (demo section "Models for this computer")."""
from vs_evaluation.model_advisor import default_choice, parse_nvidia_smi, recommend


def keys(options):
    return {m.key for m in options}


def test_nvidia_smi_line():
    assert parse_nvidia_smi('NVIDIA GeForce RTX 3080 Ti Laptop GPU, 16384\n') == \
        {'name': 'NVIDIA GeForce RTX 3080 Ti Laptop GPU', 'vram_gb': 16.0}
    assert parse_nvidia_smi('') is None


def test_16_gb_gets_the_models_of_the_final_comparison():
    fits, _ = recommend(16.0)
    assert {'dino_tiny', 'dino_base', 'gemma4_e4b', 'qwen4_35b', 'opus55'} <= keys(fits)
    assert 'qwen4_35b' in keys(default_choice(fits))


def test_4_gb_gets_small_vlms_only():
    # RTX 3050 with 4 GB: the small VLMs Philip ran, not the 35B
    fits, too_big = recommend(4.0)
    assert {'dino_tiny', 'gemma4_e2b'} <= keys(fits)
    assert {'qwen4_35b', 'gemma4_e4b', 'qwen3vl_8b'} <= keys(too_big)


def test_no_gpu_gets_detectors_and_cloud():
    fits, too_big = recommend(None)
    assert {'dino_tiny', 'owlv2', 'opus55', 'sol62'} <= keys(fits)
    assert 'gemma4_e2b' in keys(too_big)

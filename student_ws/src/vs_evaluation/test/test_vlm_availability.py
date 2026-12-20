from vs_evaluation.model_advisor import available, served_models

OPTIONS = {
    'DINO': ('grounding_dino', ''),
    'OWLv2': ('owlv2', ''),
    'Qwen local': ('vlm', 'qwen4-35b-a3b'),
    'Claude': ('vlm', 'claude-opus-5-5'),
}


def test_without_vlm_server_only_detectors_remain():
    assert available(OPTIONS, set()) == {'DINO': ('grounding_dino', ''), 'OWLv2': ('owlv2', '')}


def test_served_vlms_are_offered():
    assert set(available(OPTIONS, {'claude-opus-5-5'})) == {'DINO', 'OWLv2', 'Claude'}


def test_unreachable_endpoint_gives_no_models():
    # Port 9 (discard) has no HTTP server: the check must return quickly and empty, not raise
    assert served_models('http://127.0.0.1:9/v1', timeout=0.5) == set()

"""Model trace: repeated calls with the same answer form one history row."""
from vs_evaluation.demo import _same_answer


def call(box=None, prompt='blue box', model='grounding_dino'):
    return {'model': model, 'prompt': prompt, 'chosen': 0 if box else None,
            'boxes': [{'box': box, 'score': 0.8, 'label': prompt}] if box else []}


def test_same_box_within_a_few_pixels_is_the_same_answer():
    assert _same_answer(call([100, 100, 200, 200]), call([110, 95, 205, 210]))


def test_moved_box_other_prompt_or_lost_target_start_a_new_row():
    assert not _same_answer(call([100, 100, 200, 200]), call([180, 100, 280, 200]))
    assert not _same_answer(call([100, 100, 200, 200]), call([100, 100, 200, 200], 'red can'))
    assert not _same_answer(call([100, 100, 200, 200]), call())
    assert _same_answer(call(), call())  # "no target" again and again: one row

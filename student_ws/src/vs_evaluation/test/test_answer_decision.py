"""The rule that turns a model's answers into 'no target' / keep waiting / failed calls."""
from vs_evaluation.run_eval import (MAX_ERRORS, NEG_ANSWERS, UNSTABLE_FOUND, classify_answers,
                                    timeout_decision)

NONE = (False, '')
FOUND = (True, '')
ERROR = (False, 'HTTP 502')


def test_no_answers_means_keep_waiting():
    assert classify_answers([]) == (None, '0/0/0')


def test_enough_answers_without_target_are_the_models_no():
    verdict, counts = classify_answers([NONE] * NEG_ANSWERS)
    assert verdict == 'no target'
    assert counts == f'0/{NEG_ANSWERS}/0'


def test_one_found_answer_is_never_a_no():
    # Opus live on 10.12.: "no target" twice, then the box for the trap "blue can"
    assert classify_answers([NONE, NONE, FOUND, NONE, NONE])[0] is None


def test_failed_calls_are_not_answers():
    # Astra on 10.12.: usage limit, every call HTTP 502 - formerly counted as "correctly ignored"
    assert classify_answers([ERROR] * (NEG_ANSWERS - 1))[0] is None
    assert classify_answers([ERROR] * MAX_ERRORS)[0] == 'errors'
    assert classify_answers([ERROR, NONE, ERROR])[1] == '0/1/2'


def test_boxes_without_a_held_track_are_a_failure_not_a_missing_answer():
    # Gemma on 10.12.: 32 boxes for "the flat rectangular object", the tracker never held one
    assert timeout_decision([FOUND] * 32) == 'unstable'
    assert timeout_decision([FOUND] * UNSTABLE_FOUND + [NONE]) == 'unstable'


def test_timeout_without_boxes_stays_no_answer():
    assert timeout_decision([]) == 'no answer'
    assert timeout_decision([FOUND] * (UNSTABLE_FOUND - 1) + [NONE]) == 'no answer'
    assert timeout_decision([FOUND] * 5 + [ERROR] * MAX_ERRORS) == 'no answer'


def test_reference_on_another_object_is_far_from_the_centre():
    from vs_evaluation.run_eval import REF_OFFSET_PX, reference_offset
    K = [554.25, 0.0, 320.0, 0.0, 554.25, 240.0, 0.0, 0.0, 1.0]
    # 11.12.: correct references 5-20 px off, "metal can" on the red can 246 px
    assert reference_offset(316, 242, K) < REF_OFFSET_PX
    assert reference_offset(323, 259, K) < REF_OFFSET_PX
    assert reference_offset(156, 423, K) > REF_OFFSET_PX
    assert reference_offset(320, 240) == 0.0


def test_circle_features_only_for_round_targets():
    from vs_evaluation.run_eval import ALL_TARGETS, feature_shape
    shapes = {t: feature_shape('circle', sym) for t, (_, sym) in ALL_TARGETS.items()}
    # The box has a yaw to servo: its principal axis needs the moments
    assert shapes['blue_box'] == 'moments'
    assert {shapes[t] for t in ('red_can', 'green_cup', 'yellow_ball', 'water_bottle',
                                'metal_can')} == {'circle'}
    # Default: every target as before
    assert {feature_shape('moments', sym) for _, sym in ALL_TARGETS.values()} == {'moments'}


def test_converged_label_separates_depth_error_from_wrong_object():
    from vs_evaluation.run_eval import converged_label
    # Within tolerance of the wrong-object check: plain convergence
    assert converged_label(0.004, 0.002) == 'converged'
    # Occlusion: right object, wrong height (local_4gb, 40 % mid-run: 59 mm, 9 mm sideways)
    assert converged_label(0.059, 0.0094) == 'converged, depth error'
    # Another object: far off sideways (red can on the wrong object: 125 mm, 119 mm sideways)
    assert converged_label(0.125, 0.119) == 'wrong object'
    # Box at 40 % from the start ended 48 mm sideways: another object, not a depth error
    assert converged_label(0.108, 0.048) == 'wrong object'
    # No sideways value (older rows): keep the old rule
    assert converged_label(0.06, None) == 'wrong object'
    assert converged_label(0.06, float('nan')) == 'wrong object'

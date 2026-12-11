"""Offline benchmark: extended scene, frame subsets, same wording as the closed loop."""
from vs_evaluation import bench_detectors as bd
from vs_evaluation import extra_objects, run_eval


def frame(condition, image, objects):
    return {'condition': condition, 'image': image, 'objects': {o: ((0, 0, 1, 1), 1.0)
                                                               for o in objects}}


def test_extended_frames_ask_for_the_new_objects_and_traps():
    f = frame(bd.EXTENDED, 'water_bottle_S1', ['water_bottle', 'metal_can', 'red_can'])
    qs = list(bd.queries(f))
    prompts = {(n, lvl): p for n, lvl, p, _, _ in qs}
    assert prompts[('water_bottle', 'attribute')] == 'water bottle'
    assert prompts[('metal_can', 'description')] == 'the shiny metallic object'
    traps = {p for n, lvl, p, _, _ in qs if lvl == 'trap'}
    assert {'red bottle', 'metal box', 'blue can'} <= traps
    negatives = {p for n, lvl, p, _, _ in qs if lvl == 'negative'}
    # A bottle is in view: "purple bottle" is no clean negative there
    assert 'purple bottle' not in negatives and negatives


def test_lab_frames_are_unchanged_apart_from_the_cup_description():
    f = frame('nominal', 'red_can_S1', ['red_can', 'green_cup'])
    qs = list(bd.queries(f))
    assert {p for _, lvl, p, _, _ in qs if lvl == 'trap'} == set(bd.TRAPS)
    assert {p for _, lvl, p, _, _ in qs if lvl == 'negative'} == set(bd.NEGATIVES)
    assert not any(n in extra_objects.EXTRA_TARGETS for n, *_ in qs)


def test_descriptions_match_the_closed_loop():
    # Different wording in benchmark and closed loop made the Gemma results disagree (EVAL_LOG 1)
    loop = {t: p for t, p, lvl in run_eval.ALL_HARD_PROMPTS if lvl == 'description'}
    bench = {t: v['description'] for t, v in {**bd.PROMPTS, **bd.EXTRA_PROMPTS}.items()
             if 'description' in v}
    assert bench == loop
    assert 'the drinking vessel' in run_eval.RETIRED_PROMPTS
    assert 'the drinking vessel' not in loop.values()


def test_every_detector_gets_the_extended_scene():
    frames = [frame(c, f'red_can_{s}', ['red_can'])
              for c in bd.LAB_CONDITIONS + [bd.EXTENDED] for s in ('S1', 'S2', 'S4')]
    slow = {'conditions': 1, 'starts': ['S1', 'S4']}
    got = {(f['condition'], f['image']) for f in bd.detector_frames(frames, slow)}
    assert got == {('nominal', 'red_can_S1'), ('nominal', 'red_can_S4'),
                   (bd.EXTENDED, 'red_can_S1'), (bd.EXTENDED, 'red_can_S4')}
    assert len(bd.detector_frames(frames, {})) == len(frames)


def test_every_benchmark_object_has_a_shape():
    for name in {**bd.PROMPTS, **bd.EXTRA_PROMPTS}:
        assert name in bd.SHAPES


def test_query_key_matches_the_csv_columns():
    row = {'detector': 'd', 'condition': 'c', 'image': 'i', 'object': 'o', 'level': 'l',
           'prompt': 'p'}
    assert bd.query_key(*row.values()) == tuple(row.values())

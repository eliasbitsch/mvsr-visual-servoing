"""The extended targets file must keep the lab part unchanged and fit the extra objects."""
import math
import os

import yaml
from ament_index_python.packages import get_package_share_directory

from vs_evaluation import extra_objects

HERE = os.path.dirname(os.path.abspath(__file__))
EXTENDED = os.path.join(HERE, '..', 'config', 'targets_extended.yaml')


def load(path):
    with open(path, encoding='utf-8') as fh:
        return yaml.safe_load(fh)


def test_lab_part_is_the_lab_file():
    lab = load(os.path.join(get_package_share_directory('vs_sim'), 'config', 'targets.yaml'))
    ext = load(EXTENDED)
    assert ext['reference'] == lab['reference']
    assert ext['start_configurations'] == lab['start_configurations']
    for name, cfg in lab['targets'].items():
        assert ext['targets'][name] == cfg


def test_every_extra_object_has_a_target_a_model_and_prompts():
    ext = load(EXTENDED)['targets']
    for name in extra_objects.EXTRA_TARGETS:
        assert name in ext and name in extra_objects.SDF
        levels = {lvl for t, _, lvl in extra_objects.EXTRA_HARD_PROMPTS if t == name}
        assert levels == {'description', 'trap'}


def test_extra_objects_keep_their_distance():
    # Neighbours closer than run_eval.WRONG_OBJECT_DIST could not be told apart by the metric
    ext = load(EXTENDED)['targets']
    names = [n for n in ext if n not in ('aruco', 'feature')] + ['aruco']
    for a in extra_objects.EXTRA_TARGETS:
        for b in names:
            if a != b:
                (xa, ya), (xb, yb) = ext[a]['pose'][:2], ext[b]['pose'][:2]
                assert math.hypot(xa - xb, ya - yb) > 0.11, (a, b)

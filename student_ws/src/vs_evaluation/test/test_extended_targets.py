"""The objects added to the lab world: in targets.yaml, with prompts, far enough from the
others."""
import math
import os

import yaml
from ament_index_python.packages import get_package_share_directory

from vs_evaluation import extra_objects


def lab_targets():
    path = os.path.join(get_package_share_directory('vs_sim'), 'config', 'targets.yaml')
    with open(path, encoding='utf-8') as fh:
        return yaml.safe_load(fh)['targets']


def test_every_extra_object_has_a_target_and_prompts():
    targets = lab_targets()
    for name in extra_objects.EXTRA_TARGETS:
        assert name in targets
        levels = {lvl for t, _, lvl in extra_objects.EXTRA_HARD_PROMPTS if t == name}
        assert levels == {'description', 'trap'}


def test_extra_objects_keep_their_distance():
    # Neighbours closer than run_eval.WRONG_OBJECT_DIST could not be told apart by the metric
    targets = lab_targets()
    names = [n for n in targets if n != 'feature']
    for a in extra_objects.EXTRA_TARGETS:
        for b in names:
            if a != b:
                (xa, ya), (xb, yb) = targets[a]['pose'][:2], targets[b]['pose'][:2]
                assert math.hypot(xa - xb, ya - yb) > 0.11, (a, b)

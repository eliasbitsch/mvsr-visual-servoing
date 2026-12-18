"""The clutter distractors keep their distance to every target and spawn as static models."""
import math
import os

import yaml

from vs_evaluation import clutter

HERE = os.path.dirname(os.path.abspath(__file__))
EXTENDED = os.path.join(HERE, '..', 'config', 'targets_extended.yaml')


def test_distractors_keep_10_cm_to_every_target():
    with open(EXTENDED, encoding='utf-8') as fh:
        targets = yaml.safe_load(fh)['targets']
    for name, (_, x, y, _, _) in clutter.objects(with_hammer=True).items():
        for target, cfg in targets.items():
            tx, ty = cfg['pose'][:2]
            assert math.hypot(x - tx, y - ty) >= 0.10, (name, target)


def test_request_is_a_static_include_of_the_fuel_model():
    req = clutter.entity_factory_request('clutter_x', 'OpenRobotics/models/Cordless Drill',
                                         0.2, -0.5, 1.2)
    assert req.startswith('sdf: "')
    assert 'https://fuel.gazebosim.org/1.0/OpenRobotics/models/Cordless Drill' in req
    assert '<static>true</static>' in req and '<name>clutter_x</name>' in req

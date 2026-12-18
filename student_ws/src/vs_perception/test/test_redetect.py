from types import SimpleNamespace

from vs_perception import redetect


def det(x0, y0, x1, y1):
    return SimpleNamespace(box=(x0, y0, x1, y1), score=0.5)


LOST = (300, 200, 360, 260)  # centre (330, 230)


def test_gate_keeps_boxes_near_the_lost_track_only():
    near, far = det(310, 205, 370, 265), det(100, 100, 160, 160)
    assert redetect.gate([near, far], LOST, radius=80, lost_age=1.0, max_age=30) == [near]


def test_gate_off_without_loss_radius_or_after_timeout():
    far = det(100, 100, 160, 160)
    assert redetect.gate([far], None, radius=80, lost_age=1.0, max_age=30) == [far]
    assert redetect.gate([far], LOST, radius=0, lost_age=1.0, max_age=30) == [far]
    assert redetect.gate([far], LOST, radius=80, lost_age=31.0, max_age=30) == [far]


def test_radius_is_measured_between_centres():
    assert redetect.within((380, 200, 440, 260), LOST, radius=80)      # 80 px right
    assert not redetect.within((381, 200, 441, 260), LOST, radius=80)

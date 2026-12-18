"""Re-detection gate after a lost track, kept free of ROS and torch for unit tests.

When the tracker loses the target (occluded, out of view), the controller stops the arm
(ibvs_node, lost_timeout). With detect_on_loss the detector then runs again on a camera that
stands still, so the target, once visible again, reappears where it was lost. Without a gate
the highest-scoring box wins, and while the target is still covered that is another object:
scripts/test_occlusion_redetect.sh (18.12.) re-detected "red can" on a neighbour while the can
was under the plate, and the restarted run converged 12 cm off. The gate only accepts boxes whose
centre lies within `radius` px of the lost box's centre, for `max_age` seconds after the loss;
after that any box counts again (the target may really have moved).
"""
import math


def centre(box):
    x0, y0, x1, y1 = box
    return (x0 + x1) / 2.0, (y0 + y1) / 2.0


def within(box, lost_box, radius):
    (cx, cy), (lx, ly) = centre(box), centre(lost_box)
    return math.hypot(cx - lx, cy - ly) <= radius


def gate(dets, lost_box, radius, lost_age, max_age):
    """Detections the gate lets through (all of them when it is not active).

    dets: objects with a .box (x_min, y_min, x_max, y_max); lost_box: last box of the lost track
    or None; radius <= 0 switches the gate off.
    """
    if lost_box is None or radius <= 0 or lost_age > max_age:
        return list(dets)
    return [d for d in dets if within(d.box, lost_box, radius)]

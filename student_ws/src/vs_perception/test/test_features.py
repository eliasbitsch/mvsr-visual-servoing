"""Mask features: moments vs. enclosing circle under partial occlusion of a round target."""
import math

import cv2
import numpy as np
import pytest

from vs_perception import features

W, H, CX, CY, R = 640, 480, 320, 240, 60


def disc(occluded=0.0, side=+1):
    """A disc as seen from above, with a straight-edged plate covering `occluded` of its width
    from one side (run_eval.spawn_occluder: fraction of the footprint, from the +x side)."""
    m = np.zeros((H, W), np.uint8)
    cv2.circle(m, (CX, CY), R, 1, -1)
    if occluded > 0:
        edge = CX + side * (R - 2 * R * occluded)
        if side > 0:
            m[:, int(round(edge)):] = 0
        else:
            m[:, :int(round(edge))] = 0
    return m


@pytest.mark.parametrize('occluded', [0.2, 0.4])
def test_circle_keeps_centre_and_area_under_occlusion(occluded):
    full = features.from_mask_circle(disc())
    part = features.from_mask_circle(disc(occluded))
    assert math.hypot(part.u - full.u, part.v - full.v) < 1.0
    assert part.area == pytest.approx(full.area, rel=0.03)
    assert not part.angle_valid


@pytest.mark.parametrize('occluded', [0.2, 0.4])
def test_moments_shrink_and_shift_under_occlusion(occluded):
    # The failure the circle mode fixes (EVAL_LOG entry 2): smaller area, centroid moves away
    # from the plate, and the remaining segment even gets a principal axis
    full = features.from_mask(disc())
    part = features.from_mask(disc(occluded))
    assert part.area < 0.9 * full.area
    assert part.u < full.u - 5


def test_circle_matches_moments_without_occlusion():
    m = disc()
    a, b = features.from_mask(m), features.from_mask_circle(m)
    assert math.hypot(a.u - b.u, a.v - b.v) < 1.0
    assert b.area == pytest.approx(a.area, rel=0.05)  # pixel disc vs. ideal circle


def test_stray_blob_does_not_widen_the_circle():
    m = disc()
    m[10:14, 10:14] = 1  # a few pixels far away, e.g. a mask fragment on another object
    f = features.from_mask_circle(m)
    assert math.hypot(f.u - CX, f.v - CY) < 1.0
    assert f.area == pytest.approx(math.pi * R * R, rel=0.05)


def test_beyond_half_hidden_degrades_gracefully():
    # Beyond half the width the visible outline is less than a semicircle and the enclosing
    # circle is the chord's circle. It shrinks slowly (chord half-length sqrt(1 - d^2) R), so
    # 60 % hidden still gives ~96 % of the area; at 80 % the area is clearly too small
    full = math.pi * R * R
    assert features.from_mask_circle(disc(0.6)).area == pytest.approx(0.96 * full, rel=0.03)
    assert features.from_mask_circle(disc(0.8)).area < 0.7 * full


def test_empty_mask():
    assert features.from_mask_circle(np.zeros((H, W), np.uint8)) is None


def test_shapes_registry():
    assert set(features.SHAPES) == {'moments', 'circle'}

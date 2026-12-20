"""Reproduces the Ultralytics SAM 2 mask-prompt crash and checks the one-line fix.

SAM2DynamicInteractivePredictor.update_memory indexes the prepared masks as
`masks[[i]][None]`. _prepare_prompts already returns (N, 1, H, W), so the prompt becomes
(1, 1, 1, H, W) and the mask path of track_step fails. With `masks[[i]]` the mask prompt works.

The test runs on a synthetic sequence (red disc moving over a grey, textured floor) so it needs
no simulation:
  1. stock Ultralytics: refresh the memory with the tracked mask -> expected to raise
  2. patched update_memory: same refresh -> must not raise
  3. track quality over the sequence (IoU with the true disc) for box refresh vs. mask refresh

Run in the fm container (GPU optional):
  docker compose run --rm fm bash -lc '$VS_PYTHON /ws/scripts/repro_sam2_mask_prompt.py'
or with the repo mounted elsewhere, pass the script path. Exit code 0 = fix works.
"""
import os
import sys
import time
import traceback

import cv2
import numpy as np
import ultralytics
from ultralytics.models.sam.predict import SAM2DynamicInteractivePredictor


def frame(t, h=480, w=640):
    """Grey textured floor, a blue box as distractor, a red disc moving to the right."""
    rng = np.random.default_rng(0)
    img = (110 + rng.normal(0, 6, (h, w, 3))).clip(0, 255).astype(np.uint8)
    cv2.rectangle(img, (430, 300), (520, 360), (200, 80, 40), -1)  # BGR: blue box
    cx, cy, r = 220 + 6 * t, 220 + 2 * t, 45
    gt = np.zeros((h, w), np.uint8)
    cv2.circle(gt, (cx, cy), r, 1, -1)
    img[gt > 0] = (40, 40, 200)  # BGR: red
    return img, gt.astype(bool), (cx - r, cy - r, cx + r, cy + r)


def iou(a, b):
    if a is None:
        return 0.0
    return float(np.logical_and(a, b).sum() / max(1, np.logical_or(a, b).sum()))


def make_predictor(weights, device):
    return SAM2DynamicInteractivePredictor(
        overrides=dict(task='segment', mode='predict', imgsz=640, half=device.startswith('cuda'),
                       save=False, verbose=False, conf=0.0, device=device, model=weights),
        max_obj_num=1)


def run(pred, img, **prompts):
    res = pred(source=img, **prompts)[0]
    if res.masks is None or len(res.masks.data) == 0:
        return None
    return res.masks.data[0].cpu().numpy() > 0.5


def track(pred, refresh, steps=30, interval=5):
    """Seed with the true box, track `steps` frames, refresh the memory every `interval` frames
    with 'box' (box of the tracked mask, our workaround) or 'mask' (the tracked mask itself)."""
    pred.memory_bank = []
    pred.obj_idx_set = set()
    img, _, box = frame(0)
    run(pred, img, bboxes=[list(map(float, box))], obj_ids=[0], update_memory=True)
    ious = []
    for t in range(1, steps + 1):
        img, gt, _ = frame(t)
        pred.obj_idx_set = {0}
        mask = run(pred, img)
        ious.append(iou(mask, gt))
        if t % interval == 0 and mask is not None:
            if refresh == 'mask':
                run(pred, img, masks=[mask.astype(np.float32)], obj_ids=[0], update_memory=True)
            else:
                ys, xs = np.nonzero(mask)
                run(pred, img, bboxes=[[float(xs.min()), float(ys.min()),
                                        float(xs.max() + 1), float(ys.max() + 1)]],
                    obj_ids=[0], update_memory=True)
            if len(pred.memory_bank) > 5:  # same pruning as the tracker: first + newest
                del pred.memory_bank[1:len(pred.memory_bank) - 4]
    return ious


def patched_update_memory(self, obj_ids=None, points=None, labels=None, masks=None):
    """Upstream update_memory with the (N, 1, H, W) masks reduced to (N, H, W), so that its
    `masks[[i]][None]` yields the (1, 1, H, W) prompt that track_step expects."""
    if masks is not None and masks.ndim == 4:
        masks = masks[:, 0]
    return _orig_update_memory(self, obj_ids, points, labels, masks)


_orig_update_memory = SAM2DynamicInteractivePredictor.update_memory


def main():
    folder = os.environ.get('VS_WEIGHTS_DIR', os.path.expanduser('~/.cache/vs_weights'))
    weights = os.path.join(folder, 'sam2.1_t.pt')
    import torch
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print(f'ultralytics {ultralytics.__version__}, torch {torch.__version__}, device {device}')
    pred = make_predictor(weights, device)

    print('\n[1] stock update_memory with a mask prompt')
    stock_error = None
    try:
        track(pred, 'mask', steps=6, interval=5)
        print('    no error (upstream may have fixed it)')
    except Exception as exc:  # the bug under test
        stock_error = f'{type(exc).__name__}: {exc}'
        print('    raised ' + stock_error.splitlines()[0][:300])
        traceback.print_exc(limit=-3)

    print('\n[2] patched update_memory (mask prompt as (1, 1, H, W))')
    SAM2DynamicInteractivePredictor.update_memory = patched_update_memory
    try:
        track(pred, 'mask', steps=6, interval=5)
        print('    ok')
    except Exception:
        traceback.print_exc()
        return 1

    print('\n[3] track quality, 30 frames, refresh every 5 frames (IoU with the true disc)')
    for mode in ('box', 'mask'):
        t0 = time.monotonic()
        ious = track(pred, mode)
        dt = (time.monotonic() - t0) / len(ious)
        print(f'    {mode:4s} refresh: mean IoU {np.mean(ious):.3f}, min {np.min(ious):.3f}, '
              f'{dt * 1000:.0f} ms/frame incl. refresh')

    print('\n[4] our tracker (vs_perception Sam2Tracker) with refresh_with_mask=True')
    SAM2DynamicInteractivePredictor.update_memory = _orig_update_memory  # tracker brings its fix
    sys.path.insert(0, os.environ.get('VS_PERCEPTION_SRC', '/ws/student/src/vs_perception'))
    from vs_perception.trackers import Sam2Tracker
    tracker = Sam2Tracker(device=device, refresh_with_mask=True, refresh_interval=5)
    img, _, box = frame(0)

    def rgb(bgr):
        return np.ascontiguousarray(bgr[:, :, ::-1])
    tracker.init(rgb(img), box)
    ious = []
    for t in range(1, 31):
        img, gt, _ = frame(t)
        tracker.update(rgb(img))
        ious.append(iou(tracker.mask, gt))
    print(f'    mean IoU {np.mean(ious):.3f}, min {np.min(ious):.3f}, '
          f'memory entries {len(tracker._bank)}')
    ok = np.min(ious) > 0.9
    print('\nresult: stock ' + ('CRASH' if stock_error else 'ok') + ', patched ok, tracker '
          + ('ok' if ok else 'FAILED'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())

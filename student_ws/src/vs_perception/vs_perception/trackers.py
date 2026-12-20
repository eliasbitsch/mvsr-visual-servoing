"""Fast frame-to-frame trackers that bridge the gap between two detector calls."""
from abc import ABC, abstractmethod

import threading

import cv2
import numpy as np

from vs_perception.device import resolve_device
from vs_perception import sam2_utils
from vs_perception.registry import Registry, weights_path

TRACKERS = Registry('tracker')


def warm_up_image():
    """A table-like 640x480 scene with a few coloured blocks: warm-up input for the models
    (a black frame skips most of the work a real one causes)."""
    img = np.full((480, 640, 3), (150, 140, 120), np.uint8)
    for (x, y), colour in zip([(120, 140), (300, 220), (460, 120)],
                              [(200, 30, 30), (30, 60, 200), (40, 170, 60)]):
        cv2.rectangle(img, (x, y), (x + 70, y + 90), colour, -1)
    return img


class Tracker(ABC):
    # Per-frame target mask if the tracker produces one (used for features instead of the box)
    mask = None
    # True if one update costs more than a camera period: the node then feeds only the newest frame
    slow = False

    def load(self):
        """Load heavy resources once, before the first frame."""

    @abstractmethod
    def init(self, image_rgb, box):
        """Start tracking box (x_min, y_min, x_max, y_max) in image_rgb."""

    @abstractmethod
    def update(self, image_rgb):
        """Return the new box, or None if the target is lost."""


class _OpenCvTracker(Tracker):
    factory = None

    def __init__(self, **_):
        self._tracker = None

    def init(self, image_rgb, box):
        x0, y0, x1, y1 = box
        self._tracker = self.factory()
        self._tracker.init(image_rgb, (int(x0), int(y0), int(x1 - x0), int(y1 - y0)))

    def update(self, image_rgb):
        if self._tracker is None:
            return None
        ok, (x, y, w, h) = self._tracker.update(image_rgb)
        if not ok or w <= 1 or h <= 1:
            return None
        return (float(x), float(y), float(x + w), float(y + h))


@TRACKERS.register('csrt')
class CsrtTracker(_OpenCvTracker):
    """Accurate, ~30-60 fps at 640x480 on a laptop CPU."""
    factory = staticmethod(cv2.TrackerCSRT.create)


@TRACKERS.register('kcf')
class KcfTracker(_OpenCvTracker):
    """Faster than CSRT, does not adapt the box size (bad for approach motions)."""
    factory = staticmethod(cv2.TrackerKCF.create)


@TRACKERS.register('none')
class NoTracker(Tracker):
    """Baseline for the latency study: features only exist on detector frames."""

    def __init__(self, **_):
        pass

    def init(self, image_rgb, box):
        pass

    def update(self, image_rgb):
        return None


def _mask_prompt_fixed_predictor():
    """SAM2DynamicInteractivePredictor with working mask prompts.

    Ultralytics (seen in 8.4.203 and 8.4.210) prepares mask prompts as (N, 1, H, W) and then
    indexes them in update_memory as `masks[[i]][None]`, a 5-D tensor: track_step fails with
    "Input and output must have the same number of spatial dimensions". Dropping the channel
    axis first gives the (1, 1, H, W) prompt it expects. Reproduced and checked by
    scripts/repro_sam2_mask_prompt.py; box prompts are unaffected.
    """
    from ultralytics.models.sam.predict import SAM2DynamicInteractivePredictor

    class Predictor(SAM2DynamicInteractivePredictor):
        def update_memory(self, obj_ids=None, points=None, labels=None, masks=None):
            if masks is not None and masks.ndim == 4:
                masks = masks[:, 0]
            return super().update_memory(obj_ids, points, labels, masks)

    return Predictor


@TRACKERS.register('sam2')
class Sam2Tracker(Tracker):
    """SAM 2.1 tiny with a memory bank (Ultralytics, Apache 2.0 weights).

    Initialised with a detector box, then segments every frame by attending to the prompted
    frame and to the last confident masks. Gives a mask (centroid, area, angle) per update.
    One predictor and model are shared by all instances (the node creates a new tracker for
    every detection); each instance only owns its memory bank, swapped in under a lock.
    """
    slow = True
    _lock = threading.Lock()
    _predictor = None

    def __init__(self, device='auto', weights='sam2.1_t.pt', min_score=0.05,
                 refresh_interval=15, max_memory=4, imgsz=640, half=True,
                 refresh_with_mask=False, max_area_step=0.0, **_):
        self.device = resolve_device(device)
        self.weights = weights
        # 640 px + FP16 instead of 1024 px FP32: 83 instead of 693 ms per frame on the laptop
        # GPU with a mask within 1 % (measured 17.11.); 1024 is SAM's training size
        self.imgsz, self.half = imgsz, half
        self.min_score = min_score
        self.refresh_interval = refresh_interval
        self.max_memory = max_memory
        # Memory refresh prompt: the box of the tracked mask (default, used in all campaigns) or
        # the mask itself (needs the update_memory fix below; same IoU on scripts/
        # repro_sam2_mask_prompt.py)
        self.refresh_with_mask = refresh_with_mask
        # Lost when the mask area changes by more than this factor from one frame to the next
        # (sam2_utils.area_jumped); 0 = off, as in all campaigns
        self.max_area_step = max_area_step
        self._bank = []
        self._ref_area = self._prev_area = 0.0
        self._since_refresh = 0
        self.score = 0.0

    def load(self):
        with self._lock:
            self._get_predictor()
        # Warm-up: the first calls load the weights and initialise CUDA; a dozen updates on a
        # scene with content, so the memory bank path runs too, then the state is reset
        img = warm_up_image()
        self.init(img, (120, 140, 190, 230))
        for _ in range(12):
            self.update(img)
        self._bank, self.mask = [], None
        self._ref_area = self._prev_area = 0.0

    def _get_predictor(self):
        cls = Sam2Tracker
        if cls._predictor is None:
            cls._predictor = _mask_prompt_fixed_predictor()(
                overrides=dict(task='segment', mode='predict', imgsz=self.imgsz,
                               half=self.half and self.device.startswith('cuda'), save=False,
                               verbose=False, conf=0.0, device=self.device,
                               model=weights_path(self.weights)),
                max_obj_num=1)
        return cls._predictor

    def _run(self, image_rgb, **prompts):
        """One predictor call with this instance's memory bank; returns (mask, score)."""
        predictor = self._get_predictor()
        predictor.memory_bank = self._bank
        # Ultralytics expects BGR numpy input
        result = predictor(source=np.ascontiguousarray(image_rgb[:, :, ::-1]), **prompts)[0]
        if result.masks is None or len(result.masks.data) == 0:
            return None, 0.0
        mask = result.masks.data[0].cpu().numpy() > 0.5
        found = result.boxes is not None and len(result.boxes)
        score = float(result.boxes.conf[0]) if found else 0.0
        return mask, score

    def init(self, image_rgb, box):
        with self._lock:
            predictor = self._get_predictor()
            self._bank = []
            predictor.obj_idx_set = set()
            mask, self.score = self._run(image_rgb, bboxes=[[float(v) for v in box]],
                                         obj_ids=[0], update_memory=True)
        self.mask = mask
        self._ref_area = float(np.count_nonzero(mask)) if mask is not None else 0.0
        self._prev_area = self._ref_area
        self._since_refresh = 0

    def update(self, image_rgb):
        if not self._bank:
            return None
        with self._lock:
            self._get_predictor().obj_idx_set = {0}
            mask, self.score = self._run(image_rgb)
            if not sam2_utils.mask_is_valid(mask, self.score, self._ref_area, self.min_score):
                self.mask = None
                return None
            area = float(np.count_nonzero(mask))
            if sam2_utils.area_jumped(area, self._prev_area, self.max_area_step):
                self.mask = None
                return None
            self._prev_area = area
            self._since_refresh += 1
            if sam2_utils.refresh_due(self._since_refresh, self.refresh_interval, self.score,
                                      3 * self.min_score):
                if self.refresh_with_mask:
                    self._run(image_rgb, masks=[mask.astype(np.float32)], obj_ids=[0],
                              update_memory=True)
                else:
                    box = sam2_utils.mask_to_box(mask)
                    self._run(image_rgb, bboxes=[list(box)], obj_ids=[0], update_memory=True)
                sam2_utils.prune_memory(self._bank, self.max_memory)
                self._since_refresh = 0
        self.mask = mask
        return sam2_utils.mask_to_box(mask)

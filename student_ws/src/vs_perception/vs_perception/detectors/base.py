from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import numpy as np

from vs_perception.device import resolve_device
from vs_perception.registry import Registry

DETECTORS = Registry('detector')
register_detector = DETECTORS.register


@dataclass
class Detection:
    box: tuple  # x_min, y_min, x_max, y_max in pixels
    score: float
    label: str = ''
    mask: Optional[np.ndarray] = None  # bool HxW, if the model produces one


class Detector(ABC):
    """Open-vocabulary localisation: image + text prompt -> boxes.

    Heavy imports (torch, transformers, ...) belong in load(), so listing or
    creating detectors works without a GPU stack.
    """
    # What the last detect() asked and got back, for the demo's model trace (perception node
    # publishes it on /vs/detector_trace): {'request', 'reasoning', 'answer'}; None = nothing extra
    last_trace = None

    # device 'auto': cuda if available, else cpu
    def __init__(self, device='auto', score_threshold=0.3, **options):
        self.device = resolve_device(device)  # was self.device = device
        self.score_threshold = score_threshold
        self.options = options

    @abstractmethod
    def load(self):
        """Download / load weights. Called once, before the first detect()."""

    @abstractmethod
    def detect(self, image_rgb: np.ndarray, prompt: str) -> list:
        """Return Detection objects above score_threshold, any order."""

    def detect_by_example(self, image_rgb: np.ndarray, example_rgb: np.ndarray,
                          label: str = '') -> list:
        """Find the object shown in `example_rgb` (a crop) instead of a text prompt.

        Optional: only models that accept an image as query implement it (offline comparison
        text vs. example image in vs_evaluation.bench_detectors; the closed loop uses text).
        """
        raise NotImplementedError(f'{type(self).__name__} takes text prompts only')

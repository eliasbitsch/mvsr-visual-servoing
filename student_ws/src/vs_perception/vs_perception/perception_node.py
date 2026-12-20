"""Target localisation: slow foundation model in a worker thread, fast tracker on every frame.

The detector result belongs to the frame it was computed on, which is already old when it
arrives. The worker therefore initialises a fresh tracker on that buffered frame and replays it
through all frames since; only then is it swapped in. The running tracker keeps publishing in
the meantime, so neither the model latency nor the replay shows up as a gap or jump.
"""
import json
import queue
import threading
import time
from collections import deque

import cv2
import rclpy
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CompressedImage, Image
import numpy as np
from std_msgs.msg import Bool, Float64MultiArray, String
from vs_interfaces.msg import ObjectFeatures

from vs_perception import features, redetect
from vs_perception.detectors import DETECTORS
from vs_perception.image_utils import from_rgb, to_rgb
from vs_perception.refiners import REFINERS
from vs_perception.trackers import TRACKERS, NoTracker, warm_up_image
from vs_perception.verifiers import VERIFIERS
from vs_perception.device import resolve_device


cv2.setNumThreads(2)  # default pool = all cores, mostly spinning; CSRT does not need more


class PerceptionNode(Node):

    def __init__(self):
        super().__init__('perception_node')
        params = {
            'detector': 'grounding_dino', 'prompt': 'red can', 'detector_period': 1.0,
            'detector_delay': 0.0,
            'score_threshold': 0.3, 'device': 'auto', 'tracker': 'csrt', 'refiner': 'none',
            'image_topic': '/camera/image_raw', 'max_missed_detections': 3,
            'frame_buffer_size': 150, 'publish_debug_image': True,
            'detect_on_loss': False,
            # tracker:=sam2 only: refresh its memory with the tracked mask instead of its box
            'sam2_refresh_with_mask': False,
            # tracker:=sam2 only: track lost when the mask area jumps by more than this factor
            # between two frames (a plate over the target took the mask over); 0 = off
            'sam2_max_area_step': 0.0,
            # After a lost track, accept only detections within this many px of where it was
            # lost, for redetect_gate_s seconds (redetect.py); 0 = off, any box counts
            'redetect_gate_px': 0.0, 'redetect_gate_s': 30.0,
            # Colour of the target mask in the debug image while IBVS servos: red above this
            # feature error norm, yellow below, green once the controller reports convergence
            'servo_near_error': 0.1,
            # Frames per second through tracker and features, 0 = every frame. The demo lowers
            # it while the robot stands still: SAM 2 on every idle frame kept the GPU busy
            'max_rate': 0.0,
            # Variant of the detector's weights, e.g. IDEA-Research/grounding-dino-base
            # ('' = default)
            'detector_model': '',
            # Second check of every detector box against the prompt (verifiers.py); 'none' keeps
            # all boxes. Threshold < 0 = the verifier's calibrated default
            'verifier': 'none', 'verifier_threshold': -1.0,
            # Set by the node itself: the verifier name once it is loaded (runtime switch)
            'verifier_loaded': '',
            # Set by the node itself: "<detector>|<model>|<device>" once that detector is loaded
            'detector_loaded': '',
            # "<detector>|<model>": detector and weights in one change, so a switch loads once
            # (the Lichtblick prompt bar sets one parameter per call)
            'detector_select': '',
            # How the mask becomes features (features.SHAPES): 'moments' (centroid, area,
            # principal axis) or 'circle' (smallest enclosing circle, for round targets: stays
            # right under partial occlusion). The evaluation sets it per target
            'feature_shape': 'moments',
        }
        for name, default in params.items():
            self.declare_parameter(name, default)
        p = {name: self.get_parameter(name).value for name in params}
        self.prompt = p['prompt']
        # Raised whenever the prompt is set: a detection started before belongs to another view
        # (same text, earlier start pose) and is dropped, not seeded into the new track
        self.prompt_gen = 0
        # Only frames that arrive after the prompt go to the model: right after a stack start the
        # image stream lags: Qwen and Gemma got a frame from before the move (red can 216 px off)
        self.prompt_seq = -1
        self.period = p['detector_period']
        # Extra latency per FM call for the inference-time study (emulates slower hardware)
        self.delay = p['detector_delay']
        self.max_missed = p['max_missed_detections']
        self.debug = p['publish_debug_image']
        self.detect_on_loss = p['detect_on_loss']
        self.device = resolve_device(p['device'])  # auto detect device
        self.max_rate = p['max_rate']
        self.feature_shape = self.checked_shape(p['feature_shape'])
        self.last_processed = 0.0
        self.gate_px, self.gate_s = p['redetect_gate_px'], p['redetect_gate_s']
        self.lost_box, self.lost_at = None, 0.0  # last box of a lost track (re-detection gate)

        self.get_logger().info(f'loading detector "{p["detector"]}" on {self.device} ...')
        t0 = time.monotonic()
        self.score_threshold = p['score_threshold']
        self.det_name, self.det_model = p['detector'], p['detector_model']
        self.reload_detector = threading.Event()
        self.detector = self.create_detector(self.det_name, self.det_model)
        self.refiner = REFINERS.create(p['refiner'], device=self.device)
        self.refiner.load()
        self.verifier_name = p['verifier']
        self.verifier_threshold = p['verifier_threshold']
        self.reload_verifier = threading.Event()
        self.verifier = self.create_verifier()
        self.tracker_name = p['tracker']
        self.tracker_args = {'device': self.device,
                             'refresh_with_mask': p['sam2_refresh_with_mask'],
                             'max_area_step': p['sam2_max_area_step']}
        self.tracker = TRACKERS.create(self.tracker_name, **self.tracker_args)
        self.tracker.load()
        self.tracking = not isinstance(self.tracker, NoTracker)
        self.get_logger().info(f'models ready after {time.monotonic() - t0:.1f} s')

        self.frames = deque(maxlen=p['frame_buffer_size'])
        self.seq = 0
        self.latest = None
        self.latest_lock = threading.Lock()
        self.results = queue.Queue()

        self.track_box = None
        # A detection with a box is queued but not yet applied: with detect_on_loss the model
        # must not run again before the tracker took it (a VLM call costs seconds of GPU)
        self.seed_pending = False
        self.track_seq = -1
        self.det_stamp = None
        self.det_mask = None
        self.score = 0.0
        self.latency = 0.0
        self.missed = 0

        self.pub = self.create_publisher(ObjectFeatures, '/vs/features', 10)
        self.debug_pub = self.create_publisher(Image, '/vs/debug_image', 2)
        # JPEG copy for the web GUI: the raw image is ~9 MB/s, which the browser decodes slowly
        self.debug_jpeg_pub = self.create_publisher(
            CompressedImage, '/vs/debug_image/compressed', 2)
        # Model trace for the demo: one JSON message per model call (prompt, reasoning, answer,
        # boxes, latency) and the image the model got (frame_id 'trace:<id>' pairs the two)
        # Latched (last 20 calls): a GUI that connects later still shows the recent calls
        latched = QoSProfile(depth=20, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.trace_pub = self.create_publisher(String, '/vs/detector_trace', latched)
        self.trace_img_pub = self.create_publisher(CompressedImage,
                                                   '/vs/detector_input/compressed', latched)
        self.trace_id = 0
        # Tracking status as text for the GUI (vs_bringup layout, panel "Tracking status"): the
        # debug image itself carries no text, burnt-in text was pixelated and hard to read
        self.status_pub = self.create_publisher(String, '/vs/track_status', 10)
        self.vis_mask = None  # mask of the target in the last processed frame, for the overlay
        # Servo progress from the controller, only for the colour of the overlay
        self.servo_err, self.servo_converged, self.servo_time = None, False, 0.0
        self.create_subscription(Float64MultiArray, '/ibvs_node/error', self.on_servo_error, 10)
        self.create_subscription(Bool, '/ibvs_node/converged',
                                 lambda m: setattr(self, 'servo_converged', m.data), 10)
        # A slow tracker would otherwise work through a backlog of stale frames
        qos = qos_profile_sensor_data
        if self.tracker.slow:
            qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Image, p['image_topic'], self.on_image, qos)
        self.add_on_set_parameters_callback(self.on_params)

        self._stop = threading.Event()
        self.mark_loaded()
        threading.Thread(target=self.detector_loop, daemon=True).start()

    def create_detector(self, name, model):
        # model: weights variant (model_id) or, for the VLM detector, the served model name
        opts = {'model_id': model, 'model': model} if model else {}
        det = DETECTORS.create(name, device=self.device, score_threshold=self.score_threshold,
                               **opts)
        det.load()
        if name != 'vlm':  # local models only: a VLM call would cost a cloud request
            # Warm-up: the first calls after loading took 11-22 s instead of 0.6 s, long enough
            # to lose the first target of a block (CUDA kernels, allocator); not on a VLM server
            for _ in range(3):
                det.detect(warm_up_image(), self.prompt)
        return det

    def create_verifier(self):
        threshold = self.verifier_threshold if self.verifier_threshold >= 0 else None
        verifier = VERIFIERS.create(self.verifier_name, device=self.device, threshold=threshold)
        verifier.load()
        return verifier

    def mark_loaded(self):
        self.set_parameters([Parameter('detector', Parameter.Type.STRING, self.det_name),
                             Parameter('detector_model', Parameter.Type.STRING, self.det_model),
                             Parameter('detector_loaded', Parameter.Type.STRING,
                                       f'{self.det_name}|{self.det_model}|{self.device}'),
                             Parameter('verifier_loaded', Parameter.Type.STRING,
                                       self.verifier_name)])

    def switch_verifier(self):
        """Runs in the detector thread, between two detections (live demo switch)."""
        self.reload_verifier.clear()
        self.verifier = self.create_verifier()
        self.track_box = None  # the next detection is checked by the new verifier
        self.mark_loaded()
        self.get_logger().info(f'verifier "{self.verifier_name}" ready')

    def switch_detector(self):
        """Runs in the detector thread: free the old model, load the requested one."""
        self.reload_detector.clear()
        t0 = time.monotonic()
        self.get_logger().info(f'switching detector to "{self.det_name}" {self.det_model}')
        old, self.detector = self.detector, None
        del old
        try:
            import gc

            import torch
            gc.collect()
            torch.cuda.empty_cache()
        except ImportError:
            pass
        self.detector = self.create_detector(self.det_name, self.det_model)
        self.track_box = None  # the next detection comes from the new model
        self.mark_loaded()
        self.get_logger().info(f'detector ready after {time.monotonic() - t0:.1f} s')

    @staticmethod
    def checked_shape(name):
        if name not in features.SHAPES:
            raise ValueError(f'feature_shape "{name}": one of {sorted(features.SHAPES)}')
        return name

    def on_params(self, changes):
        for c in changes:
            # Refuse a wrong value before anything is applied, so the node keeps its old mode
            if c.name == 'feature_shape' and c.value not in features.SHAPES:
                return SetParametersResult(successful=False,
                                           reason=f'one of {sorted(features.SHAPES)}')
            if c.name == 'device' and c.value not in ('auto', 'cpu', 'cuda'):
                return SetParametersResult(successful=False, reason='auto, cpu or cuda')
            if c.name == 'device' and c.value == 'cuda' and resolve_device('auto') != 'cuda':
                return SetParametersResult(successful=False, reason='no CUDA GPU on this machine')
        for c in changes:
            if c.name == 'prompt':
                # Also for the same prompt: setting it starts a fresh detection in the current
                # view (the evaluation sets it after every move, so no track carries over)
                self.prompt = c.value
                self.prompt_gen += 1
                self.prompt_seq = self.seq
                self.track_box = None
                self.lost_box = None  # a new search, not a re-detection
                self.seed_pending = False
                self.get_logger().info(f'prompt "{self.prompt}", new detection')
            elif c.name == 'detector_period':
                self.period = c.value
            elif c.name == 'detector_delay':
                self.delay = c.value
            elif c.name == 'max_rate':
                self.max_rate = c.value
            elif c.name == 'redetect_gate_px':
                self.gate_px = c.value
            elif c.name == 'redetect_gate_s':
                self.gate_s = c.value
            elif c.name == 'sam2_max_area_step' and hasattr(self, 'tracker'):
                # Every detection starts a new tracker with these arguments
                self.tracker_args['max_area_step'] = c.value
                self.tracker.max_area_step = c.value
            elif c.name == 'feature_shape':
                self.feature_shape = self.checked_shape(c.value)
            elif c.name == 'verifier' and hasattr(self, 'reload_verifier'):
                self.verifier_name = c.value
                self.reload_verifier.set()
            elif c.name == 'verifier_threshold' and hasattr(self, 'verifier'):
                self.verifier_threshold = c.value
                default = type(self.verifier).threshold
                self.verifier.threshold = c.value if c.value >= 0 else default
            elif c.name == 'device' and hasattr(self, 'reload_detector'):
                # Live CPU/GPU switch (demo app): the model is reloaded on the new device, the
                # next track starts there too
                self.device = resolve_device(c.value)
                self.tracker_args['device'] = self.device
                self.reload_detector.set()
            elif c.name == 'detector_select' and c.value and hasattr(self, 'reload_detector'):
                self.det_name, _, self.det_model = c.value.partition('|')
                self.reload_detector.set()
            elif c.name in ('detector', 'detector_model') and hasattr(self, 'reload_detector'):
                # mark_loaded writes the loaded names back: the same value is no switch
                if c.value == (self.det_name if c.name == 'detector' else self.det_model):
                    continue
                if c.name == 'detector':
                    self.det_name = c.value
                else:
                    self.det_model = c.value
                self.reload_detector.set()
        return SetParametersResult(successful=True)

    def detector_loop(self):
        next_run = 0.0
        while not self._stop.is_set():
            if self.reload_detector.is_set():
                try:
                    self.switch_detector()
                except Exception as exc:  # keep the node alive; report through the status
                    self.get_logger().error(f'detector switch failed: {exc}')
                    self.set_parameters([Parameter('detector_loaded', Parameter.Type.STRING,
                                                   f'failed|{exc}'[:300])])
                continue
            if self.reload_verifier.is_set():
                try:
                    self.switch_verifier()
                except Exception as exc:  # keep the previous verifier
                    self.get_logger().error(f'verifier switch failed: {exc}')
                    self.set_parameters([Parameter('verifier_loaded', Parameter.Type.STRING,
                                                   f'failed|{exc}'[:300])])
                continue
            if self.detector is None:
                time.sleep(0.05)
                continue
            with self.latest_lock:
                frame = self.latest
            # detect_on_loss: the model only runs while there is no track to follow
            idle = self.detect_on_loss and (self.track_box is not None or self.seed_pending)
            stale = frame is not None and frame[0] <= self.prompt_seq
            if frame is None or stale or idle or time.monotonic() < next_run:
                time.sleep(0.005)
                continue
            next_run = time.monotonic() + self.period
            seq, stamp, img = frame
            prompt, gen = self.prompt, self.prompt_gen
            t0 = time.monotonic()
            self.detector.last_trace = None
            n_raw = 0
            error = ''
            try:
                dets = self.detector.detect(img, prompt)
                n_raw = len(dets)
            except Exception as exc:  # keep the node alive, the tracker may still run
                # OSError covers timeouts and refused connections of the VLM servers: transient,
                # not a fault of the stack (the evaluation restarts the stack on 'detector failed')
                kind = 'detector request failed' if isinstance(exc, OSError) else 'detector failed'
                self.get_logger().error(f'{kind}: {exc}')
                error = f'{kind}: {exc}'
                dets = []
            # Inside the timed span: the verifier's cost is part of the detector latency
            try:
                n = len(dets)
                dets = self.verifier.filter(img, prompt, dets)
                if len(dets) < n:
                    self.get_logger().info(f'verifier dropped {n - len(dets)} of {n} boxes '
                                           f'for "{prompt}"', throttle_duration_sec=2.0)
            except Exception as exc:  # a broken verifier must not stop the detections
                self.get_logger().error(f'verifier failed, boxes kept: {exc}')
            if self.delay > 0:
                time.sleep(self.delay)
            latency = time.monotonic() - t0
            lost_box, lost_at = self.lost_box, self.lost_at
            if lost_box is not None and dets:
                kept = redetect.gate(dets, lost_box, self.gate_px, time.monotonic() - lost_at,
                                     self.gate_s)
                if len(kept) < len(dets):
                    self.get_logger().info(
                        f're-detection gate: {len(dets) - len(kept)} of {len(dets)} boxes farther '
                        f'than {self.gate_px:.0f} px from where the track was lost',
                        throttle_duration_sec=2.0)
                dets = kept
            best = max(dets, key=lambda d: d.score) if dets else None
            if gen == self.prompt_gen:  # an outdated answer must not count as the new one
                self.publish_trace(img, prompt, dets, best, latency, n_raw, error)
            replay = self.replay_tracker(seq, best.box) if best else None
            self.seed_pending = best is not None
            self.results.put((stamp, prompt, gen, best, latency, replay))

    def publish_trace(self, img, prompt, dets, best, latency, n_raw, error=''):
        """One message per model call for the demo's model trace; never breaks detection."""
        try:
            self.trace_id += 1
            extra = getattr(self.detector, 'last_trace', None) or {}
            ranked = sorted(dets, key=lambda d: d.score, reverse=True)[:5]
            # The VLM detector knows its served model even when it came from VS_VLM_MODEL
            served = getattr(self.detector, 'model', None)
            model = served if isinstance(served, str) and served else (self.det_model
                                                                       or self.det_name)
            trace = {
                'id': self.trace_id, 'time': time.time(),
                'detector': self.det_name, 'model': model,
                'prompt': prompt, 'latency_s': round(latency, 3),
                'boxes': [{'box': [round(float(v), 1) for v in d.box],
                           'score': round(float(d.score), 3), 'label': d.label} for d in ranked],
                'chosen': 0 if best is not None else None,
                'verifier_dropped': max(0, n_raw - len(dets)),
                'request': extra.get('request', ''), 'reasoning': extra.get('reasoning', ''),
                'answer': extra.get('answer', ''), 'error': error,
            }
            small = cv2.resize(img, (320, int(320 * img.shape[0] / img.shape[1])),
                               interpolation=cv2.INTER_AREA)
            ok, jpg = cv2.imencode('.jpg', cv2.cvtColor(small, cv2.COLOR_RGB2BGR),
                                   [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                msg = CompressedImage(format='jpeg', data=jpg.tobytes())
                msg.header.stamp = self.get_clock().now().to_msg()
                msg.header.frame_id = f'trace:{self.trace_id}'
                self.trace_img_pub.publish(msg)
            self.trace_pub.publish(String(data=json.dumps(trace)))
            # Readable copy for Lichtblick's log panel (filtered there on "model call")
            if best is not None:
                b = best.box
                outcome = f'target at ({b[0]:.0f},{b[1]:.0f})-({b[2]:.0f},{b[3]:.0f}) px'
            elif error:
                outcome = f'{error}, robot stays'
            else:
                outcome = 'no target, robot stays'
            if trace['reasoning']:
                why = '\n  reasoning: ' + ' '.join(trace['reasoning'].split())[:400]
            elif self.det_name != 'vlm' and ranked:
                why = '\n  candidates: ' + ', '.join(f'{d.label or "?"} {d.score:.2f}'
                                                     for d in ranked)
            else:
                why = ''
            answer = (f'\n  answer: {" ".join(trace["answer"].split())[:200]}'
                      if trace['answer'] else '')
            self.get_logger().info(f'model call: {trace["model"]} "{prompt}" -> {outcome} '
                                   f'({latency:.2f} s){why}{answer}')
        except Exception as exc:
            self.get_logger().warn(f'model trace not published: {exc}', throttle_duration_sec=10.0)

    def buffered_since(self, seq):
        with self.latest_lock:
            return [f for f in self.frames if f[0] >= seq]

    def replay_tracker(self, det_seq, box):
        """Fresh tracker started on the detection frame and run up to the newest frame.
        Returns (tracker, box or None if lost, seq of the last frame it saw)."""
        tracker = TRACKERS.create(self.tracker_name, **self.tracker_args)
        buffered = self.buffered_since(det_seq)
        if not buffered or buffered[0][0] != det_seq:
            # Detection frame already dropped from the buffer: accept the small error
            buffered = self.buffered_since(self.seq)
        tracker.init(buffered[0][2], box)
        last = buffered[0][0]
        if not self.tracking:
            return tracker, box, last
        rest = buffered[1:]
        if tracker.slow:  # skip the frames in between, the newest one is enough
            rest = rest[-1:]
        for seq, _, img in rest:
            box = tracker.update(img)
            if box is None:
                return tracker, None, seq
            last = seq
        return tracker, box, last

    def apply_detections(self):
        """Returns (fresh detection applied, any detector result for this prompt arrived)."""
        fresh = arrived = False
        while not self.results.empty():
            stamp, prompt, gen, best, latency, replay = self.results.get_nowait()
            self.seed_pending = False  # set before the put, so this result is the pending one
            if prompt != self.prompt or gen != self.prompt_gen:
                continue
            arrived = True
            self.latency = latency
            if best is None:
                self.missed += 1
                if self.missed >= self.max_missed:
                    self.track_box = None
                continue
            self.missed = 0
            self.score = best.score
            self.det_stamp = stamp
            self.det_mask = best.mask
            # lost_box is not cleared on a re-detection: a track that breaks again inside the
            # replay leaves no new anchor, and a cleared gate let a box 170 px away through
            # (18.12., green cup). It moves with every later loss and ends with the prompt.
            self.tracker, self.track_box, self.track_seq = replay
            fresh = True
        return fresh, arrived

    def on_image(self, msg):
        img = to_rgb(msg)
        with self.latest_lock:
            self.seq += 1
            self.frames.append((self.seq, msg.header.stamp, img))
            self.latest = (self.seq, msg.header.stamp, img)

        now = time.monotonic()
        if self.max_rate > 0 and now - self.last_processed < 1.0 / self.max_rate:
            return  # frame stays in the buffer for the detector replay
        self.last_processed = now

        fresh, arrived = self.apply_detections()
        tracking = self.tracking
        # Catch up the frames that arrived while the worker replayed (usually one or two)
        if self.track_box is not None and tracking and self.track_seq < self.seq:
            pending = self.buffered_since(self.track_seq + 1)
            for seq, _, frame in (pending[-1:] if self.tracker.slow else pending):
                before = self.track_box
                self.track_box = self.tracker.update(frame)
                self.track_seq = seq
                if self.track_box is None:
                    self.lost_box, self.lost_at = before, time.monotonic()
                    break

        out = ObjectFeatures(header=msg.header, prompt=self.prompt,
                             source='detector' if fresh else 'tracker')
        box = self.track_box
        # Without a tracker, features only exist at the moment a detection arrives
        if box is not None and (tracking or fresh):
            mask = self.tracker.mask if tracking else None
            if mask is None:
                mask = self.det_mask if fresh and self.det_mask is not None else \
                    self.refiner.refine(img, box)
            self.vis_mask = mask
            f = features.SHAPES[self.feature_shape](mask) if mask is not None else None
            f = f or features.from_box(box)
            out.valid = True
            out.u, out.v, out.area, out.angle = f.u, f.v, f.area, f.angle
            out.angle_valid = f.angle_valid
            out.bbox = [float(x) for x in box]
            out.score = self.score
        # Without a tracker a frame between detector results carries no measurement: publishing it
        # as invalid made the controller stop at the first gap. Invalid goes out only once the
        # detector itself has missed the target max_missed times.
        silent = not tracking and not fresh and not (arrived and self.track_box is None)
        if self.det_stamp is not None:
            out.detection_age = (Time.from_msg(msg.header.stamp)
                                 - Time.from_msg(self.det_stamp)).nanoseconds * 1e-9
        out.detector_latency = self.latency
        if not out.valid:
            self.vis_mask = None
        if not silent:
            self.pub.publish(out)
        self.publish_status(out)

        raw_subs = self.debug_pub.get_subscription_count()
        jpeg_subs = self.debug_jpeg_pub.get_subscription_count()
        if self.debug and (raw_subs or jpeg_subs):
            vis = self.draw(img, out)
            if raw_subs:
                self.debug_pub.publish(from_rgb(vis, msg.header))
            if jpeg_subs:
                ok, jpg = cv2.imencode('.jpg', cv2.cvtColor(vis, cv2.COLOR_RGB2BGR),
                                       [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ok:
                    self.debug_jpeg_pub.publish(CompressedImage(header=msg.header, format='jpeg',
                                                                data=jpg.tobytes()))

    def on_servo_error(self, msg):
        self.servo_err = float(np.linalg.norm(msg.data)) if len(msg.data) else None
        self.servo_time = time.monotonic()

    def servo_state(self, f):
        """'lost', 'tracked' (not servoing), 'far', 'near' or 'on target', with its RGB colour."""
        if not f.valid:
            return 'lost', (220, 38, 38)
        servoing = time.monotonic() - self.servo_time < 0.5 and self.servo_err is not None
        if not servoing:
            return 'tracked', (57, 255, 20)
        if self.servo_converged:
            return 'on target', (57, 255, 20)
        if self.servo_err < self.get_parameter('servo_near_error').value:
            return 'near', (250, 204, 21)
        return 'far', (220, 38, 38)

    def publish_status(self, f):
        state, color = self.servo_state(f)
        model = self.det_model.rsplit('/', 1)[-1] if self.det_model else self.det_name
        self.status_pub.publish(String(data=json.dumps({
            'prompt': self.prompt, 'model': model, 'tracker': self.tracker_name,
            'valid': bool(f.valid), 'source': f.source, 'score': round(float(f.score), 2),
            'latency_s': round(f.detector_latency, 2), 'age_s': round(f.detection_age, 2),
            'state': state, 'color': '#%02x%02x%02x' % color,
            'servo_error': None if self.servo_err is None or state == 'tracked'
            else round(self.servo_err, 4)})))

    def draw(self, img, f):
        """Camera image with the target: mask tinted by servo state, neon green box. No text:
        the GUI shows the numbers as text (/vs/track_status)."""
        vis = img.copy()
        if f.valid:
            state, color = self.servo_state(f)
            mask = self.vis_mask
            if mask is not None and mask.shape[:2] == vis.shape[:2]:
                m = mask.astype(bool)
                tint = np.empty_like(vis)
                tint[:] = color
                # Light fill so the object keeps its own colour; the solid contour carries the
                # state
                vis[m] = cv2.addWeighted(vis, 0.75, tint, 0.25, 0)[m]
                contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL,
                                               cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(vis, contours, -1, color, 4, cv2.LINE_AA)
            # Box a few pixels outside the mask, so it never hides the state colour of the contour
            pad = 6
            x0, y0, x1, y1 = map(int, f.bbox)
            cv2.rectangle(vis, (x0 - pad, y0 - pad), (x1 + pad, y1 + pad), (57, 255, 20), 2,
                          cv2.LINE_AA)
            cv2.circle(vis, (int(f.u), int(f.v)), 4, (57, 255, 20), -1, cv2.LINE_AA)
        return vis

    def destroy_node(self):
        self._stop.set()
        super().destroy_node()


def main():
    rclpy.init()
    node = PerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

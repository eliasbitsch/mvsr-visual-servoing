"""Evaluation runner (assignment sections 2.4 and 2.5): every target x start configuration.

Per target: set the prompt, move to the reference pose, capture the reference features (always
without disturbance). Then optionally apply a disturbance (occluder plate, light level). Per start
configuration: move there, save camera image + ground truth for the offline prompt comparison,
wait until the target is seen, servo until converged or timeout, stop. The ground truth is only
recorded for the metrics and the image set; the controller never sees it.

  ros2 run vs_evaluation run_eval --label dino_sam2
  ros2 run vs_evaluation run_eval --occlusion 0.4 --label occl40
  ros2 run vs_evaluation run_eval --light 0.3 --label dark
  ros2 run vs_evaluation run_eval --detector-period 5 --detector-delay 1.0 --label slow_fm
  (fm launched with tracker:=none)
  ros2 run vs_evaluation run_eval --feature-timeout 1.5 --label no_tracker
  ros2 run vs_evaluation run_eval --lose-target-after 3 --starts 1 --label lost
  ros2 run vs_evaluation run_eval --occlusion 1 --occlusion-after 3 --occlude-for 5 \\
      --label redetect

Output in /root/vs_data/eval/<time>_<label>/: summary.csv (one row per run), runs/<target>_S<n>.csv
(time series at 20 Hz), images/ (camera frames with ground truth), config.json.
"""
import argparse
import csv
import json
import math
import os
import re
import subprocess
import threading
import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, TwistStamped
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import GetParameters, SetParameters
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import Bool, Float64MultiArray, String
from std_srvs.srv import Trigger
from vs_evaluation import clutter, extra_objects
from vs_evaluation.error_metrics import error_reduced, symmetric_rot_err
from vs_interfaces.msg import ObjectFeatures
from vs_sim.motion import RobotMover

# Prompt and rotational symmetry seen from above: 'round' has no yaw, 'pi' is identical after
# 180 deg
TARGETS = {
    'red_can': ('red can', 'round'),
    'blue_box': ('blue box', 'pi'),
    'green_cup': ('green cup', 'round'),
    'yellow_ball': ('yellow ball', 'round'),
}

# --prompt-set hard: the same world, harder language. (target, prompt, level). 'description'
# names the target without its noun or colour; 'trap' combines a colour and a noun that both occur
# in the scene, but never together, so the right answer is to find nothing and not to move.
# Relations ("next to the cup") are left out: in this layout ball and can are almost equally
# close to the cup, so the right answer would not be unique.
# Height is left out too: the camera looks down, and perspective makes the cup near the image
# edge look taller than the can (smoke run 09.12.: DINO tiny, DINO base and Qwen 4 picked the cup).
# "the drinking vessel" (until 11.12.) was ambiguous rather than hard: in this world the cup is a
# closed cylinder without a handle, and a drinks can is a drinking vessel too; every model went to
# the red can. Replaced by a colour description like the can's; rows of the old prompt are
# reported as 'ambiguous' (RETIRED_PROMPTS), not as descriptions.
HARD_PROMPTS = [
    ('red_can', 'the object with the colour of a ripe tomato', 'description'),
    ('blue_box', 'the flat rectangular object', 'description'),
    ('green_cup', 'the object with the colour of fresh grass', 'description'),
    ('yellow_ball', 'the round object that can roll', 'description'),
    ('blue_box', 'blue can', 'trap'),
    ('red_can', 'red box', 'trap'),
    ('green_cup', 'green ball', 'trap'),
    ('yellow_ball', 'yellow cup', 'trap'),
]
# Prompts taken out of the hard set, with the level their old rows are reported under
RETIRED_PROMPTS = {'the drinking vessel': 'ambiguous'}
# Waiting for the model at the reference pose and at each start pose. The wait ends early as
# soon as the target is tracked, or once the model has answered NEG_ANSWERS times without a
# target; the long ceiling only matters for slow models (local VLM ~10 s per call plus loading).
# Before 10.12. this was a fixed 30 s / 40 s, and a slow model's timeout was counted as its answer.
DECIDE_TIMEOUT = 150.0
NEG_ANSWERS = 3
MAX_ERRORS = 3
# Timeout with at least this many boxes from the model: 'detected, track did not hold'
# (a real failure, valid row) instead of 'no answer'. Gemma on 10.12. answered 28-32 times
# with a box for the blue box, but the box was offset and the tracker never held it.
UNSTABLE_FOUND = 2
# Reference centroid farther than this from the image centre: the reference is on another
# object (11.12.: every model put "metal can" on the red can, 246 px off; correct ones <= 20 px)
REF_OFFSET_PX = 60
# Lab targets plus the objects added to the world later (vs_evaluation.extra_objects); the
# default target list stays the four lab targets
ALL_TARGETS = {**TARGETS, **extra_objects.EXTRA_TARGETS}
ALL_HARD_PROMPTS = HARD_PROMPTS + extra_objects.EXTRA_HARD_PROMPTS
# A run that converged this far from the reference pose servoed onto another object: the
# nearest neighbours in the scene stand 11 cm apart
WRONG_OBJECT_DIST = 0.05
# run_eval --occlude-for: how often the runner restarts servoing after a lost target
MAX_RESTARTS = 3
# A converged run counts as on another object only if the error is sideways. Occlusion biases
# the area feature, so the arm ends on the right object at the wrong height: local_4gb (11.12.)
# had 9-15 mm sideways and 56-62 mm in depth for those runs, 48-150 mm sideways for runs on
# another object
WRONG_OBJECT_LATERAL = 0.03

# The two lights of vs_world.sdf. light_config replaces the whole light, so every field is
# restated;
# without intensity Gazebo uses 0, which switches the light off.
LIGHTS = {
    # Full spec incl. pose as in worlds/vs_world.sdf: fields left out may be reset by Gazebo
    'sun': 'type: DIRECTIONAL, pose: {position: {z: 10}}, '
           'diffuse: {r: 0.85, g: 0.85, b: 0.85, a: 1}, '
           'specular: {r: 0.2, g: 0.2, b: 0.2, a: 1}, direction: {x: -0.3, y: 0.2, z: -0.9}, '
           'cast_shadows: true',
    'lab_light': 'type: POINT, pose: {position: {x: 0.6, y: -0.4, z: 1.6}}, '
                 'diffuse: {r: 0.4, g: 0.4, b: 0.4, a: 1}, '
                 'specular: {r: 0.1, g: 0.1, b: 0.1, a: 1}, range: 6, attenuation_constant: 0.6, '
                 'attenuation_linear: 0.05, attenuation_quadratic: 0.01',
}
OCCLUDER = 'vs_occluder'
# Just above the target top: a plate higher up (closer to the camera) covered far more than the
# nominal fraction from the shifted start poses through parallax
OCCLUDER_HEIGHT = 0.01
SAMPLE_RATE = 20.0

SERIES_FIELDS = ['t', 'ibvs_err_fresh', 'converged', 'feat_valid', 'feat_source',
                 'u', 'v', 'area', 'angle', 'e_x', 'e_y', 'e_area', 'e_angle',
                 'v_x', 'v_y', 'v_z', 'w_x', 'w_y', 'w_z',
                 'gt_ex', 'gt_ey', 'gt_ez', 'gt_rx', 'gt_ry', 'gt_rz', 'gt_et', 'gt_er',
                 'cam_x', 'cam_y', 'cam_z', 'cam_qx', 'cam_qy', 'cam_qz', 'cam_qw', 'sim_t']

SUMMARY_FIELDS = ['target', 'start', 'detector', 'tracker', 'detector_period', 'detector_delay',
                  'occlusion', 'occlusion_after', 'light', 'success', 'converged', 'conv_time_s',
                  'outcome',
                  'final_pos_err_m', 'final_rot_err_deg', 'final_rot_err_raw_deg',
                  'final_feature_err', 'detector_calls', 'lost_stop_time_s', 'drift_after_loss_m',
                  'conv_time_sim_s', 'real_time_factor', 'stop_reason', 'detector_model',
                  'prompt', 'level', 'valid', 'model_answers', 'features',
                  'final_lateral_err_m',
                  'occlude_for', 'lost_after_s', 'redetect_time_s', 'restarts', 'redetect_gate',
                  'area_step']


def converged_label(pos_err, lateral_err):
    """Outcome of a converged run from its final position error and the sideways part of it
    (ground-truth x/y, the camera looks down at the reference pose)."""
    if pos_err <= WRONG_OBJECT_DIST:
        return 'converged'
    if lateral_err is None or math.isnan(lateral_err) or lateral_err > WRONG_OBJECT_LATERAL:
        return 'wrong object'
    return 'converged, depth error'


def feature_shape(mode, symmetry):
    """Perception feature_shape for one target: --features circle applies the enclosing circle
    to targets that are round from above (the object class says so: can, cup, ball, bottle);
    everything else keeps the mask moments."""
    return 'circle' if mode == 'circle' and symmetry == 'round' else 'moments'


def stop_reason_label(status):
    """Outcome label from the controller's last halt reason (ibvs_node ~/status)."""
    s = status.lower()
    if any(k in s for k in ('collision', 'below', 'workspace')):
        return 'safety stop'
    if s.startswith('tf'):
        return 'tf error'
    if 'stale' in s:
        return 'features stale'
    if 'lost' in s:
        return 'target lost'
    return 'controller stopped'


def gz_service(service, reqtype, req, attempts=3, timeout_ms=5000):
    """Call a service of the running Gazebo world (GZ_IP / GZ_PARTITION come from the env)."""
    for _ in range(attempts):  # light_config occasionally times out on the first call
        res = subprocess.run(['gz', 'service', '-s', f'/world/vs_world/{service}',
                              '--reqtype', reqtype, '--reptype', 'gz.msgs.Boolean',
                              '--timeout', str(int(timeout_ms)), '--req', req],
                             capture_output=True, text=True)
        if 'data: true' in res.stdout:
            return
    raise RuntimeError(f'gz service {service} failed: {res.stdout or res.stderr}')


def set_light(factor):
    for name, spec in LIGHTS.items():
        gz_service('light_config', 'gz.msgs.Light', f'name: "{name}", {spec}, intensity: {factor}')


def spawn_occluder(target_cfg, fraction):
    """Grey plate above the target that covers `fraction` of its footprint from the +x side."""
    x, y, z, _ = target_cfg['pose']
    fx, fy = target_cfg['footprint']
    # Sized to the target: a large board also hid the neighbouring objects
    depth, width = 0.08, fy + 0.04
    cx = x + fx / 2 - fraction * fx + depth / 2
    if fraction >= 1.0:  # full cover (re-detection test): centred, 2 cm margin on every side
        depth, cx = fx + 0.04, x
    sdf = (f'<sdf version="1.9"><model name="{OCCLUDER}"><static>true</static><link name="l">'
           f'<visual name="v"><geometry><box><size>{depth} {width} 0.004</size></box></geometry>'
           f'<material><diffuse>0.35 0.35 0.38 1</diffuse><ambient>0.35 0.35 0.38 1</ambient>'
           f'</material></visual></link></model></sdf>')
    req = (f'sdf: {json.dumps(sdf)}, pose: {{position: {{x: {cx}, y: {y}, '
           f'z: {z + target_cfg["top"] + OCCLUDER_HEIGHT}}}}}')
    gz_service('create', 'gz.msgs.EntityFactory', req)


def remove_occluder():
    try:
        gz_service('remove', 'gz.msgs.Entity', f'name: "{OCCLUDER}", type: MODEL')
    except RuntimeError:
        pass  # not there


def restore(args):
    """Undo the disturbances of this run (only what was changed)."""
    if args.occlusion > 0:
        remove_occluder()
    if args.light != 1.0:
        set_light(1.0)


def move_model(name, x, y, z, yaw=0.0):
    gz_service('set_pose', 'gz.msgs.Pose',
               f'name: "{name}", position: {{x: {x}, y: {y}, z: {z}}}, '
               f'orientation: {{z: {math.sin(yaw / 2)}, w: {math.cos(yaw / 2)}}}')


def classify_answers(answers):
    """The model's answers for one prompt -> (verdict, counts).

    answers: (target found, error) per model call. verdict: 'no target' after NEG_ANSWERS
    answers without a target and none with one, 'errors' after MAX_ERRORS failed calls, else
    None (keep waiting). counts: "found/none/errors".
    """
    found = sum(1 for ok, err in answers if ok and not err)
    none = sum(1 for ok, err in answers if not ok and not err)
    errors = sum(1 for _, err in answers if err)
    verdict = None
    if errors >= MAX_ERRORS:
        verdict = 'errors'
    elif none >= NEG_ANSWERS and found == 0:
        verdict = 'no target'
    return verdict, f'{found}/{none}/{errors}'


def reference_offset(u, v, K=None):
    """Pixel distance of the reference centroid from the principal point.

    At the reference pose the camera looks straight down at the target, so the true target
    sits at the principal point. A large offset means the model picked another object for the
    reference; IBVS cannot notice that (it returns to the reference and converges).
    """
    cx, cy = (K[2], K[5]) if K else (320.0, 240.0)
    return math.hypot(u - cx, v - cy)


def timeout_decision(answers):
    """Decision when the wait ran out without a stable track.

    'unstable' if the model returned a box at least UNSTABLE_FOUND times (and the calls did
    not fail): the model did answer, the tracker just never held the target. That is a real
    failure of the perception, not a missing answer. Otherwise 'no answer'.
    """
    found = sum(1 for ok, err in answers if ok and not err)
    errors = sum(1 for _, err in answers if err)
    if found >= UNSTABLE_FOUND and errors < MAX_ERRORS:
        return 'unstable'
    return 'no answer'


class Recorder(Node):
    """Keeps the latest value of every topic; samples one row at 20 Hz while recording."""

    def __init__(self, name='vs_eval_recorder'):
        super().__init__(name)
        self.feat = self.gt = self.cam = self.twist = self.err = self.image = self.K = None
        self.feat_time = 0.0
        self.target_pose = None
        self.err_fresh = False
        self.err_time = 0.0
        self.converged = False
        self.clock_seen = 0.0
        self.sim_now = math.nan
        self.status = ''
        self.hold_time = 1.0  # read from the controller in main()
        self.rows = None
        self.t0 = 0.0
        self.detections = 0
        self.answers = []  # (monotonic time, prompt, target found, error) per model call
        # Every model call is kept in <out>/model_calls: the image the model got, its boxes and
        # raw answer, to show what a model saw when it chose the wrong object
        self.calls_dir = None
        self.call_images = {}  # trace id -> jpeg of the model input, until its trace arrives
        self.call_stems = {}  # trace id -> file stem of a saved trace, until its image arrives
        self.create_subscription(ObjectFeatures, '/vs/features', self.on_feat, 10)
        self.create_subscription(String, '/vs/detector_trace', self.on_trace, 20)
        latched = QoSProfile(depth=20, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(CompressedImage, '/vs/detector_input/compressed',
                                 self.on_trace_image, latched)
        self.create_subscription(Float64MultiArray, '/ground_truth/pose_error',
                                 lambda m: setattr(self, 'gt', list(m.data)), 10)
        self.create_subscription(PoseStamped, '/ground_truth/camera_pose',
                                 lambda m: setattr(self, 'cam', m.pose), 10)
        self.create_subscription(PoseStamped, '/ground_truth/target_pose',
                                 lambda m: setattr(self, 'target_pose', m.pose), 10)
        self.create_subscription(TwistStamped, '/ibvs_node/camera_twist',
                                 lambda m: setattr(self, 'twist', m.twist), 10)
        self.create_subscription(Bool, '/ibvs_node/converged',
                                 lambda m: setattr(self, 'converged', m.data), 10)
        self.create_subscription(Float64MultiArray, '/ibvs_node/error', self.on_error, 10)
        self.create_subscription(Image, '/camera/image_raw',
                                 lambda m: setattr(self, 'image', m), qos_profile_sensor_data)
        self.create_subscription(CameraInfo, '/camera/camera_info',
                                 lambda m: setattr(self, 'K', list(m.k)), qos_profile_sensor_data)
        self.create_subscription(Clock, '/clock', self.on_clock, qos_profile_sensor_data)
        self.create_subscription(String, '/ibvs_node/status',
                                 lambda m: setattr(self, 'status', m.data), 10)
        self.create_timer(1.0 / SAMPLE_RATE, self.sample)
        self.cli = {n: self.create_client(Trigger, f'/ibvs_node/{n}')
                    for n in ('start', 'stop', 'capture_reference')}
        self.set_cli = self.create_client(SetParameters, '/perception_node/set_parameters')
        self.ibvs_set_cli = self.create_client(SetParameters, '/ibvs_node/set_parameters')
        self.get_cli = self.create_client(GetParameters, '/perception_node/get_parameters')
        self.ibvs_get_cli = self.create_client(GetParameters, '/ibvs_node/get_parameters')

    def on_feat(self, m):
        self.feat, self.feat_time = m, time.monotonic()
        if m.source == 'detector':
            self.detections += 1

    def on_trace(self, m):
        try:
            t = json.loads(m.data)
        except ValueError:
            return
        self.answers.append((time.monotonic(), t.get('prompt', ''), t.get('chosen') is not None,
                             t.get('error', '')))
        if self.calls_dir:
            stem = os.path.join(self.calls_dir, f"{t.get('time', 0):.3f}_{t.get('id', 0)}")
            with open(stem + '.json', 'w') as fh:
                json.dump(t, fh, indent=1)
            self.call_stems[t.get('id')] = stem
            self.save_call_image(t.get('id'))

    def on_trace_image(self, m):
        # Image and trace come on two topics, in either order: whichever is second saves
        trace_id = m.header.frame_id.removeprefix('trace:')
        if trace_id.isdigit():
            self.call_images[int(trace_id)] = bytes(m.data)
            self.save_call_image(int(trace_id))

    def save_call_image(self, trace_id):
        if trace_id in self.call_images and trace_id in self.call_stems:
            with open(self.call_stems.pop(trace_id) + '.jpg', 'wb') as fh:
                fh.write(self.call_images.pop(trace_id))

    def on_clock(self, m):
        self.clock_seen = time.monotonic()
        self.sim_now = m.clock.sec + m.clock.nanosec * 1e-9

    def on_error(self, m):
        self.err, self.err_fresh, self.err_time = list(m.data), True, time.monotonic()
        # the controller is active again: an earlier halt reason no longer applies
        self.status = ''

    def sample(self):
        if self.rows is None:
            return
        nan = math.nan
        e = (self.err or []) + [nan] * (4 - len(self.err or []))
        f, g, c, w = self.feat, self.gt or [nan] * 8, self.cam, self.twist
        row = [time.monotonic() - self.t0, int(self.err_fresh), int(self.converged),
               int(bool(f and f.valid)), f.source if f else '',
               f.u if f else nan, f.v if f else nan, f.area if f else nan, f.angle if f else nan,
               *e[:4]]
        row += ([w.linear.x, w.linear.y, w.linear.z, w.angular.x, w.angular.y, w.angular.z]
                if w else [nan] * 6)
        row += g[:8]
        row += ([c.position.x, c.position.y, c.position.z, c.orientation.x, c.orientation.y,
                 c.orientation.z, c.orientation.w] if c else [nan] * 7)
        row.append(self.sim_now)
        self.rows.append(row)
        self.err_fresh = False

    def spin_for(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.02)

    def check_sim_clock(self):
        # A stalled /clock freezes the trajectory controller: goals are accepted, never executed.
        # Gazebo pauses for a moment now and then (once after a reference capture): wait for it
        # to run again before giving up, the campaign runner then restarts the sim
        self.spin_for(1.0)
        if time.monotonic() - self.clock_seen > 1.0:
            print('simulation clock stalled, waiting for it', flush=True)
            self.wait_sim_running(timeout=60.0, steady=1.0)

    def wait_sim_running(self, timeout, steady=3.0):
        """Wait until /clock has advanced for `steady` s without a gap; returns the wait in s."""
        t0 = time.monotonic()
        since = None
        while time.monotonic() - t0 < timeout:
            self.spin_for(0.5)
            if time.monotonic() - self.clock_seen < 0.5:
                since = since or time.monotonic()
                if time.monotonic() - since >= steady:
                    return time.monotonic() - t0
            else:
                since = None
        raise RuntimeError(f'simulation did not run again within {timeout:.0f} s')

    def request(self, cli, req, what, timeout=20.0, attempts=1):
        """Service call that fails loudly: a lost or late answer used to pass unnoticed (the
        parameter was then missing) or crash later on None. Retries only idempotent calls."""
        if not cli.wait_for_service(timeout_sec=60.0):  # perception may be respawning
            raise RuntimeError(f'{what}: service not available')
        for _ in range(attempts):
            fut = cli.call_async(req)
            rclpy.spin_until_future_complete(self, fut, timeout_sec=timeout)
            if fut.result() is not None:
                return fut.result()
            print(f'{what}: no answer within {timeout:.0f} s', flush=True)
        raise RuntimeError(f'{what}: no answer')

    def call(self, name, timeout=20.0):
        return self.request(self.cli[name], Trigger.Request(), f'/ibvs_node/{name}', timeout)

    def set_param(self, name, value, node='perception'):
        cli = {'perception': self.set_cli, 'ibvs': self.ibvs_set_cli}.get(node)
        if cli is None:  # any other node
            cli = self.create_client(SetParameters, f'/{node}/set_parameters')
        pv = (ParameterValue(type=ParameterType.PARAMETER_STRING, string_value=value)
              if isinstance(value, str) else
              ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=float(value)))
        req = SetParameters.Request(parameters=[Parameter(name=name, value=pv)])
        res = self.request(cli, req, f'{node} {name}', attempts=3)
        if not res.results or not res.results[0].successful:
            reason = res.results[0].reason if res.results else ''
            raise RuntimeError(f'{node} rejected {name}={value!r}: {reason}')

    def ibvs_param(self, name, default):
        res = self.request(self.ibvs_get_cli, GetParameters.Request(names=[name]),
                           f'ibvs {name}', attempts=3)
        return res.values[0].double_value if res.values and res.values[0].type == 3 else default

    def perception_params(self, names=('detector', 'tracker', 'detector_period',
                                       'detector_delay', 'detector_model')):
        res = self.request(self.get_cli, GetParameters.Request(names=names), 'perception params',
                           attempts=3)
        out = {}
        for n, v in zip(names, res.values):
            out[n] = v.string_value if v.type == ParameterType.PARAMETER_STRING else v.double_value
        return out

    def wait_target(self, prompt, timeout, hold=1.0, max_gap=2.0):
        """Wait until the target with this prompt has been seen for `hold` seconds.

        Detector or tracker, both count: with detect_on_loss the detector only runs while no
        track exists, so after a move the tracker may be the only source. Gaps up to `max_gap`
        are allowed: without a tracker, features are only valid on detector frames.
        """
        self.feat, first, last, n = None, None, None, 0
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)
            f, now = self.feat, time.monotonic()
            self.feat = None  # count every message once
            if f and f.valid and f.prompt == prompt:
                if last is None or now - last > max_gap:
                    first, n = now, 0
                last, n = now, n + 1
                if now - first >= hold and n >= 2:
                    return True
        return False

    def wait_decision(self, prompt, timeout=DECIDE_TIMEOUT, hold=1.0, max_gap=2.0, since=None):
        """Like wait_target, but also listens to what the model answered for this prompt.

        Returns (decision, answers): 'found' once the target was seen for `hold` seconds;
        'no target' once the model answered NEG_ANSWERS times without a target (and never with
        one); 'no answer' after `timeout` or MAX_ERRORS failed calls (e.g. HTTP 502). Only
        'no target' is the model's own answer; 'no answer' says nothing about the model.
        answers: "found/none/errors" counted over the model calls for this prompt.
        since: monotonic time the prompt was set; answers from then on count (the first one
        often arrives while the camera frame is being saved, before this wait starts).
        """
        start = time.monotonic()
        since = start if since is None else since
        self.feat, first, last, n = None, None, None, 0
        decision = 'no answer'
        while time.monotonic() - start < timeout:
            rclpy.spin_once(self, timeout_sec=0.05)
            f, now = self.feat, time.monotonic()
            self.feat = None
            if f and f.valid and f.prompt == prompt:
                if last is None or now - last > max_gap:
                    first, n = now, 0
                last, n = now, n + 1
                if now - first >= hold and n >= 2:
                    decision = 'found'
                    break
            verdict, _ = classify_answers(self._answers_since(since, prompt))
            if verdict == 'errors':
                break
            if verdict == 'no target':
                decision = 'no target'
                break
        answers = self._answers_since(since, prompt)
        if decision == 'no answer':
            decision = timeout_decision(answers)
        return decision, classify_answers(answers)[1]

    def _answers_since(self, start, prompt):
        return [(found, err) for t, p, found, err in self.answers if t >= start and p == prompt]

    def save_view(self, folder, name, target):
        """Camera frame plus ground truth for the offline prompt / detector comparison."""
        self.image = None
        self.spin_for(0.5)
        m = self.image
        if m is None or self.cam is None or self.target_pose is None:
            return
        img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)
        cv2.imwrite(os.path.join(folder, name + '.png'), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

        def pose(p):
            return [p.position.x, p.position.y, p.position.z,
                    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w]
        with open(os.path.join(folder, name + '.json'), 'w') as fh:
            json.dump({'target': target, 'K': self.K, 'camera_pose_world': pose(self.cam),
                       'target_pose_world': pose(self.target_pose)}, fh, indent=1)


def vanish_time(rows, lost_t):
    """When the target left the image: the first row after the move command without a valid
    feature. The command itself is no measure: the gz service starts a process and moves the
    model up to ~1.5 s later (the arm stood within 50 ms of the loss, yet every run measured
    from the command took over 1 s). Falls back to the command time."""
    i_valid = SERIES_FIELDS.index('feat_valid')
    return next((r[0] for r in rows if r[0] >= lost_t and r[i_valid] == 0), lost_t)


def stop_metrics(rows, lost_t):
    """Time until the camera stays within 1 mm of its final position, and total drift after
    loss."""
    after = [r for r in rows if r[0] >= lost_t and not math.isnan(r[27])]
    if len(after) < 2:
        return '', ''
    pos = np.array([r[27:30] for r in after])
    drift = float(np.linalg.norm(pos[-1] - pos[0]))
    moving = np.linalg.norm(pos - pos[-1], axis=1) > 0.001
    idx = int(np.max(np.nonzero(moving))) + 1 if moving.any() else 0
    return round(after[min(idx, len(after) - 1)][0] - lost_t, 2), round(drift, 5)


def run_one(rec, symmetry, args, target_cfg):
    """Servo from the current pose. Returns the summary values and the recorded rows."""
    rec.spin_for(0.3)  # drop converged messages still queued from the previous run
    # Per-run state: values left from the previous run gave wrong final errors and labels
    rec.err, rec.err_fresh, rec.status = None, False, ''
    rec.rows, rec.t0, rec.converged, rec.detections = [], time.monotonic(), False, 0
    rec.err_time = rec.t0
    sim0 = rec.sim_now
    rec.call('start')
    conv_time = conv_sim = lost_t = mover = occluder = None
    outcome = 'timeout'
    while time.monotonic() - rec.t0 < args.timeout:
        rclpy.spin_once(rec, timeout_sec=0.02)
        elapsed = time.monotonic() - rec.t0
        if (args.occlusion_after is not None and occluder is None
                and elapsed >= args.occlusion_after):
            occluder = threading.Thread(target=spawn_occluder,
                                        args=(target_cfg, args.occlusion), daemon=True)
            occluder.start()
        if args.lose_target_after is not None:
            # The gz service call takes seconds; in a thread the recorder keeps sampling
            if mover is None and elapsed >= args.lose_target_after:
                mover = threading.Thread(target=move_model,  # far out of view
                                         args=(target_cfg['model'], 3.0, 3.0, 0.0), daemon=True)
                mover.start()
                lost_t = elapsed  # move issued; the target vanishes up to ~1.5 s later
            if lost_t is not None and elapsed > lost_t + 5.0:
                break
            continue
        if rec.converged:
            # The controller reports convergence after holding the error below its threshold
            # for converged_hold_time; the convergence time is when that hold began
            conv_time, outcome = max(0.0, elapsed - rec.hold_time), 'converged'
            conv_sim = rec.sim_now - sim0 - rec.hold_time
            break
        # The controller decides about a lost target (lost_timeout, stale features); its error
        # stream stopping is the sign. A stricter check here ended runs of slow detectors at
        # every short tracker gap the controller rides out.
        if elapsed > 2.0 and time.monotonic() - rec.err_time > 2.0:
            outcome = stop_reason_label(rec.status)
            break
    rec.spin_for(0.5)  # a few rows in the final pose
    # Final pose before 'stop': switching back to the trajectory controller can move the arm
    # (it used to jump back to the start pose, see ibvs_node.hold_on_activation)
    g_final = rec.gt
    rec.call('stop')
    if occluder is not None:
        occluder.join()
        remove_occluder()  # the next start detects without it
    rows, rec.rows = rec.rows, None
    result = {'lost_stop_time_s': '', 'drift_after_loss_m': ''}
    if mover is not None:
        mover.join()
        lost_t = lost_t if lost_t is not None else elapsed
        x, y, z, yaw = target_cfg['pose']
        move_model(target_cfg['model'], x, y, z, yaw)
        stop_t, drift = stop_metrics(rows, vanish_time(rows, lost_t))
        result.update(outcome='lost test', converged=0, conv_time_s='', lost_stop_time_s=stop_t,
                      drift_after_loss_m=drift,
                      success=int(stop_t != '' and stop_t < 1.0 and drift < 0.005))
        return result, rows
    result.update(final_result(rec, rows, g_final, conv_time, conv_sim, outcome, sim0, symmetry,
                               args))
    return result, rows


def final_result(rec, rows, g_final, conv_time, conv_sim, outcome, sim0, symmetry, args):
    """Summary values of a servoing run from its last ground truth and time series."""
    g = g_final or [math.nan] * 8
    wall = time.monotonic() - rec.t0
    rtf = (rec.sim_now - sim0) / wall if wall > 0 and not math.isnan(sim0) else math.nan
    result = dict(conv_time_sim_s=round(conv_sim, 2) if conv_sim is not None else '',
                  real_time_factor=round(rtf, 3), stop_reason=rec.status)
    last = rows[-1] if rows else None
    feat_err = (math.sqrt(sum(x * x for x in last[9:13] if not math.isnan(x)))
                if last else math.nan)
    rot = math.degrees(symmetric_rot_err(g[3], g[4], g[5], symmetry))
    result.update(converged=int(conv_time is not None),
                  conv_time_s=round(conv_time, 2) if conv_time is not None else '',
                  outcome=outcome, final_pos_err_m=round(g[6], 5),
                  final_lateral_err_m=round(math.hypot(g[0], g[1]), 5),
                  final_rot_err_deg=round(rot, 3),
                  final_rot_err_raw_deg=round(math.degrees(g[7]), 3),
                  final_feature_err=round(feat_err, 5), detector_calls=rec.detections)
    # Success as in ViT-VS / DMLVS: converged and the error reduced by more than 90 %
    i_et, i_rx = SERIES_FIELDS.index('gt_et'), SERIES_FIELDS.index('gt_rx')
    first = next((r for r in rows if not math.isnan(r[i_et])), None)
    start = ((first[i_et], symmetric_rot_err(*first[i_rx:i_rx + 3], symmetry))
             if first else (math.nan, math.nan))
    result['success'] = int(conv_time is not None
                            and error_reduced(start, (g[6], math.radians(rot)), args.reduction))
    return result


def run_occlude_return(rec, symmetry, args, target_cfg):
    """Occlusion with re-detection: cover the target during the run, uncover it, finish.

    At --occlusion-after the plate goes over the target, --occlude-for seconds later it is
    removed. The controller ends a run when the track is lost (ibvs_node, by design: a later
    detection may be another object), so after the plate is gone the runner waits until
    perception has the target again (detect_on_loss re-detects it) and calls start once more,
    like an operator would. Measured: time from covering to the controller's stop, drift of the
    camera while covered, time from uncovering to valid features, and the usual final errors.
    A track that never breaks (the mask moved onto the plate) shows as lost_after_s empty.
    """
    rec.spin_for(0.3)
    rec.err, rec.err_fresh, rec.status = None, False, ''
    rec.rows, rec.t0, rec.converged, rec.detections = [], time.monotonic(), False, 0
    rec.err_time = rec.t0
    sim0 = rec.sim_now
    rec.call('start')
    t_cover = args.occlusion_after
    t_uncover = t_cover + args.occlude_for
    cover = uncover = None
    lost_t = redetect_t = restart_t = conv_time = conv_sim = None
    outcome, restarts = 'timeout', 0
    waiting, lost_since = False, 0.0  # controller ended the run for a lost target
    while time.monotonic() - rec.t0 < args.timeout + t_uncover:
        rclpy.spin_once(rec, timeout_sec=0.02)
        now = time.monotonic()
        elapsed = now - rec.t0
        if cover is None and elapsed >= t_cover:
            cover = threading.Thread(target=spawn_occluder, args=(target_cfg, args.occlusion),
                                     daemon=True)
            cover.start()
        if cover is not None and not waiting and 'lost' in rec.status:
            lost_t = elapsed if lost_t is None else lost_t
            waiting, lost_since = True, now
        if uncover is None and elapsed >= t_uncover:
            def lift():
                cover.join()  # the plate must exist before it can be removed
                remove_occluder()
            uncover = threading.Thread(target=lift, daemon=True)
            uncover.start()
            uncovered_at = now
        if rec.converged and not waiting and elapsed > t_uncover:
            start = restart_t if restart_t is not None else 0.0
            conv_time, outcome = max(0.0, elapsed - start - rec.hold_time), 'converged'
            conv_sim = None  # two servoing phases; the wall time after the restart counts
            break
        if waiting:
            # Restart once perception has a target again, found after the plate was lifted and
            # after this loss (seen 18.12.: a track on the plate itself broke when the plate
            # went, and the box was re-detected 2 s later), at most MAX_RESTARTS times
            f = rec.feat
            fresh_after = max(uncovered_at, lost_since) if uncover is not None else None
            if (fresh_after is not None and restarts < MAX_RESTARTS and f is not None
                    and f.valid and rec.feat_time > fresh_after + 0.5):
                if redetect_t is None:
                    redetect_t = elapsed - (uncovered_at - rec.t0)
                rec.status, rec.converged = '', False
                rec.call('start')
                restarts += 1
                restart_t, rec.err_time, waiting = elapsed, now, False
            continue
        # Controller halted for another reason: before the cover, or after a restart. 3 s
        # instead of run_one's 2 s: 'stale' turns into 'lost' after the controller's 2 s
        if elapsed > 2.0 and now - rec.err_time > 3.0 and (
                restart_t is not None or elapsed < t_cover):
            outcome = stop_reason_label(rec.status)
            break
    else:
        if waiting:
            outcome = 'not re-detected'
    rec.spin_for(0.5)
    g_final = rec.gt
    rec.call('stop')
    if uncover is not None:
        uncover.join()
    elif cover is not None:
        cover.join()
        remove_occluder()
    rows, rec.rows = rec.rows, None
    result = final_result(rec, rows, g_final, conv_time, conv_sim, outcome, sim0, symmetry, args)
    covered = [r for r in rows if t_cover <= r[0] <= t_uncover and not math.isnan(r[27])]
    drift = (float(np.linalg.norm(np.array(covered[-1][27:30]) - np.array(covered[0][27:30])))
             if len(covered) >= 2 else math.nan)
    result.update(occlude_for=args.occlude_for, restarts=restarts,
                  lost_after_s=round(lost_t - t_cover, 2) if lost_t is not None else '',
                  drift_after_loss_m=round(drift, 5),
                  redetect_time_s=round(redetect_t, 2) if redetect_t is not None else '')
    return result, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--targets', nargs='+', default=list(TARGETS), choices=list(ALL_TARGETS))
    ap.add_argument('--scene', choices=['lab', 'clutter'], default='lab',
                    help='clutter: add Gazebo Fuel distractors around the lab targets '
                         '(vs_evaluation.clutter, not part of the graded evaluation)')
    ap.add_argument('--clutter-hammer', action='store_true',
                    help='--scene clutter: also place the hammer (negative-prompt counter test)')
    ap.add_argument('--starts', nargs='+', type=int, default=list(range(1, 9)))
    ap.add_argument('--timeout', type=float, default=60.0, help='seconds per run')
    ap.add_argument('--reduction', type=float, default=0.9,
                    help='success: share of the start error the run has to remove (ViT-VS: 0.9)')
    ap.add_argument('--occlusion-after', type=float,
                    help='spawn the occluder this many seconds into each run instead of before it '
                         '(tests the tracker, not the detection under occlusion)')
    ap.add_argument('--occlusion', type=float, default=0.0,
                    help='fraction of the target footprint covered by a plate (nominal, 0-1; '
                         '1 = the whole target with a margin)')
    ap.add_argument('--redetect-gate', type=float,
                    help='perception redetect_gate_px: after a lost track accept only boxes '
                         'within this many px of where it was lost (0 = off)')
    ap.add_argument('--area-step', type=float,
                    help='perception sam2_max_area_step: track lost when the mask area jumps by '
                         'more than this factor between frames (0 = off)')
    ap.add_argument('--occlude-for', type=float,
                    help='with --occlusion-after: remove the plate after this many seconds, then '
                         'restart servoing once perception has re-detected the target '
                         '(occlusion + re-detection test)')
    ap.add_argument('--light', type=float, default=1.0, help='intensity factor for both lights')
    ap.add_argument('--detector-period', type=float, help='seconds between FM calls')
    ap.add_argument('--detector-delay', type=float,
                    help='extra seconds added to every FM call, emulates slower hardware')
    ap.add_argument('--feature-timeout', type=float,
                    help='max. feature age for the controller [s]; above the detector period '
                         'for runs without tracker, else the run ends at the first gap')
    ap.add_argument('--lose-target-after', type=float,
                    help='move the target out of view after this many seconds (safe stop test)')
    ap.add_argument('--gain', type=float,
                    help='IBVS gain lambda for this evaluation (gain study); restored afterwards')
    ap.add_argument('--ibvs-param', nargs='+', default=[], metavar='NAME=VALUE',
                    help='other numeric ibvs_node parameters for this evaluation, e.g. '
                         'latency_compensation=0.1; restored afterwards like --gain')
    ap.add_argument('--prompt-set', choices=['standard', 'hard'], default='standard',
                    help="'hard': descriptions and trap prompts (HARD_PROMPTS) instead of the "
                         "colour + noun prompt; the reference is still taken with the "
                         "standard one")
    ap.add_argument('--features', choices=['moments', 'circle'], default='moments',
                    help="'circle': centre and area of round targets from the smallest enclosing "
                         "circle of the mask instead of its moments (partial occlusion, EVAL_LOG "
                         "entry 2); targets with a defined yaw keep the moments")
    ap.add_argument('--label', default='run', help='name part of the output folder')
    ap.add_argument('--resume', help='output folder of an interrupted run: append, skip done runs')
    ap.add_argument('--out', default='/root/vs_data/eval')
    args = ap.parse_args()
    if args.occlude_for and (args.occlusion_after is None or args.occlusion <= 0
                             or args.lose_target_after is not None):
        ap.error('--occlude-for needs --occlusion and --occlusion-after, '
                 'and not --lose-target-after')

    out = args.resume or os.path.join(args.out, time.strftime('%Y%m%d_%H%M%S') + '_' + args.label)
    for sub in ('runs', 'images', 'model_calls'):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    summary_path = os.path.join(out, 'summary.csv')
    done = set()
    if os.path.exists(summary_path):
        with open(summary_path) as fh:
            reader = csv.DictReader(fh)
            old_rows = list(reader)
            # Inside the with: for an empty file (an attempt stopped before its first run)
            # DictReader reads the header only on this access, which failed on the closed file
            fieldnames = reader.fieldnames
        # Rows of an older run_eval have no prompt column: they used the standard prompt
        done = {(r['target'], int(r['start']), r.get('prompt') or ALL_TARGETS[r['target']][0])
                for r in old_rows}
        if fieldnames and fieldnames != SUMMARY_FIELDS:
            # Started with an older run_eval (fewer columns): rewrite under the current header,
            # the new columns stay empty for the old rows, instead of appending misaligned rows
            with open(summary_path, 'w', newline='') as fh:
                writer = csv.DictWriter(fh, SUMMARY_FIELDS, extrasaction='ignore')
                writer.writeheader()
                writer.writerows(old_rows)

    rclpy.init()
    mover = RobotMover()
    rec = Recorder()
    rec.calls_dir = os.path.join(out, 'model_calls')
    mover.ready()
    if args.scene == 'clutter':
        clutter.remove_all(gz_service)  # left over from an interrupted block
        print('spawning the clutter scene (Fuel download on the first start) ...', flush=True)
        clutter.spawn_all(gz_service, with_hammer=args.clutter_hammer)
        # Gazebo loads meshes and textures after the create call returns and the simulation
        # stands still meanwhile: the first move right after the spawn found no /joint_states
        # for 5 s, a fixed 5 s wait no /clock (18.12.)
        waited = rec.wait_sim_running(timeout=180.0)
        print(f'clutter scene loaded, simulation running again after {waited:.0f} s', flush=True)
    rec.hold_time = rec.ibvs_param('converged_hold_time', 1.0)

    shape = {'value': 'moments'}  # feature_shape of the current target

    # The campaign runner keeps the stack between blocks with the same launch config, so no
    # parameter set here may leak into the next block: remember the values and restore them
    perception_set = {name: value for name, value in [
        ('detector_period', args.detector_period), ('detector_delay', args.detector_delay),
        ('redetect_gate_px', args.redetect_gate), ('sam2_max_area_step', args.area_step)]
        if value is not None}
    perception_before = rec.perception_params(tuple(perception_set)) if perception_set else {}

    def configure_perception(prompt=None):
        # Re-applied before every run: a respawned perception node starts with its defaults.
        # The shape goes first: the prompt starts the detection whose features are published
        rec.set_param('feature_shape', shape['value'])
        if prompt is not None:
            rec.set_param('prompt', prompt)
        for name, value in perception_set.items():
            rec.set_param(name, value)

    configure_perception()
    overrides = dict(kv.split('=', 1) for kv in args.ibvs_param)
    overrides = {k: float(v) for k, v in overrides.items()}
    if args.gain is not None:
        overrides['gain'] = args.gain
    if args.feature_timeout is not None:
        overrides['feature_timeout'] = args.feature_timeout
    before = {}
    for name, value in overrides.items():
        before[name] = rec.ibvs_param(name, None)
        if before[name] is None:  # could not restore it afterwards
            raise RuntimeError(f'ibvs_node {name} not readable, refusing to change it')
    for name, value in overrides.items():
        rec.set_param(name, value, node='ibvs')
    params = rec.perception_params()
    with open(os.path.join(out, 'config.json'), 'w') as fh:
        json.dump({**vars(args), 'perception': params,
                   'ibvs_gain': rec.ibvs_param('gain', math.nan),
                   'ibvs_params': {n: rec.ibvs_param(n, math.nan) for n in overrides}},
                  fh, indent=2)
    fixed = {'detector': params['detector'], 'detector_model': params.get('detector_model', ''),
             'tracker': params['tracker'],
             'detector_period': params['detector_period'],
             'detector_delay': params['detector_delay'],
             'occlusion': args.occlusion, 'occlusion_after': args.occlusion_after,
             'occlude_for': args.occlude_for or '',
             'redetect_gate': args.redetect_gate if args.redetect_gate is not None else '',
             'area_step': args.area_step if args.area_step is not None else '',
             'light': args.light}

    try:
        with open(summary_path, 'a', newline='') as fh:
            summary = csv.DictWriter(fh, SUMMARY_FIELDS)
            if fh.tell() == 0:  # also after an attempt that crashed before its first run
                summary.writeheader()
            if args.prompt_set == 'hard':
                cases = [c for c in ALL_HARD_PROMPTS if c[0] in args.targets]
            else:
                cases = [(t, ALL_TARGETS[t][0], 'attribute') for t in args.targets]
            for target, run_prompt, level in cases:
                todo = [s for s in args.starts if (target, s, run_prompt) not in done]
                if not todo:
                    continue
                prompt, symmetry = ALL_TARGETS[target]
                # Reference and runs with the same features, else s* and s would not match
                shape['value'] = feature_shape(args.features, symmetry)
                fixed_t = {**fixed, 'features': shape['value']}
                # File names: the standard prompt keeps the old <target>_S<n>
                dashed = run_prompt.replace(' ', '-')
                tag = target if level == 'attribute' else f'{target}_{dashed}'
                target_cfg = mover.cfg['targets'][target]
                rec.call('stop')
                rec.check_sim_clock()
                mover.go_to(target, start=None)
                # Prompt only after the move: detecting in the old view picked another object
                # (green cup -> yellow ball) and the tracker kept it all the way.
                # The reference (desired features) always comes from the standard prompt: it
                # defines the goal pose, the harder prompt is only the test during the run
                prompt_set_at = time.monotonic()
                configure_perception(prompt)
                rec.save_view(os.path.join(out, 'images'), f'{target}_reference', target)
                decision, answers = rec.wait_decision(prompt, since=prompt_set_at)
                captured = rec.call('capture_reference') if decision == 'found' else None
                if captured is None or not captured.success:
                    # Standard prompt: the model failed on it, the rows count (valid). Harder
                    # prompt: it was never tried, the rows are kept (success 0) but marked
                    # invalid. No answer at all (server down) is never the model's fault.
                    why = {'no target': 'model: no target',
                           'unstable': 'track did not hold'}.get(decision, 'no answer')
                    valid = int(run_prompt == prompt and why != 'no answer')
                    print(f'{target}: no reference ({why}, answers {answers})', flush=True)
                    for start in todo:
                        summary.writerow({'target': target, 'start': start, **fixed_t,
                                          'success': 0, 'converged': 0,
                                          'outcome': f'no reference ({why})',
                                          'prompt': run_prompt, 'level': level, 'valid': valid,
                                          'model_answers': f'reference {answers}'})
                    fh.flush()
                    continue
                # Checked on the captured reference itself ("reference u=.. v=.." from
                # ibvs_node): waiting for the next feature skipped the check after a stack start
                uv = re.search(r'u=([-\d.]+) v=([-\d.]+)', captured.message)
                offset = reference_offset(float(uv[1]), float(uv[2]), rec.K) if uv else 0.0
                if uv is None:
                    print(f'{target}: reference not checked ({captured.message})', flush=True)
                if offset > REF_OFFSET_PX:
                    # Reference on another object. Tested prompt = standard prompt: the model
                    # failed (valid). Harder prompt: it was never tried (not valid)
                    same = run_prompt == prompt
                    print(f'{target}: reference {offset:.0f} px off centre, wrong object',
                          flush=True)
                    for start in todo:
                        summary.writerow({'target': target, 'start': start, **fixed_t,
                                          'success': 0, 'converged': 0,
                                          'outcome': 'wrong object (reference)' if same
                                          else 'no reference (wrong object)',
                                          'prompt': run_prompt, 'level': level,
                                          'valid': int(same),
                                          'model_answers': f'reference {answers}'})
                    fh.flush()
                    continue
                if args.occlusion > 0 and args.occlusion_after is None:
                    spawn_occluder(target_cfg, args.occlusion)
                if args.light != 1.0:
                    set_light(args.light)
                for start in todo:
                    rec.check_sim_clock()
                    mover.go_to(target, start=start)
                    prompt_set_at = time.monotonic()
                    configure_perception(run_prompt)
                    rec.save_view(os.path.join(out, 'images'), f'{tag}_S{start}', target)
                    row = {'target': target, 'start': start, **fixed_t, 'prompt': run_prompt,
                           'level': level, 'valid': 1}
                    decision, answers = rec.wait_decision(run_prompt, since=prompt_set_at)
                    row['model_answers'] = answers
                    if decision == 'no answer':
                        # Timeout or failed calls: not an answer of the model, so not counted
                        row.update(success=0, converged=0, outcome='no answer', valid=0)
                        rows = []
                    elif decision == 'no target':
                        # For a trap this is the right answer: nothing found, the arm stays
                        row.update(success=int(level == 'trap'), converged=0,
                                   outcome='correctly ignored' if level == 'trap'
                                   else 'not detected')
                        rows = []
                    elif decision == 'unstable':
                        # The model returned boxes, but the tracker never held the target: the
                        # model did answer, so the row counts as a failure
                        row.update(success=0, converged=0,
                                   outcome='false detection, track did not hold'
                                   if level == 'trap' else 'detected, track did not hold')
                        rows = []
                    else:
                        runner = run_occlude_return if args.occlude_for else run_one
                        result, rows = runner(rec, symmetry, args, target_cfg)
                        row.update(result)
                        if level == 'trap':
                            # Something was detected for an object that does not exist, and the
                            # arm servoed towards it: a failure wherever it ended up
                            row.update(success=0, outcome=f'false detection, {row["outcome"]}')
                        elif row.get('converged'):
                            row['outcome'] = converged_label(row['final_pos_err_m'],
                                                             row.get('final_lateral_err_m'))
                    summary.writerow(row)
                    fh.flush()
                    with open(os.path.join(out, 'runs', f'{tag}_S{start}.csv'), 'w',
                              newline='') as rf:
                        w = csv.writer(rf)
                        w.writerow(SERIES_FIELDS)
                        w.writerows(rows)
                    print(f'{tag} S{start}: {row.get("outcome")} success={row["success"]} '
                          f'pos={row.get("final_pos_err_m", "")} '
                          f'rot={row.get("final_rot_err_deg", "")} t={row.get("conv_time_s", "")} '
                          f'stop={row.get("lost_stop_time_s", "")}'
                          + (f' lost_after={row.get("lost_after_s", "")} '
                             f'redetect={row.get("redetect_time_s", "")} '
                             f'drift={row.get("drift_after_loss_m", "")}'
                             if args.occlude_for else ''), flush=True)
                restore(args)
    finally:
        # Parameters first: they are cheap, and a failing scene restore must not skip them
        rec.call('stop')
        for name, value in before.items():
            rec.set_param(name, value, node='ibvs')
        for name, value in perception_before.items():
            rec.set_param(name, value)
        if args.features != 'moments':
            rec.set_param('feature_shape', 'moments')
        restore(args)
        if args.scene == 'clutter':
            clutter.remove_all(gz_service)
    print(f'results in {out}', flush=True)
    rclpy.shutdown()


if __name__ == '__main__':
    main()

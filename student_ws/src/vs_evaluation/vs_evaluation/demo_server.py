"""Live-demo backend: one Demo instance that the Lichtblick panel and the notebook both drive.

Requests on /vs/demo_request (std_msgs/String, JSON):
  {"id": "...", "action": "run", "target": "blue_box", "prompt": "blue box", "trap": false}
  {"id": "...", "action": "run", "prompt": "the april tag"}  (own words: no target, the model
                                                              searches the overview)
  {"id": "...", "action": "model", "detector": "vlm", "model": "claude-opus-5-5"}
  {"id": "...", "action": "disturb", "target": "blue_box", "occlusion": 0.3, "light": 1.0}
  {"id": "...", "action": "overview"}  (camera above all objects)
Runs and model switches are done one at a time; a request that arrives while one is running is
dropped (a double click must not start a second run). Disturbances apply at once, also during a
run, so the light can be changed while the arm servos.
State on /vs/demo_status (latched JSON, repeated every 2 s for late subscribers): busy, last
request and its result, loaded model, disturbance, the targets with their prompts, and the
session's servo runs.

    ros2 run vs_evaluation demo_server
"""
import json
import math
import time
import traceback

import matplotlib

matplotlib.use('Agg')  # the live plots of Demo.servo are drawn off-screen here

import rclpy  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile  # noqa: E402
from std_msgs.msg import String  # noqa: E402

from vs_evaluation.demo import Demo  # noqa: E402
from vs_evaluation.run_eval import ALL_HARD_PROMPTS, ALL_TARGETS  # noqa: E402

REQUEST, STATUS = '/vs/demo_request', '/vs/demo_status'
REPEAT = 2.0  # s; a panel or notebook that joins later has the state within this time
LABELS = {'water_bottle': 'water bottle (transparent)'}


def target_prompts():
    """target -> label and its plain, description and trap prompt."""
    out = {t: {'label': LABELS.get(t, plain), 'plain': plain}
           for t, (plain, _) in ALL_TARGETS.items()}
    for t, prompt, level in ALL_HARD_PROMPTS:
        out[t][level] = prompt
    return out


def checked(target):
    if target not in ALL_TARGETS:
        raise ValueError(f'unknown target "{target}"')
    return target


def _plain(obj):
    """JSON-safe copy: numpy scalars as Python numbers, NaN (no ground truth) as null, because
    the browser's JSON.parse rejects NaN."""
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if hasattr(obj, 'item'):
        obj = obj.item()
    if isinstance(obj, float) and math.isnan(obj):
        return None
    return obj


def _json(obj):
    return json.dumps(_plain(obj), default=str)


class DemoServer:

    def __init__(self):
        self.demo = Demo('vs_demo_server')
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub = self.demo.create_publisher(String, STATUS, latched)
        self.pending = []
        self.busy = False
        self.demo.create_subscription(String, REQUEST, self.on_request, 10)
        self.state = {'busy': False, 'id': None, 'action': '', 'kind': 'ready',
                      'text': 'ready', 'targets': target_prompts()}
        self.publish()

    def publish(self, **changes):
        self.state.update(changes)
        self.state.update(busy=self.busy, model=self.demo.params.get('detector', ''),
                          disturbance=self.demo.disturbance, target=self.demo.target,
                          history=self.demo.history[-12:], time=time.time())
        self.pub.publish(String(data=_json(self.state)))
        self.sent = time.monotonic()

    def on_request(self, msg):
        try:
            req = json.loads(msg.data)
        except ValueError:
            return
        if req.get('action') == 'disturb':  # at once, also in the middle of a run
            self.state.update(disturb=req)
            self.answer(req, lambda: ('disturb', self.demo.disturb(
                checked(req.get('target')), float(req.get('occlusion', 0)),
                float(req.get('light', 1)))))
        elif not self.busy:
            self.pending = [req]

    def answer(self, req, work):
        try:
            kind, text = work()
        except Exception as exc:  # report to the GUI, keep serving
            traceback.print_exc()
            kind, text = 'error', f'{type(exc).__name__}: {exc}'
        self.publish(id=req.get('id'), action=req.get('action', ''), kind=kind, text=text)
        return kind, text

    def handle(self, req):
        action = req.get('action')
        if action == 'run' and not req.get('target'):  # own words: the model picks the object
            return self.demo.run_free(req['prompt'])
        if action == 'run':
            return self.demo.run(checked(req.get('target')), req['prompt'],
                                 trap=bool(req.get('trap')))
        if action == 'model':
            name, model = req['detector'], req.get('model', '')
            ok = self.demo.select_model(name, model)
            return ('model', f'{model or name} ready') if ok else (
                'error', f'{model or name} could not be loaded; choose another model')
        if action == 'overview':
            return self.demo.overview()
        raise ValueError(f'unknown action "{action}"')

    def spin(self):
        while rclpy.ok():
            self.demo.spin_for(0.1)
            if not self.pending:
                if time.monotonic() - self.sent > REPEAT:
                    self.publish()
                continue
            req = self.pending.pop()
            self.busy = True
            self.publish(id=req.get('id'), action=req.get('action', ''), kind='working',
                         text=f'{req.get("action")} ...')
            try:
                self.answer(req, lambda: self.handle(req))
            finally:
                self.busy = False
                self.pending.clear()
                self.publish()


class DemoClient:
    """Sends requests to the demo server from another node (the notebook) and waits for them."""

    def __init__(self, node):
        self.node, self.status = node, {}
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub = node.create_publisher(String, REQUEST, 10)
        node.create_subscription(String, STATUS, self._on_status, latched)

    def _on_status(self, msg):
        self.status = json.loads(msg.data)

    def poll(self, seconds=0.1):
        rclpy.spin_once(self.node, timeout_sec=seconds)
        return self.status

    def request(self, action, timeout=600.0, **fields):
        """Returns (kind, text) of the answer; ('error', ...) if the server does not answer."""
        rid = f'nb-{time.time_ns()}'
        self.pub.publish(String(data=_json({'id': rid, 'action': action, **fields})))
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            s = self.poll()
            if s.get('id') == rid and s.get('kind') != 'working' and not (
                    s.get('busy') and action != 'disturb'):
                return s['kind'], s['text']
        return 'error', 'the demo server did not answer (is vs-demo running?)'


def main():
    rclpy.init()
    server = DemoServer()
    print('demo server ready', flush=True)
    server.spin()


if __name__ == '__main__':
    main()

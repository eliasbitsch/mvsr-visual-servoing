"""Extended scene: objects added to the lab world at runtime (the world file stays as given).

Added after the intermediate presentation (10.12.2026), where new objects were allowed after all:
- water_bottle: transparent PET bottle with a white cap. From above the camera mostly sees the
  cap and the table through the body: a hard case for colour- and edge-based detection.
- metal_can: a shiny tin can, the same size as the red can: tests whether "can" is matched by
  shape or by the red colour, and what a specular surface does to the features.

Ground truth: the lab's ground_truth node only knows the lab targets and is baked into the sim
image. `ExtendedGroundTruth` starts the same executable a second time with the extended targets
file and mutes the lab instance (its active_target is set to a name it does not know, which makes
its timer return early), so exactly one node publishes /ground_truth/*.
"""
import json
import math
import os
import signal
import subprocess

import yaml

TARGETS_FILE = os.environ.get(
    'VS_TARGETS_EXTENDED', '/ws/student/src/vs_evaluation/config/targets_extended.yaml')
MUTED = '__extended_scene__'
NODE_ARG = '__node:=ground_truth_extended'

# (target, prompt, symmetry seen from above)
EXTRA_TARGETS = {
    'water_bottle': ('water bottle', 'round'),
    'metal_can': ('metal can', 'round'),
}
# Same levels as run_eval.HARD_PROMPTS: description without noun or colour; trap = colour and
# noun that both occur in the extended scene, but never together
EXTRA_HARD_PROMPTS = [
    ('water_bottle', 'the transparent object', 'description'),
    ('metal_can', 'the shiny metallic object', 'description'),
    ('water_bottle', 'red bottle', 'trap'),
    ('metal_can', 'metal box', 'trap'),
]


def _bottle_sdf(name):
    # Body, shoulder, neck, cap (cylinders, bottom at z = 0). Transparency needs a diffuse alpha
    # below 1 as well as <transparency> for ogre2.
    clear = ('<material><ambient>0.75 0.85 0.95 0.25</ambient><diffuse>0.75 0.85 0.95 0.25'
             '</diffuse><specular>0.9 0.9 0.9 1</specular></material><transparency>0.75'
             '</transparency>')
    cap = ('<material><ambient>0.95 0.95 0.95 1</ambient><diffuse>0.95 0.95 0.95 1</diffuse>'
           '</material>')
    parts = [('body', 0.033, 0.17, 0.085, clear), ('shoulder', 0.024, 0.02, 0.18, clear),
             ('neck', 0.014, 0.025, 0.2025, clear), ('cap', 0.0155, 0.015, 0.2225, cap)]
    visuals = ''.join(
        f'<visual name="{n}"><pose>0 0 {z} 0 0 0</pose><geometry><cylinder><radius>{r}</radius>'
        f'<length>{h}</length></cylinder></geometry>{mat}</visual>' for n, r, h, z, mat in parts)
    return (f'<sdf version="1.9"><model name="{name}"><static>true</static><link name="link">'
            f'<collision name="c"><pose>0 0 0.115 0 0 0</pose><geometry><cylinder><radius>0.033'
            f'</radius><length>0.23</length></cylinder></geometry></collision>{visuals}'
            f'</link></model></sdf>')


def _metal_can_sdf(name):
    return (f'<sdf version="1.9"><model name="{name}"><static>true</static><link name="link">'
            f'<collision name="c"><pose>0 0 0.06 0 0 0</pose><geometry><cylinder><radius>0.033'
            f'</radius><length>0.12</length></cylinder></geometry></collision>'
            f'<visual name="v"><pose>0 0 0.06 0 0 0</pose><geometry><cylinder><radius>0.033'
            f'</radius><length>0.12</length></cylinder></geometry><material>'
            f'<ambient>0.55 0.56 0.58 1</ambient><diffuse>0.72 0.73 0.76 1</diffuse>'
            f'<specular>1 1 1 1</specular><pbr><metal><metalness>0.9</metalness>'
            f'<roughness>0.2</roughness></metal></pbr></material></visual>'
            f'</link></model></sdf>')


SDF = {'water_bottle': _bottle_sdf, 'metal_can': _metal_can_sdf}


def load_targets():
    with open(TARGETS_FILE, encoding='utf-8') as fh:
        return yaml.safe_load(fh)


def spawn_all(gz_service):
    """Creates every extra object at its pose from the extended targets file."""
    cfg = load_targets()['targets']
    for name, make in SDF.items():
        x, y, z, yaw = cfg[name]['pose']
        req = (f'sdf: {json.dumps(make(name))}, pose: {{position: {{x: {x}, y: {y}, z: {z}}}, '
               f'orientation: {{z: {math.sin(yaw / 2)}, w: {math.cos(yaw / 2)}}}}}')
        gz_service('create', 'gz.msgs.EntityFactory', req)


def remove_all(gz_service):
    for name in SDF:
        try:
            gz_service('remove', 'gz.msgs.Entity', f'name: "{name}", type: MODEL')
        except RuntimeError:
            pass  # not there


def kill_leftovers():
    """Stop every ground_truth_extended instance in this container."""
    try:
        subprocess.run(['pkill', '-f', NODE_ARG], check=False)
    except FileNotFoundError:  # no procps: fall back to /proc
        for pid in filter(str.isdigit, os.listdir('/proc')):
            try:
                with open(f'/proc/{pid}/cmdline', 'rb') as f:
                    if NODE_ARG.encode() in f.read() and int(pid) != os.getpid():
                        os.kill(int(pid), signal.SIGTERM)
            except (OSError, ProcessLookupError):
                pass


class ExtendedGroundTruth:
    """Second ground_truth instance with the extended targets; mutes the lab instance."""

    def __init__(self, set_param):
        self.set_param = set_param  # set_param(name, value, node) of the evaluation recorder
        self.proc = None

    def start(self, active='red_can'):
        # A run that crashed leaves its instance behind when only the sim is restarted (the
        # perception container stays). On 11.12. such a leftover kept publishing the old pose
        # next to the new instance, and the recorded ground truth jumped between the two
        kill_leftovers()
        self.proc = subprocess.Popen(
            ['ros2', 'run', 'vs_sim', 'ground_truth', '--ros-args',
             '-r', NODE_ARG, '-p', 'use_sim_time:=true',
             '-p', f'targets_file:={TARGETS_FILE}', '-p', f'active_target:={active}'],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        self.mute_lab()

    def mute_lab(self):
        """Called after every move: RobotMover.go_to re-activates the lab node for lab targets."""
        self.set_param('active_target', MUTED, node='ground_truth')

    def stop(self):
        if self.proc and self.proc.poll() is None:
            # The whole group: `ros2 run` starts the node as a child process
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
        kill_leftovers()
        # Hand the topics back to the lab node
        self.set_param('active_target', 'red_can', node='ground_truth')

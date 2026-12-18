#!/usr/bin/env python3
"""Bring the lab's ros2_control controllers into the state the stack needs, also after a
spawner of vs_sim.launch.py gave up.

On a cold or overloaded start the controller manager answers slowly; the lab's spawners use
10 s service calls (3 attempts), a 5 s switch timeout and a 20 s file lock, and one of them can
die while the others succeed (provoked with scripts/test_spawner_recovery.sh). Restarting the
whole simulation was the old workaround. This script instead talks to the controller manager
directly, with long timeouts. It only acts once no spawner process is left (run it inside the
sim container, so it sees them) and a controller has stayed in a wrong state for `--settle`
seconds; spawners still at work are left alone. The lab's launch file stays unchanged.

Needs only rclpy and controller_manager_msgs, so it runs in the sim image without a build:
  python3 /ws/student/src/vs_bringup/scripts/ensure_controllers.py [--timeout 300]
Exit code 0 when every controller is in its wanted state, 1 otherwise. --check only reports.
"""
import argparse
import os
import sys
import time

# What the stack needs: joint states, the trajectory controller for go_to_start / reference
# moves, and the velocity controller loaded but inactive (ibvs_node switches to it on start)
WANTED = {
    'joint_state_broadcaster': 'active',
    'scaled_joint_trajectory_controller': 'active',
    'forward_velocity_controller': 'inactive',
}


def next_action(state, wanted):
    """The single lifecycle step that moves a controller from `state` towards `wanted`.

    state is the controller manager's state string, or None if the controller is not loaded.
    Returns 'load', 'configure', 'activate', 'deactivate' or None (nothing to do / cannot help).
    """
    if state == wanted:
        return None
    if state is None:
        return 'load'
    if state == 'unconfigured':
        return 'configure'
    if state == 'inactive' and wanted == 'active':
        return 'activate'
    if state == 'active' and wanted == 'inactive':
        return 'deactivate'
    return None  # 'finalized' or an unknown state: needs a restart, not this script


def spawners_running(proc='/proc'):
    """Number of controller_manager spawner processes visible here (same container as the sim).

    A controller is only touched once the lab's spawners have ended: loading one while its
    spawner is still queued for the spawner lock made that spawner fail ("Failed loading
    controller", seen 18.12. on a normal start with a time-based guard only)."""
    n = 0
    try:
        pids = [p for p in os.listdir(proc) if p.isdigit()]
    except OSError:
        return 0
    for pid in pids:
        try:
            with open(os.path.join(proc, pid, 'cmdline'), 'rb') as fh:
                cmd = fh.read().split(b'\0')
        except OSError:
            continue
        if any(part.endswith(b'controller_manager/spawner') for part in cmd[:2]):
            n += 1
    return n


def plan(states, wanted, since, now, settle):
    """[(controller, action)] for every controller that stayed wrong for at least `settle` s.

    states: {name: state} from list_controllers; since: {name: time its current state was first
    seen}. Kept free of ROS so it can be unit tested.
    """
    actions = []
    for name, want in wanted.items():
        act = next_action(states.get(name), want)
        if act and now - since.get(name, now) >= settle:
            actions.append((name, act))
    return actions


class ControllerManagerClient:
    def __init__(self, cm, call_timeout):
        import rclpy
        from controller_manager_msgs import srv
        self.rclpy, self.srv = rclpy, srv
        rclpy.init()
        self.node = rclpy.create_node('ensure_controllers')
        self.cm, self.call_timeout = cm.rstrip('/'), call_timeout
        self.clients = {}

    def call(self, name, srv_type, request):
        cli = self.clients.get(name)
        if cli is None:
            cli = self.clients[name] = self.node.create_client(srv_type, f'{self.cm}/{name}')
        if not cli.wait_for_service(timeout_sec=self.call_timeout):
            raise TimeoutError(f'{self.cm}/{name} not available')
        future = cli.call_async(request)
        self.rclpy.spin_until_future_complete(self.node, future, timeout_sec=self.call_timeout)
        if future.result() is None:
            future.cancel()
            raise TimeoutError(f'{self.cm}/{name}: no answer in {self.call_timeout} s')
        return future.result()

    def states(self):
        res = self.call('list_controllers', self.srv.ListControllers,
                        self.srv.ListControllers.Request())
        return {c.name: c.state for c in res.controller}

    def apply(self, name, action):
        s = self.srv
        if action == 'load':
            return self.call('load_controller', s.LoadController,
                             s.LoadController.Request(name=name)).ok
        if action == 'configure':
            return self.call('configure_controller', s.ConfigureController,
                             s.ConfigureController.Request(name=name)).ok
        req = s.SwitchController.Request()
        if action == 'activate':
            req.activate_controllers = [name]
        else:
            req.deactivate_controllers = [name]
        req.strictness = s.SwitchController.Request.STRICT
        req.timeout.sec = int(self.call_timeout)
        return self.call('switch_controller', s.SwitchController, req).ok

    def close(self):
        self.node.destroy_node()
        self.rclpy.try_shutdown()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--controller-manager', default='/controller_manager')
    ap.add_argument('--timeout', type=float, default=300.0, help='give up after this many s')
    ap.add_argument('--call-timeout', type=float, default=30.0, help='per service call [s]')
    ap.add_argument('--settle', type=float, default=10.0,
                    help='a wrong state must last this long before it is repaired [s]')
    ap.add_argument('--check', action='store_true', help='only report, change nothing')
    args = ap.parse_args(argv)

    cm = ControllerManagerClient(args.controller_manager, args.call_timeout)
    deadline = time.monotonic() + args.timeout
    since, last, repaired = {}, {}, []
    try:
        while True:
            now = time.monotonic()
            try:
                states = cm.states()
            except TimeoutError as exc:
                states = None
                print(f'waiting: {exc}', flush=True)
            if states is not None:
                for name in WANTED:
                    if states.get(name) != last.get(name, '?'):
                        since[name], last[name] = now, states.get(name)
                if all(states.get(n) == w for n, w in WANTED.items()):
                    summary = ', '.join(f'{n}={states[n]}' for n in WANTED)
                    print(f'controllers ok ({summary})'
                          + (f'; repaired: {", ".join(repaired)}' if repaired else ''), flush=True)
                    return 0
                if args.check:
                    print('not ok: ' + ', '.join(f'{n}={states.get(n)}' for n in WANTED))
                    return 1
                busy = spawners_running()
                todo = [] if busy else plan(states, WANTED, since, now, args.settle)
                for name, action in todo:
                    try:
                        ok = cm.apply(name, action)
                    except TimeoutError as exc:
                        ok = False
                        print(f'{action} {name}: {exc}', flush=True)
                    print(f'{action} {name}: {"ok" if ok else "failed"}', flush=True)
                    if ok:
                        repaired.append(f'{action} {name}')
            if time.monotonic() > deadline:
                print('giving up: ' + ', '.join(f'{n}={last.get(n)}' for n in WANTED), flush=True)
                return 1
            time.sleep(1.0)
    finally:
        cm.close()


if __name__ == '__main__':
    sys.exit(main())

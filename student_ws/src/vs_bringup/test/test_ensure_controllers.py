"""Decision logic of scripts/ensure_controllers.py (no ROS needed)."""
import importlib.util
import pathlib

_path = pathlib.Path(__file__).resolve().parents[1] / 'scripts' / 'ensure_controllers.py'
_spec = importlib.util.spec_from_file_location('ensure_controllers', _path)
ec = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ec)


def test_next_action_walks_the_lifecycle():
    assert ec.next_action(None, 'active') == 'load'
    assert ec.next_action('unconfigured', 'active') == 'configure'
    assert ec.next_action('inactive', 'active') == 'activate'
    assert ec.next_action('active', 'active') is None
    assert ec.next_action('unconfigured', 'inactive') == 'configure'
    assert ec.next_action('inactive', 'inactive') is None
    assert ec.next_action('active', 'inactive') == 'deactivate'
    assert ec.next_action('finalized', 'active') is None


def test_plan_leaves_fresh_states_to_the_spawners():
    wanted = {'a': 'active', 'b': 'inactive'}
    states = {'b': 'unconfigured'}
    since = {'a': 0.0, 'b': 9.0}
    assert ec.plan(states, wanted, since, now=10.0, settle=5.0) == [('a', 'load')]
    assert ec.plan(states, wanted, since, now=14.0, settle=5.0) == [('a', 'load'),
                                                                    ('b', 'configure')]


def test_plan_empty_when_all_wanted():
    states = dict(ec.WANTED)
    assert ec.plan(states, ec.WANTED, {}, now=100.0, settle=0.0) == []


def test_spawners_running_reads_cmdlines(tmp_path):
    def proc(pid, *argv):
        d = tmp_path / str(pid)
        d.mkdir()
        (d / 'cmdline').write_bytes(b'\0'.join(a.encode() for a in argv) + b'\0')
    proc(10, '/usr/bin/python3', '/opt/ros/jazzy/lib/controller_manager/spawner',
         'joint_state_broadcaster', '-c', '/controller_manager')
    proc(11, '/usr/bin/python3', '/ws/student/src/vs_bringup/scripts/ensure_controllers.py')
    proc(12, 'gz', 'sim', '-r', 'vs_world.sdf')
    (tmp_path / 'self').mkdir()
    assert ec.spawners_running(str(tmp_path)) == 1
    assert ec.spawners_running(str(tmp_path / 'missing')) == 0


def test_wanted_matches_the_lab_launch():
    # vs_sim.launch.py spawns these three; forward_velocity_controller with --inactive
    assert ec.WANTED == {'joint_state_broadcaster': 'active',
                         'scaled_joint_trajectory_controller': 'active',
                         'forward_velocity_controller': 'inactive'}

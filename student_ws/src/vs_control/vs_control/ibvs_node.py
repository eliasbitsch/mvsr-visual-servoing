"""Closed-loop IBVS: image features -> camera twist -> hand-eye -> joint velocities.

Safety: the arm stops (zero joint velocities) whenever features are missing, invalid or older
than feature_timeout, and whenever SafetyMonitor predicts self-collision or leaving the
workspace. The ground-truth topics /ground_truth/* are never used here.
"""
import signal

import numpy as np
import pinocchio as pin
import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from controller_manager_msgs.srv import SwitchController
from geometry_msgs.msg import TwistStamped
from rclpy.action import ActionClient
from trajectory_msgs.msg import JointTrajectoryPoint
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue, SetParametersResult
from rcl_interfaces.srv import SetParameters
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, JointState
from std_msgs.msg import Bool, Float64MultiArray, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener
from vs_interfaces.msg import ObjectFeatures

from vs_control import ibvs
from vs_control.kinematics import (adjoint, clamp_norm, damped_pinv_solve,
                                   limit_joint_velocities, transform_to_rp)
from vs_control.safety import SafetyMonitor

PARAMS = {
    'camera_info_topic': '/camera/camera_info',
    'base_frame': 'base_link', 'ee_frame': 'tool0', 'camera_frame': 'camera_optical_frame',
    'arm_joints': ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
                   'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint'],
    'command_topic': '/forward_velocity_controller/commands',
    'velocity_controller': 'forward_velocity_controller',
    'position_controller': 'scaled_joint_trajectory_controller',
    'rate': 50.0, 'gain': 0.6,
    'desired_u': -1.0, 'desired_v': -1.0, 'desired_area': 9000.0, 'desired_angle': 0.0,
    'desired_depth': 0.30, 'control_yaw': True,
    'align_optical_axis_down': True, 'align_gain': 1.0,
    'max_linear_speed': 0.10, 'max_angular_speed': 0.5, 'joint_speed_scale': 0.5,
    'joint_limit_margin': 0.1, 'dls_damping': 0.05, 'feature_timeout': 0.5, 'lost_timeout': 2.0,
    'converged_threshold': 0.01, 'converged_hold_time': 1.0, 'auto_start': False,
    # Dead time between the camera image and the joint command [s], 0 = off. With it the
    # features are predicted that far ahead with the last commanded twist (ibvs.predict_features);
    # the age of the features since they arrived here is added on top
    'latency_compensation': 0.0,
    # Safety guard (see safety.py)
    'collision_margin': 0.01, 'safety_lookahead': 0.2, 'min_height': 0.03,
    'height_frames': ['tool0', 'camera_link'],
    # tool0 position limits in base_link: x_min, y_min, z_min, x_max, y_max, z_max
    'workspace': [0.1, -0.8, 0.0, 0.9, 0.8, 1.2],
    # Jog (remote control panel in Lichtblick): tool0 linear velocity in base_link on /vs/jog,
    # sent while a button is held; the arm stops when no message came for jog_timeout
    'jog_timeout': 0.3,
    # Home: the lab's initial joint configuration (vs_sim/urdf/ur_vs.urdf.xacro)
    'home_joints': [-0.301, -1.629, 2.069, -2.011, -1.571, -0.301],
}
JOG_RELEASE_S = 1.0  # after this long without a jog message the trajectory controller holds again


class IbvsNode(Node):

    def __init__(self):
        super().__init__('ibvs_node')
        for name, default in PARAMS.items():
            self.declare_parameter(name, default)
        self.p = {name: self.get_parameter(name).value for name in PARAMS}
        self.add_on_set_parameters_callback(self.on_params)

        self.K = None
        self.features = None
        self.features_time = None
        self.q = None
        self.model = None
        self.safety = None
        self.active = False
        self.converged_since = None
        # Yaw is only servoed if the reference view had a defined principal axis too
        self.desired_angle_valid = False
        self.last_joint_stamp = 0.0
        self.last_twist = np.zeros(6)  # last commanded camera twist, for the latency compensation
        self.jogging = False
        self.jog = np.zeros(3)
        self.jog_time = None

        self.tf = Buffer()
        TransformListener(self.tf, self)

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, '/robot_description', self.on_description, latched)
        self.create_subscription(CameraInfo, self.p['camera_info_topic'], self.on_info,
                                 qos_profile_sensor_data)
        self.create_subscription(JointState, '/joint_states', self.on_joints, 10)
        self.create_subscription(ObjectFeatures, '/vs/features', self.on_features, 10)
        self.create_subscription(TwistStamped, '/vs/jog', self.on_jog, 10)

        self.cmd_pub = self.create_publisher(Float64MultiArray, self.p['command_topic'], 10)
        self.twist_pub = self.create_publisher(TwistStamped, '~/camera_twist', 10)
        self.error_pub = self.create_publisher(Float64MultiArray, '~/error', 10)
        self.converged_pub = self.create_publisher(Bool, '~/converged', 10)
        # Why the arm holds (safety, TF, stale or lost features): the evaluation records it
        self.status_pub = self.create_publisher(String, '~/status', 10)

        self.switch = self.create_client(SwitchController, '/controller_manager/switch_controller')
        self.position_params = self.create_client(
            SetParameters, f"/{self.p['position_controller']}/set_parameters")
        self.create_service(Trigger, '~/start', self.srv_start)
        self.create_service(Trigger, '~/stop', self.srv_stop)
        self.create_service(Trigger, '~/capture_reference', self.srv_capture)
        self.create_service(Trigger, '~/home', self.srv_home)
        self.trajectory = ActionClient(self, FollowJointTrajectory,
                                       f"/{self.p['position_controller']}/follow_joint_trajectory")

        self.create_timer(1.0 / self.p['rate'], self.step)

    # --- inputs -------------------------------------------------------------------------------

    def on_params(self, changes):
        for c in changes:
            if c.name in self.p:
                self.p[c.name] = c.value
        return SetParametersResult(successful=True)

    def on_description(self, msg):
        full = pin.buildModelFromXML(msg.data)
        keep = set(self.p['arm_joints'])
        lock = [full.getJointId(n) for n in full.names[1:] if n not in keep]
        self.model = pin.buildReducedModel(full, lock, pin.neutral(full))
        self.data = self.model.createData()
        self.ee_id = self.model.getFrameId(self.p['ee_frame'])
        p = self.p
        self.safety = SafetyMonitor(msg.data, p['arm_joints'], margin=p['collision_margin'],
                                    lookahead=p['safety_lookahead'], min_height=p['min_height'],
                                    height_frames=p['height_frames'],
                                    workspace_frame=p['ee_frame'], workspace=p['workspace'])
        self.get_logger().info(f'kinematic model ready, {self.model.nq} joints, '
                               f'{len(self.safety.geom.collisionPairs)} collision pairs checked')

    def on_info(self, msg):
        self.K = (msg.k[0], msg.k[4], msg.k[2], msg.k[5])

    def on_joints(self, msg):
        # The node runs on wall time, so the TF buffer does not notice a simulation restart; its
        # old transforms keep larger stamps and "latest" would return poses of the previous run.
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if stamp < self.last_joint_stamp - 1.0:
            self.tf.clear()
            self.get_logger().warn('simulation time jumped back, TF buffer cleared')
        self.last_joint_stamp = stamp
        pos = dict(zip(msg.name, msg.position))
        if all(n in pos for n in self.p['arm_joints']):
            self.q = np.array([pos[n] for n in self.p['arm_joints']])

    def on_features(self, msg):
        self.features = msg
        self.features_time = self.get_clock().now()

    # --- services -----------------------------------------------------------------------------

    def switch_controllers(self, activate, deactivate, on_done):
        req = SwitchController.Request(activate_controllers=[activate],
                                       deactivate_controllers=[deactivate],
                                       strictness=SwitchController.Request.BEST_EFFORT)
        future = self.switch.call_async(req)
        future.add_done_callback(lambda f: on_done(f.result() is not None and f.result().ok))

    def hold_on_activation(self):
        """Make the trajectory controller hold the actual pose when 'stop' re-activates it.

        With its default (set_last_command_interface_value_as_state_on_activation: true) it
        took its last position command, the start pose of the move before servoing, as the
        hold point and pulled the arm back there right after a converged run (found 11.12. in
        the demo: 1 mm at convergence, 50 mm after stop). Set at runtime, the lab's
        controllers.yaml stays as it is.
        """
        if not self.position_params.service_is_ready():
            self.get_logger().warn('trajectory controller parameters not reachable', once=True)
            return
        req = SetParameters.Request(parameters=[Parameter(
            name='set_last_command_interface_value_as_state_on_activation',
            value=ParameterValue(type=ParameterType.PARAMETER_BOOL, bool_value=False))])
        self.position_params.call_async(req)

    def start(self):
        self.jogging = False  # servoing takes over from the remote control
        self.hold_on_activation()

        def done(ok):
            self.active = ok
            self.converged_since = None
            self.last_twist = np.zeros(6)
            self.get_logger().info('servoing started' if ok else 'controller switch failed')
        self.switch_controllers(self.p['velocity_controller'], self.p['position_controller'], done)

    def srv_start(self, _, response):
        self.start()
        response.success, response.message = True, 'switching to velocity control'
        return response

    def srv_stop(self, _, response):
        self.active = False
        self.publish_joint_velocities(np.zeros(len(self.p['arm_joints'])))
        self.switch_controllers(self.p['position_controller'], self.p['velocity_controller'],
                                lambda ok: self.get_logger().info('servoing stopped'))
        response.success, response.message = True, 'stopped'
        return response

    def srv_capture(self, _, response):
        """Use the current view as the reference image (desired pose)."""
        f = self.features
        if f is None or not f.valid:
            response.success, response.message = False, 'no valid target in view'
            return response
        self.p.update(desired_u=f.u, desired_v=f.v, desired_area=f.area, desired_angle=f.angle)
        self.desired_angle_valid = f.angle_valid
        response.success = True
        response.message = (f'reference u={f.u:.1f} v={f.v:.1f} area={f.area:.0f} '
                            f'angle={f.angle:.2f} ' +
                            ('(yaw servoed)' if f.angle_valid
                             else '(no defined axis, yaw not servoed)'))
        self.get_logger().info(response.message)
        return response

    # --- control loop -------------------------------------------------------------------------

    def publish_joint_velocities(self, qd):
        self.cmd_pub.publish(Float64MultiArray(data=[float(x) for x in qd]))

    def halt(self, reason):
        self.last_twist = np.zeros(6)  # the arm stands: nothing to predict from
        self.publish_joint_velocities(np.zeros(len(self.p['arm_joints'])))
        self.status_pub.publish(String(data=reason))
        self.get_logger().warn(f'holding: {reason}', throttle_duration_sec=2.0)

    def target_state(self):
        """'ok', 'stale' (no fresh features, e.g. a slow frame) or 'lost' (perception says so,
        or nothing for longer than lost_timeout)."""
        f = self.features
        if f is None or not f.valid:
            return 'lost'
        age = (self.get_clock().now() - self.features_time).nanoseconds * 1e-9
        if age <= self.p['feature_timeout']:
            return 'ok'
        return 'stale' if age <= self.p['lost_timeout'] else 'lost'

    def target_ok(self):
        return self.target_state() == 'ok'

    def step(self):
        ready = self.model is not None and self.K is not None and self.q is not None
        if not self.active and self.jogging:
            return self.jog_step()
        if not self.active:
            if self.p['auto_start'] and ready and self.target_ok():
                self.p['auto_start'] = False
                self.start()
            return
        if not ready:
            return self.halt('waiting for model, camera info or joint states')
        state = self.target_state()
        if state == 'stale':
            return self.halt('features stale, holding')
        if state == 'lost':
            # End the run instead of holding: a later detection may be a different object (seen:
            # with the can gone, DINO picked another object as "red can" and the arm drove to it)
            self.active = False
            self.halt('target lost, servoing stopped (call ~/start again)')
            return
        try:
            T_ec = self.tf.lookup_transform(self.p['ee_frame'], self.p['camera_frame'], Time())
            T_bc = self.tf.lookup_transform(self.p['base_frame'], self.p['camera_frame'], Time())
        except Exception as exc:
            return self.halt(f'tf: {exc}')

        p, f = self.p, self.features
        u_star = p['desired_u'] if p['desired_u'] >= 0 else self.K[2]
        v_star = p['desired_v'] if p['desired_v'] >= 0 else self.K[3]
        s = ibvs.normalised_features(f.u, f.v, f.area, f.angle, self.K,
                                     p['desired_area'], p['desired_depth'])
        s_star = ibvs.normalised_features(u_star, v_star, p['desired_area'], p['desired_angle'],
                                          self.K, p['desired_area'], p['desired_depth'])
        if p['latency_compensation'] > 0.0:
            age = (self.get_clock().now() - self.features_time).nanoseconds * 1e-9
            s = ibvs.predict_features(s, self.last_twist, p['latency_compensation'] + age)
        control_yaw = p['control_yaw'] and f.angle_valid and self.desired_angle_valid
        v_cam, e = ibvs.control_law(s, s_star, p['gain'], control_yaw)

        R_bc, _ = transform_to_rp(T_bc)
        if p['align_optical_axis_down']:
            # Rotate the optical axis (camera z) towards -z of the base; only wx, wy result
            w_base = p['align_gain'] * np.cross(R_bc[:, 2], [0.0, 0.0, -1.0])
            v_cam[3:5] += (R_bc.T @ w_base)[:2]
        v_cam[:3] = clamp_norm(v_cam[:3], p['max_linear_speed'])
        v_cam[3:] = clamp_norm(v_cam[3:], p['max_angular_speed'])

        # Hand-eye: camera twist -> tool0 twist, then into base axes for the Jacobian
        R_ec, p_ec = transform_to_rp(T_ec)
        v_ee = adjoint(R_ec, p_ec) @ v_cam
        pin.forwardKinematics(self.model, self.data, self.q)
        pin.updateFramePlacements(self.model, self.data)
        R_be = self.data.oMf[self.ee_id].rotation
        qd = self.joint_velocities(np.concatenate([R_be @ v_ee[:3], R_be @ v_ee[3:]]))
        if qd is None:
            return
        self.publish_joint_velocities(qd)
        self.last_twist = v_cam
        self.publish_diagnostics(f.header, v_cam, e)

    def joint_velocities(self, v_base):
        """Differential inverse kinematics: tool0 twist in base axes -> joint velocities, within
        the joint limits; None (and the arm held) when the safety guard objects."""
        p = self.p
        J = pin.computeFrameJacobian(self.model, self.data, self.q, self.ee_id,
                                     pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        qd = damped_pinv_solve(J, v_base, p['dls_damping'])
        qd = limit_joint_velocities(qd, self.q, self.model.lowerPositionLimit,
                                    self.model.upperPositionLimit,
                                    p['joint_speed_scale'] * self.model.velocityLimit,
                                    p['joint_limit_margin'])
        reason = self.safety.check(self.q, qd)
        if reason:
            self.halt(reason)
            return None
        return qd

    # --- remote control (Lichtblick panel "Robot remote") ---------------------------------------

    def on_jog(self, msg):
        if self.active:
            self.status_pub.publish(String(data='jog ignored while servoing'))
            return
        v = msg.twist.linear
        self.jog = clamp_norm(np.array([v.x, v.y, v.z]), self.p['max_linear_speed'])
        self.jog_time = self.get_clock().now()
        if not self.jogging:
            self.jogging = True
            self.hold_on_activation()
            self.switch_controllers(self.p['velocity_controller'], self.p['position_controller'],
                                    lambda ok: None)

    def jog_step(self):
        """Move tool0 with the held button's velocity, orientation kept (zero angular velocity);
        stop as soon as the panel goes quiet, hand back to the trajectory controller later."""
        age = (self.get_clock().now() - self.jog_time).nanoseconds * 1e-9
        if age > JOG_RELEASE_S:
            self.jogging = False
            self.publish_joint_velocities(np.zeros(len(self.p['arm_joints'])))
            self.switch_controllers(self.p['position_controller'], self.p['velocity_controller'],
                                    lambda ok: None)
            return
        if age > self.p['jog_timeout'] or self.model is None or self.q is None:
            self.publish_joint_velocities(np.zeros(len(self.p['arm_joints'])))
            return
        pin.forwardKinematics(self.model, self.data, self.q)
        pin.updateFramePlacements(self.model, self.data)
        qd = self.joint_velocities(np.concatenate([self.jog, np.zeros(3)]))
        if qd is not None:
            self.publish_joint_velocities(qd)

    def srv_home(self, _, response):
        """Stop servoing or jogging and drive to the lab's initial configuration."""
        self.active, self.jogging = False, False
        self.publish_joint_velocities(np.zeros(len(self.p['arm_joints'])))
        if self.q is None or not self.trajectory.server_is_ready():
            response.success, response.message = False, 'trajectory controller not ready'
            return response
        home = np.array(self.p['home_joints'])
        # At most 0.6 rad/s on the joint that moves furthest, at least 2 s
        secs = max(2.0, float(np.max(np.abs(home - self.q))) / 0.6)
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = list(self.p['arm_joints'])
        goal.trajectory.points = [JointTrajectoryPoint(
            positions=[float(x) for x in home],
            time_from_start=Duration(sec=int(secs), nanosec=int(secs % 1 * 1e9)))]
        self.switch_controllers(self.p['position_controller'], self.p['velocity_controller'],
                                lambda ok: self.trajectory.send_goal_async(goal))
        response.success, response.message = True, f'driving home ({secs:.1f} s)'
        return response

    def publish_diagnostics(self, header, v_cam, e):
        tw = TwistStamped()
        tw.header.stamp, tw.header.frame_id = header.stamp, self.p['camera_frame']
        tw.twist.linear.x, tw.twist.linear.y, tw.twist.linear.z = map(float, v_cam[:3])
        tw.twist.angular.x, tw.twist.angular.y, tw.twist.angular.z = map(float, v_cam[3:])
        self.twist_pub.publish(tw)
        self.error_pub.publish(Float64MultiArray(data=[float(x) for x in e]))

        now = self.get_clock().now()
        if np.linalg.norm(e) < self.p['converged_threshold']:
            self.converged_since = self.converged_since or now
        else:
            self.converged_since = None
        held = self.converged_since is not None and \
            (now - self.converged_since).nanoseconds * 1e-9 >= self.p['converged_hold_time']
        self.converged_pub.publish(Bool(data=held))


def main():
    # Own signal handling: the lab's forward_velocity_controller keeps the last command forever,
    # so the node must send zero velocities while ROS is still up, before rclpy shuts down.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = IbvsNode()
    stopping = []

    def stop(*_):
        node.publish_joint_velocities(np.zeros(len(node.p['arm_joints'])))
        stopping.append(True)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    while not stopping and rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_node()
    rclpy.try_shutdown()

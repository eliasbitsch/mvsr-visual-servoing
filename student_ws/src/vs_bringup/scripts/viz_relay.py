#!/usr/bin/env python3
"""Relays for the Lichtblick web GUI.

- /robot_description -> /vs/robot_description_viz with package:// mesh URIs: the lab URDF
  references meshes as file:///opt/ros/jazzy/share/<pkg>/..., which a browser may not load,
  while Lichtblick fetches package:// URIs through foxglove_bridge.
- /clock (~500 Hz) -> /vs/clock_viz at 15 Hz: the bridge forwards every clock tick to the
  browser as a time update, and Lichtblick redraws on each one.
- /tf (~500 Hz, the controller rate) -> /vs/tf_viz at 15 Hz, the newest transform per frame:
  the browser needs no more, and Lichtblick warns about topics above 60 Hz.
- /ground_truth/pose_error -> /vs/pose_error_viz at 15 Hz, rounded to 3 decimals, for the pose
  plot (its legend shows the raw value).
  The timers count wall time, Lichtblick counts sim time: at a real-time factor of ~0.4 a
  15 Hz relay shows as ~40 Hz there, a 30 Hz one already crossed the 60 Hz warning.
- /vs/scene_urdf: the objects of the lab world as a URDF, shapes and colours from the model
  SDFs and poses from the world file (static objects; no ground truth involved).
- /vs/model_menu: the model list of the Lichtblick prompt bar (model_advisor.menu).
"""
import json
import math
import os
import xml.etree.ElementTree as ET

import rclpy
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from std_msgs.msg import Float64MultiArray, String
from tf2_msgs.msg import TFMessage
from vs_evaluation.model_advisor import menu, served_models

CLOCK_RATE = 15.0
TF_RATE = 15.0
POSE_RATE = 15.0
MENU_PERIOD_S = 30.0  # a VLM server started later shows up in the list after this long
MENU_REPEAT_S = 3.0   # the bridge does not replay latched messages to a browser that joins later
MENU_KEYS = ['dino_tiny', 'dino_base', 'owlv2', 'florence2', 'yolo_world', 'locate_anything',
             'gemma4_e4b', 'qwen4_35b', 'opus55', 'astra63', 'sol62', 'astra62']


def _floats(text):
    return [float(x) for x in text.split()]


def scene_urdf(share):
    """The objects of the world as a small URDF, one fixed link per visual (planar poses only).

    Sent as a URDF rather than visualization_msgs/Marker: Lichtblick ships its own (older)
    Marker definition and warns that the schema "has changed" whenever a ROS 2 Marker arrives.
    """
    world = ET.parse(os.path.join(share, 'worlds', 'vs_world.sdf')).getroot()
    parts = ['<robot name="vs_scene">', '<link name="world"/>']
    n = 0
    for inc in world.iter('include'):
        name = inc.findtext('name')
        x, y, z, _, _, yaw = _floats(inc.findtext('pose', '0 0 0 0 0 0'))
        model = inc.findtext('uri').replace('model://', '')
        sdf = os.path.join(share, 'models', model, 'model.sdf')
        for visual in ET.parse(sdf).getroot().iter('visual'):
            vx, vy, vz = _floats(visual.findtext('pose', '0 0 0 0 0 0'))[:3]
            geom = visual.find('geometry')
            if geom.find('box') is not None:
                shape = '<box size="%s"/>' % geom.findtext('box/size').strip()
            elif geom.find('cylinder') is not None:
                shape = '<cylinder radius="%s" length="%s"/>' % (
                    geom.findtext('cylinder/radius').strip(),
                    geom.findtext('cylinder/length').strip())
            elif geom.find('sphere') is not None:
                shape = '<sphere radius="%s"/>' % geom.findtext('sphere/radius').strip()
            else:
                continue
            c, s_ = math.cos(yaw), math.sin(yaw)
            px, py, pz = x + c * vx - s_ * vy, y + s_ * vx + c * vy, z + vz
            rgba = visual.findtext('material/diffuse', '0.7 0.7 0.7 1').strip()
            link = f'scene_{name}_{n}'
            parts += [f'<link name="{link}"><visual><geometry>{shape}</geometry>'
                      f'<material name="m{n}"><color rgba="{rgba}"/></material></visual></link>',
                      f'<joint name="{link}_joint" type="fixed"><parent link="world"/>'
                      f'<child link="{link}"/>'
                      f'<origin xyz="{px} {py} {pz}" rpy="0 0 {yaw}"/></joint>']
            n += 1
    parts.append('</robot>')
    return '\n'.join(parts)


def main():
    rclpy.init()
    node = Node('viz_relay')
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    urdf_pub = node.create_publisher(String, '/vs/robot_description_viz', latched)
    node.create_subscription(
        String, '/robot_description',
        lambda m: urdf_pub.publish(String(data=m.data.replace('file:///opt/ros/jazzy/share/',
                                                              'package://'))),
        latched)

    scene_pub = node.create_publisher(String, '/vs/scene_urdf', latched)
    scene_pub.publish(String(data=scene_urdf(get_package_share_directory('vs_sim'))))

    clock_pub = node.create_publisher(Clock, '/vs/clock_viz', 10)
    latest = {}
    node.create_subscription(Clock, '/clock', lambda m: latest.update(msg=m),
                             qos_profile_sensor_data)
    node.create_timer(1.0 / CLOCK_RATE,
                      lambda: 'msg' in latest and clock_pub.publish(latest.pop('msg')))

    tf_pub = node.create_publisher(TFMessage, '/vs/tf_viz', 10)
    newest = {}  # child frame -> newest transform

    def on_tf(msg):
        for t in msg.transforms:
            newest[t.child_frame_id] = t

    def flush_tf():
        if newest:
            tf_pub.publish(TFMessage(transforms=list(newest.values())))
            newest.clear()

    node.create_subscription(TFMessage, '/tf', on_tf, 100)
    node.create_timer(1.0 / TF_RATE, flush_tf)

    # Model list of the Lichtblick prompt bar: the same catalog and labels as the demo app
    # (name, parameters, time per call on our RTX 3080 Ti); VLMs only while their server runs
    menu_pub = node.create_publisher(String, '/vs/model_menu', latched)
    menu_state = {'text': '[]'}

    def check_menu():
        items = [{'label': label, 'detector': det, 'model': model}
                 for label, (det, model) in menu(MENU_KEYS, served_models(timeout=1.0)).items()]
        menu_state['text'] = json.dumps(items)
        send_menu()

    def send_menu():
        menu_pub.publish(String(data=menu_state['text']))

    check_menu()
    node.create_timer(MENU_PERIOD_S, check_menu)
    node.create_timer(MENU_REPEAT_S, send_menu)

    pose_pub = node.create_publisher(Float64MultiArray, '/vs/pose_error_viz', 10)
    pose = {}
    node.create_subscription(Float64MultiArray, '/ground_truth/pose_error',
                             lambda m: pose.update(msg=m), 10)
    node.create_timer(1.0 / POSE_RATE,
                      lambda: 'msg' in pose and pose_pub.publish(
                          Float64MultiArray(data=[round(v, 3) for v in pose.pop('msg').data])))
    rclpy.spin(node)


if __name__ == '__main__':
    main()

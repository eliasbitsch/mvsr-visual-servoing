"""Clutter scene: realistic Gazebo Fuel objects around the lab targets, added at runtime.

The lab world file stays as given (agreed with the lecturer: the graded evaluation runs in the
unchanged world). This scene is the optional extra of docs/PLAN.md: distractors that only the
prompt can separate, placed between the lab targets, so a detector that latches onto the noun or
the colour alone picks the wrong instance and the ground truth shows it ("wrong object").

  ros2 run vs_evaluation run_eval --scene clutter --starts 1 --label clutter

The distractors are not targets: the lab's ground_truth node keeps measuring the lab target.
Gazebo downloads the models from Fuel on the first spawn (about 45 MB unpacked, cached in the sim
container's ~/.gz/fuel until the container is removed). Licences: OpenRobotics models CC0,
Google Scanned Objects CC BY 4.0 (Google Research), see README sources.
"""
import json

FUEL = 'https://fuel.gazebosim.org/1.0'

# name: (Fuel owner/models/name, x, y, yaw, why it is there). Positions keep >= 10 cm to every
# lab target and to the objects of the extended scene (water bottle 0.30/-0.12, metal can
# 0.46/-0.14), so the reference views stay as in the lab world.
DISTRACTORS = {
    'clutter_mug_blue': ('GoogleResearch/models/Cole_Hardware_Mug_Classic_Blue',
                         0.56, -0.24, 0.0, 'blue like the box: "blue box" must not pick it'),
    'clutter_mug_yellow': ('GoogleResearch/models/Room_Essentials_Mug_White_Yellow',
                           0.55, -0.50, 0.8, 'yellow like the ball, a cup like the green cup'),
    'clutter_mug_ace': ('GoogleResearch/models/ACE_Coffee_Mug_Kristen_16_oz_cup',
                        0.23, -0.32, 0.0, 'second cup next to the green cup'),
    'clutter_drill': ('OpenRobotics/models/Cordless Drill',
                      0.22, -0.52, 1.2, 'large textured tool'),
    # Instead of the planned OpenRobotics "Black and Decker Cordless Drill": that model includes
    # a part from the retired fuel.ignitionrobotics.org, and its spawn hung for 120 s (18.12.)
    'clutter_pot_red': ('GoogleResearch/models/Down_To_Earth_Orchid_Pot_Ceramic_Red',
                        0.60, -0.37, 0.0, 'red and round from above, like the red can'),
    'clutter_screwdriver': ('GoogleResearch/models/Craftsman_Grip_Screwdriver_Phillips_Cushion',
                            0.36, -0.55, 0.3, 'thin tool between the targets'),
}
# Only for a negative-prompt counter test ("hammer" must find this one and nothing else)
OPTIONAL = {
    'clutter_hammer': ('GoogleResearch/models/Cole_Hardware_Hammer_Black',
                       0.55, -0.02, 0.4, 'negative prompt "hammer" becomes positive'),
}
# Spawning downloads from Fuel inside the create call: give it time, and only one attempt
# (a retry after a slow first call would spawn the model twice)
SPAWN_TIMEOUT_MS = 120000


def entity_factory_request(name, path, x, y, yaw):
    """gz.msgs.EntityFactory text for a static Fuel model at (x, y) on the floor.

    Static through <include><static>: as dynamic bodies the six mesh collisions halved the
    real-time factor (0.39 measured 18.12.), and the distractors never need to move.
    Gazebo logs "Could not resolve file [texture.png]" once per Google Scanned Object (their
    model.mtl names it next to the mesh); the textures still show in the camera image (labels and
    barcodes visible, same image with the texture given explicitly), so the message is harmless.
    """
    sdf = (f'<sdf version="1.9"><include><uri>{FUEL}/{path}</uri><name>{name}</name>'
           f'<pose>{x} {y} 0 0 0 {yaw}</pose><static>true</static></include></sdf>')
    return f'sdf: {json.dumps(sdf)}'


def objects(with_hammer=False):
    return {**DISTRACTORS, **(OPTIONAL if with_hammer else {})}


def spawn_all(gz_service, with_hammer=False):
    """gz_service(service, reqtype, req, attempts, timeout_ms) of run_eval."""
    for name, (path, x, y, yaw, _) in objects(with_hammer).items():
        gz_service('create', 'gz.msgs.EntityFactory',
                   entity_factory_request(name, path, x, y, yaw),
                   attempts=1, timeout_ms=SPAWN_TIMEOUT_MS)


def remove_all(gz_service):
    for name in objects(with_hammer=True):
        try:
            gz_service('remove', 'gz.msgs.Entity', f'name: "{name}", type: MODEL', attempts=1)
        except RuntimeError:
            pass  # not there

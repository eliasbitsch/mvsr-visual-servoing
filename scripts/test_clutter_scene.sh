#!/bin/bash
# Clutter scene test: Gazebo Fuel distractors around the lab targets (vs_evaluation.clutter),
# then the normal evaluation runs on the lab targets. Shows whether the detector still picks
# the right instance (ground truth: outcome "wrong object" otherwise).
#   scripts/test_clutter_scene.sh [targets] [starts] [detector]
#   default: "red_can blue_box green_cup yellow_ball" "1" grounding_dino
# Starts the sim (vs-lab) and the stack (vs-fm, <detector> + SAM 2, detect_on_loss), runs
# run_eval --scene clutter, stops both containers. Results: data/eval/<time>_clutter/
# (summary.csv, images/ with the camera view of every reference and start pose).
set -u
cd "$(dirname "$0")/.."
export COMPOSE_FILE=${COMPOSE_FILE:-docker-compose.yml:docker-compose.fm.yml:docker-compose.wsl.yml}
targets=${1:-red_can blue_box green_cup yellow_ball}
starts=${2:-1}
detector=${3:-grounding_dino}
ros='source /opt/ros/jazzy/setup.bash && source /ws/install/setup.bash'

docker rm -f vs-fm vs-lab >/dev/null 2>&1
echo "starting the simulation ..."
docker compose run -d --name vs-lab sim bash -lc \
  "ros2 launch vs_sim vs_sim.launch.py target:=red_can gazebo_gui:=false image_view:=false camera_rate:=15 > /tmp/launch.log 2>&1" >/dev/null
until docker exec vs-lab test -f /tmp/launch.log 2>/dev/null; do sleep 1; done
docker exec vs-lab bash -c "$ros && python3 /ws/student/src/vs_bringup/scripts/ensure_controllers.py" || exit 1

echo "starting perception ($detector + sam2, detect_on_loss) and the controller ..."
docker compose run -d --name vs-fm fm bash -lc \
  "cd /ws/student && colcon build --symlink-install && source install/setup.bash && exec ros2 launch vs_bringup servo.launch.py detector:=$detector tracker:=sam2 detect_on_loss:=true" >/dev/null
until docker logs vs-fm 2>&1 | grep -q -E 'models ready|process has died'; do sleep 3; done
docker logs vs-fm 2>&1 | grep -q 'models ready' || { docker logs --tail 30 vs-fm; exit 1; }
sleep 3

docker exec vs-fm bash -c "$ros && source /ws/student/install/setup.bash && ros2 run vs_evaluation run_eval \
  --scene clutter --targets $targets --starts $starts --label clutter"
rc=$?
docker stop -t 15 vs-fm vs-lab >/dev/null
exit $rc

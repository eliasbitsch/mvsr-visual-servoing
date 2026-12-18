#!/bin/bash
# Occlusion + re-detection test: during servoing a plate covers the whole target, is removed
# again, and the stack must find the target again and finish the run.
#   scripts/test_occlusion_redetect.sh [targets] [starts] [occlude_for] [gate_px] [area_step]
#   default: "red_can blue_box green_cup yellow_ball" "1" 5 0 0   (both guards off)
#   guards on: scripts/test_occlusion_redetect.sh "red_can blue_box green_cup yellow_ball" 1 5 80 2
# gate_px > 0 switches on the re-detection gate of perception_node (vs_perception/redetect.py),
# area_step > 0 the frame-to-frame area check of the SAM 2 tracker (sam2_utils.area_jumped)
# Starts the sim (vs-lab) and the stack (vs-fm, Grounding DINO + SAM 2 with detect_on_loss),
# runs run_eval --occlusion 1 --occlusion-after 3 --occlude-for <s>, prints the summary and stops
# both containers. Results: data/eval/<time>_redetect_gate<px>_step<f>/summary.csv (lost_after_s,
# drift_after_loss_m, redetect_time_s, final errors). Exit code = run_eval's.
set -u
cd "$(dirname "$0")/.."
export COMPOSE_FILE=${COMPOSE_FILE:-docker-compose.yml:docker-compose.fm.yml:docker-compose.wsl.yml}
targets=${1:-red_can blue_box green_cup yellow_ball}
starts=${2:-1}
occlude_for=${3:-5}
gate=${4:-0}
step=${5:-0}
ros='source /opt/ros/jazzy/setup.bash && source /ws/install/setup.bash'

docker rm -f vs-fm vs-lab >/dev/null 2>&1
echo "starting the simulation ..."
docker compose run -d --name vs-lab sim bash -lc \
  "ros2 launch vs_sim vs_sim.launch.py target:=red_can gazebo_gui:=false image_view:=false camera_rate:=15 > /tmp/launch.log 2>&1" >/dev/null
until docker exec vs-lab test -f /tmp/launch.log 2>/dev/null; do sleep 1; done
docker exec vs-lab bash -c "$ros && python3 /ws/student/src/vs_bringup/scripts/ensure_controllers.py" || exit 1

echo "starting perception (grounding_dino + sam2, detect_on_loss) and the controller ..."
docker compose run -d --name vs-fm fm bash -lc \
  "cd /ws/student && colcon build --symlink-install && source install/setup.bash && exec ros2 launch vs_bringup servo.launch.py detector:=grounding_dino tracker:=sam2 detect_on_loss:=true" >/dev/null
until docker logs vs-fm 2>&1 | grep -q -E 'models ready|process has died'; do sleep 3; done
docker logs vs-fm 2>&1 | grep -q 'models ready' || { docker logs --tail 30 vs-fm; exit 1; }
sleep 3

docker exec vs-fm bash -c "$ros && source /ws/student/install/setup.bash && ros2 run vs_evaluation run_eval \
  --targets $targets --starts $starts --occlusion 1 --occlusion-after 3 --occlude-for $occlude_for --redetect-gate $gate --area-step $step --label redetect_gate${gate}_step${step}"
rc=$?
docker stop -t 15 vs-fm vs-lab >/dev/null
exit $rc

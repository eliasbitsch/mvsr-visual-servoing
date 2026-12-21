#!/bin/bash
# Builds student_ws in a throw-away copy inside the fm image and runs every unit test there
# (no simulation needed), with vs_sim from the repository as in docker-compose.fm.yml:
#   scripts/run_tests.sh
set -e
cd "$(dirname "$0")/.."
share=/ws/install/vs_sim/share/vs_sim
vs_sim=(-v "$PWD/vs_sim:/ws/src/vs_sim:ro")
for d in config launch models urdf worlds; do vs_sim+=(-v "$PWD/vs_sim/$d:$share/$d:ro"); done
docker run --rm -v "$PWD/student_ws:/src_ro:ro" "${vs_sim[@]}" --entrypoint bash vs-fm:jazzy -c '
  set -e
  source /opt/ros/jazzy/setup.bash && source /ws/install/setup.bash  # ROS + lab simulation (vs_sim)
  mkdir -p /tmp/ws && cp -r /src_ro/src /tmp/ws/ && cd /tmp/ws  # sources only, no old build/
  colcon build --event-handlers console_direct- >/tmp/build.log 2>&1 || { tail -40 /tmp/build.log; exit 1; }
  source install/setup.bash
  cd src
  ${VS_PYTHON:-python3} -m pytest -q -p no:cacheprovider vs_evaluation/test vs_perception/test \
    vs_control/test vs_bringup/test /ws/src/vs_sim/test'

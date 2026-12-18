#!/bin/bash
# Reproduces the controller-spawner failure of a cold start and checks that
# ensure_controllers.py repairs it without restarting the simulation.
#   scripts/test_spawner_recovery.sh [cpus]       # default 0.1
#   scripts/test_spawner_recovery.sh none         # normal start: ensure_controllers runs right
#                                                 # away, as in demo.sh, and must not disturb
#                                                 # the spawners (none may die)
# The sim container is CPU-limited right after it starts (a stand-in for the slow first start
# that builds Gazebo's caches): the controller manager answers late and the lab's spawners give
# up (10 s per service call, 3 attempts). Then the limit is lifted, ensure_controllers.py brings
# the controllers into the wanted state, and the arm must follow a trajectory (go_to_start).
# Exit code 0 = repaired and the arm moved. Log: data/test/spawner_recovery.log
# Run from WSL or Linux; stops the container at the end.
set -u
cd "$(dirname "$0")/.."
export COMPOSE_FILE=${COMPOSE_FILE:-docker-compose.yml:docker-compose.fm.yml:docker-compose.wsl.yml}
cpus=${1:-0.1}
mkdir -p data/test
log=data/test/spawner_recovery.log
: > "$log"
say() { echo "$*" | tee -a "$log"; }
ros='source /opt/ros/jazzy/setup.bash && source /ws/install/setup.bash'

docker rm -f vs-lab >/dev/null 2>&1
t0=$(date +%s)
docker compose run -d --name vs-lab sim bash -lc \
  "ros2 launch vs_sim vs_sim.launch.py target:=red_can gazebo_gui:=false image_view:=false camera_rate:=15 > /tmp/launch.log 2>&1" >/dev/null
if [ "$cpus" = none ]; then
  say "sim started without CPU limit, ensure_controllers runs next to the spawners"
  until docker exec vs-lab test -f /tmp/launch.log 2>/dev/null; do sleep 1; done
  docker exec vs-lab bash -c "$ros && python3 /ws/student/src/vs_bringup/scripts/ensure_controllers.py" | tee -a "$log"
else
  docker update --cpus "$cpus" vs-lab >/dev/null
  say "sim started with --cpus $cpus"
fi

# Wait until all three spawners have ended (cleanly or not), at most 6 min
for _ in $(seq 1 180); do
  sleep 2
  n=$(docker exec vs-lab grep -c -E '\[spawner-[0-9]+\]: process has (died|finished cleanly)' /tmp/launch.log 2>/dev/null)
  [ "${n:-0}" -ge 3 ] && break
done
died=$(docker exec vs-lab grep -c -E '\[spawner-[0-9]+\]: process has died' /tmp/launch.log)
say "spawners ended after $(( $(date +%s) - t0 )) s, died: $died"
docker exec vs-lab grep -E 'spawner.*(Could not|RuntimeError)|\[spawner-[0-9]+\]: process has died' /tmp/launch.log | tee -a "$log"

if [ "$cpus" != none ]; then
  docker update --cpus "$(nproc)" vs-lab >/dev/null
  say "CPU limit lifted"
fi
docker exec vs-lab bash -c "$ros && python3 /ws/student/src/vs_bringup/scripts/ensure_controllers.py --check" | tee -a "$log"
docker exec vs-lab bash -c "$ros && python3 /ws/student/src/vs_bringup/scripts/ensure_controllers.py --settle 5" | tee -a "$log"
ok=${PIPESTATUS[0]}

moved=1
if [ "$ok" -eq 0 ]; then
  # The trajectory controller must really execute: move to the reference pose and back
  docker exec vs-lab bash -c "$ros && timeout 120 ros2 run vs_sim go_to_start --target red_can --start 1 --mode trajectory && timeout 120 ros2 run vs_sim go_to_start --target red_can --reference --mode trajectory" >> "$log" 2>&1
  moved=$?
  say "go_to_start exit code: $moved"
fi
docker stop -t 10 vs-lab >/dev/null
if [ "$cpus" = none ] && [ "$died" -ne 0 ]; then
  say "FAIL (normal start, but $died spawner(s) died)"
  exit 1
fi
if [ "$ok" -eq 0 ] && [ "$moved" -eq 0 ]; then
  say "PASS (spawners died: $died)"
  exit 0
fi
say "FAIL (ensure_controllers=$ok, go_to_start=$moved)"
exit 1

#!/bin/bash
# Lab demo: simulation (headless), perception + IBVS, Lichtblick and the marimo app
# notebooks/demo.py. Run from WSL or Linux:
#   scripts/demo.sh [detector] [tracker]      # default grounding_dino sam2
#   scripts/demo.sh stop
set -e
cd "$(dirname "$0")/.."
export COMPOSE_FILE=${COMPOSE_FILE:-docker-compose.yml:docker-compose.fm.yml:docker-compose.wsl.yml}
# All VLMs go through scripts/vlm_gateway.py on the Windows host (Qwen/Gemma: llama-server,
# Opus/Astra: CLI shim); it starts and swaps them when the app's model dropdown asks for one.
# Under WSL mirrored networking 127.0.0.1 reaches the host only intermittently once Docker runs
# (21.12.), the host's own LAN address reliably; so the first address that answers is used
gateway_url() {
  local src
  src=$(ip route get 1.1.1.1 2>/dev/null | sed -n 's/.* src \([0-9.]*\).*/\1/p')
  for host in $src 127.0.0.1; do
    if curl -s -m 2 -o /dev/null "http://$host:8010/v1/models"; then
      echo "http://$host:8010/v1"
      return 0
    fi
  done
  return 1
}

if [ "${1:-}" = stop ]; then
  docker stop -t 15 vs-marimo vs-demo vs-fm vs-lab >/dev/null 2>&1 || true
  docker compose stop foxglove lichtblick
  GATEWAY=$(gateway_url) && curl -s -m 10 -X POST "$GATEWAY/shutdown" >/dev/null || true
  exit 0
fi
if ! GATEWAY=$(gateway_url) && command -v python.exe >/dev/null; then
  echo "starting the VLM gateway on the host ..."
  # Start-Process detaches it from this WSL session, which would otherwise take it along
  powershell.exe -NoProfile -Command "Start-Process python.exe -ArgumentList '$(wslpath -w scripts/vlm_gateway.py)' -WindowStyle Hidden" </dev/null
  for _ in 1 2 3 4 5 6 7 8 9 10; do GATEWAY=$(gateway_url) && break; sleep 1; done
fi
GATEWAY=${GATEWAY:-http://localhost:8010/v1}
echo "VLM gateway: $GATEWAY"
detector=${1:-grounding_dino}
tracker=${2:-sam2}
# 10 Hz instead of the evaluation's 15: on a laptop GPU, rendering under WSL (d3d12) plus SAM 2
# on every frame ran into thermal throttling and features arrived with gaps
camera_rate=${CAMERA_RATE:-10}

docker rm -f vs-marimo vs-demo vs-fm vs-lab >/dev/null 2>&1 || true
echo "starting the simulation ..."
docker compose run -d --name vs-lab sim bash -lc \
  "ros2 launch vs_sim vs_sim.launch.py target:=red_can gazebo_gui:=false image_view:=false camera_rate:=$camera_rate > /tmp/launch.log 2>&1" >/dev/null
# Waits for the controllers and repairs a spawner that gave up on a slow first start
# (scripts/test_spawner_recovery.sh); before, a dead spawner left this loop waiting forever
until docker exec vs-lab test -f /tmp/launch.log 2>/dev/null; do sleep 1; done
docker exec vs-lab bash -c "source /opt/ros/jazzy/setup.bash && source /ws/install/setup.bash && python3 /ws/student/src/vs_bringup/scripts/ensure_controllers.py" \
  || { echo "controllers did not come up, see: docker exec vs-lab cat /tmp/launch.log"; exit 1; }
# Demo only, at runtime (the world file stays as given): 2 ms physics steps bring the real-time
# factor from ~0.5 to 1.0 on a laptop, and the sun's shadow maps are not needed for the task
docker exec -i vs-lab bash <<'EOF'
source /opt/ros/jazzy/setup.bash
svc() { gz service -s /world/vs_world/$1 --reqtype $2 --reptype gz.msgs.Boolean --timeout 5000 --req "$3" >/dev/null; }
svc set_physics gz.msgs.Physics 'max_step_size: 0.002, real_time_factor: 1.0'
svc light_config gz.msgs.Light 'name: "sun", type: DIRECTIONAL, pose: {position: {z: 10}}, diffuse: {r: 0.85, g: 0.85, b: 0.85, a: 1}, specular: {r: 0.2, g: 0.2, b: 0.2, a: 1}, direction: {x: -0.3, y: 0.2, z: -0.9}, cast_shadows: false, intensity: 1.0'
EOF

echo "starting perception ($detector + $tracker) and the controller ..."
docker compose run -d --name vs-fm -e VS_VLM_URL=$GATEWAY fm bash -lc \
  "cd /ws/student && colcon build --symlink-install && source install/setup.bash && exec ros2 launch vs_bringup servo.launch.py detector:=$detector tracker:=$tracker detect_on_loss:=true" >/dev/null
until docker logs vs-fm 2>&1 | grep -q -E 'models ready|process has died'; do sleep 3; done
docker logs vs-fm 2>&1 | grep -q 'models ready' || { docker logs --tail 30 vs-fm; exit 1; }

# The live-demo backend: runs, model switches and disturbances, driven by the Lichtblick panel
# and the notebook alike (vs_evaluation/demo_server.py)
docker compose run -d --name vs-demo --no-deps -e VS_VLM_URL=$GATEWAY fm bash -lc \
  'source /ws/student/install/setup.bash && exec $VS_PYTHON -u -m vs_evaluation.demo_server' >/dev/null
until docker logs vs-demo 2>&1 | grep -q -E 'demo server ready|Traceback'; do sleep 2; done
docker logs vs-demo 2>&1 | grep -q 'demo server ready' || { docker logs --tail 30 vs-demo; exit 1; }

VS_VLM_URL=$GATEWAY docker compose up -d foxglove lichtblick
# Only on localhost, so no token
# Display access (as the sim service) for the optional Gazebo GUI window started from the app
docker compose run -d --name vs-marimo --no-deps -v "$PWD/notebooks:/ws/notebooks" -e VS_VLM_URL=$GATEWAY \
  -v /tmp/.X11-unix:/tmp/.X11-unix -v /mnt/wslg:/mnt/wslg -e DISPLAY="${DISPLAY:-:0}" \
  -e WAYLAND_DISPLAY="${WAYLAND_DISPLAY:-wayland-0}" -e XDG_RUNTIME_DIR=/tmp/runtime-root \
  -e GALLIUM_DRIVER=d3d12 -e MESA_D3D12_DEFAULT_ADAPTER_NAME="${VS_GPU:-NVIDIA}" \
  -e QT_QPA_PLATFORM=xcb -e QT_X11_NO_MITSHM=1 fm bash -lc \
  'mkdir -p ~/.config/marimo && printf "[runtime]\nauto_instantiate = true\n" > ~/.config/marimo/marimo.toml
   source /ws/student/install/setup.bash && cd /ws/notebooks && exec $VS_PYTHON -m marimo edit demo.py --host 127.0.0.1 --port 2718 --headless --no-token --skip-update-check' >/dev/null
until curl -s -o /dev/null localhost:2718; do sleep 1; done

echo
echo "marimo:      http://localhost:2718"
echo "Lichtblick:  http://localhost:8081/?ds=foxglove-websocket&ds.url=ws://localhost:8766"
echo "stop with:   scripts/demo.sh stop"

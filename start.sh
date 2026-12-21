#!/bin/bash
# One command for the whole project: checks the prerequisites, picks the GPU setup of this
# machine, builds the images when they are missing, starts simulation + perception + IBVS and the
# web GUI, and runs the evaluation on its own. No step needs a manual intervention.
#
#   ./start.sh          demo: everything running, then a short automatic evaluation
#                       (2 targets, start configuration 1) and the web GUI in the browser
#   ./start.sh eval     full evaluation: 4 targets x 8 start configurations (CSV + plots in data/eval)
#   ./start.sh check    only the checks: what is installed, what is missing, what would be used
#   ./start.sh stop     stops every container this script started
#
# Works on Ubuntu 24.04 (with an NVIDIA GPU, another GPU or none) and inside WSL2 on Windows
# (start.bat calls it there). Without an NVIDIA GPU the foundation models run on the CPU: slower
# (a few seconds per detection), the tracker carries the control loop in between.
# Overrides: VS_GPU_MODE=nvidia|dri|none, VS_DETECTOR, VS_TRACKER, VS_VLM_URL (README).
set -eo pipefail
cd "$(dirname "$0")"
mode=${1:-demo}

say() { printf '\n== %s\n' "$*"; }
die() { printf '\nERROR: %s\n' "$*" >&2; exit 1; }

# --- 1. Docker ----------------------------------------------------------------------------------
if ! command -v docker >/dev/null 2>&1 || ! docker compose version >/dev/null 2>&1; then
  grep -qi ubuntu /etc/os-release 2>/dev/null ||
    die "Docker Engine with the compose plugin is missing: https://docs.docker.com/engine/install/"
  say "installing Docker (Ubuntu packages docker.io + docker-compose-v2, asks for the sudo password once)"
  sudo apt-get update -qq
  sudo apt-get install -y -qq docker.io docker-compose-v2
  sudo usermod -aG docker "$USER" || true
fi
if ! docker info >/dev/null 2>&1 && ! sudo docker info >/dev/null 2>&1; then
  # Daemon not running (WSL without systemd starts nothing on its own)
  sudo systemctl start docker 2>/dev/null || sudo service docker start >/dev/null 2>&1 || true
  sleep 3
fi
# A user just added to the docker group gets the right only with the next login: use sudo until then
DOCKER=(docker)
if ! docker info >/dev/null 2>&1; then
  sudo docker info >/dev/null 2>&1 || die "the Docker daemon does not run (sudo systemctl start docker)"
  DOCKER=(sudo --preserve-env=COMPOSE_FILE,ROS_DOMAIN_ID,VS_SOFTWARE_GL,VS_GPU,VS_VLM_URL,VS_VLM_MODEL docker)
fi
dk() { "${DOCKER[@]}" "$@"; }

stop_all() {
  dk rm -f vs-marimo vs-demo vs-fm vs-lab >/dev/null 2>&1 || true
  dk compose stop foxglove lichtblick >/dev/null 2>&1 || true
}

# --- 2. Platform and GPU -------------------------------------------------------------------------
files=docker-compose.yml:docker-compose.fm.yml
sim=sim fm=fm
gpu=${VS_GPU_MODE:-auto}
if grep -qi microsoft /proc/version 2>/dev/null; then
  files=$files:docker-compose.wsl.yml
  if [ "$gpu" = auto ]; then
    /usr/lib/wsl/lib/nvidia-smi -L >/dev/null 2>&1 && gpu=nvidia || gpu=none
  fi
  # WSL: the NVIDIA GPU reaches the containers through /dev/dxg (docker-compose.wsl.yml);
  # without one Gazebo renders in software
  [ "$gpu" = nvidia ] && export VS_GPU=${VS_GPU:-NVIDIA} || export VS_SOFTWARE_GL=1
else
  if [ "$gpu" = auto ]; then
    if nvidia-smi -L >/dev/null 2>&1; then
      gpu=nvidia
      if ! dk info 2>/dev/null | grep -qi 'runtimes:.*nvidia'; then
        say "NVIDIA GPU found, but Docker cannot use it yet: installing nvidia-container-toolkit"
        if curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey |
             sudo gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg &&
           curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list |
             sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' |
             sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null &&
           sudo apt-get update -qq && sudo apt-get install -y -qq nvidia-container-toolkit &&
           sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker; then
          :
        else
          echo "  could not install it: continuing on the CPU"
          gpu=dri
        fi
      fi
    elif [ -e /dev/dri ]; then
      gpu=dri   # Intel / AMD: Gazebo renders on the GPU, the models run on the CPU
    else
      gpu=none
    fi
  fi
  [ "$gpu" = nvidia ] && sim=sim-nvidia fm=fm-nvidia
  [ "$gpu" = none ] && files=$files:docker-compose.nogpu.yml
fi
export COMPOSE_FILE=${VS_COMPOSE_FILE:-$files}
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-42}

# SAM 2 tracks with a mask on the CPU too: CSRT is faster there, but its box shrinks while the
# camera approaches, so the area feature drives the arm down until the target is lost (20.12.).
# On the CPU SAM 2 delivers features less often, so the controller waits longer before it calls
# them stale (feature_timeout, default 0.5 s) or the target lost (lost_timeout, default 2 s).
tracker=${VS_TRACKER:-sam2}
if [ "$gpu" = nvidia ]; then period=1.0; ibvs_timeouts=()
else period=2.0; ibvs_timeouts=(feature_timeout=1.5 lost_timeout=6.0); fi
detector=${VS_DETECTOR:-grounding_dino}
# Without an NVIDIA GPU the models must not try CUDA (under WSL /dev/dxg is there even then)
fm_env=()
[ "$gpu" = nvidia ] || fm_env=(-e CUDA_VISIBLE_DEVICES=)

if [ "$mode" = stop ]; then stop_all; echo "stopped"; exit 0; fi
case "$mode" in demo|eval|check) ;; *) die "usage: ./start.sh [demo|eval|check|stop]";; esac

# --- 3. Checks: what is there right now (runs on every start, so anything installed since is used) --
# Colours only in a terminal, plain text in logs
if [ -t 1 ]; then g=$'\033[32m' y=$'\033[33m' r=$'\033[31m' n=$'\033[0m'; else g='' y='' r='' n=''; fi
ok()   { printf '  %s%-3s%s %-22s %s\n' "$g" ok "$n" "$1" "$2"; }
info() { printf '  %s%-3s%s %-22s %s\n' "$y" '--' "$n" "$1" "$2"; }
bad()  { printf '  %s%-3s%s %-22s %s\n' "$r" '!!' "$n" "$1" "$2"; }

say "checks"
ok "Docker" "$(dk version --format '{{.Server.Version}}' 2>/dev/null), compose $(dk compose version --short 2>/dev/null)"
case "$gpu" in
  nvidia) ok "GPU" "$( (nvidia-smi -L 2>/dev/null || /usr/lib/wsl/lib/nvidia-smi -L 2>/dev/null) | head -1 | sed 's/ (UUID.*//') - models on CUDA" ;;
  dri)    info "GPU" "no NVIDIA GPU usable by Docker: Gazebo on the GPU, models on the CPU (slower)" ;;
  none)   info "GPU" "none usable: Gazebo renders in software, models on the CPU (slower)" ;;
esac

free_gb=$(df -Pk . | awk 'NR==2 {print int($4 / 1048576)}')
need_gb=0
dk image inspect vs-sim:jazzy >/dev/null 2>&1 && ok "image vs-sim" "built" || { info "image vs-sim" "missing: built now (~10 min, ~6 GB)"; need_gb=$((need_gb + 6)); }
dk image inspect vs-fm:jazzy >/dev/null 2>&1 && ok "image vs-fm" "built" || { info "image vs-fm" "missing: built now (~20 min, ~$([ "$gpu" = nvidia ] && echo 12 || echo 6) GB)"; need_gb=$((need_gb + 12)); }
# Docker keeps its data under /var/lib/docker; the repository's disk is the best guess we have
if [ "$free_gb" -lt $((need_gb + 3)) ]; then
  bad "disk space" "${free_gb} GB free, about $((need_gb + 3)) GB needed: free some space, then start again"
  exit 1
fi
ok "disk space" "${free_gb} GB free"

if curl -s -m 5 -o /dev/null https://huggingface.co; then ok "internet" "reachable (images, model weights)"
elif [ "$need_gb" -gt 0 ]; then bad "internet" "offline, but the images still have to be built"; exit 1
else info "internet" "offline: fine if the model weights were downloaded before"; fi

# Model weights live in the Docker volume <project>_models and survive rebuilds
vol=$(dk volume ls -q | grep -E '_models$' | head -1 || true)
if [ -n "$vol" ] && dk image inspect vs-fm:jazzy >/dev/null 2>&1 &&
   dk run --rm --entrypoint test -v "$vol:/models" vs-fm:jazzy -d /models/huggingface/hub/models--IDEA-Research--grounding-dino-tiny; then
  ok "Grounding DINO" "weights downloaded"
else
  info "Grounding DINO" "weights downloaded on the first detection (~0.7 GB)"
fi

# Optional VLM endpoint: the first one that serves models is used (README, "Attaching a VLM").
# 11435 Ollama of this compose project, 11434 an Ollama on the host, 8010 our VLM gateway,
# 11436 the Claude/Codex CLI server
vlm_models() { curl -s -m 2 "$1/models" | grep -o '"id" *: *"[^"]*"' | sed 's/.*"\([^"]*\)"$/\1/' | paste -sd, - || true; }
if [ -n "${VS_VLM_URL:-}" ]; then candidates=("$VS_VLM_URL")
else candidates=(http://localhost:11435/v1 http://localhost:11434/v1 http://localhost:8010/v1 http://localhost:11436/v1); fi
for url in "${candidates[@]}"; do
  models=$(vlm_models "$url")
  if [ -n "$models" ]; then export VS_VLM_URL=$url; break; fi
done
if [ -n "${models:-}" ]; then ok "VLM endpoint" "$VS_VLM_URL: $models"
else info "VLM endpoint" "none found: detectors only (Grounding DINO, OWLv2, ...); README 'Attaching a VLM'"; fi
command -v ollama >/dev/null 2>&1 && [ -z "${models:-}" ] && info "Ollama" "installed but not serving: 'ollama serve', then start again" || true
command -v claude >/dev/null 2>&1 && info "Claude CLI" "found: 'python3 scripts/cli_vlm_server.py' offers Claude to the demo app" || true
command -v codex >/dev/null 2>&1 && info "Codex CLI" "found: 'python3 scripts/cli_vlm_server.py' offers GPT to the demo app" || true
if [ "$detector" = vlm ] && [ -z "${models:-}" ]; then
  bad "detector vlm" "VS_DETECTOR=vlm, but no VLM endpoint serves a model: using grounding_dino"
  detector=grounding_dino
fi
ok "pipeline" "detector $detector, tracker $tracker, compose files $COMPOSE_FILE"
[ "$mode" = check ] && exit 0

# --- 4. Images (first start only: ~30 min, ~15 GB) -----------------------------------------------
if ! dk image inspect vs-sim:jazzy >/dev/null 2>&1; then
  say "building the lab simulation image (first start, ~10 min)"
  dk compose build sim
fi
if ! dk image inspect vs-fm:jazzy >/dev/null 2>&1; then
  say "building our image with the foundation models (first start, ~20 min)"
  # Without CUDA the CPU build of PyTorch is enough (~0.2 GB instead of ~2.5 GB)
  if [ "$gpu" = nvidia ]; then dk compose build fm; else dk compose build --build-arg TORCH_INDEX=cpu fm; fi
fi

# --- 5. Simulation (headless; the web GUI shows the robot and the camera) -------------------------
stop_all
say "starting the simulation"
dk compose run -d --name vs-lab "$sim" bash -lc \
  "ros2 launch vs_sim vs_sim.launch.py target:=red_can gazebo_gui:=false image_view:=false camera_rate:=10 > /tmp/launch.log 2>&1" >/dev/null
until dk exec vs-lab test -f /tmp/launch.log 2>/dev/null; do sleep 1; done
# Waits for the controllers and repairs a spawner that gave up on a slow first start
dk exec vs-lab bash -c "source /opt/ros/jazzy/setup.bash && source /ws/install/setup.bash && python3 /ws/student/src/vs_bringup/scripts/ensure_controllers.py" ||
  die "the robot controllers did not come up; log: docker exec vs-lab cat /tmp/launch.log"

# --- 6. Perception + IBVS ------------------------------------------------------------------------
say "starting perception ($detector + $tracker) and the IBVS controller (first start downloads the model weights)"
dk compose run -d --name vs-fm "${fm_env[@]}" "$fm" bash -lc \
  "cd /ws/student && colcon build --symlink-install && source install/setup.bash && exec ros2 launch vs_bringup servo.launch.py detector:=$detector tracker:=$tracker detector_period:=$period detect_on_loss:=true" >/dev/null
until dk logs vs-fm 2>&1 | grep -q -E 'models ready|process has died'; do
  dk ps -q -f name=vs-fm | grep -q . || break  # container gone (build error)
  sleep 3
done
dk logs vs-fm 2>&1 | grep -q 'models ready' || { dk logs --tail 40 vs-fm; die "perception did not start"; }
# The controller node may not be discoverable yet right after "models ready": retry for 60 s
for kv in "${ibvs_timeouts[@]}"; do
  for _ in $(seq 30); do
    dk exec vs-fm bash -c "source /opt/ros/jazzy/setup.bash && source /ws/student/install/setup.bash && ros2 param set /ibvs_node ${kv%=*} ${kv#*=}" 2>/dev/null |
      grep -q successful && break
    sleep 2
  done
done

dk compose up -d foxglove lichtblick >/dev/null
# Demo app (marimo, notebooks/demo.py): the pipeline step by step with buttons, live on the same stack
dk compose run -d --name vs-marimo --no-deps "${fm_env[@]}" -v "$PWD/notebooks:/ws/notebooks" "$fm" bash -lc \
  'source /ws/student/install/setup.bash && cd /ws/notebooks && exec $VS_PYTHON -m marimo run demo.py --host 127.0.0.1 --port 2718 --headless --no-token' >/dev/null
gui='http://localhost:8081/?ds=foxglove-websocket&ds.url=ws://localhost:8766'
app='http://localhost:2718'
for _ in $(seq 60); do curl -s -o /dev/null "$app" && break; sleep 1; done
curl -s -o /dev/null "$app" ||
  { dk logs --tail 15 vs-marimo; echo "  the demo app did not start (above); the evaluation runs without it"; }
# Open both where a browser is at hand (Windows host under WSL, desktop session on Linux)
if [ -z "${VS_NO_BROWSER:-}" ]; then
  for url in "$gui" "$app"; do
    if command -v cmd.exe >/dev/null 2>&1; then cmd.exe /c start "" "$url" >/dev/null 2>&1 || true
    elif [ -n "${DISPLAY:-}" ] && command -v xdg-open >/dev/null 2>&1; then xdg-open "$url" >/dev/null 2>&1 || true; fi
  done
fi

# --- 7. Automatic evaluation ---------------------------------------------------------------------
if [ "$mode" = demo ]; then
  say "short evaluation: red can and blue box from start configuration 1 (watch it in the web GUI)"
  args=(--targets red_can blue_box --starts 1 --label quickstart)
  # A detection takes ~5 s on the CPU instead of ~0.5 s: more time per run there
  [ "$gpu" = nvidia ] || args+=(--timeout 180 --feature-timeout 1.5 --ibvs-param lost_timeout=6.0)
else
  say "full evaluation: 4 targets x 8 start configurations (~40 min on a GPU, longer on the CPU)"
  args=(--label full)
  [ "$gpu" = nvidia ] || args+=(--timeout 180 --feature-timeout 1.5 --ibvs-param lost_timeout=6.0)
fi
ros_env='source /opt/ros/jazzy/setup.bash && source /ws/install/setup.bash && source /ws/student/install/setup.bash'
out=$(dk exec vs-fm bash -c "$ros_env && ros2 run vs_evaluation run_eval ${args[*]}" | tee /dev/stderr |
      sed -n 's/^results in //p' | tail -1)
[ -n "$out" ] || die "the evaluation stopped without results; perception log: docker logs vs-fm"

say "metrics and plots"
dk exec vs-fm bash -c "$ros_env && ros2 run vs_evaluation plot_eval $out"

# --- 8. Live demo backend --------------------------------------------------------------------------
# Runs, model switches and disturbances for the bar in the web GUI and the demo app alike
# (vs_evaluation/demo_server.py). Started after the evaluation, which moves the robot itself.
say "starting the live demo backend (bar in the web GUI, demo app)"
vlm_env=()
[ -n "${VS_VLM_URL:-}" ] && vlm_env=(-e "VS_VLM_URL=$VS_VLM_URL")
dk compose run -d --name vs-demo --no-deps "${fm_env[@]}" "${vlm_env[@]}" "$fm" bash -lc \
  'source /ws/student/install/setup.bash && exec $VS_PYTHON -u -m vs_evaluation.demo_server' >/dev/null
for _ in $(seq 60); do dk logs vs-demo 2>&1 | grep -q -E 'demo server ready|Traceback' && break; sleep 2; done
dk logs vs-demo 2>&1 | grep -q 'demo server ready' ||
  { dk logs --tail 15 vs-demo; echo "  the live demo backend did not start (above); the results are complete"; }

say "done"
echo "results:     data/eval/${out##*/}/ (summary.csv, runs/ time series, plots/)"
echo "web GUI:     $gui"
echo "demo app:    $app"
echo "stop with:   ./start.sh stop"

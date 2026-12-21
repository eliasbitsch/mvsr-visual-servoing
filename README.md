# MVSR Lab – Visual Servoing with Foundation Models

A UR5e with a wrist camera in the lab simulation (Gazebo Harmonic, ROS 2 Jazzy). A foundation
model finds the target from a text prompt ("red can"), a tracker follows it on every frame, and an
image-based visual servoing (IBVS) controller drives the camera into the reference pose above it.
Team plan and FM assignment: [docs/PLAN.md](docs/PLAN.md). The lab simulation itself, its
targets, start configurations and ground truth: [docs/LAB_SIM.md](docs/LAB_SIM.md).

Group C: Elias Bitsch, Philip Stix, Jiayi Zhou · Track: FM

## Quick start: one script, everything else is automatic

**Windows 10/11:** double-click `start.bat`

**Ubuntu 24.04:** open a terminal in this folder and run `bash start.sh`

That is all. There is nothing to configure, and no GPU, account, API key or subscription is
needed. You need an internet connection, about 25 GB of free disk space and administrator (`sudo`)
rights, because Docker is installed if it is missing.

The script then does the following on its own:

1. Checks the computer and picks the setup that fits (see the table below).
2. Builds the Docker images. This happens only on the first start and takes about 30 minutes.
3. Starts the simulation, the foundation model and the controller.
4. Opens two pages in the browser: the web GUI with robot, camera and plots, and the demo app.
5. Runs a short evaluation (red can and blue box) and prints success rate, final error and
   convergence time. The plots are saved in `data/eval/<date>_quickstart/plots/`.

When the script prints `done`, you can type your own prompt in the demo app and start a run there.

**Only on Windows without WSL2:** `start.bat` installs WSL2 with Ubuntu first. Windows then has to
be restarted once and asks for a new Linux user name and password. Double-click `start.bat` again
afterwards.

### Which hardware is used

The script detects this by itself.

| Computer | What happens |
|---|---|
| NVIDIA GPU | the models run on the GPU |
| AMD or Intel GPU | the models run on the CPU; on Ubuntu the GPU renders the simulation |
| no GPU | everything runs on the CPU: slower, about 5 s or more per detection |
| no Claude or ChatGPT subscription | no difference: Grounding DINO and SAM 2 run locally |
| with a local VLM, Claude or GPT | optional extra models, see [Attaching a VLM](#attaching-a-vlm-optional-local-models-claude-gpt) |

### Other commands

| | Windows | Ubuntu |
|---|---|---|
| Stop everything | `start.bat stop` | `bash start.sh stop` |
| Full evaluation, 4 targets x 8 start poses | `start.bat eval` | `bash start.sh eval` |
| Only check the computer, start nothing | `start.bat check` | `bash start.sh check` |

### If something does not work

- **A page did not open:** the web GUI is at
  <http://localhost:8081/?ds=foxglove-websocket&ds.url=ws://localhost:8766>, the demo app at
  <http://localhost:2718>.
- **The script stopped with an error:** the last lines say what is missing, for example disk space
  or internet. Run the same command again afterwards; finished steps are skipped.
- **The GPU causes problems:** use the CPU instead. Ubuntu: `VS_GPU_MODE=none bash start.sh`.
  Windows, in a command prompt in this folder: `set VS_GPU_MODE=none`, then `start.bat`.

Nothing below is needed to run the project. The following sections describe the parts one by one.

## What to find where

| | |
|---|---|
| Presentation | `docs/slides/final_presentation.pptx` |
| Demo video | `demo_video.mp4` (in the submission ZIP), also embedded in the presentation |
| Results | `data/eval/final_v3_quick/` and `notebooks/figures/` (in the submission ZIP), analysis in `notebooks/evaluation.ipynb` |
| Our code | `student_ws/src/` |

## 1. Layout

The repository is the lecturer's template, unchanged, plus our packages and Docker files:

```
Dockerfile, docker-compose.yml,      lecturer's lab simulation (image vs-sim:jazzy)
docker-compose.novnc.yml, vs_sim/,
docker/entrypoint.sh, docker/headless_test.sh, run_headless_test.sh
docker/Dockerfile.fm                 ours: PyTorch (CUDA), OpenCV 4.12, foundation models on top of vs-sim:jazzy
docker-compose.fm.yml                ours: fm / fm-nvidia (our stack), foxglove + lichtblick (web GUI), ollama (VLM server)
docker/lichtblick-layout.json        ours: default layout of the web GUI
docker-compose.wsl.yml               ours: GPU under Windows/WSL2 (Mesa d3d12, CUDA via /usr/lib/wsl)
student_ws/src/
  vs_interfaces/                     ObjectFeatures.msg
  vs_perception/                     detectors (FM plug-ins), trackers, mask refiners, perception node
  vs_control/                        IBVS law, hand-eye transform, differential kinematics, safety
  vs_bringup/                        launch files (servo, web GUI bridge) and parameters
  vs_evaluation/                     evaluation runner (all targets x start configurations, CSV)
docs/                                plan, lab simulation docs
scripts/                             helper scripts
```

## 2. Prerequisites

- **Windows 11:** NVIDIA driver on Windows, WSL2 with Ubuntu 24.04, Docker Engine installed
  *inside* that Ubuntu (not Docker Desktop). Run every command below in a WSL shell.
- **Ubuntu 24.04:** Docker Engine, NVIDIA driver and `nvidia-container-toolkit`. Run
  `xhost +local:docker` once per login so the simulation windows can open.

## 3. Setup

```bash
git clone https://github.com/eliasbitsch/mvsr-visual-servoing.git && cd mvsr-visual-servoing
cp .env.example .env            # keep the COMPOSE_FILE line for your machine
docker compose build sim        # lab simulation, ~10 min
docker compose build fm         # our stack on top of it, ~20 min, ~12 GB
```

## 4. Run

Three terminals in the repository folder. On Ubuntu with NVIDIA use `sim-nvidia` / `fm-nvidia`
instead of `sim` / `fm`.

```bash
# 1: lab simulation with Gazebo and the camera view
docker compose run --rm sim ros2 launch vs_sim vs_sim.launch.py target:=red_can camera_rate:=15

# 2: start perception + IBVS (builds student_ws on start)
docker compose run --rm fm

# 3: take the reference features at the reference pose, move to a start configuration, servo
docker compose run --rm sim ros2 run vs_sim go_to_start --target red_can --reference
docker compose run --rm fm ros2 service call /ibvs_node/capture_reference std_srvs/srv/Trigger
docker compose run --rm sim ros2 run vs_sim go_to_start --target red_can --start 1
docker compose run --rm fm ros2 service call /ibvs_node/start std_srvs/srv/Trigger
```

### Web GUI (Lichtblick)

```bash
docker compose up -d foxglove lichtblick     # bridge on ws://localhost:8766, GUI on :8081
```

Then open <http://localhost:8081/?ds=foxglove-websocket&ds.url=ws://localhost:8766>. The layout
(`docker/lichtblick-layout.json`) loads by default, in dark mode: the UR5e and the objects of the
lab world in 3D, the camera with the detection, plots of the image feature error, the ground-truth
pose error and the commanded camera velocity, a converged timeline, and buttons for *Capture
reference*, *Start servoing* and *Stop*. The right column shows the foundation model's side: the
image of its last call and a chat of every call (prompt, reasoning, raw answer, result). That chat
is a small Lichtblick extension: drag `docker/lichtblick-model-trace/vs.model-trace-1.4.1.foxe`
into the Lichtblick window once per browser (or user menu, *Extensions*, which accepts the
file too). The panel and the calls are latched, so a browser that connects later still shows the
last 20 calls. With the GUI the simulation can run with
`gazebo_gui:=false`. If an older layout shows up, delete the stored layout in Lichtblick (Layouts
tab) and reload. The bridge waits until the `fm` service has built `student_ws`, so start `fm`
first. Stop the GUI with `docker compose stop foxglove lichtblick`; nothing here starts on its own.

`camera_rate:=15` is enough for our perception (it handles about 12 frames per second) and halves
the rendering load. Add `gazebo_gui:=false` while working on the controller: the Gazebo window
alone costs about 1.4 CPU cores, the camera view still opens.

Under WSL keep the terminals open: WSL shuts its VM down when no WSL session is left, and the
containers then exit with code 255.

Stopping `fm` (Ctrl+C or `docker compose stop`) also stops the arm: the IBVS node sends zero joint
velocities on shutdown, since the lab's velocity controller would keep the last command.

### Detectors, trackers and yaw

The rotation about the optical axis is servoed only with a mask that has a defined principal
axis: use `tracker:=sam2` (CSRT gives a box without angle). Round objects (can, ball) look the
same under any rotation, so their yaw stays as it started; the answer of *Capture reference* says
whether yaw is servoed. A rectangle that is 180 deg off looks identical to the reference (start
configuration S7), so that ambiguity remains.

Other prompts and detectors go after the service name, for example
`docker compose run --rm fm ros2 launch vs_bringup servo.launch.py detector:=owlv2 prompt:="blue box"`.

| Argument | Default | Values |
|---|---|---|
| `detector` | `grounding_dino` | `grounding_dino`, `owlv2`, `yolo_world`, `vlm` |
| `prompt` | `red can` | any text; FM targets in the world: red can, blue box, green cup, yellow ball |
| `tracker` | `csrt` | `csrt`, `kcf`, `sam2` (mask, needed for yaw), `none` |
| `refiner` | `none` | `none`, `sam2` |
| `detector_period` | `1.0` | seconds between foundation model calls |
| `detect_on_loss` | `false` | `true` runs the detector only while no track exists (use with `tracker:=sam2`) |
| `auto_start` | `false` | `true` starts servoing once the target is seen |

Model weights are downloaded on first use into the `models` Docker volume.

### Vision-language models (Qwen3-VL, Gemma 4) via Ollama

```bash
docker compose --profile vlm up -d ollama
docker compose exec ollama ollama pull qwen3-vl:8b-instruct
docker compose run --rm fm ros2 launch vs_bringup servo.launch.py detector:=vlm detector_period:=2.0
```

The detector speaks the OpenAI-compatible chat API, so Ollama can be swapped for vLLM, llama.cpp
server or SGLang through `VS_VLM_URL`; the model is chosen with `VS_VLM_MODEL`. Models already
downloaded elsewhere can be copied into the volume: `scripts/import_ollama_models.sh <folder>`.
A VLM call takes 1–2 s, the tracker carries the control loop in between.

On some laptop GPUs (seen on an RTX 3080 Ti under WSL) llama.cpp's CUDA kernels crash
sporadically ("illegal memory access", HTTP 500 from Ollama). Then run Ollama natively on the
host with the Vulkan backend (`OLLAMA_LLM_LIBRARY=vulkan`, port 11434) and point
`VS_VLM_URL=http://localhost:11434/v1` at it; `scripts/run_campaign.py` uses that host Ollama.

**Adding a model:** step-by-step guide with a smoke test, demo, evaluation and notebook in
[docs/ADD_YOUR_MODEL.md](docs/ADD_YOUR_MODEL.md).

### Attaching a VLM (optional: local models, Claude, GPT)

Everything above runs without a VLM. `detector:=vlm` talks to any OpenAI-compatible endpoint
(`VS_VLM_URL`, default `http://localhost:11435/v1`). Before offering a VLM, the demo app asks
that endpoint which models it serves (`GET /models`) and lists only those; with no endpoint it
shows the detectors alone (Grounding DINO, OWLv2, YOLO-World, ...). Ways to attach one:

| Model | How |
|---|---|
| Qwen3-VL, Gemma 4 (local, NVIDIA GPU) | `docker compose --profile vlm up -d ollama`, then `docker compose exec ollama ollama pull qwen3-vl:8b-instruct` |
| Any local GGUF model | llama.cpp `llama-server --port 11435 -m <model.gguf> --mmproj <mmproj.gguf>` |
| Claude Opus 5.5 | needs a Claude subscription and the logged-in Claude CLI on the host: `python scripts/cli_vlm_server.py` serves it on port 11436, then `VS_VLM_URL=http://localhost:11436/v1` |
| GPT-6.3 Astra | needs a ChatGPT subscription and the logged-in Codex CLI, same server and port as Claude |

Then start with `VS_DETECTOR=vlm VS_VLM_URL=... ./start.sh`, or in the demo app pick the model
from the list.

### Live demo (marimo + Lichtblick)

```bash
scripts/demo.sh [detector] [tracker]      # WSL/Linux, default grounding_dino sam2
scripts/demo.sh stop
powershell -File scripts\demo.ps1         # Windows: also keeps WSL alive, opens both windows
```

Starts the simulation (headless), perception + IBVS, Lichtblick and the marimo app
`notebooks/demo.py` (http://localhost:2718). The app runs the pipeline step by step with
buttons (reference pose + detection, capture reference, start configuration, servo, safe-stop
test, occlusion and light), shows a live flowchart of the pipeline, the measurements of every run
and a session table; prompts come from presets or free text. A switch opens Gazebo's own window as
a client of the running server.

The model dropdown switches between the models of the final comparison at runtime: Grounding DINO
tiny / base, Qwen 4 35B-A3B and Gemma 4 E4B (local, llama.cpp), Claude Opus 5.5 and GPT-6.3 Astra
(cloud, through their CLIs). All VLMs go through `scripts/vlm_gateway.py` on the Windows host
(port 8010), which `demo.sh` starts: it launches llama-server with the requested model (one at a
time, the first load takes up to 2 min) or the CLI shim, and turns thinking on for Gemma 4.
*Unload local VLM* stops llama-server and frees VRAM and RAM; `demo.sh stop` also stops the
gateway.

For a laptop GPU the demo runs lighter than the evaluation: camera 10 Hz, 2 ms physics steps and
no shadows (set at runtime, the world file stays as given), perception throttled to 2 Hz while
idle and 5 Hz while servoing, controller tolerances 1.5 s / 3 s. `scripts/perf_check.sh` shows CPU
per container, GPU, real-time factor and topic rates, for bringing components up one at a time.

## 5. Evaluation

The evaluation script (assignment section 2.5) runs every target x start configuration on its own:
reference pose, `capture_reference`, start configuration, servoing until converged or timeout. The
ground truth is recorded for the metrics only.

```bash
docker compose run --rm fm ros2 run vs_evaluation run_eval --label dino_sam2
docker compose run --rm fm ros2 run vs_evaluation run_eval --targets red_can --starts 1 3 --timeout 40
```

Run it while the simulation and `fm` (with the tracker you want to evaluate) are up. Results go to
`data/eval/<time>_<label>/`:

| File | Content |
|---|---|
| `summary.csv` | one row per run: success, converged, convergence time (wall and simulation time), final position and rotation error (raw and with the target's symmetry), final feature error, real-time factor, outcome (converged, timeout, target lost, features stale, safety stop, tf error, not detected, no reference) and the controller's halt reason (`stop_reason`) |
| `runs/<target>_S<n>.csv` | time series: features, feature error, commanded camera twist, ground-truth pose error, camera pose |
| `config.json` | the arguments of the run |

Convergence time runs from the start until the error entered the controller's threshold; the
1 s hold the controller waits before reporting convergence is not included. Results recorded
before commit 779e806 included it and read about 1 s longer. Older `summary.csv` files get the
new columns (empty) when a block is resumed.

Success follows the state of the art (ViT-VS, IROS 2025; DMLVS): converged within the timeout
(60 s), and position and rotation error reduced by more than 90 % of the error at the start
(`--reduction`, defined in `vs_evaluation/error_metrics.py`). Round objects (can, cup, ball) have
no observable yaw, so their rotation error ignores it; the box is compared modulo 180 deg; the
rotation only counts where the start is turned. The end error itself is reported separately.

### Whole campaign in one go

`scripts/run_campaign.py` runs every block of `experiments/final.yaml` unattended (main
configuration, robustness, safe stop, inference time, the other localisation models), then the
offline benchmark and the notebook. It starts and restarts the containers itself, starts Ollama
or the CLI VLM shim only for the blocks that need them, restarts the sim when the Gazebo bridge
stalls, and stops everything when the host runs low on memory. Run it from WSL (or Linux) with
nothing else of the stack running:

```bash
python3 scripts/run_campaign.py experiments/final.yaml --smoke   # one short run per block first
python3 scripts/run_campaign.py experiments/final.yaml           # ~600 runs, about 6 h
```

Results go to `data/eval/final/<block>/`; the same command continues an interrupted campaign
(finished blocks have a `DONE` file).

The campaign is split into **chunks** that can run in separate sessions (`--chunk core`, then
`latency`, `local`, `cloud`, and finally `post` for the offline benchmark and the notebook):
`core` alone covers the required evaluation of section 2.5. `notebooks/evaluation.ipynb` reads this folder.

**Offline benchmark** (`python -m vs_evaluation.bench_detectors --campaign <folder>`): the saved
camera frames x all models x prompt formulations (category, attribute, synonym, indirect
description, absent object). The ground-truth box is the projected object geometry; output
`<campaign>/bench/results.csv` with IoU, correctness, false positives and latency per query.

**Cloud VLMs as detector** (Claude Opus 5.5, GPT-6-Astra) go through logged-in agent CLIs on
the host (`python scripts/cli_vlm_server.py`, OpenAI-compatible on port 11436): `claude-*`
models use the Claude Code CLI, `gpt-*` models the Codex CLI at medium reasoning effort.
`run_campaign.py` starts it on demand. Each call takes 7-10 s and counts against the
subscription (Opus: about 2.7 ct per call as API equivalent), so they are a comparison only.

### Robustness tests with their own scripts (WSL/Linux, start and stop the containers)

| Script | What it shows |
|---|---|
| `scripts/test_occlusion_redetect.sh [targets] [starts] [s] [gate_px] [area_step]` | a plate covers the whole target during servoing (`run_eval --occlusion 1 --occlusion-after 3 --occlude-for 5`), is removed again; the runner restarts servoing once perception has the target back. Columns `lost_after_s`, `drift_after_loss_m`, `redetect_time_s`. `gate_px` / `area_step` switch on the two guards of the perception node (`redetect_gate_px`, `sam2_max_area_step`, both off by default) |
| `scripts/test_spawner_recovery.sh [cpus\|none]` | CPU-limits the sim at start until the lab's controller spawners give up, then `ensure_controllers.py` repairs the controllers in place and the arm must move; `none` = normal start, no spawner may die |
| `scripts/test_clutter_scene.sh [targets] [starts] [detector]` | `run_eval --scene clutter`: six static Gazebo Fuel objects (three mugs, a drill, a red pot, a screwdriver) between the lab targets, spawned at runtime (`vs_evaluation/clutter.py`); optional extra, the graded evaluation stays in the lab world |
| `docker compose run --rm --no-deps -v "$PWD/scripts:/ws/scripts:ro" fm bash -lc '$VS_PYTHON /ws/scripts/repro_sam2_mask_prompt.py'` | Ultralytics SAM 2 mask-prompt bug (`update_memory`) and our fix in `trackers.py`, without the simulation |

`student_ws/src/vs_bringup/scripts/ensure_controllers.py` runs inside the sim container (no build
needed) and is what `demo.sh`, `eval_until_done.sh` and `run_campaign.py` now wait on instead of
grepping the launch log: it waits for the lab's spawners and repairs a controller one of them left
unloaded, unconfigured or inactive.

**Detector weights variant**: `detector_model:=IDEA-Research/grounding-dino-base` (launch argument
and runtime parameter); the perception node can also swap detectors at runtime by setting
`detector` / `detector_model`, which the demo's model dropdown uses.

## 6. Topics

| Topic | Type | Note |
|---|---|---|
| `/camera/image_raw`, `/camera/camera_info` | `sensor_msgs` | lab camera, 640x480 |
| `/vs/features` | `vs_interfaces/ObjectFeatures` | centroid, area, angle, box |
| `/vs/debug_image` | `sensor_msgs/Image` | detections drawn |
| `/ibvs_node/error`, `/ibvs_node/camera_twist`, `/ibvs_node/converged` | | for the evaluation |
| `/forward_velocity_controller/commands` | `std_msgs/Float64MultiArray` | joint velocities (control output) |
| `/ground_truth/*` | | lab ground truth, **evaluation only**, never used in control |

## 7. Sources and licences

- Lab simulation (`vs_sim`, Dockerfile, compose files): course material, TW-Robotics MVSR.
- Grounding DINO (IDEA-Research, Apache 2.0), OWLv2 (Google, Apache 2.0) via Hugging Face transformers.
- YOLO-World and SAM 2 wrappers: Ultralytics (AGPL-3.0); SAM 2 weights by Meta (Apache 2.0).
- Qwen3-VL (Alibaba, Apache 2.0) and Gemma 4 (Google, Apache 2.0) served by Ollama (MIT).
- SAM 3 (Meta, SAM licence, gated on Hugging Face), Florence-2 (Microsoft, MIT) via transformers.
- LocateAnything-3B (NVIDIA, non-commercial research licence), remote code from Hugging Face.
- YOLOE (Ultralytics, AGPL-3.0); Grounding DINO base (IDEA-Research, Apache 2.0).
- GPT-6-Astra (OpenAI) through the Codex CLI, as a comparison only.
- Opus 5.5 (Anthropic) through the agent CLI, as a comparison only.
- Lichtblick (web GUI, MPL-2.0), foxglove_bridge (MIT).
- Clutter scene (optional, `vs_evaluation/clutter.py`), from Gazebo Fuel: OpenRobotics
  "Cordless Drill" (CC0); Google Scanned Objects by Google Research (CC BY 4.0):
  Cole_Hardware_Mug_Classic_Blue, Room_Essentials_Mug_White_Yellow,
  ACE_Coffee_Mug_Kristen_16_oz_cup, Down_To_Earth_Orchid_Pot_Ceramic_Red,
  Craftsman_Grip_Screwdriver_Phillips_Cushion, Cole_Hardware_Hammer_Black.
- IBVS features: O. Tahri, F. Chaumette, "Point-based and region-based image moments for visual
  servoing of planar objects", IEEE T-RO 2005.

# Add your model to the pipeline

This guide is for adding a localisation model (detector or VLM) to the visual servoing
pipeline and getting it into every table, figure and the live demo. It takes five steps; each
step has a check, so you know it worked before you go on.

The model is the **sensor** only: it gets one camera image plus a text prompt and returns
boxes. SAM 2 then tracks the box and IBVS servos on it. You never touch the controller.

```
camera image + "blue box"  ->  your model  ->  boxes  ->  SAM 2 tracker  ->  IBVS  ->  robot
```

## Status of the team models (11.12.2026)

| Model | Owner | Adapter (1) | Smoke test (2) | Live demo (3) | Closed loop (4) | Benchmark (4) | Notebook (5) |
|---|---|---|---|---|---|---|---|
| YOLO-World | Philip | file exists | to do | to do | to do | to do | line exists, no data |
| OWLv2 | Jiayi | file exists | to do | in dropdown | to do | done (104 queries) | line exists, no closed-loop data |
| Florence-2 | Jiayi | file exists | to do | to do | to do | to do | line exists, no data |

The adapter files are a starting point, not tested on the robot: check them in step 2 and change
whatever your model needs. Then go through steps 3 to 5.

All commands run in WSL (or Linux) from the repository root, with the images built as in the
README (`docker compose build`).

**Before you start:** pull `main`. `data/eval/final_v2_quick/` holds the results of every other
model: the notebook (step 5) compares yours against them, and the campaign of step 4 adds your
blocks to it. Commit your new blocks there too, so everyone sees them. The walkthrough video is
in the release
[tutorial-2026-12-11](https://github.com/eliasbitsch/mvsr-visual-servoing/releases/tag/tutorial-2026-12-11).

## 1. Write the adapter (one file)

Create `student_ws/src/vs_perception/vs_perception/detectors/<name>.py`. The whole contract is
two methods:

```python
import numpy as np

from vs_perception.detectors.base import Detection, Detector, register_detector


@register_detector('my_model')          # the name you use everywhere else
class MyModel(Detector):
    """One line: what the model is, licence, where the weights come from."""

    def load(self):
        # Heavy imports and the weight download go here, not at the top of the file
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        model_id = self.options.get('model_id', 'org/model-name')
        self._processor = AutoProcessor.from_pretrained(model_id)
        self._model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.device)

    def detect(self, image_rgb, prompt):
        # image_rgb: HxWx3 uint8 numpy array; prompt: e.g. "blue box"
        # Return every box above self.score_threshold, in pixels (x_min, y_min, x_max, y_max)
        boxes, scores = ...  # run your model here
        return [Detection(tuple(map(float, b)), float(s), prompt)
                for b, s in zip(boxes, scores) if s >= self.score_threshold]
```

Then add the module to the import line in
`student_ws/src/vs_perception/vs_perception/detectors/__init__.py`.

- `self.device` is already resolved (`cuda` if there is a GPU, else `cpu`).
- Options from the launch file or `--opt key=value` arrive in `self.options`.
- If your model has no confidence score, return 1.0 (as Florence-2 does).
- New Python packages go into the `pip install` line of `docker/Dockerfile.fm` (pin the version
  in `docker/constraints.txt`), then `docker compose build fm`.

Tested example to copy from: `grounding_dino.py` (Hugging Face transformers, used in every
closed-loop run). `vlm.py` shows the same contract for a vision-language model behind an HTTP API.

## 2. Smoke test on one image (no robot, about 1 minute)

```bash
docker compose run --rm --no-deps -v "$PWD:/repo" fm bash -lc \
  '$VS_PYTHON /repo/scripts/try_detector.py grounding_dino "blue box"'
```

It runs the model on `docs/sample_frame.png` (red can, green cup, blue box, yellow ball) and
prints:

```
loading grounding_dino on cuda ...
"blue box": 1 box(es) in 0.79 s
  score 0.85  box (187, 238)-(307, 328)  label "blue box"
image with boxes: /repo/data/try_grounding_dino.png
```

**Check:** open `data/try_<name>.png`; the box sits on the blue box (around x 190-305, y 240-325).
Then try a trap: `"red box"` (there is a red can and a blue box, but no red box). A good model
returns nothing. Grounding DINO returns the red can (0.79) and the blue box (0.52): it matches
the words one by one, which is exactly what the hard prompts in step 4 measure. If the box is
wrong here, it will be wrong on the robot.

## 3. Try it live in the demo (optional, the fun part)

Add one line to the model dropdown in `notebooks/demo.py` (search for `model_choice`):

```python
'My model': ('my_model', ''),
```

Start the demo (`bash scripts/demo.sh`), open `http://localhost:2718`. In **Advanced**, pick
your model, press **load model**, then press **1 reference pose + detect**. Lichtblick
(`http://localhost:8081`) shows the robot and camera, and the model chat on the right shows
every call to your model. The walkthrough video shows the same steps with Grounding DINO.

**Check:** the chat says `target found` and the camera panel draws the box on the target.

## 4. Run the evaluation

Stop the demo first (the campaign starts its own containers).

**Closed loop** (the robot servos from several start poses, about 30-45 min per model). Every
model has two blocks in `experiments/final.yaml`: `det_<name>` (plain prompts such as "blue box")
and `hard_<name>` (descriptions without name or colour, and traps). The three team models are
already there, in the chunk `team`:

```bash
# only your two blocks
python3 scripts/run_campaign.py experiments/final.yaml --name final_v2 --quick \
  --blocks det_yolo_world hard_yolo_world --no-post
```

For a new model, copy two existing blocks and change the detector name:

```yaml
  det_my_model: {launch: {detector: my_model}}
  hard_my_model:
    launch: {detector: my_model}
    eval: {prompt_set: hard, starts: [1, 4, 7]}
```

An interrupted run continues where it stopped: run the same command again. Results go to
`data/eval/final_v2_quick/<block>/summary.csv`, one row per run.

**Offline benchmark** (saved camera frames x prompt wordings, no robot, a few minutes):

```bash
docker compose run --rm --no-deps -v "$PWD:/repo" fm bash -lc \
  'source /ws/student/install/setup.bash && $VS_PYTHON -m vs_evaluation.bench_detectors \
   --campaign /root/vs_data/eval/final_v2_quick --detectors yolo_world'
```

A new model needs a key in `DETECTORS` of
`student_ws/src/vs_evaluation/vs_evaluation/bench_detectors.py` first (`'my_model': {}`).
Models that already have results are skipped.

**Check:** `summary.csv` has rows for your blocks; `bench/results.csv` has rows with your key.

## 5. Show it in the notebook

Open `notebooks/evaluation.ipynb`. The configuration cell under "0. Add your model" holds one
dictionary, `MODELS`. The team models are already in it; a new model is one more line:

```python
'My model': dict(plain='det_my_model', hard='hard_my_model', bench='my_model'),
```

Add a row to `docs/model_params.csv` (count the parameters with
`docker compose run --rm --no-deps -v "$PWD:/repo" fm bash -lc '$VS_PYTHON /repo/scripts/count_params.py'`),
then run all cells with `VS_CAMPAIGN=final_v2_quick`. A model without data yet is skipped, so the
notebook always runs.

**Check:** your model shows up in the hard-prompt table (section 6a), the benchmark figures and
the parameter table.

## If something goes wrong

| Symptom | Cause and fix |
|---|---|
| `unknown detector "x", available: ...` | module not imported in `detectors/__init__.py` |
| smoke test finds nothing | threshold too high for this model (`--threshold 0.1`; YOLO-World scores are low) |
| benchmark rows missing after a run | more than 25 % of the calls failed, so nothing was written: look at the error in the log, fix it, run again |
| campaign block stays "no answer" | the model needs longer than the timeout: add `eval: {timeout: 90}` to the block |
| out of GPU memory | smoke test with `--device cpu`; in the demo, press **unload local VLM** first |

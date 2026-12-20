# Evaluation log: problems, fixes, findings

Running log of the evaluation after the intermediate presentation (10.12.2026). Each entry:
what we saw, why it happened, what we changed, and what we learned from it. Newest at the bottom.

Feedback from the intermediate presentation (10.12.):

1. Gemma: the plots disagree, "description not solved" in one, solved in another.
2. Put occlusion (grey plate) and lighting back into the evaluation.
3. Give the parameter count of every model (estimate it for the cloud models) and measure the
   processing time.
4. Research standard metrics and evaluation pitfalls used for comparing such models.
5. New objects are allowed after all, e.g. a transparent water bottle.

---

## 1. Gemma contradiction: timeouts were counted as answers

**Observed.** In the offline benchmark (still images), Gemma 4 E4B finds "the object with the
colour of a ripe tomato" in 4 of 4 images and "the flat rectangular object" in 3 of 4. In the
closed-loop hard runs, the same prompts were listed as failures ("no reference", "not detected").
For the traps it was the other way round: the benchmark has Gemma returning a box for 94 % of
the trap prompts, the closed loop counted 2 of 4 traps as "correctly ignored".

**Cause.** Three faults in `run_eval.py`, none in the model:

- *"no reference" was booked against the harder prompt.* A hard run first detects the target
  at the reference pose with the standard prompt ("red can"); only then is the harder prompt
  tried from the start pose. That first detection had a fixed 30 s limit. Gemma needs about
  10 s per call (plus model loading at the start of a block), so it often ran out of time. The
  description prompt was then never sent, yet its row said "failed".
- *A timeout counted as "nothing found".* At the start pose the runner waited a fixed 40 s. If
  nothing was tracked by then, a trap was booked as "correctly ignored" and a description as
  "not detected". For a slow model that is a timeout, not an answer. The same rule turned
  Astra's HTTP 502 errors (usage limit) into "correctly ignored".
- *Different wording.* The benchmark asked for "the round object that can roll", the closed
  loop for "the object that can roll".

**Fix** (`run_eval.py`, `wait_decision`, `classify_answers`; test `test_answer_decision.py`):

- The runner now listens to the perception node's trace (`/vs/detector_trace`, one message
  per model call with prompt, chosen box or none, error).
- A wait ends with one of three decisions:
  - `found`: the target was tracked for 1 s.
  - `no target`: the model answered three times without a target and never with one. This is
    the model's own "no".
  - `no answer`: the 150 s ceiling ran out, or three calls failed.
- Fast detectors still decide in seconds; the ceiling only matters for slow models.
- `no answer` and a missing reference are kept as rows with success 0, but marked `valid = 0`
  and left out of the per-prompt rates. Before, they counted against the model.
- New column `model_answers` ("found/none/errors" per wait) makes every verdict traceable.
- Same wording as the benchmark: "the round object that can roll".

**Follow-up (22:45, first block with the new logic).** `hard_dino` worked as intended: the
descriptions were actually tried (3 of 4 solved, "the drinking vessel" went to the can), all
four traps were detected and servoed to. But `model_answers` showed 0/0/0 for some runs that
found the target: the first model call often finishes while the camera frame is being saved,
before the wait starts. Answers now count from the moment the prompt is set. Blocks from
`hard_dino_base` on carry the fix; the decisions of `hard_dino` are unaffected (all `found`).

**Second follow-up (23:15, `hard_gemma4_e4b_gguf`).** Two Gemma runs on the blue box ("the flat
rectangular object", trap "blue can") ended `no answer` although the model returned a box 32
and 28 times. Drawing the box onto the start image showed why: Gemma names the right object in
its reasoning, but its box sits about a third of the box width too far right. The tracker,
seeded with that offset box, never held the target for the required second, so the 150 s
ceiling ran out. That is not a missing answer: the model answered, and the result was unusable.
New fourth decision:
- `unstable`: timeout with at least two boxes from the model (and fewer than three failed
  calls). Outcome `detected, track did not hold` (trap: `false detection, track did not
  hold`), success 0, `valid = 1`, so it counts against the model.

The two Gemma rows were relabelled from their `model_answers` column
(`summary.csv.before_unstable_rule` keeps the original). No other block had such a row. The
remaining Gemma failures stay as they are: "the drinking vessel" and the trap "green ball"
have no reference, because Gemma does not find the green cup even with the plain prompt
"green cup" (three answers without a target), so the harder prompt was never tried.

**Learned.** A timeout must never be read as an answer. With models that differ in speed by a
factor of ten (DINO ~1 s, Gemma ~10 s per call), a fixed wait favours the fast model in the
detection rates and the slow one in the trap rates. Log what the model actually answered.

---

## 2. Occlusion and lighting back in

**Done.** The robustness blocks of `experiments/final.yaml` ran again in campaign
`final_v2_quick` (Grounding DINO tiny + SAM 2, start pose S1, all four objects):
grey plate covering 20 % / 40 % of the object, placed before the run or 2 s into it, and both
lights at 30 % / 150 %.

| block | success | converged | median final error | outcome |
|---|---|---|---|---|
| baseline | 4/4 | 4/4 | 4.1 mm | converged |
| occlusion 20 % | 0/4 | 4/4 | 18.9 mm | converged, outside 5 mm |
| occlusion 20 %, after 2 s | 0/4 | 4/4 | 18.1 mm | converged, outside 5 mm |
| occlusion 40 % | 0/4 | 4/4 | 84.7 mm | wrong object |
| occlusion 40 %, after 2 s | 0/4 | 4/4 | 58.8 mm | wrong object |
| light 30 % | 4/4 | 4/4 | 3.6 mm | converged |
| light 150 % | 4/4 | 4/4 | 3.9 mm | converged |

The smoke runs of 17.11. show the same pattern (17-20 mm at 20 %, 60-124 mm at 40 %), so this
is not a regression.

**Why occlusion fails although the loop converges.** At the end of every occluded run the
image feature error is about zero (|e_area| < 0.003): the controller did its job. The pose
error lies almost entirely along the optical axis: 14-22 mm in z at 20 % occlusion, 59 mm for
cup and ball at 40 %. The plate hides part of the object, SAM 2 segments only the visible part,
so the mask area shrinks. Our features are centroid, area and orientation of the mask, and the
area stands for the distance. IBVS therefore moves closer until the visible part has the area
of the whole object in the reference image. At 40 % the centroid shifts as well, and for box
and can (xy offsets of 47 mm and 120 mm) the track ended on a neighbouring object.

**Learned.**
- "Converged" is not "arrived". Only the ground truth shows the error; the robot cannot see it.
  This is why the evaluation reports both and why success requires the 5 mm / 2 deg tolerance.
- Whole-object features cannot tell "partly hidden" from "farther away". Options, none
  implemented yet: freeze the area (depth) degree of freedom when the area drops suddenly while
  the box size stays; amodal segmentation (predict the hidden part); point features that stay
  on the visible part; a depth sensor.
- Lighting between 30 % and 150 % does not matter to DINO + SAM 2 in this scene (4/4 each,
  3.6-3.9 mm). Both are trained on photos with far larger brightness changes.

---

## 3. Parameter counts: counted, not copied

**Done.** `docs/model_params.csv`. Local models counted from the weight files we actually run
(`scripts/count_params.py` for the Hugging Face models and SAM 2, `scripts/count_gguf_params.py`
for the two GGUF VLMs). Cloud models: providers publish nothing, so only a marked estimate.

| model | parameters | note |
|---|---|---|
| Grounding DINO tiny | 172 M | detector |
| Grounding DINO base | 232 M | detector |
| OWLv2 base | 155 M | detector |
| SAM 2.1 tiny | 39 M | tracker between model calls |
| Gemma 4 E4B | 4.7 B | + 2.8 B per-layer embedding table, + 0.48 B vision encoder; 4-bit |
| Qwen 4 35B-A3B | 36 B, 3.9 B active | 8 of 256 experts per token; + 20.5 B per-layer embedding table, + 0.45 B vision encoder; about 2-bit |
| Claude Opus 5.5 | ~3.5 T (our estimate) | not published; outside estimates for the Opus 4 generation 0.3-6 T (one API-probe study ~4 T); ~3.5 T would need ~3.5 TB of GPU memory at 8 bit per weight |
| GPT-6.2 Astra | ~3.5 T (our estimate) | not published; the vendor's most capable model, same class as Opus |
| GPT-6.2 Sol | not published | the vendor's mid-size model, used from 11.12. instead of Astra |

Units: M = million, B = billion, T = trillion (10^12). Counts below one billion are given in
millions, which reads more easily than 0.04 B.

**Problem on the way.** The first count of Qwen gave 56.4 B total and 24 B "active", which fits
neither "35B" nor "A3B". Two reasons: `GGUFReader.tensors[].shape` is the storage shape of a
quantized tensor (fixed by using `n_elements`), and the file holds a 20.5 B per-layer token
embedding table in a separate shard. That table is a lookup per layer and token, not a matrix
multiply, and the model name leaves it out: 56.4 - 20.5 = 35.9 B, and with 8 of 256 experts
3.9 B are multiplied per token.

**Learned.**
- "Parameters" needs a definition: total, without lookup tables, active per token. For memory
  the total counts. The active count alone does not set the speed here: Qwen 4 (3.9 B active)
  took 6.0 s per call, Gemma 4 E4B (4.7 B) 3.8 s (stage timing below).
- Quantization belongs in the same row. Our Qwen runs at about 2 bits per weight to fit the
  laptop GPU (16 GB, shared with SAM 2 and the detector), so its results are a lower bound for the full-precision model.
- The detectors are 20-30x smaller than the smallest VLM and still beat it on plain prompts.

**Processing time per stage** (`scripts/measure_pipeline.py`, passive probe on the live topics
during each hard-prompt block, wall clock; `data/eval/pipeline_timing.csv`). Medians:

| model + tracker | model call | tracker per frame | camera period | control period |
|---|---|---|---|---|
| Grounding DINO tiny + SAM 2 | 0.45 s | 119 ms | 111 ms | 33 ms |
| Grounding DINO base + SAM 2 | 0.46 s | 72 ms | 141 ms | 33 ms |
| Qwen 4 35B-A3B + SAM 2 | 6.0 s | 60 ms | 121 ms | 33 ms |
| Gemma 4 E4B + SAM 2 | 3.8 s | (no stable track) | 170 ms | (no servoing) |
| Claude Opus 5.5 + SAM 2 | 7.9 s | 135 ms | 130 ms | 34 ms |
| GPT-6.2 Astra + SAM 2 | 10.3 s | (mostly idle) | 148 ms | 33 ms |

Reading:
- The model is called once per target and again only after a loss; the control loop never
  waits for it. It runs at 50 Hz in simulation time; the 33 ms above are wall-clock time while
  the simulation ran at about 0.6x real time. Between calls SAM 2 follows the object at the camera rate
  (~110-170 ms per frame in wall time, ~10 Hz in sim time; the camera is the bottleneck, not the tracker).
- A slow model therefore costs time before the first motion (0.5 s vs. 4-10 s), not control
  quality. That is the main argument for "model as sensor, IBVS as controller".
- The cloud latencies include the network and the CLI shim; they are not comparable to a
  local GPU number as compute.
- Tracker medians near 0 (Gemma, Astra) mean the tracker had little to do in the measured
  window (no target, or waiting for the model), not that it is faster.

---

## 4. Hard prompts per model (`final_v2_quick`, start pose 1, valid rows only)

| model | descriptions solved | traps correctly ignored | note |
|---|---|---|---|
| Grounding DINO tiny | 3/4 | 0/4 | always boxes something |
| Grounding DINO base | 3/4 | 0/4 | same as tiny |
| Qwen 4 35B-A3B | 2/4 | 0/4 | ball converged just outside tolerance |
| Gemma 4 E4B | 1/3 | 0/3 | blue box: right object, offset box, track did not hold (entry 1); green cup not found even by name |
| LocateAnything-3B | 2/4 | 2/3 | added 11.12.; boxes the blue box for "blue can"; ball converged 5.8 mm off; "green ball" invalid (no reference for the cup) |
| Claude Opus 5.5 | 1/4 | 4/4 | can and ball converged at 5.2 / 5.4 mm, tolerance 5 mm |
| GPT-6.2 Astra | 3/4 | 2/4 | false boxes for "blue can" and "green ball" |

Findings:
- **"The drinking vessel" fails for every model, always to the red can.** The prompt is
  ambiguous: a drinks can is a drinking vessel too. This is the prompt-wording pitfall from
  entry 5 in our own data; the phrase should be "the cup" or "the object with a handle" in a
  rerun, and the result reported as ambiguity, not as model failure.
- **Detectors never say no.** Grounding DINO returns its best box for any phrase, so traps are
  0/4 by design. Only VLMs can reject, and they differ widely: Opus 4/4, Astra 2/4, Qwen and
  Gemma 0.
- Opus is the most cautious model: perfect on traps, but its boxes for two real targets ended
  just outside the 5 mm tolerance. Success depends on the tolerance; the final error is
  reported next to the rate for that reason.
- With one start pose per prompt these are counts, not rates; the full campaign (3 start
  poses) is needed before ranking models.

---

## 5. Research: standard metrics and evaluation pitfalls

**Detection with a text prompt** is called *referring expression comprehension* (REC). Its
standard metric on RefCOCO / RefCOCO+ / RefCOCOg is **Acc@0.5** (also Prec@0.5): the predicted
box counts as correct when its IoU with the ground truth exceeds 0.5. That is exactly our
benchmark's `correct` column, so our numbers can be named and read that way.
Newer work also reports Acc@0.75 / Acc@0.9 or the mean over 0.5-0.9, because LMMs often hit
the object with a loose box ([Revisiting REC evaluation, 2024](https://arxiv.org/html/2406.16866v1);
[Yu et al., Modeling Context in Referring Expressions](https://arxiv.org/pdf/1608.00272)).

**Prompts for objects that are not there** (our traps and negatives) have a standard too:
- Generalized REC (gRefCOCO) adds *no-target* expressions and measures **N-acc** = share of
  no-target expressions answered with no box, and **T-acc** = share of real targets not
  wrongly rejected. The authors warn that N-acc alone can be gamed by always answering "none"
  and recommend reporting both ([GREC, 2023](https://arxiv.org/pdf/2308.16182)).
  Our trap rate is an N-acc; our attribute rate (with a box) is the matching T-acc side.
- **POPE** tests object hallucination of VLMs with yes/no questions ("Is there a chair?"),
  balanced 50/50, with negatives drawn at random, from frequent objects and from objects that
  co-occur with what is there; reported as accuracy, precision, recall, F1 and yes-ratio
  ([Li et al., EMNLP 2023](https://arxiv.org/pdf/2305.10355)). Our traps correspond to the
  hardest, "adversarial" sampling: colour and noun each exist in the scene.

**Visual servoing** has no single benchmark. Since Gans, Hutchinson and Corke
([2003](https://faculty.cc.gatech.edu/~seth/ResPages/pdfs/GanHutCor03.pdf)) the usual set is:
success rate, final translation and rotation error, time (or steps) to convergence, and the
feature / velocity trajectories; recent learning-based work reports the median time and error
over the successful runs plus the success rate
([CNS, 2023](https://arxiv.org/pdf/2309.09047); [DFVS](https://arxiv.org/pdf/2003.03766)).
We report all of these.

**Pitfalls the literature names, and where we stand:**

| pitfall | source | us |
|---|---|---|
| Prompt wording changes the accuracy (up to 15 % for some prompts and models) | [Promptception](https://arxiv.org/html/2509.03986v1) | prompt levels (category to description) instead of one wording; still one wording per level |
| Small samples reorder models (resampled ~100-item subsets reorder leaderboards); even the colour of a visual marker in the image can change the ranking | [Visually Prompted Benchmarks Are Surprisingly Fragile](https://arxiv.org/html/2512.17875v2) | 4 objects x few views: report counts ("3/4"), add intervals, no rankings from single runs |
| N-acc alone rewards "always no" | [GREC](https://arxiv.org/pdf/2308.16182) | trap rate always shown next to the attribute rate |
| Timeouts / failed calls scored as answers | (our own finding, entry 1) | fixed: `valid` column, `no answer` outcome |
| Latency measured on a busy or throttled GPU | (our own) | GPU load logged before every campaign, cool-down between blocks |
| Quantized local vs. full cloud models | (our own, entry 3) | precision listed per model |

---

## 6. Benchmark: failed calls were scored as answers too

**Seen (23:40).** The offline benchmark for Astra (nominal images, 104 queries) reported
"correct by text 0.11". 92 of the 104 calls had returned HTTP 502 within 3 s (Astra's usage
limit after the live runs). `bench_detectors` caught the exception, stored an empty detection
list and scored the query: "not found" for real objects, "correctly rejected" for negatives and
traps. The same pitfall as entry 1, in the offline part. A second case in the same log: every
OWLv2 example-image query (16) failed with `'list' object has no attribute 'shape'` and was
scored "not found", so OWLv2's "correct by example image" read 0.00.

**Fixed.**
- A failed call writes no row. If more than 25 % of a detector's calls fail, it writes nothing
  at all, so the next run tries that detector again instead of skipping it as done.
- OWLv2: the image-guided post-processing needs `target_sizes` as a tensor (the text path
  accepts a list). Rerun on the same 104 nominal queries as the other models (a first rerun
  had picked frames from all conditions, so the common subset lost its negatives and traps):
  correct by example image 0.69 (was 0.00), by text 0.31, false boxes on traps 0.31.
- The 104 Astra rows were removed; Astra has no offline benchmark in `final_v2_quick` (its
  live runs, entries 4 and 5, are valid). Backup: `bench/results.before_error_fix.csv`.
- `run_campaign.py --no-post` skips benchmark and notebook, so a block can be added without
  sending a cloud model that is out of quota into the benchmark again.

**Learned.** Every place that turns a model call into a score needs the distinction
"answered" vs. "did not answer". Check the error lines of every log, not only the summary line.

---

## 7. New objects: transparent water bottle, metal can

**Setup.** `vs_evaluation/extra_objects.py` spawns two objects into the lab world at run time
(`run_eval --scene extended`), without touching the lab package:
- water bottle: transparent body, shoulder and neck (alpha 0.25), white cap, 0.23 m tall;
- metal can: PBR metal (metalness 0.9, roughness 0.2), same size as the red can.

A second instance of the lab's ground-truth node reads `config/targets_extended.yaml` (lab
targets plus the two new ones); the lab instance is muted by an unknown `active_target`, so
exactly one node publishes the ground truth. A test checks that the lab part of the file equals
the lab's `targets.yaml` and that the new objects keep their distance to the old ones.

**First block (`ext_plain_dino`, Grounding DINO + SAM 2, plain names).** The four lab objects
converged as before (3/4 within 5 mm, ball 5.4 mm), so the extended scene does not disturb the
setup. Both new objects failed, and both for perception reasons:
- "metal can": DINO boxes the red can (the noun wins over the material), already in the
  reference view; the arm converges in the image onto the wrong object, 0.25 m from the goal.
- "water bottle": seen from above the bottle is a white cap and a faint ring. DINO boxes the
  grey robot link at the image edge instead; servoing towards it drives the tool out of the
  workspace (safety stop).

**All blocks (start pose 1; the hard prompts take their reference from the plain name).**

| prompt | Grounding DINO | Qwen 4 35B-A3B | Claude Opus 5.5 |
|---|---|---|---|
| water bottle | safety stop (robot link boxed) | target lost (150 mm) | converged, 27 mm |
| the transparent object | target lost | target lost | converged, 12 mm |
| red bottle (trap) | false detection, lost | false detection, lost | false detection (the water bottle) |
| metal can | wrong object (reference) | wrong object (reference) | wrong object (reference) |
| the shiny metallic object | not counted (reference wrong) | not counted | not counted |
| metal box (trap) | not counted (reference wrong) | not counted | not counted (it did ignore the trap) |

Findings:
- **The transparent bottle is the hard case it was meant to be.** Only Opus finds it (the white
  cap with the faint ring); its runs converge on the right object but end 12-27 mm off. Same
  mechanism as under occlusion (entry 2): the mask covers the cap and part of the body, so the
  area-based depth is unreliable. Qwen finds the bottle at first but SAM 2 loses the
  transparent body while the arm moves; DINO boxes a grey robot link instead.
- **"Metal can": every model takes the red can.** All three put the reference at the same
  pixel, 246 px from the image centre, where the red can is. Seen from above, the metal can is
  a shiny disc that reads like a ball; the red can, with its visible side, reads as "can". The
  viewpoint matters as much as the material.
- **A wrong reference is invisible to IBVS.** When the reference already sits on the wrong
  object, servoing returns to the reference pose and "converges" (Qwen: 42 mm, counted as
  converged). Check added post hoc: at the reference pose the true target is at the image
  centre, so for runs whose image error went to zero the final centroid shows where the
  reference was. Six metal-can rows had it 246 px off. Plain prompt ("metal can"): relabelled
  `wrong object (reference)`, a counted failure. Harder prompts: the reference comes from the
  plain name, so the harder prompt was never really tested; those rows are `no reference (wrong
  object)`, not counted, like any other missing reference (`summary.csv.before_ref_check`
  keeps the original).
- **Fixed in the runner (11.12.):** right after the reference is captured, its centroid is
  checked against the image centre (limit 60 px; correct references were 5-20 px off). A wrong
  reference is recorded as above and the arm does not servo onto the wrong object.
- Opus boxes the water bottle for the trap "red bottle": on an object without colour the noun
  wins. (It did ignore "metal box", but that row has a wrong reference and is not counted.)

**Incident on the way (00:10).** The first Qwen block crashed once (trajectory timeout) and the
runner restarted only the simulation, not the perception container. The second ground-truth
instance from the crashed attempt kept running there and published its last pose next to the
new instance, so the recorded ground truth jumped between two values (visible as identical
final errors to five digits in every run of both Qwen blocks). Fixed: the runner kills any
leftover instance before starting its own and stops the whole process group at the end. Both
Qwen blocks were rerun; the invalid data is kept in `_invalid_stale_gt/`. The DINO and Opus
blocks each ran in a fresh container in one attempt and are clean (checked: no frozen values).

**Not done.** The offline benchmark has no images of the new objects yet (it is built from the
lab scene), so the new objects appear only in the closed loop. *(Done 11.12., see entry 11.)*

---

## 8. Clean-up of 11.12.

- **Parameters in readable units** (feedback): below one billion in millions (SAM 2: 39 M, not
  0.039 B). Cloud models get a marked estimate instead of a blank: Opus 5.5 and Astra ~3.5 T
  (Opus: outside estimates 0.3-6 T; ~3.5 T needs ~3.5 TB of GPU memory at 8 bit per weight).
- **GPT-6.2 Sol instead of Astra** for the next campaign (`det_sol62`, `hard_sol62`, bench
  `sol62`): Astra hit the subscription's usage limit twice; Sol is the vendor's mid-size model
  with several times more calls per window. The Astra results of `final_v2_quick` stay.
- **Wrong statements fixed in this log:** the control loop runs at 50 Hz in simulation time
  (the 33 ms are wall clock at ~0.6x real time, not "30 Hz"); the laptop GPU has 16 GB, not 12;
  Qwen is not faster per call than Gemma (6.0 s vs. 3.8 s), so the active parameter count alone
  does not predict latency.
- **Demo: models for this computer.** `vs_evaluation/model_advisor.py` reads the GPU
  (`nvidia-smi`, else PyTorch), lists the models that fit next to SAM 2 with parameters and VRAM,
  preselects DINO plus the largest local VLM that fits, downloads (Hugging Face cache or Ollama
  pull) and loads one on request. Figures for 4 GB come from the RTX 3050 runs. The demo's own
  model choices are unchanged.

## 9. Demo run failed from S2: two causes, both fixed (11.12.)

While recording the walkthrough video, the one-click demo run (blue box, Grounding DINO, start
S2 = 5 cm up and 30 deg about the optical axis) ended with 24-50 mm error, although `run_eval`
on the same stack converged from S2 to 2.6 mm and the November campaigns did too (0.6 mm).
The quick campaigns since then only start from S1, so nothing had caught it.

1. **Fresh detection at the start pose.** `demo.go_start` set the prompt again after the move.
   Grounding DINO returns an axis-aligned box of the rotated object, SAM 2 builds a new mask from
   it, and that mask no longer matches the reference mask: IBVS converges in the image
   (feature error 0.004) but 36-50 mm off. `run_eval` never re-detects at the start; the demo now
   does the same and keeps the track (detect_on_loss still re-detects if it is lost).
2. **Arm jumps back after `stop`.** The time series of a "failed" run showed 1.0 mm at
   convergence, then the camera back at the start pose (z 0.351 -> 0.400 m) right after `stop`.
   The lab's `scaled_joint_trajectory_controller` has
   `set_last_command_interface_value_as_state_on_activation: true` (ros2_control default): when
   `stop` re-activates it, it takes its last position command (the start pose of the move before
   servoing) as hold point and drives there. `ibvs_node` now sets this parameter to false at
   runtime before each start (`hold_on_activation`), the lab's `controllers.yaml` is unchanged.
   Demo and `run_eval` also read the final pose before `stop` now.

Check: three demo runs from S2 after the fix: 1.07, 0.93, 0.99 mm (before: 41, 17.5, 0.9 mm).
The campaign results are not affected: no converged-but-failed row in `final_v2_quick` has the
S1 offset (99 mm) as its error; `run_eval` read the pose right after `stop`, before the jump.

## 10. Demo: model chat live during a run, outcome judged before redrawing (11.12.)

Found while recording the walkthrough video, which checks both chats automatically:

- **The notebook chat stood still during a Run.** marimo cannot redraw a cell while another
  cell runs, so the 2 s refresh waited for the whole Run: Lichtblick showed the call of
  11:00:37, the notebook still the one of 10:58:46. The chat is now served by a small web
  server in the kernel (`Demo.serve_trace`, port 2719) and shown as an iframe that polls every
  second. Check in the recording: newest call identical in both chats mid-run and at the end
  (time, prompt, scores, box).
- **Clock.** The notebook printed UTC, Lichtblick local time for the same call: `TZ` is now set
  in the fm service (container in local time).
- **Converging runs judged 'target lost'.** With browser recording and Gazebo on the same
  laptop, one redraw of the run's live plot took about 3 s, and the "controller gave up" check
  (no error message for 3.5 s) ran after the redraw. It now runs right after taking in the
  messages. Before: 0.72 mm and 0.88 mm, both marked failed; after: 0.7 mm, success.

---

## 11. Review and follow-up of 11.12. (Philip)

Campaign `local_4gb` (RTX 3050 Ti 4 GB, Grounding DINO + SAM 2 only, start poses 1, 4, 7,
13 blocks, 174 runs, no failed attempts) plus the DINO offline benchmark including the extended
scene. Config: `experiments/local_4gb.yaml`. The VLM blocks run on Elias' machine (see end).

**Review findings (fixed, with tests).**
- `bench_detectors`: the list of failed model loads was overwritten by an integer counter of the
  same name, so a load failure crashed the summary instead of being reported. Split into
  `not_loaded` / `failed_calls`; the benchmark now also resumes per query, not per detector.
- `run_campaign`: bench groups started the Claude CLI shim even for local-only detectors; now only
  when a cloud detector is in the group.
- `run_eval`: when no feature was available after the reference capture, the reference check was
  skipped silently; it now prints `reference not checked`.
- Entry 5: Promptception (2509.03986) supports "wording changes accuracy"; 2512.17875 supports
  "small samples reorder models" (visual markers, not text wording). Citations moved accordingly.
- Open: entries 1/2 say Gemma takes ~10 s per call, entry 3 measures a 3.8 s median. Both may be
  right (first calls with model loading vs. steady state); Elias to check against his data.

**Occlusion countermeasure: enclosing circle for round targets.** Entry 2 showed that the grey
plate shrinks the mask, the area feature reads "too far", and IBVS drives closer (19-85 mm).
For round targets (can, cup, ball, bottle, metal can; `symmetry: round`) the features now come
from the smallest circle enclosing the mask outline (`features.from_mask_circle`, perception
parameter `feature_shape`, `run_eval --features circle`). The circle is exact while the visible
part still contains more than half of the outline; beyond that it degrades gracefully (60 %
hidden: ~96 % of the true area, 80 %: < 70 %; `test/test_features.py`). The box keeps the
moments (a rectangle is not a circle), so its rows are a built-in control.

Final position error, round targets (can, cup, ball) x 3 start poses:

| condition | moments (before) | circle (new) |
|---|---|---|
| no occlusion | 9/9 converged, 3.2-5.2 mm | 9/9, 3.4-5.0 mm |
| 20 % from the start | 0/9 within 5 mm (12-18 mm; can S4/S7 wrong object) | 7/9, 3.6-4.3 mm (can S4/S7 wrong object) |
| 20 % mid-run | 0/9 (12.7-18.0 mm) | 9/9, 2.8-4.5 mm |
| 40 % mid-run | 0/9 (57-60 mm) | 9/9, 2.3-3.4 mm |
| 40 % from the start | 0/9 (56-127 mm, 2 lost) | 5/9 (ball 3/3, cup 2/3, can 0/3) |
| box (control, moments in both) | 22-23 mm (20 %), 64 mm (40 % mid) | identical |

Findings:
- **The circle removes the occlusion bias whenever the target was seen whole once or is hidden
  less than half.** Mid-run occlusion is fully compensated (18/18), 20 % from the start too,
  except where the detector already picks the wrong object.
- **Limit: the red can at 40 % from the start.** Seen from the start poses the plate covers more
  than half of the can (parallax: the plate is above the can, the camera is oblique), and DINO
  boxes another object; no feature choice repairs a wrong detection. The two 20 % can failures
  from S4/S7 are the same mechanism.
- **The circle changes nothing without occlusion** (same errors, same times), so the circle can be
  the default for round targets.
- **Label pitfall, fixed.** The moments rows at 40 % were labelled `wrong object` although the
  mask was on the right object: the label fired on any converged run more than 50 mm off
  (`WRONG_OBJECT_DIST`). The ground truth separates the two cases cleanly: depth-biased runs end
  9-15 mm sideways and 56-62 mm in height, runs on another object 48-150 mm sideways. New rule
  (`converged_label`, test in `test_answer_decision.py`): more than 50 mm off and at most 30 mm
  sideways is `converged, depth error`; the summary gets the column `final_lateral_err_m`.
  Relabelled post hoc in `local_4gb` (19 rows: 40 % mid-run 12, 40 % from the start 4, box in
  the circle block 3; originals in `summary.csv.before_depth_label`). Not a success either way:
  both are outside the 5 mm tolerance.
- **Circle stays opt-in (`--features circle`), not the default.** It costs nothing without
  occlusion, but `final.yaml` is half run: switching the default would change every block still
  to come (main, hard, extended, gain study) against blocks already run with moments, and mix
  two feature definitions in one campaign without a block name saying so. Proposal for the final
  system after this campaign: circle for round targets everywhere.

**Unambiguous cup description.** "The drinking vessel" also fits the can (entry 4), so it is
retired as `ambiguous` (`RETIRED_PROMPTS`, notebook and benchmark exclude it) and replaced by
"the object with the colour of fresh grass", built like the can's "colour of a ripe tomato".
DINO: closed loop 0/3 (wrong object, 125-157 mm), benchmark 4/16 nominal, 2/11 extended; the
tomato prompt is 13/14. Now the failure is the model's (DINO does not map "fresh grass" to
green), not the prompt's. The VLM results with the new wording are still missing.

**Hard prompts, DINO, 3 start poses.** Descriptions 9/12 (can, box, ball within 5 mm; cup as
above). Traps 0/12 ignored: DINO always boxes something (as in entry 4).

**Extended scene, DINO, 3 start poses.** The four lab objects 12/12 converged (2.0-5.6 mm).
Water bottle 0/3 and metal can 0/3, all `wrong object (reference)`; the hard prompts and traps
for both are therefore `no reference`, not counted. Same as entry 7, now from three poses.

**Benchmark with the new objects** (frames from `ext_plain_dino`, Acc@IoU 0.5 of the top box):

| condition | category | synonym | attribute | description | traps / negatives ignored |
|---|---|---|---|---|---|
| nominal (lab) | 0.65 | 1.00 | 1.00 | 0.66 | 0 / 0 |
| extended scene | 0.58 | 0.92 | 0.96 | 0.60 | 0 / 0 |
| occlusion 40 % | 0.17 | 0.75 | 0.50 | 0.17 | 0 / 0 |

- Water bottle: 0/8 at every level; DINO never boxes the transparent bottle.
- **Metal can: the viewpoint decides.** In the oblique start frames DINO's top box for "metal
  can" is the metal can (5/5, IoU 0.98), but in the top-down reference view it is the red can
  (closed loop 0/3). From above, the metal can is a shiny disc; from the side it is a can. The
  benchmark alone would rate "metal can" as solved: offline accuracy on start frames does not
  predict the closed loop when the reference view differs.

**To run on Elias' machine (16 GB):** in `experiments/final.yaml`, chunk `occlusion` (moments vs.
circle for the VLMs), the new `ext_plain/hard_gemma4_e4b_gguf` and `ext_plain/hard_sol62`, the
hard-prompt blocks without `--quick` (3 start poses, new cup wording), and the benchmark for the
VLMs (it resumes and only computes the missing queries, including the extended frames).

---

## 12. Small VLMs and lighting on 4 GB (Philip, 11.12. afternoon)

Same campaign `local_4gb` (chunk `small_vlm`): lighting 30 % / 150 % for DINO, ten blocks with
Gemma 4 E2B (Ollama, 4-bit, thinking as the model decides) seeding SAM 2, three start poses,
and the offline benchmark for Qwen3-VL 4B and Gemma 4 E2B. 162 runs, no failed attempts.

**Qwen3-VL 4B only offline.** In the smoke run every call took ~29 s instead of 1.2 s: the model
takes 3.9 of the 4 GB, next to SAM 2 the driver spills to system memory. Measured alone on the
GPU the same call takes 1.15 s. It also answers "the red object is a sphere" at the can's
reference view (closed loop 0/8 for can, cup and ball already in CONTROL_AND_SMALL_FMS.md), so
the closed-loop blocks were dropped and Qwen runs only in the benchmark (no tracker there).

**Lighting, DINO.** 30 %: 12/12 converged, 1.7-5.0 mm; 150 %: 12/12, 1.4-4.8 mm. Benchmark
attribute 0.98 / 1.00. Lighting in this range does not affect DINO.

**Gemma 4 E2B, closed loop (3 start poses).**

| block | can | box | cup | ball |
|---|---|---|---|---|
| nominal | 3/3, <=4.4 mm | 3/3, <=3.7 mm | 3/3 converged, 22 mm off | 3/3, <=4.4 mm |
| description | 3/3 | 3/3 | right object 2/3 (22 mm), 1 wrong | 2/3, 1 wrong |
| traps ignored | 0/3 | 0/3 | 0/3 | 0/3 |
| occlusion 20 % from start, moments / circle | 2/3 found (17 mm) / 0/3 found | 22-24 mm / same | 1.9-8.7 mm / 3.4-5.4 mm | 12-14 mm / 3.8-4.5 mm |
| occlusion 40 % from start, moments / circle | 0/3 found / 0/3 | depth error or lost / same | 45-48 mm / **3/3, ~3 mm** | 56-59 mm / **3/3, <=5.2 mm** |
| light 30 % | 3/3 | 3/3 | 22 mm | 3/3 |
| light 150 % | 1/3 (2 not found) | 3/3 | 23 mm | 3/3 |

Findings:
- **The new cup description is solved by the VLMs, not by DINO.** "The object with the colour of
  fresh grass", benchmark: Qwen 27/27, Gemma 21/27, DINO 6/27; closed loop: Gemma on the right
  object 2/3, DINO 0/3. Together with entry 11: the old phrase was ambiguous, the new one is not,
  and it separates the models that understand language from the one that matches words. Qwen
  fails the plain "green cup" (2/27) but solves the description, so wording effects run both
  ways and per model.
- **Gemma's cup bias is the occlusion mechanism without an occluder.** Gemma's box seeds a SAM 2
  mask 11 % smaller than DINO's (14 780 vs 16 615 px), the area feature reads "too far", the arm
  ends 22 mm off in height (sideways <=7 mm). With the enclosing circle the cup reaches 3 mm
  even at 40 % occlusion. Checked without occluder (`det_gemma4_e2b_circle`, 15:15): cup
  22.2-22.4 mm with moments, 3.5-6.0 mm with the circle (2/3 within 5 mm); can, box and ball
  unchanged (1.9-4.9 mm). The circle removes the bias of a tight mask in general, not only the
  occluder's: an argument to make it the default for round targets after the current campaign.
- **Gemma loses the can first.** Under occlusion and bright light it often answers "no target"
  for the red can (0/6 found under 40 %, 2/3 not found at 150 % light), while DINO always boxes it.
- **Traps: Gemma 0/12 ignored**, like DINO. In the benchmark Qwen ignores 89 % of the traps
  (14/130 false boxes), Gemma 6 % (122/130), DINO 0 %. The only small model that can say no is
  the one that does not fit next to the tracker.
- **New objects: Gemma declines instead of guessing.** Water bottle and metal can: "no target"
  at the reference view from all poses (0/3 each, rows not counted), where DINO took the red can
  for "metal can". Benchmark: no model finds the bottle; metal can DINO 5/5 attribute, Gemma 1/5,
  Qwen 0/5.

**Offline benchmark** (Acc@IoU 0.5 of the top box; traps / negatives: share with a false box,
lower is better; VLMs: nominal and occlusion frames plus the extended scene):

| model | category | synonym | attribute | description | traps boxed | negatives boxed | median latency |
|---|---|---|---|---|---|---|---|
| Grounding DINO | 0.65 | 1.00 | 1.00 | 0.66 | 1.00 | 1.00 | 0.8 s |
| Qwen3-VL 4B | 0.56 | 0.53 | 0.69 | **0.95** | **0.08** | 0.00 | 1.7 s |
| Gemma 4 E2B | 0.39 | 0.90 | 0.97 | 0.74 | 1.00 | 0.00 | 1.8 s |

(nominal frames; extended scene and occlusion in `bench/results.csv`.)


---

## 13. NVIDIA LocateAnything-3B in the final comparison (11.12.)

The adapter existed since November (`detectors/locate_anything.py`, worker process with
transformers 4.57) but only ran in the early candidate round. It is now part of the final
comparison: blocks `det_locate_anything` and `hard_locate_anything` (chunk `locate`), the
offline benchmark (full query set), the evaluation notebook, the demo model list and the GPU
advisor. Licence: NVIDIA non-commercial, academic research only; the repo holds no weights.

Smoke test on `docs/sample_frame.png`, weights revision c32291c (RTX 3080 Ti):

| prompt | result | time |
|---|---|---|
| blue box | 1 box (188,239)-(306,327), same as Grounding DINO | 0.90 s |
| red box (trap: no red box in the scene) | 0 boxes, correct; Grounding DINO returns the red can at 0.79 | 0.44 s |
| yellow ball | 1 box (90,365)-(195,469), correct | 2.13 s |

The current revision answers in 0.4-2 s instead of ~7 s in November. Peak VRAM 8.9 GB
(13.9 GB used during the test, 5.0 GB before), so it does not fit an 8 GB GPU.

Campaign `final_v2_quick` (start pose 1, same settings as the other models), 11.12. 19:53-20:11:

| | LocateAnything-3B | Grounding DINO tiny | Opus 5.5 | Qwen 4 35B |
|---|---|---|---|---|
| benchmark: correct on present objects | 0.75 | 0.81 | 0.91 | 0.88 |
| benchmark: false positive on traps | 0.75 | 1.00 | 0.12 | 0.88 |
| benchmark: false positive on negatives | 0.00 | 1.00 | 0.00 | 1.00 |
| benchmark: median latency | 2.9 s | 1.8 s | 5.7 s | 4.7 s |
| closed loop, standard prompts: success / valid runs | 1 / 2 | 4 / 4 | 3 / 4 | 1 / 4 |
| closed loop, hard prompts: success / valid runs | 4 / 7 | 3 / 8 | 5 / 8 | 2 / 8 |

(Benchmark: 76 queries for LocateAnything, no query by example image. Closed loop: rows without a
reference are invalid and not counted.)

- **No reference for red can and green cup.** At the reference pose the camera looks straight
  down: the can is a red disc, the cup a green circle. LocateAnything answered "no target" every
  time (6 and 3 calls); the other models found them. On the side view of the sample frame it
  finds both, but names every object for "red can" / "green cup" with its best guess first.
  A model result, not a pipeline fault.
- **Yellow ball** converged at 5.9 mm, just outside the success threshold; blue box 3.4 mm.
- **Hard prompts:** 4 of 7 valid runs, the best local result next to Opus (5 / 8).

## 14. Full occlusion and re-detection, spawner timeouts, SAM 2 mask prompts (18.12.)

Three open points from November, each with its own script (README section 5). Branch
`feature/robustness-redetect`; nothing here changes the defaults the campaigns ran with.

### Full occlusion with re-detection

Entry 2 covered 20 % / 40 % of the object; the tracker never lost it. New:
`scripts/test_occlusion_redetect.sh` covers the whole object (`run_eval --occlusion 1
--occlusion-after 3 --occlude-for 5`): 3 s into the run a plate goes over the target, 5 s later
it is removed. The controller ends a run when the track is lost (by design, see `ibvs_node`);
the runner then waits until perception has the target again (`detect_on_loss` re-detects) and
calls `start` again, like an operator, at most 3 times. Grounding DINO tiny + SAM 2, start S1.

| target | defaults (guards off) | guards on (`redetect_gate_px` 80, `sam2_max_area_step` 2) |
|---|---|---|
| red can | wrong object, 122 mm | converged, 4.3 mm |
| blue box | converged, 2.7 mm, but drifted 49 mm while covered | converged, 2.9 mm (2 restarts) |
| green cup | wrong object, 145 mm | converged, 4.6 mm |
| yellow ball | wrong object, 148 mm | converged, 6.1 mm |

With the guards: lost 0.9-1.2 s after the plate came, camera drift while covered 9-10 mm,
target back 0.6-4.8 s after the plate went, converged 2.3-4.6 s after the restart. The defaults
row is the same in two runs (22:18 and 23:17).

**Why the defaults fail.** (1) *Re-detection while still covered.* As soon as the track is lost,
`detect_on_loss` runs DINO again, the object is under the plate, and the best box for "red can"
is a neighbour 165 px away. SAM 2 tracks it, and after the restart IBVS servos onto it. (2) *Mask
on the plate.* For the blue box the track did not break at all: SAM 2 moved the mask onto the grey
plate (area 12 500 -> 34 500 px in one frame), which the init-relative check (0.2x-4x) let pass,
and the arm followed the plate for 5 s.

**Two guards, both parameters of `perception_node`, off by default:**
- `redetect_gate_px` (`vs_perception/redetect.py`): after a lost track only boxes whose centre is
  within this distance of where the track was lost count, for `redetect_gate_s` (30 s). The
  camera stands still after the loss, so the object reappears where it vanished. A first version
  cleared the anchor on every re-detection; a re-detection on the plate followed by a loss inside
  the tracker replay then left the gate open, and the cup run went wrong again. The anchor now
  only moves with a later loss and ends with the prompt.
- `sam2_max_area_step` (`sam2_utils.area_jumped`): the track counts as lost when the mask area
  changes by more than this factor from one frame to the next. An approach changes it by a few
  percent, 40 % partial occlusion to 0.6, so 2 leaves entry 2's cases as they were.

**Left open.** The ball ended at 6.1 mm, the can at 5.5 mm in one of three guarded runs: after
the restart the mask comes from a fresh DINO box, not from the reference mask (same mechanism as
entry 9). Whether to switch the guards on by default is a team decision; the campaigns ran
without them.

### Controller spawner timeout after a cold start

On a slow first start the lab's three spawners time out (10 s per service call, 3 attempts,
20 s file lock) and leave a controller unloaded or unconfigured. `run_campaign.py` restarted the
whole simulation, `demo.sh` waited forever. `scripts/test_spawner_recovery.sh 0.1` reproduces it
by limiting the sim container to 0.1 CPU while it starts: 2 of 3 and in a second run 1 of 3
spawners died ("Could not successfully call service /controller_manager/load_controller after 3
attempts"). `vs_bringup/scripts/ensure_controllers.py` runs inside the sim container, waits until
no spawner process is left, then loads, configures and activates what is missing through the
controller manager services; afterwards the arm followed `go_to_start`. Both runs: PASS.
`test_spawner_recovery.sh none` checks a normal start with the script running next to the
spawners: none died, nothing to repair. A first version acted after a fixed 20 s and itself made
a spawner fail on a normal start ("Failed loading controller"), hence the wait for the spawner
processes. `demo.sh`, `eval_until_done.sh` and `run_campaign.py` use it now.

### Ultralytics SAM 2 mask prompt

`scripts/repro_sam2_mask_prompt.py` (fm container, no simulation): Ultralytics 8.4.210 still
crashes on a mask prompt in `SAM2DynamicInteractivePredictor.update_memory` ("Input and output
must have the same number of spatial dimensions ... [1, 640, 640]"). Cause: `_prepare_prompts`
returns the masks as (N, 1, H, W), `update_memory` adds another axis with `masks[[i]][None]`.
`trackers.py` now uses a subclass that drops the channel axis first. On a synthetic sequence
(red disc moving over a textured floor, 30 frames, refresh every 5) box and mask refresh track
equally well (IoU 0.990 vs 0.986); our tracker with the parameter `sam2_refresh_with_mask` set reaches 0.986.
The default stays the box refresh the campaigns used.

### Clutter scene with Gazebo Fuel objects (optional extra)

`vs_evaluation/clutter.py`, `run_eval --scene clutter`, `scripts/test_clutter_scene.sh`: six
static Fuel objects between the lab targets, spawned at runtime (the lab world file stays as
given): three mugs (Google Scanned Objects), the OpenRobotics cordless drill (red), a red ceramic
pot and a screwdriver. The planned Black and Decker drill was dropped: it includes a part from the
retired fuel.ignitionrobotics.org and its spawn hung for 120 s. Static, because six dynamic mesh
bodies brought the real-time factor to 0.39. Gazebo stands still for about 20 s while it loads the
meshes; the runner waits until /clock runs again (a fixed 5 s wait failed twice).

First result, Grounding DINO tiny + SAM 2, start S1, two runs (23:33, 23:39), identical:

| target | outcome |
|---|---|
| red can | wrong object at the reference: DINO's box 262 px from the image centre, another object |
| blue box | converged, 2.4 / 2.6 mm |
| green cup | wrong object at the reference: 250 px off centre (by the distance most likely the teal mug, not checked) |
| yellow ball | converged, 6.4 / 5.1 mm |

The lab world alone gives 4 / 4 with this pipeline (entry 2, baseline). So two realistic cups and
a red tool are enough to make DINO tiny name the wrong instance for "green cup" and "red can":
the case the hard prompts only approximated. Not yet done: the other models, more start poses,
whether the mugs' orientation (one lies on its side) is how the scans are meant to stand.

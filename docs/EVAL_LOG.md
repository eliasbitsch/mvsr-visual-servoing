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
| Grounding DINO tiny | 0.172 B | detector |
| Grounding DINO base | 0.232 B | detector |
| OWLv2 base | 0.155 B | detector |
| SAM 2.1 tiny | 0.039 B | tracker between model calls |
| Gemma 4 E4B | 4.70 B | + 2.82 B per-layer embedding table, + 0.48 B vision encoder; 4-bit |
| Qwen 4 35B-A3B | 35.9 B, 3.9 B active | 8 of 256 experts per token; + 20.5 B per-layer embedding table, + 0.45 B vision encoder; about 2-bit |
| Claude Opus 5.5 | not published | outside estimates for the Opus 4 generation: 0.3-6 T |
| GPT-6.2 Astra | not published | no outside estimate found |

**Problem on the way.** The first count of Qwen gave 56.4 B total and 24 B "active", which fits
neither "35B" nor "A3B". Two reasons: `GGUFReader.tensors[].shape` is the storage shape of a
quantized tensor (fixed by using `n_elements`), and the file holds a 20.5 B per-layer token
embedding table in a separate shard. That table is a lookup per layer and token, not a matrix
multiply, and the model name leaves it out: 56.4 - 20.5 = 35.9 B, and with 8 of 256 experts
3.9 B are multiplied per token.

**Learned.**
- "Parameters" needs a definition: total, without lookup tables, active per token. For the
  speed of a mixture-of-experts model the active count matters (Qwen 4: 3.9 B, less than
  Gemma's 4.7 B, and indeed only about half Gemma's latency per call), for memory the total.
- Quantization belongs in the same row. Our Qwen runs at about 2 bits per weight to fit the
  laptop's 12 GB, so its results are a lower bound for the full-precision model.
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
- The model is called once per target and again only after a loss; the 33 ms control loop
  (30 Hz) never waits for it. Between calls SAM 2 follows the object at the camera rate
  (~110-170 ms per frame in this sim, the camera is the bottleneck, not the tracker).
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
| Prompt wording changes the ranking | [Promptception](https://arxiv.org/html/2509.03986v1), [Fragile benchmarks](https://arxiv.org/html/2512.17875v2) | prompt levels (category to description) instead of one wording; still one wording per level |
| Small samples reorder models | [Fragile benchmarks](https://arxiv.org/html/2512.17875v2) | 4 objects x few views: report counts ("3/4"), add intervals, no rankings from single runs |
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
  accepts a list). Rerun: correct by example image 0.56 (was 0.00), by text 0.29, false boxes
  on traps 0.31.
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
| the shiny metallic object | wrong object (reference) | wrong object (reference) | wrong object (reference) |
| metal box (trap) | false detection, timeout | false detection, timeout | correctly ignored |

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
  reference was. Six metal-can rows had it 246 px off; they were relabelled `wrong object
  (reference)` (`summary.csv.before_ref_check` keeps the original). Next step for the runner:
  check the reference centroid against the image centre right when the reference is captured.
- Opus is again the only model that rejects a trap ("metal box"), but it also boxes the water
  bottle for "red bottle": the noun wins over the colour on an object without colour.

**Incident on the way (00:10).** The first Qwen block crashed once (trajectory timeout) and the
runner restarted only the simulation, not the perception container. The second ground-truth
instance from the crashed attempt kept running there and published its last pose next to the
new instance, so the recorded ground truth jumped between two values (visible as identical
final errors to five digits in every run of both Qwen blocks). Fixed: the runner kills any
leftover instance before starting its own and stops the whole process group at the end. Both
Qwen blocks were rerun; the invalid data is kept in `_invalid_stale_gt/`. The DINO and Opus
blocks each ran in a fresh container in one attempt and are clean (checked: no frozen values).

**Not done.** The offline benchmark has no images of the new objects yet (it is built from the
lab scene), so the new objects appear only in the closed loop.

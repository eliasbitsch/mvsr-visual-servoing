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

**Learned.** A timeout must never be read as an answer. With models that differ in speed by a
factor of ten (DINO ~1 s, Gemma ~10 s per call), a fixed wait favours the fast model in the
detection rates and the slow one in the trap rates. Log what the model actually answered.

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

Processing time: the latency per model call is in the benchmark (`bench/results.csv`,
`latency_s`, median per detector). The stage-by-stage split (model call, tracker per frame,
control loop) follows in a separate entry.

---

## 4. Research: standard metrics and evaluation pitfalls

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

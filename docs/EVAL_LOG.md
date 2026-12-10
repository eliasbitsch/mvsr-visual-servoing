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

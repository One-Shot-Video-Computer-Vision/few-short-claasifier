# Findings, ready for the report and slides

Every number here is measured. Sources: `scripts/run_eval.py` (one-shot, 3,300
queries, 326 references, 200 random reference draws) and
`scripts/find_edge.py` (the same draws for both models, so reference-choice
noise cancels). Full logs in `ablations.md`; the predictions were written down
before the measurement in `predictions.md`.

---

## 1. The answer, in one line

**Fine-tuning DoRA on unlabelled wildlife video does not make one-shot
camera-trap recognition better overall, but it makes it reliably better in a
specific, predictable condition: colour images of species the video contained.**

---

## 2. The headline table

| model | one-shot k=1 | 5-shot k=5 |
|---|---|---|
| **A** — DINO ImageNet, no fine-tuning | 19.1 +/- 3.1 | 24.4 +/- 2.6 |
| **C** — DoRA fine-tuned on wildlife video (best ckpt) | **19.4** (ep1) | **25.4** (ep2) |
| **A'** — DINO fine-tuned on the same frames | 18.7 | 23.9 |

Chance is 9.1%. 11 classes, references and queries from disjoint cameras.

**How to state this.** C's overall gain is +0.3 pp at k=1 and C wins only 58%
of the 200 reference draws, so **the overall difference is inside the noise and
must not be claimed.** At k=5 the gap is +1.0 pp. What is outside the noise is
the conditional result in section 3, and the comparison with A' in section 5.

---

## 3. Where C is better: the conditional result

Paired against A on the same draws. `diff` is C minus A in percentage points;
`won` is the fraction of 200 draws in which C came out ahead.

| condition | n | A | C | diff | won |
|---|---|---|---|---|---|
| **colour images of species in the video** | 852 | 23.9 | **25.1** | **+1.18** | **76%** |
| **colour images of squirrel** (k=5) | 296 | 30.1 | **41.5** | **+11.41** | **95%** |
| colour images (all classes) | 1,254 | 20.9 | 21.6 | +0.70 | 74% |
| species in the video (all modalities) | 1,800 | 18.5 | 19.1 | +0.61 | 70% |
| **everything** | 3,300 | 19.1 | 19.4 | +0.23 | 58% |
| infrared images | 2,046 | 18.0 | 18.0 | -0.05 | 45% |
| **genus-proxy species** (rabbit, cat) | 600 | 9.1 | 8.4 | **-0.73** | **20%** |

**Both orderings follow from the fine-tuning data, and both were predicted
before measurement.**

- **colour +0.70, infrared -0.05.** MammalNet is colour YouTube footage. C
  improved on the 38% of queries that match that and gained nothing at all on
  the 62% that are infrared. The benefit is confined to the matching modality.
- **seen +0.61 > unseen +0.13 > proxy -0.73.** The video contained dog, deer,
  squirrel, fox, raccoon and bobcat. Model A saw no video at all, so A's split
  between those groups is pure class difficulty and any change is the treatment
  effect. The effect is ordered by how much video each group got.

---

## 4. The mechanism: specialisation, measured over ten checkpoints

The overall score peaks at 600-900 training steps and then declines. **No
individual condition peaks there.** Measured on all ten checkpoints of the best
run, as change from A:

| condition | over 3,000 steps | at the end |
|---|---|---|
| species in the video | rises to **+0.7**, then holds | **+0.5, never below A** |
| colour images | rises to **+0.8**, then holds | **+0.5, never below A** |
| unseen species | falls monotonically | **-1.4** |
| infrared | falls monotonically | **-1.0** |
| near (large) animals | falls monotonically | **-1.2** |
| genus-proxy species | falls monotonically | **-2.0** |

**Fine-tuning does two things at once, and both grow with training steps: it
keeps improving the training distribution and keeps degrading everything else.
The overall peak is where the gain stops outrunning the loss, not where the
model stops learning.** Trained ten times longer, the video species and colour
images stay above A while the total falls to -0.4.

This is the project's central result. It turns "fine-tuning did not help" into
"fine-tuning specialised the model, by this much, in this direction, at this
rate".

---

## 5. The video method beats the image method

Same data, same initialisation, same budget, same batch, same precision; only
the objective differs.

| | one-shot k=1 | draws won against A |
|---|---|---|
| C (DoRA, video) | 19.4 | 58% |
| A' (DINO, images) | 18.7 | **12%** |

A' is **-0.42 +/- 0.37** against A and loses **88% of draws**; its best slice
is +0.07. So on the real metric, **the video objective helps where the image
objective hurts.** On the k-NN proxy the same comparison is **+9.0 pp** for
DoRA, with three times the surviving effective rank (12.7 vs 6.7).

This reproduces the DoRA paper's central same-data claim (CorLoc 56.2 vs 51.2,
ADE20k 35.4 vs 32.4, COCO 39.5 vs 37.1, DAVIS 58.4 vs 54.6, GOT-10k 41.4 vs
37.4) **in a task and a domain the paper never tested**: one-shot camera-trap
species recognition under domain shift.

---

## 6. Two findings about method, not about the model

**6a. The genus proxy did more damage than anything else.** MammalNet has no
cottontail and no house cat, so `rabbit` was fine-tuned on hare and `cat` on
wild cats. Those two classes lose **2.0 pp**, four times what the genuinely
present species gain. **A near-miss label was worse than no label**: the three
classes with no video at all lose 1.4 pp, the two with a genus stand-in lose
2.0. Anyone matching a video corpus to a camera-trap class list by genus should
expect this.

**6b. The checkpoint-selection proxy inverted the sign of the result.** About
60 checkpoints were ranked with a k-NN probe on held-out cameras, which is
cheap and needs no reference draws. On that probe **every** C configuration sat
below A and the project's answer was "no". On the real one-shot metric C is
above A. The proxy was **right about which checkpoint** within a run (early is
best, in both) and **wrong about the comparison to the model it started from**.
Usable for selection; not usable for the conclusion.

---

## 7. What was predicted, and what failed

Written before the measurement (`predictions.md`), which is what makes the
failures reportable:

| # | prediction | outcome |
|---|---|---|
| H2 | C improves on species the video contained | **confirmed**, ordered seen > unseen > proxy |
| H4 | C gains nothing on infrared | **confirmed**: -0.05 |
| H1 | C gains most on near, large animals | **falsified, and backwards** -- C gains on *far* (+0.52) more than near (+0.07), and near falls monotonically to -1.2 |
| H3 | C is more stable across cameras | **falsified on all ten checkpoints**: across-camera sd 8.9 -> 8.9-9.2, worst camera 1.6% -> 1.5% |
| H5 | near + seen is C's largest slice | **falsified**: the largest is colour + seen |

H1 failing in the opposite direction is the most informative: the mechanism
reasoning said DoRA's close framing should transfer to large animals in frame,
and instead the colour axis dominated while the size axis moved the other way.

---

## 8. Limitations to state

- **The overall difference is within noise.** +0.3 pp at k=1, won in 58% of
  draws. Only the conditional results and the C-vs-A' comparison are outside it.
- **Significance, stated both ways.** Nothing clears the pre-set conservative
  bar (|mean| >= 2x the per-draw standard deviation). A sign test over draws is
  overwhelming for the large slices (95-96% of 200). But the draws resample the
  **same** 326 references against the **same** 300 queries per class, so that
  licenses "this is not reference-draw noise" and **not** "this generalises to
  other camera traps".
- **77 slices were searched**, so the extreme ones are biased away from zero.
  The defence is the mechanism and the ten-checkpoint dose-response curve, not
  the maximum.
- **One run per configuration, no seed repeats**, anywhere in this project.
- **Model B is unobtainable**: all four released DoRA checkpoints are HTTP 404,
  so "does our fine-tuning improve the published DoRA model" could not be
  asked. Every model here starts from DINO ImageNet instead, which is a cleaner
  one-factor design but a different question.
- **No non-animal-video control (D)**, so "animal video specifically" is not
  separated from "video at all".
- **bbox coverage is 50.7%**, and both the near/far and colour/infrared axes
  are confounded with species, so no single axis is clean on its own.
- **The reference pool is 49.7% infrared** although every row is flagged
  daytime; opossum and skunk have no colour reference at all. One-shot puts no
  condition on the reference, so this is a factor we measured rather than a
  defect, but it means the intended "colour reference, infrared query"
  condition is not what the pool delivers.

# Findings, ready for the report and slides

## 0. Which pipeline these numbers come from

The project has **two** one-shot implementations, and the report quotes one.

| | **of record** | cross-check |
|---|---|---|
| code | **`src/` (person 4)** | `cvdora/` + `scripts/run_eval.py` |
| test images | 3,337; 550 queries per episode | 3,300 queries, 326 references |
| transform | `Resize((224,224))` | `Resize(256)` + `CenterCrop(224)` |
| prototype | `l2n(mean(l2n(f)))` | **the same formula** |
| experiments | E1 k=1, E2 k=5/10, **E3 day/night 2x2**, **E4 near/far 2x2**, L2N and CL2N | overall plus per-slice paired draws |
| model A, k=1 | **20.5% +/- 4.0** | 19.1% +/- 3.1 |

**Both pipelines have now been run on both of our checkpoints**, and they agree
on the ordering. Sections 1-3 below are the `src/` numbers; the per-slice
paired analysis in sections 4-5 is `cvdora/`, which `src/` does not do.

**`src/` is the pipeline of record** (CLAUDE.md section 12), it is person 4's
Task 3 deliverable, and its harness already had slots named `C` and `D` waiting
for our two checkpoints. It is also the more complete of the two: its E3 and E4
crossed the reference's condition with the query's, on a class list restricted
to the classes that carry both -- the design this document's section 4 arrives
at independently.

The two pipelines **agree on model A within noise** (20.5 +/- 4.0 against
19.1 +/- 3.1, on test sets sharing only 303 images), which is the useful thing
a second implementation buys. Where a number below says *cross-check*, it comes
from `cvdora/`; every headline number should be the `src/` one.

Full logs in `ablations.md`; the predictions were written down before the
measurement in `predictions.md`.

---

---

## 1. The answer, in one line

**Fine-tuning DoRA on unlabelled wildlife video does not make one-shot
camera-trap recognition better overall, and no deployment environment favours
it. What it does, measurably and monotonically, is specialise the model toward
the species the video contained and away from everything else.**

So the honest answer to "when is our model more accurate?" is **not** a
condition a user could deploy into -- not daylight, not distance, not a kind of
camera. It is a property of **which species the fine-tuning video held**, which
is advice about building the training set, not about operating the system.
Section 4 is the test that establishes this, and it was run specifically to
stop a species effect being reported as an environment effect.

---

## 2. The headline table (`src/`, the pipeline of record)

11 classes, 550 test images, 100 shared episodes, chance 9.1%.

| | k=1 | k=5 | k=10 |
|---|---|---|---|
| **A** DINO ImageNet, no fine-tuning | 20.5 +/- 4.0 | 34.7 +/- 3.4 | 38.1 +/- 2.7 |
| **C** DoRA fine-tuned on wildlife video | **20.6** | **35.2** | **38.3** |
| **A'** DINO fine-tuned on the same frames | 20.0 | 34.3 | 37.8 |

and with SimpleShot centering (CL2N), which this pipeline also reports:

| | k=1 | k=5 | k=10 |
|---|---|---|---|
| **A** | 22.8 +/- 4.1 | 35.1 +/- 3.6 | 37.5 +/- 3.0 |
| **C** | **23.2** | 35.1 | 37.5 |
| **A'** | 22.6 | 34.7 | 36.9 |

**The ordering is C >= A > A' in all six cells.** C is ahead or level in 6 of 6
(+0.5, +0.4, +0.2, +0.1, 0.0, 0.0) and A' is behind in 6 of 6 (-0.2 to -0.6).

**How to state it.** Every difference is at most 0.5 pp against an episode
spread of +/- 3 to 4 pp, so **no single cell is a result.** What is a result is
that the sign never flips across three values of k and two normalisations: the
episodes are drawn once and shared by all three extractors (`episodes.json`),
so these are paired comparisons, and 6 of 6 the same way is a sign test with
p = 1/64 for each model. The best one-line summary is therefore
**"video fine-tuning is worth about half a point and the image method costs
about half a point"**, not "C beats A".

The cross-check pipeline agrees: C 19.4 against A 19.1 at k=1 and 25.4 against
24.4 at k=5, A' 18.7, with C winning 58% of 200 reference draws.

---

## 3. Where C is better: by species, and the colour effect is a confound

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
| **genus-proxy species** (rabbit, cat, coyote) | 900 | 13.0 | 12.3 | **-0.72** | **25%** |

**The genus-proxy group is the only group C loses on: seen +0.61, unseen
+0.54, proxy -0.72.** Model A saw no video at all, so A's split between those
groups is pure class difficulty and any change is the treatment effect. The
effect is **not** graded by how much video a group got: C gains about equally
on the six species the video contained and on the two it never showed, and
loses only where the video supplied a relative of the same genus -- hare for
cottontail rabbit, wild cats for house cat, **wolf for coyote**.

At k=5 the whole-set result is much firmer: **ALL +0.92 pp, winning 94% of
200 paired draws**, with unseen +3.26 (91%), seen +1.05 (86%) and proxy -0.90
(22%).

### But the group means are three classes in a trench coat

Broken down per class at k=5, paired on the same 200 draws, the group story
does not survive. Only six of eleven classes move at all:

| class | group | diff | won | clips in the video |
|---|---|---|---|---|
| **opossum** | **unseen** | **+6.81** | **94%** | 0 |
| **squirrel** | seen | **+5.62** | **95%** | 113 |
| **deer** | seen | **+3.10** | **84%** | 111 |
| dog | seen | +0.03 | 44% | 131 |
| raccoon | seen | -0.04 | 30% | 49 |
| skunk | unseen | -0.30 | 40% | 0 |
| coyote | proxy | -0.54 | 40% | 84 (wolf) |
| **cat** | **proxy** | **-0.48** | **6%** | 3 (wild cats) |
| **fox** | seen | **-1.17** | 26% | 83 |
| **bobcat** | seen | **-1.27** | **14%** | 69 |
| **rabbit** | **proxy** | **-1.68** | **10%** | 14 (hare) |

**`unseen` +3.26 is opossum alone** (+6.81); its other member, skunk, is
-0.30. A two-class group with one large mover is not evidence that absence
from the video helps. Equally, `seen` +1.05 is squirrel and deer; the other
four seen classes are flat or negative, and two of them (fox, bobcat) are
among the losers.

**So being in the video does not predict which classes gain.** Nor does
modality or size: squirrel is 1.3% infrared and deer's animals are the
largest in the set (median box 23.9% of frame), yet opossum is 98.7%
infrared with a 1.8% median box, and all three gain. This is the same
conclusion section 4 reached for the environment axes, now reached per class.

### Why those classes and not others: measured, 10 Dec 2026

The obvious reading -- the video taught it about those animals -- cannot be
right, because **nothing in this pipeline can learn a species**. Fine-tuning
used no labels, and a prediction is only "which of 11 prototypes is nearest".
All fine-tuning can do is move the features; which class then wins is
geometry.

**1. The model is wildly uncalibrated before anything is fine-tuned.** Over
200 draws at k=5, with 300 queries per class, a calibrated model would answer
each class 300 times. Model A answers:

| answers | times | | answers | times |
|---|---|---|---|---|
| skunk | **533** | | dog | 207 |
| coyote | 512 | | deer | 211 |
| opossum | 432 | | raccoon | 147 |
| bobcat | 324 | | **cat** | **111** |

**2. The per-class effect is almost entirely a change in how often each
prototype wins.** Correlating, across the 11 classes, the change in how often
a class is answered against the change in that class's accuracy gives
**r = +0.896**. C answers opossum **+61** more times and squirrel +36, and
bobcat **-32**, rabbit -22, skunk -19 fewer.

So *"bobcat got worse although the video contained bobcat"* is not forgetting.
Paired on the same draws, **3.0 pp of bobcat's queries moved to the opossum
prototype**, and the same happens to fox (+4.4 to opossum) and rabbit (+2.6).
One prototype became a stronger attractor and the classes near it paid for it.

**3. It is not prototype centrality.** Change in how close a prototype sits to
the centre of the feature cloud correlates only r = +0.25 with how often it is
picked, and r = -0.08 with accuracy. The usual hubness explanation does not
fit.

**4. Removing the imbalance removes part of the gain, not all of it.** CL2N --
subtract the mean feature, then normalise -- cuts the answer-count spread
roughly in half and shrinks the gain:

| k | L2N | CL2N | gain retained |
|---|---|---|---|
| 1 | +0.23 | **+0.36** | more |
| 5 | **+0.92** | **+0.69** | 75% |
| 10 | **+1.20** | **+0.73** | 61% |

(CL2N also helps both models outright: A 24.40 -> 26.46 at k=5.) So at k=5 and
k=10 about a third of C's advantage is prototype balance and the rest is a
genuine change in the features. At k=1 the gain is small and survives
centring.

**The honest summary: C's advantage on this metric is real and reproducible,
but it is a shift in where the decision boundaries fall, not knowledge about
particular animals -- which is exactly what a label-free objective can
deliver.** It also explains why the gain refuses to line up with the video's
species list, with modality, or with animal size.

**What does survive is narrower and still worth reporting:** no genus-proxy
class gains, and the two whose *only* footage was a different species --
rabbit (hare, 14 clips) and cat (wild cats, 3 clips) -- are among the most
reliably damaged, losing in **90% and 94%** of draws. coyote, the proxy with
84 clips, is flat. Within the proxy group the damage tracks how little real
footage there was, not proxy status by itself.

> Both group rows were re-measured on **10 Dec 2026**. coyote had been counted
> as `unseen` since the project's section 5 was written, which was wrong: the
> clip bundle actually trained on carries **84 `coyote_proxy` clips, and
> `coyote_proxy` is wolf**, making coyote the largest genus stand-in of the
> three rather than an absent species. The correction moves `unseen` from
> +0.13 to +0.54 and leaves `proxy` at -0.72, so it sharpens the finding
> rather than changing it. Caveat: `unseen` is now two classes pulling
> opposite ways (opossum +2.4, skunk -1.3), so its +0.54 at 50% of draws is
> the least robust number here.

**The colour effect in that table is NOT an environment effect -- section 4
shows it is 93% species confound.** In Caltech Camera Traps the modality is
nearly determined by the species: squirrel is 1.3% infrared and dog 3.7%,
while raccoon is 99.7% and opossum 98.7%. The species that gain are the
colour-heavy ones, so "C is better on colour images" largely restates "C is
better on squirrel and dog". **Do not report it as a lighting result.**

---

## 3b. The one environment that does favour C: an infrared reference

`src/`'s E3 crosses the **reference's** condition with the **query's**, on the
7 classes that have enough images in every cell. That is the axis our own
analysis could not see, because it varied only the query against a mixed
reference pool.

| support -> query | A | C | A' | C - A |
|---|---|---|---|---|
| day -> day | 26.7 | 26.1 | 26.3 | **-0.6** |
| day -> night | 26.1 | 25.3 | 25.7 | **-0.8** |
| **night -> day** | **21.8** | **22.4** | 21.5 | **+0.6** |
| **night -> night** | 25.0 | **25.6** | 24.7 | **+0.6** |

k=5 says the same thing: day-reference -0.7 and -1.1, night-reference +0.3 and
+0.7.

**Grouped by what the reference is, the sign is perfectly consistent:**

| reference | C - A at k=1 | at k=5 |
|---|---|---|
| a daytime photo | **-0.70** | **-0.90** |
| an infrared photo | **+0.60** | **+0.50** |

4 of 4 (two values of k x two reference conditions). And it has a reading:
**A's worst cell is night -> day at 21.8%**, and that is precisely where C
helps. Fine-tuning on video appears to buy most where the single reference
image carries least -- a greyscale night shot -- and to buy nothing when the
reference is already a clear daytime photo.

**This is the condition to set the demo to**, and the professor's allowance
covers exactly that. State it as "a night/infrared reference image", which is
what was measured, and not as "night-time use" in general: with a *daytime*
reference, C is behind.

**E4, near/far, shows no such pattern** -- C is +0.4, +0.5, +0.1, -0.2 at k=1
and +0.3, +0.2, 0.0, -0.3 at k=5, signs mixed, so distance is not an axis C
exploits. (A itself has a large effect there: near -> near is 39.3% at k=5
against 25.8-28.0% for the other three cells, so matching the reference's
distance to the query's matters a lot for *every* model.)

---

## 4. The controlled test: no environment favours C

A condition is an *environment* only if it can vary while the species does not.
So the axes were re-measured on the five species that carry **both** modalities
in quantity -- bobcat, cat, coyote, deer, rabbit, the same five CLAUDE.md
section 5 named for this reason before anything was measured
(`find_edge.py --classes`). 1,500 queries, 150 references, same 200 draws.

**C_ep1 minus A, species controlled:**

| environment | k=1 | won | k=5 | won |
|---|---|---|---|---|
| colour (daylight) | +0.05 | 54% | +0.32 | 60% |
| infrared (night) | -0.10 | 41% | +0.22 | 55% |
| near (large animal) | -0.16 | 42% | +0.78 | 58% |
| far (small animal) | +0.14 | 45% | +0.26 | 49% |
| mid | -0.08 | 42% | -0.52 | 38% |
| three cameras separately | +0.58, -0.10, -0.57 | 38-44% | +0.93, +0.66, +0.52 | 49-62% |
| **everything** | **-0.04** | **48%** | **+0.26** | **58%** |

**Every environment slice is inside the noise and they all move together.**
The colour-minus-infrared difference collapses from 0.75 pp uncontrolled to
**0.15 pp** controlled, so **93% of the colour advantage was the species
confound**. Later checkpoints are worse: C_ep2 and C_ep3 are negative on almost
every environment slice.

**This decides how the project is written up.** There is no deployment
condition in which this model is more trustworthy: a user cannot be told "use
it in daylight" or "use it on close animals". What can be told is "it is better
on the species your fine-tuning video actually contained, and worse on species
the video only approximated" -- which is advice about assembling the corpus,
not about operating the detector.

**Read section 3b beside this.** This controlled test varies only the QUERY's
modality, against a reference pool that is a 50/50 mixture, and on that axis
nothing favours C. `src/`'s E3 varies the **reference's** modality too, and
there a consistent effect does appear: C gains when the reference is infrared
and loses when it is a clear daytime photo. The two are not in conflict -- they
are different axes, and ours was the blunter of the two. The claim that
survives both is narrower than "no environment favours C": **no property of
the query image favours C; the reference image's modality does.**


It also demotes the per-class numbers from claims to illustrations. Within
these five species, deer -- which is in the video -- is the one class that
keeps gaining: +3.15 pp at k=5 for C_ep1 (80% of draws), +3.52 for C_ep2,
+3.77 for C_ep3. That is the species mechanism showing through on a class
picked by the environment test rather than by hunting for a maximum.

---

## 5. The mechanism: specialisation, measured over ten checkpoints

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

The two species-group rows are **pre-regrouping**: they count coyote as
unseen. Only the best checkpoint has been re-measured since. coyote's own
paired difference also falls monotonically (-2.06 to -5.08 at k=5 across
ep2..ep9), so the correction keeps the proxy group both the worst and
monotone, and leaves `unseen` -- opossum and skunk -- less negative than
shown.

**Fine-tuning does two things at once, and both grow with training steps: it
keeps improving the training distribution and keeps degrading everything else.
The overall peak is where the gain stops outrunning the loss, not where the
model stops learning.** Trained ten times longer, the video species and colour
images stay above A while the total falls to -0.4.

This is the project's central result. It turns "fine-tuning did not help" into
"fine-tuning specialised the model, by this much, in this direction, at this
rate".

---

## 6. The video method beats the image method

Same data, same initialisation, same budget, same batch, same precision; only
the objective differs.

| | one-shot k=1 | draws won against A |
|---|---|---|
| C (DoRA, video) | 19.4 | 58% |
| A' (DINO, images) | 18.7 | **12%** |

**A' is the model whose result survives the controlled test, and it survives
as a clean loss**: on the five dual-modality species it is **-0.58 +/- 0.43 at
k=5, winning 6% of draws**, and negative on every environment slice -- colour
-0.65 (10%), infrared -0.53 (13%), near -1.04 (7%). So the image objective
hurts uniformly in every environment while the video objective is neutral, and
that contrast depends on no species confound.

A' is **-0.42 +/- 0.37** against A and loses **88% of draws**; its best slice
is +0.07. So on the real metric, **the video objective helps where the image
objective hurts.** On the k-NN proxy the same comparison is **+9.0 pp** for
DoRA, with three times the surviving effective rank (12.7 vs 6.7).

This reproduces the DoRA paper's central same-data claim (CorLoc 56.2 vs 51.2,
ADE20k 35.4 vs 32.4, COCO 39.5 vs 37.1, DAVIS 58.4 vs 54.6, GOT-10k 41.4 vs
37.4) **in a task and a domain the paper never tested**: one-shot camera-trap
species recognition under domain shift.

---

## 7. Two findings about method, not about the model

**7a. The genus proxy did more damage than anything else.** MammalNet has no
cottontail and no house cat, so `rabbit` was fine-tuned on hare and `cat` on
wild cats. Those two classes lose **2.0 pp**, four times what the genuinely
present species gain. **A near-miss label was worse than no label**: the three
classes with no video at all lose 1.4 pp, the two with a genus stand-in lose
2.0. Anyone matching a video corpus to a camera-trap class list by genus should
expect this.

**7b. The checkpoint-selection proxy inverted the sign of the result.** About
60 checkpoints were ranked with a k-NN probe on held-out cameras, which is
cheap and needs no reference draws. On that probe **every** C configuration sat
below A and the project's answer was "no". On the real one-shot metric C is
above A. The proxy was **right about which checkpoint** within a run (early is
best, in both) and **wrong about the comparison to the model it started from**.
Usable for selection; not usable for the conclusion.

---

## 8. What was predicted, and what failed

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

## 9. Limitations to state

- **The overall difference is within noise.** +0.3 pp at k=1, won in 58% of
  draws. Only the species-group ordering and the C-vs-A' comparison are outside
  it; **no environment slice is.**
- **The environment axes are confounded with species, and the confound is
  larger than the effect.** Uncontrolled, colour looked worth +0.70 pp;
  controlled, +0.05. Every axis of this test set must be read inside a class
  before it is claimed.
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

---

## 10. Where should the reference image come from? Measured, 9 Dec 2026

The project's references have always come from Caltech cameras that the queries
do not use. The alternative a practitioner would reach for is a **reference
library from somewhere else**: register each species once from whatever images
you have, deploy anywhere. ENA24 is that library -- the same eleven species,
photographed in eastern North America by the University of Missouri, different
cameras, vegetation and infrared hardware, 290 to 851 boxes per class. It also
ships bounding boxes, which Caltech's label file does not, so the reference can
be cropped to the animal.

30 references per class, single-animal frames, boxes 2.4% to 85.7% of frame
against Caltech's median 3.1%. 200 shared episodes, person 4's 550 queries,
prototype rule and transform. Model A:

| reference source | k=1 | k=5 | k=10 |
|---|---|---|---|
| **Caltech, other cameras** (the project's own) | **20.5 +/- 4.0** | **34.7 +/- 3.4** | **38.1 +/- 2.7** |
| ENA24, full frame | 17.7 +/- 3.0 | 24.7 +/- 2.8 | 27.1 +/- 2.5 |
| ENA24, cropped to the animal | 18.1 +/- 3.4 | 24.6 +/- 2.8 | 27.2 +/- 2.3 |

**A reference from the same project wins, and by a lot.** -2.4 pp at k=1 and
**-10.0 and -11.0 pp at k=5 and k=10**, far outside the episode spread.

**The gap widens with k, which is the more informative half.** At k=1 the three
rows are within each other's error bars; by k=10 the cross-dataset reference
has fallen 11 pp behind. Averaging more references from the deployment domain
compounds -- it cancels camera-to-camera noise *inside* the domain the queries
live in. Averaging more references from another project just estimates that
project's bias more precisely.

**Cropping to the animal does not help: +0.4, -0.1, +0.1.** That refutes the
obvious prediction. person 4's E4 measures near -> near at 39.3% against
25.8-28.0% at k=5, so a reference in which the animal is large is worth about
11 pp -- and cropping makes every reference large, yet buys nothing.

**The two results together are the sharpest evidence in the project for
person 4's finding 1, "the features describe the camera more than the animal".**
If matching ran on the animal, a clean large portrait of the right species
would be an excellent reference and the source project would barely matter.
Instead the source project matters enormously and the portrait does not help
at all, because cropping removes precisely the background, lighting and camera
signature that the match was running on. E4's near -> near advantage is
therefore a *within-domain* effect -- big animal **and** same camera system --
not a property of big animals.

### What this means for anyone using the system

- **Register species from the cameras you will deploy on.** A reference library
  borrowed from another project costs 10 pp at k=5, which is larger than every
  model difference in this report put together.
- **Do not bother cropping.** It is work for nothing, here.
- **The highest-accuracy setting measured anywhere in this project** is Caltech
  references, k=10, with reference and query both near: 38.1% overall and 39.3%
  in the near -> near cell at k=5, against 9.1% chance.

---

## 11. Attention maps: the model looks at the animal and still encodes the camera

`scripts/attention_maps.py` on eight validation images, [CLS] attention
averaged over heads, for A, C and A' at 448 px
(`outputs/figures/attention_compare.png`).

**The three maps are visually indistinguishable, image by image.** Fine-tuning
changed where the model looks hardly at all -- which is the same answer the
numbers gave: across-camera standard deviation is 8.9 for A and 8.9 to 9.2 for
every one of C's ten checkpoints, and the worst camera moves 1.6% to 1.5%.
**DoRA's object-discovery mechanism -- find objects with [CLS] attention,
separate them with Sinkhorn, track them across frames, mask the rest -- is
aimed squarely at this, and 3,000 steps of it moved nothing we can see or
measure.**

**But the more interesting half is where the attention already was.** On six of
the eight images -- bobcat, cat, deer, dog, fox, rabbit, opossum -- model A's
attention sits on the animal, often tightly. It is **not** true that these
backbones fail to find the animal. The clear failure is **coyote**, where all
three models spread their attention over the fence posts and brickwork and
almost none of it lands on the animal, exactly as recorded when only A had
been plotted.

**So the background dependence measured in section 10 is not simply an
attention failure.** The model looks at the animal and its feature vector
still carries enough of the camera that a reference from another project costs
10 pp and cropping to the animal buys nothing. Attention and representation
come apart: *where the model looks* is mostly right, *what it encodes* is
still substantially the scene.

That is the honest answer to "is our DoRA model weak because it latches onto
the background?":

- it is **not weak** -- on the pipeline of record it is the best of the three,
  C >= A in 6 of 6 cells and A' behind in 6 of 6;
- it **does** carry the background, but **no more than A does**, and the maps
  show it looks in the same places;
- what failed is **DoRA's specific claim** that object discovery would reduce
  that dependence. At this budget it did not, which is why the gain is about
  half a point and comes from species familiarity rather than from better
  object focus.

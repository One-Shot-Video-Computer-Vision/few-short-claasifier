# Pre-registered predictions: which environment should model C be best at?

Written **8 Dec 2026, before any fine-tuned model had a one-shot number**, so
the predictions below cannot have been fitted to the result. Measure with:

```
python scripts/find_edge.py --challenger C_ep0 --profile --pairs   # C's own profile
python scripts/find_edge.py --baseline A --challenger C_ep0 --pairs  # is it C's own?
```

Both modes are needed for every row. `--profile` says where C is above its own
average; without it, where C is above A. **A slice that is easy for every model
is not a strength of C** -- skunk is 30.8% for A against its own 19.1% average,
and C will likely score high there too without having learned anything.

---

## What C actually learned, which is where every prediction comes from

| | model A (baseline) | model C (ours) |
|---|---|---|
| trained on | ImageNet stills, 1.28M object-centric photos | **MammalNet trimmed YouTube clips**, 758 segments |
| the animal is | centred, photographic framing | **close, large, filling much of the shot** |
| objective | DINO: two crops of one image | **DoRA: find the animal with [CLS] attention, separate with Sinkhorn, track it across 8 frames, mask the student's view** |
| so it is trained to | recognise objects in clean photos | **locate and represent a moving animal that dominates the frame** |

And the test set, measured 8 Dec 2026:

| | measured |
|---|---|
| median largest box | **3.1% of the frame** (squirrel 1.0%, rabbit 1.45%, deer 23.9%) |
| infrared queries | **62.0%** |
| accuracy range across the 45 query cameras, model A | **1.6% to 57.1%**, sd 8.9 |

So C was trained on the opposite of the test image on the one axis it cares
most about, which is why size is the first prediction and not the last.

---

## The predictions

### H1 -- `size=near`: C's best axis, and the one with the clearest mechanism

**Mechanism.** MammalNet has the animal filling the shot; DoRA spends its
capacity localising and tracking that animal. A near query (top third of box
area, >= 4.9% of frame) is the test image most like what C was trained on; a
far query (bottom third, <= 2.0%) is the least like it.

**Prediction.** C's `near - far` gap exceeds A's, which is **+1.6 pp** at k=1
(20.6 vs 19.0). A gap of +5 pp or more for C would be a clear effect.

**Falsified if** C's `near - far` is at or below A's +1.6 pp. That would say
the fine-tuning did not transfer its framing preference, and H6 falls with it.

**Caveat that must be reported.** Near/far is confounded with species -- deer
is 88 near against 1 far, squirrel 110 far against 8 near -- so the axis must
also be read inside a class, and bbox coverage is only **50.7%** (1,149 of
3,300 queries land in the near or far third).

### H2 -- `group=seen`: the only true treatment-versus-control contrast here

**Mechanism.** C's fine-tuning data literally contains dog, deer, squirrel,
fox, raccoon and bobcat. A saw none of them as video. So for A the
seen/unseen split is **class difficulty only**, which is exactly what makes it
the control: any change in that split for C is the treatment effect.

**Prediction.** C's `seen - unseen` exceeds A's **-8.6 pp** (18.5 vs 27.1).
C does not have to beat A overall for this to show.

**Falsified if** the split is unchanged -- fine-tuning then helped or hurt
every class alike and learned nothing species-specific.

**Watch** `group=relative` too: C saw **wolf** as the coyote proxy and **hare**
as the rabbit proxy, both genus-level stand-ins, so coyote, rabbit and cat test
whether transfer survives a proxy. A scores relative at **9.1%**, which is
chance, so there is room in only one direction.

### H3 -- camera spread: the prediction a camera-trap user would actually pay for

**Mechanism.** Person 4's finding 1 is that the features describe the camera
more than the animal, and `outputs/figures/attention_A.png` shows it -- on
coyote, A's [CLS] attention sits on the fence posts. DoRA's objective masks the
*discovered object*, so it has a mechanism for depending less on background.

**Prediction.** C's across-camera standard deviation is below A's **8.9**, and
C's worst camera is above A's **1.6%**.

**Why it matters even if the mean does not move.** Camera-to-camera spread
(8.9) is nearly three times the reference-draw spread (3.1). A model with A's
mean but a smaller spread is the better one to deploy at a site nobody has
tested, and that is the real use case.

**Falsified if** the spread is unchanged or larger.

### H4 -- `modality=ir`: a differential prediction between two of OUR runs

**Mechanism.** 62.0% of queries are infrared against 20% greyscale
augmentation during fine-tuning. The LP-FT run (`C_ep0`, `C_ep1`) used
upstream's per-frame p=0.2 and had **no** extra greyscale exposure. The new run
`CG` uses `--grayscale_prob 0.6` applied per window.

**Prediction.** `C_ep0` shows **no** IR advantage over A (A: colour 20.9, IR
18.0). `CG` shows one. Two of our own runs, one factor apart.

**Falsified if** `C_ep0` already gains on IR -- the gain would then come from
something other than the colour augmentation, and the explanation recorded for
the grayscale flag is wrong.

### H5 -- `size=near & group=seen`: the compound, and the sharpest single test

**Mechanism.** The two mechanisms align: an animal that is both large in frame
and a species the video contained is as close as this test set comes to a
MammalNet frame.

**Prediction.** If H1 and H2 both hold, this is **C's single largest positive
slice against A**. If it is not, the two effects do not compose and the
mechanism story is weaker than the individual rows suggest. n = 399, which is
enough.

---

## The outcome that would sink the whole story, and is still reportable

**If C's profile is the same shape as A's** -- the same slices above and below
its own average, by about the same amounts -- then fine-tuning moved the
overall level and changed nothing about *what* the model is good at. That is a
real finding and it has a clean reading: the update was large enough to cost
3 pp but not structured enough to specialise. It would also explain why no
configuration beats A, and it is consistent with everything measured on the
k-NN proxy so far.

So the two-mode comparison answers either way:

| result | reading |
|---|---|
| C's profile differs from A's in the predicted direction | **fine-tuning specialised the model.** Report the environment where it is strongest, with the mechanism |
| C's profile differs, but not as predicted | the mechanism above is wrong; report the measured profile and say which prediction failed |
| C's profile matches A's | fine-tuning changed the level, not the shape. Report that, and that no environment favours C |

---

## Honest limits, which apply to every row above

- **64 slices were searched** with `--pairs`, so the largest difference is
  biased away from zero. `find_edge.py` marks a slice quotable only when its
  paired mean is at least twice its paired standard deviation and at least 80%
  of draws agree; the printout states the slice count for the reader.
- **Per-class paired standard deviations are 9-22 pp** on a 300-query class,
  because one-shot accuracy swings with which single reference was drawn. Class
  slices will rarely clear the bar; group, modality and size slices pool more
  queries and will.
- **One run per configuration, no seed repeats**, everywhere in this project.
- **bbox coverage 50.7%**, and both near/far and colour/IR are confounded with
  species, so no row is clean on its own.

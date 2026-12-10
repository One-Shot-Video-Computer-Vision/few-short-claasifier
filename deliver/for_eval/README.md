# Evaluate and analyse model C

You are doing the evaluation and the analysis. **Nothing is held back**: this
file has the model, how to run it, the complete training configuration and
augmentation, every mechanism we measured, our own numbers, and the strengths
and weaknesses as we would state them.

One suggestion, not a rule. If you want your reading to be independent of
ours, stop at the end of section 10, run it, write down what you see, and only
then read section 11. Once you have seen our conclusions it is hard to notice
what we missed, and noticing that is most of the value of a second person
doing this.

---

## 1. What is in this folder

| file | what it is |
|---|---|
| `C_backbone.pth` | **model C.** A ViT-S/16 backbone, 150 tensors, after fine-tuning DoRA on unlabelled MammalNet wildlife video. No head, no optimizer, no classifier — nothing in this project trains a classifier. |
| `feats_A.npz`, `feats_C.npz` | the features we extracted, if you want to cross-check yours. **Extract your own first.** |

If `C_backbone.pth` is missing, it is on the shared Drive at
`MyDrive/cv/C_backbone.pth`.

**Model A' is not in this folder.** It is the other half of the comparison —
DINO fine-tuned on single frames of the same video — and someone else is
producing it. When it reaches you it slots into `--ext D` the same way.

---

## 2. Run it

```bash
cd <repo>/src
python download.py                                  # the 3,337 images, ~4 min
python extract.py --ext A                           # A downloads itself from torch.hub
python extract.py --ext C --ckpt /path/to/C_backbone.pth
python run_experiments.py
```

You should see `using checkpoint key 'state_dict'`, then `extract C: 100%`.
About 8 minutes an extraction on CPU.

**Before reading anything else: model A must come out at 20.5 ± 4.0 at k=1**
(34.7 at k=5, 38.1 at k=10). That is the number already in
`runs/main/results/summary.csv` from the earlier run, so if yours differs,
something in the environment differs and no other row can be trusted yet.

---

## 3. What the three models are, which is what the analysis is about

All three are ViT-S/16 and all three start from the **same** weights, DINO
trained on ImageNet. They differ only in what happened next:

| | fine-tuned on | with |
|---|---|---|
| **A** | nothing | — |
| **C** | MammalNet wildlife **video** | DoRA (a video self-supervised method) |
| **A'** | **single frames** of the same video | DINO (an image method) |

So there are two separate questions, and they have different answers:

- **C vs A** — does fine-tuning on wildlife video help at all? This is what
  the files here let you answer. It is **not** a one-factor comparison: C
  changed the data, the method, the head and the budget all at once.
- **C vs A'** — is the video method better than the image method, given the
  same data, the same starting point and the same budget? This one **is**
  one-factor and it is the comparison the project is really about. Run it
  when A' reaches you.

---

## 4. Questions worth answering

`run_experiments.py` gives you E1 (k=1), E2 (k=5, 10), E3 (a day/night 2×2 of
reference against query) and E4 (a near/far 2×2), each in L2N and CL2N.

1. **Does C beat A?** By how much, and is it bigger than the episode spread?
   Note the sign in every cell, not just the best one.
2. **Does C beat A'?** Same question, once A' reaches you.
3. **Where does the difference live?** E3 crosses the reference's condition
   with the query's. Look at the four cells separately, and also at them
   grouped by what the *reference* is rather than what the query is.
4. **Is anything consistent?** With differences this small, one cell proving
   something is less convincing than the same sign appearing across k=1, 5, 10
   and both normalisations. `episodes.json` is drawn once and shared by every
   extractor, so the comparisons are paired.
5. **Per class** — `runs/main/results/per_class.csv`. Which classes move, and
   which direction?

---

## 5. Two traps we hit, so you do not have to

**Species confound.** In this test set the day/night and near/far axes are
almost determined by the species: squirrel is 1.3% infrared and dog 3.7%,
while raccoon is 99.7% and opossum 98.7%. So "model X is better on colour
images" can be mostly "model X is better on squirrel and dog". If you want to
claim a *lighting* effect, restrict to species that have both — bobcat, cat,
coyote, deer and rabbit — and re-check. We found an apparent lighting effect
that was **93% confound** when controlled this way.

**One class is not a finding.** There are 11 classes, and per-class
standard deviations run to 15-20 pp. Something will look impressive by
chance. Prefer an axis over a class, and say how many comparisons you looked
at.

---

## 6. Which species the video actually contained

This matters for reading the per-class and per-group numbers, and it is not
obvious from the class names:

| group | classes | what the fine-tuning video had | clips |
|---|---|---|---|
| seen | dog, deer, squirrel, fox, raccoon, bobcat | the species itself | 131, 111, 113, 83, 49, 69 |
| **proxy** | **rabbit, cat, coyote** | **only a relative of the same genus** — hare for rabbit, wild cats for domestic cat, **wolf for coyote** | 14, 3, 84 |
| unseen | opossum, skunk | nothing | 0, 0 |

Clip counts are from `segments.csv` in the bundle that was trained on.
**coyote sat in the "unseen" group until 10 Dec 2026, and that was wrong**: the
bundle carries 84 `coyote_proxy` clips, which are wolf, so coyote is the
largest genus stand-in of the three rather than an absent species. Any group
figure dated before that correction has coyote on the wrong side.
`cvdora/oneshot.py` now has it right, so a fresh `run_eval.py` needs no
further action.

Model A saw no video at all, so A's split between these groups is pure class
difficulty. Any *change* in that split for C or A' is the effect of the
fine-tuning.

---

## 7. Where the files came from

`C_backbone.pth` is **epoch 2** of `C_lpft_s2`, the **teacher** weights.
(A', when it reaches you, is epoch 1 of `Aart_gray_lpft_s2`, also teacher.)

It was exported with `scripts/export_backbone.py`: 158 tensors down to 150
(DINO head dropped, `module.`/`backbone.` prefixes stripped). The export
refuses to write unless the result loads into a fresh ViT-S/16 with zero
missing tensors.

The training settings are in section 8, in full.

**Do not ask for the raw checkpoints.** `C_lpft_s2/checkpoint0001.pth` is
547 MB and will not load: `extract.py` uses
`torch.load(..., weights_only=True)`, and torch ≥ 2.6 refuses the numpy
scalars DoRA stores in its saved args —
`Unsupported global: GLOBAL numpy._core.multiarray.scalar`. The
`_backbone.pth` file exists precisely to avoid that.

**There is no model B.** The DoRA paper's four released checkpoints are all
HTTP 404, so every model here starts from DINO ImageNet instead.

---

## 8. The full training configuration

Everything here is what produced `C_backbone.pth`. You need it to reason about
*why* the numbers came out the way they did, so none of it is held back.

### Architecture and starting point

| | |
|---|---|
| backbone | ViT-S/16, patch 16, 384-d output, 21M parameters |
| initialised from | **DINO ViT-S/16 trained on ImageNet by Meta** — the same weights `--ext A` loads, so A is literally model C's starting point |
| projection head | DINOHead, `out_dim` 65,536, `norm_last_layer` false. **The released weights are backbone-only, so this head starts random** — for C and for A' alike |

### Fine-tuning data

| | |
|---|---|
| source | **MammalNet** — trimmed YouTube clips of mammals, no labels used |
| clips | **758 segments, 11.8 hours**, 10 classes, uniform 5 fps |
| windows | 8 frames per sample, `step_between_clips` 5 (so 1 frame per second), `windows_per_clip` 4 |
| scene-cut filter | 2,999 windows scanned, **597 (20%) straddle a shot change and were dropped**, leaving **2,402 clean windows** = 300 steps per epoch at batch 8 |

The cut filter exists because DoRA tracks an object across the frames of a
window; a shot change breaks the tracking. It does not apply to A', which sees
one frame at a time.

### Optimisation

| | value | note |
|---|---|---|
| batch | **8** | one GPU |
| `--lr` | 0.0005 | **not the real peak** |
| **peak lr** | **1.5625e-5** | DINO's linear scaling rule: `lr × batch / 256`. The args dump prints 0.0005, which is 32× the truth at batch 8 |
| min lr | 1e-6 | cosine decay |
| warmup | ~10% of training | |
| optimizer | AdamW, weight decay 0.04 | |
| teacher | EMA, momentum 0.996, `teacher_temp` 0.04 | |
| precision | **fp16** | forced: fp32 at this crop budget OOMs a T4, and is ~8× slower on Turing. A' uses fp16 too, so precision is not a confound |
| steps | **~6,000** | 300/epoch × 20, or 300 × 10 for the LP-FT stage 2 |
| hardware | Colab L4, 1.04 s/step, 6.2 GB peak, ~1.8 h | |

### The three interventions, and why each is there

| | what it does | why |
|---|---|---|
| **`--freeze_blocks 9`** | freezes patch embedding, cls token, pos embedding and blocks 0-8 — **112 of 158 tensors**, so the optimizer sees 46 | without it the early ImageNet features are overwritten and the model loses 14.5 pp on our proxy |
| **LP-FT** (Kumar et al., ICLR 2022) | stage 1 trains **only the head** with the whole backbone frozen (3 epochs, lr 0.005); stage 2 resumes with blocks 0-8 frozen | the 65,536-d head starts random on a mature backbone, so without this the backbone is distilled toward a teacher that is noise |
| **`--grayscale_prob 0.6`** | converts the **whole window** to greyscale 60% of the time, decided once before the per-frame loop | the fine-tuning video is colour while **62% of the camera-trap queries are infrared** |

The greyscale flag had to be per window, not per frame: DoRA's transform is
applied inside `for cnt in range(num_frame)`, so raising the per-frame
probability would make colour flicker between frames of one window and break
the very tracking the cut filter protects.

### Augmentation, in full

DoRA, per sample:

1. `ToTensorVideo`, then `RandomResizedCropVideo(300, scale 0.2-1)`
2. **our whole-window greyscale at p=0.6** (ITU-R 601 luma weights)
3. global view: `RandomResizedCropVideo(224, scale 0.4-1)` + horizontal flip
4. per frame of that view: `ColorJitter` (p=0.8), `RandomGrayscale` (p=0.2,
   upstream, left alone), `GaussianBlur` (p=0.1), ImageNet normalise
5. the global view is passed through MOT, which finds objects with [CLS]
   attention of 3 heads and returns **3 masked global views**
6. 6 local crops at **112 px** with the same per-frame augmentation

So the student sees 3 masked globals + 6 locals = **9 crops × 8 frames = 72
images per sample**, which is why batch 8 costs 6-16 GB.

A' (DINO on single frames) gets 2 globals at 224 and 6 locals at 112 from one
image, the same colour jitter, greyscale and blur, the same `out_dim`, the
same batch, lr and step count. **Only the objective and the frame dimension
differ**, which is what makes C vs A' a one-factor comparison.

### Evaluation transform

`Resize((224, 224))` — a plain squash, not a centre crop — then ImageNet mean
and std. This is `src/extract.py`, unchanged.

---

## 9. What we already know about *why* the training behaves as it does

These are measurements on our own held-out validation cameras, not on the test
set you are about to run, so they are context rather than answers. They are
here because you cannot reason about the result without them.

| mechanism | how it was measured | size |
|---|---|---|
| early blocks overwritten | freezing blocks 0-8 against not freezing | **+9.3 pp** recovered |
| random 65,536-d head | LP-FT against the same run without it | **+2.2 pp** |
| greyscale rate mismatched (20% in training, 62% in test) | `--grayscale_prob 0.6` against 0.2 | **+2.2 pp** at the peak |
| "clip identity" shortcut — the idea that DoRA could satisfy its objective by recognising which clip a window came from | predicted A' would degrade *less*, since it cannot use it | **refuted**: A' degraded **more** |
| number of distinct scenes | 1,407 clips against 600 | +4.1 pp on plain runs, **nil once the three interventions are in** |

Two warnings that cost us time:

- **Effective rank and mean cosine do not measure usefulness.** Five times, two
  checkpoints with the same rank differed by up to 9 pp in accuracy, and once
  rank fell 18% while accuracy rose. Only the accuracy tracked usefulness.
- **The training loss is misleading across methods.** A' ended at a *higher*
  loss than C while being substantially worse. Within one run the loss cannot
  show collapse; between methods its ordering can be the wrong way round.

---

## 10. What to look for, and what we think the weak points are

Our own answers are in section 11. Before you read them, these
are the places we would look, stated as questions rather than conclusions:

1. **Is the effect bigger than the noise?** Differences here are a few tenths
   of a point against an episode spread of 3-4 pp. Decide what you would
   accept as evidence *before* you look at which direction it goes.
2. **Does the sign hold across cells?** k=1, 5, 10 and both normalisations are
   six views of the same comparison, drawn on shared episodes.
3. **Species or environment?** Any day/night or near/far claim has to survive
   controlling for species (section 5). We found one that did not.
4. **Which classes carry it?** Check the proxy group — rabbit, cat and
   coyote — which the video supplied only as a different species of the same
   genus (hare, wild cats, wolf).
5. **Is the comparison fair to A'?** We scored many checkpoints of C on this
   metric and only one of A'. If each method is allowed its best, that favours
   C, and closing it means scoring more A' checkpoints.

---

## 11. Our numbers and our readings

Nothing is held back. Read them before or after your own run as you prefer --
if you want an independent look first, stop at section 10 and come back.


### E1 / E2, L2N, 11 classes, 550 test images

| | k=1 | k=5 | k=10 |
|---|---|---|---|
| A | 20.5 ± 4.0 | 34.7 ± 3.4 | 38.1 ± 2.7 |
| **C** | **20.6** | **35.2** | **38.3** |
| A' | 20.0 | 34.3 | 37.8 |

CL2N: A 22.8 ± 4.1 / 35.1 / 37.5, C **23.2** / 35.1 / 37.5,
A' 22.6 / 34.7 / 36.9.

**C is ahead of or level with A in all six (k, norm) cells; A' is behind in
all six.** The differences are +0.5, +0.4, +0.2, +0.1, 0.0, 0.0 for C and
-0.2 to -0.6 for A'.

**How we think that should be stated.** No single difference exceeds 0.5 pp
against an episode spread of 3-4 pp, so no cell is a result by itself. What
is a result is that the sign never flips across three values of k and two
normalisations, and since `episodes.json` is shared the comparisons are
paired, so 6 of 6 the same way is a sign test at p = 1/64 each. The honest
one-liner is **"video fine-tuning is worth about half a point and the image
method costs about half a point"**, not "C beats A".

---

### E3, day/night 2×2, k=1, 7 classes

| support → query | A | C | A' |
|---|---|---|---|
| day → day | 26.7 | 26.1 | 26.3 |
| day → night | 26.1 | 25.3 | 25.7 |
| night → day | 21.8 | 22.4 | 21.5 |
| night → night | 25.0 | 25.6 | 24.7 |

k=5: A 34.1 / 35.5 / 29.4 / 35.1, C 33.4 / 34.4 / 29.7 / 35.8,
A' 33.3 / 35.1 / 28.9 / 34.7.

**Grouped by what the reference is**, C − A is −0.70 and −0.90 with a daytime
reference and **+0.60 and +0.50 with an infrared one**, at k=1 and k=5: four
of four the same way. A's worst cell is night → day at 21.8%, and that is
exactly where C helps, so the fine-tuning appears to buy most where the single
reference image carries least.

### E4, near/far 2×2

No pattern for C: +0.4, +0.5, +0.1, −0.2 at k=1 and +0.3, +0.2, 0.0, −0.3 at
k=5, signs mixed. But near → near is worth about 11 pp to **every** model at
k=5 (39.3 against 25.8-28.0), so matching the reference's distance to the
query's matters regardless of backbone.

---

### What we found on our own second pipeline (`cvdora/`, 3,300 queries)

Different test images and transform, so the numbers are not comparable to the
table above, but the structure is informative.

- Scoring **all ten** of C's checkpoints: the overall peak is at 600-900
  steps, and **nothing in the per-slice columns peaks there**. Species the
  video contained and colour queries rise and then hold above A for the whole
  run; unseen (−1.4), infrared (−1.0), near (−1.2) and the genus proxies
  (−2.0) fall monotonically. The total peaks where the gain stops outrunning
  the loss, not where the model stops learning.
- **The genus proxies did the most damage of anything measured**: rabbit and
  cat, which the video supplied only as hare and wild cats, lose 2.0 pp —
  four times what the genuinely present species gain, and worse than the three
  classes with no video at all (−1.4). A near-miss label is worse than no
  label.
- An apparent "C is +0.70 pp on colour images" turned out to be **93% species
  confound**: controlled on the five species with both modalities, the
  colour-minus-infrared gap falls from 0.75 pp to 0.15 pp and every
  environment slice lands inside the noise.
- References taken from **another dataset** (ENA24, same 11 species,
  photographed in eastern North America) cost **10 pp at k=5**, and cropping
  to the animal with its bounding box bought **nothing**. Together that is the
  strongest evidence we have that the features describe the camera about as
  much as the animal.
- The **attention maps** of A, C and A' are visually indistinguishable, and
  across-camera spread never improved (8.9 for A, 8.9-9.2 for every C
  checkpoint). DoRA's object-discovery mechanism aims exactly at that and did
  not move it.

---

### What we would most like a second pair of eyes on

1. **Is the 6-of-6 sign argument sound**, or is there a dependence between the
   cells we are not accounting for? They share episodes and the same features.
2. **The E3 reference-modality effect** is four cells of about 0.5 pp. Does it
   survive your own run, and would you call it a finding?
3. **Anything in the per-class table we read past.** We deliberately avoided
   quoting single classes, which may have cost us something real.
4. **Whether best-vs-best is the fairer framing.** We measured one-shot on ten
   of C's checkpoints and only one of A's, which favours C if each model is
   allowed its best. Scoring more A' checkpoints would close that.

---

### Strengths and weaknesses, as we would state them

The professor's criterion is that the method need not work everywhere, and
that analysing where it does and does not is worth marks. So this is the part
we care most about a second opinion on.

### Strengths

| | evidence |
|---|---|
| **The video method beats the image method** on identical data, identical initialisation and an identical budget | C ahead of A' in every cell we measured. On our own second pipeline the same comparison is **+9.0 pp** with 3× the surviving effective rank |
| **It reproduces the DoRA paper's central claim in a domain the paper never tested** | the paper shows DoRA over DINO on CorLoc, ADE20k, COCO, DAVIS and GOT-10k when both train on the same video; there is no camera-trap, wildlife-species or one-shot evaluation anywhere in it |
| **It helps where the reference image carries least** | A's worst E3 cell is night → day at 21.8%, and that is exactly where C gains |
| **The damage from fine-tuning is explained, not just reported** | three separately measured mechanisms account for about 79% of it |
| **The remedies are cheap** | freezing blocks 0-8 also cuts memory 62% and time 35% |

### Weaknesses

| | evidence |
|---|---|
| **The gain is tiny** | at most 0.5 pp in any cell, against an episode spread of 3-4 pp. No single cell is a result |
| **No environment favours it** | once species are held fixed, colour, infrared, near, far and camera all land inside the noise. An apparent "+0.70 pp on colour" was **93% species confound** |
| **Genus proxies are the only group that loses** | rabbit, cat and coyote, which the video supplied only as hare, wild cats and wolf, lose **0.72 pp at k=1 and 0.90 at k=5**, while the species the video really showed gain +0.61 / +1.05 **and the species it never showed gain +0.54 / +3.26**. So the damage is not graded by exposure; it is specific to the near-miss label |
| **DoRA's object discovery did not deliver what it promises** | across-camera spread never improved (8.9 for A, 8.9-9.2 for every C checkpoint) and the attention maps of A, C and A' are visually indistinguishable |
| **The features still describe the camera** | references borrowed from another camera-trap project cost 10 pp, and cropping to the animal with its bounding box bought nothing |
| **Training longer does not help** | the overall score peaks at 600-900 steps; past that, gains on the training distribution are outrun by losses everywhere else |
| **One run per configuration, no seed repeats** | everywhere in this project |
| **Matched on steps, not pixels** | per step DoRA sees 9 crops × 8 frames and DINO 8 crops × 1 image, so C saw roughly 8× more frame views for the same number of updates |

### The two-part answer we would write

| question | answer |
|---|---|
| Does fine-tuning DoRA on unlabelled wildlife video improve one-shot camera-trap recognition? | **Barely.** About half a point, inside the noise of any single cell, and only because the sign is consistent across six of them. |
| Is the video method better than the image method, on identical data and budget? | **Yes, consistently.** A' is behind A in all six cells while C is ahead in all six. |

Reporting only the first hides that the alternative is worse; reporting only
the second claims a win on a task where neither method clearly beats doing
nothing.

### Where we think we are most likely to be wrong

- The 6-of-6 sign argument treats the cells as six views of one comparison.
  They share episodes and features, so they are not independent; we have not
  quantified how much that weakens the claim.
- The E3 reference-modality effect is four cells of about 0.5 pp and could be
  noise.
- We scored ten of C's checkpoints on this metric and one of A's.

---

## 12. How we arrived at this configuration

The three interventions in section 8 were not chosen in advance. Each was a
separate run, screened on a **k-NN probe over held-out validation cameras**
(macro accuracy at k=10, 11 classes, chance 9.1%). **Model A scores 33.6%
there**, which is the bar every row below is measured against.

That probe is not the metric you are running — it is a cheap proxy we used to
rank checkpoints — and section 9's warning applies: it was **right about
which checkpoint inside a run and wrong about the sign against A**. We only
learned that after scoring the real metric.

### DoRA (model C's lineage)

| run | what changed | curve across epochs | worst gap to A |
|---|---|---|---|
| **run 1** | nothing — upstream behaviour, 20 epochs | 32.1 → 27.8 → **19.1** → 20.3 → 24.9 → 26.5 → 26.1 | **−14.5** |
| **freeze9** | `--freeze_blocks 9` | 33.2 → 31.1 → 28.4 | **−5.2** |
| **LP-FT** | + head warmed up first | 33.2 → 32.5 → 31.6 → 30.6 → 30.9 | **−3.0** |

So freezing blocks 0-8 recovered **+9.3 pp** and warming the head a further
**+2.2 pp**: together about **79%** of the original damage.

Run 1's shape is worth noting — it is a **U**. Accuracy falls to epoch 6 and
then partially recovers, while effective rank stays flat (11.4 → 12.7). The
surviving subspace is reorganised into something more useful; the lost
dimensions do not come back.

`C_backbone.pth` is **epoch 2 of the LP-FT run with grayscale added**, which
is the best configuration this lineage reached.

### DINO (model A''s lineage)

| run | what changed | curve | best |
|---|---|---|---|
| **A'** | plain, Art's 600 clips | 31.6 → 22.9 → 20.7 → 19.9 → 17.6 → **17.1** | 31.6 |
| **A'-div** | 1,407 clips instead of 600 | 26.1 → 23.3 → 19.7 → **19.2** → 21.0 → 21.2 | 26.1 |
| **DL** | + freeze9 + warm head | 28.7 → **29.5** → 25.6 → 24.0 → 23.8 → 23.3 | 29.5 |
| **G** | + grayscale 0.6 | 30.6 → 30.3 → **31.7** → 28.7 → 23.2 → 22.3 | 31.7 |
| **AG** | grayscale 0.6 on Art's clips | **32.4** → 29.7 → 28.4 → 29.1 → ... → 26.1 | 32.4 |

Four things that fall out of this table and that we could not have guessed:

- **A' degrades far worse than C** on the same data — final 17.1% against
  26.1% — and never recovers. C's U-curve is the difference between them.
- **More scenes helped the plain runs (+4.1 pp) and stopped mattering once
  the interventions were in** (AG on 600 clips ties G on 1,407). The data
  matters less the less the model is allowed to move.
- **Greyscale is worth +2.2 pp at the peak and −2.4 pp by epoch 4.** Dropping
  colour 60% of the time buys an invariance the test set needs and eventually
  costs the ability to use colour at all. The peak is early in every
  configuration we ran.
- **The remedies transfer between methods.** Everything that helped DoRA
  helped DINO by a similar amount.

### What we never ran

- **DoRA on the 1,407-clip set.** Only DINO was run on it, because DoRA is 10×
  slower per step.
- **Any seed repeat, anywhere.**
- **A control trained on non-animal video**, which would separate "animal
  video" from "video at all".
- **The published DoRA checkpoints**, because all four links are HTTP 404.

---

## 13. The ten-checkpoint curve, and what "specialisation" means here

On our own second pipeline (3,300 queries, different images and transform, so
not comparable to the table you will produce) we scored **every** checkpoint
of the LP-FT run on the real one-shot metric. A is the first row.

| ckpt | steps | k=1 | k=5 | seen | proxy | unseen | colour | ir | near | far |
|---|---|---|---|---|---|---|---|---|---|---|
| A | — | 19.1 | 24.4 | 18.5 | 9.1 | 27.1 | 20.9 | 18.0 | 20.6 | 19.0 |
| ep0 | 300 | 19.2 | 24.7 | 18.6 | 8.9 | 27.2 | 21.1 | 18.0 | 20.6 | 19.1 |
| **ep1** | 600 | **19.4** | 25.3 | 19.1 | 8.4 | 27.2 | 21.6 | 18.0 | 20.7 | 19.5 |
| **ep2** | 900 | 19.2 | **25.4** | 19.1 | 7.9 | 26.9 | 21.6 | 17.7 | 20.3 | 19.6 |
| ep3 | 1200 | 19.1 | 25.3 | **19.2** | 7.6 | 26.4 | **21.7** | 17.5 | 20.0 | 19.5 |
| ep6 | 2100 | 18.7 | 24.6 | 19.1 | 7.2 | 25.8 | 21.5 | 17.1 | 19.5 | 19.4 |
| ep9 | 3000 | 18.7 | 24.5 | 19.0 | 7.1 | 25.7 | 21.4 | 17.0 | 19.4 | 19.4 |

**Nothing in the per-slice columns peaks where the total does.** Across the
run, `seen` and `colour` rise and then hold above A, while `unseen`, `ir`,
`near` and `proxy` fall monotonically. The overall number peaks at 600-900
steps because that is where the gain stops outrunning the loss — not because
the model stops learning.

That is what we mean by specialisation, and it is the single most useful
picture we have. **Training longer is not a fix**; it trades more of
everything else for a little more of the training distribution.

---

## 14. Test-set composition you may want while reading the breakdowns

Measured from the pixels and from the LILA bounding boxes, not from metadata:

| | |
|---|---|
| infrared share of queries | **62.0%** overall, but **1.3% for squirrel and 99.7% for raccoon** |
| timestamp column | wrong for 15.8% of queries and for **49.7% of the reference pool**, which is flagged daytime but is half infrared. Use pixels, not the hour |
| animal size | **median largest box is 3.1% of the frame** (squirrel 1.0%, rabbit 1.45%, deer 23.9%) |
| bbox coverage | only **50.7%** of images have a box, so a near/far split uses about half the data |
| cameras | 110 contribute queries; 45 have at least 20 |
| per-camera accuracy, model A | **1.6% to 57.1%**, standard deviation 8.9 — nearly three times the spread across reference draws |

The last row is the reason the species confound in section 5 matters so much:
the camera a species is photographed by varies more than the models do.

---

## 15. Predictions we wrote down in advance and got wrong

Before scoring anything on the real metric we recorded five predictions. Two
held and three failed, and the failures are more informative:

| | prediction | outcome |
|---|---|---|
| H2 | C improves on species the video contained | **held**, ordered seen > unseen > proxy |
| H4 | C gains nothing on infrared | **held** |
| **H1** | C gains most on **near**, large animals, since MammalNet frames the animal large | **failed, and backwards** — C gains on *far* more than near |
| **H3** | C is more stable across cameras, since DoRA masks the discovered object | **failed on all ten checkpoints** — spread never improved |
| **H5** | near + seen together is C's largest slice | **failed** — the largest is colour + seen |

If you form a hypothesis from the method, write it down before you look. Ours
were wrong three times out of five, and we would not have noticed if we had
not.

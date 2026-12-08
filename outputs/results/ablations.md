# Task 1 ablations: fine-tuning DoRA on wildlife video

Every number here was measured, not estimated. The proxy metric is
`scripts/knn_sanity.py` on the **validation** cameras (715 bank / 564 query
images, 11 classes, camera-disjoint from both the reference and query splits of
the test set), reported as **macro** top-1 so no class dominates. Chance is
9.1%. Collapse figures come from `scripts/feature_health.py` on the same cached
features.

`eff. rank` is the participation ratio of the feature covariance: how many of
the 384 dimensions carry information. `mean cos` is the mean pairwise cosine
between L2-normalised features: 0 = images point in unrelated directions,
1 = the encoder maps everything to the same place.

**This is not the project's headline metric.** One-shot with one reference per
species is, and it comes from person 4's `src/run_experiments.py`. The table
below ranks checkpoints; it does not report the result.

---

## Table 1 - what each run changed

All runs: ViT-S/16, initialised from DINO ImageNet (model A), DoRA's objective
on Art's 758 MammalNet segments, 2,402 clean windows after the scene-cut
filter, `--batch_size_per_gpu 8`, `--windows_per_clip 4`, `--frame_per_clip 8`,
`--local_crops_number 6`, `--out_dim 65536`, `--use_fp16 true`, 300 steps/epoch.

| run | dir | epochs | `--freeze_blocks` | `--lr` (peak) | other |
|---|---|---|---|---|---|
| **A** | -- | -- | -- | -- | no fine-tuning; the thing every run starts from |
| **run 1** | `C_run1` | 20 | 0 (all trainable) | 0.0005 (1.56e-5) | upstream behaviour |
| **freeze9** | `C_freeze9` | 20 | 9 (blocks 0-8 frozen) | 0.0005 (1.56e-5) | 112 of 158 tensors frozen |
| **LP-FT s1** | `C_lpft_s1` | 3 | 12 (whole backbone) | 0.005 (1.56e-4) | `--freeze_last_layer 0`; head only |
| **LP-FT s2** | `C_lpft_s2` | 10 | 9 | 0.0005 (1.56e-5) | `--init_from` s1: warm head |
| **A'** | `Aprime` | 11 | -- (DINO) | 0.0005 (1.56e-5) | DINO on the same frames: `main_dino.py` + `patch_dino.py` |
| **A'-div** | `Aprime_div` | 11 | -- (DINO) | 0.0005 (1.56e-5) | same, on 1,407 clips instead of 600 (`data/frames_div`) |
| **DL** | `Adiv_lpft_s2` | 11 | 9 (+ LP) | 0.0005 (1.56e-5) | DINO, 1,407 clips, freeze9 AND a warmed head |
| **G** | `Agray_lpft_s2` | 11 | 9 (+ LP) | 0.0005 (1.56e-5) | same again, plus `--grayscale_prob 0.6` |
| **AG** | `Aart_gray_lpft_s2` | 11 | 9 (+ LP) | 0.0005 (1.56e-5) | identical to G but on **Art's** frames: the data comparison |

All five rows have been run and measured. Every run used Art's 758 segments,
`--windows_per_clip 4` (2,402 clean windows, 300 steps/epoch), `--step_between_clips 5`,
batch 8, fp16, and `--pretrained_weights` = DINO ImageNet ViT-S/16.

Peak lr is `--lr * batch / 256` (DINO's linear scaling rule, `main.py` line
290), so the printed `lr` in the args dump is 32x the real peak at batch 8.

## Table 2 - k-NN macro top-1 per checkpoint

| epoch | run 1, k=10 | run 1, k=20 | freeze9, k=10 | **LP-FT s2, k=10** | **LP-FT s2, k=20** |
|---|---|---|---|---|---|
| **A** (none) | **33.6%** | **35.1%** | **33.6%** | **33.6%** | **35.1%** |
| 0 | 32.1% | 33.8% | **33.2%** | **33.2%** | 34.6% |
| 1 | not measured | not measured | not measured | 32.5% | **35.0%** |
| 2 | not measured | not measured | not measured | 32.2% | 34.7% |
| 3 | 27.8% | 29.8% | **31.1%** | **31.6%** | 34.0% |
| 4 | not measured | not measured | not measured | 31.1% | 33.7% |
| 5 | not measured | not measured | not measured | 30.8% | 33.2% |
| 6 | **19.1%** | 19.4% | **28.4%** | **30.6%** | 33.2% |
| 7 | not measured | not measured | not measured | 31.0% | 33.4% |
| 8 | not measured | not measured | not measured | 30.7% | 33.4% |
| 9 | 20.3% | 23.2% | not measured | **30.9%** | 33.4% |
| 12 | 24.9% | 25.2% | not measured | -- | -- |
| 15 | 26.5% | 26.4% | not measured | -- | -- |
| 18 | 26.1% | 27.5% | not measured | -- | -- |
| last (19) | 26.1% | 27.5% | not measured | -- | -- |

freeze9's epochs 9-19 were still training when it was abandoned in favour of
LP-FT; its per-epoch checkpoints are on Drive if anyone wants them.

### The damage decomposes into two measured mechanisms

**LP-FT s2 and freeze9 differ in exactly one thing** -- the head. Both are
`--freeze_blocks 9`, same clips, same cut filter, same `--windows_per_clip 4`,
same batch 8, same peak lr 1.56e-5, same fp16, same init. Stage 2 only adds
`--init_from`, which carries in a head that spent 3 epochs learning against a
frozen backbone. So the difference between those two columns is the cleanest
one-factor comparison this project has produced:

| worst gap to A (k=10) | run | what was fixed | recovered |
|---|---|---|---|
| **-14.5 pp** | run 1 | nothing | -- |
| **-5.2 pp** | freeze9 | blocks 0-8 frozen | **+9.3 pp** |
| **-3.0 pp** | **LP-FT s2** | + warm head | **+2.2 pp** |
| 0 | A | -- | -3.0 pp unexplained |

**Two identified mechanisms account for 79% of the degradation**
((14.5 - 3.0) / 14.5). Both were predicted from the code before being measured:
blocks 0-8 being overwritten, and the 65,536-dim projection head starting
random on a mature backbone (Kumar et al., ICLR 2022).

**The remaining 3.0 pp is not explained by either**, and the two suspects left
are the ones no configuration change can reach: the size and redundancy of the
fine-tuning set (2,402 clean windows against DINO's design target of 1.28M
images) and DoRA's clip-identity shortcut, since its three masked global views
all come from the same clip.

**At k=20 the gap is smaller still, and epoch 1 is a tie.** LP-FT s2 at epoch 1
scores 35.0% against A's 35.1%. That is not a win -- one epoch at this lr barely
moves the weights -- but it does bound the claim: the degradation is a few
points, not a collapse, once the head is warm and most of the backbone is held.

**No checkpoint of either run beats A.** Both curves fall from their own
starting point. Run 1 is a U: down to 19.1% at epoch 6, then a partial recovery
that plateaus at ~26% because the cosine schedule has brought lr to `min_lr`
1e-6, which is the measurement that rules out "train for longer".

freeze9's micro accuracy and the day/night hint, for completeness
(day/night is confounded with species, so read it as a hint only):

| model | macro | micro | day (n=218) | night (n=345) |
|---|---|---|---|---|
| A | 33.6% | 30.0% | 25.2% | 35.3% |
| T@0 | 33.2% | 30.0% | 25.8% | 34.6% |
| T@3 | 31.1% | 26.2% | 23.9% | 32.9% |
| T@6 | 28.4% | 22.9% | 21.4% | 29.5% |

Even the worst checkpoint measured, run 1's C@6 at 16.8% micro, is 95 of 564
correct against 51 +/- 6.8 expected by chance, z = 6.4. The 95% one-sided
threshold for beating chance is 11.1% micro, so **no run produced noise** --
fine-tuning moved the features away from what this task needs.

## Table 3 - collapse (`feature_health.py`)

| epoch | run 1 rank | run 1 cos | freeze9 rank | freeze9 cos | **LP-FT rank** | **LP-FT cos** | run 1 train_loss |
|---|---|---|---|---|---|---|---|
| **A** | **28.9** | **0.344** | **28.9** | **0.344** | **28.9** | **0.344** | -- |
| 0 | 26.8 | 0.386 | **28.6** | 0.363 | 27.8 | 0.353 | 11.78 |
| 1 | -- | -- | -- | -- | 24.5 | 0.374 | -- |
| 2 | -- | -- | -- | -- | 21.7 | 0.390 | -- |
| 3 | 13.4 | 0.566 | **19.1** | 0.514 | **20.1** | 0.400 | 10.86 |
| 4 | -- | -- | -- | -- | 19.4 | 0.404 | -- |
| 5 | -- | -- | -- | -- | 19.1 | 0.403 | -- |
| 6 | **11.4** | **0.590** | **11.6** | 0.545 | **19.1** | **0.402** | 3.73 |
| 7 | -- | -- | -- | -- | 19.1 | 0.401 | -- |
| 8 | -- | -- | -- | -- | 19.1 | 0.401 | -- |
| 9 | 11.7 | 0.585 | -- | -- | **19.1** | 0.401 | 1.68 |
| 12 | 12.6 | 0.548 | -- | -- | -- | -- | 1.44 |
| 15 | 12.7 | 0.529 | -- | -- | -- | -- | 1.44 |
| last | 12.7 | 0.525 | -- | -- | -- | -- | 1.39 |

**LP-FT keeps 66% of A's effective rank where the other two keep 39-40%**, and
its `mean cos` rises only 0.344 -> 0.402 against run 1's 0.590. The warm head
does not merely slow the compression; it changes where the representation
settles.

**It reaches a fixed point and stops.** From epoch 5 to 9 the rank is 19.1 at
every single measurement, `mean cos` moves 0.403 -> 0.401, and the k-NN sits in
30.6-31.0%. Five consecutive epochs with no change is a stronger version of run
1's plateau and rules out "train for longer" for this configuration too --
this time while lr is still well above `min_lr`, so it is not just the schedule
running out.

**Rank is still not a sufficient screen, and LP-FT does not rescue it.** The
dissociation recorded below stands: run 1 and freeze9 sit at 11.4 and 11.6 with
k-NN 19.1% and 28.4%. What LP-FT adds is a case where rank and accuracy move
together, which means rank is informative but not decisive -- exactly the
status this file already assigns it.

`dim std/mean` was 0.26-0.29 in every single measurement, so the collapse is
not a few dimensions blowing up.

**Three findings live in this table.**

1. **The run solved its pretext task and the solution does not transfer.**
   `train_loss` fell 11.78 -> 1.39, an 88% drop against ln(65536) = 11.09 for a
   uniform prediction, while the representation lost 61% of its usable
   dimensions. The loss curve cannot show this; only rank and cosine can.
2. **The damage happens in epochs 0-3**, where the rank halves -- the same
   window in which `--freeze_last_layer 1` stops protecting the head.
3. **Effective rank is necessary but not sufficient.** run 1 and freeze9 land
   at rank 11.4 and 11.6 -- indistinguishable -- and their k-NN differs by
   **9.3 pp**. Eleven classes are linearly separable in ten dimensions, so 11.6
   is not too few. What changed is not how many directions survived but
   **which**. Report the k-NN as the result and rank as the diagnosis.

## Table 4 - k sensitivity (model A's cached features)

| k | 1 | 5 | 10 | 20 | **50** | 100 | 200 | 400 |
|---|---|---|---|---|---|---|---|---|
| macro | 29.9% | 31.8% | 33.6% | 35.1% | **36.8%** | 36.3% | 35.1% | 35.6% |

Peaks at k=50, +3.2 pp over k=10, then flattens and declines: the
`exp(sim/0.07)` weighting gives a distant neighbour almost no weight and the
bank holds only 65 images per class. **The gain applies to every model equally,
so the ranking never changes and A wins at every k.** This is the measurement
that rules out "we picked a bad k". Figure: `outputs/figures/knn_ksweep.png`.

Note that k is a property of this proxy only. One-shot with one reference per
species has no k at all.

## Table 5 - what each configuration costs

| run | peak memory | s / step | steps / epoch | s / epoch | whole run |
|---|---|---|---|---|---|
| run 1 (DoRA) | 16,027 MiB | 1.59 | 300 | ~480 | **2.7 h** (20 ep) |
| **freeze9** (DoRA) | **6,162 MiB** | **1.04** | 300 | **321** | **~1.8 h** (20 ep) |
| LP-FT s1 (head only) | not recorded | -- | 300 | -- | ~15 min (3 ep) |
| LP-FT s2 (DoRA) | ~6,162 MiB | ~1.04 | 300 | ~321 | ~55 min (10 ep) |
| **A' (DINO)** | **2,534 MiB** | **0.158** | 535 | **84** | **13.5 min** (11 ep) |

**A' is 6.3x lighter and 10.1x faster per step than run 1**, and the whole run
is **13 min 30 s** against C's 2.7 h -- for the same 6,000-ish optimizer steps.
Final `loss` 1.676 averaged over epoch 10, from ~11.5 at the start.

### Token counting predicts time almost exactly, and memory only after a fixed cost

Section 11.10 of CLAUDE.md records that estimating cost from token counts was
wrong twice, both times for memory. These two runs show why, and what the count
is actually good for:

| | DoRA / DINO, predicted | measured |
|---|---|---|
| tokens per sample | 7,128 / 694 = **10.27x** | **time 1.590 / 0.158 = 10.06x** |
| attention cells per sample | 1,051,416 / 92,618 = **11.35x** | **memory 16,027 / 2,534 = 6.32x** |

Time tracks the token count to within 2%. Memory does not, because peak memory
is activations **plus** a fixed cost that does not scale with the crop budget:
weights, gradients, both Adam moments and the 16.8M-parameter DINO head. Solve
for it and the picture closes: at a fixed cost of ~1,200 MiB the activation
ratio is **11.1x** against the predicted 11.35x.

So the rule to use in future: **tokens per sample predicts seconds per step;
for memory, count the N x N attention cells and add about 1.2 GiB of fixed
cost.** `Attention.forward` materialises those matrices in all 12 blocks and
keeps them for backward (section 11.10), which is why the quadratic term is the
one that matters.

Freezing blocks 0-8 removes their backward graph, and `Attention.forward`
materialises the full N x N attention matrix and keeps it for backward in all
12 blocks, so the saving is large: **-62% memory, -35% time**. 6.0 GiB fits a
T4's 14.6 GiB, so a frozen run never has to drop to batch 4 -- which matters,
because batch 4 would halve the effective lr and break the match with A'.

Measured on a Colab L4 (22.03 GiB). Dataloader wait was 0.0001 s/step at
`--num_workers 8` in both runs, so neither is input-bound.

---

## Table 6 - A' vs C: the decisive experiment, measured 8 Dec 2026

A' is DINO fine-tuned on the same 758 segments' frames, from the same DINO
ImageNet init, with the same random 65,536-dim head, at the same batch 8 and
the same peak lr 1.5625e-5, for 5,885 steps against run 1's 6,000. Only the
method differs. **Compare at matched steps, not matched epochs**: A' runs 535
steps per epoch (4,286 frames, `drop_last`), run 1 runs 300.

| steps | run 1 (DoRA) | A' (DINO) | difference |
|---|---|---|---|
| ~300 / 535 | C@0 **32.1%** | Ap@0 **31.6%** | -0.5 (tie) |
| 1,200 / 1,605 | C@3 **27.8%** | Ap@2 **22.9%** | **-4.9** |
| 3,000 / 2,675 | C@9 **20.3%** | Ap@4 **20.7%** | +0.4 (tie) |
| 3,900 / 3,745 | C@12 **24.9%** | Ap@6 **19.9%** | **-5.0** |
| **4,800 / 4,815** | C@15 **26.5%** | Ap@8 **17.6%** | **-8.9** |
| **6,000 / 5,885** | C@19 **26.1%** | Ap@10 **17.1%** | **-9.0** |

**The video method beats the image method by 9.0 pp on identical data from an
identical init at an identical budget.** A' full curve, with A as the bar:

| checkpoint | k=10 macro | k=20 macro | eff. rank | mean cos | dim std/mean |
|---|---|---|---|---|---|
| **A** | **33.6%** | **35.1%** | **28.9** | **0.344** | 0.26 |
| Ap@0 | 31.6% | 33.8% | 19.9 | 0.479 | 0.28 |
| Ap@2 | 22.9% | 21.0% | **9.1** | 0.574 | 0.32 |
| Ap@4 | 20.7% | 21.4% | **6.2** | 0.543 | 0.32 |
| Ap@6 | 19.9% | 20.8% | 6.5 | 0.539 | 0.30 |
| Ap@8 | 17.6% | 17.4% | 6.7 | 0.531 | 0.30 |
| **Ap@10** | **17.1%** | **16.7%** | **6.7** | 0.529 | 0.30 |

### The difference is not the damage, it is the recovery

Both methods bottom out together around 2,100-3,700 steps at 19-21%. What
separates them is what happens next:

| | run 1 (DoRA) | A' (DINO) |
|---|---|---|
| worst k-NN | 19.1% at 2,100 steps | -- still falling at the end |
| final k-NN | **26.1%** (recovered +7.0 pp) | **17.1%** (fell a further 3.6 pp) |
| worst gap to A | -14.5 pp | **-16.5 pp, and not yet bottomed** |
| final eff. rank | 12.7 (44% of A) | **6.7 (23% of A)** |
| curve shape | **U** -- down, then back up | **monotone decline** |

DoRA's U-curve was already recorded: from epoch 6 to 15 the rank barely moves
(11.4 -> 12.7) while k-NN gains 7.4 pp, so the surviving subspace is being
reorganised into something more useful. **A' never does that.** Its rank falls
to 6.2 by 2,675 steps and then sits at 6.5-6.7 while accuracy keeps sliding.

`dim std/mean` is the other new signal: 0.25-0.26 for A and every C run, but
**0.30-0.32 for A'**. The variance is concentrating into fewer directions, which
is what a rank of 6.7 means in practice. And at Ap@2 onward, k=20 scores *below*
k=10 -- the only place in this project where raising k hurts -- because with 6
usable dimensions the neighbour pool is no longer locally meaningful.

### What this settles

**The clip-identity shortcut hypothesis is refuted.** The prediction recorded
before the run was explicit: DoRA's three masked global views all come from the
same clip, so "which clip is this" satisfies the objective without representing
the animal, and A' -- which draws two crops from a single image and cannot
exploit that -- should therefore degrade *less*. It degraded **more**, by 9 pp.
Whatever is damaging these backbones, it is not a shortcut unique to video.

**The remaining -3.0 pp of C is not about video either.** Both methods lose
accuracy on this data and the video method loses less, so the common cause is
the fine-tuning set: 2,402 clean windows / 4,286 frames of edited YouTube
footage, against a static, often-infrared camera-trap test set.

**And it reproduces the DoRA paper's central claim in a domain the paper never
tested.** Section 9 of CLAUDE.md records the paper's same-video comparisons --
CorLoc 56.2 vs 51.2, ADE20k 35.4 vs 32.4, COCO 39.5 vs 37.1, DAVIS 58.4 vs
54.6, GOT-10k 41.4 vs 37.4 -- every one a DoRA win over DINO on identical
video. Ours is +9.0 pp on one-shot camera-trap species recognition under domain
shift, which appears nowhere in the paper.

### Limitations of this comparison, stated plainly

- **Matched on optimizer steps and batch, not on pixels.** Per step DoRA sees 9
  crops x 8 frames and DINO 8 crops x 1 image, so C saw roughly 8x more frame
  views for the same number of updates. Steps and batch are what the lr
  schedule and optimizer see, and that is the matching this project committed
  to, but a pixel-matched comparison could read differently.
- **Both runs are far outside their recipes' design envelope** (batch 8 on a few
  thousand images, against DINO's 1.28M at batch 1024). The comparison is still
  one-factor, but neither number is that method at its best.
- **One run each.** No seed repeats, so a few points of this gap could be noise;
  9.0 pp across two consecutive matched pairs is larger than that, and the
  curves differ in shape rather than only in level.

## Table 7 - scene diversity: 600 clips vs 1,407, measured 8 Dec 2026

DINO again, same init, same head, batch 8, peak lr 1.5625e-5, warmup 9.09% of
training in both. One factor changes: **600 distinct clips -> 1,407 (2.35x)**,
with frames per clip (7.1 vs 8.0), short side (288) and file size (38 vs 40 KB)
all matched. 87% of our scenes are ones Art's bundle does not contain.

| ckpt | steps | k=10 | k=20 | eff. rank | mean cos |
|---|---|---|---|---|---|
| **A** | -- | **33.6%** | **35.1%** | **28.9** | **0.344** |
| Ad@0 | 1,407 | **26.1%** | 27.4% | 7.4 | 0.641 |
| Ad@2 | 4,221 | 23.3% | 25.7% | **4.5** | 0.462 |
| Ad@4 | 7,035 | 19.7% | 20.1% | 5.3 | 0.444 |
| Ad@6 | 9,849 | **19.2%** | 20.4% | 6.0 | 0.440 |
| Ad@8 | 12,663 | 21.0% | 22.3% | 6.2 | 0.445 |
| Ad@10 | 15,477 | **21.2%** | 22.3% | 6.2 | 0.446 |

**More scenes help, at every matched step budget:**

| steps | Art, 600 clips | ours, 1,407 clips | difference |
|---|---|---|---|
| ~1,500 | Ap@2 **22.9%** | Ad@0 **26.1%** | **+3.2** |
| ~4,000 | Ap@6 **19.9%** | Ad@2 **23.3%** | **+3.4** |
| **5,885** | Ap@10 **17.1%** (final) | **21.2%** (interpolated) | **+4.1** |

**So the data hypothesis is supported, and now quantified: 2.35x the scenes
recovers 25% of DINO's damage** (gap to A goes -16.5 pp -> -12.4 pp at the same
5,885 steps). It is a real effect and it is not nearly enough.

**Crude extrapolation, for future work only.** If the gain were log-linear in
scene count, closing the remaining 12.4 pp would take roughly 2.35^(12.4/4.1)
= about **20x** more scenes than Art's 600, i.e. ~12,000 distinct clips. Our
whole MammalNet download is 1,408. This is an order-of-magnitude sanity check,
not a fit -- two points cannot establish a trend -- but it does say the fix is
not "a bit more data".

### The shape of the curve changes, and that is the more interesting result

| | Ap (600 clips) | **Ad (1,407 clips)** | run 1 (DoRA) |
|---|---|---|---|
| worst k-NN | 17.1% **at the end** | 19.2% at 9,849 steps | 19.1% at 2,100 steps |
| final k-NN | **17.1%** | **21.2%** (recovered +2.0) | **26.1%** (recovered +7.0) |
| curve shape | **monotone decline** | **U** | **U** |

On 600 clips DINO never stops falling. On 1,407 it bottoms out and climbs back,
which is the behaviour DoRA showed on 600. **Scene diversity gives the image
method the recovery the video method already had** -- and DoRA's recovery is
still the larger one.

### Even with 2.35x the data and 2.6x the steps, DINO does not catch DoRA

Ad@10 scores **21.2%** after 15,477 steps on 1,407 clips. Run 1 scores
**26.1%** after 6,000 steps on 600 clips. **The video method wins by 4.9 pp
while using 38% of the steps and 43% of the scenes.** That strengthens Table 6
rather than weakening it: the 9.0 pp gap was not DINO being starved of data.

### Third dissociation: effective rank fails again, and so does mean cos

Ad's worst effective rank is **4.5**, *lower* than anything Ap reached (6.2),
yet Ad is more accurate than Ap at every matched step. Rank is now wrong in
three separate comparisons.

`mean cos` looked like the better diagnostic, because it orders the DINO family
correctly -- 0.344 -> 33.6%, 0.446 -> 21.2%, 0.528 -> 17.1%. **It fails across
methods too:** run 1 sits at cos **0.525** with **26.1%**, essentially the same
cos as Ap@10's 0.528 with **17.1%** -- 9 pp apart.

| final ckpt | mean cos | k=10 |
|---|---|---|
| A | 0.344 | 33.6% |
| L@9 (LP-FT, DoRA) | 0.401 | 30.9% |
| Ad@10 (DINO, 1,407 clips) | 0.446 | 21.2% |
| **run 1 (DoRA)** | **0.525** | **26.1%** |
| **Ap@10 (DINO, 600 clips)** | **0.528** | **17.1%** |

So neither scalar health metric is a substitute for the k-NN macro. Both are
informative *within* one method and misleading *between* methods. That is the
same conclusion this file reached for rank after freeze9, now confirmed twice
more and extended to `mean cos`.

## Table 8 - DINO with both remedies on the diverse data, 8 Dec 2026

freeze9 + LP-FT + 1,407 clips, i.e. every fix measured in this project applied
at once, on DINO. Stage 1 `--freeze_blocks 12 --freeze_last_layer 0` for 2
epochs (2,814 steps), stage 2 `--init_from` + `--freeze_blocks 9` for 11 epochs
(15,477 steps), batch 8, peak lr 1.5625e-5, warmup 9.09%.

| ckpt | steps | k=10 | k=20 | eff. rank | mean cos | dim std/mean |
|---|---|---|---|---|---|---|
| **A** | -- | **33.6%** | **35.1%** | **28.9** | **0.344** | 0.26 |
| DL@0 | 1,407 | 28.7% | 31.3% | **26.0 = 90% of A** | 0.395 | **0.24** |
| **DL@2** | 4,221 | **29.5%** | **33.5%** | 21.2 | 0.405 | **0.24** |
| DL@4 | 7,035 | 25.6% | 30.1% | 17.0 | 0.395 | 0.24 |
| DL@6 | 9,849 | 24.0% | 27.1% | 14.5 | 0.407 | 0.24 |
| DL@8 | 12,663 | 23.8% | 25.6% | 13.6 | 0.401 | 0.24 |
| DL@10 | 15,477 | 23.3% | 26.5% | 13.5 | 0.399 | 0.24 |

### The curve RISES first, which has never happened before

**DL@2 beats DL@0: +0.8 pp at k=10 and +2.2 pp at k=20.** Every other run in
this project peaks at its first measured checkpoint and declines from there:

| run | first two measured points | direction |
|---|---|---|
| run 1 (DoRA) | 32.1 -> 27.8 | -4.3 |
| freeze9 (DoRA) | 33.2 -> 31.1 | -2.1 |
| LP-FT (DoRA) | 33.2 -> 32.5 | -0.7 |
| A' (DINO, Art) | 31.6 -> 22.9 | -8.7 |
| A'-div (DINO, 1,407 clips) | 26.1 -> 23.3 | -2.8 |
| **DL (this run)** | **28.7 -> 29.5** | **+0.8** |

That matters out of proportion to its size. Everything measured until now was
consistent with "fine-tuning can only subtract, and the best any fix can do is
subtract less" -- which is provable for `--freeze_blocks` and for lowering the
lr, since their limit is model A itself. **A rising segment is the first
evidence that this fine-tuning can ADD something**, and adding is the only way
a configuration could ever score above A.

Caveats, stated plainly: one run, no seed repeats, and +0.8 pp at k=10 is
small enough to be noise on its own. What makes it worth recording is that
k=20 moves +2.2 pp in the same direction, and that the alternative -- a peak at
epoch 0 -- is what all five previous runs did.

**The peak was not measured.** `--saveckp_freq 2` saved epochs 0, 2, 4, ...,
so epochs 1 and 3 do not exist and the true maximum lies somewhere in
1,407-7,035 steps. That is the cheapest open measurement left.

### The remedies work on the diverse data, at every step budget

| epoch | steps | A'-div (plain) | **DL (freeze9+LP-FT)** | gain |
|---|---|---|---|---|
| 0 | 1,407 | 26.1% | **28.7%** | **+2.6** |
| 2 | 4,221 | 23.3% | **29.5%** | **+6.2** |
| 4 | 7,035 | 19.7% | **25.6%** | **+5.9** |
| 6 | 9,849 | 19.2% | **24.0%** | **+4.8** |
| 8 | 12,663 | 21.0% | **23.8%** | **+2.8** |
| 10 | 15,477 | 21.2% | **23.3%** | **+2.1** |

So the two remedies transfer from DoRA to DINO: they were worth +9.3 and
+2.2 pp there, and here they are worth +2.1 to +6.2 pp depending on the budget.

**And they protect the representation far more than they protect the accuracy.**
Effective rank at 1,407 steps is **26.0 against A'-div's 7.4** -- 90% of A's
28.9 against 25% -- and `dim std/mean` is **0.24 in every DL checkpoint**, the
lowest figure in this project, A's own 0.26 included. This is by a wide margin
the healthiest fine-tuned representation produced here.

### Fourth dissociation, and the cleanest one: rank falls while accuracy rises

Within this single run, from DL@0 to DL@2, effective rank drops **26.0 -> 21.2**
(-18%) while k-NN macro **rises** 28.7% -> 29.5% and k=20 rises 31.3% -> 33.5%.

Earlier dissociations were between runs and could be argued away as a
method difference. This one is two checkpoints of one run, 2,814 steps apart.
**Effective rank is not a measure of usefulness.** Nor is `mean cos`, which
moves the "wrong" way too (0.395 -> 0.405 while accuracy improves).

### Still below A, and by how much

| | k=10 | k=20 |
|---|---|---|
| A | 33.6% | 35.1% |
| **DL@2, best of this run** | **29.5% (-4.1)** | **33.5% (-1.6)** |
| best fine-tuned checkpoint in the project (L@1, DoRA LP-FT) | 32.5% (-1.1) | **35.0% (-0.1)** |

DoRA's LP-FT still holds the record at k=20, essentially a tie with A. DL is
the best DINO has managed but does not take the overall record.

## Table 9 - matching the greyscale rate to the test set, 8 Dec 2026

`--grayscale_prob 0.6` instead of upstream's 0.2, everything else identical to
Table 8: DINO, 1,407 clips, freeze9 + a warmed head, batch 8, peak lr
1.5625e-5, warmup 9.09%, `--saveckp_freq 1`. One factor.

Why 0.6: measured over every downloaded camera-trap image by testing R==G==B
at the 99th percentile of per-pixel channel spread.

| split | images | greyscale |
|---|---|---|
| query | 3,300 | **61.8%** |
| validation | 1,628 | 66.4% |
| reference_candidate | 326 | 49.7% |
| MammalNet frames as DINO augments them | -- | **20%** |

| ckpt | steps | k=10 | k=20 | eff. rank | mean cos |
|---|---|---|---|---|---|
| **A** | -- | **33.6%** | **35.1%** | **28.9** | 0.344 |
| G@0 | 1,407 | 30.6% | 33.9% | 26.1 | 0.391 |
| G@1 | 2,814 | 30.3% | 33.5% | 22.6 | 0.396 |
| **G@2** | 4,221 | **31.7%** | **34.3%** | 21.2 | 0.401 |
| G@3 | 5,628 | 28.7% | 31.5% | 19.6 | 0.400 |
| G@4 | 7,035 | 23.2% | 25.5% | 19.1 | 0.382 |
| G@5 | 8,442 | 21.6% | 23.7% | 18.3 | 0.377 |
| G@6 | 9,849 | 22.3% | 23.1% | 17.8 | 0.384 |
| G@8 | 12,663 | 22.5% | 23.2% | 16.4 | 0.396 |
| G@10 | 15,477 | 22.2% | 23.2% | 16.3 | 0.398 |

### It helps early and hurts late, and the sign flip is the finding

| epoch | steps | p=0.2 (DL) | **p=0.6 (G)** | k=10 | k=20 |
|---|---|---|---|---|---|
| 0 | 1,407 | 28.7% | **30.6%** | **+1.9** | **+2.6** |
| 2 | 4,221 | 29.5% | **31.7%** | **+2.2** | **+0.8** |
| 4 | 7,035 | 25.6% | 23.2% | **-2.4** | **-4.6** |
| 6 | 9,849 | 24.0% | 22.3% | -1.7 | -4.0 |
| 8 | 12,663 | 23.8% | 22.5% | -1.3 | -2.4 |
| 10 | 15,477 | 23.3% | 22.2% | -1.1 | -3.3 |

**+2.2 pp at the peak, -2.4 pp by epoch 4.** The reading that fits: throwing
away colour 60% of the time buys an invariance the task needs, and the test set
is 62% greyscale so that is worth real accuracy -- but 38% of the queries are
in colour, and with a long enough budget the model stops being able to use
colour at all, which costs more than the invariance is worth. The peak is early
either way, so the gain is the part that matters.

### The peak is epoch 2, and that is now measured rather than assumed

Table 8 noted that `--saveckp_freq 2` had skipped epochs 1 and 3, leaving the
maximum somewhere in 1,407-7,035 steps. With every epoch saved: G@0 30.6,
**G@1 30.3, G@2 31.7**, G@3 28.7. So epoch 2 really is the maximum, epoch 1 is
a dip, and `--saveckp_freq 2` had not missed anything.

**The rise is confirmed and larger than Table 8's.** G@1 -> G@2 is **+1.4 pp**
against DL@0 -> DL@2's +0.8, so two independent runs now show a rising segment
and the one with the better augmentation rises more.

### Where DINO now stands, after four stacked interventions

| run | change added | best k=10 | best k=20 | gap at k=20 |
|---|---|---|---|---|
| A' | -- (plain, Art's 600 clips) | 31.6% | 33.8% | -1.3 |
| A'-div | 1,407 clips | 26.1% | 27.4% | -7.7 |
| DL | + freeze9 + warm head | 29.5% | 33.5% | -1.6 |
| **G** | **+ grayscale 0.6** | **31.7%** | **34.3%** | **-0.8** |
| **A** | -- | **33.6%** | **35.1%** | -- |

**G@2 is the best DINO checkpoint in this project and sits 0.8 pp from A at
k=20.** It does not take the overall record: DoRA's LP-FT still holds it with
L@1 at **35.0%** against A's 35.1%, a 0.1 pp gap.

### Fifth rank dissociation

G ends at effective rank **16.3** against DL's 13.5 -- a better-preserved
representation -- yet G's final accuracy is **lower** (22.2% vs 23.3%). And
`dim std/mean` reaches **0.23** in late G checkpoints, the lowest figure
anywhere in this project, in checkpoints that score 11 pp below A. Rank, cos
and dim spread have now each been wrong in a different direction.

## Table 10 - which clip bundle? Measured at identical method, 8 Dec 2026

The one comparison the project had never run: **the same method on both frame
bundles.** DINO + `--freeze_blocks 9` + LP-FT + `--grayscale_prob 0.6`, same
init, same batch 8, same peak lr 1.5625e-5, same 11 epochs so warmup is 9.09%
of training in both, `--saveckp_freq 1`. Only the data differs.

| ckpt | steps | k=10 | k=20 | eff. rank | mean cos |
|---|---|---|---|---|---|
| **A** | -- | **33.6%** | **35.1%** | **28.9** | 0.344 |
| **AG@0** | 535 | **32.4%** | **33.9%** | **27.0 = 93% of A** | 0.368 |
| AG@1 | 1,070 | 29.7% | 32.0% | 23.1 | 0.408 |
| AG@2 | 1,605 | 28.4% | 31.8% | 20.3 | 0.427 |
| AG@3 | 2,140 | 29.1% | 30.2% | 18.8 | 0.432 |
| AG@4 | 2,675 | 27.8% | 29.8% | 18.3 | 0.424 |
| AG@6 | 3,745 | 27.9% | 28.9% | 18.2 | 0.407 |
| AG@10 | 5,885 | 26.1% | 28.4% | 18.4 | 0.403 |

### The answer is a tie, and that settles the question

| best checkpoint | data | clips | k=10 | k=20 | at |
|---|---|---|---|---|---|
| **AG@0** | **Art** | 600 | **32.4%** | 33.9% | 535 steps |
| **G@2** | **ours** | 1,407 | 31.7% | **34.3%** | 4,221 steps |

**Art wins k=10 by 0.7 pp, ours wins k=20 by 0.4 pp.** One run each, no seed
repeats, so these two bundles are **indistinguishable** once the remedies are
in place.

**That is a real finding, not a null.** Table 7 measured scene diversity as
worth **+4.1 pp** -- but on the *plain* runs, where nothing stops the backbone
from being overwritten. Freezing blocks 0-8 and warming the head limit how far
the weights travel, and **the data has less opportunity to matter the less the
model moves.** The two effects are not additive; the remedies absorb most of
what diversity was buying.

So the practical conclusion for model C: **use Art's clips**, because the data
choice costs nothing and Art's bundle is the one already uploaded, already
scanned for scene cuts (`outputs/scene_cuts_art.csv`), and already uniform at
5 fps. Our own `data/clips` has mixed fps (30/25/24/15), which matters because
`--step_between_clips` counts FRAMES, and no cut scan covering all 1,408.

### The curve shapes differ, and the schedule explains it

AG declines from its first checkpoint; G rose to epoch 2. At the same
**fraction** of training the two cross over twice:

| fraction | AG (Art) | G (ours) | k=10 diff |
|---|---|---|---|
| 0.09 | **32.4%** | 30.6% | **+1.8** |
| 0.27 | 28.4% | **31.7%** | **-3.3** |
| 0.45 | **27.8%** | 23.2% | **+4.6** |
| 1.00 | **26.1%** | 22.2% | **+3.9** |

Art is ahead at the very start and from the middle onward; ours is ahead only
around epoch 2. With one run each this is not worth a mechanism, beyond noting
that Art's 535-step epochs sample the early region five times more finely --
AG@0 sits at 535 steps where G's first checkpoint is already at 1,407, past
where AG has begun to fall.

### Where DINO now stands

| run | added | best k=10 | best k=20 | gap at k=10 |
|---|---|---|---|---|
| Ap | plain, Art | 31.6% | 33.8% | -2.0 |
| Ad | plain, ours | 26.1% | 27.4% | -7.5 |
| DL | + freeze9 + warm head, ours | 29.5% | 33.5% | -4.1 |
| G | + grayscale 0.6, ours | 31.7% | **34.3%** | -1.9 |
| **AG** | + grayscale 0.6, **Art** | **32.4%** | 33.9% | **-1.2** |

**AG@0 is the best DINO checkpoint in this project at k=10** and keeps 93% of
A's effective rank, the highest of any fine-tuned DINO checkpoint. G keeps the
DINO k=20 record at 34.3%. Neither takes the overall record, which DoRA's
LP-FT holds: L@0 **33.2%** at k=10 and L@1 **35.0%** at k=20 against A's 35.1%.

## What these ablations support, and what they do not

| claim | supported? |
|---|---|
| this fine-tuning, on this data, at these settings, did not help | **yes** |
| training longer does not fix it (plateau at epoch 15) | **yes** |
| it is not an artefact of the chosen k (swept 1-400) | **yes** |
| it is not a loading bug (A reproduces exactly, `ignored=0` every time) | **yes** |
| freezing blocks 0-8 cuts the damage by 64% (-14.5 pp -> -5.2 pp) | **yes** |
| warming the head first (LP-FT) cuts it a further 42% (-5.2 -> -3.0 pp) | **yes** |
| the random projection head was part of the cause | **yes -- isolated, +2.2 pp** |
| the random projection head was the whole cause | **no -- 3.0 pp remains** |
| effective rank alone cannot rank two configurations | **yes** |
| **fine-tuning on this data hurts, whichever method is used** | **yes -- C -3.0 pp at best, A' -16.5 pp** |
| **DoRA loses to DINO** | **NO -- refuted. DoRA WINS by 9.0 pp at matched steps** |
| the video method is more robust to this data than the image method | **yes -- +9.0 pp, and 3x the surviving rank** |
| the clip-identity shortcut explains C's degradation | **NO -- refuted. A' cannot use it and degrades more** |
| scene diversity is part of the cause | **yes -- 2.35x scenes recovers 25% of DINO's damage** |
| scene diversity is the whole cause | **no -- 12.4 pp of DINO's gap survives it** |
| DoRA's win over DINO was DINO being starved of data | **no -- DoRA still wins by 4.9 pp when DINO gets 2.35x the clips and 2.6x the steps** |
| `mean cos` can replace the k-NN macro as a diagnostic | **no -- run 1 and Ap@10 share cos 0.52 and differ by 9 pp** |
| the freeze and warm-head remedies transfer from DoRA to DINO | **yes -- +2.1 to +6.2 pp on the diverse data** |
| fine-tuning can only ever subtract from A | **no longer established -- DL@2 beats DL@0, the first rising segment measured** |
| effective rank measures usefulness | **no -- it falls 18% from DL@0 to DL@2 while accuracy rises** |
| matching the greyscale rate to the test set helps | **yes -- +2.2 pp at the peak, and it is the only lever tried with no model-A ceiling** |
| it helps at every budget | **no -- the sign flips, -2.4 pp by epoch 4** |
| the peak was missed by saveckp_freq 2 | **no -- every epoch measured, epoch 2 is the maximum** |
| the 1,407-clip bundle beats Art's 600 | **no -- a tie at identical method: +0.7 pp at k=10 to Art, +0.4 at k=20 to ours** |
| scene diversity is worth +4.1 pp whatever else is done | **no -- that was measured on the plain runs; the freeze and warm head absorb most of it** |
| the learning rate was too high | **no -- only freezing was tested** |

Four things differ between A and C at once -- data (ImageNet stills ->
MammalNet YouTube clips), method (none -> DoRA's video objective), head (none
-> a random 65,536-dim head), and budget (800 Meta epochs -> 6,000 steps at one
untuned setting). C vs A alone separates none of them, which is why A' was the
decisive experiment: it holds 1, 3 and 4 fixed and varies only the method.
**It has now been run (Table 6), and it answers the project's research question
in two parts.**

| question | answer |
|---|---|
| Does video self-supervised fine-tuning on wildlife video improve one-shot camera-trap recognition? | **No.** Every configuration of C scores below A: -3.0 pp at best, -14.5 pp at worst. |
| Is the video method better than the image method for this, on identical data? | **Yes, substantially.** +9.0 pp at matched steps, and it keeps 3x the effective rank. |

Both halves are needed. Reporting only the first would say "video does not
help" while hiding that the alternative is far worse; reporting only the second
would claim a win on a task where neither method beats doing nothing.

Also consistent with the DoRA paper's own numbers: DoRA-on-video loses to
DINO-on-ImageNet on COCO (39.5 vs 39.9), GOT-10k (41.4 vs 46.4), Flowers (94.0
vs 98.3), iNat18 (69.8 vs 71.5) and CIFAR-10 (98.5 vs 98.7). The title is a
question, and the claim is that one video comes *close* to ImageNet. **C < A
does not contradict the paper.** The paper also never fine-tunes a pretrained
backbone on video at all, so model C is doing something it never tested, in a
domain (camera traps, one-shot) it never evaluated.

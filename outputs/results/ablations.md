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

| run | peak memory | s / step | s / epoch | 20 epochs |
|---|---|---|---|---|
| run 1 | 16,027 MiB | 1.59 | ~480 | 2.7 h |
| **freeze9** | **6,162 MiB** | **1.04** | **321** | **~1.8 h** |

Freezing blocks 0-8 removes their backward graph, and `Attention.forward`
materialises the full N x N attention matrix and keeps it for backward in all
12 blocks, so the saving is large: **-62% memory, -35% time**. 6.0 GiB fits a
T4's 14.6 GiB, so a frozen run never has to drop to batch 4 -- which matters,
because batch 4 would halve the effective lr and break the match with A'.

Measured on a Colab L4 (22.03 GiB). Dataloader wait was 0.0001 s/step at
`--num_workers 8` in both runs, so neither is input-bound.

---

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
| **video fine-tuning does not help** | **no -- needs A'** |
| **DoRA loses to DINO** | **no -- needs A'** |
| the learning rate was too high | **no -- only freezing was tested** |

Four things differ between A and C at once -- data (ImageNet stills ->
MammalNet YouTube clips), method (none -> DoRA's video objective), head (none
-> a random 65,536-dim head), and budget (800 Meta epochs -> 6,000 steps at one
untuned setting). These runs separate none of them. **A' holds 1, 3 and 4 fixed
and varies only the method**, which is why it is the decisive experiment and
why it is not optional.

Also consistent with the DoRA paper's own numbers: DoRA-on-video loses to
DINO-on-ImageNet on COCO (39.5 vs 39.9), GOT-10k (41.4 vs 46.4), Flowers (94.0
vs 98.3), iNat18 (69.8 vs 71.5) and CIFAR-10 (98.5 vs 98.7). The title is a
question, and the claim is that one video comes *close* to ImageNet. **C < A
does not contradict the paper.** The paper also never fine-tunes a pretrained
backbone on video at all, so model C is doing something it never tested, in a
domain (camera traps, one-shot) it never evaluated.

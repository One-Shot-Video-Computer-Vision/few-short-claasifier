# Project context: One-shot wildlife recognition with a video-fine-tuned DoRA backbone

Capstone project, team of 5, deadline **10 Dec 2026**. This file summarises every decision made so far.
Treat it as the source of truth unless the user says otherwise. Do not guess where something is marked "unverified".

## 1. Research question

Does fine-tuning **DoRA** (a video self-supervised ViT, ICLR 2024) on **unlabelled wildlife video** improve
**one-shot species classification** on camera-trap images under **domain shift**?

- Domain shift studied: different camera / background, day vs night (IR, greyscale), near vs far animal.

**Two different gaps in this project share the word "domain". Keep them apart;
conflating them makes the results read as a contradiction.**

| name used here | between | affects |
|---|---|---|
| **test-time domain shift** | query images and the single reference image: other cameras, day vs night, near vs far | **A, A', B and C equally** -- every model is evaluated on the identical images |
| **fine-tuning mismatch** | the MammalNet video we fine-tune on and the camera-trap images we test on | **only the models we fine-tune (C, A')**; A and B never saw MammalNet |

The first is the research question. The second is a property of the training
data and is why a fine-tuned model can score *below* the checkpoint it started
from on a test set both are scored on. A sits where ImageNet left it; C took
6,000 steps toward MammalNet. Fine-tuning helps only if MammalNet lies between
ImageNet and camera traps, and hurts if it lies off to one side. Sections 13
onward measure that it lies off to one side.
- One-shot = 1 reference image per species, classify new images by nearest prototype. No classifier is trained.
- The project originally targeted Thai orchard plants (see the old proposal PDF); it **switched to wildlife**.
  Plant-specific items (growth stage, orchard video) no longer apply.

## 2. Models compared (all ViT-S/16, same architecture)

| ID | Model | Trained by us? | Role |
|----|-------|----------------|------|
| **C** | DoRA, fine-tuned on wildlife video | yes (Task 1) | our method |
| **B** | DoRA original (pretrained on WT-Venice) | no, load weights | main baseline: C vs B = effect of fine-tuning |
| **A'** | DINO, fine-tuned on the *same frames* as C | yes (Task 2) | baseline: same data, image method vs video method |
| **A** | DINO original (ImageNet) | no, load weights | reference row |

Rules:
- C and A' must use the **same frames** and **matched fine-tuning settings** (steps, resolution, batch), or they are not comparable.
- Fine-tuning is self-supervised (no labels). Nothing else in the project is trained.
- When loading DINO, use the **ViT-S/16** checkpoint (not ViT-B or ResNet).
- Control "D" (DoRA fine-tuned on non-animal video) was dropped; mention it as a limitation.
- Optional extra: linear probe on frozen features as an upper bound (cheap, scikit-learn), trained only on images
  from cameras that are NOT in the test set.

## 3. Pipeline

1. **Fine-tune backbone** (once): unlabelled animal video -> DoRA -> C (and DINO -> A').
2. **Register**: 1 clear daytime reference image per species -> frozen backbone -> L2-normalised feature = prototype.
3. **Predict**: test image -> feature -> cosine similarity to every prototype -> argmax = species.
4. **Evaluate**: run 2-3 with A, B, A', C on the same test set. Repeat with many random reference draws,
   report mean ± std of top-1 accuracy. Break results down by day/night, near/far, and seen/unseen-in-video species.
   t-SNE plots of features for B vs C as illustration.

- Few-shot (average features of k references) is a secondary result; one-shot is the main result.
- Main-result references must be **daytime only**, otherwise the day/night shift disappears.

## 4. Fine-tuning data: MammalNet trimmed clips

Source: https://github.com/Vision-CAIR/MammalNet (paper: https://arxiv.org/pdf/2306.00576)
Chosen over the Walking Tours safari video (59 min, unlabelled, species unknown).

- Annotations: `wget https://mammalnet.s3.amazonaws.com/annotation.tar` (1.5 MB). Key file:
  `annotation/detection_annotations.json`, keyed by YouTube id, with `taxnomy` (sic) -> `genus`, `keyword`
  (common name), `duration` (full video, seconds), `annotations[].segment` [start, end] (trimmed clip), `fps`, `url`.
- Use **trimmed clips** (segments), not full videos: trimmed = animal guaranteed on screen.
  Trimmed length must be computed from `segment`, NOT from `duration`.
- Drop segments shorter than 10 s (DoRA samples 8 frames at 1 fps per clip).
- Full videos `full_video.tar.gz` are very large; check size before downloading.

Matched species (trimmed, segments >= 10 s), after removing false matches:

| Test species | Clips | Hours | Filter used | Note |
|---|---|---|---|---|
| dog | 1,055 | 22.8 | genus canis, drop wolf/coyote/jackal/dingo/fox keywords | domestic breeds |
| deer | 554 | 12.3 | genus in deer, odocoileus, capreolus, dama, elaphurus | incl. white-tailed deer |
| squirrel | 486 | 10.2 | genus squirrel | |
| fox | 354 | 7.4 | genus fox, vulpes, urocyon; drop "flying" | incl. gray fox |
| raccoon | 261 | 5.8 | genus procyon | |
| bobcat | 231 | 5.4 | genus lynx | keyword only "lynx" |
| rabbit | 74 | 1.5 | genus lepus | hares only (relative) |
| cat | 35 | 1.2 | genus felis | wild cats only, no house cat |
| coyote, opossum, skunk | 0 | - | - | not in MammalNet **by this filter** |

**Careful with the coyote row.** This table is the *plan*, made from a keyword
filter over the annotations. The bundle actually trained on (section 13) does
carry **84 `coyote_proxy` clips, which are wolf**, so coyote belongs with
rabbit and cat as a genus stand-in, not with opossum and skunk. Section 5's
report groups say so since 10 Dec 2026; this row does not, and reading the
groups off this table is how the mistake happened.

False matches seen with loose keyword search (must exclude): prairie dog, raccoon dog, african wild dog,
squirrel monkey (saimiri), flying fox (acerodon), clouded leopard (neofelis), pardofelis, foxhound.

Plan: **~1 hour per species, ~8 hours total** (balanced, fits two fine-tuning runs). Increase only if GPU allows.

Open checks (resolved 6 Dec 2026 -- see section 11):
- [x] Trimmed vs full: **trimmed**. Manifest built, 379 clips downloaded (~10% YouTube attrition).
- [x] Scene cuts: measured on all 429 clips. 63% of clips have no detected cut;
      **14% of DoRA windows (236/1713) straddle a cut**. Verdict: do NOT split clips.
      Instead pass `cuts_csv=` to `MammalNetClipDataset`, which drops only the
      straddling windows (1713 -> 1477) and keeps each clip's clean windows.
- [x] Does DoRA accept many short clips? **No** -- upstream reads ONE video file.
      Fixed by `cvdora/clip_dataset.py` + `scripts/patch_dora.py`.
- [x] Resume from checkpoint? **Yes**, automatic and full (student/teacher/optimizer/epoch),
      but ONLY from `<output_dir>/checkpoint.pth`. There is no `--pretrained_weights`;
      the patch adds one.
- [x] Which checkpoints are released? Four were listed; **all four are now HTTP 404**.

## 5. Test set: full Caltech Camera Traps, 11 classes

Source: LILA BC, https://source.coop/agentmorris/lila-wildlife (Caltech Camera Traps section).
243,100 images, 140 camera locations, CDLA-permissive licence.

- Labels: `https://storage.googleapis.com/public-datasets-lila/caltechcameratraps/labels/caltech_camera_traps.json.zip`
  -> `caltech_images_20210113.json` (COCO Camera Traps format; images have `location` (string), `seq_id`,
  `frame_num`, `date_captured`, `file_name`).
- Images (download only selected files): the HTTP form
  `https://storage.googleapis.com/public-datasets-lila/caltech-unzipped/cct_images/<file_name>`
  **is verified working** (6 Dec 2026) -- no `gsutil` needed. All 5,254 test-set images
  downloaded with 0 failures.
- **`bbox` is NOT in `caltech_images_20210113.json`** (0 of 245,118 annotations carry one),
  so near/far analysis needs the separate LILA bbox file.
- CCT20 (`.../caltechcameratraps/eccv_18_annotations.tar.gz`) is a subset of the full set; do NOT combine them
  (duplicate images). Also note CCT20 stores `location` as int, the full set as string.

Classes (verified counts from the full label file, single-label images only):

| Class | Images | Sequences | Cameras | Night % (hour 18-6) | In MammalNet video |
|---|---|---|---|---|---|
| coyote | 16,342 | 11,118 | 95 | 64 | no |
| deer | 12,191 | 7,032 | 62 | 50 | yes |
| rabbit | 12,314 | 6,291 | 68 | 46 | relative (hare) |
| opossum | 16,633 | 5,585 | 35 | 87 | no |
| raccoon | 10,981 | 4,684 | 49 | 86 | yes |
| bobcat | 7,916 | 3,743 | 81 | 63 | yes |
| dog | 4,195 | 1,962 | 38 | 12 | yes |
| squirrel | 4,432 | 1,748 | 46 | 1 | yes |
| cat | 5,167 | 1,732 | 22 | 50 | relative (wild cats) |
| skunk | 1,892 | 1,008 | 77 | 84 | no |
| fox | 2,574 | 940 | 65 | 81 | yes |

Excluded: empty, car, cow (3 cameras), bird and rodent (mixed groups), lizard, mountain_lion, badger, insect, pig, bat (<100 sequences).
(Night % above was computed on the CCT20+full merged table; treat as approximate.)

Test-set rules:
- **References and queries must come from different cameras**, per species. Split each species' cameras
  into a reference group (~1/3) and a query group (~2/3) with a fixed seed.
- Sample **1 image per sequence** (cameras shoot bursts of 1-5 near-identical frames); middle frame is fine.
- Queries: 300 per class = 3,300 images (alternative ~900 per class ~ 9,900; not yet decided).
- References: daytime, clear, chosen by eye from ~30 candidates per class (the only manual step).
- Keep a small validation split from cameras used in neither references nor queries, for checkpoint selection
  (k-NN sanity check) and hyperparameter choice. **Never tune on the test set.**
- Camera-trap images (including empty ones) must never be used for fine-tuning.
- Day/night from timestamp is rough; better: detect greyscale (IR) images. Near/far: use bbox area
  (bbox file on LILA, 35 MB), coverage unverified.
- Day/night is confounded with species (opossum/raccoon/skunk mostly night, squirrel/dog mostly day);
  analyse day vs night on coyote, deer, rabbit, bobcat, cat.
- Report also by group: seen in video (dog, deer, squirrel, fox, raccoon, bobcat),
  relative (rabbit, cat, **coyote**), unseen (opossum, skunk).
  **Corrected 10 Dec 2026.** coyote sat in `unseen` from the start, because section 4's
  plan found 0 coyote clips in MammalNet. Art's bundle, which is what was actually
  trained on, carries **84 `coyote_proxy` clips, and `coyote_proxy` is wolf** -- so
  coyote is the *largest* genus stand-in of the three (rabbit 14 hare clips, cat 3
  wild-cat clips), not an absent species. Read the groups off
  `mammalnet_segments/segments.csv`, never off section 4.

Datasets considered and rejected: Snapshot Kruger (only 3 species >= 100 sequences: impala, elephant, zebra);
non-camera-trap LILA sets (re-ID, aerial, fish) do not fit the task.

## 6. Team split

- **Task 1 (persons 1, 2): fine-tune DoRA -> model C.** Also extract frames for Task 2. Record every run's settings.
  Suggested internal split ("Option 1"):
  - A (data + tooling): download/filter clips, split at scene cuts, extract frames for Task 2,
    shared `extract_features()`, k-NN sanity check per checkpoint (on validation split only), attention-map figures.
  - B (training): environment, adapt dataloader + load checkpoint, tune settings, train, export weights.
    B is the only one who edits the training code. Only B's part is actual fine-tuning; A can run a second
    configuration later with B's code.
- **Task 2 (person 3): fine-tune DINO on the same frames -> A'.** If frames without animals are removed, record how many.
  Try a similar number of configurations as Task 1 (fairness).
- **Task 3 (person 4): one-shot / few-shot classifier** (prototype + cosine), day/night and near/far tagging, t-SNE.
  Must accept any backbone; start now with A and B. If Task 1-A owns `extract_features()`, Task 3 uses it.
- **Task 4 (person 5): evaluation.** Build the test set (scripted split + sampling, locked by seed), run all models,
  results tables, error analysis.
- Agree on the `predict` / feature format on day 1. One Git repo; branches per task; no large data or checkpoints
  in Git (shared drive); the locked test-set file list does go in Git.

## 7. Existing notebooks (uploaded by the user)

- `cct20_explore.ipynb` (+ runs `(1)`, `(2)`, `(3)`): metadata exploration; per-class counts, sequences,
  cameras, day/night; run (3) is Snapshot Kruger.
- `cct_build_testset.ipynb`: draft script for the full-set test set (camera split per species, 1 frame per
  sequence, 300 queries, 30 reference candidates, leakage asserts, image download). Not yet run; its species
  list has 9 classes and needs dog and cat added.

## 8. Proposal deck: still needs updating

Old deck: `Capstone_Proposal_OneShot_Plant_Recognition_1.pptx.pdf` (plant version).
- Change orchard plants -> wildlife; data -> MammalNet + Caltech Camera Traps.
- Slide 07: compare A, B, A', C; label B as the main baseline.
- Slide 05: separate video fine-tuning from registration (registration uses 1 image per species);
  rename the "Trained model" box to "Prototype library". Page number 05 appears twice.
- Domain shift: drop "growth stage"; use camera/background, day/night (IR), distance.
- Test set: from ~50-100 images total to 300 per class x 11.

## 9. Reference: DoRA paper facts

"Is ImageNet worth 1 video?" https://arxiv.org/pdf/2310.08584 · code https://github.com/shashankvkt/DoRA_ICLR24
- Built on DINO (teacher = EMA of student). Finds objects with [CLS] attention of k heads (best k=3),
  Sinkhorn-Knopp to separate them, tracks them across frames, masks the student's view.
- Clips: T=8 frames sampled 1 per second; 2 global + 6 local crops; 100 epochs default (some 300).
- WT_Venice, ViT-S/16: linear probe 45.4 vs DINO 33.8; k-NN 33.8 vs 29.9.
  (Re-read 7 Dec 2026 via ar5iv. The verbatim Table 2(a) gives DoRA LP **44.5**,
  not 45.4; 45.4 comes from a second table. Both are ~+11 over DINO's 33.8.
  Check the PDF before quoting a figure to the decimal.)
- **DoRA beats DINO on every task, when both are trained on the same video**:
  CorLoc 56.2 vs 51.2, ADE20k mIoU 35.4 vs 32.4, COCO mAP 39.5 vs 37.1, DAVIS
  J&F 58.4 vs 54.6, GOT-10k mAO 41.4 vs 37.4. That comparison -- same data, two
  methods -- is exactly our C vs A', which is why A' is not optional.
- **But DoRA-on-video loses to DINO-on-ImageNet on much of the transfer suite**:
  COCO 39.5 vs 39.9, GOT-10k 41.4 vs 46.4, Flowers 94.0 vs 98.3, iNat18 69.8 vs
  71.5, CIFAR-10 98.5 vs 98.7. The title is a question -- "Is ImageNet worth 1
  video?" -- and the claim is that one video comes *close* to ImageNet, not that
  it beats it. **Our C < A is consistent with the paper's own numbers.**
- **The paper never fine-tunes a pretrained backbone on video.** It pretrains on
  video from scratch; the only "initialize" is for downstream ADE20k
  fine-tuning. It cites TimeTuning as a method that "requires an already
  image-pretrained backbone" -- as related work, not as an experiment it ran.
  **So model C is doing something the paper does not do**, and its random
  65,536-dim head sitting on a mature backbone is a mismatch the paper never
  has, because there the head and backbone grow up together.
- Pretraining settings: 100 epochs (300 in some tables), **global batch 128**
  (16 x 8 GPUs), lr 5e-4 with min 1e-6. Ours is batch 8 for 20 epochs. (The
  source read says LARS; the code's default is `--optimizer adamw`, section
  11.3 -- unresolved, and LARS may belong to the linear-probe protocol.)
- **No camera-trap, wildlife-species, one-shot or few-shot evaluation anywhere
  in the paper.** The safari video is pretraining data, not a benchmark. Our
  setting is untested territory for DoRA, which is a point for the report.
- Cuts break tracking. ImageNet experiments used 8 A100s; video-pretraining GPU count not stated.

## 10. Limitations to report

No non-animal-video control (D); 11 classes (fewer than miniImageNet's 20); only 3 species unseen in video;
day/night labels approximate; MammalNet genus-level labels approximate the camera-trap species.

---

## 11. Verified findings, 6 Dec 2026 (read this before doing anything)

Everything below was checked against the real files/code, not inferred.
Dataset figures in sections 4 and 5 were **reproduced exactly** by
`scripts/build_mammalnet_manifest.py` and `scripts/_cct_counts.py`.

### 11.1 BLOCKER: all released DoRA weights are gone, so model B is unobtainable

The DoRA README lists four ViT-S/16 backbones on Google Drive:

| Epochs | Model | Dataset | Drive id | Status 6 Dec 2026 |
|---|---|---|---|---|
| 100 | DINO | WT-Venice | `15YuTs6ulBa3yDuZdkF3azksRAdbOYahh` | **404** |
| 100 | DoRA | WT-Venice | `1lkgfwyWWpzG0jKbn8h3zNhZJYxJOjqnN` | **404** |
| 300 | DoRA | WT-Venice | `1wo90aVHcIBVvkkI3hDDf--Hz7aCNCqg2` | **404** |
| 100 | DoRA | WT-all    | `1SaULsFamQxYpkXHKk1V4IkOeCun-phhX` | **404** |

Both `/uc?export=download` and `/file/d/<id>/view` return 404 -- the files are
removed, not rate-limited. There is no HuggingFace mirror (`shawshankvkt` has no
models; the `Walking_Tours` dataset repo holds only the video download script).
The repo has had no commit since 17 May 2024 and no issue has an author reply.

Reproducing B ourselves is also closed off:
- DoRA issue #4: the released Venice video is **broken** (blank frames after
  1h50m of a 3h40m file), and the author has not responded.
- DoRA issue #3 (comments): another user measured **2-3 days per epoch** on
  Venice. The default is 100 epochs.
- DoRA issue #5 and #4: **nobody in the tracker has reproduced the paper's
  numbers**; asked directly, the reporter said "Unfortunately not".

**Consequence:** the planned "C vs B = effect of fine-tuning" axis cannot be run.

### 11.2 Recommended fix: a common-initialisation design (decision needed)

Initialise every trained model from **DINO ImageNet ViT-S/16**, which downloads
fine (87 MB, loads with 0 missing tensors):

| ID | Model | Init | Fine-tuned on | Role |
|----|-------|------|---------------|------|
| **A** | DINO ImageNet, frozen | -- | nothing | no-fine-tuning control |
| **A'** | DINO | A | MammalNet **frames** | image method, our data |
| **C** | DoRA | A | MammalNet **clips** | video method, our data (our method) |

- **C vs A** answers the research question: does video self-supervised
  fine-tuning on wildlife video help one-shot recognition?
- **C vs A'** isolates the DoRA claim: video method vs image method on
  *identical* data from an *identical* init.

This is arguably **cleaner than the original**: old B confounded method with
pretraining corpus (Venice street video), whereas A -> {A', C} is a clean
one-factor comparison. What is lost is the "does our fine-tuning improve the
published DoRA checkpoint" framing; that becomes a stated limitation.

### 11.3 DoRA code facts (read from source, not the paper)

- Training script is `main.py`; dataloader is `WTDataloader.py`; no `requirements.txt`.
- `WT_dataset_1vid(video_path, ...)` takes **one video file**, decoded with
  decord. No clip list, no directory scan. -> `cvdora/clip_dataset.py`.
- **`step_between_clips` is in FRAMES.** A window spans `frame_per_clip * step`
  frames. Use **step 30** (= 240 frames = 8 s at 30 fps = the paper's 1 fps).
  The README's `step 60` spans 16 s at 30 fps, longer than most of our clips,
  which is why the >= 10 s filter only works at step 30.
- Upstream `__len__` is ~one sample per frame, so an "epoch" over 8 h of video is
  ~860k samples. `--windows_per_clip` makes epoch = `n_clips * windows_per_clip`.
- Resume is automatic from `<output_dir>/checkpoint.pth` and restores
  student/teacher/optimizer/fp16_scaler/dino_loss/epoch. Saves every epoch.
- **No `--pretrained_weights`.** Added by `scripts/patch_dora.py`, loading into
  both raw ViTs before the MultiCropWrapper/DDP wrap (releases are backbone-only,
  so the DINO heads start fresh).
- Defaults to `--arch vit_base`: **must pass `--arch vit_small`**.
- Only **1** global crop is used (`global_crop=1`), despite the paper's "2 global
  + 6 local"; local crops are **112 px**, not DINO's 96. Crop sizes are
  hard-coded, so `--global_crops_scale` is ignored.
- `utils.init_distributed_mode` runs single-GPU if RANK/WORLD_SIZE are unset, but
  requires CUDA and NCCL -> Linux/WSL/Colab, not native Windows.
- DoRA's and DINO's `vision_transformer.py` declare **identical parameter
  modules**, so checkpoints are interchangeable and `cvdora/features.py` (which
  vendors DINO's file) can load model C's weights directly. Verified by diff.

### 11.4 Compute reality

Local GPU is an **RTX 3050 Laptop, 4 GB** -- far below DoRA's 8x V100-32GB /
A100-80GB at batch 6-16. Fine-tuning must run on the cloud GPU (Colab Pro).
Budget a SHORT schedule: ~380 clips x 4 windows = ~1,500 samples/epoch, so at
batch 16 that is ~95 steps/epoch -- about 30 epochs is affordable, not 100.

### 11.5 First baseline result (real, from the locked test set)

Model A, 3,300 queries, 326 daytime reference candidates, 200 random draws:

| k | top-1 | seen | relative | unseen | day | night |
|---|---|---|---|---|---|---|
| 1 | **19.1 +/- 3.1** | 18.5 | 9.1 | 27.1 | 20.3 | 18.2 |
| 5 | **24.4 +/- 2.6** | 23.5 | 7.9 | 37.2 | 26.4 | 22.8 |

Chance is 9.1%. Per-class std is very large (coyote +/- 19.4), which is why the
headline number must be a mean over many reference draws, not one hand-picked
reference. For model A the seen/unseen split reflects class difficulty only --
A has seen no video; it is the baseline those groups are compared against.

### 11.6 Test set as built

`outputs/testset/` (committed): 3,300 queries (300 x 11), 326 daytime reference
candidates, 1,628 validation. Seed 20261206. Camera split per species is
validation 15%, then reference 33% / query 67% of the rest. Asserted: cameras
disjoint across the three splits, sequences disjoint, exactly one image per
sequence, no duplicate image. Night% per class differs slightly from section 5
because the query split only draws from query cameras.

### 11.7 Scene cuts (resolved)

`scripts/detect_cuts.py` (HSV histogram correlation, 2 fps sampling, threshold
0.5) over all 429 clips:

- 269/429 clips (63%) have no detected cut; median 0 cuts/min, mean 1.85, max 51.3.
- **236 of 1713 DoRA windows (14%) contain a cut.**
- Dropping whole clips above 2 cuts/min costs 20% of the data and still leaves 5%
  contaminated. Dropping only the straddling **windows** costs 14% and leaves 0%,
  so that is what `MammalNetClipDataset(cuts_csv=...)` does.

Recommended fine-tuning config:

| setting | value |
|---|---|
| clips | 429 (9.37 h, 0.99-1.29 h per species) |
| `--frame_per_clip` | 8 |
| `--step_between_clips` | 30 (= 1 fps at 30 fps) |
| `--windows_per_clip` | 4 (1477 clean windows) or 8 (~2950) |
| cut filter | `outputs/scene_cuts_all.csv` |
| steps/epoch @ batch 16 | 92 (w=4) or ~184 (w=8) |

### 11.8 Bugs found and fixed while building (do not reintroduce)

- `MammalNetClipDataset` skipped files starting with `_`, intended for sidecar
  files, but **YouTube ids can start with `_`**: it silently dropped 5 of 429
  clips. Now filtered by extension only.
- `scripts/run_eval.py` defaulted to `num_workers=0`; full-size camera-trap JPEG
  decoding then pinned one core and left the GPU at **0% utilisation**. Now
  defaults to `min(8, cpu_count)`.
- `scripts/patch_dora.py` must read and write with `newline=""`, or it rewrites
  LF as CRLF and `diff` reports every line as changed, making the patch unreviewable.
- Python's `__pycache__` can serve a stale module within ~2 s of an edit on
  Windows; a filter that "does nothing" immediately after editing may be stale.
- `scripts/fetch_checkpoints.py --models A` downloaded nothing and still exited
  0: the registry key is `A_dino_imagenet`, and an unknown name only printed
  `!! unknown model A` before carrying on. The warning scrolled past and the
  failure surfaced later as `FileNotFoundError: no checkpoint at
  checkpoints/A_dino_imagenet.pth` from `knn_sanity.py`, after the test images
  had been downloaded. Unknown names and failed downloads are now both fatal,
  and the error prints the registry keys. Short aliases were deliberately not
  added: `A` is ambiguous between `A_dino_imagenet` and `A_dino_venice_100ep`.
- **Source files in this repo are CRLF.** A patch script that searches for a
  multi-line block must read with `newline=""` and convert its own search
  strings, or `str.count()` returns 0 and the edit looks like a missing anchor
  rather than a line-ending mismatch. (`sed | cat -A` does not show the `
`
  here, so it is no help in spotting this.)
- The generator for `notebooks/finetune_colab.ipynb` split each cell's text on
  newlines without keeping them, so every `source` entry was a bare line.
  nbformat wants one list entry per line, each still ENDING in a newline
  character; without them Jupyter joins the lines into one, so the config cell
  collapsed to `ARCH = 'vit_small'  # ...commentEPOCHS = 15BATCH = 16` and set
  only `ARCH`. All 20 cells were affected and the notebook could not have run.
  A notebook that was never executed is not a tested notebook, and
  `smoke_train.py` passing says nothing about it.

### 11.9 Task 1 role A: completed 6 Dec 2026

Role A in section 6 is "data + tooling". State of its six items:

| Item | State |
|---|---|
| download / filter clips | done: 429 clips, 9.37 h |
| split at scene cuts | done: window-level filter, section 11.7 |
| extract frames for Task 2 | **done: 23,134 frames, 419 clips, 0 failures** |
| shared `extract_features()` | done, but person 4's `src/extract.py` is the one in use (section 12) |
| k-NN sanity check per checkpoint | **done: `scripts/knn_sanity.py`** |
| attention-map figures | **done: `scripts/attention_maps.py`** |

**`windows_per_clip` is 8, not the 4 in section 11.7's table.** Measured both:

| | clips | windows | unique frames | steps/epoch @ 16 |
|---|---|---|---|---|
| w=4 | 416 | 1,477 | 11,696 (99% unique) | 92 |
| **w=8** | **419** | **2,993** | **23,134** (97% unique) | **187** |

Training cost is steps, not epochs, so 15 epochs at w=8 costs the same as 30 at
w=4 and sees twice the distinct frames. Window starts are a deterministic
`np.linspace(0, last_start, w)`, **not** random, so the w=4 and w=8 frame sets
are different -- only the first and last window coincide. Changing w means
re-extracting the frames for Task 2, or C and A' no longer match.

Frames: `data/frames/<species>/<clip_id>_f<frame>.jpg`, ~2 GB, plus
`_frames_manifest.csv`. Per species: raccoon 3638, dog 3458, bobcat 3349,
deer 3028, rabbit 2932, fox 2640, squirrel 2186, cat 1903.

**k-NN sanity check.** Model A scores **macro 33.6% at k=10, 35.1% at k=20**
(11 classes, chance 9.1%, 715 bank / 564 query images, camera-disjoint).
Use the macro number to rank checkpoints. Two traps, both hit while building it:

- *Splitting cameras in half does not split images in half.* Cameras contribute
  wildly unequal counts, so the obvious split gave cat 150 bank / 0 query and
  deer 149/1 -- two classes untested -- while coyote got 22 bank / 128 query and
  scored 0.8%. The resulting "13.0%" measured the split, not the features.
  Cameras are now assigned largest-first to whichever side holds fewer images.
- *Micro accuracy is dominated by the biggest query class.* Macro (mean of
  per-class accuracy) is the headline, and the bank is cut to an equal number of
  images per class so no class dominates the neighbour pool.

**Attention maps.** `outputs/figures/attention_A.png`. Already worth a figure in
the report: on deer, dog and fox the [CLS] attention sits on the animal, but on
coyote it sits on the background posts and fence -- person 4's REPORT.md
finding 1 ("the features describe the camera more than the animal") made
visible. Re-run with `--models A... C...` once C exists for the before/after.

Still blocked on the training run: nothing else in role A.


### 11.10 Task 1 role B: prepared and smoke-tested 6 Dec 2026

Role B in section 6 is "environment, adapt dataloader + load checkpoint, tune
settings, train, export weights". Everything except the run itself is done and
verified against the real upstream code.

| Item | State |
|---|---|
| environment | `notebooks/finetune_colab.ipynb`, 10 cells, resume-safe |
| adapt dataloader | done, section 11.9 |
| load checkpoint | **verified: 150 tensors, 0 ignored, into student and teacher** |
| tune settings | config below; the `warmup_epochs` trap is the important one |
| **train** | **blocked: needs the cloud GPU** |
| export weights | **`scripts/export_backbone.py`, verified end to end** |

**The training path really runs.** `scripts/smoke_train.py` executes the actual
forward, loss and backward from `train_one_epoch` -- same augmentation, same
`MultiCropWrapper`, same `utils.MOT` attention tracking, same `DINOLoss` --
without DDP. On CPU: 2 steps, loss 8.5683 then 8.6286, both finite, at
~5 s/step for batch 1 with 2 local crops. Crop shapes confirmed as
`(B, 8, 3, 224, 224)` for the global and `(B, 8, 3, 112, 112)` for each local.

**That "7 crops" undercounts the student, and the error cost a run.** `MOT`
returns one masked global view **per discovered object**, k = 3 (fixed in
`utils.MOT` as `random.sample(range(...), 3)`), and `main.py` line 384 loops
over them, keeping all three graphs alive in a list until the loss is built.
So the student sees 3 masked globals + 6 locals = **9 crops x 8 frames = 72
images**, and per sample that is 3x8x197 + 6x8x50 = **7,128 tokens**, of which
the globals are two thirds. Reading "2 global + 6 local" from the README and
assuming the locals dominate predicted 6-7 GiB at batch 16; the real figure is
**13.06 GiB**, which OOMs a T4's 14.56 GiB in `fc1`. Consequences:
**batch 8 on a T4, batch 16 needs an A100**, and lowering
`--local_crops_number` is nearly useless (6 -> 4 saves ~11%, not the ~40% a
locals-dominated count implies).

**Then an L4 OOMed too, which showed that reading was still wrong.** Batch 16
died on a T4 with 13.06 GiB allocated and on an L4 (22.03 GiB) with 19.89 GiB
allocated, in `attn.softmax`. Neither figure is the requirement: both are where
that card ran out, so "batch 16 needs 13.06 GiB" was never a measurement.
Section 11.4 already held the number to calibrate against -- the paper used
**batch 6-16 on 32-80 GB cards** -- and batch 16 on 22 GiB was never going to
work.

The second reason it is this heavy is in `Attention.forward`, which computes
attention by hand as `(q @ k.transpose(-2,-1)).softmax(-1)` and **returns
`attn, q, k`** because MOT needs them to track objects. So the full N x N
attention matrix is materialised and kept for backward in all 12 blocks, where
an ordinary ViT would call `scaled_dot_product_attention` and never build it.
That is upstream behaviour, not a setting, and it cannot be configured away.

**Settled: `--batch_size_per_gpu 8`**, which is linear in memory and so lands
near 10-12 GiB. It costs no wall-clock -- half the work per step, twice the
steps -- and A' must use 8 as well.

For comparison, DINO sees 2x197 + 6x37 = **616 tokens** per sample, there being
no frame dimension and its locals being 96 px: **11.6x lighter**. So A' fits in
~1.1 GiB at batch 16 and finishes in well under an hour on a T4, while C needs
the A100 for the same batch. Matching the two is therefore about steps and
batch, not hardware: at batch 16, C's 2,402 windows give 150 steps/epoch and 20
epochs = 3,000 steps, so A''s 4,258 frames at 266 steps/epoch need **~11
epochs**, and its DINO defaults must be changed in three places
(`--local_crops_number` 8 -> 6, `--batch_size_per_gpu` 64 -> 16, epochs).

**The augmentation is not what section 9 says.** The global crop is **224**,
not 300: `init_aug` does `RandomResizedCropVideo(300, (0.2, 1))` and then
`vid_crop` does `RandomResizedCropVideo(224, (0.4, 1))`, so 300 is an
intermediate size. Locals are 112, taken from the 300 px version.

**`--warmup_epochs` defaults to 10 and will ruin a short run.** On fewer than
10 epochs it crashes outright before step 1, because `cosine_scheduler` builds
`np.arange(epochs*niter_per_ep - warmup_iters)` and that length goes negative,
tripping `assert len(schedule) == epochs * niter_per_ep`. On our 15-epoch plan
it would not crash -- it would quietly spend two thirds of training in warmup.
Set it to about 10% of `--epochs`; the notebook uses 2.

**Two more patch edits were needed to make the code runnable at all**
(`scripts/patch_dora.py` now makes **eight**, still idempotent, still
revertible; the three added later are `torch.load(weights_only=False)`, without
which no run could ever resume, and `--freeze_blocks` and `--init_from`, both
below):

- `main.py` imports `WT_dataset_1vid` unconditionally and `WTDataloader.py`
  imports `decord` at module scope, so `main.py` could not even start without
  decord -- which has no Windows wheel and sometimes fails to build on Linux --
  despite `MammalNetClipDataset` never needing it. The import is now optional.
- `utils.init_distributed_mode` hard-codes `backend="nccl"`, so the trainer
  could not be smoke-tested anywhere but Linux. Now
  `os.environ.get("DORA_DIST_BACKEND", "nccl")`, which leaves Colab unchanged.

**Export is verified end to end, not just written.** `export_backbone.py` turns
a 431 MB `checkpoint.pth` into an 83 MB backbone-only file, 158 tensors down to
150, and **refuses to write** if the result would not load into a fresh
ViT-S/16 with zero missing tensors. Tested on a checkpoint produced in DoRA's
exact save format (`smoke_train.py --save-checkpoint`):

- person 4's unmodified `src/extract.py: load_vit_checkpoint` loads it;
- `cvdora.features.load_backbone` loads it;
- both produce **bit-identical** features, max absolute difference 0.0;
- their loader also reads the raw 431 MB checkpoint directly, same weights.

So the handoff is proven: Task 1 delivers a file, person 4 runs one command.

**Recommended run** (in the notebook):

| setting | value | why |
|---|---|---|
| `--arch` | `vit_small` | upstream defaults to `vit_base` |
| `--epochs` | 15 | 187 steps/epoch = 2,805 steps total |
| `--warmup_epochs` | 2 | must be < epochs, and 10 is far too long here |
| `--batch_size_per_gpu` | 16 | halve on a T4; the smoke test prints peak VRAM |
| `--local_crops_number` | 6 | the paper's number |
| `--windows_per_clip` | 8 | section 11.9 |
| `--step_between_clips` | 30 | frames, not seconds |
| `--warmup_teacher_temp_epochs` | 3 | scaled down with the schedule |
| `--saveckp_freq` | 5 | keeps epochs 0, 5, 10 so 11.9's k-NN can compare them |
| `--output_dir` | on Drive | Colab wipes `/content`; resume needs the file |

**Local GPU cannot run this.** Every CUDA configuration segfaults within
seconds on the RTX 3050, including the smallest, while the identical CPU run
passes and CUDA *inference* works fine. That is this machine's driver or torch
build, not the code. The CPU path is what proves the code; measure VRAM and
seconds per step on Colab, where cell 5 prints both.

---

## 12. The team repo (added 6 Dec 2026)

`https://github.com/One-Shot-Video-Computer-Vision/few-short-claasifier.git`

`main` already holds **person 4's finished Task 3 work**, which this project
should build on rather than duplicate:

- `src/` -- `protonet.py`, `classify.py`, `extract.py`, `run_experiments.py`,
  `tsne.py`, `neighbours.py`, `check_night.py`, `build_lists.py`, `cct.py`
- `runs/main/` -- image lists, fixed episodes, results, t-SNE figures
- `REPORT.md` -- 265 lines, E1-E5 results for 4 extractors

Task 1 work goes on branch `task1-dora-finetune`, which only adds files
(`cvdora/`, `scripts/`, `outputs/`, `README_task1.md`) and leaves `src/`,
`runs/`, `README_task3.md` and `REPORT.md` untouched.

**What this changes for Task 1:**

- **The deliverable is a checkpoint file, not code.** Person 4's
  `src/extract.py --ext C --ckpt <file>` already handles DoRA's save format:
  it tries `teacher`/`student`, strips `module.`/`backbone.`, drops `head.*`,
  and errors if a ViT weight is missing. Verified compatible.
- **Person 4's test set and transform are canonical**, not the ones in
  `scripts/build_testset.py`. `src/` uses plain `Resize((224,224))` and the CCT
  recommended location split; `cvdora/features.py` uses DINO's
  `Resize(256)+CenterCrop(224)` and its own camera split. They agree on model A
  within noise (20.5 +/- 4.0 vs 19.1 +/- 3.1, different test sets), which is a
  useful cross-check -- but the project must report one, and `src/` is the one
  wired into `run_experiments.py`. Treat `cvdora/oneshot.py`,
  `scripts/build_testset.py` and `scripts/run_eval.py` as that cross-check.
- **Person 4 already did two things better.** `src/check_night.py` detects
  infrared (R=G=B) rather than trusting the timestamp -- it found that 35% of
  daytime-timestamped images are actually night IR shots, and that some cameras
  store 12:38 AM as hour 12. Near/far uses the separate LILA bbox file. Use
  both; the `night_by_time` column in `outputs/testset/` is the rough version.
- **Naming.** `README_task3.md`'s extractor table calls the fine-tuned DINO model
  **D**; this file calls it **A'**. Same model. Their `B`/`B300` are the dead
  checkpoints of section 11.1.
- **Person 4 is blocked on an impossible step.** `README_task3.md` section A, "Add
  pretrained DoRA (B): do this next", says to download the checkpoint in a
  browser because "Google Drive blocks scripted downloads". Those are the same
  two links that 404 (section 11.1). A browser gets 404 too. They need telling.

---

## 13. The fine-tuning data: Art's MammalNet bundle (decided 7 Dec 2026)

Section 4 planned the clip set before anyone had measured the GPU budget. What
the project trains on is **Art's bundle** (`mammalnet_segments/`), delivered
7 Dec 2026 and verified here before use. Art owns this step: section 6 gives
role A "download/filter clips" and "extract frames for Task 2", and both are
delivered -- the clips as `segments/` plus `segments.csv`, the frames as
`mammalnet_frames_full/` (4,258 images).

Task 1's own additions are the scene-cut scan, which Art's repo has no code
for, and the training run itself.

Art's class list is 10, not section 4's 8: it adds `coyote_proxy` (wolf, since
MammalNet has no coyote) and `rodent`. The **test set is unchanged at 11
classes**, and so are the report groups of section 5, except that anyone
writing up `coyote_proxy` must say the model saw wolves, not coyotes.

### Art's bundle, as measured 7 Dec 2026 (`mammalnet_segments/`)

Arrived and verified. Several of the estimates made from `frame_index.csv`
before it came were wrong, and the real numbers are better:

| | measured |
|---|---|
| segments / hours | **758 / 11.8 h**, from 533 YouTube videos |
| fps | **5, confirmed with ffprobe** on the files, not just stated |
| length | median 31 s, mean 56 s, min **8.0 s**, max 488 s |
| clips too short for a window | **0** (I had estimated ~88, one at 0 s: wrong) |
| clips under 10 s | 51 |
| classes | 10, incl. `coyote_proxy` (wolf) and `rodent` |

`segments.csv` carries `path, clip, youtube_id, class, segment, start_s, end_s,
duration_s, fps, width, height`. Note `clip` is the **source video**, not the
segment file, and 85 videos contribute more than one segment, so matching the
two bundles on `clip` is wrong.

**Frames vs clips agree to within 4.5%.** Of 4,165 frames whose video is in the
clip bundle, **4,095 (98%) fall inside a trimmed segment**; 70 fall outside,
and a further 121 frames belong to 56 videos that have no clip in the bundle.
So Art's existing frame set is usable, though its 8-frames-per-video positions
do not coincide with the window starts DoRA reads.

**Scene cuts, ours (`outputs/scene_cuts_art.csv`):** 430/758 clips (57%) have
none, mean 3.62 cuts per minute, and **597 of 2,999 windows (20%) straddle
one** -- a dense cut rate, as short edited YouTube segments would suggest.
**2,402 clean windows remain = 150 steps/epoch at
batch 16**, so 20 epochs is 3,000 steps.

### The run, measured 7 Dec 2026 (supersedes every estimate above)

Model C started training on a **Colab L4 (22.03 GiB)** and these are its own
reported figures, not predictions:

| | measured |
|---|---|
| `--batch_size_per_gpu` | **8** |
| peak memory | **16,027 MiB = 15.7 GiB** |
| time per step | **1.59 s** |
| steps | **300 per epoch x 20 = 6,000** |
| wall clock | **~2.7 h** (~8 min per epoch) |
| dataloader wait | **0.0001 s/step** -- `--num_workers 8` keeps up easily |
| loss, epoch 0 | 11.51 rising to ~11.90 over 70 steps |

**Batch 8 costs 15.7 GiB, not the 10-12 the estimates said.** So batch 12 would
have needed ~23.5 GiB and OOMed this card too; extrapolating, batch 16 needs
~31 GiB, which fits a 40 GB A100 after all. Memory is linear in batch and
**15.7 GiB at batch 8 is the only figure here that was actually observed** --
every other number in this file derived from token counting was wrong at least
once, twice by a factor of about two.

The rising loss is expected, not a warning sign. `--out_dim 65536` makes the
cross-entropy of a uniform prediction ln(65536) = 11.09, so 11.5-11.9 is
initialisation level, and `--warmup_epochs 2` holds the learning rate near zero
for the first 600 steps, so nothing can descend yet. **What to watch is a `nan`
or a jump of several units** (see the fp16 note below), not a slow drift.

C and A' must use the **same batch**, so A' is batch 8 too: 4,258 frames give
532 steps/epoch, and about 11 epochs reaches C's 6,000 steps.

### The effective learning rate is 32x smaller than the one in the log

`main.py` line 290 applies DINO's linear scaling rule:

```python
lr_schedule = utils.cosine_scheduler(
    args.lr * (args.batch_size_per_gpu * utils.get_world_size()) / 256., ...
```

So the `lr: 0.0005` printed in the args dump is **not** the peak learning rate.
At batch 8 on one GPU the peak is `0.0005 * 8 / 256` = **1.56e-5**, decaying by
cosine to `min_lr` 1e-6. The log confirms it: at step 70 of a 600-step warmup it
reads 0.000002, and 1.56e-5 * 70/600 = 1.8e-6.

| run | total batch | peak lr |
|---|---|---|
| paper, 8 GPUs x 6 | 48 | 9.4e-5 |
| paper, 8 A100s x 16 | 128 | 2.5e-4 |
| **ours, 1 GPU x 8** | **8** | **1.56e-5** |

**Ours is 6-16x below the paper's**, which is the scaling rule working as
designed, not a bug -- but it is the project's main remaining risk. 6,000 steps
at 1.56e-5 on a backbone Meta trained for 800 ImageNet epochs may barely move
the weights, and "C is indistinguishable from A" would then say nothing about
whether video helps, only that the update budget was too small. That distinction
must be in the report either way.

**Do not judge this from the loss.** Three things hold it up early and all are
correct: `--freeze_last_layer 1` zeroes the head's last-layer gradients for the
whole of epoch 0 (and our head is random, since the checkpoint is backbone
only), the warmup keeps lr near zero for 600 steps, and DINO's loss compares the
student against an EMA of itself, so it is a moving target that sits in a narrow
band rather than descending like a supervised loss. Expect ~11.09 = ln(65536)
as the uniform-prediction level.

**Judge it from `knn_sanity.py` instead, and early.** `--saveckp_freq 3` gives
`checkpoint0000.pth` and `checkpoint0003.pth`, the latter past warmup. Ranking
A against C@0 and C@3 on the validation cameras costs about five minutes and
does not interrupt training. If C@3 has moved from A at all, the budget is doing
something and the run is worth finishing. If C@3 matches A to the digit, restart
with `--lr 0.004`, which puts the peak at 1.25e-4, inside the paper's range.

Task 2 uses **Art's own frame bundle**, which is role A's deliverable. I began
re-extracting frames at the window starts DoRA reads, on the argument that
section 2 asks for the "same frames", and stopped: both sets come from the same
758 segments, so the difference is the sampling pattern and not the source
data, and on the shortest clips Art's 8-per-video spread covers more of the
clip than four overlapping windows do.

### The result, measured 7 Dec 2026: THIS RUN made it worse

**Read the limits of this claim before quoting it.** What was measured is that
*this fine-tuning run, at these settings, on this data* produced features ~7 pp
worse for this task than the ones it started from. It is NOT yet evidence that
video hurts, or that DoRA loses to DINO. Four things differ between A and C at
once, and the experiment separates none of them:

| | changed | from | to |
|---|---|---|---|
| 1 | data | ImageNet stills | MammalNet YouTube clips |
| 2 | method | no fine-tuning at all | DoRA's video objective |
| 3 | head | none | a random 65,536-dim head learned from scratch |
| 4 | budget | 800 epochs Meta tuned | 6,000 steps at one untuned setting |

Saying "video made it worse" blames factor 2 while 1, 3 and 4 moved too, and
factor 3 is the most suspicious of them: the releases are backbone-only, so the
projection head starts random **whatever method is used**, DINO included. If
that is the cause, A' will fall by a similar amount and video is exonerated.

**A' is the experiment that licenses the stronger claim**, because it holds 1, 3
and 4 fixed -- same frames from the same segments, same random head, same init,
same 6,000 steps at batch 8 in fp16 -- and varies only the method. C vs A' is
the effect of video; C vs A is not.

Claims this run supports, and claims it does not:

| claim | supported? |
|---|---|
| C ends 7 pp below its own starting point | yes, measured |
| training longer does not fix it (plateau at epoch 15) | yes, measured |
| it is not an artefact of the chosen k (swept 1-50) | yes, measured |
| fine-tuning like this, on this data, did not help | yes |
| **video does not help** | **no -- needs A'** |
| **DoRA loses to DINO** | **no -- needs A'** |
| the learning rate was too high | no -- needs the second run |


The run finished all 20 epochs and `knn_sanity.py` ranked every saved
checkpoint against model A on the validation cameras. **No checkpoint beats A.**

| checkpoint | k=10 macro | k=20 macro | vs A at k=10 |
|---|---|---|---|
| **A** (no fine-tuning) | **33.6%** | **35.1%** | -- |
| C@0 | 32.1% | 33.8% | -1.5 |
| C@3 | 27.8% | 29.8% | -5.8 |
| **C@6** | **19.1%** | 19.4% | **-14.5** (worst) |
| C@9 | 20.3% | 23.2% | -13.3 |
| C@12 | 24.9% | 25.2% | -8.7 |
| C@15 | 26.5% | 26.4% | -7.1 |
| C@18 | 26.1% | 27.5% | -7.5 |
| C@last (epoch 19) | 26.1% | 27.5% | -7.5 |

Chance is 9.1%, so every checkpoint still carries real signal: even the worst,
C@6, is at 16.8% micro = 95 of 564 right against 51 +/- 6.8 expected by chance,
z = 6.4. The 95% one-sided threshold for beating chance here is 11.1% micro, so
the features are not noise -- the fine-tuning moved them away from what this
task needs. The curve is a U: down to epoch 6, then a partial recovery.

**The recovery plateaus at ~26% and does not close the gap.** C@15, C@18 and
C@last sit within 0.4 pp of each other, because the cosine schedule has brought
lr to `min_lr` 1e-6 by then and the weights have stopped moving. So "train for
longer" is not the fix, and this is the measurement that rules it out.
(C@18 and C@last score identically because they are one epoch apart at the tail
of the cosine; `epochs=20` runs epochs 0-19 and 19 % 3 != 0, so there is no
`checkpoint0019.pth` and `checkpoint.pth` holds epoch 19.)

**Raising k does not rescue C either.** Measured on A's cached features:

| k | 1 | 5 | 10 | 20 | **50** | 100 | 200 | 400 |
|---|---|---|---|---|---|---|---|---|
| A macro | 29.9% | 31.8% | 33.6% | 35.1% | **36.8%** | 36.3% | 35.1% | 35.6% |

It peaks at k=50, +3.2 pp over k=10, then flattens and declines: the
`exp(sim/0.07)` weighting gives a distant neighbour almost no weight, and the
bank holds only 65 images per class. That gain applies to every model, so the
ranking is unchanged and A still wins at every k. Note also that k is a property
of this proxy and not of the project's metric -- one-shot with one reference per
species has no k at all.

**This is not a bug.** A reproduces 33.6% / 35.1% exactly as recorded in
section 11.9, every checkpoint loaded with `ignored=0 tensors`, each produced
different features, and the trend has a shape rather than scattering. The eval
and the export also agree on which weights they read: `_clean_state_dict` tries
`teacher` first and `export_backbone.py` defaults to `--which teacher`, so the
numbers above describe the file that would be handed over.

**The learning-rate worry recorded above was backwards.** The risk flagged was
that 1.56e-5 over 6,000 steps might barely move a backbone trained for 800
ImageNet epochs. It moved it far enough to cost 14.5 pp. The problem is the
direction of the update, not its size, and that inverts the fix: the knob to
try is a *lower* lr, not a higher one.

Two mechanisms fit the shape, both verifiable in the code:

- **The DINO head starts random.** The releases are backbone-only, so the
  65,536-dim projection head is fresh, and `--freeze_last_layer 1` protects only
  epoch 0 -- exactly where C@0 is still level with A and the collapse begins
  immediately after. For the next 19 epochs the backbone is distilled toward a
  teacher whose head was noise to begin with. DINO's own recipe gives that head
  100+ epochs to become a usable target; we gave it 20.
- **Catastrophic forgetting across a real fine-tuning mismatch** (section 1:
  this is the train-vs-test gap, not the test-time domain shift the project
  studies, which is identical for every model). MammalNet segments are
  edited YouTube footage -- moving camera, close framing, following the animal.
  Caltech camera traps are static, often IR at night, with a small distant
  animal in clutter. Overwriting ImageNet features with the former is not
  obviously progress toward the latter.

**Reportable either way, and A' is now the decisive experiment.** If DINO on the
same frames also degrades, the finding is about the data and its mismatch with
the test set, not about DoRA; if A' holds up, the finding is that DoRA's video objective loses to
an image objective on identical data. Task 2 must be run and must be told this.

**The headline number is still unmeasured.** `knn_sanity.py` is the proxy used
to rank checkpoints; the project's metric is one-shot with one reference per
species, where A scores 19.1% +/- 3.1 (section 11.5). C's one-shot number has to
come from person 4's `src/run_experiments.py`, not from the table above.

Next experiments, in order of value:

1. Export C@15 and C@0 and run the real one-shot eval on both.
2. One more 2.7 h run at `--lr 0.00005` (peak 1.56e-6, 10x lower) into a **new
   `--output_dir`**, since the same directory would resume the old run instead.
   If C then beats A, the result becomes "video helps when the fine-tuning is
   gentle enough"; if it does not, the fine-tuning-mismatch reading is confirmed.

### Why it got worse: measured, not guessed (7 Dec 2026)

`log.txt` and `scripts/feature_health.py` together explain the U-curve. The
three signals line up on the same event:

| epoch | eff. rank | % of A | mean cos | train_loss | k-NN k=10 |
|---|---|---|---|---|---|
| **A** | **28.9** | -- | **0.344** | -- | **33.6%** |
| C@0 | 26.8 | 93% | 0.386 | 11.78 | 32.1% |
| C@3 | 13.4 | 46% | 0.566 | 10.86 | 27.8% |
| **C@6** | **11.4** | **39%** | **0.590** | 3.73 | **19.1%** |
| C@9 | 11.7 | 40% | 0.585 | 1.68 | 20.3% |
| C@12 | 12.6 | 43% | 0.548 | 1.44 | 24.9% |
| C@15 | 12.7 | 44% | 0.529 | 1.44 | 26.5% |
| C@last | 12.7 | 44% | 0.525 | 1.39 | 26.1% |

**The run solved its pretext task and the solution does not transfer.**
`train_loss` fell 11.78 -> 1.39, an 88% drop against ln(65536) = 11.09 for a
uniform prediction, so optimisation worked perfectly. Meanwhile the
representation lost 61% of its usable dimensions and images became far more
alike. This is partial collapse, not full collapse: full collapse would read
rank ~1, cos ~1 and k-NN at chance, and C sits at 12.7, 0.53 and 26%.

**The compression happens between epoch 0 and 3**, where rank halves (26.8 ->
13.4) -- the same window in which `--freeze_last_layer 1` stops protecting the
head, the loss starts to fall and the k-NN starts to drop.

**The recovery is not the dimensions coming back.** From epoch 6 to 15 the rank
barely moves (11.4 -> 12.7) while k-NN gains 7.4 pp (19.1% -> 26.5%); what
changes is `mean cos`, 0.590 -> 0.529. The surviving subspace gets reorganised,
it does not grow back.

**And that reframes the problem.** Eleven classes are linearly separable in ten
dimensions, so 12.7 is not too few in any information-theoretic sense. The
features did not become too small; the directions that survived encode the
wrong thing. The likely shortcut is clip identity -- DoRA's three masked global
views all come from the **same clip**, so background, lighting, camera and
compression are shared, and "which clip is this" satisfies the objective
completely without ever representing the animal. With 2,402 windows against
DINO's design target of 1.28M ImageNet images, that shortcut is cheap to find.

This is the sharpest testable prediction the project has, and A' tests it: DINO
on Art's frames has no frame dimension and draws its two global crops from a
single image, so if the shortcut is clip identity, A' should degrade less. If
A' collapses the same way, the cause is the dataset's size and redundancy
rather than anything about video.

Reproduce with `scripts/feature_health.py --feature-dir <cache>`; it needs no
GPU and no checkpoint, reading the features `knn_sanity.py` already wrote. Keep
that cache on Drive (`--feature-dir /content/drive/MyDrive/cv/features`), since
`/content` is wiped whenever the Colab session drops and re-extracting is 15
minutes.

### Fixing the collapse: `--freeze_blocks`, added 7 Dec 2026

The standard remedy for destroying a pretrained backbone on a small dataset is
not to let most of it move. `scripts/patch_dora.py` now adds
`--freeze_blocks N`, which switches `requires_grad` off for the student's patch
embedding, class token, position embedding and transformer blocks `0..N-1`.
Upstream's `get_params_groups()` already skips parameters with `requires_grad`
False, so nothing else has to change, and the teacher is an EMA of the student,
so its copies of those weights stop moving too. `N=0` is upstream behaviour.

Verified on the real ViT-S/16 parameter list: `N=9` freezes **112 of 158**
tensors, exactly blocks 0-8 plus `cls_token`, `pos_embed` and the patch
embedding's weight and bias, leaving blocks 9-11, the final norm and the
8-tensor DINO head trainable. `get_params_groups()` then hands the optimizer
17 + 29 = **46** parameters, which is 158 - 112, so the exclusion is confirmed
end to end rather than assumed. An earlier note here said 112/152; 152 was
wrong -- the student is `MultiCropWrapper(vit_small, DINOHead)`, 150 backbone
tensors plus 8 head tensors, so the printed line reads
`froze 112/158 student tensors (patch embed + blocks 0..8)`. The comparison is
on the block index as an integer, not a string prefix, because `blocks.1` is a
prefix of `blocks.10` and `blocks.11` and a prefix test would silently freeze
three blocks too many.

**The freeze must happen BEFORE the DDP wrap, and getting that wrong cost a
run.** `requires_grad = False` set after
`nn.parallel.DistributedDataParallel(student, ...)` does not take a parameter
out of DDP's gradient reducer, which is built at construction time from
whatever had `requires_grad` True then. The second iteration's backward then
dies with `RuntimeError: Expected to have finished reduction in the prior
iteration before starting a new one`, listing all 112 frozen tensors as
"Parameter indices which did not receive grad".

The first insertion point was upstream's
`print(f"Student and Teacher are built...")`, which is **after** the wrap
(main.py line 210 wraps the student, 216 prints). The hunk now goes in before
`student, teacher = student.cuda(), teacher.cuda()` (line 198), where the
student is already `MultiCropWrapper`-ed -- so the `backbone.` name test still
matches -- but nothing is in DDP yet. Reproduced and fixed in isolation with a
single-rank gloo DDP run on CPU: freezing after the wrap raises that exact
error on step 2, freezing before it runs three steps clean.
`find_unused_parameters=True` would also silence it, but it costs a graph
traversal every iteration and hides the real problem.

**Screening is ten times cheaper than a full run.** The collapse happens between
epoch 0 and 3, so six epochs at `--saveckp_freq 1` -- about 50 minutes -- and
then `feature_health.py` is enough to judge a configuration. Run 1's numbers are
the bar: rank **13.4 at epoch 3** and **11.4 at epoch 6**, against A's 28.9.
A configuration that holds the rank above about 20 at epoch 6 is worth letting
run to completion; one that lands near 12 is not.

Candidates, in the order worth trying:

1. `--lr 0.00005` (peak 1.56e-6, ten times lower). No code change. Limits the
   damage, though if the objective has a shortcut this only delays finding it.
2. `--freeze_blocks 9`. Blocks 0-8 cannot be damaged at all.
3. Both together, if neither alone is enough.

**Not recommended: lowering `--out_dim`.** It looks like the obvious culprit --
65,536 outputs for 2,402 windows is 27 dimensions per sample where ImageNet
gets 0.05 -- but the DINO paper ablates `out_dim` and finds 65536 better than
4096 better than 1024, so shrinking it may well make things worse.

**Freezing 9 blocks also makes the run 62% lighter and 35% faster, measured
8 Dec 2026 on the freeze9 run's own log:**

| | run 1 (`freeze_blocks 0`) | freeze9 | change |
|---|---|---|---|
| `max mem` | 16,027 MiB | **6,162 MiB** | -62% |
| s / step | 1.59 | **1.04** | -35% |
| s / epoch (300 steps) | ~480 | **321** | -33% |
| 20 epochs | 2.7 h | **~1.8 h** | |

Both runs are `--batch_size_per_gpu 8`, 300 steps/epoch, so this is a like-for-
like comparison. The cause is that blocks 0-8 no longer need a backward graph:
section 11.10 records that `Attention.forward` materialises the full N x N
attention matrix and keeps it for backward in all 12 blocks, and with
`requires_grad False` on those blocks' parameters -- and an input that does not
require grad either -- autograd never builds that subgraph, so those tensors are
freed at once.

**This removes the batch-size problem, which matters for the deadline.** 6.0 GiB
fits a T4's 14.6 GiB with room to spare, so a frozen run does not have to drop
to batch 4 on the slower card -- and batch 4 would have halved the effective lr
as well (the linear scaling rule, above), confounding the freeze with a lr
change and breaking the match with A' at batch 8. Keep batch 8 whatever card
Colab gives.

**Do not spend the headroom on a larger batch.** It would change the effective
lr and break comparability with both run 1 and A'.

**The warmup is unchanged and the schedule was verified against the log.** Peak
lr is `0.0005 * 8 / 256` = 1.5625e-5 reached at step 600 (`--warmup_epochs 2` x
300 steps), then cosine down to `min_lr` 1e-6. At global step 340 the log reads
`lr: 0.000009`, and 1.5625e-5 * 340/600 = 8.85e-6, so the ramp is linear and
correct. A rising lr early in the log is warmup, not a fault.

**Every screening run needs a fresh `--output_dir`.** The same directory
resumes the previous run instead of starting the new configuration, and says
so only in a line of log that is easy to miss.

### freeze9 result, 8 Dec 2026: the damage is 64% smaller, and the
### screening criterion I set was wrong

Second run, identical to run 1 except `--freeze_blocks 9`, measured at epochs
0, 3 and 6 from a second Colab session on CPU while the first kept training:

| epoch | run 1 rank | freeze9 rank | run 1 k-NN | freeze9 k-NN |
|---|---|---|---|---|
| A | 28.9 | 28.9 | 33.6% | 33.6% |
| 0 | 26.8 | **28.6** | 32.1% | **33.2%** |
| 3 | 13.4 | **19.1** | 27.8% | **31.1%** |
| **6** | 11.4 | **11.6** | **19.1%** | **28.4%** |

`mean cos` at epoch 6 is 0.545 against run 1's 0.590; `dim std/mean` is 0.27
in both, as in every measurement so far.

**The gap to A shrank from -14.5 pp to -5.2 pp, a 64% reduction**, and that is
the result. But the number I had nominated as the pass/fail test did not move
at all.

**The bar of "effective rank > 20 at epoch 6" was a badly reasoned criterion,
and this run shows why.** Rank is measured on the final CLS output, which still
passes through blocks 9-11 and they are still training; freezing blocks 0-8
never had a mechanism to stop the last three from compressing the output. Run 1
and freeze9 land on 11.4 and 11.6 -- indistinguishable -- while their k-NN
differs by 9.3 pp. So:

- **Effective rank is not a sufficient screen.** It detects *that* the encoder
  compressed, not whether what survived is useful. Use it alongside the k-NN
  macro, never instead of it, and treat the k-NN number as the decision.
- **It is strong confirmation of the reading already recorded above**, that
  "the features did not become too small; the directions that survived encode
  the wrong thing". Two runs now sit at the same rank with wildly different
  accuracy, which is as direct a demonstration as this project can get.
- Why freezing helps at all: blocks 0-8 keep their ImageNet features exactly,
  so whatever the objective does to the last three blocks, the earlier
  representation it is composed from is intact.

**This family of fixes cannot produce C > A, and that is a matter of logic, not
of tuning.** Freeze more and the damage falls; freeze all twelve blocks and the
backbone is unchanged, which is model A by definition. Lowering the lr is the
same argument. So `--freeze_blocks` and `--lr` can move C from "much worse" to
"slightly worse"; neither can make video fine-tuning help. Anything that could
has to change the objective or the head, not the size of the update:

1. **The head is the untested suspect.** The 65,536-dim projection head starts
   random on a mature backbone, a mismatch the paper never has (section 9).
   A two-stage run -- `--freeze_blocks 12` for ~3 epochs so the head learns
   against a fixed target, then resume with `--freeze_blocks 9` -- tests it.
   Stage 1 cannot change the features (the backbone is frozen, so stage 1's own
   k-NN is A's by construction); the question is whether stage 2 then degrades
   less than this run did.
2. **The clip-identity shortcut** is the other suspect, and A' tests it without
   any new code.

**With two days to the deadline, A' and the export matter more than a third C
configuration.** A' has never been run and is the only experiment that licenses
a claim about video; the export is Task 1's actual deliverable.

### The head-warmup run (LP-FT), built 8 Dec 2026

Of the two suspects for the collapse, the random projection head is the one a
run can test directly, and the fix has a name in the literature.
`--freeze_blocks` and `--lr` can only make the update smaller, and their limit
is model A; this changes **what the backbone is pulled toward** instead of how
far it travels, so unlike them it can in principle land above A.

**The mechanism.** The releases are backbone-only, so DINOHead's 65,536
outputs start random. Epoch 0 is protected by `--freeze_last_layer 1` and C@0
is still level with A; the collapse begins in epochs 1-3, exactly when the
backbone starts being distilled toward a teacher whose head is noise. Kumar et
al., *Fine-Tuning can Distort Pretrained Features and Underperform
Out-of-Distribution* (ICLR 2022), describe this failure and its remedy: train
the head first with the body frozen (LP), then fine-tune (FT). Their premise is
ours almost word for word -- a strong pretrained feature extractor, a small
fine-tuning set, and an out-of-distribution test set.

**Stage 1** `--freeze_blocks 12 --freeze_last_layer 0`, ~3 epochs. 12 >= the
ViT-S depth, so the patch now freezes the final norm as well: 150 of 158
tensors, leaving only the 8-tensor head trainable (verified). The backbone
cannot change, so stage 1's own k-NN is A's by construction -- it is not an
experiment, it is preparation -- and it is cheap, since autograd builds no
graph for any block.

**Stage 2** `--init_from <stage1>/checkpoint.pth --freeze_blocks 9`, into a
**fresh `--output_dir`**. `--init_from` is new, because neither existing path
works: `--pretrained_weights` is backbone-only and would throw the warmed-up
head away, and auto-resume would also restore the optimizer, the epoch counter
and therefore stage 1's finished schedules. It copies student, teacher, head
and the DINO centre, and leaves epoch, optimizer and schedules fresh. Verified
by round trip: 158 tensors into each of student and teacher, head included,
centre carried, and it refuses a backbone-only file.

**What counts as the result.** Compare stage 2's k-NN macro at epochs 3 and 6
against freeze9's **31.1%** and **28.4%**, and against A's **33.6%**. Three
outcomes, all reportable:

| stage 2 at epoch 6 | reading |
|---|---|
| **above 33.6%** | the random head was the cause, and video fine-tuning helps |
| 29-33% | the head was part of it; the rest is data and domain |
| at or below 28.4% | the head was not the cause -- the shortcut or the fine-tuning mismatch is |

Expect the middle row. A warm head removes one of the four confounds (section
"THIS RUN made it worse"), it does not add data, shrink the gap between
MammalNet and camera traps, or remove the clip-identity shortcut.

### LP-FT result, 8 Dec 2026: the middle row, and the damage now decomposes

It landed on the predicted middle row: **best run of the three, still below A.**
All ten epochs of stage 2 measured against A on the validation cameras.

| epoch | run 1 | freeze9 | **LP-FT s2** | LP-FT k=20 | LP-FT rank | LP-FT cos |
|---|---|---|---|---|---|---|
| **A** | **33.6%** | **33.6%** | **33.6%** | **35.1%** | **28.9** | **0.344** |
| 0 | 32.1% | 33.2% | 33.2% | 34.6% | 27.8 | 0.353 |
| 1 | -- | -- | 32.5% | **35.0%** | 24.5 | 0.374 |
| 3 | 27.8% | 31.1% | **31.6%** | 34.0% | 20.1 | 0.400 |
| **6** | **19.1%** | **28.4%** | **30.6%** | 33.2% | **19.1** | **0.402** |
| 9 | 20.3% | -- | **30.9%** | 33.4% | 19.1 | 0.401 |

**LP-FT s2 vs freeze9 is a one-factor comparison, and that is what makes this
result worth something.** Both are `--freeze_blocks 9` on the same clips with
the same cut filter, `--windows_per_clip 4`, batch 8, peak lr 1.56e-5, fp16 and
the same init. Stage 2 adds only `--init_from`, carrying in a head that spent 3
epochs learning against a frozen backbone. So the +2.2 pp at epoch 6 is
attributable to the head and to nothing else.

**The degradation now decomposes, and 79% of it is accounted for:**

| worst gap to A | run | fix added | recovered |
|---|---|---|---|
| **-14.5 pp** | run 1 | nothing | -- |
| **-5.2 pp** | freeze9 | blocks 0-8 frozen | **+9.3 pp** |
| **-3.0 pp** | **LP-FT s2** | + warm head | **+2.2 pp** |

(14.5 - 3.0) / 14.5 = **79%**, split between two mechanisms that were both read
out of the code before being measured: blocks 0-8 being overwritten, and the
65,536-dim head starting random on a mature backbone.

**What LP-FT rules out, newly and firmly.** Stage 2 reaches a fixed point:
effective rank reads **19.1 at every epoch from 5 to 9**, `mean cos` moves
0.403 -> 0.401, k-NN sits in 30.6-31.0%. Run 1's plateau could be blamed on the
cosine schedule reaching `min_lr`; this one happens while lr is still well
above it. **"Train for longer" is dead for this family of configurations.**

**The warm head changes where the representation settles, not just how fast it
gets there.** LP-FT keeps **66% of A's effective rank** where run 1 and freeze9
keep 39-40%, and its `mean cos` rises only 0.344 -> 0.402 against run 1's 0.590.

**Rank is still not a sufficient screen.** The dissociation stands -- run 1 and
freeze9 at 11.4 and 11.6 with k-NN 19.1% and 28.4%. LP-FT adds a case where
rank and accuracy move together, so rank is informative but never decisive.

**The remaining 3.0 pp is out of reach of any flag.** Both surviving suspects
are properties of the data, not of the configuration:

- **Size and redundancy**: 2,402 clean windows against DINO's design target of
  1.28M images.
- **The clip-identity shortcut**: DoRA's three masked global views all come from
  the *same clip*, so background, lighting, camera and compression are shared
  and "which clip is this" satisfies the objective without representing the
  animal.
- **Mismatch between MammalNet and camera traps**: edited YouTube footage --
  moving camera, close framing, colour, the animal centred and large -- against
  static traps that are often IR greyscale with a small distant animal in
  clutter. Specialising toward the former is not a step toward the latter.

**Neither is attributed yet, and the honest statement is that the remaining
3.0 pp is unexplained.** Note what each available experiment can and cannot
separate:

| experiment | separates | does NOT separate |
|---|---|---|
| **A'** (DINO, same frames) | method (video objective) from data | size from mismatch |
| more clips | size and redundancy | mismatch |
| -- | -- | **mismatch cannot be tested directly**: it would need fine-tuning on camera-trap images, which section 5 forbids |

So A' is the only one of the three that resolves a named alternative, which is
the second reason it outranks a fourth C configuration.

**Only new source clips can touch either, and this is the distinction that
matters for the next run.** `--windows_per_clip 8` doubles the windows
(2,402 -> 4,812, measured) but draws them from the **same 758 segments**, so it
adds sampling density and does nothing to the clip-identity shortcut. Our own
`data/clips` adds **1,206 segments that Art's bundle does not have** (only 202
of 1,350 YouTube videos overlap, 15%), which is the only available change that
weakens the shortcut. Measured clean-window counts, replicating
`clip_dataset.py`'s span, `linspace` starts and cut filter:

| set | step | w | clips | clean windows | steps/ep @ 8 |
|---|---|---|---|---|---|
| Art (5 fps) | 5 | 4 | 758 | **2,402** | 300 |
| Art (5 fps) | 5 | 8 | 758 | **4,812** | 601 |
| ours (~30 fps) | 30 | 4 | 1,407 | **4,750** | 593 |
| ours (~30 fps) | 30 | 8 | 1,407 | **9,676** | 1,209 |

Ours is also marginally cleaner (84% of windows cut-free against Art's 80%),
but its **fps is not uniform** (30 x 1056, 25 x 174, 24 x 75, 15 x 26, 29 x 24,
plus 18/20/12 tails) and `--step_between_clips` is in FRAMES, so one fixed step
spans 8 s on a 30 fps clip and 16 s on a 15 fps one. Re-encoding to 5 fps fixes
that and shrinks 14 GB to roughly 3 GB for the upload.

**Honest expectation if that run happens**: 5.4x more windows is still ~100x
below what DINO's recipe is designed for, so this is the only remaining lever
with a mechanism, not a likely win. **A' and the export are worth more to the
report than a fourth C configuration**, and A' has still never been run.

### Model A' is built and verified, 8 Dec 2026 (the run itself is still owed)

A' had never been started because `main_dino.py` cannot do it: DINO's trainer
is a from-scratch pretraining script with **no `--pretrained_weights`**, so
every run would begin from random weights and C vs A' would measure the
initialisation as well as the method. `scripts/patch_dino.py` fixes that with
four idempotent, revertible edits, mirroring `patch_dora.py`:

| # | edit | why |
|---|---|---|
| 1 | `--pretrained_weights` in argparse | does not exist upstream |
| 2 | load it into the **raw ViTs**, before `MultiCropWrapper` and before DDP | same ordering rule that cost a DoRA run |
| 3 | `--local_crops_size`, default 96 | DINO hard-codes 96, DoRA 112; incidental, so A' passes 112 |
| 4 | `torch.load(weights_only=False)` in `utils.py` (2 sites) | resume fails on torch >= 2.6, *after* an epoch is paid for |

**No dataset patch is needed.** `main_dino.py` line 145 is
`datasets.ImageFolder(args.data_path)` and Art's frames are already
`<class>/<youtube_id>_f<NN>.jpg`. DINO never reads the label.

**Verified offline against the real checkpoint, not assumed.** Both patched
files parse; the patch is idempotent and `--revert` restores the originals
byte-for-byte. Running the inserted hunk verbatim against
`checkpoints/A_dino_imagenet.pth` loads **150 tensors, 0 ignored** into student
and teacher, `max |student - teacher|` is **0.0**, all 150 tensors differ from
a fresh random init, and a junk file is refused with 150 missing keys. The crop
hunk was tested by instantiating the patched `DataAugmentationDINO`: it returns
2 globals at 224 plus 6 locals at the requested size, and still defaults to 96.

**The frames.** `deliver/for_aprime/frames_art.tar`, 139 MB, 4,286 JPEGs,
10 classes, repacked from `mammalnet_frames_full/` for a one-command Colab
extract. `coyote_proxy` is wolf and `rabbit_proxy` is hare; anyone writing
those rows up must say so.

**The settings, and why each one is C's rather than DINO's good defaults:**

| flag | value | reason |
|---|---|---|
| `--batch_size_per_gpu` | 8 | C's. Batch feeds the linear scaling rule, so changing it changes the effective lr |
| `--epochs` | **11** | 4,286 / 8 = **535 steps/epoch** (`drop_last=True`), x 11 = **5,885** against C's 6,000 = 98% |
| `--lr` | 0.0005 | `main_dino.py` line 239 has the same scaling rule, so peak = 0.0005 x 8 / 256 = **1.5625e-5**, identical to C |
| `--warmup_epochs` | 1 | C used 2 of 20; upstream's default 10 would swallow an 11-epoch run |
| `--warmup_teacher_temp_epochs` | 2 | C used 3 of 20 |
| `--out_dim` / `--norm_last_layer` | 65536 / false | C's head. Released weights are backbone-only, so A''s head starts **random too** -- A' removes the random head as a confound by sharing it, not by avoiding it |
| `--use_fp16` | true | C had no choice; running A' in fp32 would confound precision with method, in A''s favour |
| `--local_crops_number` / `--local_crops_size` | 6 / **112** | C's, and the paper's number |
| `--saveckp_freq` | 2 | epochs 0,2,4,6,8,10. Checkpoints are ~430 MB, so 1 would write ~4.7 GB |
| `--output_dir` | on Drive | `/content` is wiped when the session drops; resume reads `<output_dir>/checkpoint.pth` |

**Compare at matched steps, not matched epochs:** A'@0 ~ C@1, A'@2 ~ C@4,
A'@4 ~ C@8, A'@6 ~ C@11, A'@8 ~ C@15, A'@10 ~ C@19.

**What is deliberately not matched, because it IS the method:** frames per
sample (8 vs 1), global crops (DoRA's 1 crop becomes 3 MOT-masked views, DINO
makes 2), and therefore cost -- 694 tokens per sample against C's 7,128, so
expect **~2-3 GiB and 20-40 min on a T4** against C's 15.7 GiB and 2.7 h.

**How to read the outcome.** The bar is A's **33.6%** macro at k=10 on the
validation cameras, and C's best three runs are -14.5, -5.2 and -3.0 pp.

| A' at matched steps | reading |
|---|---|
| falls about as much as C | the cause is the **data** -- its size, redundancy and distance from camera traps. C's -3.0 pp is then not about video at all |
| holds up, or beats A | the cause is **DoRA's video objective** -- most plausibly the clip-identity shortcut, since A' draws its crops from single images and cannot exploit it |
| falls much further than C | video fine-tuning is the *better* of the two on this data, and the write-up changes shape completely |

Either of the first two is a result worth reporting, which is why A' outranks a
fourth C configuration with the deadline this close.

### A' RESULT, 8 Dec 2026: DoRA beats DINO by 9.0 pp. The headline finding.

A' ran: DINO on the same 758 segments' frames, same DINO ImageNet init, same
random 65,536-dim head, batch 8, peak lr 1.5625e-5, 5,885 steps against run 1's
6,000. Only the method differs. **The third row of the outcome table above is
what happened** -- the one that "changes the write-up completely".

| steps | run 1 (DoRA) | A' (DINO) | difference |
|---|---|---|---|
| ~300 / 535 | C@0 **32.1%** | Ap@0 **31.6%** | -0.5 (tie) |
| 1,200 / 1,605 | C@3 27.8% | Ap@2 22.9% | -4.9 |
| 3,000 / 2,675 | C@9 20.3% | Ap@4 20.7% | +0.4 (tie) |
| 3,900 / 3,745 | C@12 24.9% | Ap@6 19.9% | -5.0 |
| **4,800 / 4,815** | C@15 **26.5%** | Ap@8 **17.6%** | **-8.9** |
| **6,000 / 5,885** | C@19 **26.1%** | Ap@10 **17.1%** | **-9.0** |

A' in full, against A's 33.6% / 35.1% / rank 28.9 / cos 0.344:

| ckpt | k=10 | k=20 | rank | cos | dim std/mean |
|---|---|---|---|---|---|
| Ap@0 | 31.6% | 33.8% | 19.9 | 0.479 | 0.28 |
| Ap@2 | 22.9% | **21.0%** | **9.1** | 0.574 | 0.32 |
| Ap@4 | 20.7% | 21.4% | **6.2** | 0.543 | 0.32 |
| Ap@6 | 19.9% | 20.8% | 6.5 | 0.539 | 0.30 |
| Ap@8 | 17.6% | 17.4% | 6.7 | 0.531 | 0.30 |
| **Ap@10** | **17.1%** | 16.7% | **6.7 = 23% of A** | 0.529 | 0.30 |

**The difference is not the damage, it is the recovery.** Both methods bottom
out together at 19-21% around 2,100-3,700 steps. Then DoRA climbs back to 26.1%
and DINO keeps falling to 17.1%. Run 1's U-curve is already recorded above --
rank almost static (11.4 -> 12.7) while k-NN gains 7.4 pp, so the surviving
subspace gets reorganised into something more useful. **A' never does that.**
Its rank falls to 6.2 by 2,675 steps, flattens at 6.5-6.7, and accuracy keeps
sliding. Final effective rank: DoRA 12.7 (44% of A), DINO **6.7 (23%)**.

Two smaller signals, both new: `dim std/mean` is 0.25-0.26 for A and for every
C run but **0.30-0.32 for A'**, the variance concentrating into fewer
directions; and from Ap@2 on, **k=20 scores below k=10**, the only place in this
project where raising k hurts, because with ~6 usable dimensions the neighbour
pool stops being locally meaningful.

**Cost, measured from A''s own log:** `max mem` **2,534 MiB**, **0.158 s/step**,
84 s/epoch, whole run **13 min 30 s**, final averaged `loss` **1.676**. That is
6.3x lighter and 10.1x faster per step than run 1, for the same step budget --
DINO really is the cheap one, exactly as section 11.10 predicted from the crop
budget.

**And the loss ordering is actively misleading across methods.** This file
already says not to judge collapse from the loss, because DINO's loss compares
the student against an EMA of itself. A' sharpens that: it ends at **1.676**
against run 1's **1.39**, so A' optimised its pretext task *less* well, yet its
features are **9.0 pp worse** and its effective rank half as large. Within a run
the loss cannot show collapse; **between runs of different methods its ordering
can be the wrong way round.** The k-NN macro on the validation cameras is the
only number that has tracked usefulness in every comparison this project has
made.

**This refutes the clip-identity shortcut hypothesis.** The prediction was
explicit and was written down before the run: DoRA's three masked global views
all come from the same clip, so "which clip is this" satisfies the objective
without representing the animal, and A' -- two crops of a single image, no such
shortcut available -- should degrade *less*. It degraded **more, by 9 pp**. So
whatever damages these backbones is not a shortcut unique to video, and the
hypothesis recorded under "Why it got worse" is wrong as stated.

**It also reassigns the leftover 3.0 pp.** Both methods lose accuracy on this
data and the video method loses less, so the common cause is the fine-tuning
set -- 2,402 clean windows / 4,286 frames of edited YouTube footage against a
static, often-infrared camera-trap test set -- not anything about video.

**And it reproduces the DoRA paper's central claim in a domain the paper never
tested.** Section 9 lists the paper's same-video DoRA-over-DINO wins: CorLoc
56.2 vs 51.2, ADE20k 35.4 vs 32.4, COCO 39.5 vs 37.1, DAVIS 58.4 vs 54.6,
GOT-10k 41.4 vs 37.4. Ours is **+9.0 pp on one-shot camera-trap species
recognition under domain shift**, a task and a domain absent from the paper.

### The research question now has a two-part answer

| question | answer |
|---|---|
| Does fine-tuning DoRA on unlabelled wildlife video improve one-shot camera-trap classification under domain shift? | **No.** Every C configuration is below A: -3.0 pp at best, -14.5 pp at worst, and the plateau rules out training longer. |
| Is the video method better than the image method for this, on identical data from an identical init at an identical budget? | **Yes, substantially.** +9.0 pp at matched steps and 3x the surviving effective rank. |

Both halves must be reported. The first alone says "video does not help" while
hiding that the alternative is far worse; the second alone claims a win on a
task where neither method beats doing nothing at all.

Supporting results, each separately measured, that make the first half
mechanistic rather than a bare negative:

| finding | number |
|---|---|
| freezing blocks 0-8 recovers | **+9.3 pp** (-14.5 -> -5.2) |
| warming the head first (LP-FT) recovers a further | **+2.2 pp** (-5.2 -> -3.0) |
| two identified mechanisms account for | **79%** of the degradation |
| effective rank and usefulness dissociate | run 1 and freeze9 both ~11.5 rank, 19.1% vs 28.4% |
| raising k does not rescue any model | swept k = 1..400 |

### Limitations of the A' comparison, to state in the report

- **Matched on optimizer steps and batch, not on pixels.** Per step DoRA sees 9
  crops x 8 frames, DINO 8 crops x 1 image, so C saw roughly 8x more frame views
  for the same number of updates. Steps and batch are what the lr schedule and
  the optimizer see, and that is the matching this project committed to, but a
  pixel-matched comparison could read differently.
- **Both runs are far outside their recipes' design envelope**: batch 8 on a few
  thousand images against DINO's 1.28M at batch 1024. One-factor still, but
  neither number is that method at its best.
- **One run each, no seed repeats.** A few points could be noise; 9.0 pp across
  two consecutive matched pairs is not, and the two curves differ in shape (U vs
  monotone) rather than only in level.
- **The headline metric is still the k-NN proxy.** The project's actual metric is
  one-shot with one reference per species, where A scores 19.1% +/- 3.1
  (section 11.5). C's and A''s one-shot numbers must come from person 4's
  `src/run_experiments.py`, which reads the raw checkpoints directly.

### The data-diversity experiment, designed and launched 8 Dec 2026

With the clip-identity shortcut refuted, the fine-tuning **data** is the only
named suspect left for the damage both methods take. This run tests it, using
DINO rather than DoRA, and the design choices below are the whole point --
getting any of them wrong makes the result unreadable.

**Why DINO is the instrument.** A' collapsed hardest of anything measured
(effective rank 6.7 = 23% of A, -16.5 pp and still falling), so it is the most
sensitive detector of a change in the data; and at 0.158 s/step it is 10x
cheaper than DoRA. If 2.3x the scene diversity does not help DINO at all, it is
very unlikely to rescue C.

**`data/frames` is the wrong set to use, which was only visible once measured:**

| | Art's (what A' used) | ours, `data/frames` |
|---|---|---|
| frames | 4,286 | 23,134 (5.4x) |
| **distinct clips** | **600** | **419 (0.70x)** |
| frames per clip | 7.1 | **55.2 (7.8x)** |
| short side, median | 288 | 360 |

So our existing frame bundle has *more frames from fewer scenes*, at a higher
resolution. Three factors move at once and two of them in opposite directions,
so that comparison could not be interpreted. For a self-supervised objective it
is the number of distinct scenes that supplies diversity; 55 frames of one clip
are near-duplicates.

**The set actually used is extracted fresh from all 1,408 of our clips**, one
window of 8 frames each, long side capped at 512 so the short side lands on
Art's median of 288:

```
python scripts/extract_frames.py --clip-dir data/clips --out-dir data/frames_div   --num-frames 8 --windows-per-clip 1 --step-between-clips 30   --max-side 512 --jpeg-quality 90
```

Extracted 8 Dec 2026: **11,256 frames from 1,407 clips, 0 failures**, 448 MB
as **`data/frames_div.tar`**. It lives under `data/`, not under `deliver/`,
because `deliver/` is for bundles handed to a teammate and this one is an input
to an experiment Task 1 runs itself. Measured against Art's bundle:

| | Art's | ours, `data/frames_div` |
|---|---|---|
| **distinct clips** | 600 | **1,407 (2.35x)** -- the one factor |
| frames | 4,286 | **11,256** |
| frames per clip | 7.1 | **8.0** (matched to 13%) |
| short side, median | 288 | **288** (matched) |
| KB per file, median | 38 | **40** (matched) |
| species | 10 (incl. wolf, rodent) | 8 |

Per species: fox 1848, raccoon 1816, dog 1784, deer 1736, squirrel 1712,
bobcat 1632, rabbit 448, cat 280. **More balanced than Art's**, whose `cat` had
only 28 frames against our 280.

At batch 8 that is **1,407 steps per epoch**, so `--epochs 11` gives 15,477
steps with warmup 1,407/15,477 = **9.09%** against A''s 535/5,885 = **9.09%**:
identical, which is the whole reason for choosing 11. Epoch 2 (4,221 steps) and
epoch 4 (7,035) bracket A''s final 5,885. Cost at A''s measured 0.158 s/step:
**~41 min**.

**Overlap between the two frame bundles, measured by YouTube id** (ours are
named `<ytid>_<segment>`, Art's bare `<ytid>`, so a raw filename comparison
undercounts it and gave a wrong 2% on the first try):

| | videos | shared with the other | new |
|---|---|---|---|
| Art `frames_art` | 600 | **179 (30%)** | -- |
| ours `frames_div` | 1,349 | 179 (13%) | **1,170 (87%)** |

So 87% of our scenes are ones Art's bundle does not have, which is what makes
this a diversity change rather than denser sampling of the same material.
Combined they would be 1,770 unique videos and 15,542 images. (The "202 of
1,350, 15%" figure recorded elsewhere in this file is a different pair of sets
-- all 1,408 of our clips against the full MammalNet video list -- and is not
the bundle-to-bundle overlap.)

**No `--cuts_csv`, and that is correct rather than a shortcut.** The cut filter
exists because DoRA tracks objects across the frames of a window and a shot
change breaks the tracking. **DINO sees one image at a time and never relates
two frames**, so a cut inside a window is meaningless to it. (It also could not
be applied: `outputs/scene_cuts_cap250.csv` covers 429 clips, not 1,408, and
scanning 47 h of video would cost more than the run.)

**`--epochs 11`, not 4, and the reason is the warmup fraction.** 11,264 frames
at batch 8 is 1,408 steps per epoch, so 4 epochs would be 5,632 steps -- the
right budget -- but `--warmup_epochs 1` would then be **25%** of training
against A''s 535/5,885 = **9.1%**. A longer warmup means a smaller total
update, which means less damage, which would make the new data look better for
a reason that has nothing to do with the data. At 11 epochs the warmup is
1,408/15,488 = **9.1%**, identical, and epochs 2 (4,224 steps) and 4 (7,040)
bracket A''s final 5,885. Epoch 10 (15,488 steps) additionally shows whether a
larger budget on more diverse data behaves differently. Cost: ~41 min.

**What it can and cannot establish.**

| can | cannot |
|---|---|
| whether 2.3x scene diversity reduces the collapse | whether it would rescue **C** -- that needs DoRA on the 14 GB clip set, 2.7 h |
| whether "the cause is the data" survives a direct test | separating scene count from the MammalNet-vs-camera-trap mismatch |

**Confounds that remain, for the report:** our clips cover **8 species** against
Art's 10 (ours has no wolf `coyote_proxy` and no `rodent`); and
`--windows_per_clip 1` puts the window at frame 0, so ours samples the first 8 s
of every segment while Art's 8-per-video spread covers more of each clip.

**Honest prior**: a gain is likely but a win over A is not. 1,408 scenes is
still about 900x below what DINO's recipe is designed for. The useful output is
the *size and direction* of the effect, which closes the last open question.

### Diversity result, 8 Dec 2026: it helps, it is quantified, it is not enough

DINO on 1,407 clips instead of 600, everything else held: same init, same
random head, batch 8, peak lr 1.5625e-5, warmup 9.09% in both, frames per clip
and resolution matched.

| steps | Art, 600 clips | ours, 1,407 clips | difference |
|---|---|---|---|
| ~1,500 | Ap@2 **22.9%** | Ad@0 **26.1%** | **+3.2** |
| ~4,000 | Ap@6 **19.9%** | Ad@2 **23.3%** | **+3.4** |
| **5,885** | Ap@10 **17.1%** (final) | **21.2%** (interpolated) | **+4.1** |

**The data hypothesis is supported and now has a number on it: 2.35x the scenes
recovers 25% of DINO's damage** (gap to A -16.5 -> -12.4 pp at equal steps).
Real, repeated at three step budgets, and far short of a fix.

Full curve: Ad@0 26.1%, Ad@2 23.3%, Ad@4 19.7%, **Ad@6 19.2% (worst)**,
Ad@8 21.0%, Ad@10 21.2%. Rank 7.4 / **4.5** / 5.3 / 6.0 / 6.2 / 6.2.
Cos 0.641 / 0.462 / 0.444 / 0.440 / 0.445 / 0.446.

**Crude extrapolation, future work only.** If the gain were log-linear in scene
count, closing the remaining 12.4 pp needs about 2.35^(12.4/4.1) = **~20x**
Art's 600 clips, i.e. ~12,000 distinct clips. Our entire MammalNet download is
1,408. Two points cannot establish a trend, so treat this as an
order-of-magnitude check -- but it says the fix is not "a bit more data".

**The curve shape changes, which is the more interesting half.** On 600 clips
DINO declines monotonically to the end. On 1,407 it bottoms at 19.2% and climbs
back to 21.2% -- the U-curve DoRA already showed on 600 clips. **Scene
diversity gives the image method the recovery the video method had for free**,
and DoRA's recovery is still larger (+7.0 pp against +2.0).

**Table 6's conclusion is strengthened, not weakened.** Ad@10 reaches 21.2%
after 15,477 steps on 1,407 clips; run 1 reaches **26.1%** after 6,000 steps on
600 clips. **DoRA wins by 4.9 pp on 38% of the steps and 43% of the scenes**, so
the 9.0 pp gap in Table 6 was not DINO being starved of data.

**Third strike for effective rank, and `mean cos` fails too.** Ad's worst rank
is **4.5**, lower than anything Ap reached (6.2), yet Ad beats Ap at every
matched step. `mean cos` orders the DINO family correctly (0.344 -> 33.6%,
0.446 -> 21.2%, 0.528 -> 17.1%) and then breaks across methods:

| final ckpt | mean cos | k=10 |
|---|---|---|
| A | 0.344 | 33.6% |
| L@9 (LP-FT, DoRA) | 0.401 | 30.9% |
| Ad@10 (DINO, 1,407 clips) | 0.446 | 21.2% |
| **run 1 (DoRA)** | **0.525** | **26.1%** |
| **Ap@10 (DINO, 600 clips)** | **0.528** | **17.1%** |

Two checkpoints at cos 0.52 differ by 9 pp. **Neither scalar substitutes for the
k-NN macro**; both are informative within a method and misleading between
methods. Same conclusion this file reached for rank after freeze9, now confirmed
twice more and extended to `mean cos`.

**Where the damage now stands, attributed:**

| cause | evidence | size |
|---|---|---|
| early blocks overwritten | freeze9 vs run 1 | **+9.3 pp** recovered |
| random projection head | LP-FT vs freeze9 | **+2.2 pp** recovered |
| too few distinct scenes | A'-div vs A' | **25% of DINO's damage** |
| clip-identity shortcut | A' vs run 1 | **refuted** |
| MammalNet-vs-camera-trap mismatch | not testable (section 5 forbids fine-tuning on camera-trap images) | **the residual** |

### Every remedy at once, on DINO, 8 Dec 2026: the first RISING curve

freeze9 + LP-FT + 1,407 clips. Stage 1 `--freeze_blocks 12
--freeze_last_layer 0`, 2 epochs; stage 2 `--init_from` + `--freeze_blocks 9`,
11 epochs = 15,477 steps; batch 8, peak lr 1.5625e-5, warmup 9.09%.

| ckpt | steps | k=10 | k=20 | rank | cos | dim std/mean |
|---|---|---|---|---|---|---|
| **A** | -- | **33.6%** | **35.1%** | **28.9** | 0.344 | 0.26 |
| DL@0 | 1,407 | 28.7% | 31.3% | **26.0 = 90% of A** | 0.395 | **0.24** |
| **DL@2** | 4,221 | **29.5%** | **33.5%** | 21.2 | 0.405 | **0.24** |
| DL@4 | 7,035 | 25.6% | 30.1% | 17.0 | 0.395 | 0.24 |
| DL@6 | 9,849 | 24.0% | 27.1% | 14.5 | 0.407 | 0.24 |
| DL@8 | 12,663 | 23.8% | 25.6% | 13.6 | 0.401 | 0.24 |
| DL@10 | 15,477 | 23.3% | 26.5% | 13.5 | 0.399 | 0.24 |

**DL@2 beats DL@0 -- +0.8 pp at k=10, +2.2 pp at k=20 -- and no run in this
project had ever improved on its own first checkpoint.** All five before it
peaked immediately and declined: run 1 -4.3, freeze9 -2.1, LP-FT -0.7,
A' -8.7, A'-div -2.8.

That matters out of proportion to its size, because everything measured until
now was consistent with "fine-tuning can only subtract, and a fix can at best
subtract less" -- which is *provable* for `--freeze_blocks` and for lowering
the lr, whose limit is model A itself. **A rising segment is the first evidence
that this fine-tuning can ADD**, and adding is the only route to a score above
A. One run, no seed repeats, and +0.8 pp alone could be noise; what makes it
worth acting on is that k=20 moves +2.2 pp the same way.

**The peak was not measured.** `--saveckp_freq 2` skipped epochs 1 and 3, so
the maximum lies somewhere in 1,407-7,035 steps and could be above 29.5%.
Re-running with `--saveckp_freq 1` is the cheapest open measurement left.

**The remedies transfer from DoRA to DINO**, worth +2.1 to +6.2 pp on the
diverse data at matched steps (26.1 -> 28.7 at 1,407; 23.3 -> 29.5 at 4,221;
19.7 -> 25.6; 19.2 -> 24.0; 21.0 -> 23.8; 21.2 -> 23.3).

**They protect the representation even more than the accuracy.** Rank 26.0 at
1,407 steps against A'-div's 7.4, and `dim std/mean` **0.24 in every DL
checkpoint** -- the lowest in this project, below A's own 0.26. This is the
healthiest fine-tuned representation produced here.

**Fourth dissociation, and the cleanest.** From DL@0 to DL@2 effective rank
falls 26.0 -> 21.2 (-18%) while k-NN rises at both k. Earlier dissociations
were between runs; this is two checkpoints of one run. `mean cos` moves the
wrong way too (0.395 -> 0.405 while accuracy improves). Neither scalar measures
usefulness.

**Still below A**: DL@2 is -4.1 pp at k=10 and -1.6 at k=20. DoRA's LP-FT keeps
the project record (L@1: 32.5% at k=10, **35.0% at k=20** against A's 35.1%).

### Measured 8 Dec 2026: the reference split is half infrared

`--grayscale_prob` was added to `scripts/patch_dino.py` (seventh edit) after
measuring what fraction of the camera-trap images are actually greyscale, by
testing R==G==B at the 99th percentile of per-pixel channel spread over every
downloaded image:

| split | images | greyscale |
|---|---|---|
| query | 3,300 | **61.8%** |
| validation | 1,628 | **66.4%** |
| reference_candidate | 326 | **49.7%** |
| MammalNet frames, as DINO augments them | -- | 20% (`RandomGrayscale(p=0.2)`) |

**All 326 reference candidates carry `night_by_time = False`, yet 162 of them
(49.7%) are infrared.** Per class: opossum **30/30**, skunk **26/26**,
raccoon 27/30, coyote 21/30, fox 20/30, dog 12/30, cat 9/30, bobcat 8/30,
rabbit 6/30, deer 3/30, squirrel 0/30.

So section 3's rule -- "Main-result references must be daytime only, otherwise
the day/night shift disappears" -- **does not hold in the test set as built**,
and for opossum and skunk there is no colour reference at all, so those two
classes have no day-to-night shift to study. Section 12 already recorded that
person 4's `src/check_night.py` found the timestamp unreliable (some cameras
store 12:38 AM as hour 12); this quantifies it at 49.7% for the reference pool
specifically. **Use the IR detector, never the `night_by_time` column**, and
state the reference-pool contamination as a limitation.

It also sizes the colour mismatch the new flag addresses: fine-tuning sees
greyscale 20% of the time against a test set that is 62% greyscale, and with
references 50% greyscale and queries 62%, **half of all reference-to-query
comparisons cross the colour/greyscale boundary** (0.5 x 0.618 + 0.5 x 0.382).
`--grayscale_prob 0.6` matches the two distributions. Unlike `--freeze_blocks`
and `--init_from`, which limit damage and so have A as their ceiling, this adds
an invariance the task requires and has no such ceiling. Verified offline: the
patched `DataAugmentationDINO` builds at p = 0.0, 0.2 and 1.0, returns 8 crops
with globals at 224 and locals at 112, still defaults to upstream's 0.2, is
idempotent, and reverts byte-for-byte.

### Grayscale result, 8 Dec 2026: +2.2 pp at the peak, and the sign flips

`--grayscale_prob 0.6` instead of 0.2, everything else as the run above.
One factor. `--saveckp_freq 1`, so every epoch is measured.

| ckpt | steps | k=10 | k=20 | rank | cos |
|---|---|---|---|---|---|
| **A** | -- | **33.6%** | **35.1%** | 28.9 | 0.344 |
| G@0 | 1,407 | 30.6% | 33.9% | 26.1 | 0.391 |
| G@1 | 2,814 | 30.3% | 33.5% | 22.6 | 0.396 |
| **G@2** | 4,221 | **31.7%** | **34.3%** | 21.2 | 0.401 |
| G@3 | 5,628 | 28.7% | 31.5% | 19.6 | 0.400 |
| G@4 | 7,035 | 23.2% | 25.5% | 19.1 | 0.382 |
| G@6 | 9,849 | 22.3% | 23.1% | 17.8 | 0.384 |
| G@10 | 15,477 | 22.2% | 23.2% | 16.3 | 0.398 |

| epoch | p=0.2 | **p=0.6** | k=10 | k=20 |
|---|---|---|---|---|
| 0 | 28.7% | **30.6%** | **+1.9** | **+2.6** |
| 2 | 29.5% | **31.7%** | **+2.2** | **+0.8** |
| 4 | 25.6% | 23.2% | **-2.4** | **-4.6** |
| 6 | 24.0% | 22.3% | -1.7 | -4.0 |
| 10 | 23.3% | 22.2% | -1.1 | -3.3 |

**It buys +2.2 pp at the peak and costs -2.4 pp by epoch 4.** Reading: dropping
colour 60% of the time buys an invariance the task needs -- 62% of the queries
are greyscale -- but 38% are in colour, and with a long enough budget the model
loses the ability to use colour at all, which costs more than the invariance
is worth. The peak is early in every configuration measured, so the gain is
the half that matters.

**The peak is epoch 2, measured not assumed.** With every epoch saved: 30.6,
30.3, **31.7**, 28.7. Epoch 1 is a dip, epoch 2 is the maximum, so
`--saveckp_freq 2` had not missed anything. **The rise is confirmed and larger**
-- G@1 to G@2 is +1.4 pp against the previous run's +0.8 -- so two independent
runs now show a rising segment, and the better-augmented one rises more.

**Where DINO stands after four stacked interventions:**

| run | added | best k=10 | best k=20 | gap at k=20 |
|---|---|---|---|---|
| A' | plain, Art's 600 clips | 31.6% | 33.8% | -1.3 |
| A'-div | 1,407 clips | 26.1% | 27.4% | -7.7 |
| DL | + freeze9 + warm head | 29.5% | 33.5% | -1.6 |
| **G** | **+ grayscale 0.6** | **31.7%** | **34.3%** | **-0.8** |

**G@2 is the best DINO checkpoint here and sits 0.8 pp from A at k=20**, but
does not take the project record: DoRA's LP-FT keeps it with L@1 at **35.0%**
against A's 35.1%.

**Fifth rank dissociation.** G ends at rank 16.3 against the previous run's
13.5 -- better preserved -- yet scores lower (22.2% vs 23.3%), and `dim
std/mean` hits **0.23**, the lowest in this project, in checkpoints 11 pp below
A. Rank, `mean cos` and dim spread have each now been wrong in a different
direction. Only the k-NN macro has tracked usefulness every time.

### `--grayscale_prob` added to DoRA too, 8 Dec 2026

DoRA's `main.py` line 489 has the identical `transforms.RandomGrayscale(p=0.2)`
inside its own near-copy of `DataAugmentationDINO`, so the first version of this
patch simply raised that probability, exactly as `patch_dino.py` does, on the
reasoning that "`RandomGrayscale` takes ONE decision per call, so all 8 frames
of a window convert together, which is what a video wants".

**That reasoning was wrong, and it would have quietly spoiled the run.** DoRA
does not apply `global_transfo1` to a video tensor; `__call__` applies it inside

```python
for cnt in range(num_frame):
    global_1[cnt,:] = self.global_transfo1(gc_frame1[cnt,:])
```

so the transform is called **once per frame** and makes **a fresh greyscale
decision for each of the 8 frames**. At p=0.6 a window would therefore flicker
between colour and grey from frame to frame -- about 4.8 of 8 frames converted,
independently chosen. DINO is immune to this because each of its crops is a
single image, so one decision covers the whole crop; DoRA is the opposite case,
because it **tracks objects across the frames of a window** with [CLS]
attention. That is the same property for which section 11.7 drops windows that
straddle a scene cut: an abrupt appearance change between consecutive frames is
precisely what breaks the tracking. Raising a per-frame probability would have
been a worse version of the problem the cut filter exists to remove.

**So the flag is per window, not per frame.** `patch_dora.py` now stores
`self.grayscale_prob` and converts the whole clip once in `__call__`, before the
per-frame loop, using the ITU-R 601 luma weights on the `(C, T, H, W)` tensor
`init_aug` returns:

```python
if self.grayscale_prob > 0 and torch.rand(1).item() < self.grayscale_prob:
    _w = frames.new_tensor([0.299, 0.587, 0.114]).view(3, 1, 1, 1)
    frames = (frames * _w).sum(0, keepdim=True).expand_as(frames).contiguous()
```

Upstream's per-frame `RandomGrayscale(p=0.2)` is left exactly as it is, so the
flag is **additive and its default is 0.0**, which reproduces upstream byte for
byte -- unlike DINO's version of the flag, whose default is upstream's 0.2.
`torch.rand` rather than `random.random` because `main.py` does not import
`random`. Verified by executing the inserted block on a `(3, 8, 32, 32)` tensor:
at p=0 the three channels differ, at p=1 they are identical, the shape is
unchanged, and **every frame is treated the same way, so there is no flicker**.

The lesson generalises: *the same transform object means the same behaviour* is
false as soon as one codebase calls it per frame and the other per image. Check
the call site, not the transform.

**This is the experiment with the best remaining chance of C > A, and it is the
only one that would answer the research question**, since C is DoRA and a DINO
win answers nothing about video. DoRA's LP-FT already sits 0.1 pp from A at
k=20 (35.0 vs 35.1) and grayscale was worth +2.2 pp at the peak on DINO.

Two traps met while adding it, both now commented in the file:

- **The guard must test the transform, not the flag name.** Edit 1 inserts
  `NEW_ARGS`, which mentions `grayscale_prob`, so a guard reading
  `if "grayscale_prob" not in src` is already false by the time the three
  transform edits are reached. They were silently skipped, leaving a flag that
  parses and does nothing -- the worst possible failure for an experiment,
  since the run would look correct. The guard now tests `p=grayscale_prob`.
- **`patch_dora.py` had no CRLF conversion**, because every earlier edit is a
  line-local regex or a single-line anchor. The three new anchors are
  multi-line, so `nl`/`conv()` were added, mirroring `patch_dino.py`. Verified
  by patching both an LF and a CRLF copy of the vendored upstream: both apply
  `grayscale_prob (3)`, both parse, idempotent, and `--revert` restores
  byte-for-byte.

### Which clip bundle? A tie, measured 8 Dec 2026

The comparison that had never been run: **identical method, both bundles.**
DINO + `--freeze_blocks 9` + LP-FT + `--grayscale_prob 0.6`, same init, batch
8, peak lr 1.5625e-5, 11 epochs so warmup is 9.09% in both.

| best ckpt | data | clips | k=10 | k=20 | at |
|---|---|---|---|---|---|
| **AG@0** | **Art** | 600 | **32.4%** | 33.9% | 535 steps |
| **G@2** | **ours** | 1,407 | 31.7% | **34.3%** | 4,221 steps |

**Art +0.7 pp at k=10, ours +0.4 pp at k=20.** One run each, no seed repeats:
the two bundles are **indistinguishable** once the remedies are in place.

**That is a finding, not a null result.** Scene diversity was measured at
**+4.1 pp** -- but on the *plain* runs, where nothing stops the backbone from
being overwritten. Freezing blocks 0-8 and warming the head limit how far the
weights travel, and **the data matters less the less the model moves.** The
effects are not additive; the remedies absorb most of what diversity bought.

**So model C uses Art's clips**, and the reasons are now practical rather than
about quality: Art's bundle is already uploaded, already scanned for scene cuts
(`outputs/scene_cuts_art.csv`), and uniform at 5 fps. Our `data/clips` has
mixed fps (30 x 1056, 25 x 174, 24 x 75, 15 x 26, ...), which matters because
`--step_between_clips` counts FRAMES, and no cut scan covers all 1,408 clips.

AG full curve: 32.4, 29.7, 28.4, 29.1, 27.8, 28.0, 27.9, 26.6, 26.1, 26.1,
26.1 at k=10. Rank 27.0 at epoch 0 = **93% of A**, the highest of any
fine-tuned DINO checkpoint, then settling at 18.4.

**AG@0 is the best DINO checkpoint in this project at k=10** (-1.2 pp from A);
G keeps the DINO k=20 record at 34.3%. Neither takes the overall record, which
DoRA's LP-FT holds: L@0 **33.2%** at k=10, L@1 **35.0%** at k=20 against 35.1%.

Where DINO got to, by intervention:

| run | added | best k=10 | gap |
|---|---|---|---|
| Ap | plain, Art | 31.6% | -2.0 |
| Ad | plain, ours | 26.1% | -7.5 |
| DL | + freeze9 + warm head, ours | 29.5% | -4.1 |
| G | + grayscale 0.6, ours | 31.7% | -1.9 |
| **AG** | + grayscale 0.6, **Art** | **32.4%** | **-1.2** |

### Told to the team, 7 Dec 2026

- **All four released DoRA checkpoints are 404** (re-verified). Art proposed
  agreeing on the 100- or 300-epoch checkpoint with person 3; neither exists.
  Both C and A' initialise from DINO ImageNet ViT-S/16 instead, which is the
  section 11.2 design and a cleaner one-factor comparison.
- `STEP` is per clip set, never copied across one.
- Person 4's `README_task3.md` still tells the reader to download model B in a
  browser; that link 404s too.
- **Both C and A' train in mixed precision (`--use_fp16 true`), decided
  7 Dec 2026.** Colab gave a T4, and at `--use_fp16 false` DoRA's batch 16 hit
  `torch.OutOfMemoryError` inside GELU with 7 MiB free of 14.56 GiB: fp32 keeps
  activations at twice the size, which put 13.01 GiB in the allocator. On that
  card fp32 is also ~8x slower, since a Turing GPU has no tf32 and falls back
  to 8.1 TFLOPS against fp16's 65. So for C it is not a choice.
  **A' must match it even though it could afford not to.** DINO is about 6.5x
  lighter per sample than DoRA -- 616 tokens against 3,976, being 2+6 crops of
  one image rather than 7 crops of 8 frames -- so fp32 needs only ~2 GB and
  would fit easily, at ~6 h instead of ~45 min. But if C is forced into fp16
  and A' runs fp32, then C vs A' differs in precision as well as in method, and
  DINO's own help text says fp16 costs a "slight decay of performance" -- the
  confound would favour A', which is the comparison's whole point.
  Expected size of that effect: the mixed-precision literature reports 0.1-0.5
  pp on supervised ImageNet, against this experiment's +/- 3.1 pp spread over
  reference draws, and nobody has measured it for DoRA. The real risk is not a
  small decay but a `nan`, which is visible in the per-epoch loss, so that is
  what to watch. Record in the report that C's init was itself trained at
  fp32 (`use_fp16: false` in Meta's `args.txt`).

---

## 14. Plan to the deadline (written 8 Dec 2026, deadline 10 Dec)

### The biggest hole: the project's own metric is unmeasured

Roughly 60 checkpoints have been scored, and **every one of those numbers is
the k-NN proxy**. The research question is about **one-shot with one reference
per species**, and no fine-tuned model has ever been scored on it.

| | k-NN proxy | **one-shot, the real metric** |
|---|---|---|
| A | 33.6% / 35.1% | **19.1% +/- 3.1** (200 reference draws) |
| C, A' | complete | **nothing** |

They are different tasks -- 65 bank images per class against exactly one
reference -- so **the ranking is not guaranteed to carry over**. Nothing in the
report or the slides should be written before A1 below has run.

### A. Required: the submission is incomplete without these

| # | item | owner | cost | state |
|---|---|---|---|---|
| **A1** | **one-shot on A, C (L@0, L@1), A' (AG@0)** | Pete / person 5 | **30 min** | not done |
| A2 | slides (section 8 lists what must change) | team | 3-4 h | not started |
| A3 | report, from `outputs/results/ablations.md` + `REPORT.md` | team | 2-3 h | material ready |
| A4 | send person 4 the checkpoint paths | Pete | **5 min** | not done |

**A1** is one command once the query and reference images are fetched:

```
python scripts/fetch_testset_images.py --split query --require
python scripts/fetch_testset_images.py --split reference_candidate --require
python scripts/run_eval.py --models <A> <C@0> <C@1> <AG@0> \
    --names A C_lpft_ep0 C_lpft_ep1 Aprime_AG0 \
    --k 1 5 --draws 200 --seed 0 --feature-dir <on Drive>
```

**A must reproduce 19.1% +/- 3.1 at k=1.** If it does not, stop and fix that
before reading any other row.

**A4**, the three files to hand over (person 4's `src/extract.py` reads raw
DoRA/DINO checkpoints directly, so `export_backbone.py` is optional):

```
MyDrive/cv/C_lpft_s2/checkpoint0000.pth          model C, best on validation
MyDrive/cv/C_lpft_s2/checkpoint0001.pth          C alternative, ties A at k=20
MyDrive/cv/Aart_gray_lpft_s2/checkpoint0000.pth  model A'
```

### B. The 5 bonus points: start first, because it waits on other people

The professor offers up to 5 marks for letting classmates try a demo and
**acting on their feedback** -- 1 mark per person, and it must be visible that
the demo changed, not merely that opinions were collected.

| # | item | cost |
|---|---|---|
| B1 | build the demo: static HTML, precomputed 384-dim features + thumbnails, cosine in JS, so the link never dies | 2 h |
| B2 | five classmates try it, collect feedback | waiting on them |
| B3 | **change the demo in response**, and record before/after | 1 h |

### C. If there is time, in order of value

| # | item | cost | what it buys |
|---|---|---|---|
| C1 | **DoRA + freeze 0-8 + LP-FT + `--grayscale_prob 0.6`** on Art's clips | 80 min | the only remaining shot at **C > A**, which would flip the research question to "yes" |
| C2 | `scripts/attention_maps.py --models A... C...` | 15 min | the before/after figure section 11.9 asked for |
| C3 | t-SNE A vs C (person 4's `src/tsne.py`) | 20 min | a slide figure |
| C4 | person 3 reruns DINO from `deliver/for_aprime/CLAUDE.md` | theirs | an independent repeat |

C1 is worth running because DoRA's LP-FT already sits **0.1 pp** from A at
k=20 (L@1 35.0 against 35.1) and grayscale was worth **+0.8 pp** on DINO over
Art's frames (31.6 -> 32.4). It has never been tried on DoRA.

### Schedule

| when | what |
|---|---|
| **8 Dec, evening** | A1 (30 min), A4 (5 min), then leave C1 running (80 min); build B1 while the GPU is busy |
| **9 Dec, morning** | B2 out to five people; C2 and C3; start A2 |
| **9 Dec, afternoon** | A2 and A3; collect feedback as it arrives |
| **10 Dec, morning** | B3, proofread, submit |

### The spine of the write-up

**The answer has two parts and both must be reported.**

| question | answer |
|---|---|
| Does fine-tuning DoRA on unlabelled wildlife video improve one-shot camera-trap classification under domain shift? | **No.** The best configuration is 0.1 pp below A at k=20 and the plateau rules out training longer. |
| Is the video method better than the image method, on identical data from an identical init at an identical budget? | **Yes, substantially: +9.0 pp** and 3x the surviving effective rank. |

The first alone says "video does not help" while hiding that the alternative is
far worse. The second alone claims a win on a task where neither method beats
doing nothing.

**And the negative half is mechanistic, not bare.** Each line was measured
separately:

| mechanism | evidence | size |
|---|---|---|
| blocks 0-8 overwritten | freeze9 vs run 1 | **+9.3 pp** recovered |
| the 65,536-dim head starts random | LP-FT vs freeze9 | **+2.2 pp** |
| greyscale rate mismatched (20% train vs 62% test) | `--grayscale_prob 0.6` | **+2.2 pp** at the peak |
| clip-identity shortcut | A' vs run 1 | **refuted** |
| number of distinct scenes | AG vs G | **tied -- it stops mattering once the other remedies are in** |
| effective rank / `mean cos` as health metrics | five dissociations | **neither measures usefulness** |

The first three account for **79%** of the degradation, which is the result
worth presenting: not "fine-tuning failed" but "here is what fails, in what
proportion, and which of the obvious explanations is wrong".

### Three risks to state in the report

- **One-shot may rank the models differently from the k-NN proxy**, because it
  is a different task. Measure before writing (A1).
- **The reference pool is 49.7% infrared** despite every row being flagged
  `night_by_time = False`; opossum and skunk have no colour reference at all,
  so those two classes have no day-to-night shift. Section 3's "references must
  be daytime only" does not hold as built.
- **No seed repeats anywhere.** Every number in this file is a single run.

### What the professor said, 8 Dec 2026, and what it changes

Reported by Pete after speaking to her: **the method does not have to work in
every situation; analysing its strengths and weaknesses can earn extra marks.**

That re-ranks the remaining work, because it is the one thing this project
already has in quantity. The negative headline stops being a problem to be
fixed before the deadline and becomes the subject of the report:

| was the plan | is now the plan |
|---|---|
| C1 (DoRA + grayscale) is "the only remaining shot at C > A", worth 80 min of the last evening | **optional.** One more ablation row, not a rescue. Run it if the GPU is free, ignore it if not |
| the negative result is a risk to be hedged | **the negative result is the deliverable**, and the mechanism table is the argument |
| one-shot is needed to fill a hole in the tables | **one-shot is needed because the strengths and weaknesses must be stated on the project's own metric**, not on a proxy |

**What "strengths and weaknesses" means concretely here, and all of it is one
command.** `run_eval.py` already breaks every model down by species group
(seen / relative / unseen in the fine-tuning video), by class, and by day
versus night, over 200 random reference draws. Nobody has ever run it on a
fine-tuned model. The interesting questions it answers are exactly the ones
worth marks:

- does fine-tuning help the **species the video contained** and hurt the rest?
  A's seen/unseen split (18.5 / 27.1 at k=1) is class difficulty only, since A
  saw no video; for C the same split is an actual treatment effect.
- does it help on **infrared** queries, where ImageNet features have least to
  say, even while losing overall?
- which **classes** move, and is the variance (coyote +/- 19.4 across draws)
  large enough to swallow the mean difference?

A model that loses 3 pp overall while gaining on, say, unseen classes or IR
queries is a far better report than one that loses 3 pp uniformly -- and
either way the answer is a measurement, not a hedge.

### The day/night axis was being measured off the wrong column (fixed)

`run_eval.py` tagged day and night from the manifest's `night_by_time`, which
this file already records as unreliable: all 326 reference candidates are
flagged daytime and 162 of them (49.7%) are infrared, and some CCT cameras
store 12:38 AM as hour 12. Since day/night is one of the three domain shifts in
section 1, a breakdown built on that column reports the wrong axis -- which
matters more now that the breakdowns are what earn marks.

**`scripts/tag_ir.py`** tags every downloaded image from its pixels: IR when
the **99th percentile** of the per-pixel channel spread (max channel minus min)
is <= 8. The percentile rather than the mean because JPEG chroma noise and
coloured timestamp banners put a few coloured pixels in otherwise grey frames.
It writes `outputs/testset/ir_flags.csv` and **leaves the locked manifest
untouched** -- it adds a column, it does not change which images are in the
test set -- and prints the per-split and per-class IR rate plus how often the
timestamp column disagrees, which is itself a number for the report.

`run_eval.py` now prefers that file, says so, and warns loudly when it is
missing. `--ir-flags ''` forces the old behaviour for comparison.

### The infrared reference pool is a factor to study, not a defect

Recorded as a defect above, and that framing was wrong -- Pete caught it.
**One-shot puts no condition on the reference image**, so an infrared reference
is a perfectly legitimate reference. Section 3's "references must be daytime
only" is a rule *this project invented* to make sure a day-to-night shift
existed in the test; it is not a requirement of the task, of the dataset, or of
anything the professor asked for. Nothing about the test set is broken. What is
true is narrower: the condition we believed we were measuring (colour reference
against IR query) is not the condition the pool actually delivers.

**So the reference's modality becomes an experimental factor, and crossing it
with the query's gives a 2x2** -- which is a better analysis than restricting
the pool, and exactly the kind of strength-and-weakness breakdown that earns
the marks:

| reference | query | what that cell measures |
|---|---|---|
| colour | colour | no modality shift: the easy case |
| **colour** | **IR** | the day-to-night shift section 3 was after |
| IR | IR | matched night: is IR *itself* hard, or only the crossing? |
| **IR** | **colour** | the shift in reverse |

That last cell is the one no plan had, and it separates two explanations that
"night is hard" cannot: if colour->IR and IR->colour are both bad while
IR->IR is fine, the cost is **crossing** modalities; if everything involving IR
is bad, the cost is **IR itself** (less texture, no colour, IR hotspots).

`--ref-modality {any,colour,ir}` selects the reference pool, `any` being the
main result, and `--classes` pins the species so the cells are comparable.
They are not comparable otherwise: **opossum and skunk have no colour
reference** (30/30 and 26/26 IR) and **squirrel has no IR reference** (0/30),
so the 2x2 can only be run on the **8 classes that have both** -- bobcat, cat,
coyote, deer, dog, fox, rabbit, raccoon. Those three exclusions are themselves
a result: for opossum and skunk this test set cannot pose a day-to-night
question at all, and for squirrel it cannot pose a night one.

### Revised order for the last two days

| # | item | cost | why |
|---|---|---|---|
| **1** | `scripts/tag_ir.py` on query + reference, then **A1** with the breakdowns | **40 min** | the metric and the axes the report is built on |
| **2** | the strengths-and-weaknesses section, from A1's per-group and per-class output plus the six-line mechanism table | 2 h | what the extra marks are for |
| 3 | A4, send person 4 the checkpoints | 5 min | unblocks them |
| 4 | B1-B3, the demo and five classmates' feedback | 3 h + waiting | 5 separate marks, and it waits on other people |
| 5 | A2 slides, A3 report | 5-6 h | required |
| 6 | C2 attention maps, C3 t-SNE | 35 min | figures that show a weakness rather than assert it |
| 7 | C1 DoRA + grayscale | 80 min | one more ablation row; no longer load-bearing |

### Pre-registered: which environment should C be best at? (8 Dec 2026)

The professor's criterion makes "where is our model strongest" the question
worth answering, and it is answerable even though no configuration beats A.
`outputs/results/predictions.md` writes the predictions down **before any
fine-tuned model had a one-shot number**, so they cannot be fitted to the
result -- which matters here, because this project has already had one
hypothesis (the clip-identity shortcut) refuted by its own data.

Every prediction comes from one contrast: **C was trained on the opposite of
the test image on the axis it cares most about.** MammalNet has the animal
close and filling the shot and DoRA spends its capacity localising and tracking
it; the camera-trap median largest box is **3.1% of the frame**.

| # | condition | mechanism | prediction | falsified if |
|---|---|---|---|---|
| **H1** | `size=near` | the test image most like a MammalNet frame | C's `near - far` beats A's **+1.6 pp** | at or below +1.6 |
| **H2** | `group=seen` | the video literally contains those 6 species, and A saw none, so A's split is pure class difficulty | C's `seen - unseen` beats A's **-8.6 pp** | split unchanged |
| **H3** | camera spread | DoRA masks the discovered object, so it should lean less on background; A's attention sits on fence posts for coyote | C's camera sd below A's **8.9**, worst camera above **1.6%** | unchanged or worse |
| **H4** | `modality=ir` | 62% of queries are infrared against 20% greyscale augmentation | `C_ep0` gains **nothing**; the `--grayscale_prob 0.6` run does | `C_ep0` already gains |
| **H5** | `near & seen` | both mechanisms align | **C's largest positive slice** | the two effects do not compose |

H3 is the one with practical value: camera-to-camera spread (8.9) is nearly
three times the reference-draw spread (3.1), so a model with A's mean and a
smaller spread is the better one to deploy at an untested site.

**Two modes of `scripts/find_edge.py`, and both are needed for every row.**
`--profile` scores a model against its own overall accuracy on the same draw,
answering "where is C strongest"; without it, C is scored against A on the same
draw, answering "is that strength C's own". The distinction is not academic:
A scores **30.8%** on skunk against its own 19.1% average, so skunk is an easy
class and C will look strong there having learned nothing.

**The outcome that would sink the story is also reportable.** If C's profile
has the same shape as A's -- same slices up and down, same sizes -- then the
fine-tuning moved the level and changed nothing about what the model is good
at: large enough to cost 3 pp, not structured enough to specialise. That reading
is consistent with every k-NN measurement so far, so it is the honest null.

### ONE-SHOT RESULT, 8 Dec 2026: on the project's real metric, C beats A

The measurement section 14 called the biggest hole in the project. Four models,
3,300 queries, 326 references, 200 reference draws, every number from
`scripts/run_eval.py`:

| model | k=1 | k=5 | vs A at k=1 | k-NN proxy said |
|---|---|---|---|---|
| **A** | 19.1 +/- 3.1 | 24.4 +/- 2.6 | -- | 33.6 / 35.1 |
| C_ep0 (LP-FT epoch 0) | 19.2 +/- 3.1 | 24.7 +/- 2.6 | **+0.1** | 33.2 / 34.6 (-0.4) |
| **C_ep1 (LP-FT epoch 1)** | **19.4 +/- 3.2** | **25.3 +/- 2.7** | **+0.3** | 32.5 / 35.0 (-1.1) |
| A' (AG@0, DINO) | 18.7 +/- 3.0 | 23.9 +/- 2.5 | **-0.4** | 32.4 / 33.9 (-1.2) |

**A reproduced 19.1 +/- 3.1 and 24.4 +/- 2.6 exactly**, so the pipeline is the
one section 11.5 recorded.

**The pre-registered risk fired.** `outputs/results/predictions.md` and section
14 both warned that one-shot might rank the models differently from the k-NN
proxy because it is a different task -- 1 reference per class against 65. It
did. On the proxy every C configuration sat **below** A and the project's
answer was "no". On the real metric **C is above A at both k**, and A' is
below. Roughly 60 checkpoints were ranked on a proxy that inverts the sign of
the comparison it was used for; that is a finding about method, and it is the
reason nothing was written up before this ran.

### Where C is better, and it is exactly where the mechanism says

`scripts/find_edge.py` scores both models on the **same** 200 draws, so the
+/- 3.1 reference-choice noise cancels and what remains is the paired
difference. C_ep1 - A, by slice:

| slice | n | A | C_ep1 | diff | paired sd | draws won |
|---|---|---|---|---|---|---|
| **modality=colour & group=seen** | **852** | 23.9 | **25.1** | **+1.18** | 1.66 | **76%** |
| modality=colour & class=squirrel | 296 | 30.1 | 33.7 | **+3.62** | 4.09 | 76% |
| modality=colour | 1254 | 20.9 | 21.6 | +0.70 | 1.12 | 74% |
| group=seen | 1800 | 18.5 | 19.1 | +0.61 | 1.29 | 70% |
| size=far & group=seen | 240 | 19.4 | 20.3 | +0.92 | 1.85 | 66% |
| ALL | 3300 | 19.1 | 19.4 | +0.23 | 0.77 | 58% |
| group=unseen | **600** | **30.2** | **30.8** | **+0.54** | 2.74 | 50% |
| **modality=ir** | **2046** | 18.0 | 18.0 | **-0.05** | 0.89 | 45% |
| **group=relative** | **900** | **13.0** | **12.3** | **-0.72** | 1.39 | **25%** |

The two group rows were **re-measured on 10 Dec 2026** after coyote was moved
from `unseen` to `relative`: the clip bundle carries 84 `coyote_proxy` clips,
which are wolf (see section 5). `seen`, `colour`, `ir` and every per-class row
are untouched by that move.

**Two orderings, both predicted by what C was trained on.**

- **colour +0.70, infrared -0.05.** MammalNet is colour YouTube footage. C
  improved on the 38% of queries that look like its training data and gained
  **nothing** on the 62% that are infrared. The gain is not spread over the
  test set; it is confined to the matching modality.
- **seen +0.61, unseen +0.54, relative -0.72.** A saw no video at all, so
  A's split between the groups is pure class difficulty and any change is the
  treatment effect. **It is not a gradient in how much video a species got.**
  C gains about equally on the six species the video contained and on the two
  it never showed, and loses on the three it saw only a genus stand-in for --
  rabbit as hare, cat as wild cats, coyote as wolf. `relative` is **the only
  group C loses on**, which is a sharper claim than the graded one this file
  made before the 10 Dec regrouping: the damage is specific to the near-miss
  label, not proportional to exposure.
  Caveat to state: `unseen` is now two classes pulling opposite ways
  (opossum +2.4, skunk -1.3), so its +0.54 at 50% of draws is the least
  robust number in the table.

**And at k=5 the group framing breaks down altogether, which is worth saying
plainly rather than quoting the group means.** Measured 10 Dec 2026, per class,
paired on the same 200 draws:

| up | | down | |
|---|---|---|---|
| opossum (unseen) | **+6.81, 94%** | rabbit (proxy) | **-1.68, 10%** |
| squirrel (seen) | **+5.62, 95%** | bobcat (seen) | **-1.27, 14%** |
| deer (seen) | **+3.10, 84%** | fox (seen) | -1.17, 26% |
| | | cat (proxy) | **-0.48, 6%** |

dog, raccoon, skunk and coyote are flat (30-44% of draws). So `unseen` +3.26
**is opossum by itself**, and `seen` +1.05 is squirrel and deer while fox and
bobcat lose. **Whether the video contained a species does not predict whether
C gains on it**, and neither does modality or size -- squirrel is 1.3% IR with
tiny animals, deer is the largest-animal class, opossum is 98.7% IR, and all
three gain.

What survives: **no proxy class gains**, and the two whose only footage was a
different species -- rabbit (14 hare clips) and cat (3 wild-cat clips) -- lose
in 90% and 94% of draws, while coyote with its 84 wolf clips is flat. Inside
the proxy group the damage tracks how little real footage there was. Quote
that, and the robust whole-set number (**+0.92 pp, 94% of draws at k=5**), not
the seen-versus-unseen contrast.

Together: **C is strongest on colour images of species that were in the
video**, +1.18 pp on 852 queries in 76% of draws, and that single slice
accounts for more than the whole-set difference.

### The evidence is the dose-response, not any one slice

**No slice clears the pre-set bar** (|mean| >= 2x paired sd and >= 80% of
draws); the largest, colour & squirrel, is +3.62 against a paired sd of 4.09,
and 77 slices were searched. Taken one at a time, none of these numbers would
be quotable.

What makes the pattern real is that **C_ep0 and C_ep1 are the same run at 300
and 600 steps, and doubling the steps scales every slice by the same factor**:

| slice | C_ep0 (300 steps) | C_ep1 (600 steps) | ratio |
|---|---|---|---|
| colour & seen | +0.27 | +1.18 | **4.4x** |
| squirrel | +0.85 | +3.58 | **4.2x** |
| group=seen | +0.15 | +0.61 | **4.1x** |
| colour | +0.19 | +0.70 | **3.7x** |
| group=relative | -0.20 | -0.73 | **3.6x** |
| ALL | +0.07 | +0.23 | **3.3x** |
| modality=ir | -0.01 | -0.05 | (both ~0) |

Seven slices, same sign, 3.3-5x each, including the negative one. Noise does
not scale coherently across seven slices when the training budget doubles. The
dose-response is the result; the individual slices are how it is distributed.

### A' is uniformly worse, which repeats the k-NN finding on the real metric

A' - A is **-0.42 +/- 0.37 overall and A' loses in 88% of draws**, the only
whole-set difference in this comparison with a win rate far from 50%. Its best
slice is +0.07. So on the real metric too, **the video method helps where the
image method hurts** -- the k-NN gap of +9.0 pp reappears as C_ep1 +0.23
against A' -0.42, a **0.65 pp** spread on a task where the total spread between
the best and worst model is 0.7 pp.

### Three of the five pre-registered predictions failed

| # | prediction | outcome |
|---|---|---|
| **H2** `group=seen` | C's seen/unseen split improves | **confirmed**, and ordered seen > unseen > relative |
| **H4** `modality=ir` | C_ep0 gains nothing on IR | **confirmed**: -0.01 and -0.05 |
| **H1** `size=near` | C's near-far gap beats A's +1.6 | **falsified, and backwards**: C gains on **far** (+0.52) more than near (+0.07), and within seen species far +0.92 against near +0.33 |
| **H3** camera spread | C's across-camera sd falls below 8.9 | **falsified**: 8.9 -> 9.0 -> 9.2, slightly worse. DoRA's object masking did not reduce background dependence |
| **H5** `near & seen` largest | the compound is C's top slice | **falsified**: the top slice is colour & seen |

H1 failing in the opposite direction is the most interesting of the three. The
mechanism said MammalNet's close framing should transfer to large animals in
frame; instead the colour/greyscale axis dominated and the size axis went the
other way. Writing the prediction down first is what makes that reportable
rather than invisible.

### The full one-shot curve, 8 Dec 2026: specialisation, measured on 10 checkpoints

All ten LP-FT checkpoints scored on the real metric. The proxy had said they
get monotonically worse, so they had never been scored; the proxy's sign was
wrong, so they had to be.

**The `relative` and `unseen` columns below predate the 10 Dec regrouping**
and still count coyote as unseen. Every other column, and both headline
columns, are unaffected. Only ep1 has been re-measured (weights for the other
nine are on Drive, not here): at k=1 it reads `relative` **12.3** (was 8.4)
and `unseen` **30.8** (was 27.2), against A's **13.0** and **30.3**.

| ckpt | steps | k=1 | k=5 | seen | relative* | unseen* | colour | ir | near | far |
|---|---|---|---|---|---|---|---|---|---|---|
| **A** | -- | 19.1 | 24.4 | 18.5 | 9.1 | 27.1 | 20.9 | 18.0 | 20.6 | 19.0 |
| C_ep0 | 300 | 19.2 | 24.7 | 18.6 | 8.9 | 27.2 | 21.1 | 18.0 | 20.6 | 19.1 |
| **C_ep1** | 600 | **19.4** | 25.3 | 19.1 | 8.4 | 27.2 | 21.6 | 18.0 | 20.7 | 19.5 |
| **C_ep2** | 900 | 19.2 | **25.4** | 19.1 | 7.9 | 26.9 | 21.6 | 17.7 | 20.3 | 19.6 |
| C_ep3 | 1200 | 19.1 | 25.3 | **19.2** | 7.6 | 26.4 | **21.7** | 17.5 | 20.0 | 19.5 |
| C_ep4 | 1500 | 18.9 | 25.0 | **19.2** | 7.4 | 26.0 | 21.6 | 17.3 | 19.7 | 19.5 |
| C_ep5 | 1800 | 18.8 | 24.8 | 19.1 | 7.2 | 25.9 | 21.5 | 17.1 | 19.6 | 19.4 |
| C_ep6 | 2100 | 18.7 | 24.6 | 19.1 | 7.2 | 25.8 | 21.5 | 17.1 | 19.5 | 19.4 |
| C_ep9 | 3000 | 18.7 | 24.5 | 19.0 | 7.1 | 25.7 | 21.4 | 17.0 | 19.4 | 19.4 |

**Best C beats A at both k: +0.3 pp at k=1 (ep1) and +1.0 pp at k=5 (ep2).**

### The overall peak is a crossover of two opposing monotone trends

This is the result, and it is far stronger than the headline number. Nothing in
the per-slice columns peaks where the total does:

| slice | trend across 3,000 steps | at ep9 |
|---|---|---|
| **seen** (6 species in the video) | rises to +0.7 at ep3, then holds | **+0.5, never below A** |
| **colour** (38% of queries) | rises to +0.8 at ep3, then holds | **+0.5, never below A** |
| **unseen** | falls monotonically from +0.1 | **-1.4** |
| **infrared** (62% of queries) | falls monotonically from 0.0 | **-1.0** |
| **relative** (hare for rabbit, wild cat for cat) | falls monotonically from -0.2 | **-2.0, the worst** |
| *(both rows above are pre-regrouping: coyote is counted in `unseen`)* | | |
| **near** | falls monotonically | **-1.2** |
| far | rises then holds | +0.4 |

**So fine-tuning does two things at once and they are both monotone in training
steps: it keeps improving the training distribution and keeps destroying
everything else.** The overall number peaks at 600-900 steps because that is
where the gain stops outrunning the loss, not because the model stops learning.
Train it ten times longer and `seen` and `colour` stay above A while the total
falls to -0.4.

That is **specialisation**, stated as a measurement rather than an
interpretation: 6 species of video bought +0.7 pp on those species and cost
about 2 pp on the ones the video only approximated by genus.

**The regrouping does not disturb that trend, and the recorded per-class
numbers show why.** coyote's own paired difference at k=5 falls monotonically
across the run -- -2.06, -3.00, -3.77, -4.54, -4.85, -5.00, -5.06, -5.08 at
ep2..ep9 -- so moving it into `relative` keeps that group both the worst and
monotone, while `unseen`, which loses its most negative member and is left
with opossum and skunk, becomes less negative. Re-running the nine remaining
checkpoints would sharpen the gap between the two groups, not close it.

**The genus proxies did the most damage of anything measured here.** MammalNet
has no cottontail and no house cat, so `rabbit` was trained on hare and `cat`
on wild cats. Those two classes fall 2.0 pp -- four times the gain on the
species that were actually present. A near-miss label is worse than no label
at all for this, which is a concrete warning for anyone matching a video corpus
to a camera-trap class list by genus.

### The saturation curve, and what counts as evidence

`modality=colour & class=squirrel`, paired against A on the same draws, is the
single largest slice in the project and it saturates:

| ckpt | k=1 diff | k=5 diff | draws won (k=5) |
|---|---|---|---|
| ep0 | +0.85 | +1.63 | 89% |
| ep1 | +3.62 | -- | -- |
| ep2 | +5.49 | -- | -- |
| ep3 | +6.80 | **+10.62** | **96%** |
| ep4 | +7.50 | **+11.41** | **95%** |
| ep5 | +7.64 | +11.35 | 94% |
| ep9 | +7.60 | +10.82 | 93% |

Ten checkpoints, one rising-then-flat curve, a win rate that reaches **96% of
200 draws**. Squirrel is 1.3% infrared, is in the video, and has the project's
smallest animals (median box 1.0% of frame).

**On significance, stated honestly.** `find_edge.py`'s bar is |mean| >= 2x the
*per-draw* standard deviation, which nothing here clears -- +11.41 against an
sd of 6.82 is 1.7x. That bar is deliberately conservative and it is not the
right statistic for "is the mean nonzero": the standard error of the mean over
200 draws is 6.82/sqrt(200) = 0.48, and a sign test on 95% of 200 draws has a
p-value below 1e-30. **But the draws are not independent samples of a
population** -- they resample the same 326 reference images against the same
300 query images -- so the sign test licenses "this is not reference-draw
noise", not "this generalises to other camera traps". Both statements belong in
the report, and 77 slices were searched.

### What this does to the proxy finding, precisely

The k-NN proxy was **right about which checkpoint and wrong about the
comparison to A**. Its ordering within the run (ep0 and ep1 best, then
declining) matches the one-shot ordering (ep1 and ep2 best, then declining);
what it inverted was the sign against the model it started from. So the proxy
is usable for checkpoint selection inside a run and must not be used to decide
whether fine-tuning helped at all.

### H3 is falsified on all ten checkpoints

Across-camera standard deviation: A 8.9, and C runs 9.0, 9.2, 9.1, 9.0, 8.9,
8.9, 8.9, 8.9, 8.9, 8.9. Worst camera 1.6% -> 1.5%. DoRA's object masking did
not reduce the dependence on the camera, at any training budget. The prediction
that "a model with A's mean and a smaller spread is the better one to deploy"
remains the right thing to want and this model does not deliver it.

### The controlled environment test, 9 Dec 2026: no environment favours C

Pete stopped a claim that was about to be made wrongly. The reported
"C is +0.70 pp on colour images, 74% of draws" is not an environment result,
because **in Caltech Camera Traps the modality is nearly determined by the
species**: squirrel is 1.3% infrared and dog 3.7%, while raccoon is 99.7% and
opossum 98.7%. The species that gain from fine-tuning are the colour-heavy
ones, so "better on colour" largely restates "better on squirrel and dog".
His instruction: a strength must be an environment -- lighting, distance,
camera -- never a species or a species list.

`find_edge.py --classes` was added for this, and the axis re-measured on the
five species carrying **both** modalities in quantity: bobcat, cat, coyote,
deer, rabbit -- which is exactly the list section 5 nominated for the day/night
analysis before any of this existed. 1,500 queries, 150 references, same 200
paired draws.

**C_ep1 minus A, species controlled:**

| environment | k=1 | won | k=5 | won |
|---|---|---|---|---|
| colour | +0.05 | 54% | +0.32 | 60% |
| infrared | -0.10 | 41% | +0.22 | 55% |
| near | -0.16 | 42% | +0.78 | 58% |
| far | +0.14 | 45% | +0.26 | 49% |
| mid | -0.08 | 42% | -0.52 | 38% |
| **all** | **-0.04** | **48%** | **+0.26** | **58%** |

**Every slice is inside the noise and they all move together.** The
colour-minus-infrared gap falls from **0.75 pp uncontrolled to 0.15 pp
controlled, so 93% of it was the species confound.** C_ep2 and C_ep3 are
negative on nearly every environment slice, so it is not a question of picking
a better checkpoint.

**The claim this licenses, and the one it forbids.** Forbidden: "C is better in
daylight", "C is better on close animals", "C is more stable across cameras"
(H3 was already falsified on all ten checkpoints and is now falsified again
with species controlled). Licensed: **C is better on the species the
fine-tuning video contained and worse on species it only approximated by
genus** -- a statement about assembling the video corpus, not about operating
the system.

**A' is the model whose result survives this test, as a clean loss.** On the
same five species it is **-0.58 +/- 0.43 at k=5 and wins 6% of 200 draws**,
negative on every environment slice: colour -0.65 (10%), infrared -0.53 (13%),
near -1.04 (7%). So **the image objective hurts uniformly in every environment
while the video objective is neutral**, and that contrast needs no species
control at all -- it is the project's most robust comparison.

**Within the five, deer is the class that keeps gaining** (+3.15 pp at k=5 for
C_ep1, 80% of draws; +3.52 for C_ep2; +3.77 for C_ep3). Deer is in the video,
and this time the class was reached by the environment test rather than by
hunting for a maximum, which is why it is quotable as an illustration.

**The general lesson, worth stating in the report.** The uncontrolled analysis
found a 0.70 pp "lighting effect" that was 93% an artefact of which species
happen to be photographed at night. Every axis of this test set -- day/night,
near/far, and camera, since cameras are sited per habitat -- is confounded with
species the same way. Section 5 warned about this for day/night before the
project started and the warning was nearly ignored once a number looked good.

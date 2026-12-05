# Task 3 Report: One-shot and Few-shot Animal Classifier

**Person 4** · Caltech Camera Traps · results as of 6 December 2026

## Job description

> โมเดลที่ได้จากงาน 1, 2 แปลงภาพเป็นตัวเลขได้ (feature) แต่ทายชื่อสัตว์ไม่เป็น งาน 3 คือเขียนส่วนที่ทำให้มันทายได้
>
> • **เขียนส่วนที่ทำให้โมเดลทายชื่อสัตว์ได้ (one-shot):** ให้โมเดลดูภาพตัวอย่าง 1 ภาพต่อชนิด (ครบ 11 ชนิด) → แปลงเป็นตัวเลขเก็บไว้ เรียกว่า "prototype" พอมีภาพใหม่เข้ามา → แปลงเป็นตัวเลข → เทียบกับ prototype ทุกตัวด้วย cosine similarity → ตัวไหนเหมือนสุด = คำตอบ ไม่มีการ train ตรงนี้เลย และต้องเขียนให้ใส่โมเดลตัวไหนก็ได้ (DoRA, DINO) เพราะงาน 4 จะเอาไปวัดผลทุกตัว
>
> • **few-shot:** เหมือนข้างบน แต่ใช้ภาพตัวอย่างหลายภาพต่อชนิด (เช่น 5 ภาพ) แล้วเฉลี่ยตัวเลขเป็น prototype ใช้ดูว่าภาพตัวอย่างเยอะขึ้นช่วยแค่ไหน เป็นผลเสริม
>
> • **แยกภาพกลางวัน/คืน, ใกล้/ไกล:** ติดป้ายให้ภาพในชุดทดสอบ เพื่อให้งาน 4 แยกผลได้ว่าโมเดลพลาดตอนกลางคืนหรือตอนสัตว์อยู่ไกลมากกว่ากันไหม (กลางวัน/คืน: เช็คด้วยโค้ดว่าภาพไม่มีสีไหม; ใกล้/ไกล: กรอบเล็กเทียบกับภาพ = ไกล)
>
> • **ทำกราฟ t-SNE:** บีบตัวเลขให้เหลือ 2 มิติวาดเป็นจุด ระบายสีตามชนิดสัตว์ ใช้วาดเทียบโมเดลก่อน/หลัง fine-tune

## Status

| Job | Status | Where |
|---|---|---|
| **One-shot:** 1 reference image per species → prototype; new image → features → cosine with every prototype → best match. No training. Works with any model | ✅ Done | `src/protonet.py` (`build_prototypes`, `predict`), `src/classify.py --k 1`. Results: E1 |
| **Few-shot:** several reference images per species, averaged into a prototype | ✅ Done | `src/classify.py --k 5`. Results: E2 (k = 5, 10) |
| **Day/night and near/far labels** on test images, so Task 4 can split its results | ✅ Done | `ir`, `night`, `box_frac` and `near` columns in every output. Code: `src/check_night.py`, `src/cct.py` |
| **t-SNE** coloured by species, comparing models | ✅ Done for 4 models. Before/after fine-tuning appears once B and C are run | `src/tsne.py` |
| *Extra:* 2 × 2 day/night and near/far one-shot experiments | ✅ Beyond the job description | E3, E4 in `src/run_experiments.py` |

**For Task 4:** `src/classify.py` takes any images and any model and returns the predicted animal, top-5 scores and the day/night and near/far labels for each image (section 5).

Extractors run so far: HOG (H), supervised ResNet-50 (R1), DINO ResNet-50 (R2) and DINO ViT-S/16 (A).

Still to plug in. Each is one extraction command, then a rerun of `run_experiments.py` and `tsne.py`:

| ID | Model | Waiting on |
|---|---|---|
| B | DoRA ViT-S/16, pretrained on WT-Venice | Manual checkpoint download (Google Drive blocks scripts) |
| C | DoRA fine-tuned on MammalNet | Persons 1–2 |
| D | DINO fine-tuned | Person 3 |

## 1. Data

**Dataset:** Caltech Camera Traps (CCT), full version: 243,100 images from 140 cameras in the southwestern US.
CCT20 was not used because it has only 8 fox images.

**Classes (11):** coyote, deer, rabbit, opossum, raccoon, bobcat, dog, squirrel, cat, skunk, fox.

**Image selection** (`src/build_lists.py`):
- Images that contain exactly one of the 11 species and have a bounding box
- One random frame per burst (`seq_id`), because frames in one burst are near-duplicates
- Recommended CCT split by camera: reference images from train cameras, all test images from val cameras, no camera shared

| Role | Images | Source |
|---|---|---|
| Reference pool (support) | 1,258 | 47 train cameras |
| Candidate test set | 550 (50 per class) | val cameras |
| Day/night query pool (E3) | 902 | val cameras |
| Near/far query pool (E4) | 977 | val cameras |
| **Total downloaded** | **3,337** (1.2 GB) | 76 cameras |

The query pools overlap with the test set. In total the queries come from 29 val cameras.

**Near/far (ใกล้/ไกล):** largest box area ÷ image area, split at each class's median over the whole dataset.

**Day/night (กลางวัน/คืน)** (`src/check_night.py`): the timestamp alone is unreliable.
- 559 of the 1,610 images with a daytime timestamp (35%) are infrared night shots. Some cameras store 12:38 AM as hour 12.
- 243 night images are in colour, because some cameras use a white flash.
- Rule used: **night = infrared (R = G = B) or a night-time hour** (before 06:00 or from 18:00). That gives 2,286 night and 1,051 day images.

## 2. Method

No training. Every backbone is frozen.

1. **Extract features** (`src/extract.py`): one vector per image, L2-normalized. Every neural extractor gets the same input: plain resize to 224 × 224 (no centre crop) and ImageNet mean/std.
2. **Build prototypes** (`src/protonet.py`): prototype = mean of the class's k reference features, normalized again. This is the Prototypical Networks rule applied to a frozen backbone, as in SimpleShot.
3. **Predict:** cosine similarity against all 11 prototypes. The highest score is the predicted animal, and the top-5 names are kept with their scores.
4. **Evaluate:** 100 random draws of reference images per setting, reported as mean ± std. The draws are saved in `episodes.json`, so every extractor, including future B, C and D, is scored on the same draws.

| ID | Extractor | Type | Size |
|---|---|---|---|
| H | HOG, 128 × 128 grayscale | Handcrafted edges | 8100 |
| R1 | ResNet-50, ImageNet supervised | CNN, trained with labels | 2048 |
| R2 | DINO ResNet-50 | CNN, self-supervised | 2048 |
| A | DINO ViT-S/16 | ViT, self-supervised on images | 384 |

R1 has seen labelled ImageNet examples of some of these species (coyote, grey fox, skunk), so it starts with an advantage.

## 3. Results

Random guessing scores 9.1% with 11 classes and 14.3% with 7 classes.

### E1/E2: one-shot and few-shot (11 classes, 550 test images)

| Extractor | k = 1 | k = 5 | k = 10 |
|---|---|---|---|
| H: HOG | 13.0 ± 2.8 | 17.3 ± 2.6 | 18.6 ± 2.5 |
| R1: ResNet-50, supervised | **21.3 ± 4.0** | 34.5 ± 3.0 | 37.4 ± 2.6 |
| R2: DINO ResNet-50 | 19.1 ± 3.7 | 30.8 ± 3.3 | 33.4 ± 3.1 |
| A: DINO ViT-S/16 | 20.5 ± 4.0 | **34.7 ± 3.4** | **38.1 ± 2.7** |

With SimpleShot centering (CL2N: subtract the mean reference feature before normalizing), one-shot improves by about 2 points. At k = 10 it makes little difference:

| Extractor | k = 1 | k = 5 | k = 10 |
|---|---|---|---|
| H | 14.3 ± 3.3 | 19.4 ± 2.8 | 20.7 ± 2.5 |
| R1 | 23.3 ± 4.4 | 34.2 ± 3.2 | 35.9 ± 3.1 |
| R2 | 21.5 ± 4.4 | 31.4 ± 3.6 | 33.3 ± 3.0 |
| A | 22.8 ± 4.1 | 35.1 ± 3.6 | 37.5 ± 3.0 |

### E3 (extra): day/night, กลางวัน/คืน (7 classes, 20 query images per class per cell)

Columns read reference → test. For example, "night→day" means the reference images are night shots and the test images are daytime.

**k = 1 (one-shot)**

| Extractor | day→day | day→night | night→day | night→night |
|---|---|---|---|---|
| H | 13.1 ± 3.6 | 17.7 ± 4.0 | 15.1 ± 3.9 | 17.7 ± 3.6 |
| R1 | 29.3 ± 6.6 | 30.0 ± 6.5 | 27.0 ± 7.4 | 25.2 ± 6.2 |
| R2 | 25.7 ± 6.5 | 25.4 ± 6.1 | 20.0 ± 6.2 | 24.4 ± 6.6 |
| A | 26.7 ± 5.8 | 26.1 ± 5.1 | 21.8 ± 7.3 | 25.0 ± 6.6 |

**k = 5**

| Extractor | day→day | day→night | night→day | night→night |
|---|---|---|---|---|
| H | 15.6 ± 3.7 | 25.2 ± 4.9 | 16.4 ± 3.4 | 23.7 ± 4.3 |
| R1 | 40.8 ± 5.1 | 38.8 ± 4.9 | 33.6 ± 6.1 | 36.3 ± 5.2 |
| R2 | 36.1 ± 6.3 | 33.5 ± 5.4 | 26.4 ± 6.4 | 33.5 ± 4.9 |
| A | 34.1 ± 5.0 | 35.5 ± 4.5 | 29.4 ± 7.0 | 35.1 ± 6.0 |

Classes used: coyote, deer, rabbit, bobcat, dog, cat, fox. The other four were left out because the data doesn't have both conditions:
- **opossum, raccoon, skunk:** almost never photographed in real daylight. Of 60 daytime-timestamp opossum reference images, only 2 were real daylight shots.
- **squirrel:** never photographed at night.

### E4 (extra): near/far, ใกล้/ไกล (11 classes, 20 query images per class per cell)

**k = 1 (one-shot)**

| Extractor | far→far | far→near | near→far | near→near |
|---|---|---|---|---|
| H | 13.4 ± 3.7 | 13.6 ± 3.9 | 12.3 ± 2.6 | 12.0 ± 3.0 |
| R1 | 19.1 ± 4.1 | 20.1 ± 5.4 | 20.3 ± 4.2 | 26.3 ± 5.4 |
| R2 | 18.1 ± 4.5 | 18.3 ± 4.7 | 18.8 ± 3.9 | 22.6 ± 5.1 |
| A | 19.4 ± 4.3 | 18.2 ± 4.7 | 19.5 ± 3.8 | 24.6 ± 4.9 |

**k = 5**

| Extractor | far→far | far→near | near→far | near→near |
|---|---|---|---|---|
| H | 17.7 ± 3.1 | 15.1 ± 2.7 | 18.8 ± 3.2 | 17.5 ± 3.9 |
| R1 | 28.6 ± 3.7 | 30.4 ± 4.2 | 28.8 ± 2.9 | 42.5 ± 4.6 |
| R2 | 25.1 ± 3.6 | 25.5 ± 4.4 | 26.1 ± 3.6 | 35.6 ± 4.0 |
| A | 28.0 ± 3.9 | 25.8 ± 4.2 | 27.9 ± 3.6 | 39.3 ± 4.1 |

### Per-class accuracy (k = 5, %)

| Animal | H | R1 | R2 | A |
|---|---|---|---|---|
| squirrel | 22.2 | 77.6 | 64.0 | 69.1 |
| opossum | 43.9 | 60.8 | 56.6 | 62.0 |
| fox | 18.6 | 52.1 | 36.2 | 51.1 |
| skunk | 12.8 | 32.0 | 29.5 | 36.3 |
| deer | 10.0 | 31.8 | 33.0 | 35.9 |
| raccoon | 14.9 | 26.5 | 31.7 | 34.2 |
| dog | 17.0 | 44.1 | 27.6 | 33.2 |
| coyote | 10.9 | 22.8 | 17.9 | 24.7 |
| rabbit | 22.0 | 8.9 | 20.5 | 18.3 |
| bobcat | 3.8 | 14.2 | 8.7 | 9.3 |
| cat | 14.0 | 9.2 | 12.4 | 8.1 |

Results for k = 1 and 10 are in `runs/main/results/per_class.csv`.

### E5: t-SNE

Each plot shows the candidate test images (PCA to 50 dimensions, then t-SNE with perplexity 30 and seed 0). Stars are the class prototypes built from all reference images.

![t-SNE by species](runs/main/results/tsne_species.png)

![t-SNE by day/night](runs/main/results/tsne_daynight.png)

## 4. Findings

1. **The features describe the camera more than the animal.** Here is what each test image's nearest neighbour shares with it (`src/neighbours.py`). With 28 cameras and 11 species, chance would be about 9% for both camera and species.

   | Extractor | Same camera | Same species | Same day/night |
   |---|---|---|---|
   | H | 95% | 54% | 90% |
   | R1 | 89% | 66% | 98% |
   | R2 | 93% | 63% | 97% |
   | A | 89% | 63% | 97% |

   Reference images come from different cameras than the test images, so a prototype mostly carries the wrong background. This is the main reason accuracy is low. Most animals are also small: 9 of 11 classes have a median box under 6% of the image.

2. **Day and night split the feature space first.** Every t-SNE panel splits into a day half and a night half before grouping by species. Night→day is the hardest E3 cell for R2 and A at both k = 1 and k = 5, and for R1 at k = 5.

3. **More reference images help a lot.** For A, accuracy goes 20.5% → 34.7% → 38.1% for k = 1 → 5 → 10. The k = 1 std of about 4 points shows how much one-shot depends on which reference photo gets picked.

4. **Near animals are easier.** Near→near is the best E4 cell for every neural extractor (A: 39.3% at k = 5, versus about 26–28% in the cells involving far animals).

5. **Extractor ranking:** A ≈ R1 > R2 >> H. The self-supervised ViT (A) matches the label-trained ResNet (R1) without any labels, and beats the self-supervised ResNet (R2) trained the same way.

6. **Lighting alone almost identifies some animals.** Squirrel (day only) and opossum (mostly night) score highest partly for that reason. Cat and bobcat score lowest, and their mistakes follow the lighting. With A at k = 5 (episode 0), 19 of 50 cats are predicted as squirrel, the main daytime class. 19 of 50 bobcats are predicted as opossum or raccoon, the main night-time classes.

## 5. Classifier tool for Task 4

`src/classify.py` runs the whole chain on any images with any model. No training is involved:
reference images → prototypes, then each new image → features → cosine similarity with every
prototype → the most similar prototype is the answer.

```bash
# one-shot: 1 reference image per species
.venv/bin/python src/classify.py --images test.csv --ext A
# few-shot: 5 reference images per species, with a DoRA checkpoint
.venv/bin/python src/classify.py --images test.csv --ext B --ckpt checkpoints/dora_venice_100ep.pth --k 5
# a folder of images (subfolders named after a species give the true label)
.venv/bin/python src/classify.py --images my_photos/ --ext A
```

- **Input:** a CSV with `file_name` (CCT images; missing ones are downloaded) or `path`, with an optional `label` column, or a folder. For CCT images without a label, the true label is filled in from the CCT metadata.
- **Model:** any extractor ID (H, R1, R2, A, B, C, D), plus `--ckpt` for a checkpoint.
- **Reference images:** by default the same draw for every model (episode 0 in `episodes.json`). `--support` takes your own reference CSV instead, and `--bank` reuses a saved prototype bank.
- **Output:** one row per image with `label`, `pred`, `correct`, `top1`–`top5`, `score1`–`score5`, `ir`, `night`, `hour`, `box_frac` and `near`. The prototype bank is saved alongside as `<name>_bank.npz`.

It prints accuracy split by day/night and near/far. One-shot with DINO ViT-S/16 on the 550 candidate test images:

```
550 images, accuracy 20.2% on 550 labelled
  by day/night: day 20.3% (n=197), night 20.1% (n=353)
  by near/far:  far 18.4% (n=299), near 22.3% (n=251)
```

**Checked:** on those 550 images it gives exactly the same predictions and scores as `predictions_test.csv` (A, k = 1) and the same day/night and near/far labels as `images.csv`. It was also tested on a folder of images and on CCT images that weren't downloaded and had no label.

**Label definitions:**
- `ir` is the job description's rule: no colour = infrared = night.
- `night` also counts colour night shots from white-flash cameras (`ir` or a night-time hour).
- `near` means the largest box is at least that species' median box size, so every species has both near and far images.
- `box_frac` keeps the raw size if Task 4 wants a different cut.

## 6. Outputs

All in `runs/main/`:

| File | Contents |
|---|---|
| `images.csv` | Every image used: label, split, camera, role flags, day/night, near/far, box size |
| `support.csv`, `test_candidate.csv`, `e3_query.csv`, `e4_query.csv` | The same rows, one file per role |
| `episodes.json` | The fixed reference-image draws for every experiment |
| `features/feats_<ID>.npz` | Saved features per extractor (not in git; regenerate with `src/extract.py`) |
| `results/summary.csv` | Accuracy mean ± std for every extractor, experiment, k and cell |
| `results/per_class.csv` | E1/E2 accuracy per animal |
| `results/predictions_test.csv` | Top-5 predicted names and scores for every test image (episode 0), for person 5's error analysis |
| `results/neighbours.csv` | Nearest-neighbour camera/species check |
| `results/classify_<ID>_k<k>.csv` + `_bank.npz` | Output of `src/classify.py`: predictions and labels per image, and the prototype bank |
| `results/banks/*.npz` | Saved prototype banks; load with `load_bank()` and use with `predict()` |
| `results/tsne_species.png`, `results/tsne_daynight.png` | t-SNE figures |

`test_candidate.csv` is a candidate pool. Person 5 owns the final test set.

## 7. Next steps

1. **Hand `src/classify.py` to person 5.** It covers every model and any test set they choose.
2. **Run B (pretrained DoRA).** Download the checkpoint from the DoRA repo, then run `extract.py --ext B --ckpt …`. Use the same checkpoint persons 1–2 fine-tune from (100 or 300 epochs), so C vs B shows what fine-tuning adds.
3. **Run C and D** when persons 1–3 deliver checkpoints. Use the same command with `--ext C` / `--ext D`.
4. **Optional E6, crop to the box.** Finding 1 suggests the background hides differences between backbones. Cropping to the animal would show whether video fine-tuning helps once the background is removed.
5. **Also hand to person 5:** `predictions_test.csv`, `per_class.csv`, `summary.csv` and `test_candidate.csv`.

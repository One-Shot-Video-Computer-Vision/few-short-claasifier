# Task 3 Report: One-shot and Few-shot Animal Classifier

**Person 4** · Caltech Camera Traps · results as of 8 December 2026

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
| **t-SNE** coloured by species, comparing models | ✅ Done for 9 models, whole image and animal crop. Before/after fine-tuning appears once B and C are run | `src/tsne.py` |
| *Extra:* 2 × 2 day/night and near/far one-shot experiments | ✅ Beyond the job description | E3, E4 in `src/run_experiments.py` |
| *Extra:* animal crop (E6) and 5 reference models | ✅ Beyond the job description | `extract.py --crop`, `classify.py --crop`; `<ID>_crop` rows |

**For Task 4:** `src/classify.py` takes any images and any model and returns the predicted animal, top-5 scores and the day/night and near/far labels for each image (section 5).

**Headline:** cutting each image down to the animal before extracting features is the biggest
improvement found. DINO ViT-S/16 goes from 20.5% to 33.0% one-shot and from 38.1% to 56.0% ten-shot
(11 classes, chance 9%). The best clean reference model, DINOv2 ViT-B/14 on the crop, reaches 51.3%
one-shot and 71.7% ten-shot.

Extractors run so far: HOG (H), supervised ResNet-50 (R1), DINO ResNet-50 (R2) and DINO ViT-S/16 (A),
plus five reference models (V2S, V2B, CLIP, BIO, BIO2). Every one is run on the whole image and on
the animal crop (`<ID>_crop`).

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

1. **Extract features** (`src/extract.py`): one vector per image, L2-normalized. Every neural extractor gets the same input: plain resize to 224 × 224 (no centre crop) and ImageNet mean/std (CLIP and BioCLIP use their own mean/std).
   - **Animal crop** (`--crop`, extractor `<ID>_crop`): the image is first cut to its largest CCT box, grown by 15% of the box size on each side, then resized the same way. Reference and test images are both cropped.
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

**Reference models.** These show how far better pretrained features go. They sit outside the DoRA vs
DINO comparison that Task 4 is about.

| ID | Extractor | Trained on | Size |
|---|---|---|---|
| V2S | DINOv2 ViT-S/14 | 142M curated web images, self-supervised | 384 |
| V2B | DINOv2 ViT-B/14 | same | 768 |
| CLIP | CLIP ViT-B/16 (OpenAI) | 400M web image–text pairs | 512 |
| BIO | BioCLIP ViT-B/16 | TreeOfLife-10M: iNat21, BIOSCAN-1M, Encyclopedia of Life | 512 |
| BIO2 | BioCLIP 2 ViT-L/14 | TreeOfLife-200M, including about 618K GBIF camera-trap images | 768 |

**Possible overlap with CCT:**
- **BIO2:** its training data includes camera-trap photos. Its model card says LILA camera-trap
  data was used only for testing, but I could not confirm that none of the GBIF photos come from
  CCT. Treat BIO2 as an upper reference, not a fair rival.
- **Left out on purpose:** camera-trap classifiers trained on LILA data, such as SpeciesNet. LILA
  hosts CCT itself, so those models have likely seen these exact cameras with species labels.

## 3. Results

Random guessing scores 9.1% with 11 classes and 14.3% with 7 classes.

### E1/E2: one-shot and few-shot (11 classes, 550 test images)

`_crop` rows use the animal crop. Each crop row sits under its whole-image row.

| Extractor | k = 1 | k = 5 | k = 10 |
|---|---|---|---|
| H | 13.0 ± 2.8 | 17.3 ± 2.6 | 18.6 ± 2.5 |
| H_crop | 10.4 ± 1.3 | 14.3 ± 1.8 | 16.7 ± 2.0 |
| R1 | 21.3 ± 4.0 | 34.5 ± 3.0 | 37.4 ± 2.6 |
| R1_crop | 32.6 ± 4.5 | 47.5 ± 3.0 | 50.7 ± 2.3 |
| R2 | 19.1 ± 3.7 | 30.8 ± 3.3 | 33.4 ± 3.1 |
| R2_crop | 24.5 ± 3.7 | 39.7 ± 3.4 | 43.7 ± 3.0 |
| A | 20.5 ± 4.0 | 34.7 ± 3.4 | 38.1 ± 2.7 |
| A_crop | 33.0 ± 4.4 | 51.5 ± 3.2 | 56.0 ± 2.5 |

With SimpleShot centering (CL2N: subtract the mean reference feature before normalizing), one-shot improves by about 2 points. At k = 10 it makes little difference:

| Extractor | k = 1 | k = 5 | k = 10 |
|---|---|---|---|
| H | 14.3 ± 3.3 | 19.4 ± 2.8 | 20.7 ± 2.5 |
| H_crop | 13.6 ± 2.5 | 17.7 ± 2.1 | 19.7 ± 2.1 |
| R1 | 23.3 ± 4.4 | 34.2 ± 3.2 | 35.9 ± 3.1 |
| R1_crop | 34.2 ± 4.4 | 46.6 ± 3.2 | 49.3 ± 2.4 |
| R2 | 21.5 ± 4.4 | 31.4 ± 3.6 | 33.3 ± 3.0 |
| R2_crop | 26.7 ± 4.1 | 40.3 ± 3.5 | 44.1 ± 3.2 |
| A | 22.8 ± 4.1 | 35.1 ± 3.6 | 37.5 ± 3.0 |
| A_crop | 34.9 ± 4.5 | 51.6 ± 3.3 | 55.2 ± 2.5 |

### E6 (extra): reference models, whole image and animal crop

| Extractor | k = 1 | k = 5 | k = 10 |
|---|---|---|---|
| V2S | 25.0 ± 4.1 | 38.4 ± 2.7 | 42.1 ± 2.2 |
| V2S_crop | 37.9 ± 4.2 | 55.7 ± 3.2 | 59.4 ± 2.5 |
| V2B | 30.4 ± 4.4 | 45.4 ± 2.8 | 48.9 ± 2.2 |
| V2B_crop | 51.3 ± 5.9 | 69.0 ± 2.5 | 71.7 ± 1.8 |
| CLIP | 21.8 ± 3.6 | 32.4 ± 3.7 | 36.6 ± 3.0 |
| CLIP_crop | 29.3 ± 4.9 | 45.3 ± 3.6 | 50.0 ± 3.1 |
| BIO | 25.0 ± 4.1 | 38.2 ± 2.6 | 41.3 ± 2.1 |
| BIO_crop | 31.1 ± 4.5 | 49.0 ± 3.2 | 53.0 ± 2.8 |
| BIO2 | 48.3 ± 5.8 | 64.3 ± 2.6 | 67.2 ± 1.6 |
| BIO2_crop | 62.0 ± 7.5 | 80.3 ± 2.3 | 81.9 ± 1.2 |

### E3 (extra): day/night, กลางวัน/คืน (7 classes, 20 query images per class per cell)

Columns read reference → test. For example, "night→day" means the reference images are night shots and the test images are daytime.

The last four rows are reference models. All other models are in `summary.csv`.

**k = 1 (one-shot)**

| Extractor | day→day | day→night | night→day | night→night |
|---|---|---|---|---|
| H | 13.1 ± 3.6 | 17.7 ± 4.0 | 15.1 ± 3.9 | 17.7 ± 3.6 |
| H_crop | 17.2 ± 3.5 | 15.7 ± 3.5 | 16.4 ± 3.2 | 15.3 ± 3.0 |
| R1 | 29.3 ± 6.6 | 30.0 ± 6.5 | 27.0 ± 7.4 | 25.2 ± 6.2 |
| R1_crop | 50.8 ± 8.1 | 36.3 ± 5.2 | 42.3 ± 8.0 | 31.4 ± 6.4 |
| R2 | 25.7 ± 6.5 | 25.4 ± 6.1 | 20.0 ± 6.2 | 24.4 ± 6.6 |
| R2_crop | 32.8 ± 5.9 | 28.5 ± 5.7 | 26.6 ± 7.0 | 28.0 ± 6.7 |
| A | 26.7 ± 5.8 | 26.1 ± 5.1 | 21.8 ± 7.3 | 25.0 ± 6.6 |
| A_crop | 47.6 ± 7.5 | 37.9 ± 6.0 | 39.9 ± 8.3 | 32.2 ± 6.6 |
| V2B | 37.6 ± 5.9 | 38.8 ± 5.0 | 33.0 ± 6.4 | 34.5 ± 6.6 |
| V2B_crop | 68.9 ± 7.2 | 56.5 ± 6.3 | 60.0 ± 9.0 | 50.2 ± 8.1 |
| BIO2 | 50.8 ± 8.3 | 49.2 ± 7.7 | 48.0 ± 7.7 | 50.8 ± 8.0 |
| BIO2_crop | 74.9 ± 9.4 | 62.8 ± 7.7 | 68.1 ± 10.7 | 61.2 ± 9.6 |

**k = 5**

| Extractor | day→day | day→night | night→day | night→night |
|---|---|---|---|---|
| H | 15.6 ± 3.7 | 25.2 ± 4.9 | 16.4 ± 3.4 | 23.7 ± 4.3 |
| H_crop | 21.6 ± 3.9 | 20.6 ± 3.5 | 19.2 ± 3.7 | 19.4 ± 3.9 |
| R1 | 40.8 ± 5.1 | 38.8 ± 4.9 | 33.6 ± 6.1 | 36.3 ± 5.2 |
| R1_crop | 70.7 ± 4.7 | 48.9 ± 4.1 | 55.7 ± 4.7 | 45.2 ± 4.6 |
| R2 | 36.1 ± 6.3 | 33.5 ± 5.4 | 26.4 ± 6.4 | 33.5 ± 4.9 |
| R2_crop | 50.0 ± 6.3 | 41.8 ± 6.6 | 38.2 ± 6.6 | 41.3 ± 5.3 |
| A | 34.1 ± 5.0 | 35.5 ± 4.5 | 29.4 ± 7.0 | 35.1 ± 6.0 |
| A_crop | 68.1 ± 4.7 | 54.2 ± 4.7 | 56.4 ± 5.8 | 46.4 ± 5.2 |
| V2B | 46.6 ± 4.7 | 49.3 ± 4.3 | 44.8 ± 5.6 | 48.2 ± 4.6 |
| V2B_crop | 85.6 ± 3.0 | 70.2 ± 4.1 | 75.7 ± 4.2 | 67.9 ± 5.1 |
| BIO2 | 65.6 ± 4.3 | 64.1 ± 4.3 | 63.6 ± 3.9 | 67.5 ± 4.5 |
| BIO2_crop | 87.9 ± 2.0 | 75.6 ± 3.3 | 85.9 ± 3.6 | 77.1 ± 3.7 |

Classes used: coyote, deer, rabbit, bobcat, dog, cat, fox. The other four were left out because the data doesn't have both conditions:
- **opossum, raccoon, skunk:** almost never photographed in real daylight. Of 60 daytime-timestamp opossum reference images, only 2 were real daylight shots.
- **squirrel:** never photographed at night.

### E4 (extra): near/far, ใกล้/ไกล (11 classes, 20 query images per class per cell)

**k = 1 (one-shot)**

| Extractor | far→far | far→near | near→far | near→near |
|---|---|---|---|---|
| H | 13.4 ± 3.7 | 13.6 ± 3.9 | 12.3 ± 2.6 | 12.0 ± 3.0 |
| H_crop | 9.8 ± 1.8 | 9.6 ± 1.8 | 9.9 ± 1.5 | 10.2 ± 2.0 |
| R1 | 19.1 ± 4.1 | 20.1 ± 5.4 | 20.3 ± 4.2 | 26.3 ± 5.4 |
| R1_crop | 30.4 ± 5.1 | 31.8 ± 5.4 | 31.3 ± 5.0 | 37.5 ± 5.6 |
| R2 | 18.1 ± 4.5 | 18.3 ± 4.7 | 18.8 ± 3.9 | 22.6 ± 5.1 |
| R2_crop | 24.7 ± 4.3 | 24.8 ± 5.4 | 22.0 ± 4.0 | 28.4 ± 5.6 |
| A | 19.4 ± 4.3 | 18.2 ± 4.7 | 19.5 ± 3.8 | 24.6 ± 4.9 |
| A_crop | 31.6 ± 5.0 | 33.9 ± 6.4 | 32.7 ± 4.9 | 38.7 ± 5.8 |
| V2B | 26.7 ± 4.6 | 30.6 ± 5.3 | 27.5 ± 4.6 | 39.4 ± 5.8 |
| V2B_crop | 47.2 ± 6.0 | 51.3 ± 7.7 | 51.0 ± 5.1 | 57.9 ± 6.1 |
| BIO2 | 42.1 ± 6.0 | 44.8 ± 8.2 | 49.8 ± 5.3 | 59.5 ± 6.8 |
| BIO2_crop | 53.6 ± 7.3 | 58.0 ± 8.5 | 62.6 ± 6.1 | 68.9 ± 6.6 |

**k = 5**

| Extractor | far→far | far→near | near→far | near→near |
|---|---|---|---|---|
| H | 17.7 ± 3.1 | 15.1 ± 2.7 | 18.8 ± 3.2 | 17.5 ± 3.9 |
| H_crop | 14.4 ± 2.3 | 12.5 ± 2.3 | 13.0 ± 2.0 | 14.9 ± 2.5 |
| R1 | 28.6 ± 3.7 | 30.4 ± 4.2 | 28.8 ± 2.9 | 42.5 ± 4.6 |
| R1_crop | 42.5 ± 3.7 | 46.9 ± 3.8 | 43.1 ± 3.4 | 53.8 ± 3.8 |
| R2 | 25.1 ± 3.6 | 25.5 ± 4.4 | 26.1 ± 3.6 | 35.6 ± 4.0 |
| R2_crop | 36.1 ± 4.0 | 36.2 ± 4.3 | 32.4 ± 3.1 | 45.1 ± 4.0 |
| A | 28.0 ± 3.9 | 25.8 ± 4.2 | 27.9 ± 3.6 | 39.3 ± 4.1 |
| A_crop | 46.7 ± 3.9 | 49.5 ± 3.8 | 45.5 ± 3.3 | 56.2 ± 3.8 |
| V2B | 38.9 ± 3.5 | 40.2 ± 3.9 | 38.1 ± 2.8 | 56.3 ± 3.3 |
| V2B_crop | 63.2 ± 2.9 | 68.2 ± 3.6 | 65.5 ± 2.4 | 74.5 ± 2.9 |
| BIO2 | 58.6 ± 3.6 | 65.1 ± 5.4 | 60.0 ± 2.2 | 76.4 ± 2.8 |
| BIO2_crop | 72.1 ± 3.2 | 78.7 ± 4.1 | 73.9 ± 2.3 | 82.8 ± 2.4 |

### Per-class accuracy (k = 5, %)

| Animal | H | R1 | R2 | A | A_crop | V2B | V2B_crop | BIO2 | BIO2_crop |
|---|---|---|---|---|---|---|---|---|---|
| squirrel | 22.2 | 77.6 | 64.0 | 69.1 | 89.0 | 52.2 | 92.2 | 75.2 | 93.2 |
| opossum | 43.9 | 60.8 | 56.6 | 62.0 | 72.0 | 65.7 | 87.7 | 77.9 | 87.3 |
| fox | 18.6 | 52.1 | 36.2 | 51.1 | 54.6 | 61.2 | 63.3 | 73.0 | 73.6 |
| skunk | 12.8 | 32.0 | 29.5 | 36.3 | 57.8 | 59.8 | 72.3 | 82.6 | 80.9 |
| deer | 10.0 | 31.8 | 33.0 | 35.9 | 46.8 | 56.1 | 75.3 | 83.1 | 85.0 |
| raccoon | 14.9 | 26.5 | 31.7 | 34.2 | 43.7 | 46.0 | 57.3 | 72.1 | 72.5 |
| dog | 17.0 | 44.1 | 27.6 | 33.2 | 61.5 | 48.3 | 77.6 | 68.6 | 88.7 |
| coyote | 10.9 | 22.8 | 17.9 | 24.7 | 44.6 | 37.8 | 62.5 | 54.7 | 72.0 |
| rabbit | 22.0 | 8.9 | 20.5 | 18.3 | 31.1 | 20.0 | 55.0 | 31.2 | 79.3 |
| bobcat | 3.8 | 14.2 | 8.7 | 9.3 | 34.5 | 23.6 | 56.3 | 46.2 | 79.8 |
| cat | 14.0 | 9.2 | 12.4 | 8.1 | 31.1 | 28.3 | 59.5 | 42.7 | 71.7 |

Results for k = 1 and 10 are in `runs/main/results/per_class.csv`.

### E5: t-SNE

Each plot shows the candidate test images (PCA to 50 dimensions, then t-SNE with perplexity 30 and seed 0). Stars are the class prototypes built from all reference images. Each whole-image panel is followed by its crop panel. `tsne.py --ext A A_crop V2B V2B_crop` plots a chosen subset.

![t-SNE by species](runs/main/results/tsne_species.png)

![t-SNE by day/night](runs/main/results/tsne_daynight.png)

## 4. Findings

1. **The whole-image features describe the camera more than the animal.** The table shows what each test image's nearest neighbour shares with it (`src/neighbours.py`). With 28 cameras and 11 species, chance would be about 9% for both camera and species.

   | Extractor | Same camera | Same species | Same day/night |
   |---|---|---|---|
   | H | 95% | 54% | 90% |
   | H_crop | 17% | 16% | 65% |
   | R1 | 89% | 66% | 98% |
   | R1_crop | 59% | 72% | 96% |
   | R2 | 93% | 63% | 97% |
   | R2_crop | 69% | 73% | 93% |
   | A | 89% | 63% | 97% |
   | A_crop | 66% | 80% | 94% |
   | V2B | 83% | 72% | 95% |
   | V2B_crop | 59% | 83% | 94% |
   | BIO2 | 80% | 79% | 96% |
   | BIO2_crop | 53% | 85% | 93% |

   - Reference images come from different cameras than the test images, so a whole-image prototype mostly carries the wrong background.
   - Most animals are also small: 9 of 11 classes have a median box under 6% of the image.
   - For the neural models, cropping cuts the same-camera rate from 80–93% to 53–69% and raises the same-species rate.

2. **Cropping to the animal is the biggest improvement.**
   - Every neural model gains 5–21 points one-shot and 10–23 points ten-shot.
   - A: 20.5% → 33.0% one-shot, 38.1% → 56.0% ten-shot.
   - The crops come from the CCT boxes, so they are a best case. On new photos without boxes, an animal detector (for example MegaDetector, which finds "animal" without naming the species) would have to supply them.
   - HOG gets worse with crops. Its whole-image score came mostly from matching backgrounds.

3. **Better pretraining helps, but less than cropping.**
   - At the same ViT-S size, DINOv2 (V2S) beats DINO (A) by 4.5 points one-shot.
   - The larger DINOv2 ViT-B (V2B) adds another 5.4 points.
   - BioCLIP 2 (BIO2) is best: 48.3% one-shot whole image, 62.0% with crops. Its possible overlap with CCT (section 2) makes it an upper reference only.
   - BioCLIP (BIO), trained on biology photos, does no better than V2S. Camera-trap photos look very different from the close-up photos in iNaturalist.

4. **Day and night split the feature space first.** Every whole-image t-SNE panel splits into a day half and a night half before grouping by species.
   - On whole images, night→day is the hardest E3 cell for R2 and A at both k = 1 and k = 5, and for R1 at k = 5.
   - With crops, day→day becomes the easiest cell for every neural model, and the cells with night images fall behind (A_crop at k = 5: day→day 68.1%, night→night 46.4%). Without the background to lean on, grayscale infrared animals are harder to tell apart.

5. **More reference images help a lot.** For A, accuracy goes 20.5% → 34.7% → 38.1% for k = 1 → 5 → 10 (A_crop: 33.0% → 51.5% → 56.0%). The k = 1 std of about 4–7 points shows how much one-shot depends on which reference photo gets picked.

6. **Near animals are easier.** Near→near is the best E4 cell for every neural extractor, whole image or crop (A at k = 5: 39.3% near→near versus about 26–28% in the cells involving far animals).

7. **Extractor ranking (main models):** A ≈ R1 > R2 >> H on whole images. On crops, A_crop leads (51.5% at k = 5, versus 47.5% for R1_crop). The self-supervised ViT matches or beats the label-trained ResNet without any labels.

8. **Lighting alone almost identifies some animals on whole images.**
   - Squirrel (day only) and opossum (mostly night) score highest partly for that reason.
   - Cat and bobcat score lowest, and their mistakes follow the lighting. With A at k = 5 (episode 0), 19 of 50 cats are predicted as squirrel, the main daytime class, and 19 of 50 bobcats as opossum or raccoon, the main night-time classes.
   - Cropping helps a lot, though both stay near the bottom: cat goes from 8.1% to 31.1% and bobcat from 9.3% to 34.5% (A, k = 5).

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
# cut every image to its animal (CCT box) first
.venv/bin/python src/classify.py --images test.csv --ext A --crop
```

- **Input:** a CSV with `file_name` (CCT images; missing ones are downloaded) or `path`, with an optional `label` column, or a folder. For CCT images without a label, the true label is filled in from the CCT metadata.
- **Model:** any extractor ID (H, R1, R2, A, B, C, D, V2S, V2B, CLIP, BIO, BIO2), plus `--ckpt` for a checkpoint.
- **`--crop`:** cuts reference and test images to the animal's CCT box first. Images without a CCT box stay whole, and the `cropped` column says which.
- **Reference images:** by default the same draw for every model (episode 0 in `episodes.json`). `--support` takes your own reference CSV instead, and `--bank` reuses a saved prototype bank.
- **Output:** one row per image with `label`, `pred`, `correct`, `top1`–`top5`, `score1`–`score5`, `ir`, `night`, `hour`, `box_frac`, `near` and `cropped`. The prototype bank is saved alongside as `<name>_bank.npz`.

It prints accuracy split by day/night and near/far. One-shot with DINO ViT-S/16 on the 550 candidate test images:

```
550 images, accuracy 20.2% on 550 labelled
  by day/night: day 20.3% (n=197), night 20.1% (n=353)
  by near/far:  far 18.4% (n=299), near 22.3% (n=251)
```

The same with `--crop`:

```
550 images, accuracy 26.5% on 550 labelled
  by day/night: day 19.8% (n=197), night 30.3% (n=353)
  by near/far:  far 22.4% (n=299), near 31.5% (n=251)
```

These use the single episode-0 draw of reference images. The mean over 100 draws is 33.0% for A_crop; one-shot depends strongly on which reference photo is picked.

The day/night split here does not contradict finding 4. It covers all 11 classes, and the class mix differs between day and night: squirrel is day-only, while opossum, raccoon and skunk are almost all night. E3 compares day and night on the 7 classes seen in both.

**Checked:**
- On those 550 images it gives exactly the same predictions and scores as `predictions_test.csv`, both for A and for A_crop at k = 1.
- It gives the same day/night and near/far labels as `images.csv`.
- It was also tested on a folder of images and on CCT images that weren't downloaded and had no label.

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
| `features/feats_<ID>.npz` | Saved features per extractor, `<ID>_crop` for crops (not in git; regenerate with `src/extract.py`) |
| `results/summary.csv` | Accuracy mean ± std for every extractor, experiment, k and cell |
| `results/per_class.csv` | E1/E2 accuracy per animal |
| `results/predictions_test.csv` | Top-5 predicted names and scores for every test image (episode 0), for person 5's error analysis |
| `results/neighbours.csv` | Nearest-neighbour camera/species check |
| `results/classify_<ID>_k<k>.csv` + `_bank.npz` | Output of `src/classify.py`: predictions and labels per image, and the prototype bank |
| `results/banks/*.npz` | Saved prototype banks; load with `load_bank()` and use with `predict()` |
| `results/tsne_species.png`, `results/tsne_daynight.png` | t-SNE figures |

`test_candidate.csv` is a candidate pool. Person 5 owns the final test set.

## 7. Next steps

1. **Hand `src/classify.py` to person 5.** It covers every model and any test set they choose. Suggest scoring each model both whole and with `--crop`.
2. **Run B (pretrained DoRA), whole and crop.** Download the checkpoint from the DoRA repo, then run `extract.py --ext B --ckpt …` with and without `--crop`. Use the same checkpoint persons 1–2 fine-tune from (100 or 300 epochs), so C vs B shows what fine-tuning adds.
3. **Run C and D, whole and crop,** when persons 1–3 deliver checkpoints. Finding 2 suggests their fine-tuning gains will show more clearly on crops, where the background no longer dominates.
4. **For photos without CCT boxes,** add an animal detector (e.g. MegaDetector) in front of `classify.py --crop`. This is not built.
5. **Also hand to person 5:** `predictions_test.csv`, `per_class.csv`, `summary.csv` and `test_candidate.csv`.

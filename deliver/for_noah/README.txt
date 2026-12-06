FRAMES FOR TASK 2 -- FALLBACK SET, NOT THE ONE TO TRAIN ON
==========================================================
The team decided on 7 Dec 2026 to train on Art's clip bundle, so Task 2 trains
on **Art's** frames (4,258 images, 600 clips), not these. This bundle is the
cap-250 set kept ready in case Art's underperforms or does not arrive; using
both at once would break the C vs A' comparison, because each model must see
the frames of the clips the other trained on.

If the fallback is ever taken, everything below applies.

From Task 1. Everything here was produced by the same code that model C's
trainer reads, so the two models see the same windows of the same clips.

WHAT IS HERE
  frames.tar            the images, as <class>/<clip_id>_f<frame>.jpg
  frames_manifest.csv   species, clip_id, frame_index, file -- provenance
  mammalnet_cap250.csv  the clip manifest these came from
  README.txt            this file

  8 classes, by folder: bobcat cat deer dog fox rabbit raccoon squirrel
  (MammalNet has no coyote, opossum or skunk at any size.)

HOW THEY WERE SAMPLED -- PLEASE DO NOT RESAMPLE
  frame_per_clip      8     frames per window
  step_between_clips  30    FRAMES, not seconds. Our clips are 23-30 fps, so
                            30 is about 1 s between frames, the paper's rate.
  windows_per_clip    4     window starts at np.linspace(0, last_start, 4)
  window span         240 frames = 8 s

  Window starts are DETERMINISTIC, not random. That is the point: model C's
  dataloader computes the same starts from the same clips, so these images are
  exactly the frames C trains on. If you resample, or drop clips, or add frames
  from clips not in the manifest, C and A' stop being comparable and the
  "video method vs image method" result loses its meaning. Tell us first and we
  will re-extract to match.

  Scene cuts: 878 of 4,750 windows straddled a shot change and were dropped,
  because DoRA tracks objects across a window and a cut breaks tracking. The
  frames here are from the 3,872 clean windows.

FAIRNESS, SO THE COMPARISON MEANS SOMETHING
  Match the fine-tuning budget to C's: same init (DINO ImageNet ViT-S/16),
  similar total steps, same image size and batch where you can. If your run is
  much shorter or longer than C's, the comparison measures the budget, not the
  method. Ask us for C's final settings before you start.

IF YOU REMOVE FRAMES WITHOUT AN ANIMAL
  CLAUDE.md section 6 asks for the count. Record how many you dropped and from
  which classes, and send it back so it goes in the report.

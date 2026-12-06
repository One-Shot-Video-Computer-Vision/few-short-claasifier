CLIPS FOR TASK 1 (model C): fine-tune DoRA on this video
========================================================
Art's bundle, which the team chose on 7 Dec 2026, plus the scene-cut file that
Task 1 adds. Verified here before use, not taken on trust.

WHAT IS HERE
  clips_art.tar        758 trimmed MammalNet segments, 11.8 h, 10 classes
  segments.csv         Art's manifest: path, clip, youtube_id, class, segment,
                       start_s, end_s, duration_s, fps, width, height
  scene_cuts_art.csv   ours: per-clip cut positions. Art's repo has no cut
                       detection, so this file does not come with the bundle.
  README.txt           this file

WHAT WAS CHECKED
  fps = 5 on every row of segments.csv, and ffprobe agrees on the files (5/1).
  This matters more than it sounds: see STEP below.
  Length: median 31 s, mean 56 s, min 8.0 s, max 488 s, 11.8 h in total.
  No clip is too short for a window, so none is silently skipped. 51 are
  under 10 s.
  533 source videos; 85 of them contribute more than one segment, so
  segments.csv's `clip` column is the video, not the segment file.
  Scene cuts: 430/758 clips (57%) have none, mean 3.62 per minute, and 597 of
  2,999 windows (20%) straddle one -- denser than our own clips' 16%, as short
  edited YouTube segments would suggest. Dropping those leaves 2,402 clean
  windows, which is 150 steps per epoch at batch 16.

SETTINGS THAT MUST NOT DRIFT
  --step_between_clips  5    FRAMES, not seconds. These clips are 5 fps
                             (ffprobe confirms it), so 5 gives the paper's one
                             frame per second. Derive this from the clips' own
                             fps, never carry a value over from another clip
                             set: too large and the clip is skipped, which is
                             loud and obvious; too small and the 8 frames land
                             a fraction of a second apart, a window of
                             near-identical images whose loss still falls with
                             nothing to warn you.
  --frame_per_clip      8
  --windows_per_clip    4    2,402 clean windows; 20 epochs = 3,000 steps
  --arch                vit_small   upstream defaults to vit_base
  --warmup_epochs       2    must be < epochs; upstream's default of 10 crashes
                             a short run before step 1
  --cuts_csv            scene_cuts_art.csv

INITIALISATION -- NOT THE PUBLISHED DoRA CHECKPOINT
  All four released DoRA backbones are HTTP 404 as of 7 Dec 2026, re-checked:
  the files are gone, not rate-limited, and there is no HuggingFace mirror. So
  the 100- vs 300-epoch choice does not exist. Both C and A' start from DINO
  ImageNet ViT-S/16 instead, which is also a cleaner comparison: same init,
  same data, only the method differs.

FRAMES FOR TASK 2
  Use Art's own frame bundle (mammalnet_frames_full/, 4,258 images). They come
  from these same segments -- 98% of frames fall inside one -- at 8 positions
  per video rather than at the window starts DoRA reads. That is a difference
  in sampling pattern, not in source data, and matching steps is what the
  comparison requires.

RUN IT
  notebooks/finetune_colab.ipynb, with DATASET = 'art'. Put clips_art.tar on
  Drive, untar to Colab local disk (not the Drive mount -- seeking video over
  FUSE is far too slow), and keep --output_dir on Drive so a disconnect cannot
  lose the run.

WHEN IT FINISHES
  scripts/export_backbone.py turns checkpoint.pth into an 85 MB backbone and
  refuses to write a file that would not load into a fresh ViT-S/16. Hand that
  to person 4: src/extract.py --ext C --ckpt <file>

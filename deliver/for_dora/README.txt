CLIPS FOR TASK 1 (model C): fine-tune DoRA on this video
========================================================
WHAT IS HERE
  clips.tar               1,408 trimmed MammalNet segments, 47.1 h, 8 species
  scene_cuts_cap250.csv   per-clip cut positions; the dataloader drops the
                          windows that straddle one
  mammalnet_cap250.csv    the manifest: clip_id, youtube id, segment, seconds
  README.txt              this file

  Built by scripts/build_mammalnet_manifest.py --max-clips-per-species 250
  (longest clip first, deterministic) and downloaded with
  scripts/download_mammalnet_clips.py. 11% of the manifest was lost to deleted
  YouTube videos, which is why 1,408 and not 1,590.

SETTINGS THAT MUST NOT DRIFT
  --frame_per_clip        8
  --step_between_clips    30   FRAMES. Our clips are 23-30 fps, so this is
                               about 1 s between frames. Art's clips are 5 fps
                               and need 5 instead -- never copy this number
                               across clip sets. Too small and the 8 frames are
                               nearly the same image: the loss still falls and
                               the model learns nothing.
  --windows_per_clip      4    3,872 clean windows -> ~242 steps/epoch at
                               batch 16; 8 epochs is ~1,900 steps
  --arch                  vit_small   upstream defaults to vit_base
  --warmup_epochs         1    must be < epochs; upstream's default of 10
                               crashes a short run before step 1
  --cuts_csv              scene_cuts_cap250.csv

  Changing windows_per_clip changes which frames exist, so Task 2's frame set
  would have to be re-extracted to match. Decide before anyone trains.

RUN IT
  See notebooks/finetune_colab.ipynb in the repo. Put clips.tar on Drive, untar
  to Colab local disk (not the Drive mount -- video seeking over FUSE is far too
  slow), and keep --output_dir on Drive so a disconnect cannot lose the run.

WHEN IT FINISHES
  scripts/export_backbone.py turns checkpoint.pth into an 85 MB backbone and
  refuses to write a file that would not load into a fresh ViT-S/16. Hand that
  file to person 4: src/extract.py --ext C --ckpt <file>

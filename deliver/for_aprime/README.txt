FRAMES FOR MODEL A'  (Task 2: DINO fine-tuned on the same data as model C)
==========================================================================
Prepared 8 Dec 2026 by Task 1. This is Art's frame bundle, repacked for a
one-command Colab run. It is the set the team settled on 7 Dec 2026.

WHAT IS HERE
  frames_art.tar   139 MB, 4,286 JPEGs, already laid out for ImageFolder as
                   <class>/<youtube_id>_f<NN>.jpg
  README.txt       this file

  10 classes: bobcat 359, cat 28, coyote_proxy 293, deer 712, dog 736,
  fox 496, rabbit_proxy 110, raccoon 339, rodent 511, squirrel 702.
  coyote_proxy is WOLF and rabbit_proxy is HARE -- MammalNet has neither
  coyote nor rabbit. Whoever writes this up must say so.

  The class folders exist only because torchvision's ImageFolder wants them.
  DINO is self-supervised and never reads the label.

WHY A' EXISTS AND WHY IT MUST MATCH
  Model C (DoRA on video) scored BELOW model A (no fine-tuning at all) in every
  configuration tried: -14.5 pp at worst, -3.0 pp after two fixes. Four things
  differ between A and C at once -- data, method, a random projection head, and
  the update budget -- so "video fine-tuning hurts" is not yet supportable.

  A' holds three of the four fixed and varies only the METHOD. It is the only
  experiment that licenses a claim about video. If A' degrades by about as much
  as C, the finding is about the data; if A' holds up, the finding is that
  DoRA's video objective loses to an image objective on identical data.

  So every setting below is chosen to match model C, not to be good DINO.

RUN IT LIKE THIS
  python scripts/patch_dino.py --dino-dir /content/dino   # 4 edits, idempotent

  python main_dino.py \
    --arch vit_small --patch_size 16 \
    --data_path /content/frames_art \
    --pretrained_weights .../A_dino_imagenet.pth \
    --batch_size_per_gpu 8 --epochs 11 \
    --warmup_epochs 1 --warmup_teacher_temp_epochs 2 \
    --lr 0.0005 --min_lr 1e-6 \
    --out_dim 65536 --norm_last_layer false --use_fp16 true \
    --local_crops_number 6 --local_crops_size 112 \
    --freeze_last_layer 1 --saveckp_freq 2 --num_workers 8 \
    --output_dir <on Google Drive, not /content>

WHY EACH NUMBER
  batch 8                 C's batch. DINO could afford far more, but batch
                          feeds the linear scaling rule, so changing it
                          changes the effective lr and breaks the match.
  epochs 11               4,286 frames / 8 = 535 steps per epoch (drop_last),
                          x 11 = 5,885 steps against C's 6,000. 98% match.
  lr 0.0005               main_dino.py line 239 applies the same linear
                          scaling rule DoRA does, so the PEAK lr is
                          0.0005 x 8 / 256 = 1.5625e-5, identical to C's.
                          The printed 0.0005 is 32x the real peak.
  warmup_epochs 1         C used 2 of 20 (10%); 1 of 11 is 9%. The upstream
                          default is 10, which on an 11-epoch run would spend
                          most of training in warmup, and on a shorter run
                          crashes outright on an assert.
  out_dim 65536,          C's head settings. The released weights are
  norm_last_layer false   backbone-only, so A's head starts RANDOM here just
                          as it does for C. That is deliberate: the random
                          head is one of C's four confounds and A' only
                          removes it as a confound by sharing it.
  use_fp16 true           C had no choice (a T4 OOMs in fp32 at batch 16).
                          DINO could run fp32 in ~2 GB, but then C vs A' would
                          differ in precision as well as in method, and DINO's
                          own help text admits fp16 costs a "slight decay" --
                          the confound would favour A', which is the point of
                          the comparison.
  local_crops_number 6    C's number, and the paper's.
  local_crops_size 112    DINO hard-codes 96, DoRA hard-codes 112. The patch
                          adds the flag; 112 matches C. Not part of either
                          method, so there is no reason to leave it differing.
  saveckp_freq 2          Gives epochs 0,2,4,6,8,10 for the k-NN curve. Full
                          checkpoints are ~430 MB each, so 1 would write
                          ~4.7 GB to Drive.
  output_dir on Drive     Colab wipes /content when the session drops, and
                          resume reads <output_dir>/checkpoint.pth.

WHAT CANNOT BE MATCHED, AND SHOULD NOT BE
  Frames per sample  C sees 8 frames, A' sees 1 image. That IS the method.
  Global crops       DINO makes 2; DoRA makes 1 and then MOT turns it into 3
                     masked views, one per discovered object. Also the method.
  Tokens per sample  A' 694, C 7,128. So A' is ~10x lighter: expect ~2-3 GiB
                     and roughly 20-40 min on a T4, against C's 2.7 h.

COMPARING THE RESULTS
  Compare at matched STEPS, not matched epochs:
    A'@0  =   535 steps ~ C@1      A'@6  = 3,745 steps ~ C@11
    A'@2  = 1,605 steps ~ C@4      A'@8  = 4,815 steps ~ C@15
    A'@4  = 2,675 steps ~ C@8      A'@10 = 5,885 steps ~ C@19

  Rank checkpoints with scripts/knn_sanity.py on the VALIDATION cameras only
  (never the test set). Model A scores macro 33.6% at k=10 there, and that is
  the bar both C and A' are measured against.

IF YOU DROP FRAMES WITHOUT AN ANIMAL
  CLAUDE.md section 6 asks for the count. Record how many and from which
  classes and send it back, because it goes in the report -- and tell us,
  because dropping frames breaks the match with C unless C is retrained too.

==========================================================================
SECOND BUNDLE: frames_div.tar -- the data-diversity test (8 Dec 2026)
==========================================================================
  frames_div.tar   448 MB, 11,256 JPEGs from 1,407 clips, same ImageFolder
                   layout, 8 species

WHY A SECOND BUNDLE
  A' (on frames_art.tar) collapsed harder than any DoRA run: effective rank
  6.7 against model A's 28.9, and 17.1% k-NN macro against A's 33.6%. With the
  clip-identity shortcut refuted, the fine-tuning DATA is the only named
  suspect left. This bundle tests it by changing ONE thing: the number of
  distinct scenes.

                        frames_art.tar      frames_div.tar
  distinct clips        600                 1,407   <-- 2.35x, the one factor
  frames                4,286               11,256
  frames per clip       7.1                 8.0     <-- matched
  short side (median)   288                 288     <-- matched
  KB per file           38                  40      <-- matched

  Only 202 of 1,350 YouTube videos overlap between the two bundles (15%), so
  these are new scenes, not the same ones sampled more densely.

RUN IT WITH --epochs 11, NOT 4
  11,256 / 8 = 1,407 steps per epoch. 4 epochs would be the matching 5,632-step
  budget, but --warmup_epochs 1 would then be 25% of training against A's 9.1%,
  and a longer warmup means a smaller total update, which would make this
  bundle look better for a reason that has nothing to do with the data. At 11
  epochs the warmup is 1,407/15,477 = 9.09%, identical to A'. Compare at epoch
  2 (4,221 steps) and epoch 4 (7,035), which bracket A's final 5,885.

  Everything else is unchanged from the A' command above.

NO --cuts_csv, AND THAT IS CORRECT
  The cut filter exists because DoRA tracks objects across the frames of a
  window and a shot change breaks the tracking. DINO sees one image at a time
  and never relates two frames, so a cut inside a window means nothing to it.

CONFOUNDS THAT REMAIN, FOR THE REPORT
  - 8 species here against Art's 10: no wolf (coyote_proxy) and no rodent.
  - windows_per_clip 1 puts the window at frame 0, so this bundle samples the
    first 8 s of every segment, while Art's 8-per-video spread covers more of
    each clip.

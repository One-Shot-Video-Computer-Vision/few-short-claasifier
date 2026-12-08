#!/bin/bash
# Runs on the Colab VM. Usage:
#   bash train.sh s1 <run>                 stage 1 (LP): head only, whole backbone frozen
#   bash train.sh s2 <run> <s1run> [extra]  stage 2 (FT): blocks 9-11 + head, from <s1run>
# Every flag below is the CLAUDE.md section 3/4 config; [extra] is the ONE factor a run changes.
# Output and log go to Drive, so a dropped session loses nothing.
set -euo pipefail
STAGE=$1; RUN=$2
DRIVE=${OUTROOT:-/content/drive/MyDrive/cv}; REPO=/content/repo; DINO=${DINO_DIR:-/content/dino}
OUT=$DRIVE/runs/$RUN
if [ -e "$OUT/checkpoint.pth" ] && [ "${RESUME:-0}" != 1 ]; then
  echo "$OUT already has a checkpoint; same dir would RESUME it. Set RESUME=1 if that is intended." >&2; exit 1
fi
mkdir -p "$OUT"

COMMON="--arch vit_small --patch_size 16 --data_path /content/frames --output_dir $OUT
  --grayscale_prob 0.6 --warmup_epochs 1 --batch_size_per_gpu 8 --lr 0.0005
  --out_dim 65536 --norm_last_layer false --local_crops_number 6 --local_crops_size 112
  --use_fp16 true --num_workers 8"

cd $DINO
if [ "$STAGE" = s1 ]; then
  CMD="torchrun --nproc_per_node=1 main_dino.py $COMMON
    --pretrained_weights $REPO/checkpoints/A_dino_imagenet.pth
    --freeze_blocks 12 --freeze_last_layer 0
    --epochs 5 --warmup_teacher_temp_epochs 1 --saveckp_freq 10"
else
  S1=$DRIVE/runs/$3/checkpoint.pth
  [ -e "$S1" ] || { echo "no stage-1 checkpoint at $S1" >&2; exit 1; }
  CMD="torchrun --nproc_per_node=1 main_dino.py $COMMON
    --init_from $S1 --freeze_blocks 9
    --epochs 11 --warmup_teacher_temp_epochs 2 --saveckp_freq 1 ${4:-}"
fi
echo "$CMD" | tee "$OUT/cmd.txt"
$CMD 2>&1 | tee -a "$OUT/train.log"
echo "DONE $RUN" | tee -a "$OUT/train.log"

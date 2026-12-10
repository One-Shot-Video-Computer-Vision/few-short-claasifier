#!/usr/bin/env bash
# Rerun the Task 3 evaluation end to end: packages, weights, data, features, experiments,
# figures, and a zip of the results. Made for a Colab A100; works on any machine.
# Finished steps are skipped, so after a disconnect just run it again.
#
#   bash run_all.sh                                             # best 4 models, whole image + animal crop
#   WEIGHTS=/content/drive/MyDrive/fsc_weights bash run_all.sh  # saved weights from Drive, no model downloads
#   EXTS="A V2B" bash run_all.sh                                # choose the models
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-python}
EXTS=${EXTS:-"A V2S V2B BIO2"}  # the best 4 on the animal crop, see REPORT.md
BATCH=${BATCH:-128}
WORKERS=${WORKERS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu)}
step() { echo; echo "== $* ($(date +%H:%M:%S))"; }
get() { [ -f "$2" ] || { curl -fsSL "$1" -o "$2.part" && mv "$2.part" "$2"; }; }  # url, file

step "1/6 Python packages"
[ -n "${SKIP_PIP:-}" ] || $PY -m pip install -q -r requirements.txt
$PY -c "import torch; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none (CPU/MPS)')"

step "2/6 Model weights"
if [ -n "${WEIGHTS:-}" ]; then
  mkdir -p checkpoints
  cp -Rn "$WEIGHTS"/. checkpoints/  # -n: files copied on an earlier run are kept
  if command -v sha256sum >/dev/null; then (cd checkpoints && sha256sum -c ../weights.sha256)
  else (cd checkpoints && shasum -a 256 -c ../weights.sha256); fi
else
  echo "no WEIGHTS folder given: weights download from their official sources"
fi

step "3/6 CCT metadata"
M=https://storage.googleapis.com/public-datasets-lila/caltechcameratraps
mkdir -p data/meta
if [ ! -f data/meta/caltech_images_20210113.json ]; then
  get $M/labels/caltech_camera_traps.json.zip data/meta/cct.zip
  unzip -qo data/meta/cct.zip -d data/meta && rm data/meta/cct.zip
fi
get $M/labels/caltech_bboxes_20200316.json data/meta/caltech_bboxes_20200316.json
get $M/CaltechCameraTrapsSplits_v0.json data/meta/CaltechCameraTrapsSplits_v0.json

step "4/6 Images: 3,337 listed in runs/main/images.csv, about 1.2 GB"
$PY src/download.py --workers 32 || $PY src/download.py --workers 8  # second pass retries failures

step "5/6 Features: $EXTS, whole image and animal crop"
for E in $EXTS; do
  for C in "" _crop; do
    if [ -f "runs/main/features/feats_$E$C.npz" ]; then echo "feats_$E$C: already done"; continue; fi
    $PY src/extract.py --ext "$E" ${C:+--crop} --batch "$BATCH" --workers "$WORKERS"
  done
done

step "6/6 Experiments, t-SNE, nearest neighbours"
$PY src/run_experiments.py
$PY src/tsne.py
$PY src/neighbours.py

rm -f task3_results.zip
zip -qr task3_results.zip runs/main/results runs/main/images.csv runs/main/episodes.json
step "done: task3_results.zip"

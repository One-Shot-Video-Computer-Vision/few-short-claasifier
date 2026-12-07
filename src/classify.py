"""Predict the animal in any set of images with any extractor, and tag each image day/night and near/far.

This is the tool for Task 4 (person 5): images in, animal names out. It runs the whole chain
with no training: reference images -> prototypes; each new image -> features -> cosine
similarity with every prototype -> the most similar prototype is the answer.

    # one-shot with DINO ViT-S/16 on a CSV of test images
    python src/classify.py --images runs/main/test_candidate.csv --ext A
    # pretrained DoRA, 5 reference images per class
    python src/classify.py --images test.csv --ext B --ckpt checkpoints/dora_venice_100ep.pth --k 5
    # a folder of images (a subfolder named after a species gives the true label)
    python src/classify.py --images my_photos/ --ext A
    # cut every image to its animal first (needs a CCT box; much more accurate)
    python src/classify.py --images test.csv --ext A --crop

--images
    A CSV with `file_name` (a CCT file name; missing images are downloaded into data/images/)
    or `path` (any image file), and an optional `label` column. Or a folder of images.
    For CCT images without a label, the true label is filled in from the CCT metadata.
Reference images (prototypes)
    Default: the episode-0 draw for --k from runs/main/episodes.json. These are the same
    reference images behind results/predictions_test.csv, so every model gets the same references.
    --support CSV: use every row of that CSV (file_name or path, plus label) instead.
    --bank: reuse a prototype bank saved by an earlier run with the same extractor (and --crop setting).
--crop
    Cut each image (reference and new) to its animal before extracting features: the largest
    CCT box plus a 15% margin. Images without a CCT box (e.g. not from CCT) stay whole; the
    `cropped` column says which. For new photos the box would have to come from a detector.
Output CSV, one row per image (default runs/main/results/classify_<ext>_k<k>.csv):
    path, file_name, label, pred, correct, top1-5, score1-5,
    chroma, ir (no colour, i.e. infrared), night (ir or a night-time hour),
    hour, box_frac, near (largest CCT box >= the class median; empty when unknown), cropped
The prototype bank is saved next to the output as <name>_bank.npz.
"""
import argparse
import concurrent.futures as cf
import json
from pathlib import Path

import numpy as np
import pandas as pd

from check_night import IR_THRESHOLD, chroma
from common import CLASSES, CROP, EXTRACTORS, IMAGES, META, ext_name, load_index, run_dir
from download import fetch
from extract import extract_paths, load_extractor
from protonet import build_prototypes, load_bank, predict, save_bank

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def read_images(src):
    """DataFrame with `path`, `file_name` and `label` ('' when unknown)."""
    src = Path(src)
    if src.is_dir():
        paths = sorted(p for p in src.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
        df = pd.DataFrame(dict(path=[str(p) for p in paths],
                               label=[p.parent.name if p.parent.name in CLASSES else "" for p in paths]))
    else:
        df = pd.read_csv(src)
        if "path" not in df:
            if "file_name" not in df:
                raise SystemExit(f"{src} needs a `path` or `file_name` column")
            download_missing(df.file_name)
            df["path"] = [str(IMAGES / f) for f in df.file_name]
        if "label" not in df:
            df["label"] = ""
    if df.empty:
        raise SystemExit(f"no images found in {src}")
    df["label"] = df.label.fillna("").astype(str)
    df["file_name"] = [Path(p).name for p in df.path]
    return df[["path", "file_name", "label"]].reset_index(drop=True)


def download_missing(file_names):
    missing = [f for f in file_names if not (IMAGES / f).exists()]
    if not missing:
        return
    print(f"downloading {len(missing)} CCT images")
    IMAGES.mkdir(parents=True, exist_ok=True)
    with cf.ThreadPoolExecutor(16) as pool:
        failed = [f for f, r in zip(missing, pool.map(fetch, missing)) if r.startswith("failed")]
    if failed:
        raise SystemExit(f"could not download {len(failed)} images, e.g. {failed[:3]}")


def reference_images(args):
    """The images whose features become the prototypes."""
    if args.support:
        ref = read_images(args.support)
        if (ref.label == "").any():
            raise SystemExit("--support needs a label for every image")
        return ref
    index = load_index("main").set_index("image_id")
    episodes = json.load(open(run_dir("main") / "episodes.json"))
    picks = episodes["E12"]["support"][str(args.k)][0]  # episode 0: one list of image ids per class
    rows = index.loc[[i for class_ids in picks for i in class_ids]]
    download_missing(rows.file_name)  # a fresh clone has no images yet
    return pd.DataFrame(dict(path=[str(IMAGES / f) for f in rows.file_name],
                             file_name=rows.file_name.to_numpy(), label=rows.label.to_numpy()))


def tag(df):
    """Day/night from the pixels (plus the capture hour for CCT images), near/far from the CCT box."""
    df["chroma"] = [round(chroma(p), 3) for p in df.path]
    df["ir"] = df.chroma < IR_THRESHOLD
    df["night"], df["hour"], df["box_frac"], df["near"] = df.ir, np.nan, np.nan, pd.NA
    if not (META / "caltech_images_20210113.json").exists():
        print("no CCT metadata in data/meta/: night = no colour only, near/far left empty")
        return df

    from cct import image_table, near_threshold
    meta = image_table().set_index("file_name")
    known = df.file_name.isin(meta.index)
    m = meta.reindex(df.file_name)
    # Fill missing true labels from CCT when the image holds exactly one known species.
    fill = (df.label == "") & m.labels.isin(CLASSES).to_numpy()
    df.loc[fill, "label"] = m.labels.to_numpy()[fill]
    df["hour"] = m.hour.to_numpy()
    df["night"] = df.ir | m.night_hour.fillna(False).astype(bool).to_numpy()
    df["box_frac"] = m.box_frac.to_numpy()
    threshold = df.label.map(near_threshold())
    has = df.box_frac.notna() & threshold.notna()
    df["near"] = pd.Series(pd.NA, index=df.index, dtype="boolean")
    df.loc[has, "near"] = df.box_frac[has] >= threshold[has]
    print(f"{known.sum()} of {len(df)} images found in the CCT metadata, {fill.sum()} labels filled in, "
          f"{has.sum()} with a near/far tag")
    return df


def crop_boxes(df):
    """Largest CCT box per image, NaN where the image has none."""
    if not (META / "caltech_images_20210113.json").exists():
        raise SystemExit("--crop needs the CCT metadata in data/meta/ (see README, Setup)")
    from cct import boxes_for
    return boxes_for(df.file_name)


def breakdown(df, col, names):
    parts = []
    for value, name in names.items():
        sel = df[df.correct.notna() & (df[col] == value)]
        if len(sel):
            parts.append(f"{name} {100 * sel.correct.astype(bool).mean():.1f}% (n={len(sel)})")
    return ", ".join(parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="CSV (file_name or path, optional label) or a folder")
    ap.add_argument("--ext", required=True, choices=list(EXTRACTORS))
    ap.add_argument("--ckpt", help="checkpoint path for B, B300, C, D")
    ap.add_argument("--k", type=int, default=1, choices=[1, 5, 10], help="reference images per class")
    ap.add_argument("--support", help="CSV of your own reference images (file_name or path, label)")
    ap.add_argument("--bank", help="reuse a saved prototype bank instead of reference images")
    ap.add_argument("--crop", action="store_true", help="cut each image to its animal (CCT box) first")
    ap.add_argument("--out", help="output CSV")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    images = read_images(args.images)
    model, device = load_extractor(args.ext, args.ckpt)
    ext = args.ext + (CROP if args.crop else "")

    if args.bank:
        protos, classes, center = load_bank(args.bank)
        source = f"bank {args.bank}"
    else:
        ref = reference_images(args)
        classes = [c for c in CLASSES if c in set(ref.label)] + sorted(set(ref.label) - set(CLASSES))
        ref_boxes = crop_boxes(ref) if args.crop else None
        if ref_boxes is not None and np.isnan(ref_boxes).any():
            print(f"{np.isnan(ref_boxes).any(1).sum()} reference images have no CCT box and stay whole")
        ref_feats = extract_paths(ref.path, model, device, args.batch, args.workers, desc="reference images",
                                  boxes=ref_boxes)
        protos, center = build_prototypes(ref_feats, ref.label, classes), None
        source = f"{len(ref)} reference images"

    boxes = crop_boxes(images) if args.crop else None
    feats = extract_paths(images.path, model, device, args.batch, args.workers, desc="images", boxes=boxes)
    topk = min(5, len(classes))
    names, scores = predict(feats, protos, classes, topk=topk, center=center)

    df = tag(images.copy())
    df["cropped"] = False if boxes is None else ~np.isnan(boxes).any(1)
    df["pred"] = names[:, 0]
    df["correct"] = pd.Series(pd.NA, index=df.index, dtype="boolean")
    labelled = df.label != ""
    df.loc[labelled, "correct"] = df.pred[labelled] == df.label[labelled]
    for j in range(topk):
        df[f"top{j + 1}"] = names[:, j]
        df[f"score{j + 1}"] = scores[:, j].round(4)
    cols = ["path", "file_name", "label", "pred", "correct"] + [f"top{j + 1}" for j in range(topk)] \
        + [f"score{j + 1}" for j in range(topk)] + ["chroma", "ir", "night", "hour", "box_frac", "near", "cropped"]

    name = f"classify_{ext}_" + ("custom" if args.support or args.bank else f"k{args.k}")
    out = Path(args.out) if args.out else run_dir("main") / "results" / f"{name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df[cols].to_csv(out, index=False)
    if not args.bank:
        save_bank(out.with_name(out.stem + "_bank.npz"), protos, classes)

    print(f"\n{ext} ({ext_name(ext)}): {len(classes)} prototypes from {source}")
    if args.crop:
        print(f"{df.cropped.sum()} of {len(df)} images cut to their animal box, the rest kept whole")
        if not df.cropped.all():
            print("  whole images are compared with prototypes built from crops; expect them to score lower")
    if labelled.any():
        acc = df.correct[labelled].astype(bool).mean()
        print(f"{len(df)} images, accuracy {100 * acc:.1f}% on {labelled.sum()} labelled")
        print("  by day/night:", breakdown(df, "night", {False: "day", True: "night"}))
        print("  by near/far: ", breakdown(df, "near", {False: "far", True: "near"}))
    else:
        print(f"{len(df)} images, no labels to score")
    print(f"-> {out}")


if __name__ == "__main__":
    main()

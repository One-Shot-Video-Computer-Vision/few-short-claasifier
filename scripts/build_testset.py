#!/usr/bin/env python
"""Build the locked Caltech Camera Traps test set (Task 4).

Guarantees, all asserted at the end:
  * references, queries and validation come from DISJOINT camera sets, per species
  * therefore no sequence and no image can appear in two splits
  * exactly one image per sequence (the middle frame)
  * single-label images only
Everything is driven by --seed, so the split is reproducible and the output
manifests are safe to commit to Git.
"""
import argparse, csv, json, os, random
from collections import defaultdict

CLASSES = ["coyote", "deer", "rabbit", "opossum", "raccoon", "bobcat",
           "dog", "squirrel", "cat", "skunk", "fox"]
IMG_URL = ("https://storage.googleapis.com/public-datasets-lila/"
           "caltech-unzipped/cct_images/{file_name}")


def hour_of(ts):
    try:
        return int(str(ts)[11:13])
    except (ValueError, TypeError):
        return None


def is_night(ts):
    h = hour_of(ts)
    return None if h is None else (h >= 18 or h < 6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--queries-per-class", type=int, default=300)
    ap.add_argument("--ref-candidates-per-class", type=int, default=30)
    ap.add_argument("--val-per-class", type=int, default=150)
    ap.add_argument("--val-camera-frac", type=float, default=0.15)
    ap.add_argument("--ref-camera-frac", type=float, default=0.33,
                    help="fraction of the NON-validation cameras used for references")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    data = json.load(open(args.labels, encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in data["categories"]}
    name2id = {v: k for k, v in cats.items()}
    images = {i["id"]: i for i in data["images"]}

    # ---- single-label images only -------------------------------------------
    labels = defaultdict(set)
    for a in data["annotations"]:
        labels[a["image_id"]].add(a["category_id"])
    keep_ids = {name2id[c] for c in CLASSES}

    # species -> camera -> seq_id -> [image records]
    tree = {c: defaultdict(lambda: defaultdict(list)) for c in CLASSES}
    for img_id, cset in labels.items():
        if len(cset) != 1:
            continue
        cid = next(iter(cset))
        if cid not in keep_ids:
            continue
        im = images.get(img_id)
        if im is None or not im.get("file_name"):
            continue
        tree[cats[cid]][str(im["location"])][im["seq_id"]].append(im)

    rng = random.Random(args.seed)
    split_cameras, rows = {}, []

    print(f"{'class':10s}{'cams':>6s}{'val_c':>6s}{'ref_c':>6s}{'qry_c':>6s}"
          f"{'queries':>9s}{'refs':>6s}{'val':>6s}{'q_night%':>9s}")
    for sp in CLASSES:
        cams = sorted(tree[sp])
        rng.shuffle(cams)
        n_val = max(1, round(len(cams) * args.val_camera_frac))
        val_c = cams[:n_val]
        rest = cams[n_val:]
        n_ref = max(1, round(len(rest) * args.ref_camera_frac))
        ref_c, qry_c = rest[:n_ref], rest[n_ref:]
        split_cameras[sp] = {"validation": sorted(val_c),
                             "reference": sorted(ref_c),
                             "query": sorted(qry_c)}

        def one_per_sequence(camera_list):
            """One image per sequence: the middle frame, by frame_num."""
            out = []
            for cam in camera_list:
                for seq, frames in tree[sp][cam].items():
                    fr = sorted(frames, key=lambda x: (x.get("frame_num") or 0, x["id"]))
                    out.append(fr[len(fr) // 2])
            out.sort(key=lambda x: x["id"])        # deterministic before sampling
            return out

        def emit(split, pool, n, daytime_only=False):
            cand = pool
            if daytime_only:
                cand = [im for im in pool if is_night(im.get("date_captured")) is False]
            picked = cand if n <= 0 or n >= len(cand) else rng.sample(cand, n)
            picked.sort(key=lambda x: x["id"])
            for im in picked:
                night = is_night(im.get("date_captured"))
                rows.append(dict(
                    split=split, species=sp, image_id=im["id"],
                    file_name=im["file_name"], location=str(im["location"]),
                    seq_id=im["seq_id"], frame_num=im.get("frame_num"),
                    date_captured=im.get("date_captured", ""),
                    hour=hour_of(im.get("date_captured")),
                    night_by_time={True: 1, False: 0, None: ""}[night],
                    width=im.get("width"), height=im.get("height"),
                    url=IMG_URL.format(file_name=im["file_name"]),
                ))
            return len(picked)

        n_q = emit("query", one_per_sequence(qry_c), args.queries_per_class)
        n_r = emit("reference_candidate", one_per_sequence(ref_c),
                   args.ref_candidates_per_class, daytime_only=True)
        n_v = emit("validation", one_per_sequence(val_c), args.val_per_class)

        qn = [r for r in rows if r["split"] == "query" and r["species"] == sp]
        pct = 100 * sum(1 for r in qn if r["night_by_time"] == 1) / max(1, len(qn))
        print(f"{sp:10s}{len(cams):6d}{len(val_c):6d}{len(ref_c):6d}{len(qry_c):6d}"
              f"{n_q:9d}{n_r:6d}{n_v:6d}{pct:9.0f}")

    # ---- leakage asserts ----------------------------------------------------
    for sp, g in split_cameras.items():
        a, b, c = set(g["validation"]), set(g["reference"]), set(g["query"])
        assert not (a & b) and not (a & c) and not (b & c), f"camera overlap in {sp}"
    by_split = defaultdict(set)
    for r in rows:
        by_split[r["split"]].add(r["seq_id"])
    assert not (by_split["query"] & by_split["reference_candidate"]), "sequence leak ref/query"
    assert not (by_split["query"] & by_split["validation"]), "sequence leak val/query"
    assert not (by_split["reference_candidate"] & by_split["validation"]), "sequence leak val/ref"
    ids = [r["image_id"] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate image across splits"
    seqs = defaultdict(int)
    for r in rows:
        seqs[r["seq_id"]] += 1
    assert max(seqs.values()) == 1, "more than one image from a sequence"
    print("\nleakage asserts: PASSED "
          "(cameras disjoint, sequences disjoint, 1 image/sequence, no dup images)")

    fields = list(rows[0].keys())
    man = os.path.join(args.out_dir, "testset_manifest.csv")
    with open(man, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader(); w.writerows(rows)
    sc = os.path.join(args.out_dir, "testset_cameras.json")
    json.dump({"seed": args.seed, "classes": CLASSES,
               "params": {k: v for k, v in vars(args).items() if k != "labels"},
               "cameras": split_cameras}, open(sc, "w"), indent=1)
    print(f"wrote {man} ({len(rows)} rows)\nwrote {sc}")


if __name__ == "__main__":
    main()

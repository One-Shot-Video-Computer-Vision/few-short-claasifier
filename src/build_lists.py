"""Step 1: choose the images for Task 3 from the CCT metadata (no image download).

Keeps images that contain exactly one of the 11 classes and have a bounding box,
one frame per burst (seq_id). Support images come from train locations, all query
images from val locations (recommended CCT split, no shared cameras).

Writes runs/<run>/images.csv (one row per image, with role flags) and one CSV per
role for sharing with the team.
"""
import argparse
import collections

from cct import image_table, near_threshold
from common import CLASSES, ROLES, run_dir


def load_candidates():
    df = image_table()
    df = df[df.labels.isin(CLASSES) & df.box_frac.notna()].rename(columns={"labels": "label"})
    df = df[["image_id", "file_name", "label", "split", "location", "seq_id", "date_captured",
             "box_frac", "hour", "night_hour"]].copy()

    # Near/far: split at each class's median box size over all boxed images.
    df["near"] = df.box_frac >= df.label.map(near_threshold())
    df = df[df.split.notna() & df.hour.notna()]

    # One frame per burst, chosen at random.
    cols = ["image_id", "file_name", "label", "split", "location", "seq_id", "date_captured",
            "box_frac", "near", "night_hour"]
    return df[cols].sample(frac=1, random_state=0).drop_duplicates("seq_id")


def sample(df, n, seed):
    return df.sample(n=min(n, len(df)), random_state=seed).image_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--support-per-cell", type=int, default=60,
                    help="support images per class per day/night cell (train locations)")
    ap.add_argument("--test-per-class", type=int, default=50,
                    help="candidate test images per class (val locations)")
    ap.add_argument("--query-per-cell", type=int, default=45,
                    help="E3/E4 query images per class per condition cell, before the IR check. "
                         "Oversampled: about a third of daytime-by-clock images turn out to be infrared")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = load_candidates()
    roles = collections.defaultdict(set)
    for c in CLASSES:
        tr = df[(df.label == c) & (df.split == "train")]
        va = df[(df.label == c) & (df.split == "val")]
        for night in (False, True):
            for i in sample(tr[tr.night_hour == night], args.support_per_cell, args.seed):
                roles[i].add("support")
            for i in sample(va[va.night_hour == night], args.query_per_cell, args.seed):
                roles[i].add("e3_query")
        for near in (False, True):
            for i in sample(va[va.near == near], args.query_per_cell, args.seed + 1):
                roles[i].add("e4_query")
        for i in sample(va, args.test_per_class, args.seed + 2):
            roles[i].add("test_candidate")

    out = df[df.image_id.isin(roles)].copy()
    for r in ROLES:
        out[r] = out.image_id.map(lambda i: r in roles[i])
    out = out.sort_values(["label", "image_id"]).reset_index(drop=True)

    d = run_dir(args.run)
    out.to_csv(d / "images.csv", index=False)
    for r in ROLES:
        out[out[r]].drop(columns=ROLES).to_csv(d / f"{r}.csv", index=False)

    print(f"{len(out)} images -> {d / 'images.csv'}")
    counts = out.groupby("label")[ROLES].sum().reindex(CLASSES)
    print(counts.to_string())


if __name__ == "__main__":
    main()

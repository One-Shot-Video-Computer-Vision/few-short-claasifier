"""What do the features capture? For each candidate test image, check whether its
nearest neighbour (cosine) shares the camera, the species or the day/night label.

A high same-camera rate means the features encode the background more than the animal.
"""
import argparse

import numpy as np
import pandas as pd

from common import EXTRACTORS, available_extractors, load_feats, load_index, run_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    args = ap.parse_args()

    index = load_index(args.run)
    t = index.test_candidate.to_numpy()
    loc, lab, night = (index[c].to_numpy()[t] for c in ("location", "label", "night"))

    rows = []
    for e in available_extractors(args.run):
        F = load_feats(args.run, e, index)[t]
        S = F @ F.T
        np.fill_diagonal(S, -np.inf)
        nn = S.argmax(1)
        rows.append(dict(extractor=e, name=EXTRACTORS[e], same_camera=np.mean(loc[nn] == loc),
                         same_species=np.mean(lab[nn] == lab), same_daynight=np.mean(night[nn] == night)))
    out = pd.DataFrame(rows)
    out.to_csv(run_dir(args.run) / "results" / "neighbours.csv", index=False)
    print(f"{t.sum()} test images from {len(set(loc))} cameras")
    print(out.set_index("extractor").drop(columns="name").map(lambda v: f"{100 * v:.0f}%").to_string())


if __name__ == "__main__":
    main()

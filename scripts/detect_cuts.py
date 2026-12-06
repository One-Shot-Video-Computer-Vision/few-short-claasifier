#!/usr/bin/env python
"""Measure scene-cut density in the downloaded clips.

Why: DoRA finds objects with attention and TRACKS them across the 8 frames of a
window. The paper notes tracking fails across a cut, so a window that straddles
a cut is wasted or harmful. CLAUDE.md lists this as an open check.

Method: sample frames at `--sample-fps`, compare consecutive sampled frames by
HSV histogram correlation, and call a cut when correlation drops below
`--threshold`. This is the standard content-detector idea, implemented with
OpenCV so no extra dependency is needed.

The number that matters is not cuts per clip but the fraction of the WINDOWS
the DoRA dataset would actually read that contain a cut.
"""
import argparse, csv, json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def hist(frame):
    import cv2
    h = cv2.calcHist([cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)], [0, 1], None,
                     [50, 60], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten()


def cuts_in_clip(path, sample_fps, threshold):
    """Return (cut frame indices, total frames, native fps)."""
    import cv2
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stride = max(1, int(round(fps / sample_fps)))
    cuts, prev, i = [], None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % stride == 0:
            import cv2 as _c
            h = hist(_c.cvtColor(frame, _c.COLOR_BGR2RGB))
            if prev is not None:
                corr = _c.compareHist(prev, h, _c.HISTCMP_CORREL)
                if corr < threshold:
                    cuts.append(i)
            prev = h
        i += 1
    cap.release()
    return cuts, n, fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip-dir", required=True)
    ap.add_argument("--out", default="outputs/scene_cuts.csv")
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--sample-fps", type=float, default=2.0)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--num-frames", type=int, default=8)
    ap.add_argument("--step-between-clips", type=int, default=30)
    ap.add_argument("--windows-per-clip", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    paths = sorted(os.path.join(r, f) for r, _, fs in os.walk(args.clip_dir)
                   for f in fs if f.lower().endswith(".mp4"))
    rng = np.random.default_rng(args.seed)
    if args.limit and len(paths) > args.limit:
        paths = [paths[i] for i in sorted(rng.choice(len(paths), args.limit, replace=False))]

    span = args.num_frames * args.step_between_clips
    rows, win_total, win_cut = [], 0, 0
    for k, p in enumerate(paths, 1):
        try:
            cuts, n, fps = cuts_in_clip(p, args.sample_fps, args.threshold)
        except Exception as e:
            print(f"  skip {os.path.basename(p)}: {e}")
            continue
        # which of the windows the DoRA loader would read contain a cut?
        n_win, hit = 0, 0
        if n >= span:
            last = n - span
            starts = ([last // 2] if args.windows_per_clip == 1 else
                      sorted({int(round(s)) for s in
                              np.linspace(0, last, args.windows_per_clip)}))
            for s in starts:
                n_win += 1
                if any(s < c < s + span for c in cuts):
                    hit += 1
        win_total += n_win; win_cut += hit
        mins = n / fps / 60 if fps else 0
        rows.append(dict(clip=os.path.relpath(p, args.clip_dir).replace("\\", "/"),
                         species=os.path.basename(os.path.dirname(p)),
                         frames=n, fps=round(fps, 2), minutes=round(mins, 2),
                         n_cuts=len(cuts),
                         cuts_per_min=round(len(cuts) / mins, 2) if mins else 0,
                         windows=n_win, windows_with_cut=hit,
                         # frame indices of detected cuts, so
                         # MammalNetClipDataset(cuts_csv=...) can drop just the
                         # windows that straddle one
                         cut_frames=";".join(str(c) for c in cuts)))
        if k % 10 == 0:
            print(f"  [{k}/{len(paths)}]", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    cpm = np.array([r["cuts_per_min"] for r in rows])
    clean = sum(1 for r in rows if r["n_cuts"] == 0)
    print(f"\n--- scene cuts over {len(rows)} clips "
          f"(threshold={args.threshold}, sampled at {args.sample_fps} fps) ---")
    print(f"clips with no detected cut : {clean}/{len(rows)} ({100*clean/len(rows):.0f}%)")
    print(f"cuts per minute            : mean {cpm.mean():.2f}  median "
          f"{np.median(cpm):.2f}  max {cpm.max():.2f}")
    print(f"DoRA windows containing a cut: {win_cut}/{win_total} "
          f"({100*win_cut/max(1,win_total):.0f}%)   <-- the number that matters")
    print(f"\nwrote {args.out}")
    if win_total and win_cut / win_total > 0.25:
        print("\nVERDICT: cut rate is high -> split clips at cuts (PySceneDetect) "
              "before extracting frames for BOTH C and A'.")
    else:
        print("\nVERDICT: cut rate is low enough to train on whole clips; "
              "record the figure as a caveat.")


if __name__ == "__main__":
    main()

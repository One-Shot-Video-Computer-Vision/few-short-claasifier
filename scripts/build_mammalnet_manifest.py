#!/usr/bin/env python
"""Build the MammalNet fine-tuning clip manifest (Task 1 / Task 2 shared input).

Reproduces the species filters recorded in CLAUDE.md section 4 and writes a CSV
of trimmed segments. Trimmed length is computed from `segment`, never `duration`.
"""
import argparse, csv, json, random, sys
from collections import defaultdict

# Per-species filters, from CLAUDE.md section 4.
# genus: match if any taxnomy entry's genus is in this set
# drop_kw: reject the whole video if any keyword contains one of these substrings
SPECIES = {
    "dog":      dict(genus={"canis"},
                     drop_kw={"wolf", "coyote", "jackal", "dingo", "fox"}),
    "deer":     dict(genus={"deer", "odocoileus", "capreolus", "dama", "elaphurus"},
                     drop_kw=set()),
    "squirrel": dict(genus={"squirrel"}, drop_kw={"monkey", "saimiri"}),
    "fox":      dict(genus={"fox", "vulpes", "urocyon"},
                     drop_kw={"flying", "acerodon", "foxhound"}),
    "raccoon":  dict(genus={"procyon"}, drop_kw={"dog"}),
    "bobcat":   dict(genus={"lynx"}, drop_kw=set()),
    "rabbit":   dict(genus={"lepus"}, drop_kw=set()),
    "cat":      dict(genus={"felis"}, drop_kw=set()),
}
# Global false-positive guards seen with loose keyword search (CLAUDE.md section 4).
GLOBAL_DROP_KW = {"prairie dog", "raccoon dog", "african wild dog", "squirrel monkey",
                  "flying fox", "clouded leopard", "pardofelis", "foxhound"}
GLOBAL_DROP_GENUS = {"saimiri", "acerodon", "neofelis", "pardofelis", "cynomys", "nyctereutes"}


def classify(entry):
    """Return the species label for a MammalNet video, or None."""
    tax = entry.get("taxnomy") or []
    genera = {(t.get("genus") or "").strip().lower() for t in tax}
    keywords = {(t.get("keyword") or "").strip().lower() for t in tax}

    if genera & GLOBAL_DROP_GENUS:
        return None
    for kw in keywords:
        if any(bad in kw for bad in GLOBAL_DROP_KW):
            return None

    hits = []
    for name, f in SPECIES.items():
        if not (genera & f["genus"]):
            continue
        if any(bad in kw for kw in keywords for bad in f["drop_kw"]):
            continue
        hits.append(name)
    # Ambiguous taxonomy -> drop, rather than guess.
    return hits[0] if len(hits) == 1 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-seconds", type=float, default=10.0)
    ap.add_argument("--hours-per-species", type=float, default=1.0,
                    help="budget per species; 0 = keep everything")
    ap.add_argument("--max-clips-per-species", type=int, default=0,
                    help="cap clips per species, LONGEST first; 0 = off. "
                         "Takes precedence over --hours-per-species, and is "
                         "deterministic, so --seed does not apply to it.")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    data = json.load(open(args.annotations, encoding="utf-8"))

    pool = defaultdict(list)   # species -> list of rows
    for vid, entry in data.items():
        sp = classify(entry)
        if sp is None:
            continue
        fps = entry.get("fps") or 30
        for i, ann in enumerate(entry.get("annotations") or []):
            seg = ann.get("segment")
            if not seg or len(seg) != 2:
                continue
            start, end = float(seg[0]), float(seg[1])
            length = end - start                      # from segment, NOT duration
            if length < args.min_seconds:
                continue
            pool[sp].append(dict(
                clip_id=f"{vid}_{i}", video_id=vid, seg_index=i, species=sp,
                start=round(start, 3), end=round(end, 3), seconds=round(length, 3),
                fps=fps, behavior=ann.get("label", ""),
                url=entry.get("url", f"https://www.youtube.com/watch?v={vid}"),
            ))

    print(f"{'species':10s} {'avail':>7s} {'avail_h':>8s} {'kept':>6s} {'kept_h':>7s}")
    rng = random.Random(args.seed)
    kept_all = []
    for sp in sorted(pool):
        rows = pool[sp]
        avail_h = sum(r["seconds"] for r in rows) / 3600
        if args.max_clips_per_species > 0:
            # Longest first, for two reasons. DoRA samples fixed-length windows,
            # so a short clip yields one window however many frames the others
            # have, while a long clip supplies several distinct ones. And the
            # cap is what keeps one over-represented species (dog: 1055 clips,
            # all domestic breeds) from dominating the training distribution.
            # clip_id breaks ties, so the manifest is reproducible without a seed.
            rows = sorted(rows, key=lambda r: (-r["seconds"], r["clip_id"]))
            kept = rows[:args.max_clips_per_species]
            used = sum(r["seconds"] for r in kept)
        elif args.hours_per_species > 0:
            rng.shuffle(rows)
            budget = args.hours_per_species * 3600
            kept, used = [], 0.0
            for r in rows:
                if used >= budget:
                    break
                kept.append(r); used += r["seconds"]
        else:
            kept, used = rows, sum(r["seconds"] for r in rows)
        kept_all.extend(kept)
        print(f"{sp:10s} {len(rows):7d} {avail_h:8.1f} {len(kept):6d} {used/3600:7.2f}")

    total_h = sum(r["seconds"] for r in kept_all) / 3600
    print(f"{'TOTAL':10s} {'':7s} {'':8s} {len(kept_all):6d} {total_h:7.2f}")

    kept_all.sort(key=lambda r: (r["species"], r["clip_id"]))
    fields = ["clip_id", "video_id", "seg_index", "species", "start", "end",
              "seconds", "fps", "behavior", "url"]
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader(); w.writerows(kept_all)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()

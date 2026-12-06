#!/usr/bin/env python
"""Download the images listed in the locked test-set manifest. Resumable."""
import argparse, csv, os, sys, threading, time
import urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor

LOCK = threading.Lock()
N = {"ok": 0, "skip": 0, "fail": 0}


def get(row, out_dir, tries):
    dest = os.path.join(out_dir, row["split"], row["species"], row["file_name"].replace("/", "_"))
    if os.path.exists(dest) and os.path.getsize(dest) > 5000:
        with LOCK: N["skip"] += 1
        return ("skip", row["image_id"], "")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    last = ""
    for attempt in range(tries):
        if attempt:
            time.sleep(1.5 * attempt)
        try:
            req = urllib.request.Request(row["url"], headers={"User-Agent": "research-dataset-client/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                blob = r.read()
            if len(blob) < 5000 or not blob.startswith(b"\xff\xd8"):
                last = f"bad jpeg ({len(blob)} B)"; continue
            tmp = dest + ".part"
            with open(tmp, "wb") as fh:
                fh.write(blob)
            os.replace(tmp, dest)
            with LOCK: N["ok"] += 1
            return ("ok", row["image_id"], "")
        except Exception as e:
            last = f"{type(e).__name__}: {e}"[:180]
    with LOCK: N["fail"] += 1
    return ("fail", row["image_id"], last)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--splits", default="query,reference_candidate,validation")
    args = ap.parse_args()

    want = set(args.splits.split(","))
    rows = [r for r in csv.DictReader(open(args.manifest, encoding="utf-8"))
            if r["split"] in want]
    print(f"{len(rows)} images -> {args.out_dir}", flush=True)
    os.makedirs(args.out_dir, exist_ok=True)

    res, t0 = [], time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(get, r, args.out_dir, args.tries) for r in rows]
        for i, f in enumerate(futs, 1):
            res.append(f.result())
            if i % 250 == 0 or i == len(futs):
                print(f"[{i}/{len(futs)}] ok={N['ok']} skip={N['skip']} fail={N['fail']} "
                      f"{(time.time()-t0)/60:.1f}min", flush=True)

    fails = [r for r in res if r[0] == "fail"]
    if fails:
        fp = os.path.join(args.out_dir, "_failures.csv")
        with open(fp, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh); w.writerow(["image_id", "error"]); w.writerows([(a, c) for _, a, c in fails])
        print(f"{len(fails)} failures -> {fp}", flush=True)
    print(f"DONE ok={N['ok']} skip={N['skip']} fail={N['fail']}", flush=True)


if __name__ == "__main__":
    main()

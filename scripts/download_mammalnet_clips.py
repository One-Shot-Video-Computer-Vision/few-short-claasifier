#!/usr/bin/env python
"""Download MammalNet trimmed segments listed in a manifest CSV.

Resumable: a clip whose .mp4 already exists and probes as valid is skipped.
Failures are appended to <out_dir>/_failures.csv and never retried in-process.
"""
import argparse, csv, json, os, random, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

LOCK = threading.Lock()
DONE = {"ok": 0, "skip": 0, "fail": 0}


def probe_ok(path, min_seconds):
    if not os.path.exists(path) or os.path.getsize(path) < 20_000:
        return False
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=duration,nb_frames", "-of", "json", path],
            capture_output=True, text=True, timeout=60)
        st = json.loads(out.stdout)["streams"][0]
        dur = float(st.get("duration") or 0)
        return dur >= min_seconds * 0.6
    except Exception:
        return False


def fetch(row, out_dir, max_height, pad, min_keep, tries):
    sp = row["species"]
    dest_dir = os.path.join(out_dir, sp)
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, row["clip_id"] + ".mp4")

    if probe_ok(dest, min_keep):
        with LOCK:
            DONE["skip"] += 1
        return ("skip", row["clip_id"], "")

    start = max(0.0, float(row["start"]) - pad)
    end = float(row["end"]) + pad
    fmt = (f"bv*[height<={max_height}][ext=mp4]/bv*[height<={max_height}]/"
           f"b[height<={max_height}][ext=mp4]/b[height<={max_height}]/bv*/b")

    last = ""
    for attempt in range(tries):
        if attempt:
            time.sleep(2 + 3 * attempt + random.random() * 2)
        tmp = dest + ".part.mp4"
        for stale in (tmp,):
            if os.path.exists(stale):
                try: os.remove(stale)
                except OSError: pass
        cmd = [sys.executable, "-I", "-m", "yt_dlp",
               "--quiet", "--no-warnings", "--no-playlist", "--no-progress",
               "--socket-timeout", "30", "--retries", "2",
               "-f", fmt,
               "--download-sections", f"*{start}-{end}",
               "--force-keyframes-at-cuts",
               "--merge-output-format", "mp4",
               "-o", tmp, row["url"]]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        except subprocess.TimeoutExpired:
            last = "timeout"; continue
        cand = tmp if os.path.exists(tmp) else None
        if cand is None:
            base = tmp[:-4]
            for ext in (".mp4", ".mkv", ".webm"):
                if os.path.exists(base + ext):
                    cand = base + ext; break
        if cand and probe_ok(cand, min_keep):
            os.replace(cand, dest)
            with LOCK:
                DONE["ok"] += 1
            return ("ok", row["clip_id"], "")
        last = (p.stderr or p.stdout or "no output").strip().splitlines()[-1][:200] if p else "no output"
        for junk in (cand,):
            if junk and os.path.exists(junk):
                try: os.remove(junk)
                except OSError: pass

    with LOCK:
        DONE["fail"] += 1
    return ("fail", row["clip_id"], last)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-height", type=int, default=480)
    ap.add_argument("--pad", type=float, default=0.5)
    ap.add_argument("--min-keep", type=float, default=9.0)
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.manifest, encoding="utf-8")))
    if args.limit:
        rows = rows[:args.limit]
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"manifest: {len(rows)} clips -> {args.out_dir}", flush=True)

    results = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(fetch, r, args.out_dir, args.max_height,
                          args.pad, args.min_keep, args.tries) for r in rows]
        for i, f in enumerate(futs, 1):
            results.append(f.result())
            if i % 10 == 0 or i == len(futs):
                el = time.time() - t0
                print(f"[{i}/{len(futs)}] ok={DONE['ok']} skip={DONE['skip']} "
                      f"fail={DONE['fail']} {el/60:.1f}min", flush=True)

    fails = [r for r in results if r[0] == "fail"]
    if fails:
        fp = os.path.join(args.out_dir, "_failures.csv")
        with open(fp, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh); w.writerow(["clip_id", "error"])
            for _, cid, err in fails:
                w.writerow([cid, err])
        print(f"{len(fails)} failures -> {fp}", flush=True)
    print(f"DONE ok={DONE['ok']} skip={DONE['skip']} fail={DONE['fail']}", flush=True)


if __name__ == "__main__":
    main()

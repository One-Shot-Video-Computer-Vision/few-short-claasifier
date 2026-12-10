#!/usr/bin/env python
"""Build the shareable one-shot demo: a page classmates can try in a browser.

Design constraints that shaped this, all from the artifact rules:

- **Sprite sheets, not inline images.** A file embedding several hundred
  different data: URIs cannot be reviewed for sharing outside the owner's
  organisation -- which is the whole point of the demo -- so the thumbnails go
  into one JPEG per class, 32 tiles each, and the page crops tiles with CSS.
  13 files instead of 350 data: URIs.
- **Everything precomputed.** The page holds L2-normalised 384-d features as
  int8 and does the cosine in JavaScript, so there is no backend to pay for or
  to go down. The link keeps working after the capstone is over.
- **Features come from the caches run_eval.py already wrote**, so the demo
  cannot disagree with the reported numbers: same backbone, same transform,
  same images.

  python scripts/build_demo.py --models A=outputs/features/A.npz \
      C=.../C_ep1.npz --out demo
"""
import argparse
import base64
import csv
import json
import os
import sys

import numpy as np
from PIL import Image

TILE_W, TILE_H = 256, 192          # 4:3, matching the camera-trap aspect
COLS = 8                           # references on row 0, queries below
                                   # widened to N_REF when more are asked for
QUALITY = 72

# Which classes the MammalNet fine-tuning video actually held (CLAUDE.md
# section 5). "relative" means the video had only a genus stand-in: hare for
# rabbit, wild cats for cat -- and those are the two classes fine-tuning hurt
# most, so they are shown as their own group rather than folded into "seen".
GROUP = {
    "dog": "seen", "deer": "seen", "squirrel": "seen",
    "fox": "seen", "raccoon": "seen", "bobcat": "seen",
    "rabbit": "proxy", "cat": "proxy", "coyote": "proxy",
    "opossum": "unseen", "skunk": "unseen",
}

THAI = {
    "bobcat": "Bobcat", "cat": "Domestic cat", "coyote": "Coyote",
    "deer": "Deer", "dog": "Dog", "fox": "Fox", "opossum": "Opossum",
    "rabbit": "Rabbit", "raccoon": "Raccoon", "skunk": "Skunk",
    "squirrel": "Squirrel",
}


def load_rows(manifest, image_root):
    """Manifest order, filtered to files on disk -- the order the caches use."""
    rows = []
    for r in csv.DictReader(open(manifest, encoding="utf-8")):
        p = os.path.join(image_root, r["split"], r["species"],
                         r["file_name"].replace("/", "_"))
        if os.path.exists(p):
            r["path"] = p
            rows.append(r)
    return rows


def load_rows_p4(run, image_root):
    """person 4's runs/<run>/images.csv, in its own row order.

    Their feature files carry image_ids and load_feats() refuses a mismatch, so
    this order is the one their features are in. Columns are renamed to the
    names the rest of this script uses, and their own ir / near flags are used
    rather than ours -- the demo should show their pipeline, not a hybrid.
    """
    out = []
    for r in csv.DictReader(open(os.path.join("runs", run, "images.csv"),
                                 encoding="utf-8")):
        p = os.path.join(image_root, r["file_name"])
        if not os.path.exists(p):
            continue
        out.append(dict(
            image_id=r["image_id"], species=r["label"], path=p,
            location=r.get("location", ""),
            split=("reference_candidate" if r["support"] == "True"
                   else "query" if r["test_candidate"] == "True" else "other"),
            _ir="1" if r["ir"] == "True" else "0",
            _size=("near" if r["near"] == "True" else "far"),
        ))
    return out


def flags(path, col):
    if not os.path.exists(path):
        return {}
    return {r["image_id"]: r[col]
            for r in csv.DictReader(open(path, encoding="utf-8")) if r.get(col)}


def is_ir(path):
    """scripts/tag_ir.py's rule: the 99th percentile of the per-pixel channel
    spread, not the mean, because JPEG chroma noise and a coloured timestamp
    banner put a few coloured pixels in an otherwise grey frame."""
    with Image.open(path) as im:
        im.draft("RGB", (128, 128))
        a = np.asarray(im.convert("RGB").resize((96, 72), Image.BOX), np.int16)
    sp = a.max(2) - a.min(2)
    return int(np.percentile(sp, 99) <= 8)


def build_ena(a, classes, model_names):
    """Second reference pool: ENA24, a different camera-trap project.

    Only the models that have a feature file for it can be offered, and the
    page has to know which, or switching the pool would silently compare one
    model's ENA24 features with another's Caltech ones.
    """
    have, feats_raw = [], {}
    for name in model_names:
        slug = "".join(ch if ch.isalnum() or ch in "_-" else
                       {"'": "prime"}.get(ch, "_") for ch in name)
        for cand in ("ena24_%s.npz" % name, "ena24_%s.npz" % slug,
                     "ena24_%s.npz" % slug.replace("prime", "D")):
            p = os.path.join(a.ena24, cand)
            if os.path.exists(p):
                feats_raw[name] = np.load(p, allow_pickle=True)
                have.append(name)
                break
        else:
            print("  !! ena24: no features for model %s -- it will be offered "
                  "on this page's own dataset only" % name)
    if not have:
        sys.exit("--ena24 %s holds no ena24_<MODEL>.npz for any model" % a.ena24)

    z = feats_raw[have[0]]
    labels = [str(x) for x in z["labels"]]
    paths = [str(x).replace("\\", os.sep) for x in z["paths"]]
    # every model's file must describe the same images in the same order, or
    # tile k means a different photo depending on which model is selected
    for name in have[1:]:
        other = [str(x) for x in feats_raw[name]["ids"]]
        if other != [str(x) for x in z["ids"]]:
            sys.exit("ena24: %s lists different images from %s" % (name, have[0]))

    by = {}
    for i, lab in enumerate(labels):
        by.setdefault(lab, []).append(i)
    missing = [c for c in classes if len(by.get(c, [])) == 0]
    if missing:
        sys.exit("ena24 has no images of %s, so the pool cannot answer with "
                 "every class this page shows" % ", ".join(missing))

    per = min(a.ena24_per_class, min(len(by[c]) for c in classes))
    cols = per
    os.makedirs(os.path.join(a.out, "sprites"), exist_ok=True)
    order, items = [], []
    for c in classes:
        chosen = by[c][:per]
        sheet = Image.new("RGB", (cols * TILE_W, TILE_H), (17, 19, 24))
        for k, i in enumerate(chosen):
            with Image.open(paths[i]) as im:
                im.draft("RGB", (TILE_W * 2, TILE_H * 2))
                im = im.convert("RGB")
                sc = max(TILE_W / im.width, TILE_H / im.height)
                im = im.resize((max(1, round(im.width * sc)),
                                max(1, round(im.height * sc))), Image.LANCZOS)
                l = (im.width - TILE_W) // 2
                t = (im.height - TILE_H) // 2
                im = im.crop((l, t, l + TILE_W, t + TILE_H))
            sheet.paste(im, (k * TILE_W, 0))
            items.append(dict(cls=c, tile=k, ir=is_ir(paths[i])))
            order.append(i)
        p = os.path.join(a.out, "sprites", "ena_%s.jpg" % c)
        sheet.save(p, "JPEG", quality=QUALITY, optimize=True, progressive=True)

    out = {}
    for name in have:
        f = feats_raw[name]["feats"].astype(np.float32)
        f /= np.clip(np.linalg.norm(f, axis=1, keepdims=True), 1e-8, None)
        q = np.clip(np.round(f[order] * 127), -127, 127).astype(np.int8)
        out[name] = base64.b64encode(q.tobytes()).decode("ascii")

    nir = sum(x["ir"] for x in items)
    print("  ena24: %d references, %d per class, %d infrared (%.0f%%), models %s"
          % (len(items), per, nir, 100 * nir / len(items), ", ".join(have)))
    return dict(cols=cols, n_ref=per, items=items, feats=out, models=have)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True,
                    help="NAME=path/to/features.npz, in display order")
    ap.add_argument("--manifest", default="outputs/testset/testset_manifest.csv")
    ap.add_argument("--image-root", default="data/cct_images")
    ap.add_argument("--ir-flags", default="outputs/testset/ir_flags.csv")
    ap.add_argument("--size-flags", default="outputs/testset/size_flags.csv")
    ap.add_argument("--out", default="demo")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--p4-run", default=None,
                    help="build from person 4's canonical pipeline instead: "
                         "runs/<RUN>/images.csv, their images and their flags. "
                         "CLAUDE.md section 12 makes src/ the pipeline of "
                         "record, so this is the mode to use for anything the "
                         "report quotes.")
    ap.add_argument("--n-ref", type=int, default=8)
    ap.add_argument("--n-qry", type=int, default=24)
    ap.add_argument("--onnx", nargs="*", default=None,
                    help="NAME=path/to/graph.onnx.txt for each model whose "
                         "graph upload mode may use. The graph is split into "
                         "parts of --onnx-chunk-mb and the page fetches them "
                         "and concatenates, because the publishing client "
                         "refuses a single file of about 22 MB while small "
                         "ones go through. Splitting costs nothing: ORT takes "
                         "the model as a Uint8Array, so the bytes are the same "
                         "ones and the features are identical.")
    ap.add_argument("--onnx-chunk-mb", type=float, default=7.0)
    ap.add_argument("--ena24", default=None,
                    help="directory of ENA24 feature files, ena24_<MODEL>.npz, "
                         "to offer as a second reference pool from a different "
                         "project. Omit and the page has one dataset.")
    ap.add_argument("--ena24-per-class", type=int, default=30)
    a = ap.parse_args()

    global N_REF, N_QRY
    global COLS
    N_REF, N_QRY = a.n_ref, a.n_qry
    COLS = max(COLS, N_REF)        # row 0 holds every reference

    if a.p4_run:
        root = a.image_root if a.image_root != "data/cct_images" else "data/images"
        rows = load_rows_p4(a.p4_run, root)
        ir = {r["image_id"]: r["_ir"] for r in rows}
        size = {r["image_id"]: r["_size"] for r in rows}
        print("person 4 pipeline, run %r: %d images on disk" % (a.p4_run, len(rows)))
    else:
        rows = load_rows(a.manifest, a.image_root)
        ir = flags(a.ir_flags, "ir")
        size = flags(a.size_flags, "size")
        print("%d images on disk" % len(rows))
    index = {r["image_id"]: i for i, r in enumerate(rows)}

    models = []
    for spec in a.models:
        if "=" not in spec:
            sys.exit("--models wants NAME=path, got %r" % spec)
        name, path = spec.split("=", 1)
        if not os.path.exists(path):
            print("  !! skipping %s: no %s" % (name, path))
            continue
        f = np.load(path, allow_pickle=True)["feats"].astype(np.float32)
        if len(f) != len(rows):
            sys.exit("%s has %d rows, manifest matches %d -- different image set"
                     % (name, len(f), len(rows)))
        f /= np.clip(np.linalg.norm(f, axis=1, keepdims=True), 1e-8, None)
        models.append((name, f))
        print("  %s: %s %s" % (name, f.shape, path))
    if not models:
        sys.exit("no usable feature caches")

    # ---- pick the subset -------------------------------------------------
    rng = np.random.default_rng(a.seed)
    classes = sorted(set(r["species"] for r in rows))
    picked = {}
    for c in classes:
        ref = [r for r in rows
               if r["species"] == c and r["split"] == "reference_candidate"]
        qry = [r for r in rows if r["species"] == c and r["split"] == "query"]
        if len(ref) < N_REF or len(qry) < N_QRY:
            sys.exit("%s has only %d refs / %d queries" % (c, len(ref), len(qry)))
        # References: show both modalities so the viewer can see that half the
        # "daytime" pool is infrared, which is a finding of the project.
        col = [r for r in ref if ir.get(r["image_id"]) == "0"]
        inf = [r for r in ref if ir.get(r["image_id"]) == "1"]
        want_col = min(len(col), N_REF // 2 + N_REF % 2)
        chosen = ([col[i] for i in rng.permutation(len(col))[:want_col]] +
                  [inf[i] for i in rng.permutation(len(inf))[:N_REF - want_col]])
        chosen += [r for r in ref if r not in chosen][:N_REF - len(chosen)]
        qs = [qry[i] for i in sorted(rng.permutation(len(qry))[:N_QRY])]
        picked[c] = (chosen[:N_REF], qs)

    # ---- sprite sheets ---------------------------------------------------
    os.makedirs(os.path.join(a.out, "sprites"), exist_ok=True)
    rows_per = 1 + -(-N_QRY // COLS)                      # 1 ref row + query rows
    sheet_px = (COLS * TILE_W, rows_per * TILE_H)
    order = []                                            # global tile order
    for c in classes:
        sheet = Image.new("RGB", sheet_px, (17, 19, 24))
        tiles = picked[c][0] + picked[c][1]
        for k, r in enumerate(tiles):
            with Image.open(r["path"]) as im:
                im.draft("RGB", (TILE_W * 2, TILE_H * 2))
                im = im.convert("RGB")
                # cover-fit: fill the tile, crop the overflow, so the animal is
                # never shrunk into a letterbox
                sc = max(TILE_W / im.width, TILE_H / im.height)
                im = im.resize((max(1, round(im.width * sc)),
                                max(1, round(im.height * sc))), Image.LANCZOS)
                l = (im.width - TILE_W) // 2
                t = (im.height - TILE_H) // 2
                im = im.crop((l, t, l + TILE_W, t + TILE_H))
            sheet.paste(im, ((k % COLS) * TILE_W, (k // COLS) * TILE_H))
            order.append((c, k, r))
        p = os.path.join(a.out, "sprites", "%s.jpg" % c)
        sheet.save(p, "JPEG", quality=QUALITY, optimize=True, progressive=True)
        print("  %-9s sheet %s  %.0f KB" % (c, sheet_px, os.path.getsize(p) / 1024))

    # ---- features for the subset, int8 -----------------------------------
    sel = [index[r["image_id"]] for _, _, r in order]
    feats = {}
    for name, f in models:
        q = np.clip(np.round(f[sel] * 127), -127, 127).astype(np.int8)
        feats[name] = base64.b64encode(q.tobytes()).decode("ascii")

    items = []
    for c, k, r in order:
        items.append(dict(
            cls=c, tile=k, kind="ref" if k < N_REF else "qry",
            ir=int(ir.get(r["image_id"], "0") == "1"),
            size=size.get(r["image_id"], ""),
            cam=r["location"],
        ))

    # ---- split each graph into parts the client will accept -------------
    onnx_map = {}
    for spec in (a.onnx or []):
        if "=" not in spec:
            sys.exit("--onnx wants NAME=path, got %r" % spec)
        name, src_path = spec.split("=", 1)
        if not os.path.exists(src_path):
            sys.exit("--onnx %s: no file at %s" % (name, src_path))
        slug = "".join(ch if ch.isalnum() or ch in "_-" else
                       {"'": "prime"}.get(ch, "_") for ch in name)
        blob = open(src_path, "rb").read()
        step = max(1, int(a.onnx_chunk_mb * 1024 * 1024))
        parts = []
        for i in range(0, len(blob), step):
            fn = "model_%s.part%02d.txt" % (slug, len(parts))
            with open(os.path.join(a.out, fn), "wb") as f:
                f.write(blob[i:i + step])
            parts.append(fn)
        onnx_map[name] = parts
        print("  onnx %s: %.1f MB -> %d parts of <=%.1f MB"
              % (name, len(blob) / 1e6, len(parts), a.onnx_chunk_mb))

    # ---- a second reference pool, from a different project --------------
    # Every reference on this page so far comes from the same Caltech
    # deployment as the queries, which is the friendliest case a one-shot
    # system gets: the same cameras, the same habitat, the same firmware.
    # ENA24 is a different project in a different place, so switching the pool
    # over asks the question a deployment actually faces -- you have a photo of
    # the animal, but not from this site.
    ena = None
    if a.ena24:
        ena = build_ena(a, classes, [n for n, _ in models])

    data = dict(classes=classes, thai=[THAI.get(c, c) for c in classes],
                group=[GROUP.get(c, "unseen") for c in classes],
                cols=COLS, tile=[TILE_W, TILE_H], n_ref=N_REF, n_qry=N_QRY,
                dim=int(models[0][1].shape[1]),
                model_names=[n for n, _ in models], feats=feats, items=items,
                onnx=onnx_map, ena=ena)
    with open(os.path.join(a.out, "data.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"))
    kb = os.path.getsize(os.path.join(a.out, "data.json")) / 1024
    print("data.json %.0f KB  (%d items, %d models)"
          % (kb, len(items), len(models)))

    # The page used to state its own accuracy as typed-in text, which went
    # stale the moment --n-ref changed. Compute it here, from the SAME int8
    # bytes and the same prototype recipe the page uses, so the two can never
    # disagree: dequantise by 127, unit-normalise, average the first k unit
    # vectors per class, renormalise, nearest by cosine.
    def _page_acc(k):
        q = np.frombuffer(base64.b64decode(feats[models[0][0]]), dtype=np.int8)
        dim = int(models[0][1].shape[1])
        v = (q.reshape(-1, dim).astype(np.float32) / 127.0)
        v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        ref_i = {c: [] for c in classes}
        qry_i = []
        for n, (c, tile, _r) in enumerate(order):
            (ref_i[c] if tile < N_REF else qry_i).append((tile, n))
        protos, names = [], []
        for c in classes:
            idx = [n for tile, n in sorted(ref_i[c])[:k]]
            p = v[idx].mean(0)
            protos.append(p / max(float(np.linalg.norm(p)), 1e-12))
            names.append(c)
        P_ = np.stack(protos)
        ok = 0
        for tile, n in qry_i:
            ok += names[int(np.argmax(P_ @ v[n]))] == order[n][0]
        return 100.0 * ok / max(len(qry_i), 1)

    acc1, acc5 = _page_acc(1), _page_acc(min(5, N_REF))
    print("page opens at %.1f%% (1 example) and %.1f%% (5)" % (acc1, acc5))

    html = (PAGE.replace("__MODELS__", json.dumps([n for n, _ in models]))
                .replace("__NREF__", str(N_REF))
                .replace("__NQRY__", str(len(classes) * N_QRY))
                .replace("__ACC1__", "%.1f" % acc1)
                .replace("__ACC5__", "%.1f" % acc5))
    for ph in ("__NREF__", "__NQRY__", "__ACC1__", "__ACC5__", "__MODELS__"):
        if ph in html:
            sys.exit("placeholder %s left unfilled" % ph)
    with open(os.path.join(a.out, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)
    total = sum(os.path.getsize(os.path.join(dp, fn))
                for dp, _, fns in os.walk(a.out) for fn in fns)
    print("wrote %s  (%d files, %.1f MB)"
          % (a.out, sum(len(fns) for _, _, fns in os.walk(a.out)), total / 1e6))


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>One-shot Wildlife ID</title>
<meta name="claude:search" content="An interactive one-shot wildlife classification demo for camera-trap photos. Pick one reference photo per species from eleven animals, and the page classifies a sample of camera-trap queries by nearest prototype in feature space, showing accuracy and every mistake. You can switch between an ImageNet-pretrained backbone and one fine-tuned on wildlife video, and redraw references to see how much the single choice matters. Like a small hands-on demo of few-shot image recognition.">
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
/* Palette: the indigo ramp #3e46ab -> #e2e3f5 a classmate picked on coolors.
   Light only, on purpose: the page background is one step lighter than
   the ramp's palest swatch
   and white cards lift off it. Correct and wrong keep green and red, which
   the ramp cannot express and which must stay apart from the accent to be
   read at a glance.
   Layout: sticky bar, a stat band, a toolbar of segmented controls, then
   three numbered sections. Figures are monospaced throughout. */
:root{
  color-scheme:light;
  --bg:#eff0fa;      --panel:#ffffff;   --panel2:#e7e9f6;
  --line:#d8dbef;    --line2:#c5c8ea;
  --ink:#191b2e;     --ink2:#474b74;    --dim:#6f7398;
  --acc:#434bbb;     --acc-soft:#dcdef3;
  --ok:#1f7a4d;      --ok-soft:#dcefe3;
  --bad:#bf3b32;     --bad-soft:#f9e1df;
  --r:12px;          --r-sm:8px;
  --shadow:0 1px 2px #1b1f4a14, 0 6px 22px #1b1f4a14;
  --ring:0 0 0 2px var(--bg), 0 0 0 4px var(--acc);
  --fs-display:clamp(1.5rem,1.2rem + 1.4vw,2rem);
}

*{box-sizing:border-box}
html,body{min-height:100%}
body{margin:0;background:var(--bg);color:var(--ink);
  font-family:"IBM Plex Sans",system-ui,-apple-system,sans-serif;
  line-height:1.55;-webkit-font-smoothing:antialiased}
.wrap{max-width:1140px;margin:0 auto;padding:0 16px 80px}
.mono{font-family:"IBM Plex Mono",ui-monospace,monospace;
  font-variant-numeric:tabular-nums}

/* ---- sticky bar ---- */
.topbar{position:sticky;top:0;z-index:30;background:var(--bg);background:color-mix(in srgb,var(--bg) 88%,transparent);
  backdrop-filter:blur(10px);border-bottom:1px solid var(--line)}
.topbar .in{max-width:1140px;margin:0 auto;padding:10px 16px;
  display:flex;gap:14px;align-items:center}
.brand{display:flex;align-items:baseline;gap:9px;min-width:0}
.brand b{font-size:1rem;font-weight:600;letter-spacing:-.01em;white-space:nowrap}
.brand span{color:var(--dim);font-size:.78rem;white-space:nowrap;
  overflow:hidden;text-overflow:ellipsis}
.topbar .live{margin-left:auto;display:flex;align-items:baseline;gap:7px;
  padding:4px 11px;border:1px solid var(--line);border-radius:999px;
  background:var(--panel)}
.topbar .live b{font-family:"IBM Plex Mono",monospace;font-variant-numeric:tabular-nums;
  font-size:1rem;font-weight:500}
.topbar .live span{font-size:.72rem;color:var(--dim)}

h1{font-size:var(--fs-display);margin:26px 0 6px;font-weight:600;
  letter-spacing:-.02em;text-wrap:balance}
.sub{color:var(--ink2);font-size:.95rem;margin:0 0 20px;text-wrap:pretty}

/* ---- stat band ---- */
.stats{display:grid;gap:12px;margin-bottom:14px;
  grid-template-columns:minmax(220px,1.35fr) repeat(3,minmax(130px,1fr))}
.stat{background:var(--panel);border:1px solid var(--line);border-radius:var(--r);
  padding:14px 16px;display:flex;flex-direction:column;justify-content:center}
.stat.hero{box-shadow:var(--shadow);
  background:var(--panel);
  background:linear-gradient(145deg,var(--panel),color-mix(in srgb,var(--acc-soft) 55%,var(--panel)))}
.lbl{color:var(--dim);font-size:.7rem;text-transform:uppercase;
  letter-spacing:.09em;font-weight:500}
.big{font-family:"IBM Plex Mono",monospace;font-variant-numeric:tabular-nums;
  font-size:2.7rem;line-height:1.05;font-weight:500;letter-spacing:-.03em;
  margin-top:2px}
.big em{font-style:normal;font-size:1.05rem;color:var(--dim);margin-left:1px}
.stat .v{font-family:"IBM Plex Mono",monospace;font-variant-numeric:tabular-nums;
  font-size:1.35rem;font-weight:500;margin-top:3px;letter-spacing:-.01em}
.stat .v.acc{color:var(--acc)}
.note{color:var(--dim);font-size:.82rem}
#accsub{margin-top:5px;font-size:.8rem;color:var(--ink2)}

/* ---- toolbar ---- */
/* align-items:flex-start, not the default stretch: the tools carry notes of
   very different lengths, and stretching made every tool on a line as tall as
   the tallest one, so the short ones sat in a column of empty space. */
.tools{background:var(--panel);border:1px solid var(--line);border-radius:var(--r);
  padding:12px 14px;margin-bottom:22px;display:flex;gap:14px 22px;flex-wrap:wrap;
  align-items:flex-start}
.tool{display:flex;flex-direction:column;gap:6px;min-width:0}
/* Close belongs in a dialog's header, not after its content.  All four panels
   grow as they are used -- saved animals, the result table, fifty picker
   thumbnails -- so a button at the end keeps moving, and on a phone it ends up
   below the fold with no way out in sight. */
.dhead{display:flex;align-items:flex-start;justify-content:space-between;
  gap:12px;margin:0 0 4px}
.dhead h3{margin:0}
/* A cross, not the word.  The word still has to exist for a screen reader and
   for the tooltip, which is what aria-label and title are for: a button whose
   only content is a glyph is announced as "multiplication sign" without them.
   44px is the smallest comfortable touch target, so the hit area is padded out
   past the 30px circle on a phone. */
.dhead>button{flex:0 0 auto;width:30px;height:30px;padding:0;border-radius:50%;
  font-size:1.1rem;line-height:1;display:flex;align-items:center;
  justify-content:center;position:relative}
.dhead>button::after{content:"";position:absolute;inset:-7px}

.seg{display:flex;background:var(--panel2);border:1px solid var(--line);
  border-radius:999px;padding:3px;gap:2px}
.seg button{border:0;background:transparent;border-radius:999px;
  padding:5px 13px;font-size:.84rem;color:var(--ink2);cursor:pointer;
  font-family:inherit;white-space:nowrap;transition:background .14s,color .14s}
.seg button:hover{color:var(--ink)}
.seg button.on{background:var(--panel);color:var(--ink);font-weight:600;
  box-shadow:0 1px 2px #0000001a}
.row{display:flex;gap:9px;align-items:center;flex-wrap:wrap}
.chip{border:1px solid var(--line);background:var(--panel2);color:var(--ink2);
  border-radius:999px;padding:4px 11px;font-size:.8rem;cursor:pointer;
  font-family:inherit;transition:background .14s,border-color .14s,color .14s,opacity .14s}
.chip:hover{border-color:var(--acc)}
.chip[aria-pressed="true"]{background:var(--acc);border-color:var(--acc);
  color:#fff;font-weight:600}
.chip[aria-pressed="false"]{opacity:.5;text-decoration:line-through}
button{font-family:inherit;font-size:.86rem;color:var(--ink);background:var(--panel2);
  border:1px solid var(--line);border-radius:999px;padding:6px 14px;cursor:pointer;
  transition:border-color .14s,background .14s}
button:hover{border-color:var(--acc)}
button.on{background:var(--acc);border-color:var(--acc);
  color:var(--panel);font-weight:600}
:focus-visible{outline:none;box-shadow:var(--ring)}

/* ---- sections ---- */
section{margin-bottom:22px}
.head{display:flex;gap:12px;align-items:baseline;justify-content:space-between;
  flex-wrap:wrap;margin-bottom:10px}
.head h2{font-size:1rem;font-weight:600;margin:0;letter-spacing:-.01em;
  display:flex;align-items:baseline;gap:9px}
.head h2 i{font-style:normal;font-family:"IBM Plex Mono",monospace;
  font-size:.72rem;color:var(--acc);border:1px solid var(--line);
  border-radius:6px;padding:1px 6px;background:var(--acc-soft)}
.card{background:var(--panel);border:1px solid var(--line);
  border-radius:var(--r);padding:14px;box-shadow:var(--shadow)}

/* ---- reference cards ---- */
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(122px,1fr));gap:10px}
.sp{background:var(--panel2);border:1px solid var(--line);border-radius:var(--r-sm);
  overflow:hidden;cursor:pointer;text-align:left;padding:0;
  transition:border-color .14s,transform .14s,box-shadow .14s}
.sp:hover{border-color:var(--acc);transform:translateY(-2px);box-shadow:var(--shadow)}
.tile{width:100%;aspect-ratio:4/3;background-repeat:no-repeat;display:block}
.sp .nm{font-size:.72rem;padding:6px 8px 8px;color:var(--dim);line-height:1.35}
.sp .nm b{color:var(--ink);font-weight:600;display:block;font-size:.82rem}
.badge{position:absolute;top:6px;left:6px;font-size:.62rem;padding:1px 6px;
  border-radius:5px;background:#000000a6;color:#fff;backdrop-filter:blur(3px);
  font-family:"IBM Plex Mono",monospace;letter-spacing:.03em}

/* ---- query tiles ---- */
.qgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(134px,1fr));gap:9px}
.q{position:relative;border-radius:var(--r-sm);overflow:hidden;
  border:1px solid var(--line);background:var(--panel2)}
.q.ok{border-color:var(--line);border-color:color-mix(in srgb,var(--ok) 55%,var(--line))}
.q.no{border-color:var(--line);border-color:color-mix(in srgb,var(--bad) 60%,var(--line))}
.q::after{content:"";position:absolute;inset:0 auto 0 0;width:3px}
.q.ok::after{background:var(--ok)}
.q.no::after{background:var(--bad)}
.q .cap{position:absolute;left:0;right:0;bottom:0;font-size:.69rem;
  padding:14px 6px 5px;line-height:1.35;
  background:linear-gradient(transparent,#000000d9 55%);color:#fff}
.q .cap i{font-style:normal;color:#ffc9bf;font-weight:600}

/* ---- table ---- */
table{border-collapse:collapse;width:100%;font-size:.86rem}
th,td{text-align:left;padding:7px 8px;border-bottom:1px solid var(--line)}
th{color:var(--dim);font-weight:500;font-size:.7rem;text-transform:uppercase;
  letter-spacing:.07em}
tr:last-child td{border-bottom:0}
td.n{font-family:"IBM Plex Mono",monospace;font-variant-numeric:tabular-nums;
  color:var(--ink2)}
.bar{background:var(--panel2);border-radius:999px;height:7px;overflow:hidden}
.bar i{display:block;height:100%;background:var(--acc);border-radius:999px}

/* ---- dialogs ---- */
dialog{background:var(--panel);color:var(--ink);border:1px solid var(--line);
  border-radius:var(--r);max-width:620px;width:calc(100% - 32px);padding:20px;
  box-shadow:0 20px 60px #0000004d}
dialog::backdrop{background:#000000a6;backdrop-filter:blur(2px)}
dialog h3{margin:0 0 10px;font-size:1.05rem;font-weight:600}

.readme{background:var(--panel);border:1px solid var(--line);
  border-radius:var(--r);padding:16px 18px;font-size:.86rem;color:var(--ink2);
  line-height:1.7}
.readme b{color:var(--ink)}

/* per-class score, one cell per animal.  The bar is drawn against the best
   class in the current run, so the shape of the profile is the message. */
.pc{display:grid;grid-template-columns:repeat(auto-fit,minmax(104px,1fr));
  gap:8px;margin:0 0 18px}
.pc>div{background:var(--panel);border:1px solid var(--line);
  border-radius:var(--r-sm);padding:8px 10px 9px}
.pc .n{font-size:.72rem;color:var(--dim);display:flex;justify-content:space-between;
  gap:6px;align-items:baseline}
.pc .n b{color:var(--ink);font-weight:600;font-size:.78rem}
.pc .v{font-family:"IBM Plex Mono",monospace;font-size:.86rem;color:var(--ink)}
/* The raw count used to live only in the title attribute, which is no use on a
   phone and no use at all on a projector. */
.pc .sub{font-size:.62rem;color:var(--dim);margin-top:2px;
  font-family:"IBM Plex Mono",monospace}
.pc .bar{height:4px;border-radius:3px;background:var(--line);margin-top:6px;
  overflow:hidden}
.pc .bar i{display:block;height:100%;background:var(--acc);border-radius:3px;
  transition:width .18s}
.pc .lo i{background:var(--bad)}

/* confusion matrix.  Rows are the true animal, so a row sums to the number of
   photos of it; the diagonal is what went right. */
.cmwrap{margin:0 0 18px}
/* --cmc is the cell's side.  The cells were minmax(20px,1fr) and square, so on
   a wide screen each one grew to a twelfth of the container and the matrix
   became a block several hundred pixels tall -- far more room than a grid of
   two-digit counts needs.  A fixed side keeps it compact, and keeps it the
   same size on a phone, where 1fr had made it the widest thing on the page. */
.cm{display:grid;gap:2px;margin-top:8px;overflow-x:auto;
  width:max-content;max-width:100%;--cmc:24px}
.cm .hd{font-size:.56rem;color:var(--dim);writing-mode:vertical-rl;
  transform:rotate(180deg);height:46px;display:flex;align-items:flex-end;
  justify-content:center;padding-bottom:2px}
.cm .rl{font-size:.62rem;color:var(--ink2);white-space:nowrap;display:flex;
  align-items:center;justify-content:flex-end;padding-right:6px}
.cm .c{width:var(--cmc);height:var(--cmc);border-radius:3px;display:flex;
  align-items:center;justify-content:center;font-size:.55rem;color:var(--ink);
  font-family:"IBM Plex Mono",monospace}
.cm .c.d{outline:1px solid var(--acc);outline-offset:-1px}

/* In match mode a class has two references, one of each kind, so its card
   shows both: the page picks whichever matches the photo it is looking at.
   Each half keeps 4:3, or the sprite would be squashed -- background-size is
   an integer multiple of the tile box on BOTH axes, so the element's aspect
   ratio is not free.  A half-width 4:3 tile is half as tall, which made the
   card look squat, so in match mode the card spans two grid columns instead
   and each photo comes out the size it is in any mode.  Below 520px there is
   only one column to span, so there it stays single and simply smaller. */
.pair{display:flex;gap:2px}
.pair>.tile{flex:1 1 0;min-width:0;width:auto}
@media (min-width:520px){
  #refs.match>.sp{grid-column:span 2}
}

/* The matrix is a fixed ~380px block now, so the width beside it was going
   spare while the per-animal gauge sat above in two ragged rows of cards.
   Side by side the two read as one answer at two levels of detail: how often
   each animal is right, and what it was mistaken for.  Beside the matrix the
   gauge becomes one card per row, which also makes the two columns come out
   about the same height; below 880px it goes back to the card grid above. */
.side{margin:0 0 18px}
.side>.pcwrap,.side>.cmwrap{margin:0}
@media (min-width:880px){
  .side{display:flex;gap:20px;align-items:flex-start}
  .side>.pcwrap{flex:1 1 0;min-width:0}
  /* 0 1 auto, not 0 0 auto: every class the visitor teaches adds a column, so
     the matrix can grow past the room beside the gauge.  It may shrink, and
     .cm already scrolls sideways inside it. */
  .side>.cmwrap{flex:0 1 auto;min-width:0}
  /* Two columns, six rows.  One column matched the matrix height exactly but
     made a tall thin list; two columns read faster, and showing the count on
     its own line puts the height back, so the row still comes out level. */
  .side .pc{grid-template-columns:1fr 1fr;gap:6px;margin:0}
  .side .pc>div{padding:6px 9px 8px}
}


@media (max-width:760px){
  .stats{grid-template-columns:1fr 1fr}
  .stats .stat.hero{grid-column:1 / -1}
  .topbar .live{display:none}
}
@media (max-width:430px){
  .stats{grid-template-columns:1fr}
  .brand span{display:none}
}
@media (prefers-reduced-motion:reduce){
  *{transition:none !important;animation:none !important}
  .sp:hover{transform:none}
}
</style>
</head>
<body>
<div class="topbar"><div class="in">
  <div class="brand"><b>One-shot Wildlife ID</b><span>show it one photo of each animal, then let it guess</span></div>
  <div class="live"><b id="acclive">—</b><span>% right</span></div>
</div></div>

<div class="wrap">
  <h1>Show the model one photo of an animal. Can it find that animal again?</h1>
  <p class="sub">Pick <b>one example photo of each animal</b>. Every photo becomes 384 numbers; the closest one wins — <b>nothing is trained</b>.</p>


  <div class="stats">
    <div class="stat hero">
      <div class="lbl">Answers it got right</div>
      <div class="big"><span id="acc">—</span><em>%</em></div>
      <div id="accsub">&nbsp;</div>
    </div>
    <div class="stat">
      <div class="lbl">Right out of</div>
      <div class="v" id="okn">—</div>
    </div>
    <div class="stat">
      <div class="lbl">Pure guessing gets</div>
      <div class="v" id="chance">—</div>
    </div>
    <div class="stat">
      <div class="lbl">Better than guessing by</div>
      <div class="v acc" id="ratio">—</div>
      <div class="note">times</div>
    </div>
  </div>

  <div class="side">
    <div class="pcwrap">
      <span class="lbl">How often each animal is right</span>
      <div class="pc" id="pc"></div>
    </div>
    <div class="cmwrap">
      <span class="lbl">What it confuses — row is the animal, column is the answer</span>
      <div class="cm" id="cm"></div>
      <div class="note" id="cmtop"></div>
    </div>
  </div>

  <div class="tools">
    <div class="tool" style="flex:1 1 100%"><span class="lbl">Animals in the test</span>
      <div class="row" id="picks" style="gap:6px"></div>
      <div class="note" id="picknote" style="margin-top:2px"></div></div>
    <div class="tool" style="flex:1 1 320px"><span class="lbl">Which model answers</span>
      <div class="seg" id="models"></div>
      <div class="note" id="mdesc" style="margin-top:2px"></div></div>
    <div class="tool"><span class="lbl">Example photos shown per animal</span><div class="seg" id="ks"></div></div>
    <div class="tool" id="dstool" style="flex:1 1 100%;display:none">
      <span class="lbl">Where the example photos come from</span>
      <div class="seg" id="dsmode"></div>
      <div class="note" id="dsnote" style="margin-top:2px"></div></div>
    <div class="tool" style="flex:1 1 100%"><span class="lbl">Which example it compares against</span>
      <div class="seg" id="refmode"></div>
      <div class="note" id="refmodenote" style="margin-top:2px"></div></div>
    <div class="tool"><span class="lbl">Which animals it may answer with</span><div class="seg" id="grp"></div></div>
    <div class="tool"><span class="lbl">Change the examples</span><div class="row">
      <button id="shuffle">Pick different ones</button>
      <button id="allcolour">Use daytime photos</button>
      <button id="allir">Use night photos</button>
    </div></div>
    <div class="tool"><span class="lbl">Bring your own</span><div class="row">
      <button id="tryown">Upload a photo</button>
      <button id="myclass">Teach it a new animal</button>
    </div></div>
  </div>

  <section>
    <div class="head">
      <h2><i>01</i> The example photos it learns from</h2>
      <span class="note">Tap an animal to pick its photo yourself · <b style="color:var(--acc)">IR</b> = night shot, black and white · <b style="color:var(--ink)">×n</b> = n photos averaged together</span>
    </div>
    <div class="card">
      <div class="note" id="refnote" style="margin-bottom:10px"></div>
      <div class="grid" id="refs"></div>
    </div>
  </section>

  <section>
    <div class="head">
      <h2><i>02</i> What it answered</h2>
      <div class="seg">
        <button class="on" data-f="all">All</button>
        <button data-f="wrong">Mistakes only</button>
        <button data-f="colour">Daytime</button>
        <button data-f="ir">Night</button>
        <button data-f="near">Animal close</button>
        <button data-f="far">Animal far away</button>
      </div>
    </div>
    <div class="card">
      <div class="qgrid" id="qs"></div>
    </div>
  </section>

  <section>
    <div class="head"><h2><i>03</i> Which animals it finds easy</h2></div>
    <div class="card">
      <table id="per"><thead><tr><th>Animal</th><th>Got right</th><th></th></tr></thead><tbody></tbody></table>
    </div>
  </section>

  <div style="margin-top:4px">
    <button id="about">About the models, the data and the results</button>
  </div>
</div>

<dialog id="dlg"></dialog>
<dialog id="pick"></dialog>
<dialog id="mine">
  <div class="dhead"><h3>Teach it a new animal</h3>
    <button id="mclose" aria-label="Close" title="Close">×</button></div>
  <p class="note" style="margin:0 0 12px">
    Give it a name, choose one or more photos, and the model can answer with it
    immediately — <b style="color:var(--ink)">without being trained</b>. That is the whole
    point of the method.<br>
    Kept in your browser (just the 384 numbers and a thumbnail, not the photo itself), so
    it is still there after a refresh.
  </p>
  <div class="row" style="margin-bottom:10px">
    <input id="mname" placeholder="Name it, e.g. my cat" style="flex:1;min-width:180px;
      background:var(--panel2);border:1px solid var(--line);border-radius:9px;
      padding:8px 12px;color:var(--ink);font-family:inherit;font-size:.9rem">
    <input type="file" id="mfile" accept="image/*" multiple style="color:var(--dim)">
    <button id="msave" class="on">Save</button>
  </div>
  <div id="mstat" class="note"></div>
  <div id="mlist" class="grid" style="margin-top:12px"></div>
  <p class="note" style="margin:12px 0 0">
    An animal you save is answered with straight away. None of the 550 test photos is
    actually your animal, so the score can only stay the same or drop — that is what
    every extra choice costs. <b style="color:var(--ink)">Remove</b> it to put the score
    back.
  </p>
</dialog>
<dialog id="up">
  <div class="dhead"><h3>Upload a photo of your own</h3>
    <button id="upclose" aria-label="Close" title="Close">×</button></div>
  <p class="note" style="margin:0 0 12px">
    Choose a photo of an animal and the model compares it against the example photos you
    picked above. It all runs inside your browser;
    <b style="color:var(--ink)">the photo never leaves your computer</b>.<br>
    The first try downloads about 22 MB. That copy of the model is slightly compressed, so
    its answer can differ a little from the tables.
  </p>
  <div class="row" style="margin-bottom:12px">
    <input type="file" id="upfile" accept="image/*" style="color:var(--dim);flex:1">
    <button id="upgo" class="on">Identify</button>
  </div>
  <div id="upstat" class="note"></div>
  <div id="upres" style="margin-top:12px"></div>
</dialog>
<script src="ort/ort.wasm.min.js"></script>

<script>
const MODELS = __MODELS__;
// 50 is the largest round number every species can supply: the reference
// pool is camera-disjoint from the queries, and squirrel has only 64 in it.
const KS = [1, 5, 10, 30, 50];
const GROUPS = [
  ["all",    "All 11 animals",   "every animal in the test set"],
  ["seen",   "Were in the video", "the 6 animals the training video really shows"],
  ["proxy",  "Only a cousin was", "rabbit, cat and coyote \u2014 the video has a hare, "
                                 + "wild cats and a wolf instead"],
  ["unseen", "Never in the video", "the 2 animals the video never shows at all"],
];
let D=null, F={}, sel={}, model=MODELS[0], filt="all", K=1, openCls=null, grp="all";
// refmode "any": one reference set, used for every query, which is what the
// page did until now.  "match": two sets, one of each modality, and a query is
// compared against the set of its own kind -- a classmate asked for this, on
// the reasonable thought that over half of all comparisons currently cross the
// colour/infrared boundary.
let refmode="any";
let selBy={rgb:{}, ir:{}}, shortOf=[];

// Which project the EXAMPLE photos come from.  The queries never change: they
// are always this site's camera traps, because the question a deployment faces
// is "I have a photo of the animal, but not from here".
//   cct -- the same Caltech deployment as the queries: same cameras, same
//          habitat, same firmware.  The friendliest case a one-shot system gets.
//   ena -- ENA24, a different project in a different place.
let dsmode="cct";
let FE={}, enaByClass={};

// Measured on this page's own features, 200 paired draws, all 11 classes in
// both pools so species is controlled by construction:
//
//   references from     K    A      C     C-A   paired sd  C wins
//   this project        1   20.8   21.1  +0.29    1.20      55%
//   this project       10   35.5   35.5  +0.02    0.93      50%
//   a different one     1   17.5   18.6  +1.18    1.32      78%
//   a different one    10   27.1   29.3  +2.15    1.08      97%
//   a different one    30   28.5   32.4  +3.82    0.00     100%
//
// At 10 examples from another project the difference is 2.0x its own paired
// standard deviation and wins 97% of draws, which is the bar this project set
// for quoting a slice at all -- and the only place anything has cleared it.
// So this control is the project's result, not a feature.
const DS_NOTE = {
  cct: `The examples come from the <b style="color:var(--ink)">same Caltech `
     + `deployment as the test photos</b> — same cameras, same habitat, same `
     + `firmware. The friendliest case a one-shot system gets, and here `
     + `<b style="color:var(--ink)">C and A are level</b> (+0.3 points at one `
     + `example, +0.0 at ten).`,
  ena: `The examples now come from <b style="color:var(--ink)">ENA24, a `
     + `different project in a different place</b> — which is what a real `
     + `deployment faces: you have a photo of the animal, but not from this `
     + `site. Both models drop, and <b style="color:var(--acc)">the gap `
     + `between them opens</b>: at ten examples A loses 8.4 points and C only `
     + `6.3, so C − A goes from +0.0 to <b style="color:var(--acc)">+2.2 `
     + `points, winning 97% of 200 paired draws</b>. This is the one condition `
     + `where our model's advantage is larger than the noise.`
};

// Switching to match mode makes the headline jump, and the jump is NOT the
// effect of matching.  Both modes show ONE choice of examples, and this page's
// K=1 choice happens to be a lucky one for match and an unlucky one for any.
// Over 200 random choices, scored on the same draws, matching is 0.8 pp WORSE
// for A, 0.8 for C and 0.6 for A', winning 44-46% of them.  The one thing it
// does reliably is steady the result: the spread over choices falls from
// +-3.8 to +-3.4.  So the mode has to carry that number, or a visitor reads a
// 9-point win off a coin flip.
const MATCH_CAVEAT =
  ` <b style="color:var(--bad)">Do not read the jump as the effect:</b> both `
  + `modes show one choice of examples. Over 200 random choices matching is `
  + `<b style="color:var(--ink)">0.8 points worse</b> and wins 44% of them, `
  + `for all three models — what it does do is steady the answer (spread `
  + `±3.8 → ±3.4). Press <b style="color:var(--ink)">Pick different ones</b> `
  + `a few times and watch.`;
// animals the visitor switched off by hand, on top of whichever group is chosen
let dropped = new Set();

// The classes currently in play. Restricting them changes the task, so the
// chance level below is recomputed from this, never left at 1/11.
function active(){
  const base = grp==="all" ? D.classes
             : D.classes.filter((c,i)=>D.group[i]===grp);
  const kept = base.filter(c=>!dropped.has(c));
  // two is the smallest number that still poses a question
  return kept.length >= 2 ? kept : base;
}

const cosDot=(a,b,d)=>{let s=0;for(let i=0;i<d;i++)s+=a[i]*b[i];return s;};

function tileStyle(cls,k){
  // Percentage background-position, not pixels. With background-size
  // (cols*100)% the sheet is an exact integer multiple of the tile box, so
  // 0%..100% lands precisely on tile boundaries at every screen width.
  const c=D.cols, rows=1+Math.ceil(D.n_qry/c);
  const px=(k%c)/(c-1)*100, py=Math.floor(k/c)/(rows-1)*100;
  return `background-image:url(sprites/${cls}.jpg);background-size:${c*100}% ${rows*100}%;`
        +`background-position:${px}% ${py}%;`;
}

function idxOf(cls,k){ return D.byClass[cls][k]; }
function enaOf(cls,k){ return enaByClass[cls][k]; }

// Everything that reads a reference photo goes through these four, so a second
// pool costs one branch each instead of a copy of every renderer.
function hasEna(){ return !!(D.ena && D.ena.items); }
function refN(){ return dsmode==="ena" ? D.ena.n_ref : D.n_ref; }
function refVec(cls,k){
  return dsmode==="ena" ? evec(enaOf(cls,k)) : vec(idxOf(cls,k));
}
function refIr(cls,k){
  return dsmode==="ena" ? D.ena.items[enaOf(cls,k)].ir : D.items[idxOf(cls,k)].ir;
}
function refStyle(cls,k){
  if(dsmode!=="ena") return tileStyle(cls,k);
  const c=D.ena.cols;
  return `background-image:url(sprites/ena_${cls}.jpg);background-size:${c*100}% 100%;`
        +`background-position:${c>1?(k%c)/(c-1)*100:0}% 0%;`;
}
// Which models have features for the pool in use.  Without this, switching the
// pool would compare one model's ENA24 features against another's Caltech ones
// and the page would show a number that means nothing.
function modelsHere(){
  return dsmode==="ena" ? MODELS.filter(m=>D.ena.models.includes(m)) : MODELS;
}

function evec(i){
  const d=D.dim, a=FE[model], v=new Float32Array(d);
  let n=0;
  for(let j=0;j<d;j++){const x=a[i*d+j]/127;v[j]=x;n+=x*x;}
  n=Math.sqrt(n)||1;
  for(let j=0;j<d;j++)v[j]/=n;
  return v;
}
function vec(i){
  const d=D.dim, a=F[model], v=new Float32Array(d);
  let n=0;
  for(let j=0;j<d;j++){const x=a[i*d+j]/127;v[j]=x;n+=x*x;}
  n=Math.sqrt(n)||1;
  for(let j=0;j<d;j++)v[j]/=n;
  return v;
}

// Mean of the chosen unit vectors, re-normalised. This is exactly what
// cvdora/oneshot.py prototypes_from() does, so k>1 here is the same few-shot
// prototype the report measures, not a different recipe.
function protoFrom(cls, ks){
  const d=D.dim, m=new Float32Array(d);
  for(const k of ks){ const v=refVec(cls,k); for(let j=0;j<d;j++) m[j]+=v[j]; }
  let n=0;
  for(let j=0;j<d;j++){ m[j]/=ks.length; n+=m[j]*m[j]; }
  n=Math.sqrt(n)||1;
  for(let j=0;j<d;j++) m[j]/=n;
  return m;
}
function proto(cls){ return protoFrom(cls, sel[cls]); }

// The tiles of one class that are of one kind, up to k of them.
function tilesOf(cls, wantIR, k){
  const got=[];
  for(let t=0;t<refN() && got.length<k;t++)
    if(!!refIr(cls,t) === wantIR) got.push(t);
  return got;
}

// Fill both reference sets, and remember which classes could not supply K.
// This is the part of the request that cannot be honoured as asked: in this
// pool raccoon has ONE daytime photo and opossum two, while squirrel has seven
// night ones, so "K of each kind, the same K for every animal" caps at K=1.
// Rather than cap the whole page at 1, a class short of K uses what it has and
// the page says which ones and how many.
function fillByMod(){
  shortOf=[];
  D.classes.forEach((c,ci)=>{
    ["rgb","ir"].forEach(m=>{
      const got=tilesOf(c, m==="ir", K);
      selBy[m][c] = got.length ? got : sel[c].slice(0,1);
      if(got.length < K) shortOf.push([D.thai[ci], m, got.length]);
    });
  });
}

function classify(){
  const d=D.dim, cs=active().concat(mine());
  // in match mode two prototype sets, and a query meets the one of its own kind
  const sets = refmode==="match"
    ? {rgb: cs.map(c=>protoOf(c,"rgb")), ir: cs.map(c=>protoOf(c,"ir"))}
    : {any: cs.map(c=>protoOf(c))};
  const qs=D.queries.filter(q=>active().includes(q.cls));
  let ok=0; const res=[];
  for(const q of qs){
    const v=vec(q.i);
    const protos = refmode==="match" ? sets[q.ir?"ir":"rgb"] : sets.any;
    let best=0,bs=-2;
    for(let m=0;m<protos.length;m++){const s=cosDot(v,protos[m],d);if(s>bs){bs=s;best=m;}}
    const pred=cs[best], good=pred===q.cls;
    if(good)ok++;
    res.push({...q,pred,good});
  }
  return {res, acc:qs.length?100*ok/qs.length:0, ok, n:qs.length, nc:cs.length};
}

function kLabel(){
  if(refmode==="match"){
    const ns=[];
    D.classes.forEach(c=>["rgb","ir"].forEach(m=>ns.push(selBy[m][c].length)));
    const lo=Math.min(...ns), hi=Math.max(...ns);
    return lo===hi ? `${lo} of each kind` : `${lo}\u2013${hi} of each kind`;
  }
  const ns=[...new Set(D.classes.map(c=>sel[c].length))];
  return ns.length===1
    ? `${ns[0]} example photo${ns[0] > 1 ? "s" : ""} each`
    : `${Math.min(...ns)}–${Math.max(...ns)} example photos each`;
}

function render(){
  const {res,acc,ok,n,nc}=classify();
  const extra=mine().length;
  // the example row must show every class the model can answer with, the
  // visitor's own included, or a saved animal is invisible
  const cs=active().concat(mine());
  const chance = 100 / nc;
  document.getElementById("acc").textContent = acc.toFixed(1);
  document.getElementById("acclive").textContent = acc.toFixed(1);
  document.getElementById("okn").textContent = `${ok} / ${n}`;
  document.getElementById("chance").textContent = `${chance.toFixed(1)}%`;
  document.getElementById("ratio").textContent =
    chance > 0 ? `${(acc / chance).toFixed(1)}×` : "—";
  document.getElementById("accsub").textContent =
    `${kLabel()} · ${nc} animals to choose from${extra ? `, ${extra} added by you` : ""}`;
  document.querySelectorAll("[data-k]").forEach(b=>{
    b.className = (+b.dataset.k===K) ? "on" : "";
  });
  document.querySelectorAll("[data-g]").forEach(b=>{
    b.className = (b.dataset.g===grp) ? "on" : "";
  });
  document.querySelectorAll("[data-r]").forEach(b=>{
    b.className = (b.dataset.r===refmode) ? "on" : "";
  });
  document.querySelectorAll("[data-d]").forEach(b=>{
    b.className = (b.dataset.d===dsmode) ? "on" : "";
  });
  // ENA24 offers 30 photos per animal, not 50, and has no features for every
  // model: both limits are shown as a dead button rather than a surprise.
  document.querySelectorAll("[data-k]").forEach(b=>{
    b.disabled = +b.dataset.k > refN();
    if(b.disabled) b.title = `This pool has ${refN()} photos per animal`;
  });
  const here=modelsHere();
  document.querySelectorAll("[data-m]").forEach(b=>{
    b.className = (b.dataset.m===model) ? "on" : "";
    b.disabled = !here.includes(b.dataset.m);
    if(b.disabled) b.title = `No features for ${b.dataset.m} on this dataset`;
  });
  if(hasEna()) document.getElementById("dsnote").innerHTML = DS_NOTE[dsmode];
  // Forcing every reference to one kind is a different question from matching
  // each query to its own kind, and in match mode it would do nothing, so say
  // so rather than leave two buttons that look live and are not.
  ["allcolour","allir"].forEach(id=>{
    const b=document.getElementById(id);
    if(b){ b.disabled = refmode==="match";
           b.title = refmode==="match"
             ? "Not in this mode: each query already meets an example of its own kind"
             : ""; }
  });
  document.getElementById("refmodenote").innerHTML = refmode==="any"
    ? `One set of examples answers every photo. <b style="color:var(--ink)">About `
      + `half of all comparisons therefore cross the colour/infrared line</b> — `
      + `references are 56% infrared here, queries 59%.`
    : (shortOf.length
       ? `Each photo meets an example of its own kind. `
         + `<b style="color:var(--bad)">${shortOf.length} of ${2*D.classes.length} `
         + `sets could not supply ${K}</b>: `
         + shortOf.slice(0,4).map(([nm,m,got])=>
             `${nm} has ${got} ${m==="ir"?"night":"daytime"}`).join(", ")
         + (shortOf.length>4 ? ` and ${shortOf.length-4} more` : "")
         + ` — those use what they have, so K is not equal everywhere.`
         + MATCH_CAVEAT
       : `Each photo meets an example of its own kind, ${K} of each, every `
         + `animal the same.` + MATCH_CAVEAT);
  const inGroup = grp==="all" ? D.classes
                : D.classes.filter((c,i)=>D.group[i]===grp);
  const liveSet = new Set(cs);
  document.querySelectorAll("#picks .chip").forEach(b=>{
    const c = b.dataset.c, here = inGroup.includes(c);
    b.hidden = !here;
    b.setAttribute("aria-pressed", liveSet.has(c) ? "true" : "false");
  });
  const off = inGroup.filter(c=>!liveSet.has(c)).length;
  document.getElementById("picknote").textContent = off
    ? `${nc} of ${inGroup.length} animals in play · guessing would get ${(100/nc).toFixed(1)}%`
    : `all ${inGroup.length} in play · guessing would get ${(100/nc).toFixed(1)}%`;

  // per class, from the same run: counts in, accuracy out
  const per={};
  for(const r of res){ (per[r.cls]=per[r.cls]||[0,0])[1]++; if(r.good) per[r.cls][0]++; }
  const pcEl=document.getElementById("pc");
  pcEl.innerHTML="";
  const accs=Object.keys(per).map(c=>100*per[c][0]/per[c][1]);
  const top=Math.max(1,...accs);
  active().forEach(c=>{
    const p=per[c]; if(!p) return;
    const a=100*p[0]/p[1], ci=D.classes.indexOf(c);
    const el=document.createElement("div");
    el.title=`${D.thai[ci]}: ${p[0]} of ${p[1]} right`;
    el.innerHTML=`<div class="n"><b>${D.thai[ci]}</b><span class="v">${a.toFixed(0)}%</span></div>`
      +`<div class="sub">${p[0]} of ${p[1]} right</div>`
      +`<div class="bar${a<chance?" lo":""}"><i style="width:${Math.round(100*a/top)}%"></i></div>`;
    pcEl.appendChild(el);
  });

  // confusion, from the same run.  Columns include the visitor's own classes,
  // because the model can answer with them even though no photo belongs to one.
  const rows=active(), colsC=active().concat(mine());
  const M={};
  for(const c of rows) M[c]=Object.fromEntries(colsC.map(x=>[x,0]));
  for(const r of res) if(M[r.cls] && r.pred in M[r.cls]) M[r.cls][r.pred]++;
  const cm=document.getElementById("cm");
  cm.style.gridTemplateColumns=`auto repeat(${colsC.length},var(--cmc))`;
  cm.innerHTML="";
  const cell=(h,cl)=>{const e=document.createElement("div");e.className=cl;e.innerHTML=h;return e;};
  cm.appendChild(cell("","rl"));
  colsC.forEach(c=>{
    const ci=D.classes.indexOf(c);
    cm.appendChild(cell(ci<0?c:D.thai[ci],"hd"));
  });
  rows.forEach(t=>{
    const ti=D.classes.indexOf(t);
    const tot=colsC.reduce((a,c)=>a+M[t][c],0) || 1;
    cm.appendChild(cell(`<b style="color:var(--ink)">${D.thai[ti]}</b>`,"rl"));
    colsC.forEach(p=>{
      const v=M[t][p], f=Math.round(100*v/tot);
      const base=t===p?"var(--acc)":"var(--bad)";
      const e=cell(v||"", "c"+(t===p?" d":""));
      e.style.background=`color-mix(in srgb, ${base} ${f}%, var(--panel2))`;
      const pi=D.classes.indexOf(p);
      e.title=`${v} of ${tot} ${D.thai[ti]} photos answered `
             +`“${pi<0?p:D.thai[pi]}” (${f}%)`;
      cm.appendChild(e);
    });
  });
  // the three mistakes it makes most, named rather than left to be hunted for
  const pairs=[];
  for(const t of rows) for(const p of colsC) if(t!==p && M[t][p]) pairs.push([t,p,M[t][p]]);
  pairs.sort((a,b)=>b[2]-a[2]);
  document.getElementById("cmtop").innerHTML = pairs.length
    ? "Most often: " + pairs.slice(0,3).map(([t,p,v])=>{
        const ti=D.classes.indexOf(t), pi=D.classes.indexOf(p);
        return `<b style="color:var(--ink)">${D.thai[ti]} → ${pi<0?p:D.thai[pi]}</b> (${v})`;
      }).join(" · ")
    : "";

  const refs=document.getElementById("refs");
  refs.classList.toggle("match", refmode==="match");
  refs.innerHTML="";
  cs.forEach(c=>{
    const ci=D.classes.indexOf(c);
    const el=document.createElement("div");
    el.className="sp";
    if(ci<0){
      // one of the visitor's own: it has a thumbnail, not a place in a sprite
      // sheet, and sel[] holds nothing for it
      const m=(CUSTOM[model]||{})[c]; if(!m) return;
      el.innerHTML=`<div style="position:relative">`
        +`<img src="${m.t}" style="width:100%;aspect-ratio:4/3;object-fit:cover;display:block">`
        +`<span class="badge" style="left:auto;right:5px">yours</span>`
        +(m.k>1?`<span class="badge">×${m.k}</span>`:"")
        +`</div><div class="nm"><b>${c}</b>your own · tap to manage</div>`;
      el.onclick=()=>{renderMine();document.getElementById("mine").showModal();};
      refs.appendChild(el); return;
    }
    if(refmode==="match"){
      const kr=selBy.rgb[c], ki=selBy.ir[c];
      // ONE badge, not two: "day xN" on the left and "IR xN" on the right
      // collided on a 122px card as soon as N reached two digits.  Left is
      // always the daytime one, so marking the right half is enough, and the
      // counts go in the caption where they cannot overlap anything.
      el.innerHTML=`<div style="position:relative"><span class="pair">`
        +`<span class="tile" style="${refStyle(c,kr[0])}"></span>`
        +`<span class="tile" style="${refStyle(c,ki[0])}"></span></span>`
        +`<span class="badge" style="left:auto;right:5px;color:var(--acc)">IR</span>`
        +`</div><div class="nm"><b>${D.thai[ci]}</b>day ×${kr.length} · `
        +`IR ×${ki.length} — whichever matches</div>`;
      el.onclick=()=>openPicker(c);
      refs.appendChild(el); return;
    }
    const ks=sel[c];
    el.innerHTML=`<div style="position:relative"><span class="tile" style="${refStyle(c,ks[0])}"></span>`
      +(refIr(c,ks[0])?`<span class="badge" style="color:var(--acc)">IR</span>`:"")
      +(ks.length>1?`<span class="badge" style="left:auto;right:5px">×${ks.length}</span>`:"")
      +`</div><div class="nm"><b>${D.thai[ci]}</b></div>`;
    el.onclick=()=>openPicker(c);
    refs.appendChild(el);
  });

  const qs=document.getElementById("qs");
  qs.innerHTML="";
  const shown=res.filter(r=> filt==="all" || (filt==="wrong"&&!r.good)
                || (filt==="ir"&&r.ir) || (filt==="colour"&&!r.ir)
                || (filt==="near"&&r.size==="near") || (filt==="far"&&r.size==="far"));
  if(!shown.length) qs.innerHTML=`<div class="note">No images in this group</div>`;
  shown.forEach(r=>{
    const el=document.createElement("div");
    el.className="q "+(r.good?"ok":"no");
    const th=labelOf;
    el.innerHTML=`<span class="tile" style="${tileStyle(r.cls,r.tile)}"></span>`
      +`<div class="cap">`+(r.good
          ? `✓ ${th(r.cls)}`
          : `✗ answered <i>${th(r.pred)}</i><br>it was a ${th(r.cls)}`)
      +`</div>`
      +(r.ir?`<span class="badge" style="color:var(--acc)">IR</span>`:"");
    qs.appendChild(el);
  });

  const tb=document.querySelector("#per tbody");
  tb.innerHTML="";
  cs.forEach(c=>{
    const ci=D.classes.indexOf(c);
    const g=res.filter(r=>r.cls===c), nk=g.filter(r=>r.good).length;
    const p=g.length?100*nk/g.length:0;
    tb.insertAdjacentHTML("beforeend",
      `<tr><td>${D.thai[ci]}</td>`
      +`<td class="n">${nk}/${g.length}</td>`
      +`<td style="width:45%"><div class="bar"><i style="width:${p}%"></i></div></td></tr>`);
  });
}

function openPicker(cls){
  openCls=cls;
  const d=document.getElementById("pick");
  const ci=D.classes.indexOf(cls);
  // In match mode the set a photo belongs to is decided by the photo: tapping a
  // night shot edits the night set.  Without this the picker edited sel[],
  // which match mode never reads, so it looked live and did nothing.
  const setFor=k => refmode==="match"
    ? selBy[refIr(cls,k) ? "ir" : "rgb"][cls]
    : sel[cls];
  const writeFor=(k,v) => {
    if(refmode==="match") selBy[refIr(cls,k) ? "ir" : "rgb"][cls]=v;
    else sel[cls]=v;
  };
  let tiles="";
  for(let k=0;k<refN();k++){
    const on=setFor(k).includes(k), ir=refIr(cls,k);
    tiles+=`<div class="q ${on?"ok":""}" data-t="${k}" style="cursor:pointer">`
      +`<span class="tile" style="${refStyle(cls,k)}"></span>`
      +(ir?`<span class="badge" style="color:var(--acc)">IR</span>`:"")
      +(on?`<div class="cap">✓ using this</div>`:"")+`</div>`;
  }
  d.innerHTML=`<div class="dhead"><h3>${D.thai[ci]}</h3>`
    +`<button data-close aria-label="Close" title="Close">×</button></div>`
    +`<p class="note" style="margin:0 0 12px">Tap a photo to use it or drop it · at least one must stay `
    +`<b style="color:var(--ink)">using ${refmode==="match"
        ? `${selBy.rgb[cls].length} daytime and ${selBy.ir[cls].length} night`
        : sel[cls].length} right now</b></p>`
    +`<div class="qgrid">${tiles}</div>`
    ;
  d.querySelectorAll("[data-t]").forEach(el=>el.onclick=()=>{
    const k=+el.dataset.t, cur=setFor(k);
    if(cur.includes(k)){ if(cur.length>1) writeFor(k, cur.filter(x=>x!==k)); }
    else writeFor(k, [...cur,k].sort((a,b)=>a-b));
    render(); openPicker(cls);
  });
  d.querySelector("[data-close]").onclick=()=>d.close();
  if(!d.open) d.showModal();
}

function setK(k){
  K=k;
  D.classes.forEach(c=>{
    sel[c]=Array.from({length:Math.min(k,refN())},(_,i)=>i);
  });
  fillByMod();
  note("");
  render();
}

function shuffle(){
  D.classes.forEach(c=>{
    const idx=[...Array(refN()).keys()];
    for(let i=idx.length-1;i>0;i--){
      const j=Math.floor(Math.random()*(i+1));
      [idx[i],idx[j]]=[idx[j],idx[i]];
    }
    sel[c]=idx.slice(0,Math.min(K,refN())).sort((a,b)=>a-b);
    // and a fresh draw within each kind, so "Pick different ones" means the
    // same thing in match mode as it does in any mode
    ["rgb","ir"].forEach(m=>{
      const of=idx.filter(t=>(!!refIr(c,t)) === (m==="ir"));
      selBy[m][c] = of.length ? of.slice(0,Math.min(K,of.length)).sort((a,b)=>a-b)
                              : sel[c].slice(0,1);
    });
  });
  note("");
  render();
}

// Pick every species' reference images of one modality.  This is not
// decoration: it is the experiment, in a form a visitor can run.
//
// The note used to say that night references are "the one situation where C
// does better than A" and that on daytime references A wins by 0.7.  That came
// from src/'s E3, which drops four classes and samples its own episodes.  On
// THIS page's eleven classes, 200 paired draws, C is ahead with either kind:
// daytime references +0.42 pp (64% of draws), night references +0.80 pp (74%).
// What replicates across both measurements is the ORDERING -- C's lead is
// bigger when the reference is infrared -- not the sign on daytime, so the
// note now says only the part that holds.
function allOf(wantIR){
  const none=[];
  D.classes.forEach((c,ci)=>{
    const got=[];
    for(let k=0;k<refN() && got.length<K;k++)
      if(!!refIr(c,k) === wantIR) got.push(k);
    if(!got.length) none.push(D.thai[ci]); else sel[c]=got;
  });
  render();
  const kind = wantIR ? "night" : "daytime";
  note(none.length
    ? `⚠ There is no ${kind} photo of <b style="color:var(--ink)">${none.join(" or ")}</b> `
      +`to offer, so it kept the one it had`
    : (wantIR
       ? `Every example is now a night shot. A flash-lit animal fills more of the `
         +`frame than a daytime one does, and on the same queries this is the `
         +`<b style="color:var(--ink)">better kind of example for both models</b> — `
         +`and where <b style="color:var(--acc)">C's lead over A is largest</b> `
         +`(+0.8 points, 74% of 200 draws, against +0.4 and 64% on daytime). `
         +`Switch models and watch.`
       : `Every example is now a daytime shot — the <b style="color:var(--ink)">worse `
         +`kind of example</b>: about 2 points below night shots for both models, `
         +`on the very same queries`));
}
const allColour = () => allOf(false);
const allIR     = () => allOf(true);

function note(h){ document.getElementById("refnote").innerHTML=h; }

// ---- upload mode -----------------------------------------------------
// The backbone runs here, in the page, through onnxruntime-web. Everything it
// needs is one of this artifact's own files, because the page may not fetch
// from another host; and the 22 MB graph is only fetched when someone uses
// the feature.
const SESS = {};
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];

// ---- the visitor's own classes ---------------------------------------
// A class here is exactly what a class is in the method: one unit vector. It
// is stored per model, because a feature from model A means nothing to C.
const LSKEY = "oneshot.custom.v1";
let CUSTOM = {};                       // model -> {name: {f:[384 int8], t:dataURL}}
// There is no switch for these: an animal the visitor saved is one the model
// answers with, and Remove in the dialog is how it leaves.

function loadCustom(){
  try { CUSTOM = JSON.parse(localStorage.getItem(LSKEY) || "{}") || {}; }
  catch (e) { CUSTOM = {}; }
}
function saveCustom(){
  try { localStorage.setItem(LSKEY, JSON.stringify(CUSTOM)); } catch (e) {}
}
function mine(){ return Object.keys(CUSTOM[model] || {}); }

// mod is "rgb" or "ir" in match mode, undefined otherwise.  A class the
// visitor taught has one vector and no modality, so it ignores mod.
function protoOf(c, mod){
  const m = CUSTOM[model] || {};
  if (!(c in m))
    return (refmode==="match" && mod) ? protoFrom(c, selBy[mod][c]) : proto(c);
  const q = m[c].f, v = new Float32Array(q.length);
  let n = 0;
  for (let i = 0; i < q.length; i++){ v[i] = q[i] / 127; n += v[i] * v[i]; }
  n = Math.sqrt(n) || 1;
  for (let i = 0; i < v.length; i++) v[i] /= n;
  return v;
}
function labelOf(c){
  const i = D.classes.indexOf(c);
  return i < 0 ? c : D.thai[i];
}
function quant(v){
  return Array.from(v, x => Math.max(-127, Math.min(127, Math.round(x * 127))));
}
function thumbOf(img){
  const c = document.createElement("canvas");
  c.width = 96; c.height = 72;
  c.getContext("2d").drawImage(img, 0, 0, 96, 72);
  return c.toDataURL("image/jpeg", 0.7);
}

function upnote(h){ document.getElementById("upstat").innerHTML = h; }

async function session(m){
  if (SESS[m]) return SESS[m];
  const files = (D.onnx || {})[m];
  if (!files || !files.length)
    throw new Error(`Model ${m} has no graph for this mode (available: `
                    + `${Object.keys(D.onnx || {}).join(", ") || "none"})`);
  upnote(`Loading model ${m} (~22 MB in ${files.length} parts), once only ...`);
  // An ABSOLUTE url, not "ort/". ORT loads its .mjs with a dynamic
  // import(), and a bare "ort/..." is read as a module specifier, not a
  // path, so the browser refuses it with "Failed to resolve module
  // specifier". Resolving against document.baseURI makes it a real url.
  ort.env.wasm.wasmPaths = new URL("ort/", document.baseURI).href;
  ort.env.wasm.numThreads = 1;          // no cross-origin isolation here
  // Served as .txt in several parts: this host serves no .onnx extension,
  // and the publishing client refuses one file of ~22 MB while small ones go
  // through. ORT is handed a Uint8Array either way, so joining the parts
  // reproduces the original graph byte for byte -- the features are the same
  // ones the evaluation used. The parts are fetched in parallel and joined in
  // order.
  const bufs = await Promise.all(files.map(async (f, i) => {
    const r = await fetch(f);
    if (!r.ok) throw new Error(`Part ${i + 1} of ${files.length} failed to load (HTTP ${r.status})`);
    return r.arrayBuffer();
  }));
  const total = bufs.reduce((n, b) => n + b.byteLength, 0);
  const buf = new Uint8Array(total);
  let off = 0;
  for (const b of bufs) { buf.set(new Uint8Array(b), off); off += b.byteLength; }
  SESS[m] = await ort.InferenceSession.create(buf,
                                              {executionProviders:["wasm"]});
  return SESS[m];
}

// Is this photo infrared?  Exactly scripts/tag_ir.py's rule -- the 99th
// percentile of the per-pixel channel spread, not the mean, because a JPEG's
// chroma noise and a coloured timestamp banner put a few coloured pixels in an
// otherwise grey frame.  Needed so that in match mode an uploaded photo meets
// the reference set of its own kind, the same as every query on the page.
function isIR(img){
  const w=64, h=48, c=document.createElement("canvas");
  c.width=w; c.height=h;
  const ctx=c.getContext("2d");
  ctx.imageSmoothingEnabled=true; ctx.imageSmoothingQuality="high";
  ctx.drawImage(img,0,0,w,h);
  const px=ctx.getImageData(0,0,w,h).data, sp=new Array(w*h);
  for(let i=0;i<w*h;i++){
    const r=px[i*4], g=px[i*4+1], b=px[i*4+2];
    sp[i]=Math.max(r,g,b)-Math.min(r,g,b);
  }
  sp.sort((a,b)=>a-b);
  return sp[Math.min(sp.length-1, Math.floor(0.99*sp.length))] <= 8;
}

// person 4's transform: squash to 224x224 -- no crop -- then ImageNet stats.
//
// imageSmoothingQuality matters here and the default is wrong for us. The
// reference features this photo gets compared against came from PIL, through
// torchvision Resize((224,224)), which is bilinear WITH antialias. A browser's
// default downscale is cheaper than that, and measured against the cached fp32
// feature of the same image it costs about 0.012 of cosine on average and
// 0.042 on the worst image, where a properly antialiased filter costs 0.003.
// Dropping the antialias altogether -- nearest -- costs 0.088, so this is the
// axis that matters, not the int8 quantisation (0.004).
function toTensor(img){
  const c = document.createElement("canvas");
  c.width = 224; c.height = 224;
  const ctx = c.getContext("2d");
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(img, 0, 0, 224, 224);
  const px = ctx.getImageData(0, 0, 224, 224).data;
  const out = new Float32Array(3 * 224 * 224);
  for (let i = 0, n = 224 * 224; i < n; i++)
    for (let ch = 0; ch < 3; ch++)
      out[ch * n + i] = (px[i * 4 + ch] / 255 - MEAN[ch]) / STD[ch];
  return new ort.Tensor("float32", out, [1, 3, 224, 224]);
}

async function embed(file){
  const url = URL.createObjectURL(file);
  const img = new Image();
  await new Promise((ok, no) => { img.onload = ok; img.onerror = no; img.src = url; });
  const s = await session(model);
  const out = await s.run({image: toTensor(img)});
  const v = Float32Array.from(out[Object.keys(out)[0]].data);
  let n = 0; for (const x of v) n += x * x; n = Math.sqrt(n) || 1;
  for (let i = 0; i < v.length; i++) v[i] /= n;
  return {v, img, url};
}

async function addClass(name, files){
  const st = document.getElementById("mstat");
  try {
    st.innerHTML = `Reading ${files.length} image(s) ...`;
    const acc = new Float32Array(D.dim);
    let thumb = null;
    for (const f of files){
      const {v, img} = await embed(f);
      for (let i = 0; i < D.dim; i++) acc[i] += v[i];
      if (!thumb) thumb = thumbOf(img);
    }
    // same prototype rule as everywhere else: mean of unit vectors, renormalised
    let n = 0; for (let i = 0; i < D.dim; i++){ acc[i] /= files.length; n += acc[i]*acc[i]; }
    n = Math.sqrt(n) || 1;
    for (let i = 0; i < D.dim; i++) acc[i] /= n;
    CUSTOM[model] = CUSTOM[model] || {};
    CUSTOM[model][name] = {f: quant(acc), t: thumb, k: files.length};
    saveCustom();
    st.innerHTML = `Saved <b style="color:var(--ink)">${name}</b> `
                 + `from ${files.length} photo(s) — it is in the example row now, `
                 + `and the model can answer with it`;
    renderMine(); render();
  } catch (e) {
    st.innerHTML = `<b style="color:var(--bad)">${e.message}</b>`;
  }
}

function renderMine(){
  const el = document.getElementById("mlist");
  const m = CUSTOM[model] || {};
  const names = Object.keys(m);
  el.innerHTML = names.length ? "" :
    `<div class="note">No classes of yours yet for model ${model}</div>`;
  for (const nm of names){
    const d = document.createElement("div");
    d.className = "sp";
    d.style.cursor = "default";
    d.innerHTML = `<img src="${m[nm].t}" style="width:100%;aspect-ratio:4/3;`
      + `object-fit:cover;display:block">`
      + `<div class="nm"><b>${nm}</b>${m[nm].k} photo(s)</div>`;
    // a button, because tapping the card to delete it loses work by accident
    const bar = document.createElement("div");
    bar.style.padding = "0 8px 8px";
    const rm = document.createElement("button");
    rm.textContent = "Remove";
    rm.style.width = "100%";
    rm.onclick = () => {
      delete CUSTOM[model][nm];
      saveCustom(); renderMine(); render();
      document.getElementById("mstat").innerHTML =
        `Removed <b style="color:var(--ink)">${nm}</b>`;
    };
    bar.appendChild(rm);
    d.appendChild(bar);
    el.appendChild(d);
  }
}

async function classifyUpload(file){
  const url = URL.createObjectURL(file);
  const img = new Image();
  await new Promise((ok, no) => { img.onload = ok; img.onerror = no; img.src = url; });
  let s;
  try { s = await session(model); }
  catch (e) { upnote(`<b style="color:var(--bad)">${e.message}</b>`); return; }
  upnote("Computing ...");
  const t0 = performance.now();
  const out = await s.run({image: toTensor(img)});
  const v = Float32Array.from(out[Object.keys(out)[0]].data);
  let n = 0; for (const x of v) n += x * x; n = Math.sqrt(n) || 1;
  for (let i = 0; i < v.length; i++) v[i] /= n;

  const cs = active().concat(mine());
  const mod = refmode==="match" ? (isIR(img) ? "ir" : "rgb") : null;
  const scored = cs.map(c => ({c, s: cosDot(v, protoOf(c, mod), D.dim)}))
                   .sort((a, b) => b.s - a.s);
  upnote(`Done in ${Math.round(performance.now() - t0)} ms · `
         + `compared against your chosen references (${kLabel()}, model ${model})`
         + (mod ? ` · it read your photo as <b style="color:var(--ink)">`
                  + `${mod==="ir" ? "infrared" : "colour"}</b>, so it used the `
                  + `${mod==="ir" ? "night" : "daytime"} examples` : ""));
  const th = labelOf;
  document.getElementById("upres").innerHTML =
    `<div class="row" style="align-items:flex-start;gap:16px">`
    + `<img src="${url}" style="width:190px;border-radius:10px">`
    + `<table style="flex:1;min-width:220px"><tbody>`
    + scored.slice(0, 5).map((r, i) =>
        `<tr><td>${i ? "" : "<b>"}${th(r.c)}${i ? "" : "</b>"} `
        + `<span class="note">${r.c}</span></td>`
        + `<td class="n">${r.s.toFixed(3)}</td>`
        + `<td style="width:45%"><div class="bar"><i style="width:`
        + `${Math.max(0, Math.min(100, r.s * 100))}%"></i></div></td></tr>`).join("")
    + `</tbody></table></div>`;
}

fetch("data.json").then(r=>{
  if(!r.ok) throw new Error("HTTP "+r.status);
  return r.json();
}).then(j=>{
  D=j;
  D.byClass={};
  D.items.forEach((it,i)=>{(D.byClass[it.cls]=D.byClass[it.cls]||[])[it.tile]=i;});
  D.queries=D.items.map((it,i)=>({...it,i})).filter(it=>it.kind==="qry");
  for(const m of MODELS){
    const bin=atob(D.feats[m]), a=new Int8Array(bin.length);
    for(let i=0;i<bin.length;i++)a[i]=bin.charCodeAt(i)<<24>>24;
    F[m]=a;
  }
  if(D.ena && D.ena.items){
    enaByClass={};
    D.ena.items.forEach((it,i)=>{
      (enaByClass[it.cls]=enaByClass[it.cls]||[])[it.tile]=i;
    });
    for(const m of D.ena.models){
      const bin=atob(D.ena.feats[m]), a=new Int8Array(bin.length);
      for(let i=0;i<bin.length;i++)a[i]=bin.charCodeAt(i)<<24>>24;
      FE[m]=a;
    }
  }
  const MODEL_DESC = {
    "A":  ["straight off the shelf",
           "Meta's DINO, trained on ordinary internet photos. It has never seen a wild "
           + "animal or a camera trap. This is the one to beat."],
    "C":  ["we showed it video",
           "We took A and let it watch 758 clips of wild animals, without ever telling "
           + "it which animal was which. This is our model."],
    "A'": ["we showed it still frames",
           "We took A and showed it single frames pulled from the very same clips. "
           + "Same material, same budget \u2014 only the method is different."]
  };
  function modelNote(){
    const d = MODEL_DESC[model];
    const el = document.getElementById("mdesc");
    if(el && d) el.innerHTML = `<b>${model}</b> · ${d[1]}`;
  }
  const mb=document.getElementById("models");
  MODELS.forEach(m=>{
    const b=document.createElement("button");
    const d = MODEL_DESC[m];
    b.textContent = d ? `${m} · ${d[0]}` : m;
    b.dataset.m = m;
    b.className=m===model?"on":"";
    b.onclick=()=>{model=m;modelNote();render();};
    mb.appendChild(b);
  });
  modelNote();
  const pk=document.getElementById("picks");
  D.classes.forEach((c,i)=>{
    const b=document.createElement("button");
    b.className="chip"; b.type="button"; b.dataset.c=c;
    b.textContent=D.thai[i];
    b.onclick=()=>{
      if(dropped.has(c)) dropped.delete(c); else dropped.add(c);
      note(""); render();
    };
    pk.appendChild(b);
  });
  const gb=document.getElementById("grp");
  GROUPS.filter(g=>g[0]==="all"||D.group.includes(g[0])).forEach(g=>{
    const b=document.createElement("button");
    b.textContent=g[1]; b.dataset.g=g[0]; b.title=g[2];
    b.onclick=()=>{grp=g[0];dropped.clear();note("");render();};
    gb.appendChild(b);
  });
  const kb=document.getElementById("ks");
  KS.filter(k=>k<=D.n_ref).forEach(k=>{
    const b=document.createElement("button");
    b.textContent=k; b.dataset.k=k;
    b.onclick=()=>setK(k);
    kb.appendChild(b);
  });
  if(hasEna()){
    document.getElementById("dstool").style.display="";
    const db=document.getElementById("dsmode");
    [["cct","This project"],["ena","A different project"]].forEach(([v,label])=>{
      const b=document.createElement("button");
      b.textContent=label; b.dataset.d=v;
      b.onclick=()=>{
        dsmode=v;
        // a model with no features for this pool cannot answer here
        if(!modelsHere().includes(model)){ model=modelsHere()[0]; modelNote(); }
        setK(Math.min(K, refN()));          // setK refills both reference sets
      };
      db.appendChild(b);
    });
  }
  const rm=document.getElementById("refmode");
  [["any","Any photo"],["match","Match the photo"]].forEach(([v,label])=>{
    const b=document.createElement("button");
    b.textContent=label; b.dataset.r=v;
    b.onclick=()=>{refmode=v; fillByMod(); note(""); render();};
    rm.appendChild(b);
  });
  document.getElementById("shuffle").onclick=shuffle;
  document.getElementById("allcolour").onclick=allColour;
  document.getElementById("allir").onclick=allIR;
  const up=document.getElementById("up");
  document.getElementById("tryown").onclick=()=>{
    document.getElementById("upres").innerHTML="";
    upnote(typeof ort === "undefined"
      ? `<b style="color:var(--bad)">onnxruntime failed to load</b> — this mode is unavailable`
      : `Your photo will go through model <b style="color:var(--ink)">${model}</b> `
        + `(change it with the buttons above before choosing a file)`);
    up.showModal();
  };
  document.getElementById("upclose").onclick=()=>up.close();
  let upfilePick=null;
  document.getElementById("upfile").onchange=e=>{
    upfilePick=(e.target.files && e.target.files[0]) || null;
    document.getElementById("upres").innerHTML="";
    upnote(upfilePick
      ? `<b style="color:var(--ink)">${upfilePick.name}</b> chosen — press `
        + `<b style="color:var(--ink)">Identify</b>`
      : `No photo chosen yet`);
  };
  document.getElementById("upgo").onclick=()=>{
    if(!upfilePick){ upnote(`<b style="color:var(--bad)">Choose a photo first</b>`); return; }
    classifyUpload(upfilePick);
  };
  loadCustom();
  const mi=document.getElementById("mine");
  document.getElementById("myclass").onclick=()=>{
    document.getElementById("mstat").innerHTML = typeof ort === "undefined"
      ? `<b style="color:var(--bad)">onnxruntime failed to load</b> — this mode is unavailable`
      : `New animals will be stored for model <b style="color:var(--ink)">${model}</b>`;
    renderMine(); mi.showModal();
  };
  document.getElementById("mclose").onclick=()=>mi.close();
  let staged=[];
  document.getElementById("mfile").onchange=e=>{
    staged=[...(e.target.files||[])];
    document.getElementById("mstat").innerHTML = staged.length
      ? `${staged.length} photo(s) chosen — press <b style="color:var(--ink)">Save</b>`
      : `No photo chosen yet`;
  };
  document.getElementById("msave").onclick=()=>{
    const st=document.getElementById("mstat");
    const nm=(document.getElementById("mname").value||"").trim();
    if(!nm){ st.innerHTML=`<b style="color:var(--bad)">Give it a name first</b>`; return; }
    if(!staged.length){ st.innerHTML=`<b style="color:var(--bad)">Choose at least one photo</b>`; return; }
    addClass(nm, staged).then(()=>{
      staged=[];
      document.getElementById("mfile").value="";
      document.getElementById("mname").value="";
    });
  };
  document.querySelectorAll("[data-f]").forEach(b=>b.onclick=()=>{
    filt=b.dataset.f;
    document.querySelectorAll("[data-f]").forEach(x=>x.className="");
    b.className="on"; render();
  });
  document.getElementById("about").onclick=()=>{
    const d=document.getElementById("dlg");
    d.innerHTML=`<div class="dhead"><h3>The models compared</h3>`
      +`<button onclick="document.getElementById('dlg').close()" aria-label="Close" `
      +`title="Close">×</button></div>`
      +`
      <p class="note">All three are the same ViT-S/16 and differ only in how they were
      trained. <b style="color:var(--ink)">No classifier is trained</b>: a prediction is
      the nearest reference by cosine distance.</p>
      <table><tbody>
      <tr><td><b>A</b></td><td class="note">DINO trained on ImageNet stills, left alone</td></tr>
      <tr><td><b>C</b></td><td class="note">A, fine-tuned on <b style="color:var(--ink)">wildlife video</b> with DoRA (ICLR 2024), no labels</td></tr>
      <tr><td><b>A&#39;</b></td><td class="note">A, fine-tuned on <b style="color:var(--ink)">single frames pulled from the same clips</b> with DINO \u2014 same material and budget as C, so C vs A&#39; isolates the method</td></tr>
      </tbody></table>
      <p class="note">Research question: does fine-tuning on video improve one-shot species recognition on camera-trap images?</p>

      <h4 style="margin:16px 0 6px">The data</h4>
      <table><tbody>
      <tr><td style="white-space:nowrap"><b>Training</b></td><td class="note">
        <b style="color:var(--ink)">MammalNet</b> — YouTube clips containing animals,
        <b style="color:var(--ink)">758 clips, about 11.8 hours</b>, 10 species ·
        <b style="color:var(--ink)">no labels used</b> (self-supervised)</td></tr>
      <tr><td style="white-space:nowrap"><b>On this page</b></td><td class="note">
        model A opens at <b style="color:var(--ink)">__ACC1__%</b> with 1 example and
        <b style="color:var(--ink)">__ACC5__%</b> with 5, against
        <b style="color:var(--ink)">20.5% \u00b1 4.0</b> and <b style="color:var(--ink)">34.7%</b>
        in the report, which averages 100 random draws from a larger pool. This page shows
        one draw from __NREF__ photos per species.</td></tr>
      <tr><td style="white-space:nowrap"><b>Testing</b></td><td class="note">
        <b style="color:var(--ink)">Caltech Camera Traps</b> — real camera-trap photos from
        California, 11 species, <b style="color:var(--ink)">3,337 images</b> · this page uses
        the <b style="color:var(--ink)">550</b> the report uses<br>
        <b style="color:var(--ink)">Reference and query come from different cameras</b>,
        otherwise the model can recognise the background instead</td></tr>
      </tbody></table>

      <h4 style="margin:16px 0 6px">How they were trained</h4>
      <p class="note">
      C and A′ both start from <b style="color:var(--ink)">the same weights, A</b>, and
      continue on <b style="color:var(--ink)">the same clips and frames with the same
      budget</b>. Only the method differs, which is what makes C vs A′ a one-factor
      comparison.</p>
      <table><tbody>
      <tr><td class="note">Architecture</td><td class="n">ViT-S/16 (21M parameters)</td></tr>
      <tr><td class="note">batch</td><td class="n">8</td></tr>
      <tr><td class="note">Peak learning rate</td><td class="n">1.56e-5</td></tr>
      <tr><td class="note">Optimizer steps</td><td class="n">~6,000</td></tr>
      <tr><td class="note">Numeric precision</td><td class="n">fp16</td></tr>
      <tr><td class="note">Damage control</td><td class="n">freeze blocks 0-8 · warm the head first (LP-FT) · grayscale 0.6</td></tr>
      </tbody></table>
      <p class="note">About 1.8 hours per configuration on a Colab L4</p>

      <h4 style="margin:16px 0 6px">Nothing is trained at use time</h4>
      <p class="note">
      Registering a species = push its reference image through the model, keep the
      384-number vector.<br>
      Predicting = push the new image through, measure the angle (cosine) to each stored
      vector, nearest wins.<br>
      <b style="color:var(--ink)">No classifier, no gradients, nothing to train.</b>
      Adding a twelfth species is adding one more vector, which you can try with
      <b style="color:var(--ink)">Teach it a new animal</b>.</p>
      <h4 style="margin:16px 0 6px">What the species buttons measure</h4>
      <p class="note">Over 200 reference draws at 5 examples each, C minus A:
      <b style="color:var(--ink)">+1.1</b> on the six species the video showed,
      <b style="color:var(--ink)">+3.3</b> on the two it never showed, and
      <b style="color:var(--bad)">\u22120.9</b> on the three it showed only a relative of.
      The genus proxies are the only group that loses \u2014 but per class the pattern does
      not follow the video at all: opossum (never filmed) and squirrel (113 clips) gain
      most, while bobcat and fox, both filmed, lose. The gain is a shift in which
      prototype wins, not knowledge about an animal.</p>
      <p class="note"><b style="color:var(--ink)">Conditions of the query</b> \u2014 daylight
      or infrared, animal near or far, which camera \u2014 give C
      <b style="color:var(--ink)">no advantage</b> once species are held fixed. The
      <b style="color:var(--ink)">reference</b> does: with infrared references C beats A by
      0.6, with colour references it loses by 0.7. Video fine-tuning helps most where the
      single reference carries the least information.</p>
      <p class="note"><b style="color:var(--ink)">Why so many mistakes</b><br>
      We swapped in references from a different dataset (ENA24, the eastern United States,
      same species) and accuracy <b style="color:var(--ink)">fell by 10 points</b>. Cropping
      the references down to the animal <b style="color:var(--ink)">bought nothing</b>.<br>
      So the matching rests on <b style="color:var(--ink)">background, lighting and the
      camera's signature</b> about as much as on the animal. The attention maps agree:
      A, C and A′ look in the same places, and fine-tuning did not move their gaze onto
      the animal.</p>
      `;
    d.showModal();
  };
  setK(1);
}).catch(e=>{
  document.getElementById("accsub").innerHTML =
    `<b style="color:var(--bad)">Could not load the data</b> (${e.message}) — try refreshing`;
});
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()

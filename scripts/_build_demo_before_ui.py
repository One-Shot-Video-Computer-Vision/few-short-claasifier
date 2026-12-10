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
QUALITY = 72

# Which classes the MammalNet fine-tuning video actually held (CLAUDE.md
# section 5). "relative" means the video had only a genus stand-in: hare for
# rabbit, wild cats for cat -- and those are the two classes fine-tuning hurt
# most, so they are shown as their own group rather than folded into "seen".
GROUP = {
    "dog": "seen", "deer": "seen", "squirrel": "seen",
    "fox": "seen", "raccoon": "seen", "bobcat": "seen",
    "rabbit": "proxy", "cat": "proxy",
    "coyote": "unseen", "opossum": "unseen", "skunk": "unseen",
}

THAI = {
    "bobcat": "แมวป่าบ็อบแคท", "cat": "แมวบ้าน", "coyote": "หมาป่าโคโยตี",
    "deer": "กวาง", "dog": "สุนัข", "fox": "จิ้งจอก", "opossum": "พอสซัม",
    "rabbit": "กระต่าย", "raccoon": "แรคคูน", "skunk": "สกั๊งค์",
    "squirrel": "กระรอก",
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
    a = ap.parse_args()

    global N_REF, N_QRY
    N_REF, N_QRY = a.n_ref, a.n_qry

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
    if N_REF > COLS:
        sys.exit("--n-ref must not exceed %d, the sprite's column count" % COLS)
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

    data = dict(classes=classes, thai=[THAI.get(c, c) for c in classes],
                group=[GROUP.get(c, "unseen") for c in classes],
                cols=COLS, tile=[TILE_W, TILE_H], n_ref=N_REF, n_qry=N_QRY,
                dim=int(models[0][1].shape[1]),
                model_names=[n for n, _ in models], feats=feats, items=items,
                onnx=onnx_map)
    with open(os.path.join(a.out, "data.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"))
    kb = os.path.getsize(os.path.join(a.out, "data.json")) / 1024
    print("data.json %.0f KB  (%d items, %d models)"
          % (kb, len(items), len(models)))

    html = PAGE.replace("__MODELS__", json.dumps([n for n, _ in models]))
    with open(os.path.join(a.out, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)
    total = sum(os.path.getsize(os.path.join(dp, fn))
                for dp, _, fns in os.walk(a.out) for fn in fns)
    print("wrote %s  (%d files, %.1f MB)"
          % (a.out, sum(len(fns) for _, _, fns in os.walk(a.out)), total / 1e6))


PAGE = r"""<!DOCTYPE html>
<html lang="th">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>One-shot Wildlife ID — ลองเลือกภาพตัวอย่าง 1 ใบต่อสปีชีส์</title>
<meta name="claude:search" content="An interactive one-shot wildlife classification demo for camera-trap photos. Pick one reference photo per species from eleven animals, and the page classifies a sample of camera-trap queries by nearest prototype in feature space, showing accuracy and every mistake. You can switch between an ImageNet-pretrained backbone and one fine-tuned on wildlife video, and redraw references to see how much the single choice matters. Like a small hands-on demo of few-shot image recognition.">
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Thai:wght@400;600&family=IBM+Plex+Mono:wght@500&display=swap" rel="stylesheet">
<style>
:root{
  --bg:#0f1115; --panel:#171a21; --panel2:#1e222b; --line:#2b313d;
  --ink:#e8ecf3; --dim:#98a2b3; --ok:#3ddc97; --bad:#ff6b6b; --acc:#7aa2f7;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
  font-family:"IBM Plex Sans Thai",system-ui,sans-serif;line-height:1.55}
.wrap{max-width:1120px;margin:0 auto;padding:20px 16px 72px}
h1{font-size:1.45rem;margin:0 0 4px;font-weight:600}
.sub{color:var(--dim);font-size:.9rem;margin:0 0 20px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:14px;
  padding:16px;margin-bottom:16px}
.row{display:flex;gap:12px;align-items:center;flex-wrap:wrap}
button{font-family:inherit;font-size:.9rem;color:var(--ink);background:var(--panel2);
  border:1px solid var(--line);border-radius:9px;padding:8px 14px;cursor:pointer}
button:hover{border-color:var(--acc)}
button.on{background:var(--acc);border-color:var(--acc);color:#0b0e13;font-weight:600}
.big{font-family:"IBM Plex Mono",monospace;font-size:2.6rem;line-height:1;
  font-weight:500}
.lbl{color:var(--dim);font-size:.78rem;text-transform:uppercase;letter-spacing:.06em}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(118px,1fr));gap:10px}
.sp{background:var(--panel2);border:1px solid var(--line);border-radius:11px;
  overflow:hidden;cursor:pointer;text-align:center}
.sp:hover{border-color:var(--acc)}
.tile{width:100%;aspect-ratio:4/3;background-repeat:no-repeat;display:block}
.sp .nm{font-size:.76rem;padding:5px 4px 6px;color:var(--dim)}
.sp .nm b{color:var(--ink);font-weight:600;display:block;font-size:.8rem}
.badge{position:absolute;top:5px;left:5px;font-size:.64rem;padding:1px 5px;
  border-radius:5px;background:#0009;color:#fff;backdrop-filter:blur(3px)}
.qgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(132px,1fr));gap:9px}
.q{position:relative;border-radius:10px;overflow:hidden;border:2px solid transparent}
.q.ok{border-color:var(--ok)}
.q.no{border-color:var(--bad)}
.q .cap{position:absolute;left:0;right:0;bottom:0;font-size:.7rem;padding:3px 5px;
  background:linear-gradient(transparent,#000c 45%);color:#fff}
.q .cap i{font-style:normal;color:#ffd7d7}
table{border-collapse:collapse;width:100%;font-size:.86rem}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line)}
th{color:var(--dim);font-weight:400;font-size:.76rem}
td.n{font-family:"IBM Plex Mono",monospace;text-align:right}
.note{color:var(--dim);font-size:.82rem}
.bar{height:6px;border-radius:3px;background:var(--panel2);overflow:hidden}
.bar>i{display:block;height:100%;background:var(--acc)}
dialog{background:var(--panel);color:var(--ink);border:1px solid var(--line);
  border-radius:14px;padding:18px;max-width:min(92vw,760px)}
dialog::backdrop{background:#000b}
</style>
</head>
<body>
<div class="wrap">
  <h1>One-shot Wildlife ID</h1>
  <p class="sub">เลือกภาพตัวอย่าง <b>1 ใบต่อสปีชีส์</b> แล้วระบบจะทายภาพจากกล้องดักถ่ายที่เหลือ — ไม่มีการเทรนโมเดลใหม่ ใช้แค่ระยะห่างของ feature</p>

  <div class="card">
    <div class="row" style="justify-content:space-between">
      <div>
        <div class="lbl">ความแม่นยำ</div>
        <div class="big"><span id="acc">—</span><span style="font-size:1.1rem;color:var(--dim)">%</span></div>
        <div class="note" id="accsub">&nbsp;</div>
      </div>
      <div>
        <div class="lbl">โมเดล</div>
        <div class="row" id="models" style="margin-top:6px"></div>
      </div>
      <div>
        <div class="lbl">ภาพตัวอย่างต่อสปีชีส์ (k)</div>
        <div class="row" id="ks" style="margin-top:6px"></div>
      </div>
      <div>
        <div class="lbl">สปีชีส์ที่ให้ทาย</div>
        <div class="row" id="grp" style="margin-top:6px"></div>
      </div>
      <div>
        <div class="lbl">ภาพตัวอย่าง</div>
        <div class="row" style="margin-top:6px">
          <button id="shuffle">สุ่มใหม่</button>
          <button id="allcolour">ภาพสี</button>
          <button id="allir">ภาพ IR</button>
        </div>
      </div>
      <div>
        <div class="lbl">ภาพของคุณเอง</div>
        <div class="row" style="margin-top:6px">
          <button id="tryown">ลองภาพของคุณ</button>
          <button id="myclass">เพิ่มคลาสเอง</button>
        </div>
      </div>
    </div>
  </div>

  <div class="card">
    <div class="row" style="justify-content:space-between;margin-bottom:10px">
      <b>1. ภาพตัวอย่าง (reference)</b>
      <span class="note">แตะที่สปีชีส์เพื่อเลือกภาพเอง · <span style="color:var(--acc)">IR</span> = อินฟราเรดกลางคืน · <b style="color:var(--ink)">×n</b> = ใช้ n ใบเฉลี่ยกัน</span>
    </div>
    <div class="note" id="refnote" style="margin-bottom:10px"></div>
    <div class="grid" id="refs"></div>
  </div>

  <div class="card">
    <div class="row" style="justify-content:space-between;margin-bottom:10px">
      <b>2. ผลการทาย</b>
      <div class="row">
        <button class="on" data-f="all">ทั้งหมด</button>
        <button data-f="wrong">ที่ทายผิด</button>
        <button data-f="colour">ภาพสี</button>
        <button data-f="ir">ภาพ IR</button>
        <button data-f="near">สัตว์ใกล้</button>
        <button data-f="far">สัตว์ไกล</button>
      </div>
    </div>
    <div class="qgrid" id="qs"></div>
  </div>

  <div class="card">
    <b>3. แยกตามสปีชีส์</b>
    <table id="per"><thead><tr><th>สปีชีส์</th><th>ถูก</th><th></th></tr></thead><tbody></tbody></table>
  </div>

  <div class="card note">
    <b style="color:var(--ink)">อ่านผลอย่างไร</b><br>
    11 สปีชีส์ · ทายถูกแบบสุ่ม = <b style="color:var(--ink)">9.1%</b> ·
    ภาพทดสอบ <b style="color:var(--ink)">550 ใบ ชุดเดียวกับที่รายงานใช้</b> ·
    ภาพตัวอย่างให้เลือก 8 ใบต่อสปีชีส์<br>
    โมเดล A ในหน้านี้ได้ <b style="color:var(--ink)">20.4%</b> ที่ k=1 ตรงกับ
    <b style="color:var(--ink)">20.5% ± 4.0</b> ในรายงาน · ที่ k=5 หน้านี้ได้ 31.0% ส่วนรายงานได้ 34.7%
    เพราะรายงานสุ่มภาพตัวอย่างจากคลัง ~120 ใบต่อสปีชีส์ ขณะที่หน้านี้ให้เลือกจาก 8 ใบ<br>
    กด “สุ่มใหม่” ซ้ำ ๆ ที่ k=1 จะเห็นตัวเลขแกว่งหลาย % — <b style="color:var(--ink)">การเลือกภาพตัวอย่างใบเดียวสำคัญมาก</b>
    นี่คือเหตุผลที่รายงานต้องเฉลี่ยหลายรอบ ไม่ใช่เลือกภาพสวย ๆ ใบเดียว<br>
    แล้วลองเพิ่ม <b style="color:var(--ink)">k</b> — ความแม่นขึ้นและแกว่งน้อยลง เพราะ prototype
    เฉลี่ยจากหลายใบ (ในรายงาน k=1 20.5% · k=5 34.7% · k=10 38.1%)
    <br><br><b style="color:var(--ink)">ลองภาพของคุณเอง</b><br>
    ปุ่มนี้รันโมเดลในเบราว์เซอร์ของคุณเอง — <b style="color:var(--ink)">ภาพไม่ถูกส่งไปไหนทั้งสิ้น</b><br>
    ใช้โมเดลย่อขนาด int8 ซึ่งให้ feature ใกล้เคียงของจริงมาก (cosine 0.994–0.996 เทียบ PyTorch)
    แต่ไม่เท่ากันเป๊ะ จึงไม่ใช่ตัวเลขที่ใช้ในรายงาน<br>
    ภาพของคุณจะถูกเทียบกับ <b style="color:var(--ink)">ภาพตัวอย่างที่คุณเลือกไว้ด้านบน</b>
    ดังนั้นเปลี่ยน k หรือเปลี่ยนภาพตัวอย่างแล้วผลจะเปลี่ยนด้วย

    <br><br><b style="color:var(--ink)">เพิ่มคลาสเอง</b><br>
    นี่คือข้อเรียกร้องของวิธีนี้ที่จับต้องได้ที่สุด — <b style="color:var(--ink)">คลาสหนึ่งคือเวกเตอร์หนึ่งตัว</b>
    การเพิ่มสปีชีส์ที่ 12 จึงคือการเพิ่มเวกเตอร์อีกตัว <b style="color:var(--ink)">ไม่มีการเทรนใด ๆ</b><br>
    ถ้าใส่หลายรูป ระบบจะเฉลี่ยเวกเตอร์แล้ว normalize — สูตรเดียวกับ prototype ของ 11 คลาสที่เหลือเป๊ะ<br>
    ติ๊ก “รวมคลาสของฉัน” แล้วดูความแม่นของ 550 ภาพ: มันจะ <b style="color:var(--ink)">ลดลงหรือเท่าเดิม</b>
    เพราะภาพทดสอบไม่มีคลาสของคุณ — <b style="color:var(--ink)">ยิ่งคลาสเยอะ งานยิ่งยาก</b> คือราคาที่ต้องจ่าย

    <br><br><b style="color:var(--ink)">เรื่องกลุ่มสปีชีส์</b><br>
    คลิปวิดีโอที่ใช้ปรับโมเดล C มี 6 สปีชีส์นี้จริง (สุนัข กวาง กระรอก จิ้งจอก แรคคูน บ็อบแคท)
    ส่วนกระต่ายกับแมวมีแค่ <b style="color:var(--ink)">ญาติในสกุลเดียวกัน</b> (กระต่ายป่า/แมวป่า)
    และโคโยตี พอสซัม สกั๊งค์ <b style="color:var(--ink)">ไม่มีในคลิปเลย</b><br>
    เราวัดแล้วว่า C ดีขึ้นบนกลุ่ม “อยู่ในวิดีโอ” (+0.5) และ
    <b style="color:var(--ink)">แย่ลงบนกลุ่มตัวแทนใกล้เคียง</b> (−2.0) — ป้ายที่ “เกือบถูก”
    แย่กว่าไม่มีวิดีโอเลย (−1.4)<br><br>
    <b style="color:var(--ink)">เรื่องสภาพแวดล้อม</b><br>
    <b style="color:var(--ink)">ภาพที่จะทาย</b> เป็นกลางวันหรือ IR · สัตว์ใกล้หรือไกล · กล้องไหน —
    <b style="color:var(--ink)">ไม่ทำให้ C ได้เปรียบเลย</b> เมื่อเทียบในสปีชีส์เดียวกัน<br>
    แต่ <b style="color:var(--ink)">ภาพตัวอย่าง</b> ต่างออกไป: ถ้า reference เป็น IR
    <b style="color:var(--ink)">C ชนะ A +0.6</b> · ถ้าเป็นภาพสี <b style="color:var(--ink)">C แพ้ 0.7</b>
    (ลองกดปุ่ม “ภาพ IR” กับ “ภาพสี” ด้านบนแล้วสลับโมเดลดู)<br>
    อ่านได้ว่า การปรับด้วยวิดีโอช่วยมากที่สุด<b style="color:var(--ink)">ตอนที่ภาพตัวอย่างใบเดียวให้ข้อมูลน้อยที่สุด</b>
    <button id="about" style="margin-top:10px">เกี่ยวกับโมเดล</button>
  </div>
</div>

<dialog id="dlg"></dialog>
<dialog id="pick"></dialog>
<dialog id="mine">
  <h3 style="margin:0 0 4px">คลาสของคุณเอง</h3>
  <p class="note" style="margin:0 0 12px">
    ตั้งชื่อแล้วเลือกรูป 1 ใบขึ้นไป — ระบบจะสร้าง prototype ให้ทันที
    <b style="color:var(--ink)">ไม่มีการเทรนอะไรเลย</b> นี่คือสิ่งที่ one-shot ทำได้<br>
    เก็บไว้ในเบราว์เซอร์คุณ (เฉพาะเวกเตอร์ 384 ตัวเลขกับรูปย่อ ไม่ใช่รูปจริง) ·
    รีเฟรชแล้วยังอยู่
  </p>
  <div class="row" style="margin-bottom:10px">
    <input id="mname" placeholder="ชื่อคลาส เช่น แมวบ้านฉัน" style="flex:1;min-width:180px;
      background:var(--panel2);border:1px solid var(--line);border-radius:9px;
      padding:8px 12px;color:var(--ink);font-family:inherit;font-size:.9rem">
    <input type="file" id="mfile" accept="image/*" multiple style="color:var(--dim)">
  </div>
  <div id="mstat" class="note"></div>
  <div id="mlist" class="grid" style="margin-top:12px"></div>
  <label class="note" style="display:block;margin-top:12px;cursor:pointer">
    <input type="checkbox" id="minc"> รวมคลาสของฉันในการทดสอบ 550 ภาพด้วย
    (ภาพทดสอบไม่มีคลาสพวกนี้ ความแม่นจึงมีแต่เท่าเดิมหรือลดลง — นั่นคือราคาของการเพิ่มคลาส)
  </label>
  <div class="row" style="justify-content:flex-end;margin-top:14px">
    <button id="mclose">ปิด</button>
  </div>
</dialog>
<dialog id="up">
  <h3 style="margin:0 0 4px">ลองภาพของคุณเอง</h3>
  <p class="note" style="margin:0 0 12px">
    เลือกรูปสัตว์ แล้วระบบจะเทียบกับภาพตัวอย่างที่คุณเลือกไว้ด้านบน —
    คำนวณในเครื่องคุณทั้งหมด <b style="color:var(--ink)">ไม่มีการอัปโหลดไปไหน</b><br>
    ครั้งแรกต้องโหลดโมเดล ~22 MB · ใช้โมเดลย่อ (int8) ผลจึงอาจต่างจากตารางเล็กน้อย
  </p>
  <input type="file" id="upfile" accept="image/*"
         style="color:var(--dim);margin-bottom:12px">
  <div id="upstat" class="note"></div>
  <div id="upres" style="margin-top:12px"></div>
  <div class="row" style="justify-content:flex-end;margin-top:14px">
    <button id="upclose">ปิด</button>
  </div>
</dialog>
<script src="ort/ort.wasm.min.js"></script>

<script>
const MODELS = __MODELS__;
const KS = [1, 2, 3, 5, 8];
const GROUPS = [
  ["all",    "ทั้งหมด",        "ทั้ง 11 สปีชีส์"],
  ["seen",   "อยู่ในวิดีโอ",   "6 สปีชีส์ที่คลิปฝึกมีจริง"],
  ["proxy",  "ตัวแทนใกล้เคียง", "กระต่าย/แมว ที่คลิปมีแค่ญาติในสกุลเดียวกัน"],
  ["unseen", "ไม่อยู่ในวิดีโอ", "3 สปีชีส์ที่คลิปไม่มีเลย"],
];
let D=null, F={}, sel={}, model=MODELS[0], filt="all", K=1, openCls=null, grp="all";

// The classes currently in play. Restricting them changes the task, so the
// chance level below is recomputed from this, never left at 1/11.
function active(){
  return grp==="all" ? D.classes
       : D.classes.filter((c,i)=>D.group[i]===grp);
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
function proto(cls){
  const d=D.dim, m=new Float32Array(d), ks=sel[cls];
  for(const k of ks){ const v=vec(idxOf(cls,k)); for(let j=0;j<d;j++) m[j]+=v[j]; }
  let n=0;
  for(let j=0;j<d;j++){ m[j]/=ks.length; n+=m[j]*m[j]; }
  n=Math.sqrt(n)||1;
  for(let j=0;j<d;j++) m[j]/=n;
  return m;
}

function classify(){
  const d=D.dim, cs=active().concat(incMine ? mine() : []);
  const protos=cs.map(protoOf);
  const qs=D.queries.filter(q=>active().includes(q.cls));
  let ok=0; const res=[];
  for(const q of qs){
    const v=vec(q.i);
    let best=0,bs=-2;
    for(let m=0;m<protos.length;m++){const s=cosDot(v,protos[m],d);if(s>bs){bs=s;best=m;}}
    const pred=cs[best], good=pred===q.cls;
    if(good)ok++;
    res.push({...q,pred,good});
  }
  return {res, acc:qs.length?100*ok/qs.length:0, ok, n:qs.length, nc:cs.length};
}

function kLabel(){
  const ns=[...new Set(D.classes.map(c=>sel[c].length))];
  return ns.length===1 ? `k = ${ns[0]}` : `k ผสม (${Math.min(...ns)}–${Math.max(...ns)})`;
}

function render(){
  const {res,acc,ok,n,nc}=classify();
  const cs=active();
  const extra=incMine ? mine().length : 0;
  document.getElementById("acc").textContent=acc.toFixed(1);
  document.getElementById("accsub").textContent=
    `${kLabel()} · ${nc} คลาส${extra ? ` (รวมของคุณ ${extra})` : ""}`
    + ` · ถูก ${ok} จาก ${n} ภาพ · สุ่มได้ ${(100/nc).toFixed(1)}%`;
  document.querySelectorAll("[data-k]").forEach(b=>{
    b.className = (+b.dataset.k===K) ? "on" : "";
  });
  document.querySelectorAll("[data-g]").forEach(b=>{
    b.className = (b.dataset.g===grp) ? "on" : "";
  });

  const refs=document.getElementById("refs");
  refs.innerHTML="";
  cs.forEach(c=>{
    const ci=D.classes.indexOf(c);
    const ks=sel[c], it=D.items[idxOf(c,ks[0])];
    const el=document.createElement("div");
    el.className="sp";
    el.innerHTML=`<div style="position:relative"><span class="tile" style="${tileStyle(c,ks[0])}"></span>`
      +(it.ir?`<span class="badge" style="color:var(--acc)">IR</span>`:"")
      +(ks.length>1?`<span class="badge" style="left:auto;right:5px">×${ks.length}</span>`:"")
      +`</div><div class="nm"><b>${D.thai[ci]}</b>${c}</div>`;
    el.onclick=()=>openPicker(c);
    refs.appendChild(el);
  });

  const qs=document.getElementById("qs");
  qs.innerHTML="";
  const shown=res.filter(r=> filt==="all" || (filt==="wrong"&&!r.good)
                || (filt==="ir"&&r.ir) || (filt==="colour"&&!r.ir)
                || (filt==="near"&&r.size==="near") || (filt==="far"&&r.size==="far"));
  if(!shown.length) qs.innerHTML=`<div class="note">ไม่มีภาพในกลุ่มนี้</div>`;
  shown.forEach(r=>{
    const el=document.createElement("div");
    el.className="q "+(r.good?"ok":"no");
    const th=labelOf;
    el.innerHTML=`<span class="tile" style="${tileStyle(r.cls,r.tile)}"></span>`
      +`<div class="cap">`+(r.good
          ? `✓ ${th(r.cls)}`
          : `✗ ทาย <i>${th(r.pred)}</i><br>จริง ${th(r.cls)}`)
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
      `<tr><td>${D.thai[ci]} <span class="note">${c}</span></td>`
      +`<td class="n">${nk}/${g.length}</td>`
      +`<td style="width:45%"><div class="bar"><i style="width:${p}%"></i></div></td></tr>`);
  });
}

function openPicker(cls){
  openCls=cls;
  const d=document.getElementById("pick");
  const ci=D.classes.indexOf(cls);
  let tiles="";
  for(let k=0;k<D.n_ref;k++){
    const on=sel[cls].includes(k), ir=D.items[idxOf(cls,k)].ir;
    tiles+=`<div class="q ${on?"ok":""}" data-t="${k}" style="cursor:pointer">`
      +`<span class="tile" style="${tileStyle(cls,k)}"></span>`
      +(ir?`<span class="badge" style="color:var(--acc)">IR</span>`:"")
      +(on?`<div class="cap">✓ ใช้</div>`:"")+`</div>`;
  }
  d.innerHTML=`<h3 style="margin:0 0 4px">${D.thai[ci]} <span class="note">${cls}</span></h3>`
    +`<p class="note" style="margin:0 0 12px">แตะเพื่อเลือก/ไม่เลือก · ต้องเหลือไว้อย่างน้อย 1 ใบ `
    +`<b style="color:var(--ink)">เลือกอยู่ ${sel[cls].length} ใบ</b></p>`
    +`<div class="qgrid">${tiles}</div>`
    +`<div class="row" style="justify-content:flex-end;margin-top:14px">`
    +`<button data-close>ปิด</button></div>`;
  d.querySelectorAll("[data-t]").forEach(el=>el.onclick=()=>{
    const k=+el.dataset.t, cur=sel[cls];
    if(cur.includes(k)){ if(cur.length>1) sel[cls]=cur.filter(x=>x!==k); }
    else sel[cls]=[...cur,k].sort((a,b)=>a-b);
    render(); openPicker(cls);
  });
  d.querySelector("[data-close]").onclick=()=>d.close();
  if(!d.open) d.showModal();
}

function setK(k){
  K=k;
  D.classes.forEach(c=>{
    sel[c]=Array.from({length:Math.min(k,D.n_ref)},(_,i)=>i);
  });
  note("");
  render();
}

function shuffle(){
  D.classes.forEach(c=>{
    const idx=[...Array(D.n_ref).keys()];
    for(let i=idx.length-1;i>0;i--){
      const j=Math.floor(Math.random()*(i+1));
      [idx[i],idx[j]]=[idx[j],idx[i]];
    }
    sel[c]=idx.slice(0,Math.min(K,D.n_ref)).sort((a,b)=>a-b);
  });
  note("");
  render();
}

// Pick every species' reference images of one modality. The infrared case is
// the condition the measurement singles out: across src/'s E3, C beats A by
// +0.6 and +0.5 pp when the reference is infrared and loses by 0.7 and 0.9
// when it is a daytime photo. So this button is not decoration -- it is the
// experiment, in a form a visitor can run.
function allOf(wantIR){
  const none=[];
  D.classes.forEach((c,ci)=>{
    const got=[];
    for(let k=0;k<D.n_ref && got.length<K;k++)
      if(!!D.items[idxOf(c,k)].ir === wantIR) got.push(k);
    if(!got.length) none.push(D.thai[ci]); else sel[c]=got;
  });
  render();
  const kind = wantIR ? "ภาพ IR" : "ภาพสี";
  note(none.length
    ? `⚠ <b style="color:var(--ink)">${none.join(" และ ")}</b> ไม่มี${kind}ให้เลือกเลย `
      +`— จึงยังใช้ภาพเดิมอยู่`
    : (wantIR
       ? `ภาพตัวอย่างเป็น IR ทั้งหมดแล้ว — <b style="color:var(--ink)">ช่องนี้คือช่องที่ C ได้เปรียบ A</b> `
         +`(วัดได้ +0.6 pp) ลองสลับโมเดลดู`
       : `ภาพตัวอย่างเป็นภาพสีทั้งหมดแล้ว — ช่องนี้ <b style="color:var(--ink)">A ดีกว่า C</b> (−0.7 pp)`));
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
let incMine = false;

function loadCustom(){
  try { CUSTOM = JSON.parse(localStorage.getItem(LSKEY) || "{}") || {}; }
  catch (e) { CUSTOM = {}; }
}
function saveCustom(){
  try { localStorage.setItem(LSKEY, JSON.stringify(CUSTOM)); } catch (e) {}
}
function mine(){ return Object.keys(CUSTOM[model] || {}); }

function protoOf(c){
  const m = CUSTOM[model] || {};
  if (!(c in m)) return proto(c);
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
    throw new Error(`โมเดล ${m} ยังไม่มีไฟล์สำหรับโหมดนี้ (มีเฉพาะ `
                    + `${Object.keys(D.onnx || {}).join(", ") || "ไม่มีเลย"})`);
  upnote(`กำลังโหลดโมเดล ${m} (~22 MB, ${files.length} ชิ้น) ครั้งแรกครั้งเดียว ...`);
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
    if (!r.ok) throw new Error(`โหลดชิ้นที่ ${i + 1}/${files.length} ไม่สำเร็จ (HTTP ${r.status})`);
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

// person 4's transform: squash to 224x224 -- no crop -- then ImageNet stats.
function toTensor(img){
  const c = document.createElement("canvas");
  c.width = 224; c.height = 224;
  c.getContext("2d").drawImage(img, 0, 0, 224, 224);
  const px = c.getContext("2d").getImageData(0, 0, 224, 224).data;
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
    st.innerHTML = `กำลังอ่าน ${files.length} ภาพ ...`;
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
    st.innerHTML = `เพิ่ม <b style="color:var(--ink)">${name}</b> แล้ว `
                 + `(จาก ${files.length} ภาพ, โมเดล ${model})`;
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
    `<div class="note">ยังไม่มีคลาสของคุณสำหรับโมเดล ${model}</div>`;
  for (const nm of names){
    const d = document.createElement("div");
    d.className = "sp";
    d.innerHTML = `<img src="${m[nm].t}" style="width:100%;display:block">`
      + `<div class="nm"><b>${nm}</b>${m[nm].k} ภาพ · แตะเพื่อลบ</div>`;
    d.onclick = () => { delete CUSTOM[model][nm]; saveCustom(); renderMine(); render(); };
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
  upnote("กำลังคำนวณ ...");
  const t0 = performance.now();
  const out = await s.run({image: toTensor(img)});
  const v = Float32Array.from(out[Object.keys(out)[0]].data);
  let n = 0; for (const x of v) n += x * x; n = Math.sqrt(n) || 1;
  for (let i = 0; i < v.length; i++) v[i] /= n;

  const cs = active().concat(mine());
  const scored = cs.map(c => ({c, s: cosDot(v, protoOf(c), D.dim)}))
                   .sort((a, b) => b.s - a.s);
  upnote(`เสร็จใน ${Math.round(performance.now() - t0)} ms · `
         + `เทียบกับภาพตัวอย่างที่เลือกไว้ (${kLabel()}, โมเดล ${model})`);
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
  const mb=document.getElementById("models");
  MODELS.forEach(m=>{
    const b=document.createElement("button");
    b.textContent=m; b.className=m===model?"on":"";
    b.onclick=()=>{model=m;[...mb.children].forEach(x=>x.className="");b.className="on";render();};
    mb.appendChild(b);
  });
  const gb=document.getElementById("grp");
  GROUPS.filter(g=>g[0]==="all"||D.group.includes(g[0])).forEach(g=>{
    const b=document.createElement("button");
    b.textContent=g[1]; b.dataset.g=g[0]; b.title=g[2];
    b.onclick=()=>{grp=g[0];note("");render();};
    gb.appendChild(b);
  });
  const kb=document.getElementById("ks");
  KS.filter(k=>k<=D.n_ref).forEach(k=>{
    const b=document.createElement("button");
    b.textContent=k; b.dataset.k=k;
    b.onclick=()=>setK(k);
    kb.appendChild(b);
  });
  document.getElementById("shuffle").onclick=shuffle;
  document.getElementById("allcolour").onclick=allColour;
  document.getElementById("allir").onclick=allIR;
  const up=document.getElementById("up");
  document.getElementById("tryown").onclick=()=>{
    document.getElementById("upres").innerHTML="";
    upnote(typeof ort === "undefined"
      ? `<b style="color:var(--bad)">โหลด onnxruntime ไม่สำเร็จ</b> — โหมดนี้ใช้ไม่ได้`
      : `โมเดลที่จะใช้: <b style="color:var(--ink)">${model}</b> `
        + `(สลับได้ที่ปุ่มโมเดลด้านบนก่อนเลือกไฟล์)`);
    up.showModal();
  };
  document.getElementById("upclose").onclick=()=>up.close();
  document.getElementById("upfile").onchange=e=>{
    if(e.target.files && e.target.files[0]) classifyUpload(e.target.files[0]);
  };
  loadCustom();
  const mi=document.getElementById("mine");
  document.getElementById("myclass").onclick=()=>{
    document.getElementById("mstat").innerHTML = typeof ort === "undefined"
      ? `<b style="color:var(--bad)">โหลด onnxruntime ไม่สำเร็จ</b> — โหมดนี้ใช้ไม่ได้`
      : `โมเดลที่จะใช้: <b style="color:var(--ink)">${model}</b>`;
    renderMine(); mi.showModal();
  };
  document.getElementById("mclose").onclick=()=>mi.close();
  document.getElementById("minc").onchange=e=>{incMine=e.target.checked;render();};
  document.getElementById("mfile").onchange=e=>{
    const nm=(document.getElementById("mname").value||"").trim();
    if(!nm){ document.getElementById("mstat").innerHTML =
      `<b style="color:var(--bad)">ใส่ชื่อคลาสก่อน</b>`; e.target.value=""; return; }
    if(e.target.files && e.target.files.length) addClass(nm, [...e.target.files]);
    e.target.value="";
  };
  document.querySelectorAll("[data-f]").forEach(b=>b.onclick=()=>{
    filt=b.dataset.f;
    document.querySelectorAll("[data-f]").forEach(x=>x.className="");
    b.className="on"; render();
  });
  document.getElementById("about").onclick=()=>{
    const d=document.getElementById("dlg");
    d.innerHTML=`<h3 style="margin-top:0">โมเดลที่เปรียบเทียบ</h3>
      <p class="note">ทุกตัวเป็น ViT-S/16 ขนาดเท่ากัน ต่างกันแค่วิธีฝึก และ
      <b style="color:var(--ink)">ไม่มีการเทรนตัวจำแนก</b> — ทายด้วยระยะ cosine ไปยังภาพตัวอย่างเท่านั้น</p>
      <table><tbody>
      <tr><td><b>A</b></td><td class="note">DINO ฝึกบน ImageNet (ภาพนิ่งทั่วไป) ไม่ได้ปรับอะไรเพิ่ม</td></tr>
      <tr><td><b>C</b></td><td class="note">เอา A มาปรับต่อด้วย <b style="color:var(--ink)">วิดีโอสัตว์ป่า</b> ด้วยวิธี DoRA (ICLR 2024) โดยไม่ใช้ label</td></tr>
      </tbody></table>
      <p class="note">คำถามวิจัย: การปรับด้วยวิดีโอช่วยให้จำแนกสัตว์จากกล้องดักถ่ายด้วยภาพตัวอย่างใบเดียวได้ดีขึ้นไหม</p>

      <h4 style="margin:16px 0 6px">ข้อมูลที่ใช้</h4>
      <table><tbody>
      <tr><td style="white-space:nowrap"><b>ฝึกโมเดล</b></td><td class="note">
        <b style="color:var(--ink)">MammalNet</b> — คลิป YouTube ที่มีสัตว์ <b style="color:var(--ink)">758 คลิป ~11.8 ชั่วโมง</b>
        10 สปีชีส์ · <b style="color:var(--ink)">ไม่ใช้ label เลย</b> (self-supervised)</td></tr>
      <tr><td style="white-space:nowrap"><b>ทดสอบ</b></td><td class="note">
        <b style="color:var(--ink)">Caltech Camera Traps</b> — ภาพจากกล้องดักถ่ายจริงในแคลิฟอร์เนีย
        11 สปีชีส์ <b style="color:var(--ink)">3,337 ภาพ</b> · หน้านี้ใช้ <b style="color:var(--ink)">550 ภาพ</b> ที่รายงานใช้<br>
        <b style="color:var(--ink)">ภาพตัวอย่างกับภาพทดสอบมาจากคนละกล้อง</b> — ไม่งั้นโมเดลจำพื้นหลังได้</td></tr>
      </tbody></table>

      <h4 style="margin:16px 0 6px">วิธีฝึก</h4>
      <p class="note">
      ทั้ง C และ A′ เริ่มจาก <b style="color:var(--ink)">น้ำหนักเดียวกันคือ A</b> แล้วฝึกต่อด้วย
      <b style="color:var(--ink)">คลิป/เฟรมชุดเดียวกัน · งบเท่ากัน</b> ต่างกันแค่วิธี —
      นี่คือสิ่งที่ทำให้ C vs A′ เป็นการเทียบปัจจัยเดียว</p>
      <table><tbody>
      <tr><td class="note">สถาปัตยกรรม</td><td class="n">ViT-S/16 (21M พารามิเตอร์)</td></tr>
      <tr><td class="note">batch</td><td class="n">8</td></tr>
      <tr><td class="note">learning rate สูงสุด</td><td class="n">1.56e-5</td></tr>
      <tr><td class="note">จำนวน step</td><td class="n">~6,000</td></tr>
      <tr><td class="note">ความแม่นยำตัวเลข</td><td class="n">fp16</td></tr>
      <tr><td class="note">เทคนิคกันโมเดลพัง</td><td class="n">freeze block 0-8 · อุ่น head ก่อน (LP-FT) · grayscale 0.6</td></tr>
      </tbody></table>
      <p class="note">ฝึกบน Colab L4 ประมาณ 1.8 ชั่วโมงต่อหนึ่ง configuration</p>

      <h4 style="margin:16px 0 6px">ตอนใช้งานไม่มีการเทรนอะไรเลย</h4>
      <p class="note">
      ลงทะเบียนสปีชีส์ = เอาภาพตัวอย่างเข้าโมเดล ได้เวกเตอร์ 384 ตัวเลข แล้วเก็บไว้<br>
      ทาย = เอาภาพใหม่เข้าโมเดล แล้ววัดมุม (cosine) กับเวกเตอร์ที่เก็บไว้ ใกล้สุดคือคำตอบ<br>
      <b style="color:var(--ink)">ไม่มี classifier ไม่มี gradient ไม่มีอะไรให้เทรน</b> —
      เพิ่มสปีชีส์ที่ 12 คือเพิ่มเวกเตอร์อีกตัว ซึ่งลองได้ที่ปุ่ม “เพิ่มคลาสเอง”</p>
      <p class="note"><b style="color:var(--ink)">ทำไมถึงยังทายผิดเยอะ</b><br>
      เราลองเอาภาพตัวอย่างจากชุดข้อมูลอื่น (ENA24 อเมริกาเหนือฝั่งตะวันออก สปีชีส์เดียวกัน)
      มาใช้แทน — ความแม่น <b style="color:var(--ink)">ตก 10 จุด</b> · และลองครอปให้เหลือแต่ตัวสัตว์
      — <b style="color:var(--ink)">ไม่ช่วยเลย</b><br>
      แปลว่าโมเดลจับคู่ที่ <b style="color:var(--ink)">พื้นหลัง แสง และลายเซ็นของกล้อง</b>
      พอ ๆ กับที่จับตัวสัตว์ · แผนที่ attention ยืนยัน: A, C, A′ มองที่เดียวกันหมด
      และ fine-tune ไม่ได้ย้ายสายตาไปที่สัตว์เลย</p>
      <div class="row" style="justify-content:flex-end"><button onclick="document.getElementById('dlg').close()">ปิด</button></div>`;
    d.showModal();
  };
  setK(1);
}).catch(e=>{
  document.getElementById("accsub").innerHTML =
    `<b style="color:var(--bad)">โหลดข้อมูลไม่สำเร็จ</b> (${e.message}) — ลองรีเฟรชหน้านี้`;
});
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()

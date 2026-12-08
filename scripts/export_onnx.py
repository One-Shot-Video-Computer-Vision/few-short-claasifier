#!/usr/bin/env python
"""Export a ViT-S/16 backbone to ONNX so the demo can embed an uploaded photo.

The demo ships precomputed features, which is what makes it survive without a
backend -- but it also means a visitor cannot try their own photo, because
nothing can embed it. This exports one backbone to ONNX for onnxruntime-web,
which runs in the browser from the artifact's own files.

**It verifies before it writes.** The exported graph is run through
onnxruntime on real camera-trap images and compared against PyTorch: if the
cosine similarity between the two feature vectors is not essentially 1, the
file is refused. A demo that silently embeds images differently from the
evaluation would be worse than having no upload button.

The preprocessing the page must match is person 4's, which is the pipeline of
record: Resize((224, 224)) -- a plain squash, not a center crop, so the
browser side is one drawImage call -- then the ImageNet mean and std.

  python scripts/export_onnx.py --checkpoint runs/.../C_backbone.pth --out demo/model_C.onnx
"""
import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_backbone(path, arch="vit_small", patch=16):
    from cvdora.third_party.vision_transformer import __dict__ as vit
    m = vit[arch](patch_size=patch)
    sd = torch.load(path, map_location="cpu", weights_only=False)
    for k in ("state_dict", "teacher", "student", "model"):
        if isinstance(sd, dict) and k in sd:
            sd = sd[k]
            break
    sd = {k.replace("module.", "").replace("backbone.", ""): v
          for k, v in sd.items()}
    sd = {k: v for k, v in sd.items() if not k.startswith("head.")}
    missing, unexpected = m.load_state_dict(sd, strict=False)
    missing = [x for x in missing if not x.startswith(("head.", "last_layer."))]
    if missing:
        sys.exit("%d weights missing, e.g. %s" % (len(missing), missing[:4]))
    return m.eval()


def preprocess(path):
    """person 4's transform: squash to 224x224, then ImageNet normalise."""
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("RGB").resize((224, 224), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32) / 255.0
    a = (a - MEAN) / STD
    return a.transpose(2, 0, 1)[None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--test-images", nargs="*", default=None,
                    help="default: a few from data/images")
    ap.add_argument("--min-cos", type=float, default=0.9999)
    ap.add_argument("--int8", action="store_true",
                    help="also write <out>.int8.onnx.txt: dynamic uint8 weights, "
                         "22 MB instead of 87, which is what the demo ships. "
                         "The .txt suffix is not cosmetic -- the artifact host "
                         "serves no .onnx extension, and the page fetches the "
                         "bytes and hands ORT a Uint8Array, so the content type "
                         "never matters. Verified separately, at a lower bar: "
                         "quantisation costs real accuracy.")
    ap.add_argument("--min-cos-int8", type=float, default=0.99)
    ap.add_argument("--opset", type=int, default=17)
    a = ap.parse_args()

    model = load_backbone(a.checkpoint)
    dummy = torch.zeros(1, 3, 224, 224)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    torch.onnx.export(
        model, dummy, a.out, opset_version=a.opset,
        input_names=["image"], output_names=["feature"],
        dynamic_axes={"image": {0: "n"}, "feature": {0: "n"}},
        do_constant_folding=True)
    mb = os.path.getsize(a.out) / 1024 ** 2
    print("exported %s (%.0f MB, opset %d)" % (a.out, mb, a.opset))

    imgs = a.test_images
    if not imgs:
        d = os.path.join(ROOT, "data", "images")
        imgs = [os.path.join(d, f) for f in sorted(os.listdir(d))[:6]] \
            if os.path.isdir(d) else []
    if not imgs:
        sys.exit("no test images found: pass --test-images, the export is "
                 "unverified and will not be trusted")

    import onnxruntime as ort
    sess = ort.InferenceSession(a.out, providers=["CPUExecutionProvider"])
    worst = 1.0
    for p in imgs:
        x = preprocess(p)
        with torch.inference_mode():
            t = model(torch.from_numpy(x)).numpy()[0]
        o = sess.run(None, {"image": x})[0][0]
        c = float(t @ o / (np.linalg.norm(t) * np.linalg.norm(o)))
        worst = min(worst, c)
        print("  %-34s cos(torch, onnx) = %.6f  |dmax| %.2e"
              % (os.path.basename(p), c, float(np.abs(t - o).max())))
    if worst < a.min_cos:
        os.remove(a.out)
        sys.exit("REFUSED: worst cosine %.6f below %.6f. File deleted -- the "
                 "browser would embed images differently from the evaluation."
                 % (worst, a.min_cos))
    print("verified: worst cosine %.6f over %d images" % (worst, len(imgs)))

    if a.int8:
        import onnx
        from onnxruntime.quantization import quantize_dynamic, QuantType
        merged = a.out + ".merged.onnx"
        # torch writes the weights beside the graph as external data; the
        # quantiser needs them in one file.
        onnx.save(onnx.load(a.out), merged, save_as_external_data=False)
        q = a.out + ".int8.onnx.txt"
        quantize_dynamic(merged, q, weight_type=QuantType.QUInt8)
        os.remove(merged)
        qs = ort.InferenceSession(q, providers=["CPUExecutionProvider"])
        worst8 = 1.0
        for p in imgs:
            x = preprocess(p)
            with torch.inference_mode():
                t = model(torch.from_numpy(x)).numpy()[0]
            o = qs.run(None, {"image": x})[0][0]
            worst8 = min(worst8, float(t @ o / (np.linalg.norm(t) * np.linalg.norm(o))))
        print("int8 %s (%.0f MB), worst cosine %.5f"
              % (q, os.path.getsize(q) / 1024 ** 2, worst8))
        if worst8 < a.min_cos_int8:
            os.remove(q)
            sys.exit("REFUSED: int8 worst cosine %.5f below %.5f, file deleted"
                     % (worst8, a.min_cos_int8))
    print("\nBrowser side must use exactly: resize to 224x224 (squash, no "
          "crop), /255, subtract %s, divide %s, NCHW." % (list(MEAN), list(STD)))


if __name__ == "__main__":
    main()

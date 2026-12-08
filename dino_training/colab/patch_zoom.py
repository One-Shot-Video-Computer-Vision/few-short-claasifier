# Adds --zoom_out_prob / --zoom_out_max to the (already patch_dino.py-patched)
# main_dino.py. Idempotent. Defaults (prob 0) leave behaviour unchanged.
#
# Why: the camera-trap animal's median largest box is 3.1% of the frame, while a
# MammalNet frame has the animal filling the shot. With probability p the SECOND
# global crop is shrunk by a random side factor in [1, max] and pasted onto a
# blurred upscale of itself, so the student must match a small-animal view to the
# teacher's normal-size view. Applied after RandomResizedCrop, so the crop's
# content is always fully inside the canvas -- the animal is shrunk, never cut out.
import sys

path = sys.argv[1] if len(sys.argv) > 1 else '/content/dino/main_dino.py'
src = open(path).read()
if 'zoom_out_prob' in src:
    print('zoom patch already applied'); sys.exit(0)

edits = [
    ("    parser.add_argument('--momentum_teacher'",
     "    parser.add_argument('--zoom_out_prob', default=0.0, type=float,\n"
     "        help='prob of shrinking global crop 2 into a blurred canvas (0 = upstream)')\n"
     "    parser.add_argument('--zoom_out_max', default=4.0, type=float,\n"
     "        help='max canvas side / crop side for --zoom_out_prob')\n"
     "    parser.add_argument('--momentum_teacher'"),
    ("        args.grayscale_prob,\n    )",
     "        args.grayscale_prob,\n        args.zoom_out_prob,\n        args.zoom_out_max,\n    )"),
    ("local_crops_size=96, grayscale_prob=0.2):",
     "local_crops_size=96, grayscale_prob=0.2,\n                 zoom_out_prob=0.0, zoom_out_max=4.0):"),
    ("        self.global_transfo2 = transforms.Compose([\n"
     "            transforms.RandomResizedCrop(224, scale=global_crops_scale, interpolation=Image.BICUBIC),\n",
     "        self.global_transfo2 = transforms.Compose([\n"
     "            transforms.RandomResizedCrop(224, scale=global_crops_scale, interpolation=Image.BICUBIC),\n"
     "            ZoomOut(zoom_out_prob, zoom_out_max),\n"
     "            transforms.Resize((224, 224), interpolation=Image.BICUBIC),\n"),
    ("class DataAugmentationDINO(object):",
     "class ZoomOut(object):\n"
     "    def __init__(self, p, max_side):\n"
     "        self.p, self.max_side = p, max_side\n"
     "\n"
     "    def __call__(self, img):\n"
     "        import random\n"
     "        from PIL import ImageFilter\n"
     "        if self.p <= 0 or random.random() >= self.p:\n"
     "            return img\n"
     "        w, h = img.size\n"
     "        s = random.uniform(1.0, self.max_side)\n"
     "        W, H = int(w * s), int(h * s)\n"
     "        bg = img.resize((max(1, W // 16), max(1, H // 16)), Image.BILINEAR)\n"
     "        bg = bg.resize((W, H), Image.BILINEAR).filter(ImageFilter.GaussianBlur(4))\n"
     "        bg.paste(img, (random.randint(0, W - w), random.randint(0, H - h)))\n"
     "        return bg\n"
     "\n"
     "\n"
     "class DataAugmentationDINO(object):"),
]
for old, new in edits:
    assert src.count(old) == 1, f'anchor not found exactly once: {old[:60]!r}'
    src = src.replace(old, new)
open(path, 'w').write(src)
print('zoom patch applied: 5 edits')

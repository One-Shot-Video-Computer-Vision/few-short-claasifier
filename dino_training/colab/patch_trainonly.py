# Adds --train_only {early3,norm} to the patch_dino.py-patched main_dino.py.
# Idempotent; default '' leaves behaviour unchanged. Runs before the DDP wrap,
# right after the --freeze_blocks block, so it overrides it when set.
#   early3: backbone trainable = patch_embed, cls_token, pos_embed, blocks 0-2
#           (surgical fine-tuning, Lee et al. ICLR 2023: input-level shift ->
#           tune the EARLY layers; this project had only ever tuned 9-11)
#   norm:   backbone trainable = LayerNorm weights/biases only
#           (HPT-BN, Reed et al. WACV 2022: < 10k images -> update only the norms)
# The DINO head stays trainable in both.
import sys

path = sys.argv[1] if len(sys.argv) > 1 else '/content/dino/main_dino.py'
src = open(path).read()
if 'train_only' in src:
    print('train_only patch already applied'); sys.exit(0)

edits = [
    ("    parser.add_argument('--momentum_teacher'",
     "    parser.add_argument('--train_only', default='', choices=['', 'early3', 'norm'],\n"
     "        help='restrict trainable backbone params (overrides --freeze_blocks)')\n"
     "    parser.add_argument('--momentum_teacher'"),
    ("    # move networks to gpu\n    student, teacher = student.cuda(), teacher.cuda()",
     "    if getattr(args, 'train_only', ''):\n"
     "        _n_tr = 0\n"
     "        for _pn, _pp in student.named_parameters():\n"
     "            if 'backbone.' not in _pn:\n"
     "                continue\n"
     "            _tail = _pn.split('backbone.', 1)[-1]\n"
     "            if args.train_only == 'early3':\n"
     "                _on = _tail.startswith(('patch_embed', 'cls_token', 'pos_embed')) or (\n"
     "                    _tail.startswith('blocks.') and int(_tail.split('.')[1]) < 3)\n"
     "            else:\n"
     "                _on = 'norm' in _tail\n"
     "            _pp.requires_grad = _on\n"
     "            _n_tr += _on\n"
     "        _total = sum(1 for _ in student.named_parameters())\n"
     "        _nparam = sum(p.numel() for n, p in student.named_parameters() if p.requires_grad and 'backbone.' in n)\n"
     "        print('train_only=%s: %d backbone tensors trainable (%d params), %d tensors total'\n"
     "              % (args.train_only, _n_tr, _nparam, _total), flush=True)\n"
     "\n"
     "    # move networks to gpu\n    student, teacher = student.cuda(), teacher.cuda()"),
]
for old, new in edits:
    assert src.count(old) == 1, f'anchor not found exactly once: {old[:60]!r}'
    src = src.replace(old, new)
open(path, 'w').write(src)
print('train_only patch applied: 2 edits')

"""Label drift on many photos. For each photo of the validation sample and each
condition, store the model's top-5 answers. Conditions:
  input_all : input into every area multiplied by lambda (the simulated DOI)
  rec_all   : every area's own activity multiplied by lambda (the opposite manipulation)
  input_V1  : input multiplied by lambda in V1 only
Usage: python -I sweep.py <folder with photos and labels.tsv> <out.json>"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np, torch
from PIL import Image
from doi import AREAS, load_model, norm

val, outp = Path(sys.argv[1]), Path(sys.argv[2])
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = load_model(dev)
rows = [l.split("\t") for l in (val / "labels.tsv").read_text().splitlines()]
labels = torch.tensor([int(r[1]) for r in rows])

def load(name):  # 256x256 photo -> centre crop 224, the standard evaluation crop
    im = Image.open(val / name).convert("RGB")
    assert im.size == (256, 256), im.size
    im = im.crop((16, 16, 240, 240))
    return torch.from_numpy(np.asarray(im).copy()).float().div(255).permute(2, 0, 1)

X = torch.stack([load(r[2]) for r in rows])
LAMS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
conds = {f"input_all@{l:g}": dict(lam_in=l) for l in LAMS}
conds.update({f"rec_all@{l:g}": dict(lam_rec=l) for l in LAMS})
conds.update({f"input_V1@{l:g}": dict(lam_in=l, areas=["V1"]) for l in LAMS})

@torch.no_grad()
def run(**kw):
    outs = []
    for i in range(0, len(X), 50):
        lg, _ = model(norm(X[i:i + 50].to(dev)), **kw)
        outs.append(lg.float().cpu())
    return torch.cat(outs)

res = {}
for name, kw in conds.items():
    p = run(**kw).softmax(-1)
    v, i = p.topk(5)
    res[name] = dict(top5=i.tolist(), p5=[[round(float(q), 4) for q in r] for r in v])
    print(name, "top1", round(float((i[:, 0] == labels).float().mean()), 3), flush=True)

# checks: (a) halving the input equals doubling the area's own activity
a, b = run(lam_in=0.5), run(lam_rec=2.0)
# (b) the "naive" version: scale the input convolution's weights and bias. GroupNorm undoes it.
import copy
m2 = copy.deepcopy(model)
for ar in AREAS:
    blk = getattr(m2, ar); blk.conv_input.weight.mul_(0.4); blk.conv_input.bias.mul_(0.4)
base = run()
outs = []
with torch.no_grad():
    for i in range(0, len(X), 50):
        outs.append(m2(norm(X[i:i + 50].to(dev)))[0].float().cpu())
naive = torch.cat(outs)
checks = dict(
    ratio_max_logit_diff=float((a - b).abs().max()), ratio_same_top1=float((a.argmax(1) == b.argmax(1)).float().mean()),
    naive_max_logit_diff=float((naive - base).abs().max()), naive_same_top1=float((naive.argmax(1) == base.argmax(1)).float().mean()),
    logit_scale=float(base.abs().mean()))
print(checks)
outp.write_text(json.dumps(dict(n=len(rows), labels=labels.tolist(), files=[r[2] for r in rows], lams=LAMS, res=res, checks=checks, device=str(dev))))

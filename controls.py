"""Controls for the recipe that reproduces the July image (match IT at the last time
step, Adam, lr 0.02). Question: is the rainbow texture specific to the DOI manipulation?"""
import json
from pathlib import Path
import torch
from doi import AREAS, HERE, act_loss, invert, load_img, load_model, norm, save_img, top5

dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
out = HERE / "out/controls"; out.mkdir(parents=True, exist_ok=True)
labels = (HERE / "img/imagenet_classes.txt").read_text().splitlines()
model = load_model(dev)
x0 = load_img(HERE / "img/dog.jpg", dev)
KW = dict(steps=400, lr=0.02, tv_weight=0.0, match_areas=["IT"], last_only=True)
shift = lambda base, tgt: float(act_loss(base, tgt, ["IT"], True))

with torch.no_grad():
    _, base = model(norm(x0))
res = {}

def run(name, target, logits=None):
    x, final = invert(model, x0, target, **KW)
    with torch.no_grad():
        relog, _ = model(norm(x))
    save_img(x, out / f"{name}.png")
    d = x - x0
    res[name] = dict(it_shift=round(shift(base, target), 4), residual=round(final, 4),
                     pixel_rms=round(float(d.pow(2).mean().sqrt()), 4),
                     perturbed_sees=top5(logits, labels)[:3] if logits is not None else None,
                     normal_on_new=top5(relog, labels)[:3])
    print(name, json.dumps(res[name]), flush=True)

# 1. DOI: input gain down, all areas
for lam in [0.8, 0.6, 0.4, 0.2]:
    with torch.no_grad():
        lg, tgt = model(norm(x0), lam_in=lam)
    run(f"doi_{lam:g}", tgt, lg)
doi_shift = res["doi_0.4"]["it_shift"]

# 2. Opposite manipulation: recurrent gain down (= input relatively up)
for lam in [0.4, 0.1]:
    with torch.no_grad():
        lg, tgt = model(norm(x0), lam_rec=lam)
    run(f"recdown_{lam:g}", tgt, lg)

# 3. No drug at all: random change to the IT activations, same size as DOI at 0.4
torch.manual_seed(0)
it = base[-1]["IT"]
noise = torch.randn_like(it)
scale = (doi_shift * (it ** 2).sum() / (noise ** 2).sum()).sqrt()
tgt = [dict(t) for t in base]
tgt[-1]["IT"] = torch.relu(it + scale * noise)
run("random_same_size", tgt)

# 4. No drug at all: the normal model's response to a different photo-free target:
#    the same dog, mirrored. A plain "see something slightly different" target.
with torch.no_grad():
    lg, tgt = model(norm(torch.flip(x0, dims=[3])))
run("mirrored_dog", tgt, lg)

(out / "controls.json").write_text(json.dumps(res, indent=1))

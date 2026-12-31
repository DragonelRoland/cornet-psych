"""Simulated DOI on CORnet-R.

Reimplementation from Milo Moses's slides of 2026-07-16 ("Giving DOI to CORnet-R:
turn input weights down, keep recurrent weights the same"). His own code is not
available, so every choice marked CHOICE below is mine and needs his confirmation.

Model definition follows dicarlolab/CORnet (cornet_r.py, GPL-3.0); weights are theirs.
"""
import argparse
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

HERE = Path(__file__).parent
AREAS = ["V1", "V2", "V4", "IT"]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class Block(nn.Module):
    def __init__(self, cin, cout, kernel_size=3, stride=1, out_shape=None):
        super().__init__()
        self.out_channels, self.out_shape = cout, out_shape
        self.conv_input = nn.Conv2d(cin, cout, kernel_size, stride=stride, padding=kernel_size // 2)
        self.norm_input = nn.GroupNorm(32, cout)
        self.conv1 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(32, cout)

    def forward(self, inp, state, batch, lam_in=1.0, lam_rec=1.0):
        if inp is None:  # t=0: no input yet above V1
            inp = torch.zeros(batch, self.out_channels, self.out_shape, self.out_shape,
                              device=self.conv1.weight.device)
        else:
            inp = torch.relu(self.norm_input(self.conv_input(inp)))
        if state is None:
            state = 0
        # CHOICE: the gain is applied after norm_input. Scaling the conv_input weights
        # themselves would be undone by the GroupNorm that follows them.
        x = lam_in * inp + lam_rec * state
        return torch.relu(self.norm1(self.conv1(x)))


class CORnetR(nn.Module):
    def __init__(self, times=5):
        super().__init__()
        self.times = times
        self.V1 = Block(3, 64, kernel_size=7, stride=4, out_shape=56)
        self.V2 = Block(64, 128, stride=2, out_shape=28)
        self.V4 = Block(128, 256, stride=2, out_shape=14)
        self.IT = Block(256, 512, stride=2, out_shape=7)
        self.decoder = nn.Sequential(OrderedDict([
            ("avgpool", nn.AdaptiveAvgPool2d(1)),
            ("flatten", nn.Flatten()),
            ("linear", nn.Linear(512, 1000)),
        ]))

    def forward(self, img, lam_in=1.0, lam_rec=1.0, areas=AREAS):
        """Returns logits and a list (one dict per time step) of area activations."""
        b = img.shape[0]
        g = lambda a, v: v if a in areas else 1.0
        out, states, trace = {"inp": img}, {}, []
        for a in AREAS:  # t = 0
            states[a] = out[a] = getattr(self, a)(img if a == "V1" else None, None, b,
                                                   g(a, lam_in), g(a, lam_rec))
        trace.append(dict(states))
        for _ in range(1, self.times):
            prev = "inp"
            for a in AREAS:
                states[a] = out[a] = getattr(self, a)(out[prev], states[a], b,
                                                       g(a, lam_in), g(a, lam_rec))
                prev = a
            trace.append(dict(states))
        return self.decoder(out["IT"]), trace


def load_model(device):
    # The checkpoint stores a few numpy scalars (epoch, accuracy) next to the weights.
    # Allow exactly those types instead of switching the safe loader off.
    import numpy.core.multiarray as ncm
    allowed = [(ncm.scalar, "numpy.core.multiarray.scalar"), np.dtype] + [getattr(np.dtypes, n) for n in dir(np.dtypes) if n.endswith("DType")]
    with torch.serialization.safe_globals(allowed):
        ckpt = torch.load(HERE / "weights/cornet_r-5930a990.pth", map_location="cpu", weights_only=True)
    sd = {k.removeprefix("module."): v for k, v in ckpt["state_dict"].items()}
    m = CORnetR()
    m.load_state_dict(sd)
    for p in m.parameters():
        p.requires_grad_(False)
    return m.eval().to(device)


def load_img(path, device):
    im = Image.open(path).convert("RGB").resize((224, 224), Image.BICUBIC)
    return torch.from_numpy(np.asarray(im).copy()).float().div(255).permute(2, 0, 1)[None].to(device)


def save_img(x, path):
    arr = (x[0].detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype("uint8")
    Image.fromarray(arr).save(path)


def norm(x):
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def top5(logits, labels):
    p = logits.softmax(-1)[0]
    v, i = p.topk(5)
    return [(labels[j], round(float(q), 3)) for q, j in zip(v, i)]


def act_loss(trace, target, match_areas=AREAS, last_only=False):
    """CHOICE: by default match every area at every time step, each term scaled by the
    target's energy. match_areas / last_only narrow that down."""
    loss, n = 0.0, 0
    pairs = list(zip(trace, target))
    for t, tgt_t in (pairs[-1:] if last_only else pairs):
        for a in match_areas:
            loss = loss + ((t[a] - tgt_t[a]) ** 2).sum() / (tgt_t[a] ** 2).sum().clamp_min(1e-8)
            n += 1
    return loss / n


def tv(x):
    return (x[..., 1:, :] - x[..., :-1, :]).abs().mean() + (x[..., :, 1:] - x[..., :, :-1]).abs().mean()


def invert(model, x0, target, steps, lr, tv_weight, seed=0, match_areas=AREAS, last_only=False, sign=False):
    """Find an image the unperturbed model responds to the way the perturbed model
    responded to x0. Starts from x0."""
    torch.manual_seed(seed)
    x = x0.clone().requires_grad_(True)
    opt = torch.optim.Adam([x], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        _, tr = model(norm(x))
        loss = act_loss(tr, target, match_areas, last_only)
        (loss + tv_weight * tv(x)).backward()
        if sign:  # fixed-size steps along the gradient sign, as in DeepDream-style recipes
            with torch.no_grad():
                x -= lr * x.grad.sign()
        else:
            opt.step()
        with torch.no_grad():
            x.clamp_(0, 1)
    with torch.no_grad():
        _, tr = model(norm(x))
        final = float(act_loss(tr, target, match_areas, last_only))
    return x.detach(), final


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=str(HERE / "img/dog.jpg"))
    ap.add_argument("--out", default=str(HERE / "out"))
    ap.add_argument("--lambdas", type=float, nargs="+", default=[1.0, 0.8, 0.6, 0.4, 0.2, 0.1])
    ap.add_argument("--areas", nargs="+", default=AREAS)
    ap.add_argument("--mode", choices=["input", "recurrent"], default="input",
                    help="input = DOI model (input gain down). recurrent = control (recurrent gain down).")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=0.004)
    ap.add_argument("--tv", type=float, default=0.0)
    ap.add_argument("--match", nargs="+", default=AREAS, help="areas whose activations are matched")
    ap.add_argument("--last-only", action="store_true", help="match only the last time step")
    ap.add_argument("--sign", action="store_true", help="sign-gradient steps instead of Adam")
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = ap.parse_args()

    dev = torch.device(a.device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    labels = (HERE / "img/imagenet_classes.txt").read_text().splitlines()
    model = load_model(dev)
    x0 = load_img(a.image, dev)
    stem = Path(a.image).stem
    tag = a.tag or f"{a.mode}_{'-'.join(a.areas)}_tv{a.tv:g}"

    with torch.no_grad():
        logits0, base = model(norm(x0))
    rows = []
    for lam in a.lambdas:
        kw = dict(lam_in=lam) if a.mode == "input" else dict(lam_rec=lam)
        with torch.no_grad():
            logits, target = model(norm(x0), areas=a.areas, **kw)
        shift = float(act_loss(base, target))  # how far the perturbed activations moved
        x, final = invert(model, x0, target, a.steps, a.lr, a.tv, match_areas=a.match,
                          last_only=a.last_only, sign=a.sign)
        with torch.no_grad():
            relogits, _ = model(norm(x))
        d = x - x0
        save_img(x, out / f"{stem}_{tag}_lam{lam:g}.png")
        rows.append(dict(
            lam=lam,
            perturbed_model_sees=top5(logits, labels),
            activation_shift=round(shift, 4),
            residual_after_fit=round(final, 4),
            pixel_rms_change=round(float(d.pow(2).mean().sqrt()), 4),
            pixel_max_change=round(float(d.abs().max()), 3),
            normal_model_on_new_image=top5(relogits, labels),
        ))
        print(json.dumps(rows[-1]), flush=True)
    meta = dict(image=a.image, mode=a.mode, areas=a.areas, steps=a.steps, lr=a.lr, tv=a.tv,
                match=a.match, last_only=a.last_only, sign=a.sign,
                device=str(dev), baseline_top5=top5(logits0, labels), rows=rows)
    (out / f"{stem}_{tag}.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()

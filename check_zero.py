import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np, torch
from PIL import Image
from doi import load_model, norm, AREAS
val = Path(sys.argv[1]); names = (Path(__file__).parent / "img/imagenet_classes.txt").read_text().splitlines()
m = load_model(torch.device("cpu"))
fs = sorted(val.glob("*.jpg"))[:40]
X = torch.stack([torch.from_numpy(np.asarray(Image.open(f).convert("RGB").crop((16,16,240,240))).copy()).float().div(255).permute(2,0,1) for f in fs])
with torch.no_grad():
    for kw in [dict(lam_in=0.0), dict(lam_in=0.0, areas=["V2","V4","IT"]), dict(lam_in=0.0, areas=["V1"]), dict(lam_rec=0.0)]:
        lg,_ = m(norm(X), **kw); p = lg.softmax(-1)
        top = p.argmax(1)
        print(kw, "distinct answers:", len(set(top.tolist())), "| first:", names[int(top[0])], round(float(p[0].max()),3), "| spread of logits across photos:", round(float(lg.std(0).mean()),4))
    lg,_ = m(norm(X)); print("sober spread:", round(float(lg.std(0).mean()),4))

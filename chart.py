"""Figure 3: two panels from the 500-photo run. Static PNG drawn with PIL."""
import json, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
s = json.loads(Path(sys.argv[1]).read_text())
LAMS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
SER = [("input_all", "Input turned down, all four areas (the simulated drug)", "#257de0"),
       ("input_V1", "Input turned down, V1 only", "#f47230"),
       ("rec_all", "Own activity turned down, all four areas (the opposite)", "#00b894")]
K = 2
W, H = 1500 * K, 640 * K
im = Image.new("RGB", (W, H), "#ffffff"); d = ImageDraw.Draw(im)
F = lambda sz, b=False: ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", sz * K, index=1 if b else 0)
INK, SUB, GRID = "#191919", "#666666", "#e6e6e6"
d.text((40 * K, 24 * K), "What the model gets right as each manipulation gets stronger", font=F(22, True), fill=INK)
d.text((40 * K, 56 * K), "CORnet-R on the first 500 photos of the ImageNet validation set. 1.0 is the unchanged model.", font=F(15), fill=SUB)
# legend
x = 40 * K
for key, name, col in SER:
    d.line([(x, 104 * K), (x + 28 * K, 104 * K)], fill=col, width=3 * K)
    d.text((x + 36 * K, 95 * K), name, font=F(14), fill=INK)
    x += (36 + 18) * K + int(d.textlength(name, font=F(14)))
panels = [("top1", "Photos given the correct label", 60, "of 500 photos"),
          ("dogdog", "Dog photos still called some breed of dog", 100, "of the 60 dog photos")]
pw, ph, top = 600 * K, 380 * K, 190 * K
for pi, (metric, title, ymax, sub) in enumerate(panels):
    x0 = (90 + pi * 730) * K; y0 = top
    d.text((x0 - 50 * K, y0 - 52 * K), title, font=F(16, True), fill=INK)
    d.text((x0 - 50 * K, y0 - 28 * K), "Share " + sub, font=F(13), fill=SUB)
    X = lambda l: x0 + (1.0 - l) / 0.9 * pw
    Y = lambda v: y0 + ph - v / ymax * ph
    for t in range(0, ymax + 1, 20):
        d.line([(x0, Y(t)), (x0 + pw, Y(t))], fill=GRID, width=K)
        lab = f"{t}%"; d.text((x0 - 12 * K - d.textlength(lab, font=F(13)), Y(t) - 8 * K), lab, font=F(13), fill=SUB)
    for l in LAMS:
        lab = f"{l:g}" if l != 1 else "1.0"
        d.text((X(l) - d.textlength(lab, font=F(13)) / 2, y0 + ph + 10 * K), lab, font=F(13), fill=SUB)
    d.text((x0, y0 + ph + 36 * K), "Gain (multiplier). Lower is a stronger manipulation.", font=F(13), fill=SUB)
    for key, name, col in SER:
        pts = [(X(l), Y(100 * s[f"{key}@{l:g}"][metric])) for l in LAMS]
        d.line(pts, fill=col, width=2 * K, joint="curve")
        for (px, py) in pts:
            d.ellipse([px - 4 * K, py - 4 * K, px + 4 * K, py + 4 * K], fill=col, outline="#ffffff", width=K)
    # selective value labels at gain 0.4, where the three lines are furthest apart
    for key, name, col in SER:
        v = 100 * s[f"{key}@0.4"][metric]
        lab = f"{v:.0f}%"
        dx, dy = {"input_all": (8, -26), "input_V1": (8, -26), "rec_all": (-44, 10)}[key]
        d.text((X(0.4) + dx * K, Y(v) + dy * K), lab, font=F(13, True), fill=INK)
im.save(sys.argv[2])

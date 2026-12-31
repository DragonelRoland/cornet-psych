"""Fetch the first N photos of the ImageNet-1k validation split (256x256 copy on
Hugging Face, benjamin-paine/imagenet-1k-256x256) through the dataset viewer API.
Writes <index>_<label>.jpg into the target folder and labels.tsv next to them."""
import json, sys, time, urllib.request, urllib.parse
from pathlib import Path

out = Path(sys.argv[1]); n = int(sys.argv[2])
base = "https://datasets-server.huggingface.co/rows?" 
ds = "benjamin-paine/imagenet-1k-256x256"
rows = []
def get(url, tries=5):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python-urllib"}), timeout=60) as r:
                return r.read()
        except Exception as e:
            time.sleep(2 + 3 * k)
    raise SystemExit(f"failed: {url[:120]}")
for off in range(0, n, 100):
    q = urllib.parse.urlencode(dict(dataset=ds, config="default", split="validation", offset=off, length=min(100, n - off)))
    d = json.loads(get(base + q))
    for r in d["rows"]:
        idx, row = r["row_idx"], r["row"]
        f = out / f"{idx:05d}_{row['label']}.jpg"
        if not f.exists():
            f.write_bytes(get(row["image"]["src"]))
        rows.append((idx, row["label"], f.name))
    print(off, len(rows), flush=True)
(out / "labels.tsv").write_text("".join(f"{i}\t{l}\t{f}\n" for i, l, f in rows))

import json, sys, collections, math
from pathlib import Path
d = json.loads(Path(sys.argv[1]).read_text())
names = (Path(__file__).parent / "img/imagenet_classes.txt").read_text().splitlines()
lab, res, n = d["labels"], d["res"], d["n"]
sober = res["input_all@1"]["top5"]
dog = lambda c: 151 <= c <= 268          # the 118 dog breeds of ImageNet-1k
animal = lambda c: c <= 397              # classes 0-397 are animals
dogs = [k for k in range(n) if dog(lab[k])]; animals = [k for k in range(n) if animal(lab[k])]
things = [k for k in range(n) if not animal(lab[k])]
print("n", n, "dog photos", len(dogs), "animal photos", len(animals), "non-animal", len(things))
out = {}
for fam in ["input_all", "rec_all", "input_V1"]:
    print("\n", fam)
    print("lam  top1  top5  sameAsSober  inSoberTop5  dog->dog  animal->animal  thing->animal  distinct  conf  most frequent answers")
    for l in d["lams"]:
        r = res[f"{fam}@{l:g}"]; t5 = r["top5"]; p5 = r["p5"]
        top1 = sum(t5[k][0] == lab[k] for k in range(n)) / n
        top5 = sum(lab[k] in t5[k] for k in range(n)) / n
        same = sum(t5[k][0] == sober[k][0] for k in range(n)) / n
        insob = sum(t5[k][0] in sober[k] for k in range(n)) / n
        dd = sum(dog(t5[k][0]) for k in dogs) / len(dogs)
        aa = sum(animal(t5[k][0]) for k in animals) / len(animals)
        ta = sum(animal(t5[k][0]) for k in things) / len(things)
        cnt = collections.Counter(t5[k][0] for k in range(n))
        conf = sum(p5[k][0] for k in range(n)) / n
        mf = ", ".join(f"{names[c].split(',')[0]} {v}" for c, v in cnt.most_common(4))
        out[f"{fam}@{l:g}"] = dict(top1=top1, top5=top5, same=same, insob=insob, dogdog=dd, aa=aa, ta=ta, distinct=len(cnt), conf=conf, most=cnt.most_common(5))
        print(f"{l:<4g} {top1:5.3f} {top5:5.3f} {same:8.3f} {insob:11.3f} {dd:9.3f} {aa:12.3f} {ta:12.3f} {len(cnt):9d} {conf:6.3f}  {mf}")
# wrong answers only: of the photos the sober model got right, where does the dosed answer land?
print("\nOf photos the sober model labels correctly, when the manipulated model is wrong: share of wrong answers inside the sober top-5")
right = [k for k in range(n) if sober[k][0] == lab[k]]
for fam in ["input_all", "rec_all", "input_V1"]:
    row = []
    for l in d["lams"]:
        t5 = res[f"{fam}@{l:g}"]["top5"]
        wrong = [k for k in right if t5[k][0] != lab[k]]
        near = sum(t5[k][0] in sober[k] for k in wrong)
        row.append(f"{l:g}: {near}/{len(wrong)}")
    print(fam, " | ".join(row))
Path(sys.argv[2]).write_text(json.dumps(out, indent=1))

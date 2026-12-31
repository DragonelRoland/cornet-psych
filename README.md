# A simulated psychedelic on CORnet-R

Code and numbers for an experiment that Milo Moses proposed in a talk in July 2026 and that we first ran together that evening. A write-up is in preparation.

The idea: the psychedelic DOI weakens visual responses in mouse V1 (Michaiel, Parker and Niell, 2019), so turn the input into each area of a recurrent, brain-like vision model down and leave its recurrent activity alone. This repository is Roland Graser's rebuild of that experiment from Milo's slides, made in December 2026 with an AI coding agent (Claude), with controls and a run on 500 photos. Milo has not reviewed this code.

## What is here

| File | Does |
|---|---|
| `doi.py` | CORnet-R with two gains per area: `lam_in` on the input, `lam_rec` on the area's own previous output. Also the step that turns a changed model response into a picture. |
| `controls.py` | The picture step with four control targets. Shows that the rainbow texture does not depend on the gain. |
| `fetch_val.py` | Downloads the first N photos of the ImageNet validation set. |
| `sweep.py` | Top-5 answers for every photo at ten gains, for three manipulations. Also checks that halving the input equals doubling the recurrent activity, and that scaling the input weights does nothing. |
| `analyse.py` | Accuracy, number of different answers, and how many dog photos are still called a dog. |
| `chart.py` | Figure 3. |
| `results/` | The numbers behind every figure. `sweep500.json` holds the top-5 answers for all 500 photos and 30 conditions. |

## Run it

Needs Python with PyTorch, NumPy and Pillow.

```
mkdir -p weights val
curl -L -o weights/cornet_r-5930a990.pth https://s3.amazonaws.com/cornet-models/cornet_r-5930a990.pth
python fetch_val.py val 500
python sweep.py val results/sweep500.json
python analyse.py results/sweep500.json results/sweep500_summary.json
python controls.py
```

## Results in short

- Unchanged, the model labels 54% of the 500 photos correctly. With the input gain at 0.4 in all four areas it labels 5% correctly, with the recurrent gain at 0.4 it labels 26% correctly.
- With the input turned down the answers stop depending on the photo: 381 different answers unchanged, 22 at gain 0.2, and "maze" for 427 of 500 photos at 0.1.
- Each area normalises its activity, so only the ratio of input to recurrent activity counts. Input gain 0.5 and recurrent gain 2 give the same label on all 500 photos.
- The rainbow texture in pictures made by matching the model's top-area activity appears with every target, with or without the manipulation.

## Limits

One model, 500 photos, no comparison with human data. The model is the first published CORnet-R, which its authors later replaced with CORnet-RT because it does not unroll time the way a brain would (see the note in their README); the run on CORnet-RT is still to do. The manipulation copies one measured effect from mouse V1 and applies it to all areas of a model of the primate visual system.

## Licence

GPL-3.0. The model definition in `doi.py` follows `cornet_r.py` from [dicarlolab/CORnet](https://github.com/dicarlolab/CORnet), which is GPL-3.0; the weights are theirs. `img/dog.jpg` is the photo used in the July run; `img/dog_milo_output.jpg` is the picture that run produced.

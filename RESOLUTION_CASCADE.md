# Green ViT, night 3: resolution cascade

*Run on 14 November 2026. Accuracy runs only. No energy was measured tonight, because other apps were running. Every saving below is **predicted** from the cost tables or **counted** in MACs.*

## 1. Why the method changed

The merge and exit method gave about 35% measured savings at batch 32, at −0.24 points. Merging added only about 6.5 measured points over exits alone, and it cost energy at GPU batch 1. More seeds would not change that: three seeds already agreed.

Tonight's first control showed where the waste is. **CIFAR-10 images are 32×32 pixels, and we upsample them to 224×224**, so each of the 196 patch tokens covers about 2×2 original pixels. Most tokens repeat their neighbours. Token merging was recovering this redundancy indirectly and only in part.

| B0, no retraining, evaluated at | Tokens | Validation accuracy |
|---|---|---|
| 224 (as trained) | 196 | 96.98% |
| 192 | 144 | 96.28% |
| 160 | 100 | 95.98% |
| 128 | 64 | 92.88% |
| 96 | 36 | 59.68% |

Fine-tuning a model at a single lower resolution, with the same recipe as B0, gives:

| Dedicated model | Tokens | Validation | Selection pool (25,000) | MACs against B0 |
|---|---|---|---|---|
| B0 (224) | 196 | 96.98% | 96.74% | 100% |
| r160 | 100 | 96.65% | 96.37% | about 49% |
| r128 | 64 | 95.67% | 95.60% | about 31% |

**This threatens the old method.** A reviewer could train at 160 px and get about 50% fewer operations for −0.37 points, which beats merge + exits on both counts. Any paper on this setup must include a lower-resolution baseline.

## 2. The new method: one elastic backbone and a resolution cascade

| Part | What it does | Prior art |
|---|---|---|
| Elastic-resolution training | One ViT-Tiny is trained at 224 and at one random lower resolution (64–160) each step, with in-place distillation from the 224 output (the "sandwich rule") | Slimmable / BigNAS / MutualNet (width and resolution), FlexiViT (patch size) |
| Resolution cascade | Run a cheap low-resolution pass. Stop if its entropy is below a threshold, otherwise run a higher resolution and average the probabilities of the passes | DVT (NeurIPS 2021), CF-ViT (AAAI 2023), model cascades ("Wisdom of Committees", ICLR 2022) |
| Patch-average exits | Optional exit inside the last stage, as before | LGViT, Fusion |
| Exact-bound selection | The same Pareto testing with Clopper-Pearson bounds as before | Pareto Testing (ICLR 2023) |

The parts are known. The combination (one backbone serving every stage, a certified operating point, and measured energy by device and batch size) is what we would claim, after a literature check.

## 3. Results so far (selection pool only, test set untouched)

*GPU batch 32 uses the float16 cost table, as all earlier selection did. Token counts of 65 and above fall inside the measured table. Counts below 51 (64 and 96 px) are extrapolated and marked.*

### Cascade of two separate dedicated models (r128 → B0)

This needs no new training and is the "two models" baseline that the elastic backbone must match. Each cell is mean predicted saving over 5 resplits of the pool, under the exact bound at 90% confidence. "Over" is the share of selections that broke the limit on the full pool.

| Family | Setting | 0.25-pt limit | 0.5-pt limit | 1-pt limit | Over |
|---|---|---|---|---|---|
| B0 + exits | GPU b32 | 19.1% | 21.6% | 60.6%* | 0% |
| **r128 → B0 cascade** | GPU b32 | **35.4%** | **45.7%** | 57.0% | 0% |
| B0 + exits | CPU b1 | 23.5% | 26.6% | 53.0%* | 0% |
| **r128 → B0 cascade** | CPU b1 | **32.9%** | **36.0%** | 48.5% | 0% |
| B0 + exits | MACs | 24.4% | 27.4% | 63.5%* | 0% |
| **r128 → B0 cascade** | MACs | **53.4%** | **61.5%** | 65.9% | 0% |

\* At the 1-point limit, the static family switches to the r160 model.

For comparison, the old merge + exit method had a predicted resplit mean of 24.4% at GPU batch 32 and the 0.5-point limit (34.0% on its main split).

**How it works.** With thresholds 0.2 and 0.12, 90.6% of images stop after the 128 px pass, at 98.7% accuracy on those images. The other 9.4% run at 224, and the two passes are averaged. Overall pool accuracy is 96.83%, against B0's 96.74%. Averaging the 128 and 224 passes for every image gives 96.95%, so ensembling across resolutions is what recovers the accuracy.

**Test set**, reported once after the rule fixed the designs (B0 96.70% on test; ± is one standard error):

| Setting | Limit | Cascade design | Predicted saved | Test accuracy change | B0 + exits, same rule |
|---|---|---|---|---|---|
| GPU b32 | 0.25 | `128-224 ens t=0.25 g8@0.25` | **44.6%** | −0.15 ± 0.13 | 20.6%, −0.11 |
| GPU b32 | 0.5 | `128-224 ens t=0.3 g8@0.25` | **48.5%** | −0.39 ± 0.15 | 24.5%, −0.20 |
| CPU b32 | 0.25 | `128-160-224 last t=0.2,0.3` | **56.4%** | −0.07 ± 0.12 | 21.5%, −0.11 |
| CPU b32 | 0.5 | `128-160-224 last t=0.25,0.4` | **60.3%** | −0.36 ± 0.15 | 25.6%, −0.20 |
| CPU b1 | 0.5 | `128-224 ens t=0.3 g8@0.25` | **38.0%** | −0.39 ± 0.15 | 29.3%, −0.41 |
| GPU b1 | 0.5 | `128-224 ens t=0.3 g8@0.25` | **40.0%** | −0.39 ± 0.15 | 14.6%, −0.41 |

29 of 30 cascade selections stayed within their limit on test. The one miss was CPU b32 at the 1-point limit (−1.09). The bound allows a 10% failure rate per selection. Under the same rule, r160 and r128 alone could not be certified at 0.25 or 0.5 points, and r128 could not be certified at all.

### Elastic backbone (one model for all stages)

After 5 epochs, with the same recipe and seed, one elastic model matches each dedicated model at its own resolution (validation):

| Resolution | Elastic (one model) | Dedicated model |
|---|---|---|
| 64 | 84.95% | not trained |
| 96 | 94.03% | not trained |
| 128 | 95.80% | r128: 95.67% |
| 160 | 96.65% | r160: 96.65% |
| 224 | 96.90% | B0: 96.97% |

So one set of weights replaces three dedicated models. It also adds 64 and 96 px stages that can be tried as an even cheaper first pass.

*Cascade selection on the elastic model is not done yet. Its feature extraction was stopped at 10:42 because the laptop was overheating. Resume with `GV_MODELS="elastic:64,96,128,160,224" .venv/bin/python scripts/extract_elastic.py` (about 35 minutes), then `GV_MODEL=elastic GV_OUT=selection_elastic GV_STATIC= .venv/bin/python scripts/cascade_selection.py --repeats 10 --report-test`.*

## 4. Problems tonight

- **A bug made the first four elastic runs invalid.** `prep()` divided the batch by 255 in place, so the low-resolution path of each step saw a near-blank image. Their low-resolution accuracy stayed at the zero-shot level (64 px: 22%). The runs are archived in `outputs/results/elastic/models/_invalid_prep_bug/`. Dedicated r160 and r128 were not affected, because they call `prep()` once per step.
- **The machine rebooted or slept between 03:33 and 07:37.** The first queue had already finished.
- **I ran out of GPU memory** by extracting features while training, which cost about 20 minutes. GPU jobs now run one at a time.
- **The GPU ran at 88–92 °C** in software thermal slowdown all night, so epochs took 18–20 minutes instead of about 8.

## 5. What still needs doing

1. **Real energy** (`scripts/cascade_energy.py`, apps closed). It matters most at GPU batch 1, where kernel overheads dominate small token counts and the predictions are least reliable.
2. Test-set report for every family, in one run, after all designs are locked.
3. Elastic backbone seeds 1 and 2.
4. CIFAR-100. The resolution effect should be checked on a dataset where 32 px images are harder.
5. A literature check against DVT, CF-ViT, ResFormer, FlexiViT and the model-cascade papers.

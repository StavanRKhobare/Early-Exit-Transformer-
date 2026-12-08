# Runbook: the single holdout test (ThinkingViT + depth exits)

This runbook is for team members who have only cloned the repository. They have no datasets, cached features or model weights. Follow it top to bottom, and don't skip the checks.

| | |
|---|---|
| **What you are running** | The final, pre-registered test of the method: `scripts/lattice/holdout.py`. |
| **Why it matters** | Every number reported so far comes from the *calibration* split. The *holdout* split has never been read. The paper's final numbers come from this run, and **this run happens only once.** |
| **What you need** | A Google account (for Colab) **or** a Linux/macOS machine with Python 3.10–3.12 and about 3 GB of free disk. Also the data bundle link from Stavan. |
| **Time** | Setup: 10–15 min (mostly downloads). Part B: about 4 min on a 4-core laptop CPU. Part C is optional but recommended: about 1.5–2 h on a Colab GPU. Part D: about 4–6 min. |

---

## 0. Ground rules (read before typing anything)

1. **Run the real holdout (Part D) once.** If it crashes, you may fix the crash (a missing package, a path) and run it again. You may **never** change thresholds, budgets, ε, δ, seeds, datasets or any code that affects the numbers, and you may never re-run it because you don't like the result. The rules are in `outputs/results/lattice/PREREG_HOLDOUT.md`. Read its "Not changed after this point" list.
2. **Decide about Part C before Part D.** `holdout.py` automatically includes every fine-tuned dataset whose features exist. CIFAR-100 fine-tuned results can only enter the paper if Part C finishes *before* Part D. Afterwards it is too late.
3. **Don't open, plot or summarise `outputs/results/lattice/holdout/` before Part D finishes.** Send it to Stavan as it is (Part E).
4. Keep every log. Paste the terminal output into the shared notes as you go.

---

## 1. Get the code and the data bundle

### 1.1 Clone

```bash
git clone https://github.com/StavanRKhobare/Early-Exit-Transformer-.git green-vit
cd green-vit
```

The repository is public, so no login is needed.

Check that the files the test needs are in the clone (they are force-added, because `outputs/` is otherwise git-ignored):

```bash
ls outputs/results/lattice/
# must list: PREREG_HOLDOUT.md  costs2_cpu_fp32_r224.csv  costs2_gpu_fp32_r224.csv
#            splits2_cifar100.json splits2_dtd.json splits2_flowers.json splits2_woof.json splits_woof.json
#            holdout_dry_reference/   (primary.csv, risk.csv, info.csv, secondary.csv, fronts.csv, meta.json)
```

If any of them is missing, **stop** and tell Stavan.

### 1.2 Download the data bundle (cached model outputs, about 341 MB)

`holdout_bundle.zip` is in the team Google Drive folder (https://drive.google.com/drive/folders/1kNMu7Wcisd7YDRJmBdbjfroHHh9hAGtI). It holds the frozen-model probabilities and the fine-tuned features for Flowers-102, CIFAR-100, DTD and Imagewoof, so **you don't need to download any image dataset for Parts B and D.**

```bash
pip install gdown            # or open the Drive folder in a browser and download holdout_bundle.zip into the repo folder
# Drive folder: https://drive.google.com/drive/folders/1kNMu7Wcisd7YDRJmBdbjfroHHh9hAGtI
gdown 1-oGWQsi7GQJo-j7R2jlmLYIFWUccimII -O holdout_bundle.zip
mkdir -p outputs && unzip -o holdout_bundle.zip -d outputs/      # creates outputs/scratch/lattice/*.npz
sha256sum holdout_bundle.zip outputs/scratch/lattice/*.npz
```

The checksums must be exactly:

```
8062137b4d1ae6c6129d9bbd717613daeca53dd976c8cc87bad3c43ccfb3c4cf  holdout_bundle.zip
bac884540428f44b5ba5edb71e1867339ccfb6488c1576bedcfd89e8018b3f35  outputs/scratch/lattice/feats2_dtd_ft.npz
22cd476ac52bcbf45cd5f26de52486fd6944d3c25d9ef1bc65801a6976ffa503  outputs/scratch/lattice/feats2_flowers_ft.npz
49f13026b8d8e9b48c24017d86c3635dd178619239199187cb2d291c830ab81b  outputs/scratch/lattice/probs2_cifar100.npz
e9bc9c6ef8c2f9738019d2e71f3274ddae8b4815d8cdef3a1aab7b642788bf83  outputs/scratch/lattice/probs2_dtd.npz
2c7ad1d77b35737beb857feb9bb15d88c5eeb8ecc6fbccf64896978b7c63ecd8  outputs/scratch/lattice/probs2_flowers.npz
9df35142bf1403f77db6c0071e64026e6a5fb9969ad9163a2a819b60f0797c8d  outputs/scratch/lattice/probs2_woof.npz
```

On macOS use `shasum -a 256` instead of `sha256sum`.

---

## 2. Part A: Python environment (CPU is enough for Parts B and D)

### Option 1: local Linux/macOS with `uv` (recommended)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh          # skip if you already have uv
uv venv -p 3.12 .venv
# torch and torchvision MUST come from the same index, in the same command, or timm fails with
# "operator torchvision::nms does not exist"
uv pip install -p .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install -p .venv/bin/python timm==1.0.31 numpy pandas scipy scikit-learn pillow
.venv/bin/python -c "import torch, torchvision, timm, sklearn, scipy, pandas; print(torch.__version__, torchvision.__version__, timm.__version__)"
```

Plain `pip` also works: create a venv with `python -m venv .venv`, then run the same two install lines with `.venv/bin/pip install ...`.

### Option 2: Google Colab

Colab already has torch and torchvision. In a code cell:

```python
!git clone https://github.com/StavanRKhobare/Early-Exit-Transformer-.git green-vit
%cd green-vit
!pip -q install timm==1.0.31 gdown nvidia-ml-py
!gdown 1-oGWQsi7GQJo-j7R2jlmLYIFWUccimII -O holdout_bundle.zip && mkdir -p outputs && unzip -o -q holdout_bundle.zip -d outputs/
!sha256sum holdout_bundle.zip outputs/scratch/lattice/*.npz
```

On Colab, use `python` wherever this runbook says `.venv/bin/python`.

---

## 3. Part B: verify the environment with the dry run (required)

The dry run treats one half of the **calibration** split as if it were the holdout. It never touches a holdout image. The original machine already ran it, and its results are in `holdout_dry_reference/`. Your run must reproduce them.

```bash
HOLDOUT_DEV=cpu .venv/bin/python scripts/lattice/holdout.py --dry 2>&1 | tee dry_run.log
.venv/bin/python scripts/lattice/compare_dry.py 2>&1 | tee dry_compare.log
```

- The last line must be **`PASS: environment reproduces the reference dry run`**. On the original machine, a fresh clone reproduced every compared value exactly (difference 0).
- It also prints `new run has extra settings not in the reference (not compared, expected): [['dtd', 'finetuned']]`. That is expected, because the DTD fine-tuned features were made after the reference run. The dry run reports `204 primary tests`; the reference had 170.
- If it says **FAIL**, stop. Send `dry_run.log` and `dry_compare.log` to Stavan, and don't continue to Part D.
- `HOLDOUT_DEV=cpu` makes the small exit probes train on the CPU. Use it in Part D too, even on Colab, so both runs use the same device.

---

## 4. Part C: CIFAR-100 fine-tuning (recommended; GPU required; must finish before Part D)

**Why do it.** At the moment the fine-tuned setting has Flowers-102, where the method meets its accuracy target, and DTD, where the calibration result was weak because there are only 470 images to fit the exit probes. A second fine-tuned dataset where the target is met makes the main claim ("the saving survives fine-tuning") much stronger. Reviewers will discount frozen-only evidence, because nobody deploys a frozen ImageNet model on a new dataset.

**Is it required?** No. The pre-registration says the fine-tuned setting covers CIFAR-100 "if run". Without it, the paper has one strong fine-tuned dataset instead of two. Decide as a team **before Part D**, and record the decision in the shared notes.

**Where to run it.** A Colab GPU runtime (Runtime → Change runtime type → T4 GPU) is enough. It needs about 6 GB of GPU memory, and it is not an energy measurement, so any NVIDIA GPU will do. The recipe is fixed in `scripts/lattice/finetune.py`: 10k-image class-balanced subset, 10 epochs, batch 32, AdamW, seed 0. **Don't change any argument.**

```python
# Colab, GPU runtime, inside green-vit/ (after Part A, Option 2)
# 1) CIFAR-100 images (about 170 MB) and the ThinkingViT ImageNet checkpoint (about 354 MB)
!bash scripts/lattice/download_data.sh cifar100
!mkdir -p data/weights
!gdown 143VXu0TW5eykRoXy1xEI7RH-JcxVp5Uf -O data/weights/ThinkingViT_3_6_800epochs.pth.tar      # from the team Drive folder
!sha256sum data/weights/ThinkingViT_3_6_800epochs.pth.tar
# must be 5bebcd37217fff428c4a903f60a1d1412c03ef3fdf46a34ae80e4feaae8b6e8f
```

The checkpoint is the 800-epoch DeiT-style `3H -> 6H` ThinkingViT (the same model is on Hugging Face as `NCPS/thinkingvit_deit-3h-6h-800epochs-imagenet1k`). The team Drive holds the exact file that every earlier result used. If the checksum differs, **stop**, because it is a different file.

```python
# 2) Smoke test: 25 steps, prints s/step and minutes/epoch, saves nothing
!python scripts/lattice/finetune.py cifar100 --epochs 10 --subset 10000 --time
!tail -2 outputs/results/lattice/finetune_cifar100.log

# 3) The real fine-tune (about 1-1.5 h on a T4). Keep the tab open; Colab disconnects idle sessions.
!python scripts/lattice/finetune.py cifar100 --epochs 10 --subset 10000
!tail -3 outputs/results/lattice/finetune_cifar100.log          # last line: "saved ft_cifar100.pt in ... min"

# 4) Fine-tuned features for the cal + holdout images only (about 5-10 min). This computes features; it evaluates nothing.
!python scripts/lattice/extract2.py cifar100 --ft --lens --evalonly
!ls -la outputs/scratch/lattice/feats2_cifar100_ft.npz
```

If Colab disconnects during step 3, start step 3 again from the beginning. A partial run is not valid. Keep the log.

**Bring the results home.** If you will run Part D somewhere else, download `outputs/scratch/lattice/feats2_cifar100_ft.npz`, `outputs/results/lattice/finetune_cifar100.log` and `outputs/results/lattice/finetune_cifar100.json`. Put them in the same paths on that machine. (`ft_cifar100.pt`, about 87 MB, is the model itself. Upload it to the team Drive and don't commit it.)

---

## 5. Part D: the single holdout read

Run this **once**. It is everything the paper's final numbers come from.

```bash
# confirm which settings will run: if Part C was done, the list must include ('cifar100', 'finetuned')
.venv/bin/python -c "import sys; sys.argv=['x']; sys.path.insert(0,'scripts/lattice'); import holdout as H; print(H.SETTINGS)"

date | tee holdout_run.log
HOLDOUT_DEV=cpu .venv/bin/python scripts/lattice/holdout.py 2>&1 | tee -a holdout_run.log
date | tee -a holdout_run.log
ls outputs/results/lattice/holdout/      # primary.csv secondary.csv risk.csv fronts.csv info.csv meta.json
```

Expected settings: `flowers/cifar100/dtd/woof` frozen, plus `flowers/dtd` fine-tuned, plus `cifar100` fine-tuned if Part C was done.

If it crashes, read the error. A missing package or file is fine: fix it, then run the same command again. Anything else: stop and send `holdout_run.log` to Stavan.

---

## 6. Part E: send the results back

```bash
pip freeze > outputs/results/lattice/holdout/env_freeze.txt 2>/dev/null || .venv/bin/python -m pip freeze > outputs/results/lattice/holdout/env_freeze.txt
zip -r holdout_results.zip outputs/results/lattice/holdout outputs/results/lattice/holdout_dry \
    dry_run.log dry_compare.log holdout_run.log outputs/results/lattice/finetune_cifar100.* 2>/dev/null
```

Upload `holdout_results.zip` to the team Drive and tell Stavan. Also write down who ran it, on which machine (Colab or laptop model), the date, and whether Part C was done.

---

## 7. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `operator torchvision::nms does not exist` | torchvision is from a different index than torch | Reinstall both together: `uv pip install -p .venv/bin/python --reinstall torch torchvision --index-url https://download.pytorch.org/whl/cpu` |
| `FileNotFoundError ... probs2_*.npz` | Bundle not unzipped into `outputs/` | `unzip -o holdout_bundle.zip -d outputs/`. The files must be in `outputs/scratch/lattice/` |
| `FileNotFoundError ... splits2_*.json` or `costs2_*.csv` | Old clone, from before the files were force-added | `git pull` |
| `compare_dry.py` FAIL on fine-tuned rows only | A different torch version gives slightly different probe fits | Send both logs to Stavan, who decides whether the difference is acceptable |
| `CUDA out of memory` in Part C | GPU too small | Use a Colab T4 (16 GB). Don't change the batch size |
| `ModuleNotFoundError: pynvml` | Only needed for temperature logging | `pip install nvidia-ml-py`, or ignore it: temperatures are then logged as -1 |
| Colab disconnected | Idle timeout | Re-run the cells from Part A, then continue where you were (restart a fine-tune from scratch) |

---

## 8. Already done (for the record)

- The small files a clone needs (splits, measured energy tables, pre-registration, dry-run reference) are committed, although `outputs/` is otherwise git-ignored.
- `holdout_bundle.zip` and the ThinkingViT checkpoint are in the team Drive folder: https://drive.google.com/drive/folders/1kNMu7Wcisd7YDRJmBdbjfroHHh9hAGtI

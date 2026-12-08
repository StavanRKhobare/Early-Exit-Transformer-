# Green Vision Transformers: depth exits for a nested elastic ViT, evaluated in measured energy

ThinkingViT (CVPR 2026) runs a 3-head sub-network on every image and widens to the full 6-head network only when the small one is unsure. It never stops early in depth: every image pays for all 12 blocks of round 1, which costs 45% of a full pass on our GPU at batch 1.

This project adds **depth exits inside ThinkingViT's first round**. A light probe at block 9 lets confident images stop there; otherwise the image stops at block 12 or goes to round 2. The policy has two entropy thresholds and one choice, all chosen on calibration data. Energy comes from per-stage tables measured with NVML (GPU) and RAPL (CPU) at batch 1 and 32.

## Result (single pre-registered holdout read, 8 Dec 2026)

| | |
|---|---|
| Energy to reach always-round-2 accuracy | Lower than native ThinkingViT in **42 of 42** tests (7 settings × GPU / GPU+host / CPU × batch 1 / 32), all significant after Holm correction over 238 tests |
| Saving | Flowers-102 40–59%, frozen DTD 42–51%, frozen CIFAR-100 27–29%, fine-tuned DTD and Imagewoof 17–18%, fine-tuned CIFAR-100 7.5–8% |
| Accuracy at a fixed energy budget | 42 significant gains and no significant loss in 112 feasible tests (up to +3.7 points) |
| Risk-controlled thresholds (Learn-then-Test) | Realised risk below ε in all 28 cases |

Full tables: `outputs/results/lattice/holdout/`. Figures: `figures/9_holdout/`. The history of the project, including the ideas that did not work, is in [`docs/PROJECT_JOURNEY.md`](docs/PROJECT_JOURNEY.md).

## Repository map

| Path | What it is |
|---|---|
| `scripts/lattice/` | Final method: ThinkingViT loading, feature extraction, exit probes, fine-tuning, cost tables, threshold search, holdout evaluation and figures (`make_paper_figures.py`) |
| `outputs/results/lattice/PREREG_HOLDOUT.md` | Pre-registration (22 Nov 2026) and its execution addendum |
| `outputs/results/lattice/holdout/` | Final holdout results: `primary.csv`, `secondary.csv`, `risk.csv`, `fronts.csv`, `info.csv` |
| `outputs/results/lattice/costs2_{gpu,cpu}_fp32_r224.csv` | Measured per-stage energy tables |
| `outputs/results/lattice/splits2_*.json` | Fixed probe_train / calibration / holdout splits |
| `run_holdout.bat`, `scripts/holdout_runner.py`, `RUNBOOK_HOLDOUT.md` | One-command holdout runner (Windows) and its runbook |
| `figures/` | All figures, by stage; see `figures/README.md` |
| `experiment.ipynb`, `scripts/*.py` | Earlier CIFAR-10 study (exits, token merging, certified selection, resolution); `scripts/make_results_doc.py` regenerates its results document |

## Reproduce

```bash
uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python -r requirements.txt
# Dry run on calibration data only; compare_dry.py must end with PASS
.venv/bin/python scripts/lattice/holdout.py --dry
.venv/bin/python scripts/lattice/compare_dry.py
# Figures for the holdout
.venv/bin/python scripts/lattice/make_paper_figures.py
```

The single holdout read is documented step by step in `RUNBOOK_HOLDOUT.md`. Energy measurement needs read access to `/sys/class/powercap/intel-rapl:0/energy_uj` and an NVIDIA GPU; start each measurement cool (GPU ≤ 70 °C, CPU ≤ 60 °C).

## Hardware

Energy tables: NVIDIA GTX 1650 Mobile + Intel Core i5-10300H (Ubuntu). Holdout run and CIFAR-100 fine-tune: RTX 4050 Laptop GPU (Windows 11). Python 3.12, PyTorch 2.14, timm 1.0.31.

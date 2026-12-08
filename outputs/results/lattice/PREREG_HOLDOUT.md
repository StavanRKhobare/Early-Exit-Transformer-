# Pre-registration for the single holdout read

Written 2026-11-22, before any holdout image was read. The holdout splits (`splits2`) have never been touched: not by fitting, not by thresholds, not by evaluation.

The framing below was changed by the user after the cal-only results, and before the holdout read. That is why the primary claim is now depth exits and no longer agreement gating.

## Scope
- **Model:** ThinkingViT 3H→6H (DeiT-Tiny-based), at 224 px, fp32.
- **Datasets:** Flowers-102, CIFAR-100, DTD (split 1) and Imagewoof (clean ILSVRC-val images only).
- **Settings:**
  - **Frozen:** the ImageNet checkpoint, with new probes at blocks 6, 9 and 12 of round 1 and at block 12 of round 2. Probes are fitted on probe_train and the temperature on cal.
  - **Fine-tuned:** end-to-end with ThinkingViT's two-round loss and a fixed recipe (`finetune.py`) on probe_train. Exit 12 and round 2 use the model's own heads. The exit-6 and exit-9 probes are fitted on cal only.
  - The fine-tuned setting covers only the datasets that get fine-tuned: Flowers, DTD, and CIFAR-100 if run (10k-image subset).
- **Energy:** the clean step-3 tables `costs2_{gpu,cpu}_fp32_r224.csv`, measured, with 70 °C (GPU) and 60 °C (CPU) start rules.
  - Cost models: GPU (NVML, device only), GPU + host (NVML + RAPL package during the GPU run) and CPU (RAPL package).
  - Each cost model is reported at batch 1 and batch 32. Batch 32 is grouped: each stage runs on the sub-batch that reached it, averaged over 20 random batchings.
  - Units: a full 6-head pass in the same cost model = 1.

## PRIMARY: ThinkingViT + depth exits vs native ThinkingViT, at matched measured energy
- **Depth exits.**
  - Entropy gating with an exit-9 stop: stop at block 9 if H9 ≤ a.
  - Otherwise run to block 12 and stop there if H12 ≤ b, else run round 2.
  - The answer exit for images that stop at 12 is chosen by the fixed answer-exit rule: exit 9 vs exit 12, by accuracy among stopped images on the selection data, with ties going to 12.
- **Native.** ThinkingViT's own policy: round 1 always runs to block 12, and round 2 is triggered by round-1 entropy, H12 > b.
- **Thresholds** are chosen on the full cal set for each cost model separately.
  - Fine-tuned exit probes: these choices use 5-fold out-of-fold probabilities within cal. The probe fitted on all of cal answers on the holdout.
- **Metrics on the holdout:**
  1. Energy to reach always-round-2 accuracy (the target is set on cal).
  2. Accuracy at budgets of 0.40, 0.50 and 0.60, with energy measured at the selected thresholds.
- **Tests.** Paired bootstrap over holdout images, 2,000 resamples, with thresholds fixed. P-values are two-sided bootstrap p-values.
  - **Holm correction** covers every primary test (dataset × setting × cost model × batch × metric). CIs are given at each test's Holm-adjusted level, and raw 95% CIs are listed too.
- **Risk-controlled version.** Fixed-sequence testing (Learn-then-Test).
  - Loss: 1[policy wrong AND always-round-2 right]. Parameters: δ = 0.1, ε ∈ {1%, 2%}.
  - Depth exits split ε in half across the two stages, with a union bound.
  - Cal is split into half S, which chooses the answer exit, and half T, which is used for testing. The halves are `StratifiedKFold(2, seed 0)`, half 0 = S. This direction is primary; the swapped direction is a sensitivity check.
  - Fine-tuned exit probes are fitted on S only.
  - Reported on the holdout: realised risk vs ε, plus energy for every cost model.

## SECONDARY (as pre-registered on cal in `steps23.py`; a frozen-setting claim)
- **Agreement rule:**
  - s12 = H9 + H12 + 1[a9≠a12];
  - s9 = H6 + H9 + 1[a6≠a9];
  - the answer-exit rule as above.
- **What it is compared against:**
  - ThinkingViT entropy;
  - entropy at exit 9;
  - mean and max of H9/H12;
  - PABEE-style patience-1 and patience-2;
  - agreement-first (lexicographic);
  - the PABEE-style cascade.
- **Measures:**
  - AUROC for "round 2 fixes it";
  - accuracy at matched round-2 calls;
  - calls needed to match always-round-2;
  - accuracy and energy at matched budgets;
  - the risk-controlled version.
- **Ablation:** a learned LR router, trained on cal.
- Holm correction is applied within the secondary family.
- The fine-tuned agreement-rule result on cal is already known to be a tie or a loss against entropy. It is reported, not claimed.

## Not changed after this point
- the budgets;
- the ε and δ values;
- the cost tables;
- the recipes;
- the halves;
- the answer-exit rule;
- the score definitions.

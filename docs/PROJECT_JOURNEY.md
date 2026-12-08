# Project journey

This replaces the earlier planning and results notes (`PROJECT_CONTEXT.md`, `RESEARCH_PLAN_2026.md`, `RESULTS.md`, `RESULTS_COMPARISON.md`, `RESOLUTION_CASCADE.md`, `NEXT_STEPS.md` and the explainer). They remain in the git history (up to commit `c49c5d2`). The final method and its test are in the [README](../README.md).

| Stage | Dates (2026) | Model and data | Outcome |
|---|---|---|---|
| 1. First pilots | 17–21 Oct | Frozen ViT-Tiny, CIFAR-10 (Kaggle) | Discarded: image-normalisation bug made the results invalid |
| 2. Frozen exits + token merging | 1 Nov | Frozen ViT-Tiny, CIFAR-10, 5,408 designs | Batch size decides whether merging pays |
| 3. Idea screens | 2–4 Nov | Frozen and fine-tuned ViT-Tiny | Fine-tuning and patch-average exit heads kept; five ideas rejected |
| 4. Shared backbone + certified selection | 4–7 Nov | Fine-tuned ViT-Tiny, CIFAR-10 | About 35% measured energy saved at −0.24 points |
| 5. Resolution cascade | 14 Nov | Elastic ViT-Tiny, CIFAR-10 | Strong, but already published |
| 6. Per-image axis choice (Phase 0) | 21 Nov | Frozen ThinkingViT, Imagenette/Imagewoof | Pre-registered NO-GO; depth identified as the missing move |
| 7. Clean data + depth exits | 21–22 Nov | ThinkingViT, four datasets, frozen and fine-tuned | Large savings on calibration data; plan pre-registered |
| 8. Holdout read | 8 Dec | Same | Confirmed: 42 of 42 energy tests significant |

## 1–2. Pilots and the frozen CIFAR-10 study

The two Kaggle pilots used the wrong input normalisation and were archived and never cited. The corrected study froze an ImageNet ViT-Tiny, trained exit heads after blocks 2–10, added token merging (ToMe) at 0, 25 and 50%, and swept entropy thresholds: 5,408 designs scored from cached features. The best designs were then measured on the GPU (fp16 and fp32) and the CPU at several batch sizes.

- Batch size decided whether merging paid off: at batch 32 and above, merging raised the saving from 25–27% to 35–37%; at batch 1 it added little, and in one cooled fp32 GPU run it used 9.1% more energy than the baseline.
- Where merging happens matters: a 50% merge after block 2 cost 6.70 points, after block 10 only 0.13.
- The frozen baseline was weak (92.03%), so the designs reached only 0.86 points.

## 3. Idea screens

Seven ideas were screened cheaply on validation data. Kept: fine-tuning with merging (baseline 92.03 → 96.70%, merge cost 0.88 → 0.28 points) and patch-average exit heads (block-6 exit 69 → 80%, block-9 exit 80 → 87.5%). Rejected: confidence-guided merging, reusing exit outputs in the final answer, exit-head-guided token choice, joint training of backbone and heads, and a learned exit gate (AUROC 0.805 against 0.814 for entropy). Choosing thresholds on validation data without a guarantee broke the accuracy limit in 51–93% of random splits.

## 4. Shared backbone and certified selection

One ViT-Tiny fine-tuned with a random token-merging schedule per step serves six merge schedules; patch-average exits are trained on top; a design is chosen by certified selection (a Pareto path built on 10,000 unused images, tested in order on 15,000 more with an exact Clopper–Pearson bound, in the style of Pareto Testing). Measured over 144 runs: **36.2% energy saved on the GPU and 34.8% on the CPU at batch 32** (26.9–31.3% at batch 1) at −0.24 points against 96.70%. Naive selection broke the 0.5-point limit in 42% of 50 resplits; ours never did. Three backbone seeds agreed. Every part of this method already existed in recent work, so it could not be presented as new.

## 5. Resolution and the elastic backbone

CIFAR-10 images are 32×32 upsampled to 224×224, so running at 160 px with 100 tokens kept 96.0% accuracy without retraining, beating merging plus exits. An elastic backbone trained at several resolutions matched dedicated models, and a cascade that runs 128 px first and 224 px only when unsure worked well. A 2026 preprint (ProgResViT, arXiv:2609.03216) had already published the same cascade, so the line was dropped.

## 6. Phase 0: choosing the compute axis per image

Every single axis (depth, width, resolution, tokens, precision) already had 2026 work. The open question was a per-image choice of which axis to add. On frozen ThinkingViT, a cheap first pass was followed by a policy choosing wider (ThinkingViT's round 2) or higher resolution. Pre-registered rule: go ahead only if the policy beats the best fixed order by a confidence interval excluding zero. Result: **+0.02 points, 95% CI [−0.34, 0.31] — NO-GO.** Of the 25% most uncertain images, 84.7% were fixed by either move, only 7.4% needed width and 4.2% resolution specifically, and predicting which was needed reached AUROC 0.54–0.60. The best fixed order went deeper first, which pointed at the missing piece: ThinkingViT cannot stop early in depth.

## 7. Clean data, the agreement rule and depth exits

About 96% of the official Imagenette/Imagewoof validation images are ImageNet training images (Imagewoof accuracy 97.8% on those vs 93.6% on clean ones), so only clean images were kept and Flowers-102, CIFAR-100 and DTD were added. ThinkingViT was fine-tuned end to end on Flowers-102, DTD and (later) a 10,000-image CIFAR-100 subset.

Round 2 does not only fix images: on Flowers-102 it also breaks many that round 1 had right. A no-training agreement rule, s = H₉ + H₁₂ + 1[exits 9 and 12 disagree], predicted which images round 2 fixes better than entropy on frozen models, but the advantage vanished after fine-tuning; it was kept as a pre-registered secondary claim.

Letting images stop at block 9 gave the large and robust savings: 38–47% of energy on calibration data while matching always-round-2 accuracy. The method was frozen, the analysis plan was written and dated (`outputs/results/lattice/PREREG_HOLDOUT.md`, 22 Nov), and a calibration-only dry run fixed the expected behaviour.

## 8. Holdout read

The holdout was read once on 8 December 2026 on a separate Windows laptop, using `run_holdout.bat` (dry-run check, holdout read, CIFAR-100 fine-tune, merge, push). Results and their discussion are in the README, `outputs/results/lattice/holdout/` and `figures/9_holdout/`.

## What did not work (summary)

| Idea | Why it failed |
|---|---|
| Confidence-guided token merging | Only 0–4 points more saving |
| Reusing exit outputs in the final answer | Helped the frozen model only; nothing after fine-tuning |
| Joint training of backbone and exits | Final head fell to 96.08%; no net gain |
| Learned exit gate / learned router | No better than entropy |
| Per-image axis choice (Phase 0) | +0.02 points; which axis is needed is unpredictable |
| Agreement rule as the main policy | Better AUROC on frozen models only; won 9 and lost 16 of 48 energy tests |
| Risk-controlled thresholds as the default | Guarantee holds but costs energy on DTD and fine-tuned CIFAR-100 at these sample sizes |

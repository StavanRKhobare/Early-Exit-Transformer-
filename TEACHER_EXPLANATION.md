# Green ViT: the full explanation for my teacher

*Updated 22 November 2026. Covers every experiment from the first Kaggle runs (October) to the ThinkingViT depth-exit work (22 November).*

This file is meant to be read in order. Sections 1 and 2 are what you say. Sections 3 to 6 are what you need to understand to defend it. Section 7 is the novelty argument, section 8 is the honest list of failures, and section 11 is the question bank.

> **Status in one line.** The current method is **ThinkingViT + depth exits**: a 2026 state-of-the-art adaptive Vision Transformer, plus early exits inside its first round, measured with real energy tables. On the calibration data it reaches ThinkingViT's best accuracy with **19–55% less energy** depending on the dataset (about **39–47% on fine-tuned Flowers-102**). **The final pre-registered test on the untouched holdout split has not been run yet.** Every Phase 1 number below is from the calibration split, so call them "calibration results", not "final results".

## Contents

1. [How to pitch it](#1-how-to-pitch-it)
2. [Scripts you can say out loud](#2-scripts-you-can-say-out-loud)
3. [Background, explained at the low level](#3-background-explained-at-the-low-level)
4. [Every experiment, in order](#4-every-experiment-in-order)
5. [The current method, step by step](#5-the-current-method-step-by-step)
6. [Main results and how much better we are](#6-main-results-and-how-much-better-we-are)
7. [Novelty: what we did differently](#7-novelty-what-we-did-differently)
8. [What failed, and why that is useful](#8-what-failed-and-why-that-is-useful)
9. [What we can and cannot claim](#9-what-we-can-and-cannot-claim)
10. [Papers: what we referred to and what we compared with](#10-papers-what-we-referred-to-and-what-we-compared-with)
11. [Questions the teacher may ask](#11-questions-the-teacher-may-ask)
12. [Proof: graphs, logs and files](#12-proof-graphs-logs-and-files)
13. [Glossary](#13-glossary)

---

## 1. How to pitch it

### The story arc (use this order)

1. **The problem.** A Vision Transformer (ViT) spends the same energy on every image, easy or hard. That wastes energy, and "green AI" papers usually measure savings in MACs (operation counts), not in joules.
2. **What we learned first (CIFAR-10, October–November).** We measured real energy and found that MACs mislead (35% saving in MACs was 13% in joules at batch 1), and that batch size decides which tricks pay off. Our first method (shared-schedule backbone + early exits + certified selection) saved about **35% measured energy at −0.24 accuracy points**. It worked, but its parts were already published.
3. **Moving to the 2026 state of the art.** We took **ThinkingViT (CVPR 2026)**, a nested ViT that runs a cheap 3-head pass and only runs a 6-head second pass if unsure. It decides how *wide* to compute per image, but every image always goes through all 12 blocks in round 1.
4. **The gap.** ThinkingViT never lets an easy image stop *early in depth*. Our measured tables show block 9 of round 1 costs 0.34 of a full pass, against 0.45 for block 12 and 1.44 for both rounds (GPU, batch 1).
5. **Our method.** We add depth exits inside round 1 (stop at block 9, stop at block 12, or think again in round 2), choose which exit gives the answer, and set the thresholds either for a target accuracy or under a statistical risk guarantee. Costs come from measured GPU and CPU energy tables at batch 1 and 32.
6. **The result.** At ThinkingViT's best accuracy, on calibration data: fine-tuned Flowers-102 uses **39% less GPU energy at batch 1, 47% at batch 32 and 42–43% on CPU**. Frozen Flowers-102 uses 46–55% less, and CIFAR-100 19–20% less. At a 50% energy budget we are 1–4 points more accurate, and ThinkingViT cannot run below about 45% at all.
7. **Rigour.** We pre-registered the holdout test before touching it. We report four negative results that rule out tempting ideas: per-image choice of compute axis, the agreement signal after fine-tuning, the learned router, and token merging at batch 1. We also found that the official Imagenette and Imagewoof validation sets are about 96% ImageNet *training* images.

### What to emphasise

- **Measured energy, not MACs**, on both GPU and CPU, at batch 1 and batch 32. Almost no adaptive-ViT paper does this.
- **We beat the newest method on its own weights.** It is the same ThinkingViT checkpoint, with the only change being our depth exits and policy.
- **Pre-registration and honest negatives.** We wrote the test plan before the final read, and we report what didn't work.

### What NOT to lead with

- Don't say "nobody has ever used early exits". Early exits are old (BranchyNet 2016, LGViT 2023). Our claim is the **combination on a nested ViT, evaluated in measured energy**.
- Don't quote the CIFAR-10 resolution-cascade 45–60% as a headline. Those savings are **predicted**, from a float16 cost table we later found unreliable, and ProgResViT (2026) published a similar idea.
- Don't present calibration numbers as final.

---

## 2. Scripts you can say out loud

### 30 seconds

> "Vision Transformers spend the same energy on every image. ThinkingViT, a CVPR 2026 model, saves compute by running a cheap narrow pass first and a wide pass only when unsure, but every image still goes through all 12 layers. We add early exits inside that first pass, so easy images stop at layer 9. We measured the real energy of every stage on GPU and CPU. On the same ThinkingViT weights, we reach its best accuracy with about 40% less energy on Flowers-102 after fine-tuning, and between 19% and 55% less across datasets on calibration data. The final test on a held-out split is pre-registered and is the next step."

### 2 minutes

**Problem.** "Adaptive inference means spending less compute on easy images. Most papers count MACs, but we measured that MACs can overstate real savings by nearly 3×. At batch 1, a 35% MAC saving was only 13% in joules."

**What we did first.** "On CIFAR-10 with ViT-Tiny we built a method with three parts: one backbone trained across six token-merging schedules, patch-average early exits, and design selection with an exact statistical bound. It saved about 35% measured energy at 0.24 points of accuracy loss, on three backbone seeds. But each part already existed, so we looked for a real gap in 2026 work."

**The gap.** "ThinkingViT, from CVPR 2026, is a nested ViT. Round 1 uses 3 attention heads; if the answer is uncertain, round 2 uses all 6 heads and recycles round-1 tokens. But round 1 always runs all 12 blocks. Our measured energy table shows stopping at block 9 costs 0.34 of a full pass, against 0.45 at block 12."

**Our method.** "We add exit probes at blocks 6, 9 and 12 of round 1. An image stops at block 9 if it is confident, otherwise at block 12, otherwise it goes to round 2. We choose thresholds on calibration data to match ThinkingViT's best accuracy at the least measured energy, and we also have a version with a risk guarantee from Learn-then-Test."

**Result.** "On fine-tuned Flowers-102 we match ThinkingViT's always-think accuracy with 39% less GPU energy at batch 1, 47% at batch 32, and 42% less CPU energy. Across frozen datasets it is 19–55% less. At a 50% budget we are 1–4 points more accurate."

**Honesty.** "These are calibration-split numbers. The holdout split is untouched and the test plan is written. We also tried per-image choice between depth, width and resolution, and it did not beat a fixed order. The cause of uncertainty was not predictable. That negative result is part of the paper."

---

## 3. Background, explained at the low level

### 3.1 What a Vision Transformer actually computes

Take ViT-Tiny (DeiT-Tiny) at 224×224:

1. **Patch embedding.** The image is cut into 16×16 patches: 224/16 = 14, so 14×14 = **196 patches**. Each patch is 16·16·3 = 768 numbers, multiplied by a 768×192 matrix to give a 192-dimensional vector (a "token"). That is 196·768·192 ≈ 29 M multiply-adds (MACs).
2. **CLS token and positions.** A learned "class" token is added at the front (197 tokens). A learned position vector is added to each token, so the model knows where each patch came from.
3. **12 transformer blocks.** Each block does:
   - LayerNorm, then **multi-head self-attention**. Each token makes a query Q, key K and value V (three 192×192 matrices: 3·197·192² ≈ 21.8 M MACs). The attention weights are softmax(QKᵀ/√d) (197²·192 ≈ 7.5 M MACs), applied to V (another 7.5 M), then an output projection (≈ 7.3 M). ViT-Tiny has 3 heads of 64 dimensions each.
   - A residual add, then LayerNorm and an **MLP** 192 → 768 → 192 with GELU (2·197·192·768 ≈ 58 M MACs), and another residual add.
   - About **102 M MACs per block**, so roughly 1.23 G for 12 blocks, plus the embedding: **≈ 1.26 GMACs per image**.
4. **Head.** The final CLS token goes through LayerNorm and a linear layer to class scores (logits). Softmax turns logits into probabilities.

Two facts matter for energy:
- **Attention grows with tokens squared** (197²), and the MLP grows linearly with tokens. Fewer tokens (merging, lower resolution) cut both.
- **Depth is linear.** Stopping after 9 of 12 blocks skips a quarter of the block compute.

ViT-Small (6 heads, 384 dimensions) is about 4.6 GMACs, so roughly 3.6× ViT-Tiny.

### 3.2 Early exits, entropy and calibration

- **Exit head (probe).** A small classifier attached after block *k*. In Phase 1 it is LayerNorm + Linear on the block-*k* features. In the CIFAR-10 work it was an MLP on the **average of the 196 patch tokens** ("patch-average"), which is much more accurate early on than using only the CLS token (block 4: 80% vs 69%).
- **Normalised entropy.** H = −Σ pᵢ log pᵢ / log K, where K is the number of classes, so H is between 0 (one class has all the probability: confident) and 1 (uniform: clueless). **Rule: stop at the exit if H ≤ threshold.**
- **Temperature scaling** (Guo et al., 2017). Raw networks are over-confident. We divide the logits by a single number T, fitted on held-out data to minimise negative log-likelihood. This makes "probability 0.9" mean "right about 90% of the time", so entropy thresholds behave the same on new data.
- **AUROC.** Used to judge a confidence signal. It is the chance that a randomly picked "should stop" image scores more confident than a randomly picked "should continue" image. 0.5 is chance and 1.0 is perfect.

### 3.3 Token merging (CIFAR-10 stage only)

ToMe (Bolya et al., ICLR 2023): split the tokens into two alternating sets A and B, compute the cosine similarity of their attention keys, match each A token to its most similar B token, and merge (average) the *r* most similar pairs. `6r50` means "after block 6, merge 50% of the patch tokens", so 197 → about 100 tokens for blocks 7–12. Merging has its own cost (similarity matrix + sort), which is why it can lose energy at batch 1.

### 3.4 ThinkingViT (the model we build on)

ThinkingViT (Hojjat et al., CVPR 2026) is a **Matryoshka (nested) ViT**. One set of ViT-Small weights (6 heads, 384 channels) contains a ViT-Tiny inside it: the first 3 heads and the first 192 channels of every matrix. We convert it exactly (our `nested_slice` function in `scripts/lattice/common.py` slices Q, K, V, the MLP and the head). The check matches the original code to about 1e-5 in the logits, with 100% top-1 agreement.

How it runs one image:
1. **Round 1 (w3):** run the 3-head, 192-channel model through all 12 blocks. If the entropy at block 12 is below a threshold, answer.
2. **Round 2 (w6r):** otherwise run the full 6-head model, but **recycle** the round-1 tokens. Its input is `embed6(x) + α · proj(round-1 final tokens)`, where `proj` is a learned 192→384 linear layer and α a learned scale. Then answer with round 2.

What it does not do: it has **no exit inside a round** (round 1 always runs 12 blocks), and the decision only ever adds width.

### 3.5 How we measure energy

- **GPU:** NVIDIA NVML exposes a cumulative energy counter in millijoules. We read it before and after a timed loop, then divide the difference by the number of images. This counts only the GPU board.
- **CPU:** Intel RAPL exposes the CPU package energy counter at `/sys/class/powercap/intel-rapl:0/energy_uj`. After a reboot it becomes root-only, which is why we sometimes asked you to run `sudo chmod a+r` on it.
- **GPU+host:** the GPU counter plus the CPU package counter during the GPU run. The CPU feeding the GPU also uses energy.
- **Protocol:** we wait for the GPU to cool to 70 °C (CPU 60 °C) before each measurement, use fp32 only, close other apps, and repeat. We record temperature, clock speed and the thermal-slowdown flags.
- **Cost tables:** for Phase 0/1 we measure each **stage** (embedding, blocks 1–9, blocks 10–12, recycling, round 2, heads) at batch sizes 1–32. An image's energy is the sum of the stages it actually runs. We checked additivity: summed stages are within 0.93–1.05 of a measured full pass.
- **Units:** "1.0" means one full 6-head, 224 px pass in the same cost model. Measured stage costs at batch 1: round 1 to block 9 = **0.34**, round 1 to block 12 = **0.45**, both rounds = **1.44** (GPU); 0.26 / 0.35 / 1.33 on CPU.

### 3.6 Why batch size matters so much

On a GPU, every layer is a "kernel launch" with a fixed overhead. At **batch 1** the GPU is mostly idle waiting for launches, so a small model is not proportionally cheaper. Measured: the 3-head pass costs about **45%** of the 6-head pass in energy, while its MACs are only **27%**. At **batch 32** the GPU is busy and energy tracks MACs more closely.

For adaptive models there is a second effect: if 32 images enter round 1 and only 3 need round 2, round 2 runs as a sub-batch of 3, which is less efficient per image. We model this as **grouped batch 32**: each stage runs on the sub-batch that reached it and is costed at that sub-batch size, averaged over 20 random batchings.

### 3.7 The statistics we use (all simple once explained)

| Tool | What it does | Where we use it |
|---|---|---|
| **Clopper-Pearson interval** | Exact confidence interval for a proportion (e.g. "x of n images wrong"), from Beta quantiles, with no normal approximation | CIFAR-10 certified selection |
| **Discordant-pair bound** | Accuracy loss = P(baseline right, design wrong) − P(baseline wrong, design right). We bound both parts with Clopper-Pearson and combine them with a union bound | CIFAR-10 certified selection |
| **Fixed-sequence testing (FST)** | Test candidates in an order fixed in advance, each at the full level δ, and stop at the first failure. The order removes the need to split δ (Bonferroni) | Both stages |
| **Pareto Testing** (ICLR 2023) | Build the order on one data split (a Pareto front from expensive to cheap), then run FST on another split | CIFAR-10 |
| **Learn-then-Test (LTT)** | Treat each threshold as a hypothesis "risk > ε", reject with binomial p-values. Guarantees P(true risk > ε) ≤ δ | Phase 1 risk-controlled version |
| **Paired bootstrap** | Resample images with replacement 2,000 times and recompute "ours minus baseline" each time; the 2.5th and 97.5th percentiles give the 95% CI. Paired means both methods use the same resampled images | All Phase 1 comparisons |
| **Holm correction** | Sort the p-values and compare the i-th smallest to α/(m−i+1). It controls false positives when running many tests (170 primary tests here) | Holdout plan |
| **Cross-fitting** | Split the data in two halves. Choose thresholds on half A and score on half B, then swap. Every image gets an "out-of-sample" outcome | Phase 1 calibration results |

---

## 4. Every experiment, in order

### Overview

| # | When | Experiment | Model / data | Outcome |
|---|---|---|---|---|
| 0 | Oct 17–21 | First Kaggle pilots (v1, v2) | Frozen ViT-Tiny, CIFAR-10 | **Invalid** (normalisation bug); thrown away |
| 1 | Nov 1 | Frozen exit + merge study: 5,408 designs, real energy | Frozen ViT-Tiny, CIFAR-10 | MACs mislead; batch size decides; −0.86 pts |
| 2 | Nov 2–4 | Seven new-idea screens | Frozen and fine-tuned ViT-Tiny | 2 kept (fine-tuning, patch-average exits), 5 rejected |
| 3 | Nov 4–5 | Shared multi-schedule backbone + certified selection + real energy | Fine-tuned ViT-Tiny, CIFAR-10 | **~35% measured saved at −0.24 pts** |
| 4 | Nov 6–7 | Night 2: 3 seeds, dedicated model, measured ablation | Same | Robust over seeds; shared = dedicated |
| 5 | Nov 14 | Night 3: resolution and elastic backbone + cascade | ViT-Tiny, CIFAR-10 | Static low-res beats old method; cascade 45–60% predicted |
| 6 | Nov 21 | Audit + literature map | — | Resolution cascade is published (ProgResViT); pivot to ThinkingViT |
| 7 | Nov 21 | Phase 0: per-image axis choice (depth / width / resolution) | Frozen ThinkingViT, Imagenette/Imagewoof | **NO-GO** (pre-registered); a fixed order wins |
| 8 | Nov 21–22 | Contamination check + clean splits + 4 new datasets | ThinkingViT | Imagewoof/Imagenette val ≈ 96% ImageNet train images |
| 9 | Nov 22 | "Rethink" router and agreement rule | Frozen ThinkingViT, 5 datasets | Gain on frozen; mostly multi-exit confidence |
| 10 | Nov 22 | Depth exits + exit-9 stop + risk control | Frozen ThinkingViT | Large energy cuts vs native ThinkingViT |
| 11 | Nov 22 | End-to-end fine-tuning + clean GPU/CPU cost tables + training energy | Fine-tuned ThinkingViT, Flowers, DTD | **Depth exits survive fine-tuning (−38 to −47%)**; agreement rule does not |
| 12 | Nov 22 | Pre-registration of the single holdout read | — | Written; **holdout not yet read** |

### 4.1 Stage 0 — the base paper and the first runs

The teacher required a Q1 base paper. We chose **NACHOS** (Gambella et al., IEEE TNNLS 2025), which searches early-exit CNNs under a MAC budget. Its limitations, which became our starting point:
- it is "hardware-constrained" in **MACs only**, with no measured energy;
- it targets CNNs only, not transformers;
- calibration is left as future work;
- it has no batching analysis;
- each search costs about 2 A40 GPU-days.

The first Kaggle runs (v1 on 17 October, v2 on 21 October) were invalid because of an image-normalisation bug. They are archived in `archive/` and never used.

### 4.2 Stage 1 — the frozen study (1 November)

**What:** a frozen ImageNet ViT-Tiny with trained exit heads after blocks 2–10, token merging (ToMe-style) at 0/25/50%, and a sweep of entropy thresholds: **5,408 designs**. Every design was scored on accuracy, MACs, token-layers and predicted energy. The best ones were then **measured for real** on GPU (float16 and float32) and CPU at batch 1 and 32+.

**Why no search algorithm:** with a frozen backbone, all 5,408 designs can be checked directly from cached features, so NSGA-II wasn't needed.

| Finding | Evidence |
|---|---|
| Batch size decides whether merging pays | Batch 32+: merging raised savings from 25–27% to 35–37%. Batch 1: only +0.3–2.5 points |
| Merging alone can *cost* energy | Cooled fp32 GPU, batch 1: one merge used 9.1% **more** energy than B0, while MACs claimed a 25.7% saving |
| Where a merge happens matters | A 50% merge costs 6.70 points after block 2, but only 0.13 after block 10 |
| **MACs mislead** | Batch 1 float16: MACs claimed 35.3%, measured 13.0% |
| Number format matters on this GPU | float16 autocast was about 3.4× *slower* than float32 on the GTX 1650 |

Weak point: accuracy fell 0.86 points from a low baseline (92.03%). Figures: `figures/0_frozen_study/`.

### 4.3 Stage 2 — screening new ideas (2–4 November)

| Idea | Result | Decision |
|---|---|---|
| Confidence-guided merging | +0–4 points of savings | Rejected |
| Reusing exit outputs in the final answer | Helped frozen; nothing after fine-tuning | Dropped |
| **Fine-tuning with merging on** | B0 92.03% → 96.70%; merging gap 0.88 → 0.28 pts | **Kept** |
| Exit-head-guided token choice | Best +0.21 pts, CI includes 0 | Rejected |
| **Patch-average exit heads** | Block 4: 69% → 80%; block 6: 80% → 87.5% | **Kept** |
| Joint training of backbone + exits | Final head fell to 96.08%; no net gain | Rejected |
| Learned exit gate | AUROC 0.835 vs entropy 0.834 | Rejected |

We also found that **choosing thresholds on validation data without a guarantee breaks the accuracy limit 51–93% of the time** in random splits. That is why statistical selection became part of the method.

### 4.4 Stage 3 — shared backbone + certified selection (4–5 November)

**Method.**
1. **Shared training:** at each training step the model randomly uses one of six merge schedules (`none, 8r50, 6r50, 6r50_8r25, 4r25_8r25, 4r50`). One backbone serves all six.
2. **Patch-average exit heads**, trained afterwards with an entropy threshold each.
3. **Certified selection:** build a Pareto path of designs on 10,000 unused images, then test it in order on 15,000 more with the exact discordant-pair Clopper-Pearson bound at δ = 0.1 (90% confidence).
4. **Real energy:** 144 measurements, 6 paired repeats per design and setting, random order.

| Design (0.5-pt limit) | Test change | GPU b32 | CPU b32 | GPU b1 | CPU b1 |
|---|---|---|---|---|---|
| `6r50 g8@0.05 L10@0.12` | −0.24 | **36.2 ± 0.9%** | **34.8 ± 2.7%** | 29.9 ± 1.9% | 26.9 ± 1.1% |
| `6r50 g6@0.03 L8@0.05` | −0.24 | 35.6 ± 1.7% | 34.7 ± 3.6% | 31.3 ± 1.5% | 27.4 ± 0.6% |

(B0 = fine-tuned ViT-Tiny, 96.70% test. Energy per image, GPU b32: 0.123 J for B0 vs 0.078 J for the design.)

**Why the guarantee mattered** (GPU b32, 0.5-pt limit, predicted):

| Selection rule | Saved | Test change | Within limit? |
|---|---|---|---|
| Naive (no guarantee) | 40.5% | −0.62 | **No** |
| Approximate (z margin) | 36.2% | −0.32 | Yes |
| **Pareto test, exact bound (ours)** | **34.0%** | **−0.24** | Yes |
| Bonferroni exact | 18.4% | −0.11 | Yes |

Over 50 resplits, naive broke the limit in 42% of splits and the exact rule in 0%, but the exact rule's mean saving was 24.4% (SD 7.9). So quote **24–34%** for predicted savings under the guarantee.

Figures: `figures/1_training/`, `2_exit_heads/`, `3_energy_measured/`, `4_selection/`.

### 4.5 Stage 4 — Night 2 robustness (6–7 November)

| Check | Result |
|---|---|
| 3 backbone seeds | 33.8% predicted at GPU b32, −0.10 pts on average, **9 of 9 within the limit** |
| Dedicated `6r50` vs shared | 96.75% vs 96.82% validation; selection 34.8% vs 34.2%. **Equal, not better** |
| Measured ablation, GPU b32 | Merge only **25.0%**, exits only **28.2%**, both **34.7%** |
| Measured ablation, GPU b1 | Merge only −6.5% (costs energy), exits only 13.4%, both 5.7–8.4%. Thermal throttling made b1 unreliable |

Figures: `figures/5_robustness/`, `figures/3_energy_measured/ablation_merge_vs_exits.png`.

### 4.6 Stage 5 — Night 3: resolution (14 November)

**The insight.** CIFAR-10 images are 32×32 pixels, upsampled to 224×224, so each 16×16 patch covers only about 2×2 real pixels and most of the 196 tokens repeat their neighbours. Token merging was recovering this redundancy indirectly.

| B0 with no retraining, at | Tokens | Validation |
|---|---|---|
| 224 | 196 | 96.98% |
| 160 | 100 | 95.98% |
| 128 | 64 | 92.88% |
| 96 | 36 | 59.68% |

A model fine-tuned at 160 px (`r160`) reached 96.65% with about 49% of the MACs, which **beats the whole merge + exit method** on its own. A reviewer would ask for it, so the method had to change.

**Elastic backbone.** One ViT-Tiny is trained at 224 px plus one random lower resolution per step, with in-place distillation from the 224 output (the BigNAS "sandwich rule"). One set of weights matched three dedicated models: 128 px 95.80 vs 95.67, 160 px 96.65 vs 96.65, 224 px 96.90 vs 96.97.

**Resolution cascade.** Run 128 px first; if unsure, run 224 px and average the two passes.

| Setting | Limit | Cascade saved | Test change | B0 + exits, same rule |
|---|---|---|---|---|
| GPU b32 | 0.25 | 44.6% | −0.15 | 20.6%, −0.11 |
| GPU b32 | 0.5 | 48.5% | −0.39 | 24.5%, −0.20 |
| CPU b32 | 0.5 | 60.3% | −0.36 | 25.6%, −0.20 |
| CPU b1 | 0.5 | 38.0% | −0.39 | 29.3%, −0.41 |

29 of 30 selections stayed within their limit on test. **All of these savings are predicted, not measured**, and the GPU table used float16. We also found and fixed a bug: an in-place `div_` normalised images twice, so the first four elastic runs were trained on near-blank low-resolution images. They are archived as invalid.

Figures: `figures/6_resolution_cascade/`.

### 4.7 Stage 6 — the audit and literature map (21 November)

- **ProgResViT** (arXiv 2609.03216, Sep 2026) already does an elastic-resolution cascade with a shared DeiT-S, entropy routing and token reuse. RAViT and DVT are close too. So the resolution cascade was **not novel**.
- The GPU predictions used a float16 table that was badly off. It predicted B0 at 218 mJ/image at batch 32, against 123 mJ measured.
- The full 2026 map (`RESEARCH_PLAN_2026.md`): every single axis (width, resolution, depth, patch size, precision) already has a 2026 paper, and two-axis versions exist. What we could not find was **per-image, sequential choice of *which* axis to add next**. That became Phase 0.

### 4.8 Stage 7 — Phase 0: per-image axis choice (21 November) — NO-GO

**Idea.** After a cheap pass, a small policy reads the uncertainty signals and chooses the next move:
- **D** (go deeper);
- **W** (go wider, via ThinkingViT recycling);
- **R** (a new pass at higher resolution);
- **RW** (both).

Every move reuses the work already done.

**Setup.**
- 27 "nodes": 3 resolutions × 3 pass types × 3 exits.
- Frozen ThinkingViT on Imagenette/Imagewoof.
- Measured fp32 GPU costs: 204 measurements at 75 °C.
- Compared against all 24 fixed orders, ThinkingViT's path, and a ProgResViT-like path.
- **Pre-registered rule:** GO only if the policy beats the best fixed path (chosen on cal), with a CI excluding 0 at batch 1.

| Comparison (Imagewoof) | Policy minus best fixed path | 95% CI |
|---|---|---|
| Pre-registered, batch 1 | +0.02 pts | [−0.34, 0.31] → **NO-GO** |
| Corrected per-budget comparison, batch 1 | −0.48 pts | — |
| Corrected per-budget comparison, batch 32 | −0.24 pts | — |

**Why it failed** (the most useful part). Among the 25% most uncertain images:
- **84.7% are fixed by *either* width or resolution**;
- only 7.4% need width specifically, and 4.2% resolution specifically.

Telling those apart from the cheap pass reaches an AUROC of only **0.54–0.60**, close to chance. So a fixed order that tries the cheapest effective move first is as good as a diagnosis, and it never pays for wrong guesses.

**Side finding:** the fixed order *deeper → 224 px → wider* (`D+R2+W+R+RW`) beat ThinkingViT's own path by about 1 point at 35–45% energy. This pointed us to **depth** as the cheap, missing move. Caveat: Phase 0 used Imagewoof/Imagenette val, which we then found to be contaminated (next stage).

Figures: `figures/7_thinkingvit_phase0/`.

### 4.9 Stage 8 — contamination check and new datasets (21–22 November)

We checked where the Imagenette/Imagewoof validation images come from. **About 96% of each official validation set are ImageNet *training* images.** ThinkingViT was trained on ImageNet, so it had already seen them. Only about 500 images per dataset are genuine ImageNet-validation images. The accuracy gap is large: the 6-head round 2 scores **93.6% on clean** images against **97.8% on contaminated** ones.

So we built clean splits (`splits2`) and added datasets the backbone never saw:

| Dataset | Classes | Calibration | Holdout (untouched) | Notes |
|---|---|---|---|---|
| Flowers-102 | 102 | 3,050 | 3,099 | Fine-grained, natural images |
| CIFAR-100 | 100 | 5,000 | 5,000 | Low-resolution source (32 px) |
| DTD (split 1) | 47 | 940 | 940 | Textures, very different from ImageNet |
| Imagewoof (clean only) | 10 | 250 | 250 | Small; for transfer to ImageNet-like data |
| ImageNet-V2 | 1,000 | 5,000 | — | Uses the native ImageNet head only |

### 4.10 Stage 9 — the "rethink" router and the agreement rule (22 November, frozen)

**Question:** can we predict which images round 2 will actually *fix*? Round 2 doesn't only fix images: on Flowers it fixes 201 images but **breaks** 113 that round 1 had right (`figures/8_thinkingvit_depth_exits/round2_fixes_and_breaks.png`).

**Candidates:**
- a learned router (logistic regression / MLP) trained on "round 2 right and round 1 wrong", in the style of Selective Query (Kag et al., ICLR 2023);
- a **no-training agreement rule**: s = H9 + H12 + 1[exit 9 and exit 12 disagree].

| Dataset | AUROC entropy (ThinkingViT) | AUROC rule | Gain [95% CI] |
|---|---|---|---|
| Flowers-102 | 0.890 | 0.940 | **+0.050** [0.040, 0.061] |
| CIFAR-100 | 0.794 | 0.833 | **+0.039** [0.029, 0.048] |
| DTD | 0.773 | 0.838 | **+0.065** [0.038, 0.096] |
| Imagewoof (n = 250) | 0.925 | 0.921 | −0.005 (n.s.) |
| ImageNet-V2 | 0.734 | 0.722 | −0.012 (exit 9 is useless there) |

**Round-2 calls needed to reach always-round-2 accuracy (Flowers):**

| Gate | Calls needed |
|---|---|
| Entropy | 20% of images |
| Router | 4.5% (−77%) |
| No-training rule | 7.5% (−62%) |
| Oracle | 2.9% (−86%) |

**What this really is:** most of the gain comes from **using two exits' confidence instead of one**, which is the known "post-hoc deferral" idea (Jitkrittum et al. 2023), not from a learned router. The disagreement bit behaves like PABEE (Zhou et al. 2020). A PABEE-style cascade with *no thresholds at all* tied our tuned rule on accuracy. Figure: `agreement_rule_auroc.png`.

### 4.11 Stage 10 — depth exits with an exit-9 stop (22 November, frozen)

Instead of only deciding "round 2 or not", we let images **stop at block 9 of round 1**:
- if s9 ≤ a, stop at block 9;
- else run to block 12, and stop if s12 ≤ b;
- else run round 2.

For images that stop at block 12, an **answer-exit rule** picks whether exit 9 or exit 12 gives the answer. It is chosen once on calibration data, by accuracy.

Why the answer-exit rule matters: on frozen Flowers, **exit 9 is more accurate than exit 12** (91.1% vs 87.4%). The last blocks are specialised for ImageNet and transfer worse, which is the "overthinking" effect (Kaya et al., ICML 2019).

We also built a **risk-controlled** version with Learn-then-Test:
- the loss is "our policy is wrong where always-round-2 is right";
- the guarantee is P(loss rate > ε) ≤ δ = 0.1, for ε = 1% and 2%.

### 4.12 Stage 11 — fine-tuning, clean cost tables, training energy (22 November)

**The worry:** maybe exit 9 only wins because the frozen model transfers badly, and fine-tuning removes the advantage.

**Fine-tuning:**
- end-to-end ThinkingViT with its own two-round loss, 0.5·CE(round 1) + 0.5·CE(round 2);
- AdamW, learning rate 1e-4 (head 1e-3), 10 epochs, batch 32, label smoothing 0.1;
- a **thermal gate**: pause above 90 °C until 75 °C (the GPU throttles to 300 MHz at 95 °C).

| Dataset | Time (incl. cool-down) | Round 1 / round 2 (cal) | Exit 9 probe |
|---|---|---|---|
| Flowers-102 | 27.7 min (11.7 cooling) | 95.9 / 97.0% | 95.6% (now *below* exit 12, 95.8%) |
| DTD | 68.6 min (14.2 cooling, heavy throttling) | 75.5 / 76.1% | 66.7% (only 470 images to fit) |

**Clean cost tables:** 72 GPU and 72 CPU measurements, every GPU start at 70–71 °C with no throttling, matching the Phase 0 table within 0–4%.

**Training energy** (Flowers): one epoch drew 47.3 W on the GPU plus 21.7 W on the CPU. The full run used about **52–72 kJ (14–20 Wh)**.

**The key result:**
- **Depth exits still save 38–47% after fine-tuning.** The overthinking effect disappeared (exit 9 < exit 12), so the saving comes from depth itself.
- **The agreement rule's advantage disappeared** (AUROC +0.005, CI includes 0).

Figures: `finetune_curves.png`, `measured_stage_costs.png`.

### 4.13 Stage 12 — pre-registration (22 November)

Before touching the holdout, we wrote `outputs/results/lattice/PREREG_HOLDOUT.md`. It fixes:
- the **primary** claim: depth exits vs native ThinkingViT, at matched measured energy;
- the **secondary** claims: the agreement rule, router and PABEE ablations;
- the budgets (0.40/0.50/0.60), ε and δ, the cost tables, the data halves and the score definitions;
- Holm correction over 170 primary tests.

The script `scripts/lattice/holdout.py` has passed a dry run on calibration halves. **The single holdout read is the next step.**

---

## 5. The current method, step by step

### 5.1 What happens to one image

```
Input image (224×224) → patch embedding (3-head, 192-channel slice)

ROUND 1 (narrow, ThinkingViT's first stage)
  blocks 1–6  → exit probe 6  → H6, top class a6
  blocks 7–9  → exit probe 9  → H9, top class a9
      if score9 ≤ a:  STOP, answer with exit 9            (cost 0.34 of a full pass, GPU b1)
  blocks 10–12 → exit probe/head 12 → H12, top class a12
      if score12 ≤ b: STOP, answer with exit 9 or 12      (cost 0.45)
                       (whichever the answer-exit rule picked on calibration data)
ROUND 2 (wide, ThinkingViT's second stage)
  input = embed6(image) + α · proj(round-1 final tokens)  (token recycling)
  blocks 1–12 with all 6 heads → answer with round 2      (cost 1.44 in total)
```

- **Entropy version (primary):** score9 = H9 and score12 = H12.
- **Agreement version (secondary):** score9 = H6 + H9 + 1[a6≠a9] and score12 = H9 + H12 + 1[a9≠a12].
- **Native ThinkingViT** is the same diagram without the block-9 stop and without exits 6 and 9.

### 5.2 How the thresholds are chosen

Two ways, both fitted only on calibration data:

1. **Target mode:** find the (a, b) with the **lowest energy** whose accuracy reaches "always run round 2" accuracy. This is the main comparison.
2. **Budget mode:** find the (a, b) with the **highest accuracy** whose energy stays under a budget (40%, 50% or 60% of a full pass).
3. **Risk-controlled mode:** LTT with fixed-sequence testing over a grid of b, then a. Each candidate's lost-fix rate is tested with a binomial p-value at δ = 0.1, and ε is split across the two stages with a union bound.

Energy is computed separately for each cost model (GPU, GPU+host, CPU) and batch size, because the cheapest thresholds differ between them.

### 5.3 What is trained and what is not

| Part | Frozen setting | Fine-tuned setting |
|---|---|---|
| Backbone | ThinkingViT ImageNet checkpoint, unchanged | Fine-tuned end-to-end (10 epochs) |
| Exit probes 6, 9 | LayerNorm + Linear on probe_train | LayerNorm + Linear, fitted on calibration only (5-fold out-of-fold for choices) |
| Exit 12 and round 2 heads | Probes on probe_train | The model's own heads |
| Temperature | Fitted on calibration | Fitted on calibration |
| Policy | 2 thresholds + 1 answer-exit choice | Same |

The policy has **no learned weights**: two numbers and one choice. That is why it transfers so easily and is cheap to certify.

---

## 6. Main results and how much better we are

### 6.1 The headline: energy to match ThinkingViT's best accuracy

These are calibration-split results. Thresholds are chosen on one half and scored on the other (the holdout dry run), with energy from the **clean measured** fp32 tables. "Saved" is relative to native ThinkingViT at its own matched-accuracy operating point.

| Dataset | Setting | Accuracy (ours vs native) | GPU b1 | GPU b32 | GPU+host b1 | CPU b1 | CPU b32 |
|---|---|---|---|---|---|---|---|
| **Flowers-102** | **Fine-tuned** | 96.8 vs 96.9 (n.s.) | **−38.6%** | **−46.6%** | −38.1% | **−42.1%** | −43.5% |
| Flowers-102 | Frozen | **91.1 vs 90.0** | −45.9% | −54.9% | −45.4% | −50.1% | −51.2% |
| CIFAR-100 | Frozen | 79.8 vs 79.4 | −19.2% | −19.5% | −19.1% | −20.0% | −19.0% |
| DTD | Frozen | 69.4 vs 71.7 ⚠ | −56.0% | −65.0% | −55.5% | −60.9% | −61.2% |
| Imagewoof (clean) | Frozen | 90.4 vs 93.6 ⚠ | −32.5% | −35.5% | −32.2% | −34.6% | −34.1% |

⚠ On DTD (470 scoring images) and Imagewoof (125), our method **missed the accuracy target** on the scoring half, so their savings are **not like-for-like** and should not be quoted. All energy CIs exclude zero, e.g. fine-tuned Flowers GPU b1: [−0.236, −0.205] in full-pass units.

The cleanest earlier check (`ft_quick`, fine-tuned Flowers, both directions of the cal halves) agrees: −38.0% GPU, −41.6% CPU. On fine-tuned DTD it gives −21% energy, but with a −0.64-point accuracy difference whose CI includes zero.

Graph: `figures/8_thinkingvit_depth_exits/energy_to_match_round2.png`.

### 6.2 Accuracy at a fixed energy budget

| Dataset | Budget (of a full pass) | Ours | Native ThinkingViT | Difference [95% CI] |
|---|---|---|---|---|
| Flowers-102, fine-tuned (GPU b1) | 50% | 97.77% | 96.26% | **+1.51** [0.79, 2.23] |
| Flowers-102, fine-tuned (GPU b32) | 40% | 97.90% | 96.52% | **+1.38** [0.66, 2.10] |
| Flowers-102, frozen (GPU b1) | 50% | 92.66% | 88.26% | **+4.39** [3.08, 5.70] |
| CIFAR-100, frozen (GPU b1) | 50% | 77.56% | 75.44% | **+2.12** [0.96, 3.28] |
| DTD, frozen | 50% | 70.43% | 69.15–71.91% | −1.5 to +1.3 (n.s.) |

**At a 40% budget, native ThinkingViT is infeasible at batch 1.** Round 1 alone costs 0.45, so it cannot go below about 45%. Graph: `accuracy_vs_budget.png`.

### 6.3 The risk-controlled version

With ε = 2% and δ = 0.1, the realised lost-fix risk stayed under ε for every family. For example, Flowers frozen: native 1.1%, depth exits 0.3%. Energy at ε = 2%, GPU b1:

| Dataset | Native | + depth exits | + agreement rule |
|---|---|---|---|
| Flowers-102, frozen | 0.68 | **0.56** | 0.54 |
| CIFAR-100, frozen | 0.94 | **0.88** | 0.91 |
| Flowers-102, fine-tuned | 0.46 | **0.44** | 0.47 |

Be honest about this table. The guarantee is **conservative**, so the certified savings are much smaller than in the target mode (on CIFAR-100 almost nothing is left). Graph: `risk_controlled.png`.

### 6.4 How the whole project improved, stage by stage

| Stage | Baseline | Best result | Kind of number |
|---|---|---|---|
| Frozen study (Nov 1) | Frozen ViT-Tiny, 92.03% | ~35% saved at b32, −0.86 pts | Measured |
| Shared backbone + certified selection (Nov 5) | Fine-tuned ViT-Tiny, 96.70% | **34.8–36.2% saved at b32, −0.24 pts** | **Measured, test set** |
| 3 seeds (Nov 7) | Same | 33.8%, −0.10 pts, 9/9 within limit | Predicted, test set |
| Resolution cascade (Nov 14) | Same | 44.6–60.3%, −0.07 to −0.39 pts | Predicted (float16 table), test set |
| ThinkingViT + depth exits (Nov 22) | **Native ThinkingViT (CVPR 2026)** | **−39 to −47% at equal accuracy** (fine-tuned Flowers) | Composed from measured stage tables, calibration split |

Note the baseline changes: the last row is compared against a **stronger, newer model**, not against a plain ViT.

---

## 7. Novelty: what we did differently

### 7.1 The claim

> **We add within-round depth exits to a nested elastic ViT (ThinkingViT), so each image can stop in depth before it escalates in width, and we evaluate the result in measured GPU and CPU energy at batch 1 and batch 32, with a risk-controlled option. On the same weights, this matches ThinkingViT's best accuracy at substantially lower measured energy.**

The teacher asked for "a new technique, or a mix or tweak of existing ones". This is a **mix** (early exits + nested width escalation) with a measured-energy evaluation that the parent methods do not have.

### 7.2 Side by side with the closest work

| Method | Depth stop | Width escalation | Resolution | Decision | Energy evaluation | Guarantee |
|---|---|---|---|---|---|---|
| NACHOS (TNNLS 2025) | Yes (CNN) | No | No | Entropy thresholds | MACs only | No |
| LGViT (ACM MM 2023) | Yes | No | No | Per exit | FLOPs / speed | No |
| ThinkingViT (CVPR 2026) | **No** (round 1 runs all 12 blocks) | Yes (3 → 6 heads, recycling) | No | Entropy at block 12 | GMACs, throughput | No |
| ProgResViT (2026) | No | Yes | Yes (fixed diagonal) | Entropy | FLOPs | No |
| RANet (CVPR 2020) | Yes | No | Yes (fixed order) | Confidence | FLOPs | No |
| Fast yet Safe (NeurIPS 2024) | Yes | No | No | Risk-controlled thresholds | FLOPs | **Yes** |
| PABEE (NeurIPS 2020) | Yes | No | No | Patience (agreement) | Layers used | No |
| **Ours** | **Yes (block 9 / 12)** | **Yes (ThinkingViT round 2)** | Tested, rejected (Phase 0) | Entropy + answer-exit rule; risk-controlled option | **Measured J, GPU + CPU, b1 + grouped b32** | **Optional (LTT)** |

### 7.3 What exactly is new (and what is not)

**New, as far as our literature search found:**
1. **Depth exits inside ThinkingViT's first round**, plus the *answer-exit rule*: an image can stop at block 9, stop at block 12 (answering with 9 or 12), or escalate in width.
2. **Evaluation in measured energy** across three cost models (GPU, GPU+host, CPU) and two batch regimes, including **grouped sub-batches** at batch 32. ThinkingViT and ProgResViT report GMACs and throughput.
3. **A pre-registered, Holm-corrected comparison against the newest method on its own weights**, with a single untouched holdout.
4. **Evidence-based negative results:**
   - (a) per-image choice of compute axis does not beat a fixed order, because the cause of uncertainty is not predictable (AUROC 0.54–0.60);
   - (b) the multi-exit agreement signal helps frozen transfer but vanishes after fine-tuning;
   - (c) a learned router adds little over two-exit confidence.
5. **Data finding:** about 96% of the official Imagenette/Imagewoof validation sets are ImageNet training images. This inflates any ImageNet-pretrained model's scores by about 4 points (93.6% clean vs 97.8%).

**Not new (say so before you're asked):** early exits, entropy gating, temperature scaling, token recycling (ThinkingViT's), fixed-sequence testing and LTT, and patch-average exit heads (LGViT/Fusion use pooled heads).

### 7.4 Why the method works (the mechanism)

- On the GPU at batch 1, ThinkingViT's round 1 costs **45%** of a full pass, although its MACs are only 27%. That is because small models are launch-bound. So the cheapest stage ThinkingViT offers is still expensive.
- Stopping at block 9 costs **34%**. On fine-tuned Flowers, about **87–92% of images stop at block 9** at the matched-accuracy point (`stop9_pct` in `ftq_policies_flowers_gpu.csv`), and only about 2% go to round 2.
- So the average cost falls from about 0.57–0.59 (native) to about 0.35–0.37 (ours), with no accuracy loss, because exit-9 confidence is well calibrated on easy images.

---

## 8. What failed, and why that is useful

| Idea | What happened | Why it is still worth reporting |
|---|---|---|
| Per-image axis policy (Phase 0) | Pre-registered NO-GO: +0.02 [−0.34, 0.31]; corrected −0.48 / −0.24 | Shows *why*: 85% of uncertain images are fixed by any extra compute |
| Agreement rule as the main claim | +0.04–0.065 AUROC frozen, **0 after fine-tuning**; costs +3.7–4.3% energy vs entropy (fine-tuned Flowers) | Separates a transfer effect from a real signal |
| Learned router | Beats the rule only on Flowers; ties or loses elsewhere | Matches the post-hoc deferral literature |
| PABEE-style cascade | Ties our tuned rule on accuracy, with no thresholds | It can't be risk-controlled, which is our advantage |
| Risk-controlled thresholds | Hold the guarantee but are conservative (CIFAR-100 ≈ no saving) | Shows the real price of a guarantee |
| Token merging | +6.5 pts measured at GPU b32, but **costs energy at GPU b1** | Batch-dependent: MAC papers miss this |
| Resolution cascade | Good predicted numbers, but already published (ProgResViT) | Taught us that resolution is a strong baseline on upsampled data |
| Shared vs dedicated backbone | Equal, not better | Honest: the benefit is one model for six schedules |
| Exit 9 > exit 12 (frozen) | Disappears after fine-tuning | We say the saving after fine-tuning comes from depth, not from overthinking |
| DTD fine-tune | Exit-9 probe weak (66.7%) with 470 fitting images | A scoping limitation of small calibration sets |

---

## 9. What we can and cannot claim

### We can say

- On the same ThinkingViT weights, depth exits reach always-round-2 accuracy with **38–47% less measured-table energy on fine-tuned Flowers-102** (calibration split), and **19–55%** less on frozen datasets where the target is met.
- The CIFAR-10 method saved **34.8–36.2% measured energy at batch 32** with −0.24 points on test, and stayed within its limit on 3 of 3 backbone seeds.
- MACs mislead: **35.3% MAC saving vs 13.0% measured** at batch 1.
- Per-image axis choice did not beat a fixed order, under a pre-registered test.
- About 96% of Imagenette/Imagewoof validation images are ImageNet training images.

### We cannot (yet) say

| Don't say | Why | Say instead |
|---|---|---|
| "Final results show 40% savings" | The holdout is unread | "Calibration results show about 40%; the pre-registered holdout test is next" |
| "Energy was measured end to end for the policy" | Phase 1 energy is **composed** from measured per-stage costs (additivity checked to 0.93–1.05) | "Energy from measured per-stage tables" |
| "Beats ThinkingViT on ImageNet" | We never tested ImageNet-1k accuracy/energy curves | "Beats ThinkingViT's own policy on transfer datasets, same weights" |
| "Works for every dataset" | DTD and Imagewoof missed the target; CIFAR-100 fine-tuning not run | "Clear on Flowers and CIFAR-100; small datasets are inconclusive" |
| "The agreement rule is our contribution" | Its gain vanishes after fine-tuning | "A frozen-transfer effect, reported as secondary" |
| "Early exits are new" | They are from 2016 | "New on a nested elastic ViT, and in measured energy" |
| "45–60% resolution-cascade savings" | Predicted with a float16 table that proved unreliable | "Predicted; not measured" |
| "Multiple seeds" (Phase 1) | One fine-tuning run per dataset | "One run; seeds are future work" |

### Measurement issues to disclose

- **One laptop:** GTX 1650 Mobile + i5-10300H. Heat is a constant problem (the GPU throttles to 300 MHz at 92–95 °C), hence the cooling protocol and the thermal gate.
- The CIFAR-10 test set was read in earlier pilots, so it isn't a first look. That is why we built a clean, untouched holdout for Phase 1.
- The Phase 0 numbers used the contaminated Imagewoof/Imagenette validation sets.
- The CIFAR-10 energy runs had other apps open. The step-3 tables were measured with apps closed and a cooling pad.

---

## 10. Papers: what we referred to and what we compared with

### 10.1 Papers we compared against experimentally

These are re-run or re-implemented on our setup, not taken from their tables.

| Paper | How it appears in our experiments |
|---|---|
| **ThinkingViT** — A. Hojjat, J. Haberer, S. Pirk, O. Landsiedel, "ThinkingViT: Matryoshka Thinking Vision Transformer for Elastic Inference", *CVPR 2026*, pp. 41923–41933; arXiv:2507.10800 | **Main baseline.** Its released 3H→6H checkpoint, its own entropy policy, and its fixed path |
| **NACHOS** — M. Gambella, J. Pomponi, S. Scardapane, M. Roveri, *IEEE TNNLS* 36(10), 2025, doi:10.1109/TNNLS.2025.3588558 | Base paper. We re-implemented its MAC cost signal and compared MAC-driven vs measured-energy design |
| **ToMe** — D. Bolya et al., "Token Merging: Your ViT but Faster", *ICLR 2023* | Our merging (simplified bipartite matching), CIFAR-10 stage |
| **PABEE** — W. Zhou et al., "BERT Loses Patience: Fast and Robust Inference with Early Exit", *NeurIPS 2020* | PABEE-style patience-1/2 gates and a threshold-free cascade |
| **Selective Query** — A. Kag, I. Fedorov, A. Gangrade, P. Whatmough, V. Saligrama, "Efficient Edge Inference by Selective Query", *ICLR 2023* | The learned-router ablation (trained on "cloud right, edge wrong") |
| **ProgResViT** — arXiv:2609.03216 (2026) | A ProgResViT-like path (128 px w3 → 224 px w6) in Phase 0 |
| **DVT** — Y. Wang et al., "Not All Images are Worth 16x16 Words", *NeurIPS 2021*; **RANet** — L. Yang et al., *CVPR 2020* | The resolution cascade and fixed-order paths |
| **Pareto Testing** — B. Laufer-Goldshtein et al., "Efficiently Controlling Multiple Risks with Pareto Testing", *ICLR 2023* | CIFAR-10 selection rule, against naive, z-margin and Bonferroni |
| **Learn-then-Test** — A. Angelopoulos, S. Bates, E. Candès, M. Jordan, L. Lei, arXiv:2110.01052 (2021) | Phase 1 risk-controlled thresholds |
| Static low-resolution baseline (our own `r128`, `r160`) | Showed that resolution beats merge + exit on CIFAR-10 |

### 10.2 Papers we referred to (method ideas and prior art)

**Vision Transformers and efficiency**
- A. Dosovitskiy et al., "An Image is Worth 16x16 Words", *ICLR 2021* (ViT).
- H. Touvron et al., "Training data-efficient image transformers (DeiT)", *ICML 2021* (ViT-Tiny/Small weights).
- G. Xu et al., "LGViT: Dynamic Early Exiting for Accelerating Vision Transformer", *ACM MM 2023* (pooled ViT exit heads).
- S. Teerapittayanon et al., "BranchyNet", *ICPR 2016* (entropy early exits).
- Y. Kaya et al., "Shallow-Deep Networks: Understanding and Mitigating Network Overthinking", *ICML 2019* (why exit 9 can beat exit 12).
- L. Meng et al., "AdaViT", *CVPR 2022*; DRNet (*NeurIPS 2021*); AdaPerceiver (arXiv:2511.18105); RAViT (arXiv:2602.24159); CF-ViT (*AAAI 2023*).
- BigNAS (J. Yu et al., *ECCV 2020*), Slimmable Networks (*ICLR 2019*), MutualNet (*ECCV 2020*), FlexiViT (*CVPR 2023*): the train-once elastic ideas behind our elastic backbone.
- X. Wang et al., "Wisdom of Committees: An Overlooked Approach to Faster and More Accurate Models", *ICLR 2022* (model cascades).
- 2026 map (`RESEARCH_PLAN_2026.md`): MAQEE (*NeurIPS 2026*), SPLIT (*NeurIPS 2026*), APT (*ICLR 2026*), AdaMerge (arXiv:2605.27465), Prune-and-Merge (arXiv:2610.18039), MoR-ST / SoftMoR (arXiv:2607.00774), LoopViT (*ICLR 2026*), VECA (arXiv:2605.12491), Vision MoE study (arXiv:2601.15021).

**Exit + merge prior art (why the CIFAR-10 method was not novel)**
- Fusion (arXiv:2607.02612, 2026): merging + exits + pruning with measured energy. Our closest prior art for the CIFAR-10 stage.
- Magic Pyramid†, STEP†, TinyDrop†; Byun et al. (*MIDL 2026*); MergeOver (arXiv:2608.13141); Pruning All-Rounder (arXiv:2412.06458); OFAv2 (arXiv:2302.01888).

**Confidence, deferral and risk control**
- C. Guo et al., "On Calibration of Modern Neural Networks", *ICML 2017* (temperature scaling).
- M. Jazbec et al., "Fast yet Safe: Early-Exiting with Risk Control", *NeurIPS 2024*.
- W. Jitkrittum et al., "When Does Confidence-Based Cascade Deferral Suffice?", *NeurIPS 2023*; N. Gupta et al., "Language Model Cascades: Token-Level Uncertainty and Beyond", *ICLR 2024* (post-hoc deferral: explains our router result).
- Kubaty et al. (*ICML 2026*, PMLR v306), Dib (*Knowledge-Based Systems* 351, 116702, 2026), SAFE-KD (arXiv:2602.03043).
- C. Clopper & E. Pearson, *Biometrika* 1934; S. Holm, *Scand. J. Statistics* 1979; B. Efron, bootstrap (1979).

**Datasets**
- CIFAR-10/100 (Krizhevsky, 2009); Flowers-102 (Nilsback & Zisserman, 2008); DTD (Cimpoi et al., *CVPR 2014*); Imagenette/Imagewoof (J. Howard, fast.ai); ImageNet-V2 (Recht et al., *ICML 2019*).

† These names come from our notes. Check the full references before they go into a paper. Several 2026 arXiv entries were read only as abstracts.

---

## 11. Questions the teacher may ask

**What is actually new?**
Depth exits *inside* a nested elastic ViT's first round, so an image can stop in depth before escalating in width, evaluated in measured energy on GPU and CPU at two batch sizes. ThinkingViT, the closest work, always runs all 12 blocks of round 1, and reports GMACs and throughput. Early exits themselves are old. The novelty is the combination and the evaluation.

**Isn't adding early exits trivial?**
The idea is simple. Whether it pays is not obvious: in a launch-bound regime, extra exit heads and a branch can eat the saving. Measured, stopping at block 9 costs 0.34 vs 0.45, and it still saves 38–47% after fine-tuning, when the frozen "overthinking" bonus is gone. We also show that the fancier versions (learned router, axis policy, agreement rule) are *not* worth it. That is a useful, testable answer.

**Why ThinkingViT?**
It is the newest adaptive ViT (CVPR 2026) with public code and checkpoints. Beating a strong, recent baseline on its own weights is a fairer test than beating a plain ViT.

**Why not ImageNet?**
The laptop cannot fine-tune or evaluate at that scale, and ThinkingViT was trained on ImageNet. We use transfer datasets the model never saw, which is a realistic deployment case. That is also how we caught the Imagenette/Imagewoof contamination.

**How do you know the energy numbers are real?**
Every stage cost is measured with NVML (GPU) and RAPL (CPU). We used 72 measurements per device, cooled starts at 70 °C, no throttling flags and apps closed. Per-image energy is the sum of the stages that image runs. Summed stages match a measured full pass within 0.93–1.05. The earlier CIFAR-10 method was also measured end to end (144 runs).

**Why are the results only on calibration data?**
On purpose: the holdout is read once, after the plan is fixed (`PREREG_HOLDOUT.md`). We used cross-fitting inside the calibration split, choosing on one half and scoring on the other, so the calibration numbers are already out-of-sample.

**Why does CIFAR-100 save less than Flowers?**
CIFAR-100 is harder for the frozen model. Fewer images are confident at block 9, and round 2 is needed more often (11% fixes vs 7%), so there is less to skip.

**What about DTD and Imagewoof?**
Their calibration sets are small (940 and 250 images), so the selected thresholds missed the accuracy target on the scoring half. We do not claim those savings.

**What did Phase 0 teach you?**
That "diagnose why the model is unsure, then choose the right resource" sounds clever but doesn't work here. 85% of uncertain images are fixed by *any* extra compute, and predicting which axis is needed is close to chance (AUROC 0.54–0.60). A fixed cheapest-first order is better. That is a reusable negative result.

**Why is the guarantee not your headline?**
Risk control is known (Fast yet Safe, LTT). It is a supporting option, and at our sample sizes it is conservative: on CIFAR-100 it leaves almost no saving. We report that cost honestly.

**What happened to token merging and resolution?**
Merging helps at batch 32 (+6.5 measured points) but costs energy at GPU batch 1. Resolution was a strong lever on upsampled CIFAR-10, but ProgResViT published the cascade, and in Phase 0 resolution moves rarely beat depth.

**How does this relate to NACHOS?**
We kept its core idea (early exits under a cost constraint) and fixed four of its limitations: measured energy instead of MACs, transformers instead of CNNs, calibration, and batch-size analysis. We also avoid its 2 GPU-day search, because our policy has only two thresholds.

**How much did training cost in energy?**
Fine-tuning ThinkingViT on Flowers-102 took 27.7 minutes and about 52–72 kJ (14–20 Wh, GPU + CPU package). Inference savings are reported separately.

**Is this Q1-ready?**
Not yet. It needs:
- the holdout read;
- CIFAR-100 fine-tuning;
- more than one fine-tuning seed;
- an end-to-end measured run of the final policy.

The framing (a stronger baseline, measured energy, pre-registration, negative results) is much stronger than the CIFAR-10 version.

---

## 12. Proof: graphs, logs and files

All graphs are made **from the saved result files**, not typed in. Re-run them with:

```
.venv/bin/python scripts/make_figures.py         # folders 0–5 (CIFAR-10 stages)
.venv/bin/python scripts/make_figures_part2.py   # folders 6–8 (resolution, Phase 0, depth exits)
```

`figures/README.md` lists every graph with its source file.

| Folder | Graphs to show the teacher |
|---|---|
| `figures/0_frozen_study/` | `fig_mac_vs_energy.png` (MACs mislead), `fig_measured_savings.png` |
| `figures/1_training/` | `training_curves.png`, `shared_vs_dedicated_val.png` |
| `figures/2_exit_heads/` | `cls_vs_patch_average.png` |
| `figures/3_energy_measured/` | `measured_savings.png`, `ablation_merge_vs_exits.png` |
| `figures/4_selection/` | `selection_rules_resplits.png` (why the guarantee matters) |
| `figures/5_robustness/` | `backbone_seeds.png` |
| `figures/6_resolution_cascade/` | `zero_shot_resolution.png`, `elastic_training_curves.png`, `cascade_vs_b0_exits_test.png` |
| `figures/7_thinkingvit_phase0/` | `phase0_woof.png`, `phase0_why_no_go.png`, `phase0_policy_minus_fixed.png` |
| `figures/8_thinkingvit_depth_exits/` | **`energy_to_match_round2.png` (headline)**, `accuracy_vs_budget.png`, `measured_stage_costs.png`, `finetune_curves.png`, `agreement_rule_auroc.png`, `round2_fixes_and_breaks.png`, `risk_controlled.png` |

| What | Where |
|---|---|
| CIFAR-10 frozen study | `RESULTS.md`, `outputs/results/real_measured.csv` |
| Shared backbone, seeds, ablation | `RESULTS_COMPARISON.md`, `NEXT_STEPS.md`, `outputs/results/certified*/`, `real_energy/` |
| Resolution cascade | `RESOLUTION_CASCADE.md`, `outputs/results/elastic/` |
| Literature map and plan | `RESEARCH_PLAN_2026.md` |
| Phase 0 report | `outputs/results/lattice/PHASE0_REPORT.md` |
| Rethink / agreement rule | `outputs/results/lattice/rethink/` |
| Depth exits (frozen + fine-tuned) | `outputs/results/lattice/steps23/` (`B_target_*`, `B_budget_*`, `ftq_*`) |
| Clean measured cost tables | `outputs/results/lattice/costs2_{gpu,cpu}_fp32_r224.csv` |
| Fine-tuning logs and energy | `outputs/results/lattice/finetune_*.log`, `finetune_energy_flowers.json` |
| Holdout plan + dry run | `outputs/results/lattice/PREREG_HOLDOUT.md`, `holdout_dry/` |
| Code | `scripts/` (CIFAR-10), `scripts/lattice/` (ThinkingViT: `common.py`, `steps23.py`, `finetune.py`, `costs2.py`, `holdout.py`) |
| Software versions | `outputs/results/lattice/env_versions.json` (torch 2.14.1+cu126, timm 1.0.31) |

---

## 13. Glossary

| Term | Meaning |
|---|---|
| B0 | Full fine-tuned ViT-Tiny with no exits or merging (CIFAR-10 baseline) |
| w3 / w6 / w6r | ThinkingViT round 1 (3 heads) / fresh 6-head pass / 6-head pass with recycled tokens (round 2) |
| Exit 6 / 9 / 12 | A classifier reading block 6, 9 or 12 of round 1 |
| Answer-exit rule | For images stopping at block 12, answer with exit 9 or exit 12, whichever was more accurate on calibration |
| Native ThinkingViT | Round 1 always to block 12; round 2 if entropy at 12 is above a threshold |
| Always-round-2 | Run both rounds on every image: the accuracy target |
| Fix / break | Round 2 turns a wrong answer right / a right answer wrong |
| Full-pass unit | Energy of one 6-head 224 px pass in the same cost model = 1.0 |
| Grouped batch 32 | Each stage runs on the sub-batch that reached it, costed at that sub-batch size |
| Calibration split / holdout | Data used for every choice / data read once at the end |
| Cross-fitting | Choose on one half, score on the other, then swap |
| ε, δ | Allowed risk level / allowed chance of failing the guarantee |
| n.s. | Not significant (the CI includes 0) |
| `6r50 g8@0.05 L10@0.12` | CIFAR-10 design name: merge 50% after block 6, exit after block 8 at threshold 0.05, exit after block 10 at 0.12 |

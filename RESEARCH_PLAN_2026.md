# Green ViT: 2026 literature map and a plan for a novel architecture

*Written 21 November 2026. Literature from web searches and full-text reads (marked). Pilot numbers are offline, on saved CIFAR-10 predictions, counted in MACs.*

> **Revised 21 November 2026 (evening), after an external review.** Sections 6 and 7 replace the old Phases in Section 4: laptop only, frozen backbone, Imagenette/Imagewoof, measured fp32 costs, and a stricter go/no-go rule. Section 1 gains three missing prior-art rows (below).

| Added prior art (read in full) | Axes | When is the decision made | Why it is not our claim |
|---|---|---|---|
| **AdaPerceiver** (arXiv 2511.18105, Nov 2025) | tokens, depth, width in one model | Token count chosen **once, before** the pass (fixed or REINFORCE policy on patch embeddings); depth by early exit; width held fixed in the policy experiments | No escalation after observing a result, and no choice between axes. Trained on 16 H100s. |
| **RANet** (CVPR 2020) | resolution + depth, with feature reuse | Sequential, per image, confidence threshold | **Fixed order** (depth within a scale, then the next scale): it never chooses which axis |
| **DRNet** (NeurIPS 2021) | resolution only | **One shot**: a predictor picks one resolution from the image | Not sequential, one axis |
| AdaViT (CVPR 2022) | patches, heads, blocks | Per block, inside one pass | **Prunes** from the full model; no escalation, no reuse step |

**How we differ (for the teacher's sign-off).** Prior adaptive ViTs either fix the *amount* of compute up front (DRNet, AdaPerceiver's token policy, AdaViT's pruning) or escalate along a *fixed* path once an image is uncertain (RANet; DVT; ThinkingViT, which adds heads; ProgResViT, which adds resolution and heads together). We treat an uncertain prediction as a diagnosis problem. After each cheap pass, a lightweight policy reads signals that are already computed (how the prediction changed between exits, its confusion pattern, token spread, and how much image detail the current resolution discards). It then chooses *which* resource to add next for that image: more depth (continue the pass), more width (ThinkingViT-style token recycling), or more resolution (a new pass). Each step reuses the work already done. The claim is falsifiable: at matched **measured** energy, per-image axis choice must beat the best fixed escalation path, including the ThinkingViT and ProgResViT orders run on the same weights.

## 6. Revised Phase 0 (running now)

- **Model:** ThinkingViT 3H→6H, 800 epochs, EMA weights, frozen. It is converted to two plain timm ViTs (w3 = ViT-Tiny shape, w6 = ViT-S shape) plus the recycling projector. The conversion matches the original code to about 1e-5 in the logits, with 100% top-1 agreement at 224 and 128 px.
- **Data:** Imagenette and Imagewoof, 320 px versions, with our own stratified splits:
  - official train → probe_train 70% / policy_cal 30%;
  - official val → val 50% / holdout 50%.
  - The holdout is never read in Phase 0.
- **Nodes:** resolution {128, 160, 224} × pass {w3, w6 fresh, w6r recycled} × exit {6, 9, 12} = 27 nodes. CLS and patch-mean features are cached once. Probes (LayerNorm + Linear) are trained on probe_train, with temperature fitted on a held-out part of probe_train.
- **Handicaps, stated up front:**
  - Resolutions below 224 use interpolated position embeddings (the model was trained at 224 only).
  - Blocks 6 and 9 were never trained to feed exits.
  - The backbone was trained on ImageNet, and Imagenette/Imagewoof are ImageNet subsets. This favours every method equally.
- **Moves:**
  - D (continue the pass);
  - W (finish w3, then recycle into the 6-head pass);
  - R (fresh pass at the next resolution);
  - RW (fresh, wider and higher resolution: the ProgResViT-style diagonal).
- **Costs:** measured fp32 NVML table per move, cooled protocol, batch sizes 1–32. Batch 32 is simulated with grouped sub-batches (images taking the same move from the same node run together, costed at their group size).
- **Baselines (all on the same weights):**
  - all 24 priority orders over the four moves;
  - ThinkingViT's path (224 w3 → w6r);
  - a ProgResViT-like path (128 w3 → 224 w6);
  - static w3 and w6.
- **Policy:** for each (node, move), a logistic regression predicts whether the destination is correct. The policy takes the move with the largest predicted gain per joule. It uses the same entropy stop rule as every baseline, is fitted on policy_cal and evaluated on val.
- **Pre-registered go/no-go (Imagewoof):**
  - Measure the mean accuracy difference between the policy and the best fixed path, choosing that path on policy_cal, over budgets of 30–70% of the w6@224 cost.
  - **GO** if the bootstrap 95% CI excludes 0 at batch 1, *and* the difference stays positive at batch 32 with grouped sub-batches.
  - The oracle is not used for the decision.

## 7. After Phase 0

- **If GO:**
  - Phase 1 (no backbone training): proper exit heads, fusion and the policy on cached features, then a real router with grouped sub-batches.
  - Phase 2: thresholds by fixed-sequence risk control; ablations; add Flowers-102 or Pets.
  - Phase 3: real fp32 energy (GPU, and CPU once RAPL is readable) at batch 1 and 32. The headline is the measured saving after the guarantee.
- **If NO-GO:** fall back to an IEEE Access-level paper. It would combine:
  - the exit + merge characterisation;
  - exit reuse;
  - risk-controlled selection with measured energy across batch sizes and hardware.

## 1. What 2026 already covers

| Area | Key 2026 work | What it does | What it leaves open |
|---|---|---|---|
| Nested width, staged | **ThinkingViT** (CVPR 2026, code public; read) | Round 1 uses 3 heads; if unsure, round 2 uses 6 heads and recycles round-1 tokens | Round 2 reruns the **full depth**. There are **no depth exits** within a round, and round-1 **predictions are thrown away**. The escalation path is fixed. |
| Resolution + width, staged | **ProgResViT** (arXiv 2609.03216, Sep 2026; read) | One shared DeiT-S. Resolution and width grow together, with entropy routing and token reuse | Same gaps as above. Resolution and width are always increased **together** (a fixed diagonal path). |
| Resolution cascade | RAViT (2602.24159; read), DVT (2021) | Separate encoders (RAViT) or a cascade with feature reuse (DVT) | FLOPs only, batch size 1 |
| Adaptive patch size | APT (ICLR 2026), **SPLIT** (NeurIPS 2026; read) | Mixed patch sizes, one pass | No exits. SPLIT's budget is fixed at training time. |
| Token merging/pruning | AdaMerge (2605.27465), Prune-and-Merge (2610.18039) | Training-free salience-aware merging | Crowded. Our own measurements show merging adds little. |
| Per-token depth | MoR-ST (Vis. Comput. 2026), MoR-Swin (J. Imaging 2026), SoftMoR (2607.00774) | Mixture-of-recursions for vision | Crowded. Needs pretraining from scratch. |
| Looped ViTs | LoopViT (ICLR 2026), RD-ViT, single-block recurrence (2605.10661) | Weight-tied depth with halting | Saves parameters, not FLOPs |
| Exits + precision | **MAQEE** (NeurIPS 2026, code public; read) | Bit-widths weighted by how often each layer is used, plus risk-controlled thresholds | Depth only. Says thresholds under shift "remain an open problem". |
| Risk control | Jazbec et al. (NeurIPS 2024) | Exit thresholds with guarantees | Generic. A supporting part only. |
| Linear-cost attention | VECA elastic cores (2605.12491), Mamba hybrids | O(N) attention | Needs pretraining at scale |
| Sparse MoE | Vision MoE study (2601.15021) | Finds FLOP savings do not become real speed at small scale | Not a fit for ViT-Tiny/Small |

**Conclusion.** Every single axis (width, resolution, depth, patch size, precision) already has a 2026 paper. Two-axis versions exist too (ProgResViT: resolution + width; MAQEE: depth + precision). What I could not find is a model where **each image takes its own path through several compute axes, and the next step depends on why the current pass is unsure**.

## 2. Evidence from our own data (pilot, CIFAR-10, saved predictions)

**Setup.** The cheap first pass is the r128 model stopped at its block 8 exit, which costs 20.8% of B0's MACs. For the 10% of images with the highest entropy:

| Next step | Accuracy on those images | Extra cost (share of B0) |
|---|---|---|
| Nothing (keep the first pass) | 58.0% | 0 |
| **More depth**: continue to block 12 at 128 px | 84.7% | +10.4% |
| More resolution: fresh 224 pass to block 8 | 64.0% | +66.7% |
| Both: full fresh 224 pass (what ThinkingViT/ProgResViT do) | 88.9% | +100% |
| Oracle: cheapest of the three that is correct, per image | 94.8% | +17.2% |

**Full pool, MAC saving at no loss against B0, thresholds tuned on the same data (optimistic):**
- Restart at 224 (the ProgResViT-style path): **59.4%**
- Depth first, then resolution: **63.7%**

**Caveats.**
- These are separate dedicated models, not one shared backbone.
- The oracle row is inflated: picking the best of three always looks good.
- CIFAR-10 is saturated, so resolution barely matters at 128 px. The premise must be tested on harder data before anything is built (Phase 0).

## 3. Proposed method: path-adaptive inference on a compute lattice

**One sentence:** a single nested ViT that is elastic in depth, width and resolution, where each image climbs a lattice of operating points one move at a time. Each move is chosen by a small policy that predicts which kind of extra compute will resolve the current uncertainty, and every move reuses the work already done.

| Component | Taken from | Role |
|---|---|---|
| Nested width (heads 3→6) and token recycling for width moves | ThinkingViT (code and checkpoints public) | Backbone and reuse mechanism |
| Cross-resolution token projector for resolution moves | ProgResViT | Reuse mechanism |
| Depth exits within each node (patch-average heads), so a depth move simply continues | LGViT, our own exit heads | The cheapest move, and the one the pilot favours |
| Sandwich training over lattice nodes with in-place distillation | BigNAS / our elastic backbone | One set of weights for every node |
| **Axis policy** (new): after each node, choose stop, deeper, wider or higher-resolution | **Ours** | The novelty |
| **Evidence fusion** (new): combine the predictions of every visited node, weighted by learned calibration, instead of discarding them | **Ours**: low resolution is right on 1.1% of images where 224 is wrong | Recovers accuracy at no cost |
| Risk-controlled threshold selection (Pareto testing, exact bound) | Ours / Jazbec 2024 | Supporting guarantee |
| Measured energy, CPU and GPU, batch 1 and 32 | Ours | Evaluation, not the headline |

**The claims, each falsifiable:**
1. Uncertainty in a cheap pass has different causes. Some images need detail (resolution), and others need capacity (depth or width).
2. These causes can be predicted from cheap signals:
   - how much the prediction changes between exits (depth trajectory);
   - attention spread;
   - high-frequency energy in the patch tokens;
   - which pair of classes is confused.
3. A fixed diagonal path (the 2026 state of the art) wastes compute on the axis an image does not need. Choosing the axis per image moves the accuracy-compute Pareto front.

**Prior art to rule out before writing** (please pull these):
- AdaViT (Meng et al., CVPR 2022): chooses patches, heads and blocks per input in one pass, not sequentially.
- DS-Net / dynamic slimmable networks.
- "Glance and Focus" (GFNet).
- MoR-ST and LB-PTQ, which are paywalled.

**What we drop:**
- Token merging: small measured gain, and the area is crowded.
- Quantization: MAQEE owns this; it becomes future work.
- Mamba, VECA and MoR: they need pretraining at a scale we can't afford.

## 4. Phases and kill criteria

**Phase 0: test the premise on real data** (about 2 days, inference only, laptop GPU)
- **Model:** ThinkingViT's released ImageNet checkpoint, with no backbone training.
- **Data:** a 10,000-image ImageNet-val subset.
- **Nodes:**
  - widths 3H and 6H;
  - resolutions 160, 192 and 224;
  - linear-probe exits at blocks 6, 9 and 12, trained on a small train subset.
- **Measure:**
  - the per-image fix sets for each axis (as in Section 2);
  - the oracle headroom over the best fixed path;
  - whether a cross-fitted policy (a small MLP on the cheap signals above) predicts the right axis.
- **Kill:** if the policy captures less than about 30% of the oracle headroom at equal accuracy, drop the axis-policy claim. The fallback is depth-first lattice paths plus evidence fusion over ThinkingViT. That is a smaller contribution, more likely Q2.

**Phase 1: build the lattice ViT** (about 1–2 weeks; training on Kaggle T4 at 30 GPU-hours a week)
- Start from ThinkingViT's code.
- Add resolution elasticity, exits within each node, evidence fusion, and the three reuse moves.
- Fine-tune on CIFAR-100, Tiny-ImageNet and one native-resolution set (Oxford Pets, Flowers-102 or Imagenette).
- Add ImageNet-100 if Kaggle time allows.

**Phase 2: policy, guarantee and controlled baselines** (about 1 week)
- Train the policy with cross-fitting.
- Select thresholds with the exact bound.
- Run the key ablation, all on the same weights:
  - our policy;
  - the fixed diagonal path (ThinkingViT/ProgResViT schedule);
  - depth-first only;
  - entropy-only escalation;
  - no fusion.
- External baselines: published ThinkingViT and ProgResViT numbers where they match, plus static low-resolution, AdaMerge/ToMe, APT and DVT.

**Phase 3: energy runs and writing** (about 1 week)
- Run real energy on CPU and GPU at batch 1 and 32 with apps closed, using float32 only.
- First re-measure the GPU cost table: the float16 table is invalid (see the audit).

## 5. Help needed from the user

1. Full texts of AdaViT (CVPR 2022), MoR-ST (Springer, *The Visual Computer* 2026), LB-PTQ (IEEE TIP 2026) and ATA-ViT (ACM 2026). Also ProgResViT's appendices, to check its routing under batching.
2. ImageNet validation images, about 1.3 GB for a 10k subset. Kaggle's ImageNet challenge data or a student-account mirror both work. Disk has 5 GB free, so a cleanup may be needed.
3. A Kaggle account with phone verification, for GPU time (T4).
4. Teacher check: is "per-image choice of which compute axis to escalate, on a shared elastic ViT" the kind of novelty she means?
5. Permission to rebuild `.venv` (about 2 GB).

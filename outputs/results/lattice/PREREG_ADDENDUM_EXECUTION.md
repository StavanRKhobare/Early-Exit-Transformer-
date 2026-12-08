# Addendum to PREREG_HOLDOUT.md: execution order (written 2026-12-08, before any holdout read)

This addendum changes **how** the single holdout read is executed, so that it can run unattended on a teammate's machine. It changes **nothing** that affects a number: not the settings, thresholds, budgets, ε, δ, cost tables, recipes, halves, answer-exit rule, score definitions, bootstrap or Holm procedure.

1. **The CIFAR-100 fine-tune decision is fixed before any read.** The fine-tune runs if and only if the machine running the test has an NVIDIA GPU. No one chooses it after seeing results.
2. **Part 1.** `holdout.py` evaluates every setting whose features exist at the start: Flowers-102, CIFAR-100, DTD and Imagewoof frozen; Flowers-102 and DTD fine-tuned. Output: `holdout_part1/`.
3. **Part 2, only if step 1 applies.** The CIFAR-100 fine-tune runs with the fixed recipe (`finetune.py cifar100 --epochs 10 --subset 10000`), then `extract2.py cifar100 --ft --lens --evalonly`. After that, `holdout.py` evaluates only `cifar100:finetuned`. Output: `holdout_part2/`.
4. **Merge.** `holdout_merge.py` concatenates the parts and recomputes Holm over the union of tests: the primary family and the secondary family, separately as before. Output: `holdout/`, which holds the final results.

**Why this is equivalent to one run.** Every random generator in `holdout.run()` is seeded inside the setting: the bootstrap weights (`default_rng(0)`, `default_rng(1)`), the cross-fitting folds (`random_state=0`), the batchings (`default_rng(rep)`) and the probe fits (`torch.manual_seed(0)` per fit). So a setting gives the same per-test numbers whether it runs alone or together with others, and only the Holm columns depend on the full set of tests.

This was checked on the calibration dry run. Running 5 settings, then DTD fine-tuned alone, then merging gave output identical, cell for cell, to a single run of all 6 settings, Holm columns included.

The code change in `holdout.py` is limited to two environment variables: `HOLDOUT_OUTDIR` (the output folder) and `HOLDOUT_ONLY` (a settings filter).

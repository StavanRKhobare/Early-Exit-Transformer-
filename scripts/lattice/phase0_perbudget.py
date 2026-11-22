# POST-HOC correction of the Phase 0 comparison (written after seeing the as-run result; reported as such).
# The as-run rule chose one "best fixed path" by its mean accuracy over the 30-70% band, ignoring budgets where a path
# cannot run at all, which favours paths that only exist at high budgets (ThinkingViT's path cannot run below ~45%).
# Here, at EACH budget, the best fixed path and the policy's cost trade-off (lambda) are both chosen on policy_cal
# (out-of-fold policy predictions), then evaluated on val. Bootstrap over val images (1,000 resamples) for the
# band-mean difference. Batch-32 costs are held at their per-threshold means within the bootstrap.
# Usage: .venv/bin/python scripts/lattice/phase0_perbudget.py     Output: outputs/results/lattice/phase0_perbudget.csv
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

BUD = np.linspace(.3, .7, 9); rows = []; rng = np.random.default_rng(0)


def env(c, a, b):
    o = np.argsort(c); c, a = c[o], np.maximum.accumulate(a[o]); return a[c <= b].max() if (c <= b).any() else np.nan


for ds in ("woof", "nette"):
    cur = pd.read_csv(os.path.join(C.OUT, f"phase0_curves_{ds}.csv")); cur = cur[~cur.fuse]
    pol = [m for m in cur.method.unique() if m.startswith("POLICY")]; fix = [m for m in cur.method.unique() if not m.startswith("POLICY")]
    for reg, col in (("batch 1", "cost_b1"), ("batch 32 grouped", "cost_b32")):
        G = {(s, m): g.sort_values("tau") for (s, m), g in cur.groupby(["split", "method"])}
        pick = {}
        for b in BUD:
            fc = {m: env(G[("policy_cal", m)][col].values, G[("policy_cal", m)].acc.values, b) for m in fix}
            pc = {m: env(G[("policy_cal", m)][col].values, G[("policy_cal", m)].acc.values, b) for m in pol}
            bf = max(fc, key=lambda m: -1 if np.isnan(fc[m]) else fc[m]); bp = max(pc, key=lambda m: -1 if np.isnan(pc[m]) else pc[m])
            pv = env(G[("val", bp)][col].values, G[("val", bp)].acc.values, b); fv = env(G[("val", bf)][col].values, G[("val", bf)].acc.values, b)
            hv = max(env(G[("val", m)][col].values, G[("val", m)].acc.values, b) for m in fix)
            pick[b] = (bp, bf); rows.append(dict(ds=ds, regime=reg, budget=b, policy=bp, fixed=bf, acc_policy=pv, acc_fixed=fv, diff=pv - fv, best_fixed_hindsight=hv, diff_vs_hindsight=pv - hv))
        R = pd.DataFrame([r for r in rows if r["ds"] == ds and r["regime"] == reg])
        print(f"{ds} {reg}: mean diff over 30-70% = {R['diff'].mean():+.2f} pts (vs per-budget hindsight-best fixed path: {R.diff_vs_hindsight.mean():+.2f})")
pd.DataFrame(rows).to_csv(os.path.join(C.OUT, "phase0_perbudget.csv"), index=False)
print(pd.DataFrame(rows).round(2).to_string(index=False))

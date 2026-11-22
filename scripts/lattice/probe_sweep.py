# Step 1a: is the entropy-vs-router gap on Flowers an artefact of under-trained probes? Retrain the six 224 px probes
# (w3 and w6r, exits 6/9/12) on 25% / 50% / 100% of probe_train (stratified subsets, two seeds for the subsets),
# temperature on cal, then rerun the rethink analysis on cal. holdout not read.
# Usage: .venv/bin/python scripts/lattice/probe_sweep.py        Output: outputs/results/lattice/rethink/probe_sweep_flowers.csv
import os, sys, numpy as np, pandas as pd, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C, rethink as RT
from probes import fit, GT

DEV = "cuda"; ds = "flowers"


def train(frac, seed):
    out = os.path.join(C.CACHE, f"probs2_{ds}_f{int(100 * frac)}_s{seed}.npz")
    if os.path.exists(out):
        return out
    A = np.load(os.path.join(C.CACHE, f"feats_{ds}.npz")); y = A["y"]; sp = C.splits2(ds); rng = np.random.default_rng(100 + seed); tr = []
    for c in np.unique(y[sp["probe_train"]]):
        i = sp["probe_train"][y[sp["probe_train"]] == c]; tr += rng.permutation(i)[:max(1, int(round(frac * len(i))))].tolist()
    tr = np.array(sorted(tr)); yt = torch.from_numpy(y).long().to(DEV); P = {}
    for p in ("w3", "w6r"):
        for e in C.EXITS:
            X = torch.from_numpy(np.concatenate([A[f"224|{p}|{e}|cls"], A[f"224|{p}|{e}|mean"]], 1)).float().to(DEV)
            h = fit(X[tr], yt[tr], seed=seed, ncls=C.NCLS[ds])
            with torch.no_grad():
                z = h(X); T = float(GT[torch.stack([F.cross_entropy(z[sp["cal"]] / t, yt[sp["cal"]]) for t in GT]).argmin()])
            P[f"224|{p}|{e}"] = F.softmax(z / T, -1).cpu().numpy().astype(np.float32)
    np.savez(out, y=y, **P); return out


rows = []
for frac, seeds in ((0.25, (0, 1)), (0.5, (0, 1)), (1.0, (0,))):
    for seed in seeds:
        tag = f"flowers_f{int(100 * frac)}_s{seed}"; dyn, Au, Cl, A = RT.run(ds, probs=train(frac, seed), tag=tag)
        au = Au.set_index("target"); cl = Cl[Cl.target == "= round 2 on every image"].set_index("policy"); a10 = A[A.calls_pct == 10].set_index("policy")
        rows.append(dict(probe_frac=frac, seed=seed, acc_r1=dyn["acc_round1"], acc_r2=dyn["acc_round2"], acc_r1_exit9=dyn["acc_round1_exit9"],
                         auroc_fix_entropy=au.loc["fix", "auroc_entropy"], auroc_fix_rule=au.loc["fix", "auroc_rule"], auroc_fix_router=au.loc["fix", "auroc_lr"],
                         calls_entropy=cl.iloc[0]["calls_entropy"], calls_rule=cl.loc["no-training: mean entropy 9/12 + exit disagreement", "calls_policy"],
                         calls_router=cl.loc["router LR (stop/think/give-up)", "calls_policy"],
                         cut_rule=cl.loc["no-training: mean entropy 9/12 + exit disagreement", "cut_pct"], cut_router=cl.loc["router LR (stop/think/give-up)", "cut_pct"],
                         acc10_entropy=a10.loc["entropy-only (ThinkingViT)", "acc"], acc10_rule=a10.loc["no-training: mean entropy 9/12 + exit disagreement", "acc"],
                         acc10_router=a10.loc["router LR (stop/think/give-up)", "acc"]))
        print(pd.DataFrame(rows).round(3).to_string(index=False), flush=True)
pd.DataFrame(rows).to_csv(os.path.join(RT.OUT, "probe_sweep_flowers.csv"), index=False)

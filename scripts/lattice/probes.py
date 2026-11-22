# Phase 0 exit probes on cached features. One probe per node (resolution, pass, exit block):
# LayerNorm -> Linear on [CLS, patch-mean]. Trained on 80% of probe_train; temperature fitted on the other 20%.
# policy_cal, val and holdout are never used for fitting here. Outputs calibrated probabilities for every image.
# Usage: .venv/bin/python scripts/lattice/probes.py nette woof     Output: outputs/scratch/lattice/probs_<ds>.npz, outputs/results/lattice/probes_<ds>.csv
import os, sys, time, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

LOG = os.path.join(C.OUT, "probes.log"); DEV = "cuda"; GT = torch.logspace(-1, 1, 120)


def fit(X, y, seed=0, epochs=60, ncls=10):
    torch.manual_seed(seed); D = X.shape[1]; h = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, ncls)).to(DEV)
    o = torch.optim.AdamW(h.parameters(), lr=2e-3, weight_decay=5e-4); n = len(y); st = epochs * int(np.ceil(n / 256))
    s = torch.optim.lr_scheduler.OneCycleLR(o, max_lr=2e-3, total_steps=st, pct_start=.1)
    for _ in range(epochs):
        p = torch.randperm(n, device=DEV)
        for i in range(0, n, 256):
            b = p[i:i + 256]; l = F.cross_entropy(h(X[b]), y[b], label_smoothing=.05); o.zero_grad(set_to_none=True); l.backward(); o.step(); s.step()
    return h.eval()


def main(ds):
    out = os.path.join(C.CACHE, f"probs_{ds}.npz")
    if os.path.exists(out):
        C.log(LOG, ds, "exists, skipped"); return
    t0 = time.time(); A = np.load(os.path.join(C.CACHE, f"feats_{ds}.npz")); y = torch.from_numpy(A["y"]).to(DEV); sp = C.splits(ds)
    rng = np.random.default_rng(1); pt = sp["probe_train"][rng.permutation(len(sp["probe_train"]))]; k = int(.8 * len(pt)); tr, tc = np.sort(pt[:k]), np.sort(pt[k:])
    P = {}; rows = []
    for r in C.RES:
        for p in C.PASSES:
            for e in C.EXITS:
                X = torch.from_numpy(np.concatenate([A[f"{r}|{p}|{e}|cls"], A[f"{r}|{p}|{e}|mean"]], 1)).float().to(DEV)
                h = fit(X[tr], y[tr])
                with torch.no_grad():
                    z = h(X)
                    T = float(GT[torch.stack([F.cross_entropy(z[tc] / t, y[tc]) for t in GT]).argmin()])
                    pr = F.softmax(z / T, -1)
                P[f"{r}|{p}|{e}"] = pr.cpu().numpy().astype(np.float32)
                c = (pr.argmax(-1) == y).float().cpu().numpy()
                zs = (A[f"{r}|{p}|zs"].argmax(1) == A["y"]).astype(float) if e == 12 else np.full(len(c), np.nan)
                rows.append(dict(ds=ds, res=r, pass_=p, exit=e, T=T, **{f"acc_{s}": 100 * c[sp[s]].mean() for s in ("policy_cal", "val")},
                                 **{f"zeroshot_{s}": 100 * np.nanmean(zs[sp[s]]) for s in ("policy_cal", "val")}))
        C.log(LOG, ds, r, " ".join(f"{x['pass_']}@{x['exit']}:{x['acc_val']:.1f}" for x in rows if x["res"] == r))
    np.savez(out, y=A["y"], **P); pd.DataFrame(rows).to_csv(os.path.join(C.OUT, f"probes_{ds}.csv"), index=False)
    C.log(LOG, ds, f"saved in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    for ds in sys.argv[1:] or ["nette", "woof"]:
        main(ds)
    C.log(LOG, "PROBES DONE")

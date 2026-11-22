# Phase 1 exit probes on cached features (splits2: no evaluation image was in the backbone's training set).
# One probe per node (resolution, pass, exit block): LayerNorm -> Linear on [CLS, patch-mean], fitted on probe_train only.
# Temperature (one per node) fitted on cal, the same calibration split every method uses for its thresholds and order.
# holdout is never read for fitting. Every path, ours and ThinkingViT's, uses these same probes and temperatures.
# Usage: .venv/bin/python scripts/lattice/probes2.py woof flowers
# Output: outputs/scratch/lattice/probs2_<ds>.npz, outputs/results/lattice/probes2_<ds>.csv
import os, sys, time, numpy as np, pandas as pd, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
from probes import fit, GT

LOG = os.path.join(C.OUT, "probes2.log"); DEV = "cuda"


def main(ds, suf=""):
    """suf '_ft': features of the fine-tuned backbone (feats2_<ds>_ft.npz) -> probs2_<ds>_ft.npz."""
    out = os.path.join(C.CACHE, f"probs2_{ds}{suf}.npz")
    if os.path.exists(out):
        C.log(LOG, ds, "exists, skipped"); return
    src = os.path.join(C.CACHE, f"feats2_{ds}{suf}.npz"); src = src if os.path.exists(src) else os.path.join(C.CACHE, f"feats_{ds}.npz")
    t0 = time.time(); A = np.load(src); y = torch.from_numpy(A["y"]).long().to(DEV); sp = C.splits2(ds)
    tr, tc = sp["probe_train"], sp["cal"]; K = C.NCLS[ds]; P = {}; rows = []
    for r in C.RES:
        for p in C.PASSES:
            for e in C.EXITS:
                if f"{r}|{p}|{e}|cls" not in A.files:
                    continue
                X = torch.from_numpy(np.concatenate([A[f"{r}|{p}|{e}|cls"], A[f"{r}|{p}|{e}|mean"]], 1)).float().to(DEV)
                h = fit(X[tr], y[tr], ncls=K)
                with torch.no_grad():
                    z = h(X); T = float(GT[torch.stack([F.cross_entropy(z[tc] / t, y[tc]) for t in GT]).argmin()]); pr = F.softmax(z / T, -1)
                P[f"{r}|{p}|{e}"] = pr.cpu().numpy().astype(np.float32); c = (pr.argmax(-1) == y).float().cpu().numpy()
                rows.append(dict(ds=ds, res=r, pass_=p, exit=e, T=T, **{f"acc_{s}": 100 * c[sp[s]].mean() for s in sp if s != "holdout"}))
        C.log(LOG, ds, r, " ".join(f"{x['pass_']}@{x['exit']}:{x['acc_cal']:.1f}" for x in rows if x["res"] == r))
    np.savez(out, y=A["y"], **P); pd.DataFrame(rows).to_csv(os.path.join(C.OUT, f"probes2_{ds}{suf}.csv"), index=False)
    C.log(LOG, ds, f"saved in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    suf = "_ft" if "--ft" in sys.argv else ""
    for ds in [a for a in sys.argv[1:] if not a.startswith("--")] or ["woof", "flowers"]:
        main(ds, suf)
    C.log(LOG, "PROBES2 DONE")

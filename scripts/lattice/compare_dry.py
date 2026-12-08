# Environment check before the single holdout read: compares a fresh `holdout.py --dry` run (cal halves only; the holdout
# split is never indexed) with the reference dry run produced on the original machine. Passing means the clone, the data
# bundle and the Python environment reproduce the pipeline; it does NOT look at any holdout image.
# Usage: python scripts/lattice/compare_dry.py      (exit code 0 = PASS, 1 = FAIL)
import os, sys, numpy as np, pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
L = os.path.join(ROOT, "outputs", "results", "lattice")
NEW, REF = os.path.join(L, "holdout_dry"), os.path.join(L, "holdout_dry_reference")
# Frozen settings use cached probabilities, so they must match to float precision. Fine-tuned exit probes are re-fitted with
# torch, so CPU vs GPU and library versions can move them slightly: allow a small tolerance there.
TOL = {"frozen": 1e-6, "finetuned": 0.75}          # absolute, in the CSV's own units (accuracy points / % / energy units)
SPEC = {"primary.csv": (["ds", "setting", "cost", "batch", "metric", "comparison"], ["acc_fam", "acc_base", "energy_fam", "energy_base", "d"]),
        "risk.csv": (["ds", "setting", "S_half", "eps", "family"], ["acc", "realised_risk_pct", "stop9_pct", "think_pct", "energy_GPU_b1", "energy_CPU_b1"]),
        "info.csv": (["ds", "setting"], ["acc_exit9", "acc_exit12", "acc_round2", "fixes", "breaks"])}

ok = True
for f, (KEYS, COLS) in SPEC.items():
    a, b = os.path.join(NEW, f), os.path.join(REF, f)
    if not (os.path.exists(a) and os.path.exists(b)):
        print(f"MISSING {a if not os.path.exists(a) else b}"); ok = False; continue
    n, r = pd.read_csv(a), pd.read_csv(b)
    keys = [k for k in KEYS if k in n.columns and k in r.columns]
    m = r.merge(n, on=keys, suffixes=("_ref", "_new"), how="outer", indicator=True)
    if (m["_merge"] == "left_only").any():       # a reference row the new run did not produce
        print(f"{f}: {int((m['_merge'] == 'left_only').sum())} reference rows missing from the new run"); ok = False
    if (m["_merge"] == "right_only").any():      # e.g. DTD fine-tuned: its features were made after the reference run
        extra = m[m["_merge"] == "right_only"][["ds", "setting"]].drop_duplicates().values.tolist()
        print(f"{f}: new run has extra settings not in the reference (not compared, expected): {extra}")
    m = m[m["_merge"] == "both"]
    for c in [c for c in COLS if f"{c}_ref" in m.columns]:
        d = (m[f"{c}_ref"] - m[f"{c}_new"]).abs()
        for s, tol in TOL.items():
            sel = m["setting"] == s if "setting" in m.columns else np.ones(len(m), bool)
            worst = d[sel].max() if sel.any() else 0.
            if worst > tol or np.isnan(worst):
                print(f"{f} {s} {c}: max |diff| {worst:.4g} > {tol}"); ok = False
            else:
                print(f"{f} {s:9s} {c:11s} max |diff| {worst:.2e}  ok")
print("PASS: environment reproduces the reference dry run" if ok else "FAIL: do NOT run the holdout; send this output to Stavan")
sys.exit(0 if ok else 1)

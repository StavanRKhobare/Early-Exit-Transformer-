# Merges holdout parts into the final result folder, redoing Holm over the UNION of tests exactly as holdout.main() would
# for a single run with all settings (PREREG_HOLDOUT.md: "Holm correction covers every primary test"; see
# PREREG_ADDENDUM_EXECUTION.md). Every setting is seeded on its own inside holdout.run(), so per-test numbers do not depend
# on which settings ran together; only the Holm columns do, and they are recomputed here.
# Usage: python scripts/lattice/holdout_merge.py <out_dir> <part_dir> [<part_dir> ...]    (dirs relative to outputs/results/lattice)
import os, sys, json, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv, ARGS = sys.argv[:1], sys.argv[1:]                     # holdout reads sys.argv at import (--dry flag)
import common as C, holdout as H

HOLM_COLS = ["p_holm", "reject_holm", "holm_level", "ci_holm_lo", "ci_holm_hi"]


def main(out, parts):
    out_dir = os.path.join(C.OUT, out); os.makedirs(out_dir, exist_ok=True); metas = []
    tabs = {k: [] for k in ("primary", "secondary", "fronts", "risk", "info")}
    for p in parts:
        d = os.path.join(C.OUT, p); m = json.load(open(os.path.join(d, "meta.json")))
        metas.append(dict(part=p, **m))
        for k in tabs:
            f = os.path.join(d, f"{k}.csv")
            if os.path.exists(f) and os.path.getsize(f) > 1:
                tabs[k].append(pd.read_csv(f))
    seen = [tuple(s) for m in metas for s in m["settings"]]
    assert len(seen) == len(set(seen)), f"a setting appears in more than one part: {seen}"
    P = pd.concat(tabs["primary"], ignore_index=True).drop(columns=HOLM_COLS, errors="ignore")
    Pt = H.holm(P[P.p.notna()]); P = pd.concat([Pt, P[P.p.isna()]])
    Sd = pd.concat(tabs["secondary"], ignore_index=True).drop(columns=HOLM_COLS, errors="ignore")
    inh = Sd.tested.isin(["energy", "accuracy", "auroc"]) & Sd.p.notna() & (Sd.get("note", pd.Series("", index=Sd.index)).fillna("") == "")
    Sd = pd.concat([H.holm(Sd[inh]), Sd[~inh]])
    for nm, df in (("primary", P), ("secondary", Sd)):
        df.to_csv(os.path.join(out_dir, f"{nm}.csv"), index=False)
    for nm in ("fronts", "risk", "info"):
        pd.concat(tabs[nm], ignore_index=True).to_csv(os.path.join(out_dir, f"{nm}.csv"), index=False)
    json.dump(dict(dry=metas[0]["dry"], settings=[list(s) for s in seen], n_primary_tests=int(len(Pt)), n_secondary_holm=int(inh.sum()),
                   costs=metas[0]["costs"], merged_from=[m["part"] for m in metas]),
              open(os.path.join(out_dir, "meta.json"), "w"), indent=1, default=float)
    print(f"merged {parts} -> {out}: {len(seen)} settings, {len(Pt)} primary tests, {int(inh.sum())} secondary Holm tests")


if __name__ == "__main__":
    if len(ARGS) < 2:
        sys.exit(__doc__ or "usage: holdout_merge.py <out_dir> <part_dir> [<part_dir> ...]")
    main(ARGS[0], ARGS[1:])

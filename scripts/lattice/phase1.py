# Phase 1: escalation order on a frozen ThinkingViT, selected per hardware regime by measured energy, evaluated once on a
# contamination-free holdout against ThinkingViT's own path under an identical procedure.
#
# Candidates. A fixed escalation order is a priority list over the moves {D deeper, W wider (token recycling), R next
# resolution, R2 128->224, RW diagonal} plus a start resolution (w3 at 128, 160 or 224, exit 6). Under a priority list each
# node has exactly one move, so an order is a chain of nodes; the 120 orders x 3 starts collapse to a few dozen distinct
# chains. ThinkingViT's path with our exits (224 w3 exits 6/9/12 -> w6r exits 6/9/12) is one of these chains.
# Baselines (not candidates): ThinkingViT native = 224 w3 end -> 224 w6r end (its two exits only).
#
# Identical for every path (ours and ThinkingViT's): the same exit probes and per-node temperatures (probes2.py: fitted
# on probe_train, temperature on cal), the same stopping rule (stop when normalised entropy < tau, one tau shared by all
# exits of the path, 46-value grid), the same selection rule (on cal only: at budget B, the tau with the highest cal
# accuracy whose cal mean energy <= B x the regime's w6@224 energy; ties -> lower energy), and the same cost model.
# Ours additionally selects the chain with the same rule (max cal accuracy at energy <= B) over all candidates.
# Iso-accuracy: for ThinkingViT's selected point at B, our cheapest (chain, tau) on cal whose cal accuracy >= ThinkingViT's.
#
# Regimes: GPU (NVML) and CPU (RAPL package), each at batch 1 (per image) and batch 32 (grouped sub-batches: within a batch,
# images doing the same computation run together, costed at the measured per-call energy for that group size; the last
# batch of a split is smaller). Order selection and thresholds are chosen separately per regime.
# Holdout: read once, only for the (chain, tau) points selected on cal. Paired bootstrap over holdout images (2,000).
# Usage: .venv/bin/python scripts/lattice/phase1.py [--dry] woof flowers
#   --dry: development run on cal only with the Phase 0 GPU table and MAC counts standing in for CPU; holdout not read.
import os, sys, itertools, json, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
from phase0 import NODES, NI, MOVES, TAU, Lattice, simulate, dest, entry_ops, ops_cost, mac_table

DRY = "--dry" in sys.argv; NB = 2000
OUT = os.path.join(C.CACHE, "phase1_dry") if DRY else os.path.join(C.OUT, "phase1"); os.makedirs(OUT, exist_ok=True)
LOG = os.path.join(OUT, "phase1.log")
BUDGETS = (0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6)     # fixed after the cal-only dry run (accuracy saturates by ~0.35); holdout unread
REGIMES = {"GPU b1": ("gpu", 1), "GPU b32": ("gpu", 32), "CPU b1": ("cpu", 1), "CPU b32": ("cpu", 32)}
TV_NATIVE = ((224, "w3", 12), (224, "w6r", 12))


def load_tab(f):
    c = pd.read_csv(f).groupby(["op", "batch"]).J_call.median().reset_index(); tab = {}
    for op, g in c.groupby("op"):
        b, j = g.batch.values.astype(float), g.J_call.values
        tab[op] = np.exp(np.interp(np.log(np.arange(1, 33)), np.log(b), np.log(j)))
    return tab


def tables():
    if DRY:
        return {"gpu": load_tab(os.path.join(C.OUT, "costs_gpu_fp32.csv")), "cpu": mac_table()}
    return {d: load_tab(os.path.join(C.OUT, f"costs2_{d}_fp32.csv")) for d in ("gpu", "cpu")}


def chain(start, order):
    n, out = start, [start]
    while True:
        m = next((m for m in order if dest(n, m) is not None), None)
        if m is None:
            return tuple(out)
        n = dest(n, m); out.append(n)


def describe(ch):
    parts = []
    for r, p, e in ch:
        if parts and parts[-1][0] == (r, p):
            parts[-1][1].append(e)
        else:
            parts.append(((r, p), [e]))
    return " > ".join(f"{p}@{r}[{','.join(map(str, es))}]" for (r, p), es in parts)


def candidates():
    cands = {}
    for r in C.RES:
        for o in itertools.permutations(MOVES):
            cands.setdefault(chain((r, "w3", 6), o), []).append(f"{r}:{'+'.join(o)}")
    return cands


def grouped(log, LT, B=32, reps=5):
    n = len(log); out = np.zeros(n); bid = np.arange(n) // B
    for rep in range(reps):
        perm = np.random.default_rng(rep).permutation(n); Lp = log[perm]
        for t in range(Lp.shape[1]):
            k = Lp[:, t]; m = k >= 0
            if not m.any():
                break
            _, inv, cnt = np.unique(bid[m] * len(LT.ops) + k[m], return_inverse=True, return_counts=True)
            g = cnt[inv]; out[perm[m]] += LT.cg[k[m], g - 1] / g
    return out / reps


class Evaluator:
    """Simulates a chain at one tau on a set of images; returns correctness and per-image energy (fraction of the regime's
    w6@224 energy per image) in every regime. Results are cached."""
    def __init__(s, D, idx, LTs, refs):
        s.D, s.idx, s.LT, s.ref, s.cache = D, idx, LTs, refs, {}

    def __call__(s, ch, ti):
        if (ch, ti) not in s.cache:
            r = simulate(s.D, s.LT["gpu"], s.idx, TAU[ti], None, ch[0], False, list(ch)); L = r["log"]; m = L >= 0; c = {}
            for name, (dev, b) in REGIMES.items():
                LT = s.LT[dev]
                c[name] = (np.where(m, LT.c1[np.where(m, L, 0)], 0).sum(1) if b == 1 else grouped(L, LT, b)) / s.ref[name]
            s.cache[(ch, ti)] = (r["cor"], c)
        return s.cache[(ch, ti)]


def load(ds):
    P = np.load(os.path.join(C.CACHE, f"probs2_{ds}.npz"))
    return dict(y=P["y"], prob=np.stack([P[f"{r}|{p}|{e}"] for r, p, e in NODES]), sp=C.splits2(ds))


def pick(points, B):
    """points: list of (key, cost, acc). Highest acc with cost <= B, ties -> lower cost. None if infeasible."""
    f = [p for p in points if p[1] <= B + 1e-12]
    return max(f, key=lambda p: (round(p[2], 9), -p[1])) if f else None


def boot(a, b, n, rng):
    """Paired bootstrap: (cor_a, cost_a), (cor_b, cost_b) -> dict with acc diff (points) and energy ratio a/b, 95% CIs, p."""
    (ca, ea), (cb, eb) = a, b; ix = rng.integers(0, n, (NB, n))
    d = 100 * (ca[ix].mean(1) - cb[ix].mean(1)); q = ea[ix].mean(1) / eb[ix].mean(1)
    p = min(1., 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return dict(d_acc=100 * (ca.mean() - cb.mean()), d_lo=np.percentile(d, 2.5), d_hi=np.percentile(d, 97.5), p_acc=p,
                e_ratio=ea.mean() / eb.mean(), e_lo=np.percentile(q, 2.5), e_hi=np.percentile(q, 97.5))


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0.
    for k, i in enumerate(o):
        run = max(run, min(1., (len(p) - k) * p[i])); adj[i] = run
    return adj


def run(ds, tabs):
    t0 = time.time(); D = load(ds); sp = D["sp"]; LTs = {d: Lattice(t, t) for d, t in tabs.items()}
    refs = {name: ops_cost(entry_ops((224, "w6", 12)), tabs[dev], b) / b for name, (dev, b) in REGIMES.items()}
    cands = candidates(); chains = list(cands); tve = chain((224, "w3", 6), ("D", "W", "R", "R2", "RW")); assert tve in cands
    Ecal = Evaluator(D, sp["cal"], LTs, refs)
    # ---- everything on cal
    pts = {}                                     # (chain, regime) -> list of ((chain, ti), cost, acc) on cal
    for ch in chains + [TV_NATIVE]:
        for ti in range(len(TAU)):
            cor, c = Ecal(ch, ti)
            for reg in REGIMES:
                pts.setdefault((ch, reg), []).append(((ch, ti), c[reg].mean(), 100 * cor.mean()))
    C.log(LOG, ds, f"{len(chains)} distinct chains from {sum(map(len, cands.values()))} (order, start) pairs; cal simulated in {time.time() - t0:.0f}s")
    curves = [dict(ds=ds, chain=describe(k[0]), tau=TAU[k[1]], regime=reg, cost=c, acc=a) for (ch, reg), P in pts.items() for k, c, a in P]
    pd.DataFrame(curves).to_csv(os.path.join(OUT, f"cal_curves_{ds}.csv"), index=False)
    sel, rank = {}, []
    for reg in REGIMES:
        allp = [p for ch in chains for p in pts[(ch, reg)]]
        for B in BUDGETS:
            sel[("ours", reg, B)] = pick(allp, B); sel[("tv_native", reg, B)] = pick(pts[(TV_NATIVE, reg)], B); sel[("tv_exits", reg, B)] = pick(pts[(tve, reg)], B)
            best_per_chain = sorted((x for x in (pick(pts[(ch, reg)], B) for ch in chains) if x), key=lambda p: (-p[2], p[1]))
            for k, (key, c, a) in enumerate(best_per_chain[:5]):
                rank.append(dict(ds=ds, regime=reg, budget=B, rank=k + 1, chain=describe(key[0]), orders=" ".join(cands[key[0]][:3]), cal_acc=a, cal_cost=c))
            tvp = sel[("tv_native", reg, B)]
            if tvp:                              # iso-accuracy: cheapest of ours reaching ThinkingViT's cal accuracy
                ok = [p for p in allp if p[2] >= tvp[2] - 1e-9]; sel[("ours_iso", reg, B)] = min(ok, key=lambda p: (p[1], -p[2])) if ok else None
    pd.DataFrame(rank).to_csv(os.path.join(OUT, f"cal_top_chains_{ds}.csv"), index=False)
    if DRY:
        C.log(LOG, ds, "dry run: holdout not read"); return sel, rank
    # ---- holdout, read once, only for points selected on cal
    Eh = Evaluator(D, sp["holdout"], LTs, refs); n = len(sp["holdout"]); rng = np.random.default_rng(1)
    H = lambda key, reg: (Eh(*key)[0], Eh(*key)[1][reg])
    rows = []
    for reg in REGIMES:
        for B in BUDGETS:
            o, tn, te = sel[("ours", reg, B)], sel[("tv_native", reg, B)], sel[("tv_exits", reg, B)]
            base = dict(ds=ds, regime=reg, budget=B, ours_chain=describe(o[0][0]) if o else None, ours_tau=TAU[o[0][1]] if o else None,
                        ours_cal_acc=o[2] if o else None, ours_cal_cost=o[1] if o else None)
            if o:
                co, eo = H(o[0], reg); base.update(ours_hold_acc=100 * co.mean(), ours_hold_cost=eo.mean())
            for nm, t in (("tv_native", tn), ("tv_exits", te)):
                r = dict(base, comparison=f"ours vs {nm} (iso-energy)", base_tau=TAU[t[0][1]] if t else None, base_cal_acc=t[2] if t else None, base_cal_cost=t[1] if t else None)
                if o and t:
                    cb, eb = H(t[0], reg); r.update(base_hold_acc=100 * cb.mean(), base_hold_cost=eb.mean(), **boot((co, eo), (cb, eb), n, rng))
                rows.append(r)
            iso = sel.get(("ours_iso", reg, B))
            if iso and tn:
                ci, ei = H(iso[0], reg); cb, eb = H(tn[0], reg)
                rows.append(dict(ds=ds, regime=reg, budget=B, comparison="ours vs tv_native (iso-accuracy)", ours_chain=describe(iso[0][0]), ours_tau=TAU[iso[0][1]],
                                 ours_cal_acc=iso[2], ours_cal_cost=iso[1], ours_hold_acc=100 * ci.mean(), ours_hold_cost=ei.mean(), base_tau=TAU[tn[0][1]],
                                 base_cal_acc=tn[2], base_cal_cost=tn[1], base_hold_acc=100 * cb.mean(), base_hold_cost=eb.mean(), **boot((ci, ei), (cb, eb), n, rng)))
    R = pd.DataFrame(rows)
    for comp in R.comparison.unique():           # Holm over all (regime, budget) tests of a comparison family, per dataset
        m = (R.comparison == comp) & R.p_acc.notna(); R.loc[m, "p_holm"] = holm(R.loc[m, "p_acc"])
    R.to_csv(os.path.join(OUT, f"holdout_vs_thinkingvit_{ds}.csv"), index=False)
    # ---- cross-regime transfer: the order selected for regime s, used in regime r (tau re-tuned on cal under r's costs)
    X = []
    for B in BUDGETS:
        for r in REGIMES:
            own = sel[("ours", r, B)]
            if not own:
                continue
            co, eo = H(own[0], r)
            for s in REGIMES:
                src = sel[("ours", s, B)]
                if not src:
                    continue
                ch = src[0][0]; same = ch == own[0][0]; P = pts[(ch, r)]
                a = pick(P, B); ok = [p for p in P if p[2] >= own[2] - 1e-9]; iso = min(ok, key=lambda p: (p[1], -p[2])) if ok else None
                row = dict(ds=ds, budget=B, eval_regime=r, order_from=s, same_chain=same, chain=describe(ch))
                if a:
                    ca, ea = H(a[0], r); b = boot((ca, ea), (co, eo), n, rng)
                    row.update(acc_penalty=-b["d_acc"], acc_pen_lo=-b["d_hi"], acc_pen_hi=-b["d_lo"], energy_ratio_isoE=b["e_ratio"])
                if iso:
                    ci, ei = H(iso[0], r); b = boot((ci, ei), (co, eo), n, rng)
                    row.update(iso_energy_penalty_pct=100 * (b["e_ratio"] - 1), iso_pen_lo=100 * (b["e_lo"] - 1), iso_pen_hi=100 * (b["e_hi"] - 1), iso_acc_diff=b["d_acc"])
                X.append(row)
    pd.DataFrame(X).to_csv(os.path.join(OUT, f"holdout_transfer_{ds}.csv"), index=False)
    C.log(LOG, ds, f"holdout evaluated ({len(Eh.cache)} points) in {time.time() - t0:.0f}s")
    return R, X


def contamination(ds="woof"):
    """How much training-set contamination flatters accuracy and confidence: clean (ImageNet-val) cal images vs
    ImageNet-train-origin images of the official val split. Same probes. holdout not read."""
    D = load(ds); sp = D["sp"]; A = np.load(os.path.join(C.CACHE, f"feats_{ds}.npz")); y = D["y"]; out = []
    for n in [(128, "w3", 6), (128, "w3", 12), (224, "w3", 12), (224, "w6r", 12), (224, "w6", 12)]:
        q = D["prob"][NI[n]]
        for s in ("cal", "contam_eval"):
            i = sp[s]; zs = A[f"{n[0]}|{n[1]}|zs"][i].argmax(1) == y[i] if n[2] == 12 else np.full(len(i), np.nan)
            out.append(dict(node=f"{n[1]}@{n[0]} exit {n[2]}", split="clean (ImageNet val)" if s == "cal" else "contaminated (ImageNet train)", n=len(i),
                            probe_acc=100 * (q[i].argmax(1) == y[i]).mean(), mean_max_prob=q[i].max(1).mean(), zeroshot_acc=100 * np.nanmean(zs) if n[2] == 12 else np.nan))
    pd.DataFrame(out).to_csv(os.path.join(OUT, f"contamination_{ds}.csv"), index=False)
    return pd.DataFrame(out)


if __name__ == "__main__":
    tabs = tables(); DSS = [a for a in sys.argv[1:] if a in C.DATASETS] or ["woof", "flowers"]
    if not DRY:
        for d, t in tabs.items():
            add = " ".join(f"{r}{w}b{b}:{(t[f'embed|{r}|{w}'][b - 1] + 4 * t[f'seg|{r}|{w}'][b - 1]) / t[f'full|{r}|{w}'][b - 1]:.2f}" for r in C.RES for w in ("w3", "w6") for b in (1, 32))
            C.log(LOG, d, "additivity sum/full", add)
    for ds in DSS:
        run(ds, tabs)
    if "woof" in DSS:
        print(contamination().round(2).to_string(index=False))
    C.log(LOG, "PHASE1 DONE")

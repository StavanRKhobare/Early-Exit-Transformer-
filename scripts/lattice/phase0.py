# Phase 0 premise test: does choosing WHICH compute axis to escalate per image beat the best fixed escalation path,
# at matched MEASURED cost, on held-out data?
#
# Lattice: nodes (resolution r in {128,160,224}, pass p in {w3, w6r, w6}, exit e in {6,9,12}); predictions are the
# calibrated exit probes (probes.py) on the frozen ThinkingViT. Moves from a node:
#   D  deeper: (r,p,e) -> (r,p,e+3), continues the same forward pass
#   W  wider:  (r,w3,e) -> (r,w6r,6), finishes the w3 pass, then ThinkingViT token recycling into the 6-head pass
#   R  higher resolution: -> (next r, same width, 6), a fresh pass (w6r becomes w6: recycling needs equal token counts)
#   RW higher resolution and wider together: (r,w3,e) -> (next r, w6, 6), fresh (the ProgResViT-style diagonal move)
# Every policy uses the same stopping rule: stop when normalised entropy of the current prediction < tau.
# Fixed paths: every priority order over {D,W,R,RW} from (128,w3,6), plus ThinkingViT (224 w3 -> 224 w6r, no inner
# exits) and a ProgResViT-like path (128 w3 -> 224 w6, fresh). Learned policy: per (node, move), a logistic regression
# predicts whether the move's destination is correct from cheap signals at the current node; take the move with the
# largest predicted gain per joule.
#
# Data: policy models and the choice of the best fixed path use policy_cal; every reported number is on val.
# holdout is never read. Costs: measured fp32 GPU table (costs.py): batch 1 per image, and batch 32 with grouped
# sub-batches (images in a batch that take the same move from the same node run together; group cost from the
# measured per-call cost at that group size). MACs are reported only for reference.
# Pre-registered decision (Imagewoof): mean accuracy difference (policy - best fixed path) over budgets 30-70% of the
# w6@224 reference cost; GO if its bootstrap 95% CI excludes zero at batch 1 AND the difference stays > 0 at batch 32.
# Usage: .venv/bin/python scripts/lattice/phase0.py [--costs quick]
import os, sys, itertools, json, time, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

LOG = os.path.join(C.OUT, "phase0.log"); NB = 1000; RNG = np.random.default_rng(0)
COSTF = os.path.join(C.OUT, "costs_gpu_fp32_quick.csv" if "--costs" in sys.argv and sys.argv[sys.argv.index("--costs") + 1] == "quick" else "costs_gpu_fp32.csv")
TAU = np.r_[0, np.geomspace(1e-3, 1, 45)]
NODES = [(r, p, e) for r in C.RES for p in ("w3", "w6r", "w6") for e in C.EXITS]; NI = {n: i for i, n in enumerate(NODES)}
MOVES = ("D", "W", "R", "R2", "RW"); WOP = {"w3": "w3", "w6": "w6", "w6r": "w6"}
NEXT_R = {128: 160, 160: 224}; NEXT2_R = {128: 224}
LAMBDAS = (None, 0., .02, .05, .1, .2, .5, 1.)      # None = gain per joule; else maximise P(correct) - lambda * cost / ref


# ---------------------------------------------------------------- lattice structure and costs
def dest(n, m):
    r, p, e = n
    if m == "D":
        return (r, p, e + 3) if e < 12 else None
    if m == "W":
        return (r, "w6r", 6) if p == "w3" else None
    if m == "R":       # higher resolution at the same width (a recycled pass moves up as w3 then recycling)
        return (NEXT_R[r], p, 6) if (r in NEXT_R and p != "w6") else None
    if m == "R2":
        return (NEXT2_R[r], p, 6) if (r in NEXT2_R and p != "w6") else None
    if m == "RW":      # higher resolution and wider together (diagonal)
        return (NEXT_R[r], "w6r", 6) if (p == "w3" and r in NEXT_R) else None


def entry_ops(n):
    r, p, e = n
    if p == "w6r":
        return [(f"embed|{r}|w3", 1), (f"seg|{r}|w3", 4), (f"embed|{r}|w6", 1), (f"recycle|{r}", 1), (f"seg|{r}|w6", e // 3)]
    return [(f"embed|{r}|{p}", 1), (f"seg|{r}|{p}", e // 3)]


def move_ops(a, b):
    """Operations needed to go from node a (already computed) to node b."""
    if a is None:
        return entry_ops(b)
    (ra, pa, ea), (rb, pb, eb) = a, b
    if ra == rb and pa == pb:
        return [(f"seg|{ra}|{WOP[pa]}", (eb - ea) // 3)]
    if ra == rb and pa == "w3" and pb == "w6r":
        return ([(f"seg|{ra}|w3", (12 - ea) // 3)] if ea < 12 else []) + [(f"embed|{ra}|w6", 1), (f"recycle|{ra}", 1), (f"seg|{ra}|w6", eb // 3)]
    return entry_ops(b)


def load_costs():
    c = pd.read_csv(COSTF); c = c.groupby(["op", "batch"]).J_call.median().reset_index()
    tab = {}
    for op, g in c.groupby("op"):
        b, j = g.batch.values.astype(float), g.J_call.values
        tab[op] = np.exp(np.interp(np.log(np.arange(1, 33)), np.log(b), np.log(j)))      # log-log interpolation, index g-1
    return tab


def mac_table():
    t = {}
    for r in C.RES:
        n = (r // 16) ** 2 + 1
        for w, D in (("w3", 192), ("w6", 384)):
            t[f"embed|{r}|{w}"] = (n - 1) * 768 * D; t[f"seg|{r}|{w}"] = 3 * (12 * n * D * D + 2 * n * n * D) + 2 * D * 10
        t[f"recycle|{r}"] = n * 192 * 384
    return {k: np.full(32, float(v)) * np.arange(1, 33) for k, v in t.items()}    # per call = per image x batch


def ops_cost(ops, tab, g=1):
    return sum(k * tab[o][g - 1] for o, k in ops)


# ---------------------------------------------------------------- data
def H(p):
    return -(p * np.log(np.clip(p, 1e-12, 1))).sum(-1) / np.log(p.shape[-1])


def load(ds):
    P = np.load(os.path.join(C.CACHE, f"probs_{ds}.npz")); A = np.load(os.path.join(C.CACHE, f"feats_{ds}.npz"))
    y = P["y"]; prob = np.stack([P[f"{r}|{p}|{e}"] for r, p, e in NODES])          # (nodes, N, 10)
    cor = prob.argmax(-1) == y[None]; ent = H(prob)
    img = np.stack([A["img|dl128"], A["img|dl160"], np.log(A["img|lap"] + 1e-8)], 1)
    tok = np.stack([A[f"{r}|{p}|{e}|tokstd"].astype(np.float32) for r, p, e in NODES])
    return dict(y=y, prob=prob, cor=cor, ent=ent, img=img, tok=tok, sp=C.splits(ds))


def signals(D, ni, idx):
    r, p, e = NODES[ni]; q = D["prob"][ni][idx]; s = np.sort(q, 1)
    top = np.argsort(-q, 1); oh1 = np.eye(10)[top[:, 0]]; oh2 = np.eye(10)[top[:, 1]]
    if e > 6:
        qp = D["prob"][NI[(r, p, e - 3)]][idx]; kl = (qp * (np.log(np.clip(qp, 1e-12, 1)) - np.log(np.clip(q, 1e-12, 1)))).sum(1)
        prev = np.stack([kl, (qp.argmax(1) != q.argmax(1)).astype(float), H(qp)], 1)
    else:
        prev = np.zeros((len(idx), 3))
    return np.c_[H(q), s[:, -1], s[:, -1] - s[:, -2], oh1, oh2, prev, D["tok"][ni][idx], D["img"][idx]]


def target(n, m):
    """Node whose correctness a move is judged by: the end (exit 12) of the pass the move leads into."""
    if m == "stay":
        return n
    b = dest(n, m)
    return None if b is None else (b[0], b[1], 12)


class Policy:
    """Per (node, move): P(correct at the end of the pass the move leads into | signals at node), and
    P(current node correct). Fitted on the images idx."""
    def __init__(s, D, idx):
        s.m = {}
        for ni, n in enumerate(NODES):
            X = signals(D, ni, idx); sc = StandardScaler().fit(X); Xs = sc.transform(X)
            for m in ("stay",) + MOVES:
                b = target(n, m)
                if b is None:
                    continue
                t = D["cor"][NI[b]][idx]
                if t.all() or (~t).all():
                    s.m[(ni, m)] = (sc, float(t.mean())); continue
                s.m[(ni, m)] = (sc, LogisticRegression(C=0.5, max_iter=3000).fit(Xs, t))

    def predict(s, D, idx):
        """Returns dict (node, move) -> predicted P(correct) for the images idx."""
        out = {}
        for ni in range(len(NODES)):
            X = signals(D, ni, idx)
            for m in ("stay",) + MOVES:
                if (ni, m) not in s.m:
                    continue
                sc, lr = s.m[(ni, m)]
                out[(ni, m)] = np.full(len(idx), lr) if isinstance(lr, float) else lr.predict_proba(sc.transform(X))[:, 1]
        return out


# ---------------------------------------------------------------- simulation (vectorised)
class Lattice:
    """Precomputed transition and cost tables. Keys index every (from node, to node) computation, plus entries."""
    def __init__(s, tab1, tab32):
        K = len(NODES); s.dest = np.full((K, len(MOVES)), -1)
        for i, n in enumerate(NODES):
            for j, m in enumerate(MOVES):
                b = dest(n, m); s.dest[i, j] = -1 if b is None else NI[b]
        s.passid = np.array([C.RES.index(r) * 3 + ("w3", "w6r", "w6").index(p) for r, p, e in NODES])
        s.ops = [entry_ops(n) for n in NODES]                      # key k < K: entry into node k from nothing
        s.key = np.full((K, K), -1)
        for a in range(K):
            for b in range(K):
                s.key[a, b] = len(s.ops); s.ops.append(move_ops(NODES[a], NODES[b]))
        s.c1 = np.array([ops_cost(o, tab1) for o in s.ops])
        s.cg = np.array([[ops_cost(o, tab32, g) for g in range(1, 33)] for o in s.ops])    # (keys, 32) per call at group size g


def simulate(D, LT, idx, tau, chooser, start, fuse=False, path=None):
    """Runs every image in idx under one policy and threshold. chooser(node_array, positions) -> move index array.
    Returns correctness, batch-1 cost per image and the key log (images x steps, -1 = finished) for grouped costs."""
    n = len(idx); node = np.full(n, NI[start]); alive = np.ones(n, bool); cost = np.full(n, LT.c1[NI[start]])
    logs = [np.full(n, NI[start])]; acc = np.zeros((n, 10)); cnt = np.zeros(n); pred = np.zeros(n, int); step = 0
    terminal = (LT.dest < 0).all(1)
    while alive.any():
        q = D["prob"][node, idx]
        qf = (acc + q) / (cnt + 1)[:, None] if fuse else q
        stop = alive & (H(qf) < tau)
        stop |= alive & ((step >= len(path) - 1) if path is not None else terminal[node])
        pred[stop] = qf[stop].argmax(1); alive &= ~stop
        if not alive.any():
            break
        a = np.where(alive)[0]; step += 1; L = np.full(n, -1)
        nb = np.full(len(a), NI[path[step]]) if path is not None else LT.dest[node[a], chooser(node[a], a)]
        k = LT.key[node[a], nb]; L[a] = k; cost[a] += LT.c1[k]
        if fuse:
            newp = LT.passid[nb] != LT.passid[node[a]]; acc[a[newp]] += q[a[newp]]; cnt[a[newp]] += 1
        node[a] = nb; logs.append(L)
    return dict(cor=pred == D["y"][idx], cost1=cost, log=np.stack(logs, 1))


def batch_cost(res, LT, B=32, reps=3):
    """Per-image cost under grouped sub-batch execution: within each batch of B images, at each step, images doing the
    same computation (same key) form one sub-batch, costed at the measured per-call cost for that group size."""
    L = res["log"]; n = len(L); out = np.zeros(n); usable = (n // B) * B; ng = []
    for rep in range(reps):
        perm = np.random.default_rng(rep).permutation(n)[:usable]; bid = np.arange(usable) // B; Lp = L[perm]
        for t in range(L.shape[1]):
            k = Lp[:, t]; m = k >= 0
            if not m.any():
                break
            code = bid[m] * len(LT.ops) + k[m]; u, inv, cnt = np.unique(code, return_inverse=True, return_counts=True)
            g = cnt[inv]; out[perm[m]] += LT.cg[k[m], g - 1] / g; ng.append(len(u) / (bid[m].max() + 1))
    seen = np.zeros(n); seen[np.random.default_rng(0).permutation(n)[:usable]] = 1
    return out / reps, float(np.mean(ng)) if ng else 0.


def priority(order):
    first = np.array([next((MOVES.index(m) for m in order if dest(nn, m) is not None), 0) for nn in NODES])
    return lambda nodes, a: first[nodes]


def learned(pred, LT, lam, ref):
    """lam None: move with the largest predicted gain in P(correct) per joule; otherwise the move maximising
    P(correct at pass end) - lam * (cost to reach the pass end) / ref. Costs are batch-1 measured costs."""
    K = len(NODES); n = len(pred[(0, "stay")]); S = np.full((K, len(MOVES), n), -np.inf)
    for k in range(K):
        for j, m in enumerate(MOVES):
            t = target(NODES[k], m)
            if t is None or (k, m) not in pred:
                continue
            c = LT.c1[LT.key[k, NI[t]]]
            S[k, j] = (pred[(k, m)] - pred[(k, "stay")]) / c if lam is None else pred[(k, m)] - lam * c / ref
    best = S.argmax(1)                                              # (K, n)
    return lambda nodes, a: best[nodes, a]


def crossfit(D, idx, folds=5):
    """Out-of-fold policy predictions on idx (so the cost trade-off can be chosen on policy_cal without leakage)."""
    out = {}; f = np.random.default_rng(5).permutation(len(idx)) % folds
    for k in range(folds):
        tr, te = idx[f != k], np.where(f == k)[0]; P = Policy(D, tr).predict(D, idx[te])
        for key, v in P.items():
            out.setdefault(key, np.zeros(len(idx)))[te] = v
    return out


def curve(res_by_tau, key):
    c = np.array([r[key].mean() for r in res_by_tau]); a = np.array([100 * r["cor"].mean() for r in res_by_tau])
    return c, a


def acc_at(c, a, budgets):
    """Best accuracy reachable at cost <= budget (upper envelope of the curve, step interpolation)."""
    o = np.argsort(c); c, a = c[o], np.maximum.accumulate(a[o])
    return np.array([a[c <= b].max() if (c <= b).any() else np.nan for b in budgets])


# ---------------------------------------------------------------- main
def run(ds, tab1, tab32, macs):
    D = load(ds); cal, val = D["sp"]["policy_cal"], D["sp"]["val"]; t0 = time.time()
    ref = ops_cost(entry_ops((224, "w6", 12)), tab1); ref32 = ops_cost(entry_ops((224, "w6", 12)), tab32, 32) / 32
    refacc = {s: 100 * D["cor"][NI[(224, "w6", 12)]][D["sp"][s]].mean() for s in ("policy_cal", "val")}
    refacc_r = {s: 100 * D["cor"][NI[(224, "w6r", 12)]][D["sp"][s]].mean() for s in ("policy_cal", "val")}
    LT = Lattice(tab1, tab32); pol = Policy(D, cal); P_val = pol.predict(D, val); P_cal = crossfit(D, cal)
    fixed = {"+".join(o): dict(chooser=priority(o)) for o in itertools.permutations(MOVES)}
    fixed["ThinkingViT 224 w3->w6r"] = dict(path=[(224, "w3", 12), (224, "w6r", 12)])
    fixed["diagonal 128 w3->224 w6r"] = dict(path=[(128, "w3", 12), (224, "w6r", 12)])
    fixed["ProgResViT-like 128 w3->224 w6 (fresh)"] = dict(path=[(128, "w3", 12), (224, "w6", 12)])
    fixed["static w6@224"] = dict(path=[(224, "w6", 12)]); fixed["static w3@224"] = dict(path=[(224, "w3", 12)])
    fixed["static ThinkingViT full (w3+w6r@224)"] = dict(path=[(224, "w6r", 12)])
    rows = []; curves = {}
    budgets = np.linspace(.2, 1.0, 17)
    for fuse in (False, True):
        for split, idx in (("policy_cal", cal), ("val", val)):
            meth = dict(fixed); PP = P_val if split == "val" else P_cal
            for lam in LAMBDAS:
                meth[f"POLICY lam={lam}"] = dict(chooser=learned(PP, LT, lam, ref))
            for name, spec in meth.items():
                start = spec["path"][0] if "path" in spec else (128, "w3", 6)
                R = [simulate(D, LT, idx, t, spec.get("chooser"), start, fuse, spec.get("path")) for t in TAU]
                c1, a = curve(R, "cost1"); BC = [batch_cost(r, LT) for r in R]
                c32 = np.array([b[0].mean() for b in BC]); ngr = np.array([b[1] for b in BC])
                curves[(fuse, split, name)] = dict(c1=c1 / ref, c32=c32 / ref32, acc=a, cor=np.stack([r["cor"] for r in R]), k1=np.stack([r["cost1"] for r in R]) / ref)
                for t, r, x1, x32, aa, gg in zip(TAU, R, c1, c32, a, ngr):
                    rows.append(dict(ds=ds, fuse=fuse, split=split, method=name, tau=t, acc=aa, cost_b1=x1 / ref, cost_b32=x32 / ref32, groups_per_batch_step=gg))
            C.log(LOG, ds, f"fuse={fuse} {split}: {len(meth)} methods simulated, {time.time() - t0:.0f}s")
    pd.DataFrame(rows).to_csv(os.path.join(C.OUT, f"phase0_curves_{ds}.csv"), index=False)
    # ---- decision: best fixed path chosen on policy_cal (mean accuracy over the 30-70% band), evaluated on val
    summ = []
    band = np.linspace(.3, .7, 9)
    for fuse in (False, True):
        for reg in ("c1", "c32"):
            sc = lambda n: np.nanmean(acc_at(curves[(fuse, "policy_cal", n)][reg], curves[(fuse, "policy_cal", n)]["acc"], band))
            score = {n: sc(n) for n in fixed}; best = max(score, key=lambda n: -1e9 if np.isnan(score[n]) else score[n])
            ps = {f"POLICY lam={l}": sc(f"POLICY lam={l}") for l in LAMBDAS}; bp = max(ps, key=lambda n: -1e9 if np.isnan(ps[n]) else ps[n])
            pv, fv = curves[(fuse, "val", bp)], curves[(fuse, "val", best)]
            diff = np.nanmean(acc_at(pv[reg], pv["acc"], band) - acc_at(fv[reg], fv["acc"], band))
            # bootstrap over val images (curves recomputed on each resample; batch-32 costs kept at their per-tau means)
            bs = []
            for _ in range(NB):
                w = np.bincount(RNG.integers(0, len(val), len(val)), minlength=len(val)) / len(val)
                ap, af = 100 * pv["cor"] @ w, 100 * fv["cor"] @ w
                cp, cf = (pv["k1"] @ w, fv["k1"] @ w) if reg == "c1" else (pv[reg], fv[reg])
                bs.append(np.nanmean(acc_at(cp, ap, band) - acc_at(cf, af, band)))
            lo, hi = np.nanpercentile(bs, [2.5, 97.5])
            per_b = acc_at(pv[reg], pv["acc"], budgets) - acc_at(fv[reg], fv["acc"], budgets)
            # stricter secondary check: the fixed path that is best on val itself (hindsight, flatters the baseline)
            sv = {n: np.nanmean(acc_at(curves[(fuse, "val", n)][reg], curves[(fuse, "val", n)]["acc"], band)) for n in fixed}
            bv = max(sv, key=lambda n: -1e9 if np.isnan(sv[n]) else sv[n]); hv = curves[(fuse, "val", bv)]
            bs2 = []
            for _ in range(NB):
                w = np.bincount(RNG.integers(0, len(val), len(val)), minlength=len(val)) / len(val)
                cp, ch = (pv["k1"] @ w, hv["k1"] @ w) if reg == "c1" else (pv[reg], hv[reg])
                bs2.append(np.nanmean(acc_at(cp, 100 * pv["cor"] @ w, band) - acc_at(ch, 100 * hv["cor"] @ w, band)))
            hind = dict(best_fixed_on_val=bv, diff_vs_val_best=np.nanmean(acc_at(pv[reg], pv["acc"], band)) - sv[bv],
                        ci2_lo=np.nanpercentile(bs2, 2.5), ci2_hi=np.nanpercentile(bs2, 97.5))
            summ.append(dict(ds=ds, fuse=fuse, regime="batch 1" if reg == "c1" else "batch 32 grouped", best_fixed_on_cal=best, policy_on_cal=bp,
                             cal_score_fixed=score[best], cal_score_policy=ps[bp],
                             diff_band=diff, ci_lo=lo, ci_hi=hi, **hind, **{f"d@{int(100 * b)}%": v for b, v in zip(budgets, per_b)}))
    # oracle (reference only): cheapest node that is correct on val, via any single path from the start
    S = pd.DataFrame(summ); S.to_csv(os.path.join(C.OUT, f"phase0_decision_{ds}.csv"), index=False)
    info = dict(ds=ds, ref_acc_w6_224=refacc, ref_acc_w6r_224=refacc_r, ref_cost_b1_J=ref, ref_cost_b32_J_img=ref32)
    json.dump(info, open(os.path.join(C.OUT, f"phase0_info_{ds}.json"), "w"), indent=1)
    return S, info, curves


def additivity(tab1, tab32):
    rows = []
    for r in C.RES:
        for w in ("w3", "w6"):
            for g, tab in ((1, tab1), (32, tab32)):
                s = tab[f"embed|{r}|{w}"][g - 1] + 4 * tab[f"seg|{r}|{w}"][g - 1]; f = tab[f"full|{r}|{w}"][g - 1]
                rows.append(dict(res=r, width=w, batch=g, full_J=f, sum_of_parts_J=s, ratio=s / f))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    MAC = "--costs" in sys.argv and sys.argv[sys.argv.index("--costs") + 1] == "mac"
    DSS = [a for a in sys.argv[1:] if a in C.DATASETS] or ["woof", "nette"]
    if MAC:            # smoke test / reference only: MAC counts, no batching effects
        tab = mac_table(); NB = 50; C.OUT = os.path.join(C.OUT, "mac_smoke"); os.makedirs(C.OUT, exist_ok=True); LOG = os.path.join(C.OUT, "phase0.log")
    else:
        tab = load_costs(); A = additivity(tab, tab); A.to_csv(os.path.join(C.OUT, "phase0_additivity.csv"), index=False)
        C.log(LOG, "cost table", COSTF, "| additivity sum/full:", " ".join(f"{a.res}{a.width}b{a.batch}:{a.ratio:.2f}" for a in A.itertuples()))
    out = []
    for ds in DSS:
        S, info, _ = run(ds, tab, tab, mac_table()); out.append(S); C.log(LOG, ds, json.dumps(info))
        print(S.round(3).to_string(index=False))
    pd.concat(out).to_csv(os.path.join(C.OUT, "phase0_decision.csv"), index=False)
    C.log(LOG, "PHASE0 DONE")

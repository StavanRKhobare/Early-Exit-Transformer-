# Offline screen: can cheap round-1 signals predict WHEN ThinkingViT's second round helps, better than entropy?
# Frozen ThinkingViT at 224 px. Round 1 = 3-head pass (w3) with probes at blocks 6/9/12; round 2 = 6-head pass with token
# recycling (w6r), answer at block 12. Probes and temperatures: probes2.py (probe_train fit, temperature on cal).
# CAL SPLIT ONLY (splits2): routers are 5-fold cross-fitted on cal, every number is out-of-fold on cal. holdout not read.
#
# 1. 2x2 dynamics of round 1 (block 12) -> round 2 (block 12).
# 2. Routers (logistic regression; small MLP) on round-1 signals only. Targets: fix (wrong -> right), hopeless (wrong in
#    both), and break (right -> wrong). AUROC vs normalised entropy of round 1 alone, paired bootstrap.
# 3. Policies. Round 1 always runs to block 12 (identical for all policies); each policy ranks images and sends the
#    top fraction to round 2. Entropy-only (ThinkingViT): rank by round-1 entropy, answer = round 2.
#    Router (stop / think / give-up): rank by predicted gain P(fix) - P(break); images predicted hopeless or already right
#    get low gain and stop, so give-up is the low-gain tail. Router + arbitration: for thinkers, the answer is chosen
#    among {round 1, round 2, fused} by cross-fitted correctness predictors that may use both rounds' signals.
#    Ablations: learned "round 1 wrong" ranking (a better confidence score, no fix/hopeless distinction); entropy +
#    the same arbitration. Energy: measured fp32 GPU table from Phase 0 (costs_gpu_fp32.csv), batch 1 and batch 32
#    grouped (round-2 sub-batch = the thinkers of a batch). Router compute (a few hundred multiply-adds on CPU) not costed.
# 4. Oracle: sends exactly the fix images (with arbitration: answer right if either round is right).
# 5. Kill rule: AUROC(fix) < ~0.70, or round-2 calls cut by < 20% at equal accuracy vs entropy-only (CI must exclude 0).
# Usage: .venv/bin/python scripts/lattice/rethink.py flowers woof        Output: outputs/results/lattice/rethink/
import os, sys, json, warnings, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

warnings.filterwarnings("ignore"); OUT = os.path.join(C.OUT, "rethink"); os.makedirs(OUT, exist_ok=True)
NB = 2000; R = 224; FOLDS = 5


def H(p):
    return -(p * np.log(np.clip(p, 1e-12, 1))).sum(-1) / np.log(p.shape[-1])


def stats(p):
    s = np.sort(p, 1); return H(p), s[:, -1], s[:, -1] - s[:, -2]


def round1_signals(P):
    """Cheap signals available after round 1 (no round-2 computation). P: dict exit -> probs (n, K)."""
    K = P[12].shape[1]; top = np.argsort(-P[12], 1); f = []
    for e in (6, 9, 12):
        f += list(stats(P[e]))
    a = {e: P[e].argmax(1) for e in (6, 9, 12)}
    f += [(a[6] == a[9]).astype(float), (a[9] == a[12]).astype(float), (a[6] == a[12]).astype(float),
          (a[6] != a[9]).astype(float) + (a[9] != a[12]),                                   # number of top-1 changes
          P[6][np.arange(len(a[12])), a[12]], P[9][np.arange(len(a[12])), a[12]],           # trajectory of the final class
          P[12].max(1) - P[9].max(1), P[9].max(1) - P[6].max(1)]
    X = np.stack(f, 1)
    if K > 200:                     # ImageNet-V2: 1,000 classes, one-hot class identity would dwarf 5,000 cal images
        return X
    oh = np.zeros((len(X), 2 * K)); oh[np.arange(len(X)), top[:, 0]] = 1; oh[np.arange(len(X)), K + top[:, 1]] = 1
    return np.c_[X, oh]


def both_signals(P1, P2):
    """Signals after round 2 (for arbitration only): round-1 signals, round-2 stats, cross-round agreement."""
    a1, a2 = P1[12].argmax(1), P2[12].argmax(1); i = np.arange(len(a1)); f = []
    for e in (6, 9, 12):
        f += list(stats(P2[e]))
    f += [(a1 == a2).astype(float), P1[12][i, a2], P2[12][i, a1], (P2[9].argmax(1) == a2).astype(float)]
    return np.c_[round1_signals(P1)[:, :17], np.stack(f, 1)]


def crossfit(X, y, kind, folds):
    out = np.zeros(len(y))
    for tr, te in folds:
        if y[tr].all() or (~y[tr]).all():
            out[te] = y[tr].mean(); continue
        sc = StandardScaler().fit(X[tr])
        m = (LogisticRegression(C=0.5, max_iter=5000) if kind == "lr" else
             MLPClassifier((32,), alpha=1e-2, max_iter=600, early_stopping=True, validation_fraction=.15, random_state=0))
        out[te] = m.fit(sc.transform(X[tr]), y[tr]).predict_proba(sc.transform(X[te]))[:, 1]
    return out


def load_tab(f):
    c = pd.read_csv(f).groupby(["op", "batch"]).J_call.median().reset_index(); tab = {}
    for op, g in c.groupby("op"):
        b, j = g.batch.values.astype(float), g.J_call.values
        tab[op] = np.exp(np.interp(np.log(np.arange(1, 33)), np.log(b), np.log(j)))
    return tab


def energy_model():
    t = load_tab(os.path.join(C.OUT, "costs_gpu_fp32.csv"))
    r1 = lambda g: t[f"embed|{R}|w3"][g - 1] + 4 * t[f"seg|{R}|w3"][g - 1]
    r2 = lambda g: t[f"embed|{R}|w6"][g - 1] + t[f"recycle|{R}"][g - 1] + 4 * t[f"seg|{R}|w6"][g - 1]
    ref = {1: t[f"full|{R}|w6"][0], 32: t[f"full|{R}|w6"][31] / 32}           # measured w6@224 full pass, per image
    return r1, r2, ref


def energy_b32(send, r1, r2, reps=20):
    """Mean per-image energy at batch 32 with grouped execution, for a boolean 'sent to round 2' vector."""
    n = len(send); e = []
    for rep in range(reps):
        p = np.random.default_rng(rep).permutation(n); tot = 0.
        for b in range(0, n, 32):
            s = send[p[b:b + 32]]; tot += r1(len(s)); g = int(s.sum()); tot += r2(g) if g else 0.
        e.append(tot / n)
    return float(np.mean(e))


def curve_counts(order, gain, base, W):
    """Bootstrap accuracy curves. order: ranking of images (send first first); gain: per-image accuracy change if sent;
    base: per-image correctness if not sent; W: (NB, n) resample counts. Returns acc (NB, n+1) by number sent."""
    g = W[:, order] * gain[order]; b = (W * base).sum(1, keepdims=True); n = W.shape[1]
    return np.c_[b, b + np.cumsum(g, 1)] / n


def calls_needed(acc, target):
    """Smallest fraction sent with acc >= target (per bootstrap row). acc (NB, n+1), target (NB,)."""
    ok = acc >= target[:, None] - 1e-12; first = np.where(ok.any(1), ok.argmax(1), acc.shape[1] - 1)
    return first / (acc.shape[1] - 1)


def softmax(z):
    z = z.astype(np.float32); z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def rule_score(P1):
    """Training-free rule: normalised entropy at exits 9 and 12 plus 1 if their top-1 classes disagree (higher = think)."""
    return H(P1[9]) + H(P1[12]) + (P1[9].argmax(1) != P1[12].argmax(1))


def run(ds, probs=None, tag=""):
    """probs: path of a probability file (default probs2_<ds>.npz). ds 'inv2': native ImageNet head (logit lens at 6/9),
    no probes, no temperature."""
    sp = C.splits2(ds); idx = sp["cal"]; n = len(idx); tag = tag or ds
    if ds == "inv2":
        A = np.load(os.path.join(C.CACHE, "feats2_inv2.npz")); y = A["y"][idx]
        P1 = {e: softmax(A[f"{R}|w3|{e}|lens"][idx]) for e in (6, 9, 12)}; P2 = {e: softmax(A[f"{R}|w6r|{e}|lens"][idx]) for e in (6, 9, 12)}
    else:
        P = np.load(probs or os.path.join(C.CACHE, f"probs2_{ds}.npz")); y = P["y"][idx]
        P1 = {e: P[f"{R}|w3|{e}"][idx] for e in (6, 9, 12)}; P2 = {e: P[f"{R}|w6r|{e}"][idx] for e in (6, 9, 12)}
    c1, c2 = P1[12].argmax(1) == y, P2[12].argmax(1) == y
    fix, hope, brk = ~c1 & c2, ~c1 & ~c2, c1 & ~c2
    dyn = dict(ds=tag, n=n, right_right=int((c1 & c2).sum()), wrong_right=int(fix.sum()), wrong_wrong=int(hope.sum()), right_wrong=int(brk.sum()),
               acc_round1=100 * c1.mean(), acc_round2=100 * c2.mean(), acc_either=100 * (c1 | c2).mean(),
               acc_round1_exit9=100 * (P1[9].argmax(1) == y).mean(), acc_round2_exit9=100 * (P2[9].argmax(1) == y).mean())
    # ---- routers, cross-fitted (same folds for every model), stratified on the 4-way dynamics
    lab = c1.astype(int) * 2 + c2.astype(int); folds = list(StratifiedKFold(FOLDS, shuffle=True, random_state=0).split(np.zeros(n), np.minimum(np.bincount(lab)[lab], 99) * 0 + lab))
    X1 = round1_signals(P1); ent = H(P1[12]); rng = np.random.default_rng(0); W = rng.multinomial(n, np.full(n, 1 / n), NB).astype(float)
    pred = {}
    for kind in ("lr", "mlp"):
        for tname, t in (("fix", fix), ("hopeless", hope), ("break", brk), ("r1_wrong", ~c1)):
            pred[(kind, tname)] = crossfit(X1, t, kind, folds)
    au = []
    bix = rng.integers(0, n, (NB, n))
    for tname, t in (("fix", fix), ("hopeless", hope), ("r1_wrong", ~c1)):
        a_ent = roc_auc_score(t, ent); row = dict(ds=tag, target=tname, positives=int(t.sum()), auroc_entropy=a_ent, auroc_rule=roc_auc_score(t, rule_score(P1)))
        for kind in ("lr", "mlp"):
            s = pred[(kind, tname)]; d = []
            for ix in bix[:500]:                     # 500 resamples for AUROC (roc_auc is the slow part)
                if t[ix].all() or (~t[ix]).all():
                    continue
                d.append(roc_auc_score(t[ix], s[ix]) - roc_auc_score(t[ix], ent[ix]))
            row.update({f"auroc_{kind}": roc_auc_score(t, s), f"d_{kind}": roc_auc_score(t, s) - a_ent, f"d_{kind}_lo": np.percentile(d, 2.5), f"d_{kind}_hi": np.percentile(d, 97.5)})
        au.append(row)
    # ---- arbitration for thinkers: candidates round 1, round 2, fused; pick the highest cross-fitted P(correct)
    X2 = both_signals(P1, P2); ws = np.linspace(0, 1, 11)
    arb = np.zeros(n, bool)
    for tr, te in folds:
        w = ws[np.argmax([((w * P1[12][tr] + (1 - w) * P2[12][tr]).argmax(1) == y[tr]).mean() for w in ws])]
        fu = (w * P1[12] + (1 - w) * P2[12]).argmax(1); cands = [P1[12].argmax(1), P2[12].argmax(1), fu]; sc = []
        for cand in cands:
            t = cand == y; s = StandardScaler().fit(X2[tr]); m = LogisticRegression(C=0.5, max_iter=5000).fit(s.transform(X2[tr]), t[tr])
            sc.append(m.predict_proba(s.transform(X2[te]))[:, 1])
        ch = np.argmax(np.stack(sc), 0); arb[te] = np.stack([c[te] for c in cands])[ch, np.arange(len(te))] == y[te]
    dyn["acc_arbitrated_all_think"] = 100 * arb.mean()
    # ---- policies: ranking + answer if sent
    base = c1.astype(float); g2 = c2.astype(float) - base; ga = arb.astype(float) - base
    gain_lr = pred[("lr", "fix")] - pred[("lr", "break")]; gain_mlp = pred[("mlp", "fix")] - pred[("mlp", "break")]
    pol = {"entropy-only (ThinkingViT)": (np.argsort(-ent, kind="stable"), g2),
           "router LR (stop/think/give-up)": (np.argsort(-gain_lr, kind="stable"), g2),
           "router MLP (stop/think/give-up)": (np.argsort(-gain_mlp, kind="stable"), g2),
           "router LR + arbitration": (np.argsort(-gain_lr, kind="stable"), ga),
           "ablation: learned P(round-1 wrong)": (np.argsort(-pred[("lr", "r1_wrong")], kind="stable"), g2),
           "ablation: entropy + arbitration": (np.argsort(-ent, kind="stable"), ga),
           "no-training: entropy at exit 9": (np.argsort(-H(P1[9]), kind="stable"), g2),
           "no-training: mean entropy exits 6/9/12": (np.argsort(-(H(P1[6]) + H(P1[9]) + H(P1[12])), kind="stable"), g2),
           "no-training: mean entropy 9/12 + exit disagreement": (np.argsort(-rule_score(P1), kind="stable"), g2)}
    orc = np.argsort(-(fix.astype(float)), kind="stable")
    pol["oracle (sends only fix images)"] = (orc, g2)
    pol["oracle + arbitration (right if either is)"] = (np.argsort(-((~c1 & (c2 | arb)).astype(float)), kind="stable"), np.maximum(g2, 0))
    Wone = np.ones((1, n)); curves = {k: curve_counts(o, g, base, W) for k, (o, g) in pol.items()}
    point = {k: curve_counts(o, g, base, Wone)[0] for k, (o, g) in pol.items()}
    r1, r2, ref = energy_model(); fr = np.arange(n + 1) / n
    e1 = (r1(1) + fr * r2(1)) / ref[1]
    # ---- kill-rule metric: round-2 calls to reach a target accuracy, vs entropy-only
    E = "entropy-only (ThinkingViT)"; targets = {"= round 2 on every image": (W @ c2 / n, c2.mean())}
    for f in (0.2, 0.3, 0.5):
        targets[f"= entropy-only at {int(100 * f)}% calls"] = (curves[E][:, int(round(f * n))], point[E][int(round(f * n))])
    calls = []
    for tn, (tv, tp) in targets.items():
        ce = calls_needed(curves[E], tv)
        for k in pol:
            if k == E:
                continue
            ck = calls_needed(curves[k], tv); red = 100 * (1 - ck / np.maximum(ce, 1e-9))
            pe, pk = calls_needed(point[E][None], np.array([tp]))[0], calls_needed(point[k][None], np.array([tp]))[0]
            calls.append(dict(ds=tag, target=tn, target_acc=100 * tp, policy=k, calls_entropy=100 * pe, calls_policy=100 * pk,
                              cut_pct=100 * (1 - pk / pe) if pe > 0 else np.nan, cut_lo=np.percentile(red, 2.5), cut_hi=np.percentile(red, 97.5)))
    # ---- accuracy at matched calls / matched measured energy (batch 1 is linear in calls; batch 32 simulated)
    acc_rows = []
    for f in (0.1, 0.2, 0.3, 0.4, 0.5):
        k = int(round(f * n)); ae = curves[E][:, k]
        for name in pol:
            o, g = pol[name]; send = np.zeros(n, bool); send[o[:k]] = True
            d = 100 * (curves[name][:, k] - ae)
            hr = point["oracle (sends only fix images)"][k] - point[E][k]
            acc_rows.append(dict(ds=tag, calls_pct=100 * f, energy_b1=e1[k], energy_b32=energy_b32(send, r1, r2) / ref[32], policy=name, acc=100 * point[name][k],
                                 d_vs_entropy=100 * (point[name][k] - point[E][k]), d_lo=np.percentile(d, 2.5), d_hi=np.percentile(d, 97.5),
                                 headroom_captured_pct=100 * (point[name][k] - point[E][k]) / hr if hr > 0 else np.nan))
    A, Cl, Au = pd.DataFrame(acc_rows), pd.DataFrame(calls), pd.DataFrame(au)
    for nm, df in (("dynamics", pd.DataFrame([dyn])), ("auroc", Au), ("calls", Cl), ("acc_at_calls", A)):
        df.to_csv(os.path.join(OUT, f"{nm}_{tag}.csv"), index=False)
    json.dump(dict(energy_b1=dict(round1=r1(1) / ref[1], round2=r2(1) / ref[1]), energy_b32=dict(round1=r1(32) / 32 / ref[32], round2=r2(32) / 32 / ref[32])),
              open(os.path.join(OUT, f"energy_{tag}.json"), "w"), indent=1)
    return dyn, Au, Cl, A


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    for ds in sys.argv[1:] or ["flowers", "woof"]:
        dyn, Au, Cl, A = run(ds)
        print("\n=====", ds, json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in dyn.items()}))
        print(Au.round(3).to_string(index=False))
        print(Cl[Cl.target == "= round 2 on every image"].round(1).to_string(index=False))
        print(Cl[(Cl.target == "= entropy-only at 30% calls")].round(1).to_string(index=False))
        print(A[A.calls_pct.isin([10, 20])][["calls_pct", "energy_b1", "energy_b32", "policy", "acc", "d_vs_entropy", "d_lo", "d_hi", "headroom_captured_pct"]].round(2).to_string(index=False))

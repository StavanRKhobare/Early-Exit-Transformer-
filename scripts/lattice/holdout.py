# THE single holdout read, as pre-registered in outputs/results/lattice/PREREG_HOLDOUT.md (written before this script ran).
# Everything is selected on cal and evaluated once on holdout. --dry: cal half 0 plays "cal" and cal half 1 plays "holdout"
# (debug mode; the holdout split is never indexed).
# PRIMARY  ThinkingViT + depth exits (entropy gating: stop at 9 iff H9 <= a, else stop at 12 iff H12 <= b, else round 2; answer
#          exit for stops at 12 by the fixed answer-exit rule) vs native ThinkingViT (round 2 iff H12 > b), frozen and fine-tuned,
#          cost models GPU / GPU + host CPU / CPU at batch 1 and 32 (clean costs2_*_r224 tables, round 2 = measured round2 op).
#          Metrics: energy to reach always-round-2 accuracy (target set on cal) and accuracy at budgets 0.4/0.5/0.6.
#          Risk-controlled version: fixed-sequence testing (loss 1[wrong AND round 2 right], delta 0.1, eps 1%/2%; depth exits
#          eps/2 per stage, union bound); cal half S (0) picks the answer exit, half T (1) tests; swapped = sensitivity.
# SECONDARY the agreement rule as pre-registered in steps23.py (frozen claim; fine-tuned reported, not claimed); learned
#          router (trained on cal) and PABEE-style baselines.
# Tests: paired bootstrap over holdout images (2,000; AUROC 1,000), thresholds fixed. p = 2 Phi(-|d / se_boot|); Holm within
#          the primary family and within the secondary family; CIs at each test's Holm level (d +- z se) plus raw percentile 95%.
# Fine-tuned setting: exit 12 / round 2 = the model's own heads; exit-6/9 probes fitted on cal (5-fold out-of-fold within cal
#          for every choice made on cal; risk version: fitted on S only). Frozen: probes2 probabilities (probe_train fit,
#          temperature on cal).
# Usage: .venv/bin/python scripts/lattice/holdout.py [--dry]      Output: outputs/results/lattice/holdout[_dry]/
import os, sys, json, warnings, numpy as np, pandas as pd, torch, torch.nn.functional as F
from scipy.stats import norm, binom
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C, rethink as RT, steps23 as S, probes as PR
from probes import fit, GT

warnings.filterwarnings("ignore"); DRY = "--dry" in sys.argv; R = 224; NB = 2000; NBA = 1000; DELTA = 0.1; EPS = (0.01, 0.02)
BUD = (0.40, 0.50, 0.60); FRONT = np.round(np.arange(0.25, 1.46, 0.05), 2)
DEV = os.environ.get("HOLDOUT_DEV", "cuda"); PR.DEV = DEV                        # probe fitting device (cpu while the GPU is busy)
# Execution only (see PREREG_ADDENDUM_EXECUTION.md; no effect on any number): HOLDOUT_OUTDIR names the output folder and
# HOLDOUT_ONLY="ds:setting,..." restricts the settings, so a setting whose features appear later (the CIFAR-100 fine-tune)
# can be read separately and merged with holdout_merge.py, which redoes Holm over the union. Every setting is seeded on its own.
OUT = os.path.join(C.OUT, os.environ.get("HOLDOUT_OUTDIR") or ("holdout_dry" if DRY else "holdout")); os.makedirs(OUT, exist_ok=True)
SETTINGS = [(d, "frozen") for d in ("flowers", "cifar100", "dtd", "woof")] + \
           [(d, "finetuned") for d in ("flowers", "dtd", "cifar100") if os.path.exists(os.path.join(C.CACHE, f"feats2_{d}_ft.npz"))]
if os.environ.get("HOLDOUT_ONLY"):
    SETTINGS = [s for s in SETTINGS if f"{s[0]}:{s[1]}" in os.environ["HOLDOUT_ONLY"].split(",")]
G1 = np.r_[-1, np.linspace(0, 1, 151)]; G3 = np.r_[-1, np.linspace(0, 3, 151)]; GR1 = np.r_[-1, np.linspace(0, 1, 301)]; GR3 = np.r_[-1, np.linspace(0, 3, 301)]


# ------------------------------------------------------------------ cost models
def cost_model(dev, host):
    d = pd.read_csv(os.path.join(C.OUT, f"costs2_{dev}_fp32_r224.csv")); d["J"] = d.J_call + (d.J_host_call if host else 0.)
    c = d.groupby(["op", "batch"]).J.median().reset_index(); t = {}
    for op, g in c.groupby("op"):
        t[op] = np.exp(np.interp(np.log(np.arange(1, 33)), np.log(g.batch.values.astype(float)), np.log(g.J.values)))
    f = dict(emb=lambda g: t[f"embed|{R}|w3"][g - 1], seg=lambda g: t[f"seg|{R}|w3"][g - 1], r2=lambda g: t[f"round2|{R}"][g - 1])
    units = {}
    for B in (1, 32):
        ref = t[f"full|{R}|w6"][B - 1] / B
        units[B] = ((f["emb"](B) + 3 * f["seg"](B)) / B / ref, (f["emb"](B) + 4 * f["seg"](B)) / B / ref, f["r2"](B) / B / ref)
    return dict(f=f, units=units, ref32=t[f"full|{R}|w6"][31] / 32, ref1_J=t[f"full|{R}|w6"][0])


CMS = {"GPU": cost_model("gpu", False), "GPU+host": cost_model("gpu", True), "CPU": cost_model("cpu", False)}


def grouped(st9, th, cm, reps=20):
    """Per-image energy at batch 32 with grouped execution (each stage on the sub-batch that reached it); a stage's energy
    is shared equally by its images; averaged over random batchings. Units: full w6 pass at batch 32 = 1."""
    n = len(st9); e = np.zeros(n); f = cm["f"]
    for rep in range(reps):
        p = np.random.default_rng(rep).permutation(n)
        for b0 in range(0, n, 32):
            i = p[b0:b0 + 32]; g = len(i); m12 = i[~st9[i]]; m2 = i[th[i]]
            e[i] += (f["emb"](g) + 3 * f["seg"](g)) / g
            if len(m12):
                e[m12] += f["seg"](len(m12)) / len(m12)
            if len(m2):
                e[m2] += f["r2"](len(m2)) / len(m2)
    return e / reps / cm["ref32"]


def energy(o, cm, B):
    """o = (correct, stop9, think) of a policy on holdout -> per-image energy vector for cost model cm at batch B."""
    c, st9, th = o
    if B == 1:
        e9, e12, e2 = cm["units"][1]; return np.where(st9, e9, e12 + th * e2)
    return grouped(st9, th, cm)


# ------------------------------------------------------------------ data
def softmax(z):
    z = z.astype(np.float32); z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def probe(X, y, fit_idx, apply_idx, K):
    """Probe fitted on fit_idx; returns probabilities (temperature from out-of-fold logits on fit_idx) for fit_idx (5-fold OOF)
    and for apply_idx (probe fitted on all of fit_idx)."""
    Xt = torch.from_numpy(X).float().to(DEV); yt = torch.from_numpy(y).long().to(DEV); zo = np.zeros((len(fit_idx), K), np.float32)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(fit_idx)), y[fit_idx]):
        h = fit(Xt[fit_idx[tr]], yt[fit_idx[tr]], ncls=K)
        with torch.no_grad():
            zo[te] = h(Xt[fit_idx[te]]).cpu().numpy()
    h = fit(Xt[fit_idx], yt[fit_idx], ncls=K)
    with torch.no_grad():
        za = h(Xt[apply_idx]).cpu().numpy()
    T = float(GT[torch.stack([F.cross_entropy(torch.from_numpy(zo) / t, torch.from_numpy(y[fit_idx]).long()) for t in GT]).argmin()])
    return softmax(zo / T), softmax(za / T)


def load(ds, setting):
    """Returns cal / holdout index arrays and, per split, dicts of probabilities: main (choices on cal) and risk (S-fitted)."""
    sp = C.splits2(ds); cal = sp["cal"]
    hv = [h for _, h in StratifiedKFold(2, shuffle=True, random_state=0).split(np.zeros(len(cal)), np.load(os.path.join(C.CACHE, f"probs2_{ds}.npz"))["y"][cal])]
    CAL, HO = (cal[hv[0]], cal[hv[1]]) if DRY else (cal, sp["holdout"])
    K = C.NCLS[ds]
    if setting == "frozen":
        P = np.load(os.path.join(C.CACHE, f"probs2_{ds}.npz")); y = P["y"].astype(int)
        g = lambda idx: {6: P[f"{R}|w3|6"][idx], 9: P[f"{R}|w3|9"][idx], 12: P[f"{R}|w3|12"][idx], "r2": P[f"{R}|w6r|12"][idx]}
        main = {"cal": g(CAL), "ho": g(HO)}; risk = None
    else:
        Fz = np.load(os.path.join(C.CACHE, f"feats2_{ds}_ft.npz")); y = Fz["y"].astype(int)
        nat = lambda idx: {12: softmax(Fz[f"{R}|w3|12|lens"][idx]), "r2": softmax(Fz[f"{R}|w6r|12|lens"][idx])}
        X = {e: np.concatenate([Fz[f"{R}|w3|{e}|cls"], Fz[f"{R}|w3|{e}|mean"]], 1).astype(np.float32) for e in (6, 9)}
        main = {"cal": nat(CAL), "ho": nat(HO)}
        for e in (6, 9):
            main["cal"][e], main["ho"][e] = probe(X[e], y, CAL, HO, K)
        risk = []
        for s in (0, 1):                                    # S = half s of CAL fits the probes; T and HO get the S-fitted probe
            hs = [h for _, h in StratifiedKFold(2, shuffle=True, random_state=0).split(np.zeros(len(CAL)), y[CAL])]; Si, Ti = CAL[hs[s]], CAL[hs[1 - s]]
            d = {"S": nat(Si), "T": nat(Ti), "ho": nat(HO)}
            for e in (6, 9):
                d["S"][e], pa = probe(X[e], y, Si, np.r_[Ti, HO], K); d["T"][e], d["ho"][e] = pa[:len(Ti)], pa[len(Ti):]
            risk.append((d, y[Si], y[Ti]))
    return CAL, HO, y[CAL], y[HO], main, risk


def feats(P, y):
    a = {e: P[e].argmax(1) for e in (6, 9, 12)}; H = {e: RT.H(P[e]) for e in (6, 9, 12)}
    c = {e: a[e] == y for e in (6, 9, 12)}; c2 = P["r2"].argmax(1) == y
    d69, d912 = (a[6] != a[9]).astype(float), (a[9] != a[12]).astype(float)
    sc = dict(native=(np.full(len(y), 9.), H[12]), depth=(H[9], H[12]), rule=(H[6] + H[9] + d69, H[9] + H[12] + d912),
              rule_noexit9=(np.full(len(y), 9.), H[9] + H[12] + d912), agree_first=(2 * d69 + H[9], 2 * d912 + H[12]))
    return dict(a=a, H=H, c9=c[9], c12=c[12], c2=c2, d69=d69, d912=d912, sc=sc, y=y)


FAM = dict(native=(np.array([-1.]), G1, False), depth=(G1, G1, True), rule=(G3, G3, True), rule_noexit9=(np.array([-1.]), G3, True), agree_first=(G3, G3, True))
NAMES = dict(native="native ThinkingViT (entropy, exit 12 + round 2)", depth="ThinkingViT + depth exits (entropy, exit-9 stop)",
             rule="agreement rule (pre-registered lead)", rule_noexit9="agreement rule, no exit-9 stop", agree_first="agreement-first cascade (post-hoc)")


def select(k, Fc, units, budget=None, target=None):
    ag, bg, arule = FAM[k]; s9, s12 = Fc["sc"][k]
    T = S.table(s9, s12, Fc["c9"], Fc["c12"], Fc["c2"], ag, bg); n = len(s9)
    ans9 = (T["c9_12"] > T["c12_12"]) if arule else np.zeros_like(T["n9"], bool)
    acc = S.tab_acc(T, ans9, n); en = S.tab_energy(T, n, *units)
    if budget is not None:
        if en.min() > budget + 1e-9:
            return None
        v = np.where(en <= budget + 1e-9, acc, -1.0); i, j = np.unravel_index(np.argmax(v - 1e-9 * en), v.shape)
    else:
        v = np.where(acc >= target - 1e-12, en, np.inf)
        i, j = np.unravel_index(np.argmin(v - 1e-9 * acc), v.shape) if np.isfinite(v).any() else np.unravel_index(np.argmax(acc), acc.shape)
    return float(ag[i]), float(bg[j]), bool(ans9[i, j]), float(acc[i, j]), float(en[i, j])


def apply(k, cfg, Fh):
    a, b, a9 = cfg[:3]; s9, s12 = Fh["sc"][k]; st9 = s9 <= a; st12 = ~st9 & (s12 <= b); th = ~st9 & ~st12
    c = np.where(st9, Fh["c9"], np.where(st12, Fh["c9"] if a9 else Fh["c12"], Fh["c2"])).astype(float); return c, st9, th


def boot(d, W):
    """Paired bootstrap of a per-image difference vector: point, se, raw percentile 95% CI."""
    r = W @ d / d.size; return float(d.mean()), float(r.std(ddof=1)), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def test_row(d, W, **kw):
    m, se, lo, hi = boot(d, W); p = float(2 * norm.sf(abs(m) / se)) if se > 0 else (1.0 if m == 0 else 0.0)
    return dict(**kw, d=m, se=se, ci95_lo=lo, ci95_hi=hi, p=p)


def holm(df):
    """Holm step-down; adds p_holm, reject (alpha 0.05) and CI at the test's Holm level (d +- z_{1 - alpha_i / 2} se)."""
    df = df.copy(); m = len(df); o = np.argsort(df.p.values); padj = np.zeros(m); run = 0; alpha = np.zeros(m)
    for r, i in enumerate(o):
        run = max(run, min(1, (m - r) * df.p.values[i])); padj[i] = run; alpha[i] = 0.05 / (m - r)
    df["p_holm"] = padj; df["reject_holm"] = padj < 0.05; df["holm_level"] = 1 - alpha
    z = norm.isf(alpha / 2); df["ci_holm_lo"] = df.d - z * df.se; df["ci_holm_hi"] = df.d + z * df.se; return df


# ------------------------------------------------------------------ fixed-sequence testing
def fst_last(losses, n, eps, delta):
    last = -1
    for i, k in enumerate(losses):
        if binom.cdf(k, n, eps) > delta:
            break
        last = i
    return last


def risk_policy(k, FS, FT, eps):
    """Thresholds by fixed-sequence testing on T (answer exit per b chosen on S). Returns cfg (a, b, ans9)."""
    _, _, arule = FAM[k]; s9S, s12S = FS["sc"][k]; s9T, s12T = FT["sc"][k]; early = k not in ("native", "rule_noexit9")
    bg = GR1 if k in ("native", "depth") else GR3; ag = bg; e1, e2 = (eps / 2, eps / 2) if early else (eps, 0.)
    ans = np.array([arule and FS["c9"][s12S <= b].sum() > FS["c12"][s12S <= b].sum() for b in bg])
    L1 = [((s12T <= b) & ~(FT["c9"] if ans[j] else FT["c12"]) & FT["c2"]).sum() for j, b in enumerate(bg)]
    jb = fst_last(L1, len(s12T), e1, DELTA / 2); b = bg[jb] if jb >= 0 else -1.0; a9 = bool(ans[jb]) if jb >= 0 else False; a = -1.0
    if early:
        L2 = [((s9T <= x) & ~FT["c9"] & FT["c2"]).sum() for x in ag]; ia = fst_last(L2, len(s9T), e2, DELTA / 2); a = ag[ia] if ia >= 0 else -1.0
    return a, b, a9


# ------------------------------------------------------------------ main
def run(ds, setting, prim, sec, fronts, risks, info):
    CAL, HO, yc, yh, main, risk = load(ds, setting); Fc, Fh = feats(main["cal"], yc), feats(main["ho"], yh); n = len(yh); tag = dict(ds=ds, setting=setting)
    W = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), NB).astype(float); tgt = Fc["c2"].mean()
    info.append(dict(**tag, n_cal=len(yc), n_holdout=n, acc_exit9=100 * Fh["c9"].mean(), acc_exit12=100 * Fh["c12"].mean(), acc_round2=100 * Fh["c2"].mean(),
                     fixes=int((~Fh["c12"] & Fh["c2"]).sum()), breaks=int((Fh["c12"] & ~Fh["c2"]).sum()), cal_round2_acc=100 * tgt))
    # ---- PRIMARY (and secondary rule families at the same operating points)
    for cmn, cm in CMS.items():
        for B in (1, 32):
            u = cm["units"][B]
            for mt, kw in [("energy to match always-round-2", dict(target=tgt))] + [(f"accuracy at budget {b:.2f}", dict(budget=b)) for b in BUD]:
                out = {}
                for k in ("native", "depth", "rule", "rule_noexit9", "agree_first"):
                    cfg = select(k, Fc, u, **kw)
                    if cfg is None:
                        out[k] = None; continue
                    o = apply(k, cfg, Fh); e = energy(o, cm, B); out[k] = (o[0], e)
                    fronts.append(dict(**tag, cost=cmn, batch=B, metric=mt, family=NAMES[k], acc=100 * o[0].mean(), energy=e.mean(), stop9_pct=100 * o[1].mean(),
                                       think_pct=100 * o[2].mean(), cfg=json.dumps(dict(a=cfg[0], b=cfg[1], answer_exit=9 if cfg[2] else 12)), cal_acc=100 * cfg[3], cal_energy_units=cfg[4]))
                for fam, base, dest in (("depth", "native", prim), ("rule", "native", sec), ("rule", "depth", sec)):
                    if dest is sec and (setting != "frozen" or not (cmn in ("GPU", "CPU") and B == 1)):
                        continue                            # secondary pre-registered at batch-1 GPU / CPU, frozen
                    if out[fam] is None or out[base] is None:
                        dest.append(dict(**tag, cost=cmn, batch=B, metric=mt, comparison=f"{NAMES[fam]} - {NAMES[base]}", note="infeasible on cal: " +
                                         ", ".join(NAMES[x] for x in (fam, base) if out[x] is None))); continue
                    (cf, ef), (cb, eb) = out[fam], out[base]
                    q = "energy" if mt.startswith("energy") else "accuracy"
                    d = (ef - eb) if q == "energy" else 100 * (cf - cb)
                    dest.append(test_row(d, W, **tag, cost=cmn, batch=B, metric=mt, comparison=f"{NAMES[fam]} - {NAMES[base]}", tested=q,
                                         acc_fam=100 * cf.mean(), acc_base=100 * cb.mean(), energy_fam=ef.mean(), energy_base=eb.mean(),
                                         energy_saving_pct=100 * (1 - ef.mean() / eb.mean()), d_acc_other=100 * (cf - cb).mean() if q == "energy" else np.nan))
            for k in ("native", "depth"):                  # energy-accuracy fronts (figure only, not tested)
                for b in FRONT:
                    cfg = select(k, Fc, u, budget=b)
                    if cfg is not None:
                        o = apply(k, cfg, Fh); fronts.append(dict(**tag, cost=cmn, batch=B, metric="front", budget=b, family=NAMES[k], acc=100 * o[0].mean(),
                                                                 energy=energy(o, cm, B).mean(), stop9_pct=100 * o[1].mean(), think_pct=100 * o[2].mean()))
            ref = (np.zeros(n, bool), np.ones(n, bool))
            fronts.append(dict(**tag, cost=cmn, batch=B, metric="reference", family="always round 2", acc=100 * Fh["c2"].mean(), energy=energy((None, *ref), cm, B).mean()))
            fronts.append(dict(**tag, cost=cmn, batch=B, metric="reference", family="round 1 only", acc=100 * Fh["c12"].mean(), energy=energy((None, ref[0], ref[0]), cm, B).mean()))
            pb = (Fh["d69"] == 0, (Fh["d69"] != 0) & (Fh["d912"] != 0)); cpb = np.where(pb[0], Fh["c9"], np.where(pb[1], Fh["c2"], Fh["c12"])).astype(float)
            fronts.append(dict(**tag, cost=cmn, batch=B, metric="reference", family="PABEE-style cascade", acc=100 * cpb.mean(), energy=energy((cpb, *pb), cm, B).mean()))
    # ---- risk-controlled (primary: native vs depth; secondary: rule)
    for s in (0, 1):
        if risk is None:
            hs = [h for _, h in StratifiedKFold(2, shuffle=True, random_state=0).split(np.zeros(len(yc)), yc)]
            FS = feats({k: v[hs[s]] for k, v in main["cal"].items()}, yc[hs[s]]); FT = feats({k: v[hs[1 - s]] for k, v in main["cal"].items()}, yc[hs[1 - s]]); FH = Fh
        else:
            d, yS, yT = risk[s]; FS, FT, FH = feats(d["S"], yS), feats(d["T"], yT), feats(d["ho"], yh)
        for eps in EPS:
            out = {}
            for k in ("native", "depth", "rule"):
                cfg = risk_policy(k, FS, FT, eps); o = apply(k, cfg, FH); L = (o[0] == 0) & FH["c2"]
                row = dict(**tag, S_half=s, eps=eps, delta=DELTA, family=NAMES[k], a=cfg[0], b=cfg[1], answer_exit=9 if cfg[2] else 12,
                           realised_risk_pct=100 * L.mean(), risk_ok=L.mean() <= eps, acc=100 * o[0].mean(), acc_drop_vs_round2=100 * (FH["c2"].mean() - o[0].mean()),
                           stop9_pct=100 * o[1].mean(), think_pct=100 * o[2].mean())
                ens = {}
                for cmn, cm in CMS.items():
                    for B in (1, 32):
                        ens[(cmn, B)] = energy(o, cm, B); row[f"energy_{cmn}_b{B}"] = ens[(cmn, B)].mean()
                risks.append(row); out[k] = (o[0], ens)
            if s == 0:                                      # S = half 0 is the pre-specified direction; tests only there
                for fam, base, dest in (("depth", "native", prim), ("rule", "native", sec), ("rule", "depth", sec)):
                    for (cmn, B), ef in out[fam][1].items():
                        if dest is sec and (setting != "frozen" or not (cmn in ("GPU", "CPU") and B == 1)):
                            continue
                        eb = out[base][1][(cmn, B)]
                        dest.append(test_row(ef - eb, W, **tag, cost=cmn, batch=B, metric=f"risk-controlled eps {eps:.0%}", comparison=f"{NAMES[fam]} - {NAMES[base]}",
                                             tested="energy", acc_fam=100 * out[fam][0].mean(), acc_base=100 * out[base][0].mean(), energy_fam=ef.mean(),
                                             energy_base=eb.mean(), energy_saving_pct=100 * (1 - ef.mean() / eb.mean()), d_acc_other=100 * (out[fam][0] - out[base][0]).mean()))
    # ---- SECONDARY part A: gating signals on holdout (round 1 always to 12, answer exit 12); router trained on cal
    if True:                                                # fine-tuned rows are tagged "reported, not claimed"
        P1c = {e: main["cal"][e] for e in (6, 9, 12)}; P1h = {e: main["ho"][e] for e in (6, 9, 12)}
        Xc, Xh = RT.round1_signals(P1c), RT.round1_signals(P1h); sc_ = StandardScaler().fit(Xc)
        lr = lambda t: LogisticRegression(C=0.5, max_iter=5000).fit(sc_.transform(Xc), t).predict_proba(sc_.transform(Xh))[:, 1]
        fixc, brc = ~Fc["c12"] & Fc["c2"], Fc["c12"] & ~Fc["c2"]; pfix, pbrk, pw = lr(fixc), lr(brc), lr(~Fc["c12"])
        H, d912, d69 = Fh["H"], Fh["d912"], Fh["d69"]; dall = ((d69 + d912) > 0).astype(float); rule = H[9] + H[12] + d912
        base = {"ThinkingViT: entropy at exit 12": H[12], "entropy at exit 9": H[9], "mean entropy 9/12": H[9] + H[12], "max entropy 9/12": np.maximum(H[9], H[12]),
                "PABEE-style patience 1": d912, "PABEE-style patience 2": dall, "agreement first, then entropy (lexicographic)": 2 * d912 + H[12],
                "ablation: learned router (trained on cal)": None}
        fix = ~Fh["c12"] & Fh["c2"]; bix = np.random.default_rng(1).integers(0, n, (NBA, n))
        for tn, t in (("fix (round 2 helps)", fix), ("round-1 wrong", ~Fh["c12"])):
            for bn, bs in base.items():
                bs = (pfix if tn.startswith("fix") else pw) if bs is None else bs
                ds_ = [S.auc(t[ix], rule[ix]) - S.auc(t[ix], bs[ix]) for ix in bix if 0 < t[ix].sum() < n]; m = S.auc(t, rule) - S.auc(t, bs); se = np.std(ds_, ddof=1)
                sec.append(dict(**tag, cost="-", batch=0, metric=f"AUROC({tn})", comparison=f"rule - {bn}", tested="auroc", d=m, se=se, ci95_lo=np.percentile(ds_, 2.5),
                                ci95_hi=np.percentile(ds_, 97.5), p=float(2 * norm.sf(abs(m) / se)), acc_fam=S.auc(t, rule), acc_base=S.auc(t, bs),
                                note="reported, not claimed" if setting != "frozen" or tn != "fix (round 2 helps)" else ""))
        # accuracy at matched round-2 calls and calls to match always-round-2 (ranking within holdout; reported, raw CIs)
        g2 = Fh["c2"].astype(float) - Fh["c12"]; b0 = Fh["c12"].astype(float); base["ablation: learned router (trained on cal)"] = pfix - pbrk
        cur = {k: RT.curve_counts(S.order_of(v), g2, b0, W) for k, v in [("rule", rule)] + list(base.items())}
        pt = {k: RT.curve_counts(S.order_of(v), g2, b0, np.ones((1, n)))[0] for k, v in [("rule", rule)] + list(base.items())}
        for pn, fr in {"10%": .1, "20%": .2, "30%": .3, "PABEE patience-1 point": d912.mean(), "PABEE patience-2 point": dall.mean()}.items():
            kk = int(round(fr * n))
            for bn in base:
                dd = 100 * (cur["rule"][:, kk] - cur[bn][:, kk])
                sec.append(dict(**tag, cost="-", batch=0, metric=f"accuracy at matched calls {pn}", comparison=f"rule - {bn}", tested="accuracy (not in Holm)",
                                d=100 * (pt["rule"][kk] - pt[bn][kk]), ci95_lo=np.percentile(dd, 2.5), ci95_hi=np.percentile(dd, 97.5), acc_fam=100 * pt["rule"][kk], acc_base=100 * pt[bn][kk]))
        tv = W @ Fh["c2"].astype(float) / n; cr = RT.calls_needed(cur["rule"], tv); prr = RT.calls_needed(pt["rule"][None], np.array([Fh["c2"].mean()]))[0]
        for bn in base:
            cb = RT.calls_needed(cur[bn], tv); pbn = RT.calls_needed(pt[bn][None], np.array([Fh["c2"].mean()]))[0]; cut = 100 * (1 - cr / np.maximum(cb, 1e-9))
            sec.append(dict(**tag, cost="-", batch=0, metric="round-2 calls to match always-round-2 (cut %)", comparison=f"rule - {bn}", tested="calls (not in Holm)",
                            d=100 * (1 - prr / pbn) if pbn > 0 else np.nan, ci95_lo=np.percentile(cut, 2.5), ci95_hi=np.percentile(cut, 97.5), acc_fam=100 * prr, acc_base=100 * pbn,
                            note="DTD: not reported as a finding (pre-registered)" if ds == "dtd" else ""))


def main():
    prim, sec, fronts, risks, info = [], [], [], [], []
    for ds, setting in SETTINGS:
        print(ds, setting, flush=True); run(ds, setting, prim, sec, fronts, risks, info)
    P = pd.DataFrame(prim); Pt = holm(P[P.p.notna()]) if "p" in P else P
    P = pd.concat([Pt, P[P.p.isna()]]) if "p" in P else P
    Sd = pd.DataFrame(sec); inh = Sd.tested.isin(["energy", "accuracy", "auroc"]) & Sd.p.notna() & (Sd.get("note", "").fillna("") == "")
    Sd = pd.concat([holm(Sd[inh]), Sd[~inh]])
    for nm, df in (("primary", P), ("secondary", Sd), ("fronts", pd.DataFrame(fronts)), ("risk", pd.DataFrame(risks)), ("info", pd.DataFrame(info))):
        df.to_csv(os.path.join(OUT, f"{nm}.csv"), index=False)
    json.dump(dict(dry=DRY, settings=SETTINGS, n_primary_tests=int(len(Pt)), n_secondary_holm=int(inh.sum()), costs={k: {B: v["units"][B] for B in (1, 32)} for k, v in CMS.items()}),
              open(os.path.join(OUT, "meta.json"), "w"), indent=1, default=float)
    print("done", len(Pt), "primary tests", int(inh.sum()), "secondary Holm tests")


if __name__ == "__main__":
    main()

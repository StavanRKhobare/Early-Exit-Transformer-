# Steps 2-3 of the rethink study, CAL SPLIT ONLY (holdout not read). Frozen ThinkingViT at 224 px, round-1 exit probes at
# blocks 6/9/12 (probes2.py), round 2 = 6-head pass with token recycling. Scope: frozen-backbone transfer with new probes.
#
# Everything below is fixed in advance and applied identically to every dataset.
# Signals (round 1, normalised entropy H in [0,1], a_e = top-1 class at exit e):
#   rule (lead, no learned parameters):   s12 = H9 + H12 + 1[a9 != a12]                           (high -> think)
#   exit-9 stop score (same rule, one exit earlier, the only one computable at block 9): s9 = H6 + H9 + 1[a6 != a9]
#
# PART A (step 3) - round-2 gating only. Round 1 always runs to block 12 and stopped images answer with exit 12, so
#   matched round-2 calls = matched measured energy. Rule vs baselines: ThinkingViT entropy at exit 12; entropy at exit 9;
#   mean and max of H9/H12; PABEE-style agreement (patience 1: think iff a9 != a12; patience 2: think unless
#   a6 = a9 = a12; binary, compared at their own operating points); agreement-then-entropy (lexicographic); learned LR
#   router (ablation, 5-fold cross-fitted). Paired bootstrap (2,000 resamples) for accuracy at matched calls and calls to
#   reach a target; 1,000 for AUROC.
# PART B (step 2) - exit-9 stop and answer exit. Policy pi(a, b): if s9 <= a stop at block 9 and answer exit 9 (round-1
#   blocks 10-12 skipped); else run to block 12, if s12 <= b stop, else round 2. Answer exit for images stopped at 12:
#   ONE rule for every dataset - cal is split 50/50 (stratified by class, seed 0); on one half, among the images that stop
#   at block 12, the exit (9 or 12) with higher accuracy answers (tie -> 12, ThinkingViT's default); thresholds (a, b) for
#   an energy budget are chosen on the same half and the policy is evaluated on the other half; halves are then swapped,
#   so every cal image has an out-of-half outcome. Same machinery for the entropy family (s9 = H9, s12 = H12) so the
#   comparison isolates the signal. PABEE-style cascade: stop at 9 iff a6 = a9, else stop at 12 iff a9 = a12, else think.
# PART C (step 3) - risk-controlled thresholds, fixed-sequence testing (Learn-then-Test). Loss per image
#   L = 1[policy wrong AND always-round-2 ThinkingViT right] (an upper bound on the per-image accuracy drop vs always
#   thinking). Target P(L) <= eps with probability >= 1 - delta, delta = 0.1, eps in {1%, 2%}. Halves as above: S
#   (answer-exit choice) and T (testing). Stage 1: b walks a fixed grid from "think on all" upward; binomial p-value
#   P(Bin(n_T, eps1) <= #losses); continue while p <= delta/2; keep the last rejected b. Stage 2: a walks its grid upward
#   with loss 1[s9 <= a AND exit 9 wrong AND round 2 right] (independent of b), eps2, delta/2. Per image
#   L_final <= L_stage1 + L_stage2, so the union bound gives risk <= eps1 + eps2 with prob >= 1 - delta. With exit-9 stop
#   eps1 = eps2 = eps/2; without it eps1 = eps. The other half (S) is used as a preview check of the realised risk.
# Energy: Phase 0 measured fp32 GPU table (costs_gpu_fp32.csv, apps open, 75 C cooldown) - PROVISIONAL until the clean
#   step-4 table; exit-probe and rule compute not costed yet. Units: one full 6-head pass at 224 px = 1. Batch 1 unless
#   stated; batch 32 grouped (each stage runs on the sub-batch that reached it).
# Usage: .venv/bin/python scripts/lattice/steps23.py flowers cifar100 dtd woof     Output: outputs/results/lattice/steps23/
import os, sys, json, warnings, numpy as np, pandas as pd
from scipy.stats import rankdata, binom
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C, rethink as RT

warnings.filterwarnings("ignore"); OUT = os.path.join(C.OUT, "steps23"); os.makedirs(OUT, exist_ok=True)
NB = 2000; NBA = 1000; R = 224; DELTA = 0.1; EPS = (0.01, 0.02); BUDGETS = (0.40, 0.45, 0.50, 0.55, 0.60, 0.70)
RULE = "rule: H9 + H12 + exit-9/12 disagreement"; TVIT = "ThinkingViT: entropy at exit 12"


# ------------------------------------------------------------------ helpers
def auc(t, s):
    r = rankdata(s); n1 = t.sum(); return (r[t].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(t) - n1))


def order_of(score, seed=0):
    """Ranking, highest score first; ties broken by a fixed random permutation (binary scores carry no tie information)."""
    return np.lexsort((np.random.default_rng(seed).permutation(len(score)), -score))


def costs():
    """Default: provisional Phase 0 table. LATTICE_COSTS=gpu|cpu: clean step-3 table costs2_<dev>_fp32_r224.csv, where round 2
    is the measured deployed op (round2|224: w6 embed + recycling + 12 blocks + head) instead of the sum of segments."""
    dev = os.environ.get("LATTICE_COSTS"); fn = f"costs2_{dev}_fp32_r224.csv" if dev else "costs_gpu_fp32.csv"
    t = RT.load_tab(os.path.join(C.OUT, fn)); ref1 = t[f"full|{R}|w6"][0]; ref32 = t[f"full|{R}|w6"][31] / 32
    f = dict(emb=lambda g: t[f"embed|{R}|w3"][g - 1], seg=lambda g: t[f"seg|{R}|w3"][g - 1],
             r2=(lambda g: t[f"round2|{R}"][g - 1]) if dev else (lambda g: t[f"embed|{R}|w6"][g - 1] + t[f"recycle|{R}"][g - 1] + 4 * t[f"seg|{R}|w6"][g - 1]))
    e9 = (f["emb"](1) + 3 * f["seg"](1)) / ref1; e12 = (f["emb"](1) + 4 * f["seg"](1)) / ref1; e2 = f["r2"](1) / ref1
    return e9, e12, e2, f, ref32


def energy_b32(stop9, think, f, ref32, reps=20):
    n = len(stop9); out = []
    for rep in range(reps):
        p = np.random.default_rng(rep).permutation(n); tot = 0.
        for b in range(0, n, 32):
            i = p[b:b + 32]; g = len(i); g12 = int((~stop9[i]).sum()); g2 = int(think[i].sum())
            tot += f["emb"](g) + 3 * f["seg"](g) + (f["seg"](g12) if g12 else 0.) + (f["r2"](g2) if g2 else 0.)
        out.append(tot / n)
    return float(np.mean(out)) / ref32


# ------------------------------------------------------------------ PART B/C machinery: tables over (a, b) grids
def table(s9, s12, c9, c12, c2, ag, bg):
    """For each (a in ag, b in bg): counts of stop9 / stop12 / think, and correct sums needed for any answer-exit choice."""
    A, B = len(ag), len(bg); T = {k: np.zeros((A, B)) for k in ("n9", "n12", "nt", "c9_9", "c9_12", "c12_12", "c2_t")}
    for i, a in enumerate(ag):
        m9 = s9 <= a; rest = ~m9; o = np.argsort(s12[rest], kind="stable"); ss = s12[rest][o]
        k = np.searchsorted(ss, bg, side="right")                     # number of the rest stopping at 12
        cs = lambda v: np.r_[0, np.cumsum(v[rest][o])][k]
        T["n9"][i] = m9.sum(); T["n12"][i] = k; T["nt"][i] = rest.sum() - k
        T["c9_9"][i] = c9[m9].sum(); T["c9_12"][i] = cs(c9); T["c12_12"][i] = cs(c12); T["c2_t"][i] = c2[rest].sum() - cs(c2)
    return T


def tab_acc(T, ans9, n):
    return (T["c9_9"] + np.where(ans9, T["c9_12"], T["c12_12"]) + T["c2_t"]) / n


def tab_energy(T, n, e9, e12, e2):
    return (T["n9"] * e9 + (T["n12"] + T["nt"]) * e12 + T["nt"] * e2) / n


def outcome(a, b, ans9, s9, s12, c9, c12, c2, e9, e12, e2):
    """Per-image correctness and batch-1 energy of policy (a, b, answer exit)."""
    st9 = s9 <= a; st12 = ~st9 & (s12 <= b); th = ~st9 & ~st12
    c = np.where(st9, c9, np.where(st12, c9 if ans9 else c12, c2)).astype(float)
    e = np.where(st9, e9, e12 + th * e2); return c, e, st9, th


class Family:
    def __init__(s, name, s9, s12, ag, bg, answer_rule=True):
        s.name, s.s9, s.s12, s.ag, s.bg, s.answer_rule = name, s9, s12, ag, bg, answer_rule


def crossfit_budget(fam, halves, c9, c12, c2, E, budget=None, target=None):
    """Choose (a, b, answer) on one half (max acc under energy budget, or min energy reaching target acc), evaluate on the
    other half. Returns out-of-half per-image correctness, energy, stop9, think and the chosen configs."""
    e9, e12, e2 = E; n = len(c9); co, eo, s9o, tho = np.zeros(n), np.zeros(n), np.zeros(n, bool), np.zeros(n, bool); cfg = []
    for sel, ev in (halves, halves[::-1]):
        T = table(fam.s9[sel], fam.s12[sel], c9[sel], c12[sel], c2[sel], fam.ag, fam.bg)
        ans9 = (T["c9_12"] > T["c12_12"]) if fam.answer_rule else np.zeros_like(T["n9"], bool)
        acc = tab_acc(T, ans9, len(sel)); en = tab_energy(T, len(sel), e9, e12, e2)
        if budget is not None:
            v = np.where(en <= budget + 1e-9, acc, -1.0); i, j = np.unravel_index(np.argmax(v - 1e-9 * en), v.shape)  # ties -> less energy
        else:
            t = target(sel); v = np.where(acc >= t - 1e-12, en, np.inf)
            i, j = np.unravel_index(np.argmin(v - 1e-9 * acc), v.shape) if np.isfinite(v).any() else np.unravel_index(np.argmax(acc), acc.shape)
        a, b, a9 = fam.ag[i], fam.bg[j], bool(ans9[i, j])
        c, e, st9, th = outcome(a, b, a9, fam.s9[ev], fam.s12[ev], c9[ev], c12[ev], c2[ev], e9, e12, e2)
        co[ev], eo[ev], s9o[ev], tho[ev] = c, e, st9, th; cfg.append(dict(a=float(a), b=float(b), answer_exit=9 if a9 else 12))
    return co, eo, s9o, tho, cfg


def fst(loss_fn, grid, n, eps, delta):
    """Fixed-sequence testing along grid (ordered from safest). Returns the index of the last rejected H0: risk > eps."""
    last = -1
    for i in range(len(grid)):
        k = loss_fn(i)
        if binom.cdf(k, n, eps) > delta:
            break
        last = i
    return last


# ------------------------------------------------------------------ main
def run(ds, suf=""):
    """suf '_ft': probes on the fine-tuned backbone (probs2_<ds>_ft.npz); outputs tagged <ds>_ft."""
    sp = C.splits2(ds); idx = sp["cal"]; n = len(idx)
    P = np.load(os.path.join(C.CACHE, f"probs2_{ds}{suf}.npz")); y = P["y"][idx]
    P1 = {e: P[f"{R}|w3|{e}"][idx] for e in (6, 9, 12)}; P2 = P[f"{R}|w6r|12"][idx]
    a1 = {e: P1[e].argmax(1) for e in (6, 9, 12)}; Hh = {e: RT.H(P1[e]) for e in (6, 9, 12)}
    c6, c9, c12, c2 = (a1[6] == y), (a1[9] == y), (a1[12] == y), (P2.argmax(1) == y)
    d69, d912 = (a1[6] != a1[9]).astype(float), (a1[9] != a1[12]).astype(float); d_all = ((a1[6] != a1[9]) | (a1[9] != a1[12])).astype(float)
    fix = ~c12 & c2; e9, e12, e2, fcost, ref32 = costs(); E = (e9, e12, e2)
    tag = ds + suf; info = dict(ds=tag, n=n, fixes=int(fix.sum()), breaks=int((c12 & ~c2).sum()), acc_exit9=100 * c9.mean(), acc_exit12=100 * c12.mean(),
                acc_round2=100 * c2.mean(), disagree_9_12_pct=100 * d912.mean(), not_all_agree_pct=100 * d_all.mean(), disagree_6_9_pct=100 * d69.mean(),
                energy_stop9=e9, energy_round1=e12, energy_round1_plus_round2=e12 + e2)
    rng = np.random.default_rng(0); W = rng.multinomial(n, np.full(n, 1 / n), NB).astype(float); bix = rng.integers(0, n, (NBA, n))
    resample_mean = lambda v: W @ v / n

    # ================= PART A: gating only
    lab = c12.astype(int) * 2 + c2.astype(int)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(n), lab))
    X1 = RT.round1_signals(P1); pfix = RT.crossfit(X1, fix, "lr", folds); router = pfix - RT.crossfit(X1, c12 & ~c2, "lr", folds)
    pr1w = RT.crossfit(X1, ~c12, "lr", folds)            # AUROC uses the target-specific router: P(fix) or P(round-1 wrong)
    S = {TVIT: Hh[12], "entropy at exit 9": Hh[9], "mean entropy 9/12": Hh[9] + Hh[12], "max entropy 9/12": np.maximum(Hh[9], Hh[12]),
         "PABEE-style patience 1: exits 9/12 disagree": d912, "PABEE-style patience 2: not all of 6/9/12 agree": d_all,
         "agreement first, then entropy at 12 (lexicographic)": 2 * d912 + Hh[12], RULE: Hh[9] + Hh[12] + d912,
         "ablation: learned router LR (cross-fitted)": router}
    base = c12.astype(float); g2 = c2.astype(float) - base
    curves = {k: RT.curve_counts(order_of(v), g2, base, W) for k, v in S.items()}
    point = {k: RT.curve_counts(order_of(v), g2, base, np.ones((1, n)))[0] for k, v in S.items()}
    # AUROC: rule minus each baseline
    au = []
    for tname, t in (("fix (round 2 helps)", fix), ("round-1 wrong", ~c12)):
        Sx = dict(S); Sx["ablation: learned router LR (cross-fitted)"] = pfix if tname.startswith("fix") else pr1w
        ra = auc(t, S[RULE]); dr = {k: [] for k in S}
        for ix in bix:
            if t[ix].all() or (~t[ix]).all():
                continue
            r = auc(t[ix], S[RULE][ix])
            for k in S:
                dr[k].append(r - auc(t[ix], Sx[k][ix]))
        for k in S:
            if k != RULE:
                au.append(dict(ds=tag, target=tname, baseline=k, auroc_rule=ra, auroc_baseline=auc(t, Sx[k]), d=ra - auc(t, Sx[k]),
                               d_lo=np.percentile(dr[k], 2.5), d_hi=np.percentile(dr[k], 97.5)))
    # accuracy at matched calls (incl. the PABEE operating points)
    pts = {"10%": 0.10, "20%": 0.20, "30%": 0.30, "PABEE patience-1 point": d912.mean(), "PABEE patience-2 point": d_all.mean()}
    acc = []
    for pn, f in pts.items():
        k = int(round(f * n))
        for b in S:
            if b == RULE:
                continue
            d = 100 * (curves[RULE][:, k] - curves[b][:, k])
            acc.append(dict(ds=tag, calls=pn, calls_pct=100 * k / n, baseline=b, acc_rule=100 * point[RULE][k], acc_baseline=100 * point[b][k],
                            d=100 * (point[RULE][k] - point[b][k]), d_lo=np.percentile(d, 2.5), d_hi=np.percentile(d, 97.5)))
    # round-2 calls needed to reach a target accuracy: rule vs each baseline
    calls = []
    tg = {"= round 2 on every image": (resample_mean(c2.astype(float)), c2.mean())}
    for pn in ("PABEE patience-1 point", "PABEE patience-2 point"):
        k = int(round(pts[pn] * n)); key = "PABEE-style patience 1: exits 9/12 disagree" if "1" in pn else "PABEE-style patience 2: not all of 6/9/12 agree"
        tg[f"= {pn} accuracy"] = (curves[key][:, k], point[key][k])
    for tn, (tv, tp) in tg.items():
        cr = RT.calls_needed(curves[RULE], tv); pr = RT.calls_needed(point[RULE][None], np.array([tp]))[0]
        for b in S:
            if b == RULE:
                continue
            cb = RT.calls_needed(curves[b], tv); pb = RT.calls_needed(point[b][None], np.array([tp]))[0]; cut = 100 * (1 - cr / np.maximum(cb, 1e-9))
            calls.append(dict(ds=tag, target=tn, target_acc=100 * tp, baseline=b, calls_rule=100 * pr, calls_baseline=100 * pb,
                              cut_pct=100 * (1 - pr / pb) if pb > 0 else np.nan, cut_lo=np.percentile(cut, 2.5), cut_hi=np.percentile(cut, 97.5)))

    # ================= PART B: exit-9 stop + answer exit, cross-fitted halves
    halves = [h for _, h in StratifiedKFold(2, shuffle=True, random_state=0).split(np.zeros(n), y)]
    g3, g1 = np.r_[-1, np.linspace(0, 3, 151)], np.r_[-1, np.linspace(0, 1, 151)]
    never = np.array([-1.0]); s9r, s9e = Hh[6] + Hh[9] + d69, Hh[9]
    fams = [Family(TVIT + " (native: no exit-9 stop, answer exit 12)", np.full(n, 9.), Hh[12], never, g1, answer_rule=False),
            Family("rule gating only (answer exit 12)", np.full(n, 9.), S[RULE], never, g3, answer_rule=False),
            Family("rule + answer-exit rule", np.full(n, 9.), S[RULE], never, g3),
            Family("rule + answer-exit rule + exit-9 stop", s9r, S[RULE], g3, g3),
            Family("entropy + answer-exit rule + exit-9 stop (same machinery)", s9e, Hh[12], g1, g1),
            # POST-HOC (added after seeing Part A: the rule ties agreement-first ranking): agreement first, entropy as tie-break
            Family("POST-HOC agreement-first cascade (2*1[a6!=a9]+H9, 2*1[a9!=a12]+H12)", 2 * d69 + Hh[9], 2 * d912 + Hh[12], g3, g3)]
    pabee = outcome(0.5, 0.5, False, d69, d912, c9, c12, c2, *E)
    eb = []; oo = {}
    for f in fams:
        for B in BUDGETS:
            c, e, st9, th, cfg = crossfit_budget(f, halves, c9, c12, c2, E, budget=B); oo[(f.name, B)] = (c, e)
            eb.append(dict(ds=tag, family=f.name, budget=B, acc=100 * c.mean(), energy=e.mean(), stop9_pct=100 * st9.mean(), think_pct=100 * th.mean(), cfg=json.dumps(cfg)))
        B = float(pabee[1].mean()); c, e, st9, th, cfg = crossfit_budget(f, halves, c9, c12, c2, E, budget=B); oo[(f.name, "pabee")] = (c, e)
        eb.append(dict(ds=tag, family=f.name, budget=B, acc=100 * c.mean(), energy=e.mean(), stop9_pct=100 * st9.mean(), think_pct=100 * th.mean(), cfg=json.dumps(cfg), note="at PABEE cascade energy"))
    eb.append(dict(ds=tag, family="PABEE-style cascade (stop at 9 iff a6=a9, at 12 iff a9=a12)", budget=np.nan, acc=100 * pabee[0].mean(),
                   energy=pabee[1].mean(), stop9_pct=100 * pabee[2].mean(), think_pct=100 * pabee[3].mean(), cfg=""))
    EB = pd.DataFrame(eb)
    # paired differences at matched budgets: lead (rule + answer + exit-9) vs native ThinkingViT, vs entropy with same machinery, vs PABEE
    lead = fams[3].name; dB = []
    for B in list(BUDGETS) + ["pabee"]:
        cl, el = oo[(lead, B)]
        comps = [(fams[0].name, oo[(fams[0].name, B)]), (fams[4].name, oo[(fams[4].name, B)]), (fams[2].name, oo[(fams[2].name, B)]), (fams[5].name, oo[(fams[5].name, B)])]
        if B == "pabee":
            comps.append(("PABEE-style cascade", pabee[:2]))
        for nm, (cb, ebb) in comps:
            d = 100 * resample_mean(cl - cb); de = resample_mean(el - ebb)
            dB.append(dict(ds=tag, budget=B, baseline=nm, acc_lead=100 * cl.mean(), acc_baseline=100 * cb.mean(), d_acc=100 * (cl - cb).mean(),
                           d_lo=np.percentile(d, 2.5), d_hi=np.percentile(d, 97.5), energy_lead=el.mean(), energy_baseline=ebb.mean(),
                           d_energy=(el - ebb).mean(), d_energy_lo=np.percentile(de, 2.5), d_energy_hi=np.percentile(de, 97.5)))
    # energy to reach always-round-2 accuracy (target set on the selection half), out-of-half energy and accuracy
    tgt = lambda sel: c2[sel].mean(); er = []; ot = {}
    for f in fams:
        c, e, st9, th, cfg = crossfit_budget(f, halves, c9, c12, c2, E, target=tgt); ot[f.name] = (c, e, st9, th)
        er.append(dict(ds=tag, family=f.name, acc=100 * c.mean(), acc_round2=100 * c2.mean(), energy_b1=e.mean(), energy_b32=energy_b32(st9, th, fcost, ref32),
                       stop9_pct=100 * st9.mean(), think_pct=100 * th.mean(), cfg=json.dumps(cfg)))
    for nm in (fams[0].name, fams[1].name, fams[2].name, fams[4].name, fams[5].name):
        de = resample_mean(ot[lead][1] - ot[nm][1]); da = 100 * resample_mean(ot[lead][0] - ot[nm][0])
        er.append(dict(ds=tag, family=f"DIFF lead minus [{nm}]", acc=100 * (ot[lead][0] - ot[nm][0]).mean(), energy_b1=(ot[lead][1] - ot[nm][1]).mean(),
                       cfg=json.dumps(dict(d_energy_ci=[np.percentile(de, 2.5), np.percentile(de, 97.5)], d_acc_ci=[np.percentile(da, 2.5), np.percentile(da, 97.5)]))))
    ER = pd.DataFrame(er)

    # ================= PART C: fixed-sequence testing (risk-controlled thresholds)
    fr = []
    gr3, gr1 = np.r_[-1, np.linspace(0, 3, 301)], np.r_[-1, np.linspace(0, 1, 301)]
    rfams = [(TVIT + " (native)", None, Hh[12], None, gr1, False), ("rule gating + answer-exit rule (no exit-9 stop)", None, S[RULE], None, gr3, True),
             ("rule + answer-exit rule + exit-9 stop", s9r, S[RULE], gr3, gr3, True), ("entropy + answer-exit rule + exit-9 stop", s9e, Hh[12], gr1, gr1, True),
             ("POST-HOC agreement-first cascade", 2 * d69 + Hh[9], 2 * d912 + Hh[12], gr3, gr3, True),
             ("PABEE-style cascade (no threshold)", d69, d912, np.array([-1., 0.5]), np.array([-1., 0.5]), False)]
    for eps in EPS:
        for hi, (Sh, Th) in enumerate((halves, halves[::-1])):
            for name, sc9, sc12, ag, bg, arule in rfams:
                early = sc9 is not None; e1, e2s = (eps / 2, eps / 2) if early else (eps, 0.)
                # answer exit per b, chosen on S among images stopping at 12 (stage-1 policy: no exit-9 stop)
                ans = np.zeros(len(bg), bool)
                if arule:
                    for j, b in enumerate(bg):
                        m = sc12[Sh] <= b; ans[j] = c9[Sh][m].sum() > c12[Sh][m].sum()
                st1 = lambda j, H_: ((sc12[H_] <= bg[j]) & ~(c9[H_] if ans[j] else c12[H_]) & c2[H_]).sum()
                jb = fst(lambda j: st1(j, Th), bg, len(Th), e1, DELTA / 2)
                b = bg[max(jb, 0)] if jb >= 0 else -1.0; a9 = bool(ans[max(jb, 0)]) if jb >= 0 else False
                a = -1.0
                if early:
                    st2 = lambda i, H_: ((sc9[H_] <= ag[i]) & ~c9[H_] & c2[H_]).sum()
                    ia = fst(lambda i: st2(i, Th), ag, len(Th), e2s, DELTA / 2); a = ag[ia] if ia >= 0 else -1.0
                s9v = sc9 if early else np.full(n, 9.)
                row = dict(ds=tag, eps=eps, delta=DELTA, test_half=hi, family=name, a=a, b=b, answer_exit=9 if a9 else 12)
                for part, H_ in (("T", Th), ("S_check", Sh)):
                    c, e, st9, th = outcome(a, b, a9, s9v[H_], sc12[H_], c9[H_], c12[H_], c2[H_], *E)
                    row.update({f"{part}_lostfix_pct": 100 * (~c.astype(bool) & c2[H_]).mean(), f"{part}_acc_drop_vs_round2": 100 * (c2[H_].mean() - c.mean()),
                                f"{part}_energy": e.mean(), f"{part}_think_pct": 100 * th.mean(), f"{part}_stop9_pct": 100 * st9.mean()})
                fr.append(row)
    FR = pd.DataFrame(fr)
    for nm, df in (("info", pd.DataFrame([info])), ("A_auroc", pd.DataFrame(au)), ("A_acc", pd.DataFrame(acc)), ("A_calls", pd.DataFrame(calls)),
                   ("B_budget", EB), ("B_budget_diff", pd.DataFrame(dB)), ("B_target", ER), ("C_fst", FR)):
        df.to_csv(os.path.join(OUT, f"{nm}_{tag}.csv"), index=False)
    return info


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 60)
    suf = "_ft" if "--ft" in sys.argv else ""
    for ds in [a for a in sys.argv[1:] if not a.startswith("--")] or ["flowers", "cifar100", "dtd", "woof"]:
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in run(ds, suf).items()}), flush=True)

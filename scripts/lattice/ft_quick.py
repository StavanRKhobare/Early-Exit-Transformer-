# Quick check on the FINE-TUNED Flowers ThinkingViT (ft_flowers.pt), CAL ONLY (holdout not read), no new backbone training.
# Do depth exits still save energy once the backbone is fine-tuned?
# Exit-12 and round-2 answers/entropies come from ThinkingViT's own fine-tuned heads (native, untouched). Depth exits at
# round-1 blocks 6 and 9 are new probes (LayerNorm + Linear on [CLS, patch-mean], probes.fit) fitted on cal half A only,
# never on the fine-tuning images: the probe fitted on all of A answers on half B; on A itself 5-fold out-of-fold
# probabilities are used for every choice made on A (temperature, answer exit, thresholds). Then A and B are swapped, so
# every cal image gets an out-of-half outcome. Halves = steps23 halves (StratifiedKFold(2, seed 0) by class).
# Families (policy machinery of steps23.py, budgets / target chosen on the selection half):
#   native: ThinkingViT, entropy of its round-1 head decides round 2; no depth exits
#   entropy + depth exits: s9 = H9 (exit-9 stop), s12 = H12 (native), answer-exit rule
#   agreement rule (lead): s9 = H6 + H9 + 1[a6 != a9], s12 = H9 + H12 + 1[a9 != a12], answer-exit rule
#   PABEE-style cascade (reference, no thresholds)
# Energy: steps23.costs (provisional Phase 0 GPU table; LATTICE_COSTS=gpu|cpu -> clean step-3 tables, exit probes included in seg ops). Paired bootstrap 2,000.
# Usage: [LATTICE_COSTS=gpu|cpu] .venv/bin/python scripts/lattice/ft_quick.py [flowers|dtd]      Output: outputs/results/lattice/steps23/ftq_*.csv
import os, sys, json, numpy as np, pandas as pd, torch, torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C, rethink as RT, steps23 as S
from probes import fit, GT

ds = next((a for a in sys.argv[1:] if not a.startswith("--")), "flowers"); DEV = "cuda"; R = 224; NB = 2000; BUD = (0.40, 0.50, 0.60)


def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def probe_probs(X, y, A, B):
    """Probe fitted on A -> probabilities on B; 5-fold out-of-fold probabilities on A. Temperature fitted on A's OOF logits."""
    Xt = torch.from_numpy(X).float().to(DEV); yt = torch.from_numpy(y).long().to(DEV); K = C.NCLS[ds]; z = np.zeros((len(y), K), np.float32)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(A)), y[A]):
        h = fit(Xt[A[tr]], yt[A[tr]], ncls=K)
        with torch.no_grad():
            z[A[te]] = h(Xt[A[te]]).cpu().numpy()
    h = fit(Xt[A], yt[A], ncls=K)
    with torch.no_grad():
        z[B] = h(Xt[B]).cpu().numpy()
    zA = torch.from_numpy(z[A]); T = float(GT[torch.stack([F.cross_entropy(zA / t, yt[A].cpu()) for t in GT]).argmin()])
    return softmax(z / T), T


def main():
    sp = C.splits2(ds); idx = sp["cal"]; n = len(idx)
    Fz = np.load(os.path.join(C.CACHE, f"feats2_{ds}_ft.npz")); y = Fz["y"][idx].astype(int)
    p12, p2 = softmax(Fz[f"{R}|w3|12|lens"][idx].astype(np.float32)), softmax(Fz[f"{R}|w6r|12|lens"][idx].astype(np.float32))
    a12, H12 = p12.argmax(1), RT.H(p12); c12, c2 = a12 == y, p2.argmax(1) == y
    X = {e: np.concatenate([Fz[f"{R}|w3|{e}|cls"][idx], Fz[f"{R}|w3|{e}|mean"][idx]], 1).astype(np.float32) for e in (6, 9)}
    halves = [h for _, h in StratifiedKFold(2, shuffle=True, random_state=0).split(np.zeros(n), y)]
    E = S.costs(); e9, e12, e2, fcost, ref32 = E; E3 = (e9, e12, e2)
    # per direction d (select on halves[d], evaluate on the other): probe probabilities for all cal images
    D = []; info = dict(ds=ds + "_ft", n=n, acc_round1_native=100 * c12.mean(), acc_round2_native=100 * c2.mean(), fixes=int((~c12 & c2).sum()),
                        breaks=int((c12 & ~c2).sum()), energy_stop9=e9, energy_round1=e12, energy_round1_plus_round2=e12 + e2)
    for d in (0, 1):
        A, B = halves[d], halves[1 - d]; P = {}; T = {}
        for e in (6, 9):
            P[e], T[e] = probe_probs(X[e], y, A, B)
        a6, a9 = P[6].argmax(1), P[9].argmax(1); H6, H9 = RT.H(P[6]), RT.H(P[9]); c9 = a9 == y
        d69, d912 = (a6 != a9).astype(float), (a9 != a12).astype(float)
        D.append(dict(c9=c9, fams=[S.Family("native ThinkingViT (round-1 entropy, 2 exits)", np.full(n, 9.), H12, np.array([-1.]), np.r_[-1, np.linspace(0, 1, 151)], answer_rule=False),
                                   S.Family("entropy + depth exits (exit-9 stop, answer-exit rule)", H9, H12, np.r_[-1, np.linspace(0, 1, 151)], np.r_[-1, np.linspace(0, 1, 151)]),
                                   S.Family("agreement rule (lead)", H6 + H9 + d69, H9 + H12 + d912, np.r_[-1, np.linspace(0, 3, 151)], np.r_[-1, np.linspace(0, 3, 151)])],
                      pabee=(d69, d912)))
        for e in (6, 9):
            info[f"half{d}_probe{e}_acc_out_of_half"] = 100 * (P[e].argmax(1)[B] == y[B]).mean(); info[f"half{d}_probe{e}_acc_oof_selection"] = 100 * (P[e].argmax(1)[A] == y[A]).mean()
            info[f"half{d}_probe{e}_T"] = T[e]
        info[f"half{d}_disagree_9_12_pct_out_of_half"] = 100 * d912[B].mean()
    names = [f.name for f in D[0]["fams"]]
    info["acc_exit9_probe_out_of_half"] = 100 * np.mean(np.concatenate([D[d]["c9"][halves[1 - d]] for d in (0, 1)]))

    def run(k, **kw):
        """Family k, both directions; out-of-half per-image correctness / energy / stop9 / think."""
        co, eo, s9o, tho = np.zeros(n), np.zeros(n), np.zeros(n, bool), np.zeros(n, bool); cfg = []
        for d in (0, 1):
            ev = halves[1 - d]; c, e, st9, th, cf = S.crossfit_budget(D[d]["fams"][k], halves if d == 0 else halves[::-1], D[d]["c9"], c12, c2, E3, **kw)
            co[ev], eo[ev], s9o[ev], tho[ev] = c[ev], e[ev], st9[ev], th[ev]; cfg.append(cf[0])
        return co, eo, s9o, tho, cfg
    W = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), NB).astype(float); rm = lambda v: W @ v / n
    pairs = [(2, 0), (1, 0), (2, 1)]; rows = []; diffs = []
    # accuracy at budgets
    for b in BUD:
        out = {k: run(k, budget=b) for k in range(3)}
        for k in range(3):
            c, e, st9, th, cfg = out[k]; feas = e.mean() <= b + 0.01
            rows.append(dict(setting=f"budget {b}", family=names[k], feasible=feas, acc=100 * c.mean() if feas else np.nan, energy=e.mean(),
                             stop9_pct=100 * st9.mean(), think_pct=100 * th.mean(), cfg=json.dumps(cfg)))
        for i, j in pairs:
            if out[j][1].mean() > b + 0.01:
                diffs.append(dict(setting=f"budget {b}", comparison=f"{names[i]} minus {names[j]}", note=f"{names[j]} infeasible (min energy {e12:.3f})")); continue
            da = 100 * rm(out[i][0] - out[j][0])
            diffs.append(dict(setting=f"budget {b}", comparison=f"{names[i]} minus {names[j]}", d_acc=100 * (out[i][0] - out[j][0]).mean(),
                              d_acc_lo=np.percentile(da, 2.5), d_acc_hi=np.percentile(da, 97.5), d_energy=(out[i][1] - out[j][1]).mean()))
    # energy to match always-round-2 accuracy (target = round-2 accuracy of the selection half)
    out = {k: run(k, target=lambda sel: c2[sel].mean()) for k in range(3)}
    for k in range(3):
        c, e, st9, th, cfg = out[k]
        rows.append(dict(setting="match always-round-2", family=names[k], feasible=True, acc=100 * c.mean(), energy=e.mean(), energy_b32=S.energy_b32(st9, th, fcost, ref32),
                         stop9_pct=100 * st9.mean(), think_pct=100 * th.mean(), cfg=json.dumps(cfg)))
    for i, j in pairs:
        de = rm(out[i][1] - out[j][1]); da = 100 * rm(out[i][0] - out[j][0])
        diffs.append(dict(setting="match always-round-2", comparison=f"{names[i]} minus {names[j]}", d_energy=(out[i][1] - out[j][1]).mean(),
                          d_energy_lo=np.percentile(de, 2.5), d_energy_hi=np.percentile(de, 97.5), d_energy_rel_pct=100 * ((out[i][1] - out[j][1]).mean() / out[j][1].mean()),
                          d_acc=100 * (out[i][0] - out[j][0]).mean(), d_acc_lo=np.percentile(da, 2.5), d_acc_hi=np.percentile(da, 97.5)))
    rows.append(dict(setting="reference", family="always round 2", acc=100 * c2.mean(), energy=e12 + e2))
    rows.append(dict(setting="reference", family="round 1 only (native exit 12)", acc=100 * c12.mean(), energy=e12))
    for d in (0, 1):                                          # PABEE cascade on each evaluation half with that direction's probes
        ev = halves[1 - d]; c, e, st9, th = S.outcome(0.5, 0.5, False, *D[d]["pabee"], D[d]["c9"], c12, c2, *E3)
        rows.append(dict(setting="reference", family=f"PABEE-style cascade (eval half {1 - d})", acc=100 * c[ev].mean(), energy=e[ev].mean(), stop9_pct=100 * st9[ev].mean(), think_pct=100 * th[ev].mean()))
    o = os.path.join(C.OUT, "steps23"); ds_t = ds + ("_" + os.environ["LATTICE_COSTS"] if os.environ.get("LATTICE_COSTS") else ""); pd.DataFrame([info]).to_csv(f"{o}/ftq_info_{ds_t}.csv", index=False)
    pd.DataFrame(rows).to_csv(f"{o}/ftq_policies_{ds_t}.csv", index=False); pd.DataFrame(diffs).to_csv(f"{o}/ftq_diffs_{ds_t}.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20); pd.set_option("display.max_colwidth", 70)
    print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in info.items()}, indent=0))
    print(pd.DataFrame(rows).drop(columns="cfg").round(3).to_string()); print(pd.DataFrame(diffs).round(3).to_string())


if __name__ == "__main__":
    main()

# POST-HOC diagnosis of the Phase 0 NO-GO: is axis choice unpredictable, or is the policy just weak?
# Imagewoof, images in the top 25% entropy after the cheap pass (w3@128, exit 12). Counts which single move fixes them
# (W = recycle into 6 heads at 128; R2 = fresh w3 pass at 224), and how well 10-fold cross-validated logistic
# regressions separate "W only" from "R2 only" cases. Uses probe_train + policy_cal + val; holdout is never read.
# Output: outputs/results/lattice/phase0_diagnosis.json
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C, phase0 as P
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

D = P.load("woof"); A = np.load(os.path.join(C.CACHE, "feats_woof.npz"))
idx = np.r_[D["sp"]["probe_train"], D["sp"]["policy_cal"], D["sp"]["val"]]; n0 = P.NI[(128, "w3", 12)]
ent = D["ent"][n0][idx]; W = D["cor"][P.NI[(128, "w6r", 12)]][idx]; R = D["cor"][P.NI[(224, "w3", 12)]][idx]; F = D["cor"][P.NI[(224, "w6r", 12)]][idx]
unc = ent > np.quantile(ent, .75); out = dict(n_uncertain=int(unc.sum()), acc_cheap=100 * float(D["cor"][n0][idx][unc].mean()))
for k, m in (("W_only", W & ~R), ("R2_only", R & ~W), ("both", W & R), ("only_full", ~W & ~R & F), ("none", ~W & ~R & ~F)):
    out[f"pct_{k}"] = 100 * float(m[unc].mean())
out.update(acc_W=100 * float(W[unc].mean()), acc_R2=100 * float(R[unc].mean()), acc_full=100 * float(F[unc].mean()), acc_oracle_W_or_R2=100 * float((W | R)[unc].mean()))
keep = unc & ((W & ~R) | (R & ~W)); lab = (W & ~R)[keep]; X = np.c_[A["128|w3|12|cls"], A["128|w3|12|mean"]][idx][keep].astype(np.float32); S = P.signals(D, n0, idx)[keep]
out["n_axis_specific"] = int(keep.sum())
for name, XX, k in (("summary_signals", S, None), ("features_pca16", X, 16), ("features_pca64", X, 64), ("features_signals_pca32", np.c_[X, S], 32)):
    pipe = make_pipeline(*([StandardScaler()] + ([PCA(k, random_state=0)] if k else []) + [LogisticRegression(C=.1, max_iter=5000)]))
    out[f"auroc_{name}"] = float(roc_auc_score(lab, cross_val_predict(pipe, XX, lab, cv=10, method="predict_proba")[:, 1]))
json.dump(out, open(os.path.join(C.OUT, "phase0_diagnosis.json"), "w"), indent=1); print(json.dumps(out, indent=1))

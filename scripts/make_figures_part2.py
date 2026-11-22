# Figures for the work after 7 November 2026: resolution cascade (night 3), ThinkingViT Phase 0 (axis policy),
# and ThinkingViT + depth exits (Phase 1, cal split only, holdout unread). Reads saved logs/CSVs only; trains and measures nothing.
# Writes figures/6_*, 7_*, 8_* and appends their rows to figures/README.md (rows for these folders are replaced on re-run).
import os, re, json, shutil
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
R = os.path.join(ROOT, "outputs", "results"); L = os.path.join(R, "lattice"); FIG = os.path.join(ROOT, "figures")
INDEX = []

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "figure.dpi": 110, "savefig.dpi": 200,
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelsize": 10,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8,
    "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 2, "lines.markersize": 7,
})
# Colour follows the method, never its rank.
C_NATIVE, C_DEPTH, C_RULE, C_OTHER = ORANGE, BLUE, AQUA, VIOLET


def save(fig, folder, name, what, source):
    os.makedirs(os.path.join(FIG, folder), exist_ok=True)
    fig.savefig(os.path.join(FIG, folder, name), bbox_inches="tight"); plt.close(fig)
    INDEX.append((folder, name, what, source)); print("saved", folder, name)


def note(fig, text):
    fig.text(0.01, -0.02, text, fontsize=8, color=MUTED, va="top", wrap=True)


def bar_labels(ax, bars, fmt="{:.1f}", dy=0.5):
    for b in bars:
        h = b.get_height()
        if np.isfinite(h):
            ax.text(b.get_x() + b.get_width() / 2, h + dy, fmt.format(h), ha="center", va="bottom", fontsize=8, color=INK2)


# ======================= 6. Resolution cascade (CIFAR-10, night 3) =======================
F6 = "6_resolution_cascade"


def fig_zero_shot():
    d = pd.read_csv(os.path.join(R, "elastic", "res_zeroshot.csv"))
    d = d[d.model == "b0"]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(d.res, d.val, color=BLUE, marker="o")
    for _, r in d[d.res.isin([96, 128, 160, 224])].iterrows():
        ax.annotate(f"{r.val:.1f}% ({int(r.tokens)} tokens)", (r.res, r.val), textcoords="offset points", xytext=(6, -14), fontsize=8, color=INK2)
    ax.set_xlabel("Input resolution (pixels)"); ax.set_ylabel("Validation accuracy (%)")
    ax.set_title("CIFAR-10 B0, no retraining: accuracy holds down to 160 px")
    note(fig, "CIFAR-10 images are 32x32 upsampled to 224, so most of the 196 tokens repeat their neighbours. Source: elastic/res_zeroshot.csv")
    save(fig, F6, "zero_shot_resolution.png", "B0 evaluated at lower input resolutions without retraining", "elastic/res_zeroshot.csv")


def parse_res_log(path):
    rows = []
    for line in open(path):
        m = re.search(r"epoch (\d+)/\d+ loss ([\d.]+).*?\| val (.*?) \|", line)
        if m:
            for kv in m.group(3).split():
                res, acc = kv.split(":")
                rows.append(dict(epoch=int(m.group(1)), loss=float(m.group(2)), res=int(res), val=float(acc)))
    return pd.DataFrame(rows)


def fig_elastic_training():
    e = parse_res_log(os.path.join(R, "elastic", "train_elastic.log"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    cols = {64: MAGENTA, 96: YELLOW, 128: AQUA, 160: VIOLET, 224: BLUE}
    for res, g in e.groupby("res"):
        axes[0].plot(g.epoch, g.val, marker="o", color=cols[res], label=f"{res} px")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Validation accuracy (%)"); axes[0].legend(loc="lower right", ncol=2)
    axes[0].set_title("One elastic ViT-Tiny, accuracy at each resolution"); axes[0].set_xlim(0.8, 5.6)
    lo = e.drop_duplicates("epoch")
    axes[1].plot(lo.epoch, lo.loss, marker="o", color=BLUE, label="Elastic (sandwich + in-place KD)")
    for tag, col in (("r128", AQUA), ("r160", VIOLET)):
        p = os.path.join(R, "elastic", f"train_{tag}.log")
        if os.path.exists(p):
            g = parse_res_log(p).drop_duplicates("epoch")
            axes[1].plot(g.epoch, g.loss, marker="s", color=col, label=f"Dedicated {tag}")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Training loss"); axes[1].legend(); axes[1].set_xticks(range(1, 6)); axes[1].set_title("Training loss")
    note(fig, "Seed 0, 5 epochs, 20k CIFAR-10 images, GTX 1650 (thermally throttled). Losses are not directly comparable: the elastic loss sums two resolutions plus KD. Source: elastic/train_*.log")
    save(fig, F6, "elastic_training_curves.png", "Elastic-resolution backbone: validation accuracy per resolution and loss per epoch", "elastic/train_elastic.log, train_r128.log, train_r160.log")


def fig_elastic_vs_dedicated():
    res = [128, 160, 224]; el = [95.80, 96.65, 96.90]; ded = [95.67, 96.65, 96.97]
    x = np.arange(len(res)); w = 0.38
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    b1 = ax.bar(x - w / 2 - 0.01, el, w, color=BLUE, label="Elastic (one set of weights)")
    b2 = ax.bar(x + w / 2 + 0.01, ded, w, color=ORANGE, label="Dedicated model per resolution")
    bar_labels(ax, b1, "{:.2f}", 0.03); bar_labels(ax, b2, "{:.2f}", 0.03)
    ax.set_xticks(x, [f"{r} px" + (" (B0)" if r == 224 else f" (r{r})") for r in res]); ax.set_ylim(95, 97.4)
    ax.set_ylabel("Validation accuracy (%)"); ax.legend(loc="upper left"); ax.set_title("Elastic backbone matches three dedicated models")
    note(fig, "Validation, 4,000 images (SE about 0.3 pts). Values from elastic/res_zeroshot.csv and train_r128/r160 logs.")
    save(fig, F6, "elastic_vs_dedicated.png", "Elastic backbone vs dedicated single-resolution models", "elastic/train_*.log")


def fig_cascade_test():
    d = pd.read_csv(os.path.join(R, "elastic", "selection_duo", "selection_test.csv"))
    d = d[(d.rule == "Pareto FST exact (CP)") & (d.family.isin(["cascade", "b0"])) & (d.eps.isin([0.25, 0.5]))]
    regs = [("cuda_laptop_b32", "GPU b32"), ("cpu_laptop_b32", "CPU b32"), ("cpu_laptop_b1", "CPU b1"), ("cuda_laptop_b1", "GPU b1")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    for ax, eps in zip(axes, (0.25, 0.5)):
        x = np.arange(len(regs)); w = 0.38
        for k, (fam, col, lab) in enumerate((("b0", ORANGE, "B0 + exits"), ("cascade", BLUE, "r128 -> B0 cascade"))):
            vals, diffs = [], []
            for reg, _ in regs:
                r = d[(d.family == fam) & (d.reg == reg) & (d.eps == eps)]
                vals.append(r.saved_test.iloc[0] if len(r) else np.nan); diffs.append(r.diff_test.iloc[0] if len(r) else np.nan)
            bars = ax.bar(x + (k - 0.5) * (w + 0.02), vals, w, color=col, label=lab)
            for b, dv in zip(bars, diffs):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.0f}%\n{dv:+.2f}", ha="center", fontsize=7.5, color=INK2)
        ax.set_xticks(x, [r[1] for r in regs]); ax.set_title(f"Accuracy limit {eps} pts"); ax.set_ylim(0, 72)
    axes[0].set_ylabel("Energy saved vs B0 (%, predicted)"); axes[0].legend(loc="upper left")
    note(fig, "CIFAR-10 test set, read once after designs were locked (B0 96.70%). Label under each value: test accuracy change in points. Savings are PREDICTED from cost tables "
              "(GPU table is float16, see audit). Same exact-bound Pareto selection for both. Source: elastic/selection_duo/selection_test.csv")
    save(fig, F6, "cascade_vs_b0_exits_test.png", "Resolution cascade vs B0 + exits under the same certified selection (test, predicted savings)", "elastic/selection_duo/selection_test.csv")


# ======================= 7. ThinkingViT Phase 0: per-image axis choice =======================
F7 = "7_thinkingvit_phase0"


def fig_phase0():
    for ds in ("woof", "nette"):
        src = os.path.join(L, "figures", f"phase0_{ds}.png")
        if os.path.exists(src):
            os.makedirs(os.path.join(FIG, F7), exist_ok=True); shutil.copy(src, os.path.join(FIG, F7, f"phase0_{ds}.png"))
            INDEX.append((F7, f"phase0_{ds}.png", f"Phase 0 accuracy vs measured GPU energy, policy vs fixed paths ({'Imagewoof' if ds == 'woof' else 'Imagenette'}; made by phase0_report.py)", f"lattice/figures/phase0_{ds}.png"))
    j = json.load(open(os.path.join(L, "phase0_diagnosis.json")))
    labels = ["Either move fixes it", "Width only", "Resolution only", "Only both together", "Nothing fixes it"]
    vals = [j["pct_both"], j["pct_W_only"], j["pct_R2_only"], j["pct_only_full"], j["pct_none"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw=dict(width_ratios=[1.5, 1]))
    ax = axes[0]
    bars = ax.barh(labels[::-1], vals[::-1], color=[MUTED, MUTED, VIOLET, AQUA, BLUE])
    for b in bars:
        ax.text(b.get_width() + 1, b.get_y() + b.get_height() / 2, f"{b.get_width():.1f}%", va="center", fontsize=8, color=INK2)
    ax.set_xlabel("Share of the 25% most uncertain images (%)"); ax.set_xlim(0, 100)
    ax.set_title(f"Which move fixes an uncertain image? (n = {j['n_uncertain']})")
    ax = axes[1]
    names = ["Summary\nsignals", "Features\nPCA-16", "Features\nPCA-64", "Features\n+ signals"]
    au = [j["auroc_summary_signals"], j["auroc_features_pca16"], j["auroc_features_pca64"], j["auroc_features_signals_pca32"]]
    bars = ax.bar(range(4), au, color=BLUE, width=0.6)
    bar_labels(ax, bars, "{:.2f}", 0.005)
    ax.axhline(0.5, color=RED, lw=1.2, ls="--"); ax.text(3.35, 0.505, "chance", color=RED, fontsize=8, ha="right")
    ax.set_xticks(range(4), names, fontsize=8); ax.set_ylim(0.4, 0.7); ax.set_ylabel("AUROC")
    ax.set_title("Predicting width vs resolution")
    note(fig, "\nImagewoof, frozen ThinkingViT, cheap pass = 3 heads at 128 px. Only ~12% of uncertain images need a specific axis, and which one is near-unpredictable. This is why Phase 0 was NO-GO. Source: lattice/phase0_diagnosis.json")
    save(fig, F7, "phase0_why_no_go.png", "Why the axis policy failed: most uncertain images are fixed by any extra compute; axis need is unpredictable", "lattice/phase0_diagnosis.json")

    d = pd.read_csv(os.path.join(L, "phase0_perbudget.csv")); d = d[d.ds == "woof"]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for reg, col in (("batch 1", BLUE), ("batch 32 grouped", ORANGE)):
        g = d[d.regime == reg]
        ax.plot(g.budget * 100, g["diff"], marker="o", color=col, label=reg)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xlabel("Energy budget (% of a full 6-head 224 px pass, measured fp32 GPU)"); ax.set_ylabel("Policy minus best fixed path (pts)")
    ax.legend(); ax.set_title("Per-image axis policy vs best fixed path (Imagewoof)")
    note(fig, "Negative = the fixed path is more accurate at the same energy. Best fixed path and policy settings chosen on policy_cal, scored on val. Source: lattice/phase0_perbudget.csv")
    save(fig, F7, "phase0_policy_minus_fixed.png", "Phase 0 per-budget accuracy difference, policy minus best fixed path", "lattice/phase0_perbudget.csv")


# ======================= 8. ThinkingViT + depth exits (Phase 1, cal split) =======================
F8 = "8_thinkingvit_depth_exits"
DSN = {"flowers": "Flowers-102", "cifar100": "CIFAR-100", "dtd": "DTD", "woof": "Imagewoof (clean)"}


def fig_stage_costs():
    m = json.load(open(os.path.join(L, "holdout_dry", "meta.json")))["costs"]
    stages = ["Round 1 to block 9", "Round 1 to block 12", "Round 1 + round 2"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, cm in zip(axes, ("GPU", "GPU+host", "CPU")):
        x = np.arange(3); w = 0.38
        for k, (b, col) in enumerate((("1", BLUE), ("32", ORANGE))):
            bars = ax.bar(x + (k - 0.5) * (w + 0.02), m[cm][b], w, color=col, label=f"batch {b}")
            bar_labels(ax, bars, "{:.2f}", 0.02)
        ax.set_xticks(x, stages, rotation=15, ha="right"); ax.set_title(cm)
    axes[0].set_ylabel("Measured energy (full 6-head pass = 1)"); axes[0].legend(loc="upper left")
    note(fig, "fp32, 224 px, ThinkingViT DeiT-Tiny 3H->6H. GPU = NVML; GPU+host adds the CPU package (RAPL) during the GPU run; CPU = RAPL. "
              "GPU starts at 70 C, no throttling. Source: lattice/costs2_{gpu,cpu}_fp32_r224.csv via holdout_dry/meta.json")
    save(fig, F8, "measured_stage_costs.png", "Measured energy of each inference stage (GPU, GPU+host, CPU; batch 1 and 32)", "lattice/costs2_*_fp32_r224.csv")


def fig_energy_to_match():
    p = pd.read_csv(os.path.join(L, "holdout_dry", "primary.csv"))
    p = p[p.metric == "energy to match always-round-2"]
    settings = [("flowers", "frozen"), ("cifar100", "frozen"), ("dtd", "frozen"), ("woof", "frozen"), ("flowers", "finetuned")]
    combos = [("GPU", 1), ("GPU", 32), ("CPU", 1), ("CPU", 32)]
    fig, axes = plt.subplots(1, len(settings), figsize=(15, 3.9), sharey=True)
    for ax, (ds, st) in zip(axes, settings):
        g = p[(p.ds == ds) & (p.setting == st)]
        x = np.arange(len(combos)); w = 0.38
        nat = [g[(g.cost == c) & (g.batch == b)].energy_base.iloc[0] for c, b in combos]
        dep = [g[(g.cost == c) & (g.batch == b)].energy_fam.iloc[0] for c, b in combos]
        ax.bar(x - w / 2 - 0.01, nat, w, color=C_NATIVE, label="Native ThinkingViT")
        bars = ax.bar(x + w / 2 + 0.01, dep, w, color=C_DEPTH, label="ThinkingViT + depth exits")
        for b, n, dd in zip(bars, nat, dep):
            ax.text(b.get_x() + b.get_width() / 2, dd + 0.02, f"-{100 * (1 - dd / n):.0f}%", ha="center", fontsize=8, color=INK2)
        r = g.iloc[0]
        ax.set_title(f"{DSN[ds]}{' (fine-tuned)' if st == 'finetuned' else ''}", fontsize=10)
        ax.text(0.02, 0.99, f"accuracy: {r.acc_fam:.1f} (exits) vs {r.acc_base:.1f} (native)", transform=ax.transAxes, fontsize=8, color=INK2, va="top")
        ax.set_xticks(x, [f"{c} b{b}" for c, b in combos], rotation=30, ha="right")
    axes[0].set_ylabel("Energy per image (full 6-head pass = 1)")
    h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper right", ncol=2, fontsize=9)
    fig.suptitle("Energy needed to match 'always run round 2' accuracy", x=0.01, ha="left", fontweight="bold")
    note(fig, "DRY RUN on the calibration split only (thresholds chosen on one half, scored on the other half). The holdout has NOT been read. "
              "'acc' = depth exits vs native on the scoring half. DTD and Imagewoof miss the target (small n: 470 and 125 images), so their savings are not like-for-like. "
              "Source: lattice/holdout_dry/primary.csv")
    save(fig, F8, "energy_to_match_round2.png", "PRIMARY result (cal-only dry run): energy to reach always-round-2 accuracy, native ThinkingViT vs + depth exits", "lattice/holdout_dry/primary.csv")


def fig_budget_curves():
    fams = [("ThinkingViT: entropy at exit 12 (native: no exit-9 stop, answer exit 12)", "Native ThinkingViT", C_NATIVE, "o"),
            ("entropy + answer-exit rule + exit-9 stop (same machinery)", "+ depth exits (entropy)", C_DEPTH, "s"),
            ("rule + answer-exit rule + exit-9 stop", "+ depth exits (agreement rule)", C_RULE, "^"),
            ("PABEE-style cascade (stop at 9 iff a6=a9, at 12 iff a9=a12)", "PABEE-style cascade (no threshold)", C_OTHER, "D")]
    sets = [("flowers", "Flowers-102, frozen"), ("cifar100", "CIFAR-100, frozen"), ("flowers_ft", "Flowers-102, fine-tuned"), ("dtd_ft", "DTD, fine-tuned")]
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.9))
    for ax, (ds, title) in zip(axes, sets):
        f = os.path.join(L, "steps23", f"B_budget_{ds}.csv")
        if not os.path.exists(f):
            ax.set_visible(False); continue
        d = pd.read_csv(f)
        for fam, lab, col, mk in fams:
            if fam.startswith("PABEE"):
                g = d[d.family == fam]
                if len(g): ax.plot(g.energy.iloc[0] * 100, g.acc.iloc[0], marker=mk, color=col, ls="none", label=lab)
                continue
            g = d[d.family == fam].dropna(subset=["budget"]).sort_values("budget")
            ax.plot(g.budget * 100, g.acc, marker=mk, color=col, label=lab, ms=5)
        ax.set_title(title, fontsize=10); ax.set_xlabel("Energy budget (% of full pass)")
    axes[0].set_ylabel("Accuracy (%)"); axes[0].legend(fontsize=7.5, loc="lower right")
    fig.suptitle("Accuracy reachable within an energy budget (batch 1)", x=0.01, ha="left", fontweight="bold")
    note(fig, "Calibration split, 2-fold cross-fitting (thresholds chosen on one half, scored on the other). Energy from the cost table at the time steps23.py ran "
              "(costs within 0-4% of the clean step-3 table). Native ThinkingViT cannot go below ~45% (round 1 always runs 12 blocks). Source: lattice/steps23/B_budget_*.csv")
    save(fig, F8, "accuracy_vs_budget.png", "Accuracy vs energy budget: native ThinkingViT, depth exits, agreement rule, PABEE-style cascade", "lattice/steps23/B_budget_*.csv")


def fig_round2_dynamics():
    rows = []
    for ds in ("flowers", "cifar100", "dtd", "woof"):
        d = pd.read_csv(os.path.join(L, "rethink", f"dynamics_{ds}.csv")).iloc[0]
        rows.append((DSN[ds], d.n, d.right_right, d.wrong_right, d.right_wrong, d.wrong_wrong))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    cats = [("Right -> right", MUTED), ("Wrong -> right (fix)", GREEN), ("Right -> wrong (break)", RED), ("Wrong -> wrong (hopeless)", YELLOW)]
    left = np.zeros(len(rows))
    for k, (lab, col) in enumerate(cats):
        v = np.array([100 * r[2 + k] / r[1] for r in rows])
        ax.barh([r[0] for r in rows], v, left=left, color=col, label=lab, edgecolor=SURF, linewidth=2)
        for i, (vv, ll) in enumerate(zip(v, left)):
            if vv > 4: ax.text(ll + vv / 2, i, f"{vv:.0f}%", ha="center", va="center", fontsize=8, color="#ffffff" if col != YELLOW else INK)
        left += v
    ax.set_xlabel("Share of images (%)"); ax.set_xlim(0, 100); ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
    ax.set_title("What ThinkingViT's round 2 does to each image (frozen, cal split)")
    note(fig, "\n\n\nOnly the 'fix' images benefit from round 2; 'breaks' are images round 2 gets wrong that round 1 got right. Source: lattice/rethink/dynamics_*.csv")
    save(fig, F8, "round2_fixes_and_breaks.png", "Round-2 dynamics: share of images fixed, broken, unchanged", "lattice/rethink/dynamics_*.csv")


def fig_rule_auroc():
    s = pd.read_csv(os.path.join(L, "rethink", "rule_auroc_summary.csv")).set_index("ds")
    rows = [(DSN.get(ds, ds), s.loc[ds, "auroc_entropy"], s.loc[ds, "auroc_rule"], s.loc[ds, "d"], s.loc[ds, "lo"], s.loc[ds, "hi"]) for ds in ("flowers", "cifar100", "dtd", "woof", "inv2")]
    rows[-1] = ("ImageNet-V2",) + rows[-1][1:]
    rows = [(r[0].replace(" (clean)", "\n(clean)"),) + r[1:] for r in rows]
    ft = pd.read_csv(os.path.join(L, "steps23", "A_auroc_flowers_ft.csv"))
    ft = ft[(ft.target == "fix (round 2 helps)") & (ft.baseline == "ThinkingViT: entropy at exit 12")].iloc[0]
    rows.append(("Flowers-102\n(fine-tuned)", ft.auroc_baseline, ft.auroc_rule, ft.d, ft.d_lo, ft.d_hi))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw=dict(width_ratios=[1.4, 1], wspace=0.45))
    x = np.arange(len(rows)); w = 0.38
    ax = axes[0]
    b1 = ax.bar(x - w / 2 - 0.01, [r[1] for r in rows], w, color=C_NATIVE, label="Entropy at exit 12 (ThinkingViT)")
    b2 = ax.bar(x + w / 2 + 0.01, [r[2] for r in rows], w, color=C_RULE, label="Agreement rule (H9 + H12 + disagreement)")
    bar_labels(ax, b1, "{:.2f}", 0.005); bar_labels(ax, b2, "{:.2f}", 0.005)
    ax.set_xticks(x, [r[0] for r in rows], fontsize=8); ax.set_ylim(0.65, 1.0); ax.set_ylabel("AUROC for 'round 2 fixes it'")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8); ax.set_title("Which images does round 2 fix?")
    ax = axes[1]
    d = np.array([r[3] for r in rows]); lo = np.array([r[4] for r in rows]); hi = np.array([r[5] for r in rows])
    ax.errorbar(d, x, xerr=[d - lo, hi - d], fmt="o", color=C_RULE, ecolor=INK2, capsize=3)
    ax.axvline(0, color=RED, lw=1.2, ls="--"); ax.set_yticks(x, [r[0].replace("\n", " ") for r in rows], fontsize=8); ax.invert_yaxis()
    ax.set_xlabel("AUROC gain of rule over entropy (95% bootstrap CI)"); ax.set_title("Gain with confidence interval")
    note(fig, "Calibration split, holdout unread. The gain is real on frozen Flowers, CIFAR-100 and DTD, absent on Imagewoof (n=250) and ImageNet-V2, and vanishes after fine-tuning. "
              "Source: lattice/rethink/rule_auroc_summary.csv, steps23/A_auroc_flowers_ft.csv".replace("Calibration", "\n\nCalibration"))
    save(fig, F8, "agreement_rule_auroc.png", "Agreement rule vs entropy for predicting which images round 2 fixes (frozen datasets + fine-tuned Flowers)", "lattice/rethink/rule_auroc_summary.csv")


def parse_ft_log(path):
    rows = []
    for line in open(path):
        m = re.search(r"epoch (\d+)/\d+ loss ([\d.]+) train acc r1 ([\d.]+) r2 ([\d.]+).*? (\d+)s GPU end (\d+) C.*?median (\d+) MHz", line)
        if m:
            rows.append(dict(epoch=int(m.group(1)), loss=float(m.group(2)), r1=float(m.group(3)), r2=float(m.group(4)), sec=int(m.group(5)), clock=int(m.group(7))))
    return pd.DataFrame(rows)


def fig_finetune():
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for ds, col in (("flowers", BLUE), ("dtd", ORANGE)):
        p = os.path.join(L, f"finetune_{ds}.log")
        if not os.path.exists(p): continue
        g = parse_ft_log(p)
        axes[0].plot(g.epoch, g.loss, marker="o", color=col, label=DSN[ds])
        axes[1].plot(g.epoch, g.r1, marker="o", color=col, ls="--", label=f"{DSN[ds]} round 1 (3 heads)")
        axes[1].plot(g.epoch, g.r2, marker="s", color=col, label=f"{DSN[ds]} round 2 (6 heads)")
        axes[2].plot(g.epoch, g.sec, marker="o", color=col, label=f"{DSN[ds]}")
    axes[0].set_title("Training loss (0.5 CE r1 + 0.5 CE r2)"); axes[0].set_xlabel("Epoch"); axes[0].legend()
    axes[1].set_title("Training accuracy"); axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("%"); axes[1].legend(fontsize=7.5)
    axes[2].set_title("Seconds per epoch (thermal throttling)"); axes[2].set_xlabel("Epoch"); axes[2].legend()
    note(fig, "End-to-end fine-tuning of ThinkingViT, 10 epochs, AdamW 1e-4 (head 1e-3), batch 32, label smoothing 0.1, thermal gate (pause above 90 C until 75 C). "
              "Training accuracy only; held-out results are in the other figures. Source: lattice/finetune_{flowers,dtd}.log")
    save(fig, F8, "finetune_curves.png", "ThinkingViT fine-tuning on Flowers-102 and DTD: loss, train accuracy, epoch time", "lattice/finetune_*.log")


def fig_risk():
    r = pd.read_csv(os.path.join(L, "holdout_dry", "risk.csv"))
    fams = [("native ThinkingViT (entropy, exit 12 + round 2)", "Native ThinkingViT", C_NATIVE),
            ("ThinkingViT + depth exits (entropy, exit-9 stop)", "+ depth exits", C_DEPTH),
            ("agreement rule (pre-registered lead)", "+ agreement rule", C_RULE)]
    sets = [("flowers", "frozen"), ("cifar100", "frozen"), ("flowers", "finetuned")]
    fig, axes = plt.subplots(2, len(sets), figsize=(13, 6.2))
    for j, (ds, st) in enumerate(sets):
        g = r[(r.ds == ds) & (r.setting == st) & (r.S_half == 0)]
        x = np.arange(2); w = 0.26
        for k, (fam, lab, col) in enumerate(fams):
            h = g[g.family == fam].sort_values("eps")
            if not len(h): continue
            axes[0, j].bar(x + (k - 1) * (w + 0.01), h.realised_risk_pct, w, color=col, label=lab)
            bars = axes[1, j].bar(x + (k - 1) * (w + 0.01), h["energy_GPU_b1"], w, color=col, label=lab)
            bar_labels(axes[1, j], bars, "{:.2f}", 0.01)
        for e, xx in zip((1, 2), x):
            axes[0, j].hlines(e, xx - 0.45, xx + 0.45, color=RED, lw=1.5, ls="--")
        axes[0, j].set_xticks(x, ["eps 1%", "eps 2%"]); axes[1, j].set_xticks(x, ["eps 1%", "eps 2%"])
        axes[0, j].set_title(f"{DSN[ds]}{' (fine-tuned)' if st == 'finetuned' else ''}", fontsize=10)
    axes[0, 0].set_ylabel("Realised 'lost fix' risk (%)\n(red line = allowed eps)"); axes[1, 0].set_ylabel("GPU b1 energy (full pass = 1)")
    h, l = axes[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="upper right", ncol=3, fontsize=9, bbox_to_anchor=(1, 1.04))
    note(fig, "Risk-controlled thresholds (fixed-sequence testing, Learn-then-Test style, delta 0.1). Loss = policy wrong AND always-round-2 right. "
              "Selected on cal half S=0, scored on the other half. Dry run; holdout unread. Source: lattice/holdout_dry/risk.csv")
    save(fig, F8, "risk_controlled.png", "Risk-controlled version: realised risk stays under eps; energy of each family at that risk", "lattice/holdout_dry/risk.csv")


def write_index():
    p = os.path.join(FIG, "README.md")
    txt = open(p).read() if os.path.exists(p) else "# Figures\n"
    txt = txt.split("\n## 6_resolution_cascade")[0].rstrip() + "\n"
    titles = {F6: "Night 3 (14 Nov): resolution cascade on CIFAR-10", F7: "Phase 0 (21 Nov): ThinkingViT, per-image axis choice (NO-GO)",
              F8: "Phase 1 (22 Nov): ThinkingViT + depth exits (calibration split; holdout unread)"}
    for folder in (F6, F7, F8):
        txt += f"\n## {folder}\n\n*{titles[folder]}. Made by `scripts/make_figures_part2.py`.*\n\n| File | What it shows | Source |\n|---|---|---|\n"
        for fo, name, what, src in INDEX:
            if fo == folder:
                txt += f"| [{name}]({folder}/{name}) | {what} | `{src}` |\n"
    open(p, "w").write(txt)


if __name__ == "__main__":
    for f in (fig_zero_shot, fig_elastic_training, fig_elastic_vs_dedicated, fig_cascade_test, fig_phase0,
              fig_stage_costs, fig_energy_to_match, fig_budget_curves, fig_round2_dynamics, fig_rule_auroc, fig_finetune, fig_risk):
        try:
            f()
        except Exception as e:
            print("FAILED", f.__name__, type(e).__name__, e)
    write_index()

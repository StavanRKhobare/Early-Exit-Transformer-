# Builds every figure from saved logs and result CSVs into figures/. Re-runnable: figures for results that do not exist yet are skipped.
# Nothing here trains or measures anything. Values are read from files; "predicted" and "measured" are labelled on each figure.
import os, re, glob, shutil, json
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.ticker

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
R = os.path.join(ROOT, "outputs", "results"); FIG = os.path.join(ROOT, "figures")
INDEX = []   # (folder, file, what it shows, source)

# ---------- style: one validated categorical order, recessive axes, text in ink colours
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "figure.dpi": 110, "savefig.dpi": 200,
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelsize": 10,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8,
    "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 2, "lines.markersize": 7,
})
# Colour follows the model, never its rank.
MODEL_COLOR = {"B0 (dedicated, no merging)": ORANGE, "Dedicated 6r50_8r25": AQUA, "Dedicated 6r50": VIOLET, "Shared": BLUE}
SEED_STYLE = {0: "-", 1: "--", 2: ":"}

def save(fig, folder, name, what, source):
    os.makedirs(os.path.join(FIG, folder), exist_ok=True)
    fig.savefig(os.path.join(FIG, folder, name), bbox_inches="tight"); plt.close(fig)
    INDEX.append((folder, name, what, source)); print("saved", folder, name)

def note(ax, text):
    ax.text(0, -0.2, text, transform=ax.transAxes, fontsize=8, color=MUTED, va="top")

def exists(*p): return os.path.exists(os.path.join(R, *p))
def csv(*p): return pd.read_csv(os.path.join(R, *p))

# ---------- training logs
def parse_epochs(path, tag):
    rows = {}
    if not os.path.exists(path): return pd.DataFrame()
    for line in open(path):
        m = re.search(rf"\b{re.escape(tag)}: epoch (\d+)/(\d+) loss ([\d.]+)(.*)", line)
        if not m: continue
        r = dict(epoch=int(m[1]), loss=float(m[3])); rest = m[4]
        v = re.search(r"val ([\d.]+)%", rest)
        if v: r["val"] = float(v[1])
        for k, x in re.findall(r"(\w+):([\d.]+)", rest.split("|")[1] if "|" in rest else ""):
            r[f"val_{k}"] = float(x)
        rows[r["epoch"]] = r   # duplicate log lines keep the last copy
    return pd.DataFrame(sorted(rows.values(), key=lambda r: r["epoch"]))

def training_figures():
    runs = []   # (label, colour, style, df, val column)
    fp = os.path.join(R, "finetune_pilot", "progress.log")
    runs.append(("B0 (dedicated, no merging)", ORANGE, "-", parse_epochs(fp, "b0"), "val"))
    runs.append(("Dedicated 6r50_8r25", AQUA, "-", parse_epochs(fp, "merged"), "val"))
    if exists("extra_models", "d6r50", "progress.log"):
        runs.append(("Dedicated 6r50", VIOLET, "-", parse_epochs(os.path.join(R, "extra_models", "d6r50", "progress.log"), "d6r50"), "val_6r50"))
    runs.append(("Shared, seed 0", BLUE, "-", parse_epochs(os.path.join(R, "shared_backbone", "progress.log"), "shared"), "val_6r50_8r25"))
    for s in (1, 2):
        p = os.path.join(R, "extra_models", f"shared_s{s}", "progress.log")
        if os.path.exists(p): runs.append((f"Shared, seed {s}", BLUE, SEED_STYLE[s], parse_epochs(p, f"shared_s{s}"), "val_6r50_8r25"))
    runs = [r for r in runs if len(r[3])]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for lab, c, ls, df, vc in runs:
        a1.plot(df.epoch, df.loss, ls, color=c, marker="o", label=lab)
        if vc in df: a2.plot(df.epoch, df[vc], ls, color=c, marker="o", label=lab)
    a1.set(title="Training loss per epoch", xlabel="Epoch", ylabel="Mean cross-entropy loss"); a1.set_xticks(range(1, 6))
    a2.set(title="Validation accuracy per epoch", xlabel="Epoch", ylabel="Validation accuracy (%)"); a2.set_xticks(range(1, 6))
    a2.legend(loc="lower right")
    note(a2, "Each model is shown on the schedule it was trained for. Shared seeds are shown on 6r50_8r25, the schedule logged for all of them.\n4,000 validation images; 0.1 points = 4 images.")
    save(fig, "1_training", "training_curves.png", "Loss and validation accuracy per epoch for every fine-tuned backbone", "finetune_pilot/, shared_backbone/, extra_models/ progress.log")

    sh = parse_epochs(os.path.join(R, "shared_backbone", "progress.log"), "shared")
    if len(sh):
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for k, c in (("none", BLUE), ("6r50_8r25", AQUA), ("4r50", ORANGE)):
            ax.plot(sh.epoch, sh[f"val_{k}"], color=c, marker="o", label={"none": "No merging", "6r50_8r25": "Merge at 6 and 8", "4r50": "50% merge at block 4"}[k])
            ax.annotate(f"{sh[f'val_{k}'].iloc[-1]:.2f}%", (sh.epoch.iloc[-1], sh[f"val_{k}"].iloc[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=INK2)
        ax.set(title="One shared backbone, three schedules", xlabel="Epoch", ylabel="Validation accuracy (%)"); ax.set_xticks(range(1, 6)); ax.legend(loc="lower right")
        note(ax, "The same weights are evaluated with each merge schedule after every epoch (seed 0).")
        save(fig, "1_training", "shared_backbone_val_by_schedule.png", "Shared backbone: validation accuracy per epoch under three merge schedules", "shared_backbone/progress.log")

    steps = sorted(glob.glob(os.path.join(R, "extra_models", "*", "steps.csv")))
    if steps:
        fig, ax = plt.subplots(figsize=(8, 4))
        for p in steps:
            tag = os.path.basename(os.path.dirname(p)); d = pd.read_csv(p)
            if not len(d): continue
            c = VIOLET if tag == "d6r50" else BLUE; s = int(tag[-1]) if tag.startswith("shared_s") else 0
            ax.plot(d.step, d.batch_loss.rolling(10, min_periods=1).mean(), SEED_STYLE.get(s, "-"), color=c, label={"d6r50": "Dedicated 6r50"}.get(tag, f"Shared, seed {s}"))
        ax.set_yscale("log"); ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2g")); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_yticks([.02, .05, .1, .2, .5, 1, 2]); ax.set(title="Training loss per step", xlabel="Optimiser step (batch 64)", ylabel="Batch loss, 10-step mean (log scale)"); ax.legend()
        note(ax, "Logged every 20 steps. Only runs from the second night have step-level logs.")
        save(fig, "1_training", "training_loss_per_step.png", "Step-level training loss for the second-night models", "extra_models/*/steps.csv")

    jp = parse_epochs(os.path.join(R, "joint_pilot", "progress.log"), "joint")
    if len(jp):
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for k, c in (("final", INK2), ("10", BLUE), ("8", AQUA), ("6", YELLOW), ("4", ORANGE)):
            ax.plot(jp.epoch, jp[f"val_{k}"], color=c, marker="o")
            ax.annotate("final head" if k == "final" else f"exit at block {k}", (jp.epoch.iloc[-1], jp[f"val_{k}"].iloc[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=INK2)
        ax.set(title="Joint training of backbone and exits (not adopted)", xlabel="Epoch", ylabel="Validation accuracy (%)"); ax.set_xticks(range(1, 6)); ax.set_xlim(.8, 5.9)
        note(ax, "Exits improved, but the final head ended at 96.08%, below B0, so the net result was no gain.")
        save(fig, "1_training", "joint_training_exit_accuracy.png", "Joint backbone + exit training: exit and final accuracy per epoch", "joint_pilot/progress.log")

    # Shared against dedicated, final validation accuracy per schedule
    if exists("shared_backbone", "val_by_schedule.csv"):
        v = csv("shared_backbone", "val_by_schedule.csv"); sched = ["none", "8r50", "6r50", "6r50_8r25", "4r25_8r25", "4r50"]
        shared = {r.schedule: r.val for r in v[v.model == "shared"].itertuples()}
        ded = {r.schedule: r.val for r in v[v.model.str.startswith("dedicated")].itertuples()}
        if exists("extra_models", "d6r50", "val_by_schedule.csv"):
            for r in csv("extra_models", "d6r50", "val_by_schedule.csv").itertuples(): ded[r.schedule] = r.val
        seeds = {s: {r.schedule: r.val for r in csv("extra_models", f"shared_s{s}", "val_by_schedule.csv").itertuples()} for s in (1, 2) if exists("extra_models", f"shared_s{s}", "val_by_schedule.csv")}
        fig, ax = plt.subplots(figsize=(9, 4.2)); x = np.arange(len(sched)); n = 2 + len(seeds); w = .8 / n
        def bars(i, vals, c, lab, hatch=None):
            xs = [x[j] for j, s in enumerate(sched) if s in vals]; ys = [vals[s] for s in sched if s in vals]
            b = ax.bar(np.array(xs) - .4 + w * (i + .5), ys, w * .92, color=c, label=lab, hatch=hatch, edgecolor=SURF, linewidth=0)
            for xx, yy in zip(xs, ys): ax.text(xx - .4 + w * (i + .5), yy + .03, f"{yy:.2f}", ha="center", fontsize=7, color=INK2, rotation=90 if n > 2 else 0)
        bars(0, shared, BLUE, "Shared, seed 0")
        for k, (s, vals) in enumerate(seeds.items(), 1): bars(k, vals, "#7fb0ea" if s == 1 else "#b9d3f3", f"Shared, seed {s}")
        bars(n - 1, ded, ORANGE, "Dedicated model for that schedule")
        ax.set_ylim(95.6, 97.4); ax.set_xticks(x, ["No merging", "8r50", "6r50", "6r50_8r25", "4r25_8r25", "4r50"])
        ax.set(title="Validation accuracy: one shared backbone against dedicated models", ylabel="Validation accuracy (%)"); ax.legend(loc="upper right", ncol=2)
        note(ax, "Axis starts at 95.6%. Standard error is about 0.27 points on 4,000 images. Missing bars: no dedicated model for that schedule.")
        save(fig, "1_training", "shared_vs_dedicated_val.png", "Shared backbone vs dedicated models, validation accuracy per merge schedule", "shared_backbone/val_by_schedule.csv, extra_models/*/val_by_schedule.csv")

# ---------- exit heads
def exit_figures():
    if exists("exit_head_screen", "head_acc.csv"):
        h = csv("exit_head_screen", "head_acc.csv"); h = h[h.model == "merged"]
        fig, ax = plt.subplots(figsize=(7, 4)); x = np.arange(len(h)); w = .38
        for i, (col, c, lab) in enumerate((("cls", MUTED, "CLS token (standard)"), ("pool", BLUE, "Patch average (ours)"))):
            ax.bar(x + (i - .5) * w, h[col], w * .92, color=c, label=lab)
            for xx, yy in zip(x, h[col]): ax.text(xx + (i - .5) * w, yy + .6, f"{yy:.1f}", ha="center", fontsize=8, color=INK2)
        ax.set_xticks(x, [f"Block {b}" for b in h.block]); ax.set_ylim(60, 100)
        ax.set(title="Exit-head accuracy: CLS token against patch average", ylabel="Validation accuracy (%)"); ax.legend(loc="upper left")
        note(ax, "Dedicated merged model (6r50_8r25). Axis starts at 60%. Early blocks gain the most, which is where exits save the most energy.")
        save(fig, "2_exit_heads", "cls_vs_patch_average.png", "Exit-head accuracy per block, CLS vs patch-average heads", "exit_head_screen/head_acc.csv")
    if exists("shared_backbone", "heads.csv"):
        h = csv("shared_backbone", "heads.csv"); h = h[h.model == "shared"]
        h = h[~h.slot.str.startswith("final")].assign(block=lambda d: d.slot.str.split("|").str[0].astype(int), path=lambda d: d.slot.str.split("|").str[1])
        g = h.groupby(["path", "block"]).val.agg(["mean", "std"]).reset_index()
        fig, ax = plt.subplots(figsize=(7, 4))
        paths = [("none", BLUE, "No merge before the exit"), ("6r50", AQUA, "After a 50% merge at block 6"), ("4r50", ORANGE, "After a 50% merge at block 4")]
        for p, c, lab in paths:
            d = g[g.path == p]
            if not len(d): continue
            ax.errorbar(d.block, d["mean"], yerr=d["std"], color=c, marker="o", capsize=3, label=lab)
        ax.set_xticks([4, 6, 8, 10]); ax.set(title="Shared backbone: exit accuracy by block", xlabel="Block the exit is attached to", ylabel="Validation accuracy (%)"); ax.legend(loc="lower right")
        note(ax, "Mean of 3 exit-head seeds; error bars are one standard deviation. Final head with no merging: 96.88%.")
        save(fig, "2_exit_heads", "shared_exit_accuracy_by_block.png", "Shared backbone exit-head accuracy per block, with and without earlier merging", "shared_backbone/heads.csv")
    if exists("offline", "poc_gate_auroc.csv"):
        a = csv("offline", "poc_gate_auroc.csv"); g = a.groupby("head")[["auroc_entropy", "auroc_gate"]].mean()
        fig, ax = plt.subplots(figsize=(6, 3.6)); x = np.arange(len(g)); w = .38
        for i, (col, c, lab) in enumerate((("auroc_entropy", BLUE, "Entropy threshold (used)"), ("auroc_gate", MUTED, "Learned gate"))):
            ax.bar(x + (i - .5) * w, g[col], w * .92, color=c, label=lab)
            for xx, yy in zip(x, g[col]): ax.text(xx + (i - .5) * w, yy + .003, f"{yy:.3f}", ha="center", fontsize=8, color=INK2)
        ax.set_xticks(x, [s.capitalize() for s in g.index]); ax.set_ylim(.8, .95); ax.set(title="Deciding when to exit: entropy vs a learned gate", ylabel="AUROC"); ax.legend(loc="upper left")
        note(ax, "Axis starts at 0.8. The learned gate adds nothing, so the simpler entropy rule was kept.")
        save(fig, "2_exit_heads", "entropy_vs_learned_gate.png", "AUROC of entropy threshold vs a learned exit gate", "offline/poc_gate_auroc.csv")

# ---------- measured energy
REG_LABEL = {("cuda", 32): "GPU batch 32", ("cpu", 32): "CPU batch 32", ("cuda", 1): "GPU batch 1", ("cpu", 1): "CPU batch 1"}
REG_ORDER = [("cuda", 32), ("cpu", 32), ("cuda", 1), ("cpu", 1)]; REG_COLOR = [BLUE, ORANGE, AQUA, YELLOW]
def energy_figures():
    if not exists("real_energy", "summary.csv"): return
    s = csv("real_energy", "summary.csv"); designs = list(dict.fromkeys(s.sort_values("saved_pct").design))
    fig, ax = plt.subplots(figsize=(9, 5)); y = np.arange(len(designs)); h = .2
    for i, (rg, c) in enumerate(zip(REG_ORDER, REG_COLOR)):
        d = s[(s.dev == rg[0]) & (s.batch == rg[1])].set_index("design").reindex(designs)
        ax.barh(y + (1.5 - i) * h, d.saved_pct, h * .9, xerr=d.ci95, color=c, label=REG_LABEL[rg], error_kw=dict(ecolor=INK2, lw=1, capsize=2))
    acc = {"6r50 g8@0.05 L10@0.12": "−0.24", "6r50 g6@0.03 L8@0.05": "−0.24", "6r50 g4@0.12 L8@0.08": "−0.74", "4r50 g6@0.05 L8@0.16": "−1.08", "4r50 g6@0.03 L8@0.16": "−1.06"}
    ax.set_yticks(y, [f"{d}\n(test {acc.get(d, '?')} pts)" for d in designs], fontsize=8)
    ax.set(title="Measured energy saved against fine-tuned B0", xlabel="Energy saved per image (%), mean of 6 paired repeats"); ax.legend(loc="lower right"); ax.grid(axis="y", visible=False)
    note(ax, "Real NVML (GPU) and RAPL (CPU) readings, float32, 1,000 unused images. Error bars: 95% confidence intervals.\nThe two 4r50 designs were chosen under a 1-point limit and went over it on test.")
    save(fig, "3_energy_measured", "measured_savings.png", "Measured energy saved by each chosen design in four settings", "real_energy/summary.csv")

    top = "6r50 g8@0.05 L10@0.12"; d = s[s.design == top]
    fig, ax = plt.subplots(figsize=(7, 4)); x = np.arange(4); w = .38
    vals = [d[(d.dev == a) & (d.batch == b)].iloc[0] for a, b in REG_ORDER]
    ax.bar(x - w / 2, [v.b0_j for v in vals], w * .92, color=ORANGE, label="B0"); ax.bar(x + w / 2, [v.j_per_image for v in vals], w * .92, color=BLUE, label=top)
    for i, v in enumerate(vals):
        ax.text(i - w / 2, v.b0_j + .006, f"{v.b0_j:.3f}", ha="center", fontsize=8, color=INK2); ax.text(i + w / 2, v.j_per_image + .006, f"{v.j_per_image:.3f}", ha="center", fontsize=8, color=INK2)
    ax.set_xticks(x, [REG_LABEL[r] for r in REG_ORDER]); ax.set(title="Measured energy per image", ylabel="Joules per image"); ax.legend(loc="upper left")
    note(ax, "GPU figures count GPU energy only (CPU adds about 0.14 J per image).")
    save(fig, "3_energy_measured", "joules_per_image.png", "Measured joules per image, B0 vs the main design", "real_energy/summary.csv")

    if exists("certified", "selection_test.csv"):
        t = csv("certified", "selection_test.csv"); t = t[(t.seed == 0) & (t.delta == .1) & (t.family == "shared") & (t.eps == .5) & (t.rule == "Pareto FST exact (CP)")]
        rows = []
        for (dv, b), reg in zip(REG_ORDER, ("cuda_laptop_b32", "cpu_laptop_b32", "cuda_laptop_b1", "cpu_laptop_b1")):
            p = t[t.reg == reg].iloc[0]; m = s[(s.dev == dv) & (s.batch == b) & (s.design == p.design)]
            if len(m): rows.append((REG_LABEL[(dv, b)], p.design, p.saved_test, m.saved_pct.iloc[0], m.ci95.iloc[0]))
        fig, ax = plt.subplots(figsize=(7.5, 4)); x = np.arange(len(rows)); w = .38
        ax.bar(x - w / 2, [r[2] for r in rows], w * .92, color=MUTED, label="Predicted (cost table)")
        ax.bar(x + w / 2, [r[3] for r in rows], w * .92, yerr=[r[4] for r in rows], color=BLUE, label="Measured", error_kw=dict(ecolor=INK2, lw=1, capsize=3))
        for i, r in enumerate(rows):
            ax.text(i - w / 2, r[2] + .8, f"{r[2]:.1f}", ha="center", fontsize=8, color=INK2); ax.text(i + w / 2, r[3] + r[4] + .8, f"{r[3]:.1f}", ha="center", fontsize=8, color=INK2)
        ax.set_xticks(x, [f"{r[0]}\n{r[1]}" for r in rows], fontsize=8); ax.set(title="Predicted against measured savings", ylabel="Energy saved (%)"); ax.legend(loc="upper right")
        note(ax, "The GPU batch 1 gap is because the GPU cost table was built in float16 while the real runs used float32.")
        save(fig, "3_energy_measured", "predicted_vs_measured.png", "Cost-table prediction vs real measurement for the chosen designs", "certified/selection_test.csv, real_energy/summary.csv")

    if exists("real_energy", "ablation", "summary.csv"):
        a = csv("real_energy", "ablation", "summary.csv")
        parts = [("6r50", MUTED, "Merge only (6r50, no exits)"), ("none g6@0.05 L8@0.12", ORANGE, "Exits only (none g6@0.05 L8@0.12)"), ("6r50 g8@0.05 L10@0.12", BLUE, "Merge + exits (6r50 g8@0.05 L10@0.12)")]
        present = [rg for rg in REG_ORDER if ((a.dev == rg[0]) & (a.batch == rg[1])).any()]
        fig, ax = plt.subplots(figsize=(3 + 2.2 * len(present), 4.3)); x = np.arange(len(present)); w = .27
        for i, (dsg, c, lab) in enumerate(parts):
            d = [a[(a.dev == dv) & (a.batch == b) & (a.design == dsg)] for dv, b in present]
            ys = [q.saved_pct.iloc[0] if len(q) else np.nan for q in d]; es = [q.ci95.iloc[0] if len(q) else 0 for q in d]
            ax.bar(x + (i - 1) * w, ys, w * .92, yerr=es, color=c, label=lab, error_kw=dict(ecolor=INK2, lw=1, capsize=2))
            for xx, yy, ee in zip(x, ys, es):
                if not np.isnan(yy): ax.text(xx + (i - 1) * w, (yy + ee + .8) if yy >= 0 else (yy - ee - .8), f"{yy:.1f}", ha="center", va="bottom" if yy >= 0 else "top", fontsize=8, color=INK2)
        ax.axhline(0, color=INK2, lw=.8); ax.set_xticks(x, [REG_LABEL[r] for r in present]); ax.set_ylim(top=max(42, ax.get_ylim()[1]))
        ax.set(title="Measured ablation: what merging and exits each contribute", ylabel="Energy saved against B0 (%)"); ax.legend(loc="upper right", fontsize=8)
        reps = int(a.reps.min()) if len(a) else 0
        miss = "" if len(present) == 4 else "\nCPU settings missing: the CPU energy meter (RAPL) was not readable in this session."
        note(ax, f"Shared backbone (seed 0), measured in one session, {reps} paired repeats per bar, float32. Error bars: 95% CIs.\nGPU batch 1 ran under thermal slowdown (up to 86 °C) and disagrees with the first night's run; treat it as unreliable." + miss)
        save(fig, "3_energy_measured", "ablation_merge_vs_exits.png", "Measured ablation: merge only vs exits only vs both", "real_energy/ablation/summary.csv")

# ---------- selection
RULES = [("naive", "No guarantee (naive)", RED), ("z margin", "Approximate bound (z)", YELLOW), ("Pareto FST exact (CP)", "Pareto test, exact bound (ours)", BLUE), ("Pareto FST exact (EB)", "Pareto test, Bernstein bound", AQUA), ("exact Bonferroni (CP)", "One-shot exact (Bonferroni)", VIOLET)]
def selection_figures(cdir="certified", folder="4_selection"):
    if not exists(cdir, "selection_test.csv"): return
    t = csv(cdir, "selection_test.csv"); m = t[(t.seed == 0) & (t.delta == .1) & (t.family == "shared") & (t.reg == "cuda_laptop_b32") & (t.eps == .5)]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.axhspan(-0.5, 0.2, color="#e9f3ea", zorder=0); ax.axhline(-0.5, color=GREEN, lw=1.2, ls="--")
    ax.text(ax.get_xlim()[0] if False else 15.5, -0.47, "0.5-point accuracy limit", color=GREEN, fontsize=8, va="bottom")
    for key, lab, c in RULES:
        r = m[m.rule == key]
        if not len(r): continue
        r = r.iloc[0]; ax.errorbar(r.saved_test, r.diff_test, yerr=r.diff_test_se, fmt="o", color=c, ms=9, capsize=3, mec=SURF, mew=1.5)
        left = key == "Pareto FST exact (EB)"
        ax.annotate(lab + (", over the limit" if not r.within else ""), (r.saved_test, r.diff_test), xytext=(-8 if left else 8, 6), ha="right" if left else "left", textcoords="offset points", fontsize=8, color=INK)
    ax.set_xlim(15, 47); ax.set_ylim(-0.95, 0.1)
    ax.set(title="Selection rules: savings against accuracy on the test set", xlabel="Energy saved, GPU batch 32 (%, predicted)", ylabel="Test accuracy change vs B0 (points)")
    note(ax, "Each rule picks one design from the same candidates; scored once on the 10,000 test images. Error bars: one standard error.")
    save(fig, folder, "selection_rules_test.png", "Each selection rule's chosen design: predicted savings vs test accuracy change", f"{cdir}/selection_test.csv")

    if exists(cdir, "repeats.csv"):
        r = csv(cdir, "repeats.csv"); r = r[(r.family == "shared") & (r.reg == "cuda_laptop_b32") & (r.eps == .5)].set_index("rule")
        keep = [(k, l, c) for k, l, c in RULES[:3] if k in r.index]
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8)); y = np.arange(len(keep))
        a1.barh(y, [r.loc[k, "saved"] for k, _, _ in keep], .6, xerr=[r.loc[k, "saved_sd"] for k, _, _ in keep], color=[c for *_, c in keep], error_kw=dict(ecolor=INK2, lw=1, capsize=3))
        a2.barh(y - .17, [r.loc[k, "over_pool_pct"] for k, _, _ in keep], .32, color=[c for *_, c in keep], label="Checked on all 25,000 unused images")
        a2.barh(y + .17, [r.loc[k, "over_pct"] for k, _, _ in keep], .32, color=[c for *_, c in keep], alpha=.4, label="Checked on the 5,000 held-out images only")
        for i, (k, _, _) in enumerate(keep):
            a1.text(r.loc[k, "saved"] + r.loc[k, "saved_sd"] + .8, i, f"{r.loc[k, 'saved']:.1f}%", va="center", fontsize=8, color=INK2)
            a2.text(r.loc[k, "over_pool_pct"] + 1, i - .17, f"{r.loc[k, 'over_pool_pct']:.0f}%", va="center", fontsize=8, color=INK2)
            a2.text(r.loc[k, "over_pct"] + 1, i + .17, f"{r.loc[k, 'over_pct']:.0f}%", va="center", fontsize=8, color=MUTED)
        for a in (a1, a2): a.set_yticks(y, [l for _, l, _ in keep]); a.invert_yaxis(); a.grid(axis="y", visible=False)
        a2.set_yticklabels([]); a1.set(title="Mean energy saved (predicted)", xlabel="Energy saved, GPU batch 32 (%)"); a2.set(title="How often the limit was broken", xlabel="Splits where the chosen design lost > 0.5 points (%)"); a2.set_xlim(0, 60); a2.legend(loc="lower right", fontsize=8)
        note(a1, "50 random splits of the 25,000 unused images (20,000 to select, 5,000 held out). Error bars: one SD across splits.\nThe held-out check is noisier: 5,000 images give a standard error of about 0.3 points.")
        save(fig, folder, "selection_rules_resplits.png", "Selection rules over 50 resplits: savings vs how often the accuracy limit was broken", f"{cdir}/repeats.csv")

    e = t[(t.seed == 0) & (t.delta == .1) & (t.family == "shared") & (t.rule == "Pareto FST exact (CP)")]
    if len(e):
        fig, ax = plt.subplots(figsize=(7, 4))
        for (rg, c), reg in zip(zip(REG_ORDER, REG_COLOR), ("cuda_laptop_b32", "cpu_laptop_b32", "cuda_laptop_b1", "cpu_laptop_b1")):
            d = e[e.reg == reg].sort_values("eps"); ax.plot(d.eps, d.saved_test, color=c, marker="o", label=REG_LABEL[rg])
        ax.set_xticks([.25, .5, 1], ["0.25", "0.5", "1"]); ax.set(title="Savings grow as the accuracy limit loosens", xlabel="Allowed accuracy loss (points)", ylabel="Energy saved (%, predicted, test)"); ax.legend()
        note(ax, "Exact-bound rule, shared backbone, exit-head seed 0.")
        save(fig, folder, "savings_vs_accuracy_limit.png", "Predicted savings of the exact rule at each accuracy limit, per setting", f"{cdir}/selection_test.csv")

    if exists(cdir, "budget.csv"):
        b = csv(cdir, "budget.csv"); b = b[(b.reg == "cuda_laptop_b32") & b.certified_diff_exact.notna()]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(100 - b.budget, b.observed_diff, color=MUTED, marker="o", label="Observed on held-out images")
        ax.plot(100 - b.budget, b.certified_diff_exact, color=BLUE, marker="o", label="Certified worst case (90% confidence)")
        ax.axhline(0, color=INK2, lw=.8); ax.set(title="Energy budget against certified accuracy loss", xlabel="Energy saved target (%, GPU batch 32, predicted)", ylabel="Accuracy change vs B0 (points)"); ax.legend(loc="lower left")
        note(ax, "For each budget, the most accurate design that fits it. The certified line is the bound a user can rely on.")
        save(fig, folder, "budget_vs_certified_loss.png", "Energy budget vs certified accuracy loss (GPU batch 32)", f"{cdir}/budget.csv")

# ---------- second-night comparisons: seeds and dedicated 6r50
def seed_figures():
    cdir = "certified_v3" if exists("certified_v3", "selection_test.csv") else "certified_v2"
    if not exists(cdir, "selection_test.csv"): return
    t = csv(cdir, "selection_test.csv"); t = t[(t.delta == .1) & (t.eps == .5) & (t.rule == "Pareto FST exact (CP)")]
    fams = [("shared", "Shared, seed 0", BLUE), ("shared_s1", "Shared, seed 1", "#7fb0ea"), ("shared_s2", "Shared, seed 2", "#b9d3f3"), ("shared_nomerge", "Seed 0, exits only (no merging)", ORANGE), ("shared_s1_nomerge", "Seed 1, exits only", "#f4a785"), ("shared_s2_nomerge", "Seed 2, exits only", "#f9cdb8")]
    fams = [f for f in fams if f[0] in set(t.family)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4)); regs = ("cuda_laptop_b32", "cpu_laptop_b32", "cpu_laptop_b1"); x = np.arange(len(regs)); w = .8 / len(fams)
    for i, (f, lab, c) in enumerate(fams):
        g = t[t.family == f].groupby("reg").agg(s=("saved_test", "mean"), sd=("saved_test", "std"), d=("diff_test", "mean"), dsd=("diff_test", "std")).reindex(regs)
        a1.bar(x - .4 + w * (i + .5), g.s, w * .9, yerr=g.sd, color=c, label=lab, error_kw=dict(ecolor=INK2, lw=1, capsize=2))
        a2.bar(x - .4 + w * (i + .5), g.d, w * .9, yerr=g.dsd, color=c, error_kw=dict(ecolor=INK2, lw=1, capsize=2))
    labs = ["GPU batch 32", "CPU batch 32", "CPU batch 1"]
    a1.set_xticks(x, labs); a2.set_xticks(x, labs); a2.axhline(-0.5, color=GREEN, ls="--", lw=1.2); a2.axhline(0, color=INK2, lw=.8)
    a1.set(title="Energy saved (predicted, test)", ylabel="Energy saved (%)"); a2.set(title="Test accuracy change vs B0", ylabel="Points (limit −0.5, dashed)"); fig.legend(*a1.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, 1.08), ncol=3, fontsize=8)
    note(a1, "Exact-bound rule at the 0.5-point limit. Bars: mean of 3 exit-head seeds; error bars: SD across them.")
    save(fig, "5_robustness", "backbone_seeds.png", "Selected design per backbone seed: predicted savings and test accuracy change", f"{cdir}/selection_test.csv")

    if {"d6r50", "shared_6r50"} <= set(t.family):
        fig, ax = plt.subplots(figsize=(7, 4)); g = t[t.family.isin(["shared_6r50", "d6r50"])]
        for i, (f, lab, c) in enumerate((("shared_6r50", "Shared backbone, 6r50 only", BLUE), ("d6r50", "Dedicated 6r50 backbone", VIOLET))):
            q = g[g.family == f].groupby("reg").agg(s=("saved_test", "mean"), sd=("saved_test", "std"), d=("diff_test", "mean")).reindex(regs)
            ax.bar(x + (i - .5) * .38, q.s, .35, yerr=q.sd, color=c, label=lab, error_kw=dict(ecolor=INK2, lw=1, capsize=2))
            for xx, (s_, d_) in enumerate(zip(q.s, q.d)):
                if not np.isnan(s_): ax.text(xx + (i - .5) * .38, s_ + 1.5, f"{s_:.1f}%\n{d_:+.2f} pts", ha="center", fontsize=7, color=INK2)
        ax.set_ylim(0, 44); ax.set_xticks(x, labs); ax.set(title="Same schedule (6r50): shared against dedicated training", ylabel="Energy saved (%, predicted, test)"); ax.legend(loc="lower right", fontsize=8)
        note(ax, "Exact-bound rule, 0.5-point limit. Labels show predicted savings and test accuracy change.")
        save(fig, "5_robustness", "shared_vs_dedicated_6r50.png", "Fair comparison on one schedule: shared vs dedicated 6r50", f"{cdir}/selection_test.csv")

def frozen_study():
    for p in sorted(glob.glob(os.path.join(R, "fig_*.png"))):
        os.makedirs(os.path.join(FIG, "0_frozen_study"), exist_ok=True); shutil.copy(p, os.path.join(FIG, "0_frozen_study", os.path.basename(p)))
        INDEX.append(("0_frozen_study", os.path.basename(p), "Earlier frozen-backbone study (made by the notebook)", os.path.basename(p)))

if __name__ == "__main__":
    for f in (frozen_study, training_figures, exit_figures, energy_figures, selection_figures, seed_figures):
        try: f()
        except Exception as e: print("FAILED", f.__name__, repr(e))
    with open(os.path.join(FIG, "README.md"), "w") as fh:
        fh.write("# Figures\n\nGenerated by `scripts/make_figures.py` from saved logs and result files. Re-run it to refresh.\n\n")
        for folder in sorted({i[0] for i in INDEX}):
            fh.write(f"## {folder}\n\n| File | What it shows | Source |\n|---|---|---|\n")
            for fo, name, what, src in INDEX:
                if fo == folder: fh.write(f"| [{name}]({folder}/{name}) | {what} | `{src}` |\n")
            fh.write("\n")
    print(len(INDEX), "figures")

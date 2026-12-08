# Figures for the paper, report and slides, made only from saved result files (holdout read of 2026-12-08, fine-tune logs,
# measured cost tables). Usage: python3 scripts/lattice/make_paper_figures.py      Output: figures/9_holdout/*.png
import os, re, json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
L = os.path.join(ROOT, "outputs", "results", "lattice"); H = os.path.join(L, "holdout")
OUT = os.path.join(ROOT, "figures", "9_holdout"); os.makedirs(OUT, exist_ok=True)
NAT, DEP, R2 = "native ThinkingViT (entropy, exit 12 + round 2)", "ThinkingViT + depth exits (entropy, exit-9 stop)", "always round 2"
C_NAT, C_DEP, C_R2, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"], "font.size": 10,
                     "axes.edgecolor": "#999999", "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 300,
                     "savefig.bbox": "tight", "figure.dpi": 100})
SET = [("flowers", "frozen"), ("flowers", "finetuned"), ("cifar100", "frozen"), ("cifar100", "finetuned"),
       ("dtd", "frozen"), ("dtd", "finetuned"), ("woof", "frozen")]
DSN = dict(flowers="Flowers-102", cifar100="CIFAR-100", dtd="DTD", woof="Imagewoof")
lab = lambda d, s: f"{DSN[d]}\n({'fine-tuned' if s == 'finetuned' else 'frozen'})"
lab1 = lambda d, s: f"{DSN[d]} ({'fine-tuned' if s == 'finetuned' else 'frozen'})"
P = pd.read_csv(os.path.join(H, "primary.csv")); FR = pd.read_csv(os.path.join(H, "fronts.csv"))
INFO = pd.read_csv(os.path.join(H, "info.csv")); RISK = pd.read_csv(os.path.join(H, "risk.csv"))


def save(fig, name):
    fig.savefig(os.path.join(OUT, name)); plt.close(fig); print("wrote", name)


# ---------------------------------------------------------------- measured stage costs (same arithmetic as holdout.cost_model)
def units(dev, host):
    d = pd.read_csv(os.path.join(L, f"costs2_{dev}_fp32_r224.csv")); d["J"] = d.J_call + (d.J_host_call if host else 0.)
    c = d.groupby(["op", "batch"]).J.median().reset_index(); t = {}
    for op, g in c.groupby("op"):
        t[op] = np.exp(np.interp(np.log(np.arange(1, 33)), np.log(g.batch.values.astype(float)), np.log(g.J.values)))
    u = {}
    for B in (1, 32):
        ref = t["full|224|w6"][B - 1] / B; e, s, r = t["embed|224|w3"][B - 1], t["seg|224|w3"][B - 1], t["round2|224"][B - 1]
        u[B] = dict(e9=(e + 3 * s) / B / ref, e12=(e + 4 * s) / B / ref, r2=r / B / ref, J_full=ref)
    return u


U = {"GPU": units("gpu", False), "GPU+host": units("gpu", True), "CPU": units("cpu", False)}
json.dump({k: {str(b): v for b, v in d.items()} for k, d in U.items()}, open(os.path.join(OUT, "stage_units.json"), "w"), indent=1)

fig, ax = plt.subplots(figsize=(6.6, 2.9))
cols = [(cm, B) for cm in ("GPU", "GPU+host", "CPU") for B in (1, 32)]
x = np.arange(len(cols)); w = 0.26
for k, (key, name, c) in enumerate([("e9", "Round 1 to block 9 (depth exit)", C_DEP), ("e12", "Round 1 to block 12 (native first stage)", C_NAT),
                                    ("tot", "Both rounds (always round 2)", C_R2)]):
    v = [U[cm][B]["e12"] + U[cm][B]["r2"] if key == "tot" else U[cm][B][key] for cm, B in cols]
    b = ax.bar(x + (k - 1) * w, v, w * 0.92, color=c, label=name)
    for xi, vi in zip(x + (k - 1) * w, v):
        ax.text(xi, vi + 0.02, f"{vi:.2f}", ha="center", va="bottom", fontsize=7, color=INK2)
ax.set_xticks(x, [f"{cm}\nbatch {B}" for cm, B in cols]); ax.set_ylabel("Energy per image\n(full 6-head pass = 1)")
ax.axhline(1, color="#999999", lw=0.8, ls="--"); ax.set_ylim(0, 1.75); ax.grid(axis="x", visible=False)
ax.legend(loc="upper center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, 1.13)); save(fig, "stage_costs.png")

# ---------------------------------------------------------------- headline: energy to reach always-round-2 accuracy
E = P[P.metric == "energy to match always-round-2"].copy()
fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.5), sharey=True)
for ax, cm in zip(axes, ("GPU", "CPU")):
    y = np.arange(len(SET))[::-1]
    for i, (d, s) in enumerate(SET):
        r = E[(E.ds == d) & (E.setting == s) & (E.cost == cm) & (E.batch == 1)].iloc[0]
        ax.barh(y[i] + 0.2, r.energy_base, 0.38, color=C_NAT, label="Native ThinkingViT" if i == 0 else None)
        ax.barh(y[i] - 0.2, r.energy_fam, 0.38, color=C_DEP, label="+ depth exits (ours)" if i == 0 else None)
        ax.text(r.energy_base + 0.015, y[i], f"−{r.energy_saving_pct:.0f}%", va="center", fontsize=8, color=INK, fontweight="bold")
    ax.set_yticks(y, [lab(d, s) for d, s in SET], fontsize=8); ax.set_xlim(0, 1.15); ax.grid(axis="y", visible=False)
    ax.set_title(f"{cm} energy, batch 1", fontsize=10, color=INK); ax.set_xlabel("Energy per image (full 6-head pass = 1)")
fig.tight_layout(); fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, 1.06)); save(fig, "energy_to_match.png")

# heat table of savings over all six cost settings
M = np.array([[E[(E.ds == d) & (E.setting == s) & (E.cost == cm) & (E.batch == B)].energy_saving_pct.iloc[0] for cm, B in cols] for d, s in SET])
fig, ax = plt.subplots(figsize=(6.4, 3.2))
im = ax.imshow(M, cmap="Oranges", vmin=0, vmax=70, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f"{M[i, j]:.1f}%", ha="center", va="center", fontsize=8, color="white" if M[i, j] > 40 else INK)
ax.set_xticks(range(len(cols)), [f"{cm}\nbatch {B}" for cm, B in cols], fontsize=8); ax.set_yticks(range(len(SET)), [lab1(d, s) for d, s in SET], fontsize=8)
ax.grid(False); ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label("Energy saved vs native (%)", fontsize=8); cb.ax.tick_params(labelsize=7)
save(fig, "savings_heatmap.png")

# ---------------------------------------------------------------- accuracy at fixed budgets (difference, Holm CI)
fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.4), sharey=True)
for ax, (b, cm, B) in zip(axes, (("0.50", "GPU", 1), ("0.60", "GPU", 1), ("0.40", "GPU", 32))):
    A = P[(P.metric == f"accuracy at budget {b}") & (P.cost == cm) & (P.batch == B)]
    y = np.arange(len(SET))[::-1]
    for i, (d, s) in enumerate(SET):
        r = A[(A.ds == d) & (A.setting == s)].iloc[0]
        sig = r.reject_holm in (True, "True")
        ax.errorbar(r.d, y[i], xerr=[[r.d - r.ci_holm_lo], [r.ci_holm_hi - r.d]], fmt="o", ms=5, color=C_DEP if sig else "#9a9a9a",
                    mfc=C_DEP if sig else "white", capsize=2, lw=1.2)
    ax.axvline(0, color="#777777", lw=0.8); ax.set_title(f"Budget {float(b):.0%}, {cm} batch {B}", fontsize=9, color=INK)
    ax.set_xlabel("Accuracy, ours − native (points)", fontsize=8); ax.set_yticks(y, [lab1(d, s) for d, s in SET], fontsize=8); ax.grid(axis="y", visible=False)
    ax.set_xlim(-6, 8)
fig.text(0.5, -0.03, "Filled: significant after Holm correction (238 tests). Hollow: not significant. Bars: Holm-adjusted CI.\n"
         "At batch 1 native ThinkingViT cannot run within 40% of a full pass (round 1 alone costs 45%).", ha="center", fontsize=7.5, color=INK2)
fig.tight_layout(); save(fig, "accuracy_at_budget.png")

# ---------------------------------------------------------------- accuracy-energy fronts on the holdout
show = [("flowers", "finetuned"), ("cifar100", "finetuned"), ("cifar100", "frozen"), ("dtd", "frozen")]
fig, axes = plt.subplots(1, 4, figsize=(8.6, 2.7))
for ax, (d, s) in zip(axes, show):
    F = FR[(FR.ds == d) & (FR.setting == s) & (FR.cost == "GPU") & (FR.batch == 1)]
    for fam, c, nm in ((NAT, C_NAT, "Native ThinkingViT"), (DEP, C_DEP, "+ depth exits (ours)")):
        f = F[(F.metric == "front") & (F.family == fam)].sort_values("budget").drop_duplicates(["acc", "energy"])
        ax.plot(f.energy, f.acc, "-o", color=c, ms=3, lw=1.6, label=nm)
    r = F[(F.metric == "reference") & (F.family == R2)].iloc[0]; r1 = F[(F.metric == "reference") & (F.family == "round 1 only")].iloc[0]
    ax.plot(r.energy, r.acc, "s", color=C_R2, ms=6, label="Always round 2"); ax.plot(r1.energy, r1.acc, "D", color="#6a4ce2", ms=5, label="Round 1 only")
    ax.set_title(lab1(d, s), fontsize=8.5, color=INK); ax.set_xlabel("GPU energy, batch 1", fontsize=8); ax.tick_params(labelsize=7)
axes[0].set_ylabel("Holdout accuracy (%)"); axes[0].legend(fontsize=6.5, loc="lower right"); fig.tight_layout(); save(fig, "fronts.png")

# ---------------------------------------------------------------- where images stop at the matched-accuracy point
fig, ax = plt.subplots(figsize=(6.8, 3.0))
y = np.arange(len(SET))[::-1]
for i, (d, s) in enumerate(SET):
    F = FR[(FR.ds == d) & (FR.setting == s) & (FR.cost == "GPU") & (FR.batch == 1) & (FR.metric == "energy to match always-round-2")]
    for off, fam in ((0.2, NAT), (-0.2, DEP)):
        r = F[F.family == fam].iloc[0]; s9, th = r.stop9_pct, r.think_pct; s12 = 100 - s9 - th
        left = 0
        for v, c in ((s9, C_DEP), (s12, C_NAT), (th, C_R2)):
            ax.barh(y[i] + off, v, 0.36, left=left, color=c, edgecolor="white", lw=0.8); left += v
        ax.text(101, y[i] + off, "native" if fam == NAT else "ours", va="center", fontsize=6.5, color=INK2)
ax.set_yticks(y, [lab1(d, s) for d, s in SET], fontsize=8); ax.set_xlim(0, 110); ax.set_xlabel("Share of holdout images (%)")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=C_DEP, label="Stop at block 9"), Patch(color=C_NAT, label="Stop at block 12"), Patch(color=C_R2, label="Run round 2")],
          ncol=3, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 1.13)); ax.grid(axis="y", visible=False); save(fig, "where_images_stop.png")

# ---------------------------------------------------------------- exit accuracies on the holdout
fig, ax = plt.subplots(figsize=(6.8, 2.8)); x = np.arange(len(SET)); w = 0.26
for k, (col, nm, c) in enumerate((("acc_exit9", "Exit 9 (round 1)", C_DEP), ("acc_exit12", "Exit 12 (round 1)", C_NAT), ("acc_round2", "Round 2", C_R2))):
    v = [INFO[(INFO.ds == d) & (INFO.setting == s)][col].iloc[0] for d, s in SET]
    ax.bar(x + (k - 1) * w, v, w * 0.92, color=c, label=nm)
ax.set_xticks(x, [lab(d, s) for d, s in SET], fontsize=7.5); ax.set_ylim(60, 100); ax.set_ylabel("Holdout accuracy (%)")
ax.legend(ncol=3, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 1.14)); ax.grid(axis="x", visible=False); save(fig, "exit_accuracy.png")

# ---------------------------------------------------------------- risk-controlled version
fams = [(NAT, C_NAT, "Native"), (DEP, C_DEP, "Depth exits (ours)")]
R = RISK[RISK.S_half == 0]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
for j, eps in enumerate((0.01, 0.02)):
    ax = axes[j]; y = np.arange(len(SET))[::-1]
    for i, (d, s) in enumerate(SET):
        for off, (fam, c, nm) in zip((0.18, -0.18), fams):
            r = R[(R.ds == d) & (R.setting == s) & (R.eps == eps) & (R.family == fam)].iloc[0]
            ax.barh(y[i] + off, r.energy_GPU_b1, 0.34, color=c, label=nm if i == 0 else None)
            ax.text(r.energy_GPU_b1 + 0.02, y[i] + off, f"risk {r.realised_risk_pct:.2f}%", va="center", fontsize=6, color=INK2)
    ax.set_yticks(y, [lab1(d, s) for d, s in SET] if j == 0 else [""] * len(SET), fontsize=7.5); ax.set_xlim(0, 2.0)
    ax.set_title(f"ε = {eps:.0%}, δ = 0.1", fontsize=9, color=INK); ax.set_xlabel("GPU energy, batch 1 (full pass = 1)", fontsize=8); ax.grid(axis="y", visible=False)
fig.tight_layout(); fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.07)); save(fig, "risk_controlled.png")


# ---------------------------------------------------------------- fine-tuning curves (Flowers, DTD on the GTX 1650; CIFAR-100 on the RTX 4050)
def parse(f):
    rows = []
    for ln in open(f):
        m = re.search(r"epoch (\d+)/(\d+) loss ([\d.]+) train acc r1 ([\d.]+) r2 ([\d.]+) alpha [\d.]+ (\d+)s", ln)
        if m:
            rows.append(dict(ep=int(m[1]), loss=float(m[3]), r1=float(m[4]), r2=float(m[5]), sec=int(m[6])))
    d = pd.DataFrame(rows); return d.drop_duplicates("ep", keep="last")


fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.6)); twins = []
for ax, (ds, nm) in zip(axes, (("flowers", "Flowers-102"), ("dtd", "DTD"), ("cifar100", "CIFAR-100 (10k subset)"))):
    d = parse(os.path.join(L, f"finetune_{ds}.log")); a2 = ax.twinx(); twins.append(a2)
    ax.plot(d.ep, d.r1, "-o", ms=3, color=C_NAT, label="Train acc., round 1 (3 heads)"); ax.plot(d.ep, d.r2, "-o", ms=3, color=C_DEP, label="Train acc., round 2 (6 heads)")
    a2.plot(d.ep, d.loss, "--", color="#777777", lw=1.2, label="Loss"); a2.tick_params(labelsize=7, colors=INK2); a2.spines["right"].set_visible(True); a2.grid(False)
    ax.set_title(nm, fontsize=9, color=INK); ax.set_xlabel("Epoch", fontsize=8); ax.set_ylim(0, 100); ax.tick_params(labelsize=7)
    if ds == "cifar100": a2.set_ylabel("Training loss", fontsize=8)
axes[0].set_ylabel("Training accuracy (%)", fontsize=8)
h1, l1 = axes[0].get_legend_handles_labels(); h2, l2 = twins[0].get_legend_handles_labels()
fig.legend(h1 + h2, l1 + l2, ncol=3, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 1.08)); fig.tight_layout(); save(fig, "finetune_curves.png")


# ---------------------------------------------------------------- method diagram
def box(ax, x, y, w, h, txt, fc, ec="#555555", fs=8, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=INK, fontweight="bold" if bold else "normal")


def arrow(ax, a, b, txt=None, c="#444444", off=(0, 0.12)):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, color=c, lw=1.1, shrinkA=0, shrinkB=0))
    if txt:
        ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], txt, ha="center", va="center", fontsize=6.8, color=c)


fig, ax = plt.subplots(figsize=(8.6, 3.6)); ax.set_xlim(0, 13); ax.set_ylim(0.1, 5.4); ax.axis("off")
lt, ltd, lr2, ld = "#dcebfb", "#fde3d6", "#d4f3ea", "#f2f2f2"
box(ax, 0.1, 3.3, 1.5, 0.9, "Image\n224×224", ld)
box(ax, 2.0, 3.3, 1.5, 0.9, "Patch embed\n(3-head slice)", lt)
box(ax, 3.9, 3.3, 1.5, 0.9, "Blocks 1–6", lt); box(ax, 5.8, 3.3, 1.5, 0.9, "Blocks 7–9", lt); box(ax, 8.9, 3.3, 1.5, 0.9, "Blocks 10–12", lt)
for a, b in ((1.6, 2.0), (3.5, 3.9), (5.4, 5.8)):
    arrow(ax, (a, 3.75), (b, 3.75))
box(ax, 3.95, 2.1, 1.4, 0.65, "Probe 6\n(H₆, a₆)", "#ffffff", fs=7); arrow(ax, (4.65, 3.3), (4.65, 2.75))
box(ax, 5.85, 2.1, 1.4, 0.65, "Probe 9\n(H₉, a₉)", ltd, fs=7); arrow(ax, (6.55, 3.3), (6.55, 2.75))
box(ax, 7.45, 3.35, 1.1, 0.8, "H₉ ≤ a ?", "#ffffff", ec=C_DEP, fs=8, bold=True); arrow(ax, (7.3, 3.75), (7.45, 3.75))
arrow(ax, (8.55, 3.75), (8.9, 3.75), "no", off=(0, 0.14))
box(ax, 7.3, 4.55, 1.4, 0.65, "STOP: exit 9\ncost 0.34", ltd, ec=C_DEP, fs=7, bold=True); arrow(ax, (8.0, 4.15), (8.0, 4.55), "yes", c=C_DEP, off=(0.25, 0))
box(ax, 10.75, 3.35, 1.1, 0.8, "H₁₂ ≤ b ?", "#ffffff", ec=C_NAT, fs=8, bold=True); arrow(ax, (10.4, 3.75), (10.75, 3.75))
box(ax, 10.45, 4.55, 1.7, 0.65, "STOP: exit 9 or 12\n(answer-exit rule) 0.45", lt, ec=C_NAT, fs=6.6, bold=True); arrow(ax, (11.3, 4.15), (11.3, 4.55), "yes", c=C_NAT, off=(0.25, 0))
arrow(ax, (11.3, 3.35), (11.3, 2.55), "no", off=(0.22, 0))
box(ax, 8.9, 1.2, 3.6, 1.35, "ROUND 2 (6 heads, 384 ch.)\ninput = embed₆(x) + α·proj(round-1 tokens)\nblocks 1–12 → answer      total cost 1.44", lr2, ec=C_R2, fs=7.2)
arrow(ax, (9.65, 3.3), (9.65, 2.55), "recycled tokens", c="#2a8f77", off=(-0.75, 0))
ax.text(0.15, 0.75, "Round 1: ThinkingViT's 3-head, 192-channel\nnested sub-network (the first half of every matrix).\n"
        "Our change: exit probes at blocks 6 and 9 and the block-9 stop (orange).\nNative ThinkingViT has only the block-12 test and round 2.\n"
        "Costs: GPU, batch 1, full 6-head pass = 1 (measured).", fontsize=7.2, color=INK2, va="center")
save(fig, "method_diagram.png")

# ---------------------------------------------------------------- protocol / data-split diagram
fig, ax = plt.subplots(figsize=(8.4, 2.5)); ax.set_xlim(0, 13); ax.set_ylim(0, 3.4); ax.axis("off")
box(ax, 0.1, 1.7, 2.6, 1.2, "probe_train\nfit frozen probes /\nfine-tune the backbone", "#f2f2f2", fs=7.5)
box(ax, 3.1, 1.7, 3.0, 1.2, "calibration (cal)\ntemperature, exit probes (ft),\nthresholds a, b, answer exit", lt, fs=7.5)
box(ax, 6.5, 1.7, 2.6, 1.2, "Pre-registration\nPREREG_HOLDOUT.md\n(written 22 Nov 2026)", "#ffffff", ec="#999999", fs=7.5)
box(ax, 9.5, 1.7, 3.4, 1.2, "holdout (read once, 8 Dec 2026)\npaired bootstrap, Holm over\n238 primary tests", ltd, ec=C_DEP, fs=7.5)
for a, b in ((2.7, 3.1), (6.1, 6.5), (9.1, 9.5)):
    arrow(ax, (a, 2.3), (b, 2.3))
ax.text(6.5, 0.85, "Flowers-102: 2,040 / 3,050 / 3,099     CIFAR-100: 50,000 (10,000 used for fine-tuning) / 5,000 / 5,000\n"
        "DTD: 3,760 / 940 / 940     Imagewoof (clean ImageNet-val images only): 8,687 / 250 / 250", ha="center", fontsize=7.5, color=INK2)
save(fig, "protocol.png")

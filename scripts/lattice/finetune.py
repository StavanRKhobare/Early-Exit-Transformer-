# External-validity check: end-to-end fine-tuning of ThinkingViT 3H->6H on a transfer dataset, keeping the nested
# weight sharing. Round 1 runs the first 3 heads / 192 channels as differentiable slices of the 6-head weights
# (common.nested_slice); round 2 runs the 6-head model with token recycling: embed6(x) + alpha * proj(round-1 final
# normed tokens). Both rounds run in every step with one backward pass, loss = 0.5 * CE(round 1) + 0.5 * CE(round 2), the
# ThinkingViT objective (Eq. 5, weights [0.5, 0.5]). New K-class head (round 1 uses its first 192 input columns).
# Recipe (fixed in advance, not tuned on cal): fp32, AdamW (backbone + proj + alpha lr 1e-4, head lr 1e-3), weight decay
# 0.05, 1 warmup epoch then cosine, batch 32, label smoothing 0.1, RandomResizedCrop 224 (scale 0.35-1) + horizontal flip, 10 epochs,
# gradient checkpointing on the round-2 blocks. Trains on probe_train of splits2 only (Flowers: official train+val; DTD:
# train1+val1); cal / holdout are never read here.
# Thermal gate: GPU temperature is sampled every step; before the first epoch, and after any epoch in which it passed
# 90 C, training waits until it is below 75 C. Temperature, SM clock and cooldown time are logged every epoch. A model-only
# fallback checkpoint (ft_<ds>_last.pt) is overwritten after every epoch and removed once the final one is saved.
# Usage: .venv/bin/python scripts/lattice/finetune.py flowers|dtd|cifar100 [--epochs 10] [--subset 10000] [--time]     (--time: 25 steps, then exit)
#        --energy: energy re-measure of the recipe (nothing saved): wait until GPU <= 70 C, 60 s idle draw, then ONE training
#        epoch with NVML GPU energy and RAPL CPU-package energy -> outputs/results/lattice/finetune_energy_<ds>.json
# Output: outputs/scratch/lattice/ft_<ds>.pt ({"sd": state dict in checkpoint key names, "info": ...}), log in OUT.
import os, sys, time, math, json, itertools, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, timm
from torch.func import functional_call
from torch.utils.checkpoint import checkpoint
from PIL import Image
import torchvision.transforms as T
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

DEV = "cuda"; BATCH = 32; LR, LR_HEAD, WD, LS = 1e-4, 1e-3, 0.05, 0.1
args = sys.argv[1:]; ds = args[0]; EPOCHS = int(args[args.index("--epochs") + 1]) if "--epochs" in args else 10; TIME = "--time" in args; ENERGY = "--energy" in args
SUB = int(args[args.index("--subset") + 1]) if "--subset" in args else None     # class-stratified subset of probe_train (seed 0)
LOG = os.path.join(C.OUT, f"finetune_{ds}.log")


class Files(torch.utils.data.Dataset):
    """paths: image files, or a uint8 array (n, H, W, 3) (CIFAR-100: 32x32, upsampled by the 224 crop)."""
    def __init__(s, paths, y):
        s.p, s.y = paths, y
        s.tf = T.Compose([T.RandomResizedCrop(224, scale=(0.35, 1.0), interpolation=T.InterpolationMode.BICUBIC), T.RandomHorizontalFlip(),
                          T.ToTensor(), T.Normalize(C.MEAN, C.STD)])
    def __len__(s): return len(s.p)
    def __getitem__(s, i):
        im = Image.fromarray(s.p[i]) if isinstance(s.p, np.ndarray) else Image.open(s.p[i]).convert("RGB")
        return s.tf(im), int(s.y[i])


class Round1(nn.Module):                       # wrapper so functional_call returns tokens and logits
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, x):
        t = s.m.forward_features(x); return t, s.m.forward_head(t)


def build(K):
    M = C.load_thinkingvit(DEV)
    w6, w3 = M["w6"], M["w3"]
    w6.reset_classifier(K); w3.reset_classifier(K)
    nn.init.zeros_(w6.head.weight); nn.init.zeros_(w6.head.bias)
    proj = M["proj"]; alpha = nn.Parameter(M["alpha"].clone())
    for m in (w6, proj):
        m.train()
    r1 = Round1(w3).to(DEV).train()
    for p in w3.parameters():
        p.requires_grad_(False)
    return w6, r1, proj, alpha


def forward(w6, r1, proj, alpha, x):
    s3 = {f"m.{k}": C.nested_slice(k, v) for k, v in w6.named_parameters()}
    t3, l1 = functional_call(r1, s3, (x,))
    t = C.embed(w6, x) + alpha * proj(t3)
    for b in w6.blocks:
        t = checkpoint(b, t, use_reentrant=False)
    t = w6.norm(t); return l1, w6.head(t[:, 0])


HOT_C, COOL_C = 90, 75


def _nv():
    import pynvml; pynvml.nvmlInit(); return pynvml, pynvml.nvmlDeviceGetHandleByIndex(0)


def temp():
    try:
        nv, h = _nv(); return nv.nvmlDeviceGetTemperature(h, 0)
    except Exception:
        return -1


def clock():
    try:
        nv, h = _nv(); return nv.nvmlDeviceGetClockInfo(h, 1)          # SM clock, MHz
    except Exception:
        return -1


def cooldown():
    t0 = time.time()
    while temp() >= COOL_C:
        time.sleep(5)
    return time.time() - t0


RAPL = "/sys/class/powercap/intel-rapl:0"


def counters():
    nv, h = _nv(); g = nv.nvmlDeviceGetTotalEnergyConsumption(h) / 1000.          # mJ -> J
    try:
        r = int(open(f"{RAPL}/energy_uj").read()) / 1e6
    except (PermissionError, FileNotFoundError):
        r = float("nan")
    return g, r, time.time()


def delta(a, b):
    rmax = int(open(f"{RAPL}/max_energy_range_uj").read()) / 1e6
    return b[0] - a[0], (b[1] - a[1]) % rmax, b[2] - a[2]


def energy_epoch(dl, opt, w6, r1, proj, alpha):
    """Idle draw for 60 s, then one epoch of the exact training step (lr fixed at its peak; lr does not change the cost)."""
    t0 = time.time()
    while temp() > 70:
        time.sleep(5)
    cool = time.time() - t0; c0 = counters(); time.sleep(60); c1 = counters(); gi, ri, ti = delta(c0, c1)
    C.log(LOG, ds, f"ENERGY idle {gi / ti:.1f} W GPU, {ri / ti:.1f} W CPU package (waited {cool:.0f}s for 70 C, start {temp()} C)")
    tl, clk = [], []; it = iter(dl); x, yy = next(it)                               # loader warm-up outside the window
    torch.cuda.synchronize(); c0 = counters(); k = 0
    for x, yy in itertools.chain([(x, yy)], it):
        x, yy = x.to(DEV, non_blocking=True), yy.to(DEV, non_blocking=True); l1, l2 = forward(w6, r1, proj, alpha, x)
        loss = 0.5 * F.cross_entropy(l1, yy, label_smoothing=LS) + 0.5 * F.cross_entropy(l2, yy, label_smoothing=LS)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); k += 1; tl.append(temp()); clk.append(clock())
    torch.cuda.synchronize(); c1 = counters(); g, r, t = delta(c0, c1)
    out = dict(ds=ds, steps=k, seconds=t, gpu_J=g, cpu_pkg_J=r, gpu_W=g / t, cpu_W=r / t, idle_gpu_W=gi / ti, idle_cpu_W=ri / ti,
               gpu_J_per_step=g / k, cpu_J_per_step=r / k, temp_start=tl[0], temp_max=max(tl), temp_end=tl[-1], clock_median=int(np.median(clk)),
               clock_min=min(clk), torch=torch.__version__)
    json.dump(out, open(os.path.join(C.OUT, f"finetune_energy_{ds}.json"), "w"), indent=1); C.log(LOG, ds, "ENERGY", json.dumps(out))


def state_dict(w6, proj, alpha):
    sd = {k: v.detach().cpu() for k, v in w6.state_dict().items()}
    sd.update({"proj_layer.weight": proj.weight.detach().cpu(), "proj_layer.bias": proj.bias.detach().cpu(), "alpha.0": alpha.detach().cpu()})
    return sd


def main():
    torch.manual_seed(0); np.random.seed(0)
    paths, y, _, _ = C.image_list(ds); sp = C.splits2(ds); tr = sp["probe_train"]; K = C.NCLS[ds]
    if SUB:
        rng = np.random.default_rng(0); tr = np.sort(np.concatenate([rng.choice(tr[y[tr] == k], SUB // K, replace=False) for k in range(K)]))
    if ds == "cifar100":
        import pickle
        arr = np.concatenate([pickle.load(open(os.path.join(C.DATASETS[ds], "cifar-100-python", p), "rb"), encoding="latin1")["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
                              for p in ("train", "test")]); src = arr[tr]
    else:
        src = [paths[i] for i in tr]
    dl = torch.utils.data.DataLoader(Files(src, y[tr]), batch_size=BATCH, shuffle=True, num_workers=4, drop_last=True,
                                     persistent_workers=True, pin_memory=True)
    w6, r1, proj, alpha = build(K)
    head = list(w6.head.parameters()); hid = {id(p) for p in head}
    back = [p for p in w6.parameters() if id(p) not in hid] + list(proj.parameters()) + [alpha]
    decay = lambda ps: [p for p in ps if p.dim() > 1]; nodecay = lambda ps: [p for p in ps if p.dim() <= 1]
    opt = torch.optim.AdamW([dict(params=decay(back), lr=LR, weight_decay=WD), dict(params=nodecay(back), lr=LR, weight_decay=0.),
                             dict(params=decay(head), lr=LR_HEAD, weight_decay=WD), dict(params=nodecay(head), lr=LR_HEAD, weight_decay=0.)])
    base = [g["lr"] for g in opt.param_groups]; steps = EPOCHS * len(dl); warm = len(dl); step = 0; t0 = time.time()
    if ENERGY:
        return energy_epoch(dl, opt, w6, r1, proj, alpha)
    C.log(LOG, ds, f"torch {torch.__version__} cuda {torch.version.cuda} cudnn {torch.backends.cudnn.version()} timm {timm.__version__}; "
                   f"{len(tr)} train images, {len(dl)} steps/epoch, {EPOCHS} epochs; thermal gate pause >{HOT_C} C until <{COOL_C} C")
    cool_total = cooldown(); C.log(LOG, ds, f"start cooldown {cool_total:.0f}s, GPU {temp()} C"); hot = False
    for ep in range(EPOCHS):
        if hot:
            w = cooldown(); cool_total += w; C.log(LOG, ds, f"  cooldown before epoch {ep + 1}: {w:.0f}s, GPU {temp()} C")
        tl, n1, n2, n, te, tmax, clk = 0., 0, 0, 0, time.time(), 0, []
        for x, yy in dl:
            x, yy = x.to(DEV, non_blocking=True), yy.to(DEV, non_blocking=True)
            f = step / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))
            for g, b in zip(opt.param_groups, base):
                g["lr"] = b * f
            l1, l2 = forward(w6, r1, proj, alpha, x)
            loss = 0.5 * F.cross_entropy(l1, yy, label_smoothing=LS) + 0.5 * F.cross_entropy(l2, yy, label_smoothing=LS)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); step += 1
            tc = temp(); tmax = max(tmax, tc); clk.append(clock())
            tl += loss.item() * len(yy); n1 += (l1.argmax(1) == yy).sum().item(); n2 += (l2.argmax(1) == yy).sum().item(); n += len(yy)
            if TIME and step == 5:
                torch.cuda.synchronize(); t5 = time.time()
            if TIME and step == 25:
                torch.cuda.synchronize(); s = (time.time() - t5) / 20
                C.log(LOG, ds, f"TIMING {s:.3f} s/step -> {s * len(dl) / 60:.1f} min/epoch, peak mem {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, GPU {temp()} C")
                return
        hot = tmax > HOT_C
        C.log(LOG, ds, f"epoch {ep + 1}/{EPOCHS} loss {tl / n:.3f} train acc r1 {100 * n1 / n:.1f} r2 {100 * n2 / n:.1f} alpha {alpha.item():.3f} "
                       f"{time.time() - te:.0f}s GPU end {temp()} C max {tmax} C, SM clock median {int(np.median(clk))} MHz (min {min(clk)}, max {max(clk)})")
        torch.save(dict(sd=state_dict(w6, proj, alpha), epoch=ep + 1), os.path.join(C.CACHE, f"ft_{ds}_last.pt"))
    sd = state_dict(w6, proj, alpha)
    info = dict(ds=ds, subset=SUB, n_train=len(tr), epochs=EPOCHS, batch=BATCH, lr=LR, lr_head=LR_HEAD, wd=WD, label_smoothing=LS, loss="0.5*CE(r1)+0.5*CE(r2)",
                torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), timm=timm.__version__, minutes=(time.time() - t0) / 60, cooldown_minutes=cool_total / 60, thermal_gate=[HOT_C, COOL_C])
    torch.save(dict(sd=sd, info=info), os.path.join(C.CACHE, f"ft_{ds}.pt")); json.dump(info, open(os.path.join(C.OUT, f"finetune_{ds}.json"), "w"), indent=1)
    os.remove(os.path.join(C.CACHE, f"ft_{ds}_last.pt")); C.log(LOG, ds, f"saved ft_{ds}.pt in {(time.time() - t0) / 60:.1f} min (cooldown {cool_total / 60:.1f} min)")


if __name__ == "__main__":
    main()

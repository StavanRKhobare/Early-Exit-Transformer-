# Lightweight feature cache for the rethink study: 224 px only (resolution is no longer an axis), frozen ThinkingViT,
# float32 compute. For round 1 (w3) and round 2 (w6r, token recycling from w3 at 224), at blocks 6, 9, 12 stores:
#   CLS and patch-token mean (raw block output; block 12 after the final norm), float16
#   with --lens: native ImageNet-head logits at every exit ("logit lens": final norm + head applied to the block's CLS;
#   at block 12 this is ThinkingViT's own output), float16. Used for ImageNet-V2 (no probes there).
# Inputs: image files (resize short side to 256 bicubic, center crop 224) or CIFAR-100 32x32 arrays upsampled to 224
# (bicubic). ImageNet mean/std normalisation.
# Usage: .venv/bin/python scripts/lattice/extract2.py cifar100 | dtd | inv2 --lens
# Output: outputs/scratch/lattice/feats2_<ds>.npz
import os, sys, time, pickle, numpy as np, torch, torch.nn.functional as F
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

LOG = os.path.join(C.OUT, "extract2.log"); DEV = "cuda"; BATCH = 64; R = 224; PASSES = ("w3", "w6r"); LENS = "--lens" in sys.argv; FT = "--ft" in sys.argv
EVAL = "--evalonly" in sys.argv     # only cal + holdout rows are computed (others stay 0); saved compressed      # --ft: use ft_<ds>.pt (finetune.py), output feats2_<ds>_ft.npz


def load224(path):
    im = Image.open(path).convert("RGB"); s = 256; w, h = im.size; sc = s / min(w, h)
    x = im.resize((max(s, round(w * sc)), max(s, round(h * sc))), Image.BICUBIC); w, h = x.size
    l, t = (w - R) // 2, (h - R) // 2
    return np.asarray(x.crop((l, t, l + R, t + R)), dtype=np.uint8)


class Files(torch.utils.data.Dataset):
    def __init__(s, paths): s.p = paths
    def __len__(s): return len(s.p)
    def __getitem__(s, i): return torch.from_numpy(load224(s.p[i]))


def cifar_arrays(root):
    out = []
    for part in ("train", "test"):
        d = pickle.load(open(os.path.join(root, "cifar-100-python", part), "rb"), encoding="latin1")
        out.append(d["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1))
    return np.concatenate(out)


@torch.no_grad()
def main(ds):
    out = os.path.join(C.CACHE, f"feats2_{ds}{'_ft' if FT else ''}.npz")
    if os.path.exists(out):
        C.log(LOG, ds, "exists, skipped"); return
    items, y, _, isval = C.image_list(ds); N = len(y); C.splits2(ds); M = C.load_thinkingvit(DEV, ft=os.path.join(C.CACHE, f"ft_{ds}.pt") if FT else None); A = {}
    KH = M["w6"].head.out_features
    for p in PASSES:
        for e in C.EXITS:
            D = C.WIDTH[p]; A[f"{R}|{p}|{e}|cls"] = np.zeros((N, D), np.float16); A[f"{R}|{p}|{e}|mean"] = np.zeros((N, D), np.float16)
            if LENS:
                A[f"{R}|{p}|{e}|lens"] = np.zeros((N, KH), np.float16)
    sp = C.splits2(ds); rows = np.sort(np.r_[sp["cal"], sp["holdout"]]) if EVAL else np.arange(N)
    if ds == "cifar100":
        arr = cifar_arrays(C.DATASETS[ds]); batches = ((rows[i:i + 256], torch.from_numpy(arr[rows[i:i + 256]])) for i in range(0, len(rows), 256))
    else:
        dl = torch.utils.data.DataLoader(Files([items[i] for i in rows]), batch_size=BATCH, num_workers=4, shuffle=False)
        batches = ((rows[bi * BATCH:(bi + 1) * BATCH], u8) for bi, u8 in enumerate(dl))
    t0 = time.time(); last = 0
    for sl, u8 in batches:
        n = u8.shape[0]; i0 = int(sl[0]); x = C.to_input(u8.numpy(), DEV)
        if ds == "cifar100":
            x = F.interpolate(x, size=(R, R), mode="bicubic", align_corners=False)
        rec3, t3, _ = C.run_pass(M, "w3", x); rec6, _, _ = C.run_pass(M, "w6r", x, t3)
        for p, rec in (("w3", rec3), ("w6r", rec6)):
            m = M["w3"] if p == "w3" else M["w6"]
            for e in C.EXITS:
                c, mu, _ = rec[e]
                A[f"{R}|{p}|{e}|cls"][sl] = c.half().cpu().numpy(); A[f"{R}|{p}|{e}|mean"][sl] = mu.half().cpu().numpy()
                if LENS:
                    A[f"{R}|{p}|{e}|lens"][sl] = m.head(c if e == 12 else m.norm(c)).half().cpu().numpy()
        if i0 - last >= 5000 or i0 == 0:
            last = i0; C.log(LOG, ds, f"{i0 + n}/{N} images, {time.time() - t0:.0f}s")
    A["y"] = y; A["isval"] = isval
    (np.savez_compressed if EVAL else np.savez)(out + ".tmp.npz", **A); os.replace(out + ".tmp.npz", out)
    if LENS:
        C.log(LOG, ds, "native-head top-1:", " ".join(f"{p}@{e}:{100 * (A[f'{R}|{p}|{e}|lens'][rows].argmax(1) == y[rows]).mean():.2f}" for p in PASSES for e in C.EXITS))
    C.log(LOG, ds, f"saved {out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    for ds in [a for a in sys.argv[1:] if not a.startswith("--")]:
        main(ds)
    C.log(LOG, "EXTRACT2 DONE")

# Phase 0 feature cache. Frozen ThinkingViT, float32, no training.
# For every image (official train + val of the dataset), every resolution in {128,160,224} and every pass in
# {w3, w6 (fresh), w6r (recycled from w3 at the same resolution)}, stores at blocks 6, 9, 12:
#   CLS token and patch-token mean (raw block output; block 12 after the final norm), and token spread (mean std over tokens).
# Also stores zero-shot logits from the frozen ImageNet head restricted to the dataset's 10 classes, and two
# image-level "detail" signals computed from the 224 crop (input-level, no network): how much of the image is lost by
# going down to 128 / 160 px and back (mean |x - up(down(x))|), and Laplacian energy.
# Usage: .venv/bin/python scripts/lattice/extract.py nette woof        Output: outputs/scratch/lattice/feats_<ds>.npz
import os, sys, time, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
from timm.data import ImageNetInfo

LOG = os.path.join(C.OUT, "extract.log"); DEV = "cuda"; BATCH = 64


class DS(torch.utils.data.Dataset):
    def __init__(s, paths): s.p = paths
    def __len__(s): return len(s.p)
    def __getitem__(s, i):
        v = C.load_views(s.p[i]); return [torch.from_numpy(v[r]) for r in C.RES]


@torch.no_grad()
def main(ds):
    out = os.path.join(C.CACHE, f"feats_{ds}.npz")
    if os.path.exists(out):
        C.log(LOG, ds, "exists, skipped"); return
    paths, y, wnids, isval = C.image_list(ds); N = len(paths); ZS = ds != "flowers"     # zero-shot head only for ImageNet subsets
    if ZS:
        C.splits(ds); names = ImageNetInfo().label_names(); cls_idx = torch.tensor([names.index(w) for w in wnids], device=DEV)
    M = C.load_thinkingvit(DEV); A = {}
    for r in C.RES:
        for p in C.PASSES:
            for e in C.EXITS:
                D = C.WIDTH[p]; A[f"{r}|{p}|{e}|cls"] = np.zeros((N, D), np.float16); A[f"{r}|{p}|{e}|mean"] = np.zeros((N, D), np.float16)
                A[f"{r}|{p}|{e}|tokstd"] = np.zeros(N, np.float16)
            if ZS:
                A[f"{r}|{p}|zs"] = np.zeros((N, 10), np.float32)
    for k in ("img|dl128", "img|dl160", "img|lap"):
        A[k] = np.zeros(N, np.float32)
    dl = torch.utils.data.DataLoader(DS(paths), batch_size=BATCH, num_workers=4, shuffle=False)
    t0 = time.time(); i0 = 0
    for bi, views in enumerate(dl):
        n = views[0].shape[0]; sl = slice(i0, i0 + n)
        for r, u8 in zip(C.RES, views):
            x = C.to_input(u8.numpy(), DEV)
            if r == 224:
                for rr in (128, 160):
                    up = F.interpolate(F.interpolate(x, size=(rr, rr), mode="bilinear", antialias=True, align_corners=False), size=(224, 224), mode="bilinear", align_corners=False)
                    A[f"img|dl{rr}"][sl] = (x - up).abs().mean((1, 2, 3)).cpu().numpy()
                g = x.mean(1, keepdim=True); lap = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], device=DEV, dtype=x.dtype).view(1, 1, 3, 3)
                A["img|lap"][sl] = F.conv2d(g, lap).pow(2).mean((1, 2, 3)).cpu().numpy()
            rec3, t3, z3 = C.run_pass(M, "w3", x); rec6, _, z6 = C.run_pass(M, "w6", x); rec6r, _, z6r = C.run_pass(M, "w6r", x, t3)
            for p, rec, z in (("w3", rec3, z3), ("w6", rec6, z6), ("w6r", rec6r, z6r)):
                for e in C.EXITS:
                    c, m, s = rec[e]
                    A[f"{r}|{p}|{e}|cls"][sl] = c.half().cpu().numpy(); A[f"{r}|{p}|{e}|mean"][sl] = m.half().cpu().numpy(); A[f"{r}|{p}|{e}|tokstd"][sl] = s.half().cpu().numpy()
                if ZS:
                    A[f"{r}|{p}|zs"][sl] = z[:, cls_idx].float().cpu().numpy()
        i0 += n
        if bi % 20 == 0:
            C.log(LOG, ds, f"{i0}/{N} images, {time.time() - t0:.0f}s, gpu {gpu()}")
    A["y"] = y; A["isval"] = isval
    np.savez(out + ".tmp.npz", **A); os.replace(out + ".tmp.npz", out)
    for r in (C.RES if ZS else ()):     # quick record: zero-shot accuracy of each pass on official val
        C.log(LOG, ds, r, " ".join(f"{p}:{100 * (A[f'{r}|{p}|zs'][isval].argmax(1) == y[isval]).mean():.2f}" for p in C.PASSES))
    C.log(LOG, ds, f"saved {out} in {time.time() - t0:.0f}s")


def gpu():
    import subprocess
    return subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,clocks.gr,power.draw", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()


if __name__ == "__main__":
    for ds in sys.argv[1:] or ["nette", "woof"]:
        main(ds)
    C.log(LOG, "EXTRACT DONE")

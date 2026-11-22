# Shared code for the compute-lattice study (Phase 0). Frozen ThinkingViT 3H->6H (DeiT-S, 800 epochs, EMA weights),
# converted to two plain timm ViTs so every node runs as an ordinary dense model (no per-call weight slicing):
#   w3  = first 3 heads / 192 channels (ViT-Tiny shape), the ThinkingViT first stage
#   w6  = all 6 heads / 384 channels (ViT-S shape), run fresh (no recycled tokens)
#   w6r = w6 with ThinkingViT token recycling: embed6(x) + alpha * proj(w3 final normed tokens at the same resolution)
# Resolution changes use timm's bicubic position-embedding interpolation (the model was trained at 224 only: a handicap
# for the resolution axis, stated in every report).
import os, json, math, numpy as np
try:                                    # analysis-only scripts (cached probabilities) run without torch
    import torch, torch.nn as nn, torch.nn.functional as F, timm
    _nograd = torch.no_grad()
except ImportError:
    torch = nn = F = timm = None; _nograd = lambda f: f
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "outputs", "results", "lattice")
CACHE = os.path.join(ROOT, "outputs", "scratch", "lattice")
CKPT = os.path.join(ROOT, "data", "weights", "ThinkingViT_3_6_800epochs.pth.tar")
DATASETS = {"nette": os.path.join(ROOT, "data", "raw", "imagenette2-320"), "woof": os.path.join(ROOT, "data", "raw", "imagewoof2-320"),
            "flowers": os.path.join(ROOT, "data", "raw", "flowers102"), "cifar100": os.path.join(ROOT, "data", "raw", "cifar100"),
            "dtd": os.path.join(ROOT, "data", "raw", "dtd"), "inv2": os.path.join(ROOT, "data", "raw", "imagenetv2")}
NCLS = {"nette": 10, "woof": 10, "flowers": 102, "cifar100": 100, "dtd": 47, "inv2": 1000}
RES = (128, 160, 224)
PASSES = ("w3", "w6", "w6r")
EXITS = (6, 9, 12)
WIDTH = {"w3": 192, "w6": 384, "w6r": 384}
MEAN, STD, CROP_PCT = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), 0.875
os.makedirs(OUT, exist_ok=True); os.makedirs(CACHE, exist_ok=True)


def log(path, *a):
    import time
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(path, "a") as f:
        f.write(s + "\n")


# ---------------------------------------------------------------- data and splits
def image_list(ds):
    """All images of a dataset in a fixed order: official train then official val. Returns paths, labels, wnids, is_val.
    Flowers-102: images in file order; is_val marks the official test split (train and val are both used for probes)."""
    root = DATASETS[ds]
    if ds == "cifar100":            # items are ("train"|"test", row) into the pickled arrays; is_val = official test
        import pickle
        y, items = [], []
        for part in ("train", "test"):
            d = pickle.load(open(os.path.join(root, "cifar-100-python", part), "rb"), encoding="latin1")
            y += d["fine_labels"]; items += [(part, i) for i in range(len(d["fine_labels"]))]
        return items, np.array(y), [str(c) for c in range(100)], np.array([p == "test" for p, _ in items])
    if ds == "dtd":                 # split 1: train1 + val1 -> probes, test1 -> evaluation
        cls = sorted(os.listdir(os.path.join(root, "dtd", "images"))); paths, y, isval = [], [], []
        for part in ("train1", "val1", "test1"):
            for l in open(os.path.join(root, "dtd", "labels", f"{part}.txt")).read().split():
                paths.append(os.path.join(root, "dtd", "images", l)); y.append(cls.index(l.split("/")[0])); isval.append(part == "test1")
        return paths, np.array(y), cls, np.array(isval)
    if ds == "inv2":                # ImageNet-V2 matched-frequency: folder name = ImageNet class index; evaluation only
        base = os.path.join(root, "imagenetv2-matched-frequency-format-val"); paths, y = [], []
        for c in range(1000):
            for f in sorted(os.listdir(os.path.join(base, str(c)))):
                paths.append(os.path.join(base, str(c), f)); y.append(c)
        return paths, np.array(y), [str(c) for c in range(1000)], np.ones(len(y), bool)
    if ds == "flowers":
        import scipy.io as sio
        lab = sio.loadmat(os.path.join(root, "imagelabels.mat"))["labels"].ravel() - 1
        test = np.zeros(len(lab), bool); test[sio.loadmat(os.path.join(root, "setid.mat"))["tstid"].ravel() - 1] = True
        return [os.path.join(root, "jpg", f"image_{i + 1:05d}.jpg") for i in range(len(lab))], lab, [str(c) for c in range(102)], test
    wnids = sorted(os.listdir(os.path.join(root, "train")))
    paths, labels, isval = [], [], []
    for part in ("train", "val"):
        for c, w in enumerate(wnids):
            for f in sorted(os.listdir(os.path.join(root, part, w))):
                paths.append(os.path.join(root, part, w, f)); labels.append(c); isval.append(part == "val")
    return paths, np.array(labels), wnids, np.array(isval)


def splits(ds):
    """Stratified, seed 0. Official train -> probe_train 70% / policy_cal 30%. Official val -> val 50% / holdout 50%.
    holdout is never read by Phase 0 code."""
    f = os.path.join(OUT, f"splits_{ds}.json")
    if os.path.exists(f):
        return {k: np.array(v) for k, v in json.load(open(f)).items()}
    _, y, _, isval = image_list(ds); rng = np.random.default_rng(0); sp = {k: [] for k in ("probe_train", "policy_cal", "val", "holdout")}
    for part, (a, b), frac in ((False, ("probe_train", "policy_cal"), .7), (True, ("val", "holdout"), .5)):
        for c in np.unique(y):
            idx = np.where((y == c) & (isval == part))[0]; idx = idx[rng.permutation(len(idx))]; k = int(round(frac * len(idx)))
            sp[a] += idx[:k].tolist(); sp[b] += idx[k:].tolist()
    sp = {k: sorted(v) for k, v in sp.items()}
    json.dump(sp, open(f, "w"))
    return {k: np.array(v) for k, v in sp.items()}


def imagenet_val_origin(ds):
    """True for images whose file is an ImageNet-1k VAL image (ILSVRC2012_val_*). Every other Imagenette/Imagewoof image is
    an ImageNet-1k TRAIN image, i.e. part of ThinkingViT's training set. Imagewoof's official val split is ~96% such images."""
    paths = image_list(ds)[0]
    return np.array([os.path.basename(p).startswith("ILSVRC2012_val") for p in paths])


def splits2(ds):
    """Phase 1 splits (seed 10, stratified), built so that no evaluation image was seen by the backbone in training.
    Imagewoof/Imagenette: cal and holdout use only ImageNet-val-origin images (500 per dataset, 50 per class). holdout takes
    25 per class from the clean images that no Phase 0 evaluation ever read (Phase 0 probe_train or holdout); cal is the
    rest. probe_train = official-train images of ImageNet-train origin (probe fitting only). contam_eval = official-val
    images of ImageNet-train origin (contamination diagnostic only).
    Flowers-102: probe_train = official train + val (2,040); official test (6,149) -> cal 50% / holdout 50%.
    CIFAR-100: probe_train = official train (50,000); test -> cal / holdout 50/50. DTD (split 1): train1+val1 (3,760) ->
    probes; test1 (1,880) -> cal / holdout. ImageNet-V2 matched-frequency: no probes (native head); 10,000 -> cal / holdout."""
    f = os.path.join(OUT, f"splits2_{ds}.json")
    if os.path.exists(f):
        return {k: np.array(v) for k, v in json.load(open(f)).items()}
    _, y, _, isval = image_list(ds); rng = np.random.default_rng(10); sp = {}
    if ds in ("flowers", "cifar100", "dtd", "inv2"):     # non-ImageNet sets (and ImageNet-V2, collected after ImageNet)
        sp["probe_train"] = np.where(~isval)[0].tolist(); sp["cal"], sp["holdout"] = [], []
        for c in np.unique(y):
            idx = np.where((y == c) & isval)[0]; idx = idx[rng.permutation(len(idx))]; k = len(idx) // 2
            sp["cal"] += idx[:k].tolist(); sp["holdout"] += idx[k:].tolist()
    else:
        clean = imagenet_val_origin(ds); old = splits(ds); fresh = np.zeros(len(y), bool); fresh[np.r_[old["probe_train"], old["holdout"]]] = True
        sp["probe_train"] = np.where(~isval & ~clean)[0].tolist(); sp["contam_eval"] = np.where(isval & ~clean)[0].tolist(); sp["cal"], sp["holdout"] = [], []
        for c in np.unique(y):
            a = np.where((y == c) & clean & fresh)[0]; b = np.where((y == c) & clean & ~fresh)[0]
            a = a[rng.permutation(len(a))]; assert len(a) >= 25, (ds, c, len(a))
            sp["holdout"] += a[:25].tolist(); sp["cal"] += np.r_[a[25:], b].astype(int).tolist()
    sp = {k: sorted(int(i) for i in v) for k, v in sp.items()}
    json.dump(sp, open(f, "w"))
    return {k: np.array(v) for k, v in sp.items()}


def load_views(path):
    """One decoded image -> uint8 center crops at every resolution (same field of view: resize short side to r/0.875, crop r)."""
    im = Image.open(path).convert("RGB"); out = {}
    for r in RES:
        s = int(math.floor(r / CROP_PCT)); w, h = im.size; sc = s / min(w, h)
        x = im.resize((max(s, round(w * sc)), max(s, round(h * sc))), Image.BICUBIC); w, h = x.size
        l, t = (w - r) // 2, (h - r) // 2; out[r] = np.asarray(x.crop((l, t, l + r, t + r)), dtype=np.uint8)
    return out


def to_input(u8, dev):
    x = torch.from_numpy(u8).to(dev).permute(0, 3, 1, 2).float() / 255.
    m = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1); s = torch.tensor(STD, device=dev).view(1, 3, 1, 1)
    return (x - m) / s


# ---------------------------------------------------------------- models
def nested_slice(k, t, d=192, D=384):
    """ThinkingViT round-1 (first 3 heads / 192 channels) view of a 6-head parameter. Differentiable (slices + cat), so
    fine-tuning through it keeps the two rounds weight-shared."""
    if k.endswith("attn.qkv.weight"):
        return torch.cat([t[i * D:i * D + d, :d] for i in range(3)])
    if k.endswith("attn.qkv.bias"):
        return torch.cat([t[i * D:i * D + d] for i in range(3)])
    if k.endswith("attn.proj.weight"):
        return t[:d, :d]
    if k.endswith("mlp.fc1.weight"):
        return t[:4 * d, :d]
    if k.endswith("mlp.fc1.bias"):
        return t[:4 * d]
    if k.endswith("mlp.fc2.weight"):
        return t[:d, :4 * d]
    if k == "head.weight":
        return t[:, :d]
    if k == "head.bias":
        return t
    if k == "patch_embed.proj.weight":
        return t[:d]
    if k in ("cls_token", "pos_embed"):
        return t[..., :d]
    if t.dim() == 1 and t.shape[0] == D:          # norms, biases of proj / fc2 / patch embed
        return t[:d]
    raise KeyError(f"no slicing rule for {k} {tuple(t.shape)}")


def load_thinkingvit(dev="cuda", ema=True, ft=None):
    """ft: path of a fine-tuned checkpoint written by finetune.py (same key names, head with K classes)."""
    if ft:
        sd = torch.load(ft, map_location="cpu", weights_only=False)["sd"]
    else:
        ck = torch.load(CKPT, map_location="cpu", weights_only=False)
        sd = ck.get("state_dict_ema" if ema and "state_dict_ema" in ck else "state_dict", ck)
    sd = {k.replace("module.", ""): v for k, v in sd.items()}; K = sd["head.weight"].shape[0]; d, D = 192, 384
    w6 = timm.create_model("vit_small_patch16_224", pretrained=False, dynamic_img_size=True, num_classes=K).to(dev).eval()
    w3 = timm.create_model("vit_tiny_patch16_224", pretrained=False, dynamic_img_size=True, num_classes=K).to(dev).eval()
    s6 = {k: v for k, v in sd.items() if k in w6.state_dict()}
    missing = set(w6.state_dict()) - set(s6)
    assert not missing, f"keys missing for w6: {sorted(missing)[:5]}"
    w6.load_state_dict(s6)
    s3 = {k: nested_slice(k, sd[k]) for k in w3.state_dict()}
    for k in s3:
        assert s3[k].shape == w3.state_dict()[k].shape, (k, s3[k].shape, w3.state_dict()[k].shape)
        s3[k] = s3[k].contiguous()
    w3.load_state_dict(s3)
    proj = nn.Linear(d, D).to(dev).eval(); proj.load_state_dict({"weight": sd["proj_layer.weight"], "bias": sd["proj_layer.bias"]})
    alpha = sd["alpha.0"].to(dev).float()
    return {"w3": w3, "w6": w6, "proj": proj, "alpha": alpha}


def embed(m, x):
    t = m._pos_embed(m.patch_embed(x)); return m.norm_pre(t)


@_nograd
def run_pass(M, name, x, prev_tokens=None, record=EXITS):
    """Runs one pass. Returns dict exit -> (cls, patch_mean, token_std) raw block outputs, plus final normed tokens and
    ImageNet logits. For w6r, prev_tokens are w3's final normed tokens at the same resolution."""
    m = M["w3"] if name == "w3" else M["w6"]; t = embed(m, x)
    if name == "w6r":
        t = t + M["alpha"] * M["proj"](prev_tokens)
    rec = {}
    for l, b in enumerate(m.blocks, 1):
        t = b(t)
        if l in record and l != 12:
            p = t[:, 1:]; rec[l] = (t[:, 0], p.mean(1), p.std(1).mean(-1))
    tn = m.norm(t); p = tn[:, 1:]; rec[12] = (tn[:, 0], p.mean(1), p.std(1).mean(-1))
    return rec, tn, m.head(tn[:, 0])

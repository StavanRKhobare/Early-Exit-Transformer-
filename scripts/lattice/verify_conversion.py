# Checks that common.load_thinkingvit reproduces the original ThinkingViT code exactly.
#   step 1 (original code, its vendored timm):  .venv/bin/python scripts/lattice/verify_conversion.py orig
#   step 2 (our converted plain ViTs):          .venv/bin/python scripts/lattice/verify_conversion.py ours
# Uses 64 real Imagenette val images at 224 and 128 px. Reports max |logit difference| for both stages.
import os, sys, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
TMP = os.path.join(ROOT, "outputs", "scratch", "lattice", "verify"); os.makedirs(TMP, exist_ok=True)
mode = sys.argv[1]

if mode == "orig":
    sys.path.insert(0, os.path.join(ROOT, "external", "thinkingvit"))
    import timm
    from timm.models import create_model
    sys.path.insert(0, HERE)
    from PIL import Image
    ck = torch.load(os.path.join(ROOT, "data", "weights", "ThinkingViT_3_6_800epochs.pth.tar"), map_location="cpu", weights_only=False)
    sd = ck.get("state_dict_ema", ck.get("state_dict")); sd = {k.replace("module.", ""): v for k, v in sd.items()}
    out = {}
    for r in (224, 128):
        m = create_model("thinkingvit", pretrained=False, thinking_stages=(3, 6), num_classes=1000, drop_path_rate=0., img_size=r)
        if r != 224:   # original code has no dynamic size; resample pos_embed the same way timm does
            from timm.layers import resample_abs_pos_embed
            sd_r = dict(sd); sd_r["pos_embed"] = resample_abs_pos_embed(sd["pos_embed"], (r // 16, r // 16), num_prefix_tokens=1)
        else:
            sd_r = sd
        print(m.load_state_dict(sd_r, strict=False))
        m = m.cuda().train()   # train() returns both stage logits; drop_path=0 and no dropout, so it is deterministic
        x = torch.from_numpy(np.load(os.path.join(TMP, f"x{r}.npy"))).cuda()
        with torch.no_grad():
            a, b = m(x)
        out[f"s0_{r}"] = a.cpu().numpy(); out[f"s1_{r}"] = b.cpu().numpy()
    np.savez(os.path.join(TMP, "orig.npz"), **out); print("saved original logits")
else:
    sys.path.insert(0, HERE)
    import common as C
    paths, y, _, isval = C.image_list("nette"); idx = np.where(isval)[0][::60][:64]
    M = C.load_thinkingvit("cuda"); ours = {}
    for r in (224, 128):
        u8 = np.stack([C.load_views(paths[i])[r] for i in idx]); x = C.to_input(u8, "cuda")
        np.save(os.path.join(TMP, f"x{r}.npy"), x.cpu().numpy())
        _, t3, z3 = C.run_pass(M, "w3", x); _, _, z6 = C.run_pass(M, "w6r", x, t3)
        ours[f"s0_{r}"] = z3.cpu().numpy(); ours[f"s1_{r}"] = z6.cpu().numpy()
    np.savez(os.path.join(TMP, "ours.npz"), **ours)
    f = os.path.join(TMP, "orig.npz")
    if os.path.exists(f):
        o = np.load(f)
        for k in ours:
            d = np.abs(o[k] - ours[k]).max(); agree = (o[k].argmax(1) == ours[k].argmax(1)).mean()
            print(f"{k}: max|diff| {d:.2e}  top-1 agreement {agree:.3f}")
    else:
        print("inputs saved; now run with 'orig', then 'ours' again to compare")

# Measured float32 GPU cost table for every lattice move, NVML energy counter, cooled protocol
# (wait until the GPU is below COOL_C before each measurement, random order, REPS repeats).
# Ops, each at batch sizes 1, 2, 4, 8, 16, 32:
#   embed|r|w    patch embedding + position embedding (interpolated) for width w in {w3, w6}
#   seg|r|w      one exit segment: 3 blocks + final norm + exit probe + softmax/entropy + host sync (the routing decision)
#   recycle|r    ThinkingViT token recycling for a width move: alpha * proj(w3 tokens) added to the w6 embedding
#   full|r|w     end-to-end pass (embed + 4 segments), to check that the segment costs add up (batch 1 and 32 only)
# Gross energy (includes idle draw during the window), joules per call. CPU-side policy cost is not covered by NVML.
# Usage: .venv/bin/python scripts/lattice/costs.py [--quick]      Output: outputs/results/lattice/costs_gpu_fp32.csv
import os, sys, time, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import pynvml as N

QUICK = "--quick" in sys.argv
LOG = os.path.join(C.OUT, "costs.log"); DEV = "cuda"; COOL_C, TIMEOUT_S = 75, 120     # 70 C was unreachable within minutes in this room (21 Nov); order stays randomised
WINDOW_S = 1.0 if QUICK else 2.5; REPS = 1 if QUICK else 2; BATCHES = (1, 32) if QUICK else (1, 2, 4, 8, 16, 32)
OUTF = os.path.join(C.OUT, "costs_gpu_fp32" + ("_quick" if QUICK else "") + ".csv")
N.nvmlInit(); H = N.nvmlDeviceGetHandleByIndex(0)


def state():
    t = N.nvmlDeviceGetTemperature(H, N.NVML_TEMPERATURE_GPU); c = N.nvmlDeviceGetClockInfo(H, N.NVML_CLOCK_GRAPHICS)
    try:
        th = N.nvmlDeviceGetCurrentClocksEventReasons(H)
    except Exception:
        th = N.nvmlDeviceGetCurrentClocksThrottleReasons(H)
    return dict(temp_c=t, clock_mhz=c, throttle=int(th), sw_thermal=bool(th & 0x20), hw_slowdown=bool(th & 0x8))


def energy_mj():
    return N.nvmlDeviceGetTotalEnergyConsumption(H)


def measure(fn):
    for _ in range(5):
        fn()
    torch.cuda.synchronize(); e0, t0, k = energy_mj(), time.time(), 0
    while time.time() - t0 < WINDOW_S or k < 3:
        fn(); k += 1
    torch.cuda.synchronize(); e1, t1 = energy_mj(), time.time()
    return (e1 - e0) / 1000. / k, (t1 - t0) / k, k


def main():
    M = C.load_thinkingvit(DEV); torch.backends.cudnn.benchmark = False
    probe = {w: nn.Sequential(nn.LayerNorm(2 * D), nn.Linear(2 * D, 10)).to(DEV).eval() for w, D in (("w3", 192), ("w6", 384))}
    ops = []
    for r in C.RES:
        n = (r // 16) ** 2 + 1
        for w in ("w3", "w6"):
            m = M[w]; D = C.WIDTH[w]

            def emb(B, m=m, r=r):
                x = torch.randn(B, 3, r, r, device=DEV)
                return lambda: C.embed(m, x)

            def seg(B, m=m, D=D, n=n, w=w):
                t = torch.randn(B, n, D, device=DEV)

                def f():
                    u = t
                    for b in m.blocks[:3]:
                        u = b(u)
                    u = m.norm(u); pr = F.softmax(probe[w](torch.cat([u[:, 0], u[:, 1:].mean(1)], 1)), -1)
                    (-(pr * pr.clamp_min(1e-12).log()).sum(-1)).cpu()
                return f

            def full(B, m=m, r=r, w=w):
                x = torch.randn(B, 3, r, r, device=DEV)

                def f():
                    u = C.embed(m, x)
                    for i, b in enumerate(m.blocks, 1):
                        u = b(u)
                        if i % 3 == 0:
                            v = m.norm(u) if i == 12 else u
                            pr = F.softmax(probe[w](torch.cat([v[:, 0], v[:, 1:].mean(1)], 1)), -1); (-(pr * pr.clamp_min(1e-12).log()).sum(-1)).cpu()
                return f
            ops += [(f"embed|{r}|{w}", emb), (f"seg|{r}|{w}", seg), (f"full|{r}|{w}", full)]

        def rec(B, n=n):
            t3 = torch.randn(B, n, 192, device=DEV); e6 = torch.randn(B, n, 384, device=DEV)
            return lambda: e6 + M["alpha"] * M["proj"](t3)
        ops.append((f"recycle|{r}", rec))
    plan = [(o, b, rep) for rep in range(REPS) for b in BATCHES for o in ops if not o[0].startswith("full|") or b in (1, 32)]
    old = pd.read_csv(OUTF) if os.path.exists(OUTF) else pd.DataFrame(); done = set(zip(old.op, old.batch, old.rep)) if len(old) else set()
    rng = np.random.default_rng(3); order = rng.permutation(len(plan)); rows = []; t_start = time.time()
    C.log(LOG, f"start: {len(plan)} measurements, {len(done)} already done, gpu {state()}")
    with torch.no_grad():
        for j, i in enumerate(order):
            (name, mk), B, rep = plan[i]
            if (name, B, rep) in done:
                continue
            t0 = time.time()
            while state()["temp_c"] > COOL_C and time.time() - t0 < TIMEOUT_S:
                time.sleep(2)
            s0 = state(); fn = mk(B); J, S, k = measure(fn); s1 = state()
            rows.append(dict(op=name, batch=B, rep=rep, J_call=J, s_call=S, J_img=J / B, iters=k, cooled_s=time.time() - t0,
                             temp_start=s0["temp_c"], temp_end=s1["temp_c"], clock_end=s1["clock_mhz"], sw_thermal=s1["sw_thermal"], hw_slowdown=s1["hw_slowdown"]))
            if len(rows) % 10 == 0 or j == len(order) - 1:
                pd.concat([old, pd.DataFrame(rows)]).to_csv(OUTF, index=False)
                C.log(LOG, f"{len(rows) + len(done)}/{len(plan)} {name} b{B}: {1000 * J / B:.2f} mJ/img, {s1['temp_c']}C {s1['clock_mhz']}MHz, {time.time() - t_start:.0f}s")
    pd.concat([old, pd.DataFrame(rows)]).to_csv(OUTF, index=False)
    C.log(LOG, "COSTS DONE", OUTF)


if __name__ == "__main__":
    main()

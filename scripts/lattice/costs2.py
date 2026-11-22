# Phase 1 measured float32 cost table for every lattice operation, on GPU (NVML) or CPU (Intel RAPL package energy).
# Same operations as costs.py, at batch sizes 1, 2, 4, 8, 16, 32 (full passes at 1 and 32 only, for the additivity check):
#   embed|r|w    patch embedding + interpolated position embedding, width w in {w3, w6}
#   seg|r|w      one exit segment: 3 blocks + final norm + exit probe (102 outputs, the largest head) + softmax/entropy + host sync
#   recycle|r    ThinkingViT token recycling: alpha * proj(w3 tokens) added to the w6 embedding
#   full|r|w     end-to-end pass with all four exit checks
# Protocol: other applications closed; before every measurement wait until the device is at or below COOL_C (GPU 70 C,
# CPU package 60 C; if not reached within TIMEOUT_S (GPU 180 s, CPU 60 s) the measurement runs anyway and its start temperature is recorded);
# 5 warm-up calls, then calls for at least WINDOW_S and at least 3 calls; random order; REPS repeats. Gross energy
# (includes the device's idle draw during the window), joules per call.
# GPU runs also record RAPL package energy over the same window (host-side cost of driving the GPU), when readable.
#   round2|r     ThinkingViT round 2 as deployed: w6 embed + recycling + 12 blocks + final norm + head + softmax/entropy + host sync
# --res 224: only that resolution (rethink study). --strict: GPU start rule is strict (wait up to 15 min for 70 C).
# Usage: .venv/bin/python scripts/lattice/costs2.py --dev gpu|cpu [--quick] [--res 224] [--strict]
# Output: outputs/results/lattice/costs2_<dev>_fp32.csv
import os, sys, time, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

DEVN = sys.argv[sys.argv.index("--dev") + 1]; assert DEVN in ("gpu", "cpu"); DEV = "cuda" if DEVN == "gpu" else "cpu"
QUICK = "--quick" in sys.argv
LOG = os.path.join(C.OUT, f"costs2_{DEVN}.log"); COOL_C = 70 if DEVN == "gpu" else 60; TIMEOUT_S = (900 if "--strict" in sys.argv else 180) if DEVN == "gpu" else 60
RESL = (int(sys.argv[sys.argv.index("--res") + 1]),) if "--res" in sys.argv else C.RES
WINDOW_S = 1.0 if QUICK else 2.5; REPS = 1 if QUICK else 2; BATCHES = (1, 32) if QUICK else (1, 2, 4, 8, 16, 32)
OUTF = os.path.join(C.OUT, f"costs2_{DEVN}_fp32" + ("_quick" if QUICK else "") + ("_r%d" % RESL[0] if len(RESL) == 1 else "") + ".csv")
RAPL = "/sys/class/powercap/intel-rapl:0"; NCLS = 102


def rapl_uj():
    try:
        return int(open(f"{RAPL}/energy_uj").read())
    except (PermissionError, FileNotFoundError):
        return None


RAPL_MAX = int(open(f"{RAPL}/max_energy_range_uj").read()) if rapl_uj() is not None else None
if DEVN == "cpu" and RAPL_MAX is None:
    sys.exit("RAPL energy counter not readable: run  sudo chmod a+r /sys/class/powercap/intel-rapl:0/energy_uj")
if DEVN == "gpu":
    import pynvml as N
    N.nvmlInit(); H = N.nvmlDeviceGetHandleByIndex(0)


def cpu_temp():
    for z in sorted(os.listdir("/sys/class/thermal")):
        if z.startswith("thermal_zone") and open(f"/sys/class/thermal/{z}/type").read().strip() == "x86_pkg_temp":
            return int(open(f"/sys/class/thermal/{z}/temp").read()) // 1000
    return -1


def cpu_mhz():
    try:
        return int(np.mean([float(l.split(":")[1]) for l in open("/proc/cpuinfo") if l.startswith("cpu MHz")]))
    except Exception:
        return -1


def state():
    if DEVN == "cpu":
        return dict(temp_c=cpu_temp(), clock_mhz=cpu_mhz(), sw_thermal=False, hw_slowdown=False)
    t = N.nvmlDeviceGetTemperature(H, N.NVML_TEMPERATURE_GPU); c = N.nvmlDeviceGetClockInfo(H, N.NVML_CLOCK_GRAPHICS)
    try:
        th = N.nvmlDeviceGetCurrentClocksEventReasons(H)
    except Exception:
        th = N.nvmlDeviceGetCurrentClocksThrottleReasons(H)
    return dict(temp_c=t, clock_mhz=c, sw_thermal=bool(th & 0x20), hw_slowdown=bool(th & 0x8))


def sync():
    if DEV == "cuda":
        torch.cuda.synchronize()


def counters():
    g = N.nvmlDeviceGetTotalEnergyConsumption(H) / 1000. if DEVN == "gpu" else None     # mJ -> J
    return g, rapl_uj()


def rapl_delta(a, b):
    if a is None or b is None:
        return np.nan
    return ((b - a) % RAPL_MAX) / 1e6


def measure(fn):
    for _ in range(5):
        fn()
    sync(); (g0, r0), t0, k = counters(), time.time(), 0
    while time.time() - t0 < WINDOW_S or k < 3:
        fn(); k += 1
    sync(); (g1, r1), t1 = counters(), time.time()
    host = rapl_delta(r0, r1) / k; dev = (g1 - g0) / k if DEVN == "gpu" else host
    return dev, host, (t1 - t0) / k, k


def main():
    M = C.load_thinkingvit(DEV); torch.backends.cudnn.benchmark = False
    probe = {w: nn.Sequential(nn.LayerNorm(2 * D), nn.Linear(2 * D, NCLS)).to(DEV).eval() for w, D in (("w3", 192), ("w6", 384))}
    ops = []
    for r in RESL:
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

        def round2(B, r=r, n=n):
            x = torch.randn(B, 3, r, r, device=DEV); t3 = torch.randn(B, n, 192, device=DEV); m = M["w6"]

            def f():
                u = C.embed(m, x) + M["alpha"] * M["proj"](t3)
                for b in m.blocks:
                    u = b(u)
                pr = F.softmax(m.head(m.norm(u)[:, 0]), -1); (-(pr * pr.clamp_min(1e-12).log()).sum(-1)).cpu()
            return f
        ops.append((f"round2|{r}", round2))
    plan = [(o, b, rep) for rep in range(REPS) for b in BATCHES for o in ops if not o[0].startswith(("full|", "round2|")) or b in (1, 32)]
    old = pd.read_csv(OUTF) if os.path.exists(OUTF) else pd.DataFrame(); done = set(zip(old.op, old.batch, old.rep)) if len(old) else set()
    rng = np.random.default_rng(3); order = rng.permutation(len(plan)); rows = []; t_start = time.time()
    C.log(LOG, f"start {DEVN}: {len(plan)} measurements, {len(done)} already done, threads {torch.get_num_threads()}, rapl {'yes' if RAPL_MAX else 'no'}, state {state()}")
    with torch.no_grad():
        for j, i in enumerate(order):
            (name, mk), B, rep = plan[i]
            if (name, B, rep) in done:
                continue
            t0 = time.time()
            while state()["temp_c"] > COOL_C and time.time() - t0 < TIMEOUT_S:
                time.sleep(2)
            s0 = state(); fn = mk(B); J, Jh, S, k = measure(fn); s1 = state()
            rows.append(dict(op=name, batch=B, rep=rep, J_call=J, J_host_call=Jh, s_call=S, J_img=J / B, iters=k, cooled_s=time.time() - t0,
                             temp_start=s0["temp_c"], temp_end=s1["temp_c"], clock_end=s1["clock_mhz"], sw_thermal=s1["sw_thermal"], hw_slowdown=s1["hw_slowdown"]))
            del fn
            if len(rows) % 10 == 0 or j == len(order) - 1:
                pd.concat([old, pd.DataFrame(rows)]).to_csv(OUTF, index=False)
                C.log(LOG, f"{len(rows) + len(done)}/{len(plan)} {name} b{B}: {1000 * J / B:.2f} mJ/img, start {s0['temp_c']}C end {s1['temp_c']}C {s1['clock_mhz']}MHz, {time.time() - t_start:.0f}s")
    pd.concat([old, pd.DataFrame(rows)]).to_csv(OUTF, index=False)
    C.log(LOG, f"COSTS2 {DEVN} DONE", OUTF)


if __name__ == "__main__":
    main()

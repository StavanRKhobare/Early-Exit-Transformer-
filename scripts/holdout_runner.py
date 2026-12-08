# One-command runner for the single, pre-registered holdout read (see RUNBOOK_HOLDOUT.md and
# outputs/results/lattice/PREREG_ADDENDUM_EXECUTION.md). Started by run_holdout.bat (Windows) with the project's .venv
# Python; also works on Linux/macOS:  python3 scripts/holdout_runner.py
# Order: checks -> one RUN confirmation -> packages -> data from Google Drive -> dry-run check -> holdout part 1 -> commit +
# push -> CIFAR-100 fine-tune (only if an NVIDIA GPU is present) -> holdout part 2 (cifar100:finetuned only) -> merge (Holm
# over all tests) -> commit + push -> zips for the files GitHub cannot take.
# Uses only the Python standard library itself. Safe to run again: finished steps are skipped, and no holdout part ever
# runs twice.
import os, sys, json, time, shutil, hashlib, zipfile, tarfile, platform, subprocess, urllib.request, datetime, importlib

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(ROOT)
PY = sys.executable
LAT = os.path.join("outputs", "results", "lattice")
CACHE = os.path.join("outputs", "scratch", "lattice")
DL = os.path.join("outputs", "downloads")
LOGS = "logs"
SELFTEST = "--selftest" in sys.argv        # maintainers only: the whole flow on CALIBRATION data (holdout.py --dry), no fine-tune
PART1, PART2, FINAL = (os.path.join(LAT, d) for d in (("selftest_part1", "selftest_part2", "selftest_final") if SELFTEST else
                                                      ("holdout_part1", "holdout_part2", "holdout")))
PUBLOGS = os.path.join(LAT, "holdout_logs")                 # sanitised copies of the logs, committed to GitHub
DRIVE_FOLDER = "https://drive.google.com/drive/folders/1kNMu7Wcisd7YDRJmBdbjfroHHh9hAGtI"
BUNDLE = dict(id="1-oGWQsi7GQJo-j7R2jlmLYIFWUccimII", path=os.path.join(DL, "holdout_bundle.zip"),
              sha="8062137b4d1ae6c6129d9bbd717613daeca53dd976c8cc87bad3c43ccfb3c4cf")
CKPT = dict(id="143VXu0TW5eykRoXy1xEI7RH-JcxVp5Uf", path=os.path.join("data", "weights", "ThinkingViT_3_6_800epochs.pth.tar"),
            sha="5bebcd37217fff428c4a903f60a1d1412c03ef3fdf46a34ae80e4feaae8b6e8f")
NPZ = {"feats2_dtd_ft.npz": "bac884540428f44b5ba5edb71e1867339ccfb6488c1576bedcfd89e8018b3f35",
       "feats2_flowers_ft.npz": "22cd476ac52bcbf45cd5f26de52486fd6944d3c25d9ef1bc65801a6976ffa503",
       "probs2_cifar100.npz": "49f13026b8d8e9b48c24017d86c3635dd178619239199187cb2d291c830ab81b",
       "probs2_dtd.npz": "e9bc9c6ef8c2f9738019d2e71f3274ddae8b4815d8cdef3a1aab7b642788bf83",
       "probs2_flowers.npz": "2c7ad1d77b35737beb857feb9bb15d88c5eeb8ecc6fbccf64896978b7c63ecd8",
       "probs2_woof.npz": "9df35142bf1403f77db6c0071e64026e6a5fb9969ad9163a2a819b60f0797c8d"}
REQUIRED = ["PREREG_HOLDOUT.md", "PREREG_ADDENDUM_EXECUTION.md", "costs2_cpu_fp32_r224.csv", "costs2_gpu_fp32_r224.csv",
            "splits2_cifar100.json", "splits2_dtd.json", "splits2_flowers.json", "splits2_woof.json", "splits_woof.json",
            os.path.join("holdout_dry_reference", "primary.csv")]
CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"
FT_FEATS = os.path.join(CACHE, "feats2_cifar100_ft.npz")
FT_MODEL = os.path.join(CACHE, "ft_cifar100.pt")
RESULTS_ZIP = os.path.join(ROOT, "holdout_results.zip")
FT_ZIP = os.path.join(ROOT, "cifar100_finetune_artifacts.zip")
ENV = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
os.makedirs(LOGS, exist_ok=True)
RUNLOG = open(os.path.join(LOGS, "runner.log"), "a", encoding="utf-8")
GIT = {"ok": False}                                          # set by git_setup(): can this machine push results?
HERE = os.path.join(LOGS, "parts_run_on_this_machine.json")   # which holdout parts THIS machine produced


class StepFailed(Exception):
    pass


# ------------------------------------------------------------------ small helpers
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); RUNLOG.write(time.strftime("%Y-%m-%d %H:%M:%S ") + s + "\n"); RUNLOG.flush()


def step(title):
    say(""); say("=" * 78); say(title); say("=" * 78)


def stop(msg):
    say(""); say("STOPPED: " + msg); say(f"Logs are in {os.path.join(ROOT, LOGS)}. Send that folder to Stavan if you are unsure what to do.")
    sys.exit(1)


def ask(q, options):
    opts = [o.lower() for o in options]
    while True:
        a = input(f"{q} [{'/'.join(options)}]: ").strip().lower()
        say(f"  answer: {a}")
        if a in opts:
            return a


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run(cmd, logname, extra_env=None):
    """Run a command, showing its output and copying it to logs/<logname>. Returns the exit code."""
    env = dict(ENV, **(extra_env or {}))
    say("  $ " + " ".join(cmd)); say(f"  (output also saved to {os.path.join(LOGS, logname)})")
    with open(os.path.join(LOGS, logname), "a", encoding="utf-8") as log:
        log.write(f"\n===== {datetime.datetime.now().isoformat(timespec='seconds')}  {' '.join(cmd)}\n")
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True, encoding="utf-8", errors="replace", bufsize=1)
        for line in p.stdout:
            sys.stdout.write(line); sys.stdout.flush(); log.write(line); log.flush()
        return p.wait()


def git(*args, check=False):
    out = subprocess.run(["git", *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if check and out.returncode != 0:
        raise StepFailed(f"git {' '.join(args)} failed: {out.stderr.strip()[-500:]}")
    return out


def has_gpu():
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        out = subprocess.run([smi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
        return out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else None
    except Exception:
        return None


def done(d):
    return os.path.exists(os.path.join(d, "meta.json"))


def ran_here():
    return json.load(open(HERE)) if os.path.exists(HERE) else []


def mark_here(d):
    json.dump(sorted(set(ran_here()) | {os.path.basename(d)}), open(HERE, "w"))


def settings_of(d):
    return [tuple(s) for s in json.load(open(os.path.join(d, "meta.json")))["settings"]] if done(d) else []


# ------------------------------------------------------------------ preparation
def check_repo():
    step("STEP 1: check the repository")
    say(f"Repository root: {ROOT}")
    missing = [f for f in REQUIRED if not os.path.exists(os.path.join(LAT, f))]
    if missing:
        stop("these files are missing: " + ", ".join(missing) + ". Run 'git pull' in the repository root, or clone it again.")
    say("All required repository files are present.")


def git_setup():
    step("STEP 2: GitHub access (results are committed and pushed to main automatically)")
    if not shutil.which("git") or not os.path.isdir(".git"):
        say("This folder is not a git clone (or Git is not installed), so results cannot be pushed automatically.")
        say("Everything still runs; at the end, upload holdout_results.zip to the Drive folder instead.")
        if ask("Continue without pushing to GitHub?", ["yes", "no"]) == "no":
            stop("install Git for Windows (https://git-scm.com/download/win), clone the repository with git, and run this again.")
        return
    pull = git("pull", "--ff-only", "origin", "main")
    say("git pull: " + (pull.stdout.strip().splitlines() or ["ok"])[-1] if pull.returncode == 0 else "git pull failed: " + pull.stderr.strip()[-300:])
    foreign = [os.path.basename(d) for d in (PART1, PART2, FINAL) if done(d) and os.path.basename(d) not in ran_here()]
    if foreign:
        stop(f"the repository already contains holdout results made on another machine ({', '.join(foreign)}): a teammate has run "
             "the holdout read. It is never run twice. Coordinate with the team and Stavan before doing anything else.")
    if not git("config", "user.name").stdout.strip():
        n = input("Your name for the commit (e.g. Sudarshan S N): ").strip(); git("config", "user.name", n or "Green ViT teammate")
    if not git("config", "user.email").stdout.strip():
        e = input("Your GitHub email (or your GitHub no-reply address): ").strip(); git("config", "user.email", e or "noreply@users.noreply.github.com")
    say("Checking that this machine may push to the repository (a browser login window may open once) ...")
    t = git("push", "--dry-run", "origin", "HEAD:main")
    if t.returncode == 0:
        GIT["ok"] = True; say("Push access OK.")
    else:
        say("Push access FAILED: " + t.stderr.strip()[-400:])
        say("Ask Stavan to add your GitHub account as a collaborator (repository Settings -> Collaborators), accept the invitation,")
        say("then run this script again. Or continue now and upload holdout_results.zip to Drive at the end.")
        if ask("Continue without pushing to GitHub?", ["yes", "no"]) == "no":
            stop("fix GitHub access first, then run this script again.")


def plan():
    step("STEP 3: plan (fixed now, before any holdout result exists)")
    if os.path.exists(FT_FEATS) or "('cifar100', 'finetuned')" in str(settings_of(PART1)):
        ft = "have"; say("CIFAR-100 fine-tuned features already exist: they are included without fine-tuning again.")
    else:
        gpu = None if SELFTEST else has_gpu()
        ft = "run" if gpu else "skip"
        say(f"NVIDIA GPU: {gpu}" if gpu else "No NVIDIA GPU found: the CIFAR-100 fine-tune is skipped (PREREG_ADDENDUM_EXECUTION.md, rule 1).")
        if gpu:
            say("The CIFAR-100 fine-tune will run automatically right after holdout part 1 (about 1.5-4 h; keep the laptop plugged in and awake).")
    say("Holdout part 1 (about 5 min) runs after the environment check, and its results are pushed straight away.")
    if not done(PART1):
        say(""); say("From here on nothing may be changed: no thresholds, settings, code or data.")
        if input("Type RUN (capital letters) to start everything, including the single holdout read: ").strip() != "RUN":
            stop("not started.")
        say("  answer: RUN")
    return ft


def install(cuda):
    step(f"STEP 4: install Python packages ({'CUDA' if cuda else 'CPU'} PyTorch + requirements_holdout.txt)")
    marker = os.path.join(sys.prefix, "holdout_deps.json")           # inside the .venv folder
    want = "cuda" if cuda else "cpu"
    have = json.load(open(marker)).get("flavor") if os.path.exists(marker) else None
    if have == want or (have == "cuda" and want == "cpu"):            # CUDA PyTorch also runs the CPU-only steps
        say(f"Packages already installed ({have} PyTorch)."); return have
    uv = os.environ.get("UV_EXE") or shutil.which("uv")
    pip = [uv, "pip", "install", "-p", PY] if uv else [PY, "-m", "pip", "install"]
    reinstall = "--reinstall" if uv else "--force-reinstall"
    index = "https://download.pytorch.org/whl/cu126" if cuda else "https://download.pytorch.org/whl/cpu"
    # torch and torchvision MUST come from the same index in one command (otherwise: "operator torchvision::nms does not exist")
    if run(pip + [reinstall, "torch", "torchvision", "--index-url", index], "install.log") != 0:
        stop("installing PyTorch failed (see logs/install.log). Check the internet connection and free disk space.")
    if run(pip + ["-r", "requirements_holdout.txt"], "install.log") != 0:
        stop("installing requirements_holdout.txt failed (see logs/install.log).")
    chk = "import torch, torchvision, timm, sklearn, scipy, pandas, gdown; print('torch', torch.__version__, 'torchvision', torchvision.__version__, 'timm', timm.__version__, 'cuda available', torch.cuda.is_available())"
    if run([PY, "-c", chk], "install.log") != 0:
        stop("the packages do not import (see logs/install.log).")
    if cuda and run([PY, "-c", "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"], "install.log") != 0:
        stop("CUDA PyTorch cannot see the GPU. Update the NVIDIA driver (version 528 or newer), restart, then run this script again.")
    json.dump(dict(flavor=want), open(marker, "w"))
    return want


def gdrive(item, what):
    if os.path.exists(item["path"]) and sha256(item["path"]) == item["sha"]:
        say(f"{what} already downloaded and verified: {item['path']}"); return
    os.makedirs(os.path.dirname(item["path"]), exist_ok=True)
    importlib.invalidate_caches(); import gdown
    for attempt in range(1, 4):
        say(f"Downloading {what} from Google Drive (attempt {attempt}/3) -> {item['path']}")
        try:
            gdown.download(id=item["id"], output=item["path"], quiet=False)
        except Exception as e:
            say(f"  download error: {e}")
        if os.path.exists(item["path"]) and sha256(item["path"]) == item["sha"]:
            say("  checksum OK"); return
        say("  checksum does not match (incomplete or wrong file); retrying")
        if os.path.exists(item["path"]):
            os.remove(item["path"])
        time.sleep(5)
    raise StepFailed(f"could not download {what}. Open {DRIVE_FOLDER} in a browser, download {os.path.basename(item['path'])}, "
                     f"put it at {os.path.join(ROOT, item['path'])}, and run this script again.")


def get_bundle():
    step("STEP 5: download the data bundle from Google Drive (341 MB) and unpack it")
    if all(os.path.exists(os.path.join(CACHE, f)) and sha256(os.path.join(CACHE, f)) == s for f, s in NPZ.items()):
        say("Bundle files already unpacked and verified."); return
    try:
        gdrive(BUNDLE, "holdout_bundle.zip")
    except StepFailed as e:
        stop(str(e))
    say(f"Unpacking into {os.path.join(ROOT, 'outputs')}")
    with zipfile.ZipFile(BUNDLE["path"]) as z:
        z.extractall("outputs")
    bad = [f for f, s in NPZ.items() if not os.path.exists(os.path.join(CACHE, f)) or sha256(os.path.join(CACHE, f)) != s]
    if bad:
        stop("these unpacked files have the wrong checksum: " + ", ".join(bad))
    say("All 6 bundle files verified.")


def dry_run(flavor):
    step("STEP 6: environment check - dry run on calibration data only (never reads the holdout), about 5 min")
    ok = os.path.join(LOGS, f"dry_PASS_{flavor}.ok")
    if os.path.exists(ok) or done(PART1):
        say("Dry-run check already PASSED in this environment."); return
    if run([PY, "-u", os.path.join("scripts", "lattice", "holdout.py"), "--dry"], "dry_run.log", {"HOLDOUT_DEV": "cpu"}) != 0:
        stop("the dry run crashed (see logs/dry_run.log). The holdout was NOT read.")
    if run([PY, "-u", os.path.join("scripts", "lattice", "compare_dry.py")], "dry_compare.log") != 0:
        stop("the dry run does NOT reproduce the reference (see logs/dry_compare.log). The holdout was NOT read; send the logs to Stavan.")
    open(ok, "w").write(datetime.datetime.now().isoformat())
    say("PASS: this machine reproduces the reference dry run.")


# ------------------------------------------------------------------ holdout parts, fine-tune, merge
def holdout_part(outdir, only, title):
    step(title)
    if done(outdir):
        say(f"Already completed ({outdir}); a holdout part never runs twice."); return True
    env = {"HOLDOUT_DEV": "cpu", "HOLDOUT_OUTDIR": os.path.basename(outdir)}
    if only:
        env["HOLDOUT_ONLY"] = only
    t0 = time.time()
    rc = run([PY, "-u", os.path.join("scripts", "lattice", "holdout.py")] + (["--dry"] if SELFTEST else []), "holdout_run.log", env)
    if rc != 0 or not done(outdir):
        return False
    mark_here(outdir)
    say(f"Finished in {(time.time() - t0) / 60:.1f} min. Settings: {settings_of(outdir)}")
    return True


def get_cifar100():
    root = os.path.join("data", "raw", "cifar100")
    if os.path.exists(os.path.join(root, "cifar-100-python", "train")):
        say("CIFAR-100 already present."); return
    os.makedirs(root, exist_ok=True); os.makedirs(DL, exist_ok=True); tgz = os.path.join(DL, "cifar-100-python.tar.gz")
    for attempt in range(1, 4):
        try:
            say(f"Downloading CIFAR-100 (about 170 MB, attempt {attempt}/3)")
            urllib.request.urlretrieve(CIFAR_URL, tgz, reporthook=lambda b, bs, t: print(f"\r  {min(100, b * bs * 100 // max(t, 1))}%", end="", flush=True))
            print(); break
        except Exception as e:
            print(); say(f"  download error: {e}"); time.sleep(5)
    else:
        raise StepFailed(f"could not download CIFAR-100 from {CIFAR_URL}")
    with tarfile.open(tgz) as t:
        t.extractall(root, filter="data")
    os.remove(tgz); say("CIFAR-100 ready.")


def finetune():
    step("STEP 9: CIFAR-100 fine-tune on the GPU (fixed recipe; nothing may be changed)")
    if os.path.exists(FT_FEATS):
        say("Fine-tuned CIFAR-100 features already exist; skipping."); return
    gdrive(CKPT, "ThinkingViT checkpoint (354 MB)")
    get_cifar100()
    fl = os.path.join("scripts", "lattice", "finetune.py")
    if not (os.path.exists(FT_MODEL) and os.path.exists(os.path.join(LAT, "finetune_cifar100.json"))):
        say("Timing test: 25 training steps (nothing is saved).")
        if run([PY, "-u", fl, "cifar100", "--epochs", "10", "--subset", "10000", "--time"], "finetune_cifar100_console.log") != 0:
            raise StepFailed("the fine-tune timing test failed (see logs/finetune_cifar100_console.log).")
        timing = [l for l in open(os.path.join(LAT, "finetune_cifar100.log"), encoding="utf-8", errors="replace") if "TIMING" in l]
        if timing:
            say("  " + timing[-1].strip()); say("  The full run is 10 epochs, plus cooling pauses whenever the GPU passes 90 C.")
        say("Starting the full fine-tune now. Keep the laptop plugged in and awake.")
        if run([PY, "-u", fl, "cifar100", "--epochs", "10", "--subset", "10000"], "finetune_cifar100_console.log") != 0:
            raise StepFailed("the fine-tune crashed (see logs/finetune_cifar100_console.log). Running this script again restarts it from the beginning.")
    say("Extracting fine-tuned features for the cal + holdout images (computes features only; evaluates nothing).")
    if run([PY, "-u", os.path.join("scripts", "lattice", "extract2.py"), "cifar100", "--ft", "--lens", "--evalonly"], "extract_cifar100_ft.log") != 0 \
            or not os.path.exists(FT_FEATS):
        raise StepFailed("feature extraction failed (see logs/extract_cifar100_ft.log).")
    say(f"Done: {FT_FEATS}")


def merge():
    step("STEP 11: merge the holdout parts (Holm over all tests) -> final results")
    parts = [os.path.basename(d) for d in (PART1, PART2) if done(d)]
    if run([PY, "-u", os.path.join("scripts", "lattice", "holdout_merge.py"), os.path.basename(FINAL), *parts], "holdout_run.log") != 0 or not done(FINAL):
        raise StepFailed("merging failed (see logs/holdout_run.log). The part results are safe in holdout_part1 / holdout_part2.")
    mark_here(FINAL)
    say(f"Final results: {FINAL}  (settings: {settings_of(FINAL)})")


# ------------------------------------------------------------------ publishing
def sanitise(text):
    for s, r in ((ROOT, "<repo>"), (os.path.expanduser("~"), "~")):
        text = text.replace(s, r).replace(s.replace("\\", "/"), r)
    return text


def write_run_info(ft):
    os.makedirs(PUBLOGS, exist_ok=True)
    uv = os.environ.get("UV_EXE") or shutil.which("uv")
    frz = subprocess.run([uv, "pip", "freeze", "-p", PY] if uv else [PY, "-m", "pip", "freeze"], capture_output=True, text=True)
    open(os.path.join(PUBLOGS, "env_freeze.txt"), "w", encoding="utf-8").write(frz.stdout)
    info = dict(updated=datetime.datetime.now().isoformat(timespec="seconds"), os=platform.platform(), python=platform.python_version(),
                processor=platform.processor(), gpu=has_gpu(), cifar100_finetune=ft, parts_done=[os.path.basename(d) for d in (PART1, PART2, FINAL) if done(d)])
    json.dump(info, open(os.path.join(PUBLOGS, "run_info.json"), "w"), indent=1)
    for f in os.listdir(LOGS):                                        # sanitised copies (no user names / home paths)
        if f.endswith(".log"):
            open(os.path.join(PUBLOGS, f), "w", encoding="utf-8").write(sanitise(open(os.path.join(LOGS, f), encoding="utf-8", errors="replace").read()))
    for f in ("finetune_cifar100.log", "finetune_cifar100.json", "extract2.log"):
        if os.path.exists(os.path.join(LAT, f)):
            open(os.path.join(PUBLOGS, f), "w", encoding="utf-8").write(sanitise(open(os.path.join(LAT, f), encoding="utf-8", errors="replace").read()))


def publish(ft, message):
    write_run_info(ft)
    if not GIT["ok"]:
        say("(GitHub push not available on this machine: results will be in holdout_results.zip for Drive.)"); return
    say("Committing and pushing the results to GitHub (main) ...")
    try:
        paths = [d for d in (PART1, PART2, FINAL, os.path.join(LAT, "holdout_dry"), PUBLOGS) if os.path.exists(d)]
        git("add", "-f", *paths, check=True)
        if git("diff", "--cached", "--quiet").returncode == 0:
            say("Nothing new to commit."); return
        git("commit", "-m", message, check=True)
        for attempt in range(1, 4):
            git("pull", "--rebase", "origin", "main")
            if git("push", "origin", "HEAD:main").returncode == 0:
                say("Pushed to GitHub (main)."); return
            say(f"  push failed (attempt {attempt}/3); retrying"); time.sleep(10)
        say("Push failed. The commit is saved locally; results are also in holdout_results.zip for Drive.")
    except StepFailed as e:
        say(f"Git error: {e}. Results are also in holdout_results.zip for Drive.")


def make_zips(ft):
    step("STEP 12: zips for Google Drive (backup + files GitHub cannot take)")
    with zipfile.ZipFile(RESULTS_ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for d in (PART1, PART2, FINAL, os.path.join(LAT, "holdout_dry"), PUBLOGS, LOGS):
            for base, _, files in os.walk(d):
                for f in files:
                    z.write(os.path.join(base, f))
    say(f"  {RESULTS_ZIP}  ({os.path.getsize(RESULTS_ZIP) / 2**20:.1f} MB): all results and logs (backup of what was pushed)")
    big = [p for p in (FT_MODEL, FT_FEATS, os.path.join(LAT, "finetune_cifar100.json"), os.path.join(LAT, "finetune_cifar100.log")) if os.path.exists(p)]
    if os.path.exists(FT_MODEL) or os.path.exists(FT_FEATS):
        with zipfile.ZipFile(FT_ZIP, "w", zipfile.ZIP_STORED) as z:
            for p in big:
                z.write(p)
        say(f"  {FT_ZIP}  ({os.path.getsize(FT_ZIP) / 2**20:.0f} MB): the fine-tuned CIFAR-100 model and its features (too big for GitHub)")
    say("")
    say(f"UPLOAD to the team Drive folder ({DRIVE_FOLDER}):")
    say(f"  1. {os.path.basename(RESULTS_ZIP)}")
    if os.path.exists(FT_ZIP):
        say(f"  2. {os.path.basename(FT_ZIP)}")
    say("Do not open, plot or summarise the results first. Then tell Stavan.")


# ------------------------------------------------------------------ main
def main():
    say(""); say(f"Holdout runner started {datetime.datetime.now().isoformat(timespec='seconds')} on {platform.platform()}")
    check_repo()
    git_setup()
    ft = plan()
    flavor = install(ft == "run")
    get_bundle()
    dry_run(flavor)
    if not holdout_part(PART1, None, "STEP 7: HOLDOUT PART 1 - the single read of every setting available now"):
        stop("holdout part 1 crashed before finishing (see logs/holdout_run.log). Nothing was written, so after fixing a missing package "
             "or file it may be run again. For anything else, send the logs folder to Stavan.")
    step("STEP 8: push part 1 results")
    publish(ft, "Holdout part 1 results (pre-registered single read)")
    ft_error = None
    if ft == "run" or (ft == "have" and "('cifar100', 'finetuned')" not in str(settings_of(PART1))):
        try:
            if ft == "run":
                finetune()
            if not holdout_part(PART2, "cifar100:finetuned", "STEP 10: HOLDOUT PART 2 - the single read of cifar100:finetuned"):
                raise StepFailed("holdout part 2 crashed before finishing (see logs/holdout_run.log).")
        except StepFailed as e:
            ft_error = str(e); say(""); say("CIFAR-100 fine-tune / part 2 problem: " + ft_error)
            say("Part 1 results are safe (already pushed). Run this script again to retry; finished steps are skipped.")
    try:
        merge()
    except StepFailed as e:
        say(str(e))
    publish(ft, "Holdout final results (merged, Holm over all tests)" if not ft_error else "Holdout results (CIFAR-100 fine-tune incomplete)")
    make_zips(ft)
    say(""); say("ALL DONE." if not ft_error else "DONE, except the CIFAR-100 fine-tune (see above). Run this script again to retry it.")
    if ft_error:
        sys.exit(2)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        stop("interrupted with Ctrl+C. Run the script again to continue; finished steps are skipped.")

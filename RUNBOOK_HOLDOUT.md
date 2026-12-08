# Runbook: the single holdout test (ThinkingViT + depth exits), on Windows

This runbook is for the **one** team member who runs the final test. **One command does everything:** `run_holdout.bat`. It installs what is needed, downloads the data from the team Google Drive, checks the setup, runs the holdout read, fine-tunes CIFAR-100 (if the PC has an NVIDIA GPU), and commits and pushes the results to GitHub. At the end it tells you which zip files to upload to Drive.

| | |
|---|---|
| **What you are running** | The final, pre-registered test of the method (`scripts/lattice/holdout.py`). Every number so far comes from the *calibration* split. The *holdout* split has never been read, and **it is read only once.** |
| **Who runs it** | **One person only**, preferably the teammate whose Windows PC or laptop has the best **NVIDIA GPU**, so that the CIFAR-100 fine-tune is included. The script refuses to run if the repository already holds results from another machine. |
| **What you need** | Windows 10 or 11, internet, about 3 GB of free disk (about 9 GB with an NVIDIA GPU), [Git for Windows](https://git-scm.com/download/win), and write access to the GitHub repository (section 1.1). You don't need Python or admin rights. |
| **Time** | About 15–20 min to the first pushed results. If the fine-tune runs, add 1.5–4 h, unattended. |

---

## 0. Ground rules

1. **Only one person runs it, once.** The script asks you to type `RUN` once, at the start. It never runs a finished holdout part twice, and it stops if a teammate's results are already in the repository.
2. **Never change anything:** no thresholds, settings, seeds, code or data. The rules are in `outputs/results/lattice/PREREG_HOLDOUT.md`. The order of execution (holdout part 1, then the fine-tune, then part 2, then the merge) is fixed in `outputs/results/lattice/PREREG_ADDENDUM_EXECUTION.md`.
3. **Don't open, plot or summarise the results.** The script pushes them and zips them; Stavan analyses them.

---

## 1. Quick start

### 1.1 One-time preparation

1. **Stavan** adds your GitHub account as a collaborator (repository **Settings → Collaborators → Add people**). Accept the email invitation. Without this the script still runs, but it can't push. You would then upload the zips to Drive instead.
2. Install **Git for Windows** if you don't have it: https://git-scm.com/download/win (all default options).

### 1.2 Clone into a short folder without spaces

The **repository root** is the folder that contains `run_holdout.bat`, `README.md` and the `scripts` folder. Use `C:\green-vit`. In a Command Prompt:

```bat
git clone https://github.com/StavanRKhobare/Early-Exit-Transformer-.git C:\green-vit
```

(The GitHub "Download ZIP" also works for running the test, but then the script can't push the results. Prefer `git clone`.)

### 1.3 Run it

```bat
cd /d C:\green-vit
run_holdout.bat
```

You can also double-click `C:\green-vit\run_holdout.bat`. The script always works in its own folder.

**At the start (first 1–2 minutes), stay at the screen:**

| Prompt | What to do |
|---|---|
| `Your name for the commit` / `Your GitHub email` | Only asked if Git doesn't know you yet. Your GitHub no-reply email (GitHub → Settings → Emails) keeps your address private |
| A **browser window** asking you to sign in to GitHub | Sign in and authorise. This happens once and lets the script push later |
| `Type RUN (capital letters) to start everything` | Type `RUN` |

After that it runs **unattended**. Keep the laptop plugged in, and set Windows to never sleep while it runs (**Settings → System → Power → Sleep: Never**) if the fine-tune will run.

### 1.4 When it finishes

The window ends with **`ALL DONE.`** and a list of files to upload to the team Drive folder: https://drive.google.com/drive/folders/1kNMu7Wcisd7YDRJmBdbjfroHHh9hAGtI

| File (in `C:\green-vit\`) | Size | Upload to Drive? | Why |
|---|---|---|---|
| `holdout_results.zip` | under 1 MB | **Yes, always** | A backup of everything that was pushed, plus the raw local logs |
| `cifar100_finetune_artifacts.zip` | about 150 MB | **Yes, if it exists** (only when the fine-tune ran) | The fine-tuned CIFAR-100 model (`ft_cifar100.pt`, 87 MB) and its features (`feats2_cifar100_ft.npz`). They are too big for GitHub and are needed to reproduce or extend the results |

Then tell Stavan it's done.

---

## 2. What the script does, step by step

`run_holdout.bat` installs **uv** if it isn't installed (a Python manager, installed per user with no admin rights). It then creates a Python 3.12 environment in `C:\green-vit\.venv`, downloading Python if needed, and starts `scripts\holdout_runner.py`:

| Step | What happens | Where things go (inside the root) |
|---|---|---|
| 1 | Checks that the repository has the splits, energy tables, pre-registration and dry-run reference | `outputs\results\lattice\` |
| 2 | `git pull`. Stops if a teammate's results are already there. Checks that it can push (browser login) | |
| 3 | Fixes the plan: the CIFAR-100 fine-tune runs **if and only if** an NVIDIA GPU is found. Asks you to type `RUN` | |
| 4 | Installs PyTorch (CUDA build if there is a GPU, otherwise CPU) and `requirements_holdout.txt` | `.venv\` |
| 5 | Downloads `holdout_bundle.zip` (341 MB) from the team Drive with gdown, verifies it, and unpacks it | `outputs\downloads\` → `outputs\scratch\lattice\*.npz` |
| 6 | **Environment check:** a dry run on calibration data only, compared with the reference. It must PASS, or the script stops before any holdout read | `logs\dry_run.log`, `logs\dry_compare.log` |
| 7 | **Holdout part 1:** the single read of the 6 settings available now (about 5 min) | `outputs\results\lattice\holdout_part1\` |
| 8 | **Commits and pushes** part 1 to GitHub `main` | |
| 9 | *GPU only:* downloads the ThinkingViT checkpoint (Drive) and CIFAR-100, runs a timing test, then the fixed fine-tune, then extracts features | `data\`, `outputs\scratch\lattice\ft_cifar100.pt`, `feats2_cifar100_ft.npz` |
| 10 | *GPU only:* **holdout part 2**, the single read of `cifar100:finetuned` | `outputs\results\lattice\holdout_part2\` |
| 11 | Merges the parts and redoes the Holm correction over all tests, giving the **final results** | `outputs\results\lattice\holdout\` |
| 12 | **Commits and pushes** the final results and sanitised logs (no user names or home paths), then writes the zips for Drive | `outputs\results\lattice\holdout_logs\`, `holdout_results.zip`, `cifar100_finetune_artifacts.zip` |

If anything fails, the script stops with a message saying what to do. **Run `run_holdout.bat` again after fixing it: finished steps are skipped.** If the fine-tune fails, the part 1 results are already pushed and safe.

**Why the fine-tune comes after part 1.** This way the main results are back within about 20 minutes, even if the long fine-tune fails. It is equivalent to one combined run: every setting is seeded on its own, and the merge redoes the Holm correction over the union of tests. This was checked on calibration data, where the split and merged output was identical, cell for cell, to a single run.

---

## 3. Troubleshooting (Windows)

| Symptom | Fix |
|---|---|
| The window flashes and closes | Run it from a Command Prompt (`cd /d C:\green-vit` then `run_holdout.bat`) to read the message |
| `uv could not be installed` | Install uv from https://docs.astral.sh/uv/getting-started/installation/ and run again |
| `Push access FAILED` | Stavan must add you as a collaborator and you must accept the invitation. Then run again. Or answer `yes` to continue and upload the zips to Drive at the end |
| `could not download holdout_bundle.zip` / `ThinkingViT checkpoint` | Google Drive sometimes limits downloads. Open the Drive folder in a browser and download the file. Put it at `C:\green-vit\outputs\downloads\holdout_bundle.zip` or `C:\green-vit\data\weights\ThinkingViT_3_6_800epochs.pth.tar`, then run again |
| Dry-run check says **FAIL** | Stop. Send the `logs` folder to Stavan. The holdout was not read |
| `CUDA PyTorch cannot see the GPU` | Update the NVIDIA driver (version 528 or newer), restart, and run again |
| `CUDA out of memory` during the fine-tune | Close programs that use the GPU (games, browsers with hardware acceleration) and run again. Never change the batch size |
| The fine-tune sits at "cooldown" | The GPU stays above 75 °C even when idle. Improve the cooling (raise the laptop, use a cooling pad) and it continues by itself |
| The laptop slept during the fine-tune | Run again. The fine-tune restarts from the beginning, because a partial run is not valid. Part 1 is not repeated |
| `the repository already contains holdout results made on another machine` | A teammate already ran it. Do nothing more, and tell Stavan |
| SmartScreen warns about the .bat | Click "More info → Run anyway" (it is a plain text file you can read in Notepad) |
| Anything else | Send the whole `logs` folder to Stavan |

---

## Appendix A: the same steps as manual Windows commands (PowerShell)

These are for reference only, to see what the script does. The script runs them for you, with checks between steps.

```powershell
cd C:\green-vit
irm https://astral.sh/uv/install.ps1 | iex                     # install uv (then reopen PowerShell)
uv venv -p 3.12 .venv
# torch and torchvision MUST come from the same index in one command, or timm fails ("operator torchvision::nms does not exist")
uv pip install -p .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install -p .venv\Scripts\python.exe -r requirements_holdout.txt

New-Item -ItemType Directory -Force outputs\downloads, logs | Out-Null
.venv\Scripts\gdown.exe 1-oGWQsi7GQJo-j7R2jlmLYIFWUccimII -O outputs\downloads\holdout_bundle.zip
Get-FileHash outputs\downloads\holdout_bundle.zip -Algorithm SHA256
Expand-Archive outputs\downloads\holdout_bundle.zip -DestinationPath outputs -Force     # -> outputs\scratch\lattice\*.npz

$env:PYTHONUTF8 = "1"; $env:HOLDOUT_DEV = "cpu"
.venv\Scripts\python.exe scripts\lattice\holdout.py --dry 2>&1 | Tee-Object logs\dry_run.log
.venv\Scripts\python.exe scripts\lattice\compare_dry.py 2>&1 | Tee-Object logs\dry_compare.log     # must end with PASS

# holdout part 1 (only after PASS); part 2 and the merge follow the same pattern (see scripts\holdout_runner.py)
$env:HOLDOUT_OUTDIR = "holdout_part1"
.venv\Scripts\python.exe scripts\lattice\holdout.py 2>&1 | Tee-Object logs\holdout_run.log
```

---

## Appendix B: CIFAR-100 fine-tune on Google Colab (only if no team member has an NVIDIA GPU; do it BEFORE run_holdout.bat)

In a Colab notebook with a GPU runtime (Runtime → Change runtime type → T4 GPU):

```python
!git clone https://github.com/StavanRKhobare/Early-Exit-Transformer-.git green-vit
%cd green-vit
!pip -q install timm==1.0.31 gdown nvidia-ml-py
!bash scripts/lattice/download_data.sh cifar100
!mkdir -p data/weights && gdown 143VXu0TW5eykRoXy1xEI7RH-JcxVp5Uf -O data/weights/ThinkingViT_3_6_800epochs.pth.tar
!sha256sum data/weights/ThinkingViT_3_6_800epochs.pth.tar      # must be 5bebcd37...6e8f (Appendix C)
!python scripts/lattice/finetune.py cifar100 --epochs 10 --subset 10000 --time    # timing test, saves nothing
!python scripts/lattice/finetune.py cifar100 --epochs 10 --subset 10000           # the real fine-tune; keep the tab open
!python scripts/lattice/extract2.py cifar100 --ft --lens --evalonly
```

Download `outputs/scratch/lattice/feats2_cifar100_ft.npz`, `outputs/results/lattice/finetune_cifar100.log` and `outputs/results/lattice/finetune_cifar100.json`. Put them in the same folders under `C:\green-vit` **before** running `run_holdout.bat`: it then includes CIFAR-100 fine-tuned in part 1 and skips its own fine-tune. Upload `ft_cifar100.pt` (the model, 87 MB) to the team Drive.

On Linux or macOS the whole test also runs with `uv venv -p 3.12 .venv` and then `.venv/bin/python scripts/holdout_runner.py`.

---

## Appendix C: checksums (SHA-256)

```
8062137b4d1ae6c6129d9bbd717613daeca53dd976c8cc87bad3c43ccfb3c4cf  outputs\downloads\holdout_bundle.zip
5bebcd37217fff428c4a903f60a1d1412c03ef3fdf46a34ae80e4feaae8b6e8f  data\weights\ThinkingViT_3_6_800epochs.pth.tar
bac884540428f44b5ba5edb71e1867339ccfb6488c1576bedcfd89e8018b3f35  outputs\scratch\lattice\feats2_dtd_ft.npz
22cd476ac52bcbf45cd5f26de52486fd6944d3c25d9ef1bc65801a6976ffa503  outputs\scratch\lattice\feats2_flowers_ft.npz
49f13026b8d8e9b48c24017d86c3635dd178619239199187cb2d291c830ab81b  outputs\scratch\lattice\probs2_cifar100.npz
e9bc9c6ef8c2f9738019d2e71f3274ddae8b4815d8cdef3a1aab7b642788bf83  outputs\scratch\lattice\probs2_dtd.npz
2c7ad1d77b35737beb857feb9bb15d88c5eeb8ecc6fbccf64896978b7c63ecd8  outputs\scratch\lattice\probs2_flowers.npz
9df35142bf1403f77db6c0071e64026e6a5fb9969ad9163a2a819b60f0797c8d  outputs\scratch\lattice\probs2_woof.npz
```

The repository's copies of the splits, measured energy tables, pre-registration and dry-run reference are committed even though `outputs/` is otherwise git-ignored.

# Training on HiPerGator

This trains the DynUNet with the same recipe as the released models, on every labeled case:
- fp32, with no AMP and TF32 off
- 160³ patches, batch 2, AdamW
- GPU augmentation
- warmup + cosine LR schedule over a fixed time budget

The chain is: download → preprocess → train one model per seed in parallel → export the models and
an STL per case.

## 1. One-time setup (login node)

```bash
ssh <gatorlink>@hpg.rc.ufl.edu
mkdir -p /blue/<group>/$USER/arteryseg && cd /blue/<group>/$USER/arteryseg
git clone -b hipergator https://github.com/ishaan1234/BrainBrainTrainTrain.git
cd BrainBrainTrainTrain
nano hpc/hipergator/config.sh          # set GROUP (run `id -gn` if unsure); pick the GPU type
bash hpc/hipergator/setup.sh           # conda env in /blue, PyTorch CUDA 12.8, this package
```

## 2. Data (login node)

```bash
bash hpc/hipergator/get_data.sh "https://drive.google.com/drive/folders/<id-1>" "https://drive.google.com/drive/folders/<id-2>"
```

Pass one or more Drive folders. The first is saved in `$WORK/raw`, further ones in `$WORK/raw/_drive_<id>/`.
Labels are matched to CTs by geometry across all of them, so a label can live in a different folder
or link than its CT. NIfTI and NRRD are both read.

This downloads the folder to `$WORK/raw`, unzips any case zips, and writes `$WORK/cases.json`.

CT and label are told apart by their voxel values, not their names. Folders with no CT are listed as
skipped. Read that list before training.

## 3. Train: two losses side by side (submits everything)

```bash
bash hpc/hipergator/run_all.sh
squeue -u $USER
```

Two DynUNets train in parallel, one B200 each. They use the same seed and the same number of steps,
so they see identical patches, augmentations and starting weights. Only the loss differs:

| Model | Loss |
|---|---|
| `final_og_loss.pt` | batch soft Dice + BCE (the released model's recipe) |
| `final_harsha_loss.pt` | 0.5 CE + 0.25 Dice + 0.25 clDice + 0.5 Skeleton Recall (Gator loss study) |

The cases in `VAL_CASES` (6 by default) are held out of both and used to compare them.

| Job | Resources | What it does |
|---|---|---|
| `artery-prep` | CPU, about 10 to 20 min | resamples each case to 0.5 mm and writes `$WORK/cache` |
| `artery-train` | 1 GPU per loss | `TRAIN_STEPS` steps each (default 14,000); scores the held-out cases every hour in its log |
| `artery-export` | 1 GPU | runs after both; writes `$WORK/models/final_<loss>_loss.pt` and `$WORK/export/comparison.md` |

`comparison.md` shows, for each model, on the raw mask and after removing blobs under 10 mm³:
- Dice, precision, recall
- clDice
- thin-vessel recall
- broken pieces and stray fragments

`$WORK/export` also has one STL per model per held-out case, to look at in 3D Slicer.

**Restarts.** Training saves its full state every 10 minutes. If a job hits its time limit, it
requeues itself and continues where it stopped. A run with different cases, losses or settings starts
fresh instead of resuming.

**Speed.** On a B200 the og loss runs at about 0.9 s/step. The harsha loss is slower, because of
the soft skeletons and the tube built in the data loader. Check `sec_per_step` in each log.

## 4. Results: scores, curves, and where to send them

```bash
bash hpc/hipergator/results.sh
```

This prints `$WORK/export/comparison.md` and draws `$WORK/export/curves.png`:
- training loss
- held-out Dice over time, mean and per case
- learning rate
- speed
- gradient norm

Open the PNG and the per-model STLs in Open OnDemand's file browser, which can also download them.

**To GitHub:**

```bash
bash hpc/hipergator/publish_github.sh                   # both models as candidates + comparison + curves
bash hpc/hipergator/publish_github.sh --promote harsha  # ...and make that model the default
```

- Candidates go to `models/candidates/` and are never averaged into the default model.
- `comparisons/<date>/` gets the table (without case names) and the curves.
- Scans, labels and STLs are never pushed.
- `git push` asks for your GitHub username and, as the password, a personal access token.
- It needs your git identity set once on HiPerGator, using your own GitHub no-reply address from
  github.com/settings/emails:
  `git config --global user.name "Your Name"` and `git config --global user.email "<id>+<user>@users.noreply.github.com"`.
- Anyone can promote a candidate from their own clone: `bash scripts/promote_model.sh og` (or `harsha`).

**To Google Drive** (everything, STLs included): run `bash hpc/hipergator/upload_drive.sh`. It uses
`rclone`, which needs a one-time login; the steps are at the top of the script.

## 5. Use the new models

Segment a scan on HiPerGator:

```bash
source hpc/hipergator/config.sh
sbatch --account=$GROUP --qos=$QOS --partition=$GPU_PARTITION --gres=gpu:$GPU_GRES \
  hpc/hipergator/predict.sbatch /path/to/dicom_folder /path/to/output
```

To ship the new models in the repo, replace the old ones and push:

```bash
git rm models/*.part*
cp $WORK/models/*.part* models/
git add models && git commit -m "DynUNet trained on all cases" && git push
```

The `.part` files are under 50 MB each, so they push without Git LFS.

## Settings (`config.sh`)

| Variable | Default | Meaning |
|---|---|---|
| `GROUP`, `QOS` | `gaitor_club` | your allocation; `QOS=$GROUP-b` uses burst |
| `WORK` | `/blue/$GROUP/$USER/arteryseg` | everything lives here (not `/home`, which is small) |
| `GPU_PARTITION`, `GPU_GRES` | `hpg-b200`, `b200:1` | GPU type |
| `LOSSES` | `og harsha` | one parallel GPU job per loss |
| `TRAIN_STEPS` | 14000 | steps per model (override per run: `TRAIN_STEPS=20000 bash hpc/hipergator/run_all.sh`) |
| `VAL_CASES` | `pat035,093,161,case012,pat097,026` | held out of training, used for the comparison |
| `SEED` | 2026 | shared by all losses |
| `PATCH`, `BATCH` | 160, 2 | same as the released models |

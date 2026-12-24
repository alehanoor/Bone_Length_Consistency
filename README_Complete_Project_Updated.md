# Keeping Bone Lengths Consistent in 3D Hand Tracking from RGB Video: complete project README

Computer Vision, MS AI (MSAI-2K25), SEECS NUST. Supervisor: Dr. Jameel Nawaz.

This is the single README of everything that was done, in the order it was done: datasets, data preparation, MediaPipe and Option 1 (laptop), WiLoR and fine-tuning (Kaggle), scoring, graphs and videos. The code of every script is at the end (Appendix).

**Systems compared (five):** MediaPipe (baseline) · Option 1 (CV algorithm on MediaPipe's 21 joints) · WiLoR pretrained · **Option 2a** (WiLoR fine-tuned with a *moderate* kinematic penalty, method name `wilor_ft`) · **Option 2b** (WiLoR fine-tuned with a *strong* kinematic penalty, as the proposal asks, method name `wilor_ft_strong`).

## 0. Project folder

Everything is in one folder on the laptop: `C:\Users\<name>\Documents\Bone_Length_Consistency`

```
Bone_Length_Consistency\
  src\            all scripts (code in the Appendix)
  data\           prepared test and training folders (made in Step 2)
  models\         MediaPipe hand model (Step 3)
  results\
    preds\        mediapipe, option1, wilor, wilor_ft, wilor_ft_strong  (one .npy per video)
    tables\       *_per_sequence.csv, *_summary.csv
    graphs\       bone-over-time graphs and bar charts
    videos\       side-by-side comparison videos
  checkpoints\    finetuned.pt (moderate model), finetuned_strong.pt (strong model), both made on Kaggle
  wilor_kaggle.ipynb          Kaggle notebook, pretrained WiLoR + moderate fine-tuning (Option 2a)
  wilor_kaggle_strong_.ipynb  Kaggle notebook, strong fine-tuning (Option 2b)
```

Two environments are used: `bonehand` on the laptop (MediaPipe, Option 1, scoring, graphs, videos) and a Kaggle notebook (WiLoR, because its packages install reliably on Linux and Kaggle's GPU has more memory than the laptop's).

## 1. Datasets downloaded (laptop, about 60 GB)

All datasets are kept in `C:\datasets`.

| Dataset | What was downloaded | Folder |
|---|---|---|
| DexYCB | `20200820-subject-03.tar.gz` and `20200903-subject-04.tar.gz` (unzip with 7-Zip) | `C:\datasets\dexycb` |
| HO-3D v3 | the dataset (folders `train`, `evaluation`, file `evaluation.txt`) and the evaluation ground truth (`evaluation_xyz.json`) | `C:\datasets\HO3D_v3` and `C:\datasets\HO3D_v3_gt` |
| FreiHAND v2 | `FreiHAND_pub_v2.zip` (training) and `FreiHAND_pub_v2_eval.zip` (evaluation set with annotations) | `C:\datasets\FreiHAND_pub_v2` and `C:\datasets\FreiHAND_pub_v2_eval` |

Roles (from the proposal): FreiHAND = training Option 2 and still-image check · HO3D = training and testing on motion · DexYCB = testing on motion.

## 2. Data preparation (done once, in `bonehand`)

The same prepared folders are used by every method: MediaPipe, Option 1 and WiLoR all run on the same `data\...` test folders.

```
conda activate bonehand
cd %USERPROFILE%\Documents\Bone_Length_Consistency

:: test data (what all methods are scored on)
python src\02_prepare_dexycb.py --root C:\datasets\dexycb --split test --subjects 3 4 --cams 1
python src\02d_prepare_ho3d_eval.py --root C:\datasets\HO3D_v3 --gt C:\datasets\HO3D_v3_gt --max_frames 300
python src\02e_prepare_freihand_eval.py --root C:\datasets\FreiHAND_pub_v2_eval

:: training data (what WiLoR is fine-tuned on)
python src\02_prepare_dexycb.py --root C:\datasets\dexycb --split train --subjects 3 4 --cams 1
python src\02b_prepare_ho3d.py --root C:\datasets\HO3D_v3 --max_frames 600 --no_holdout
python src\02c_prepare_freihand.py --root C:\datasets\FreiHAND_pub_v2 --n 8000

:: small hand crops for training (4-frame clips, stride 3)
python src\09_make_crops.py --seqs data\dexycb_train data\ho3d_train --out C:\datasets\bone_prep --stride 3 --max_clips 2000
python src\09_make_crops.py --seqs data\freihand_train --out C:\datasets\bone_prep --max_clips 1500

:: pack the test data so Kaggle can read it
python src\13_pack_for_kaggle.py --out C:\datasets\bone_test
```

Result: `data\dexycb_test` (40 videos, subject-03 and subject-04), `data\ho3d_test` (13 evaluation videos, first 300 frames each), `data\freihand_test` (3,960 images), plus `C:\datasets\bone_prep` (training crops, with `index.json`) and `C:\datasets\bone_test` (packed test data).

Note: DexYCB's train sequences are used only for fine-tuning and its separate test sequences only for testing (official split); HO-3D training uses all train sequences because the official evaluation split is the test set.

## 3. MediaPipe and Option 1 (laptop, `bonehand`)

Environment and model (once):

```
conda create -n bonehand python=3.10 -y
conda activate bonehand
cd %USERPROFILE%\Documents\Bone_Length_Consistency
python -m pip install numpy==1.26.4 mediapipe opencv-python scipy matplotlib pandas tqdm tabulate pyyaml
python src\01_download_mediapipe_model.py
```

Run on the prepared test folders:

```
python src\03_run_mediapipe.py --data data\dexycb_test
python src\03_run_mediapipe.py --data data\ho3d_test
python src\04_run_option1.py
```

- `03_run_mediapipe.py` writes `results\preds\mediapipe\<video>.npy` (21 3D joints per frame, NaN where no hand was found).
- `04_run_option1.py` reads those and writes `results\preds\option1\<video>.npy`. Option 1 follows the proposal's order: (1) keep the median of each of the 20 bone lengths as one fixed length, (2) rebuild every frame from the wrist outward with those lengths, (3) smooth the motion (`--win 5`) and clamp every finger bend to 110 degrees (`--max_bend 110`). The algorithm is in `src\common.py` (functions `fix_bones`, `smooth`, `_clamp_bend`, `option1`).

For the FreiHAND still-image check, MediaPipe runs in image mode (no tracking between frames); Option 1 is not applicable to single images:

```
python src\03_run_mediapipe.py --data data\freihand_test --image_mode
```

## 4. WiLoR (Option 2) on Kaggle

**4.1 Accounts and files.** A Kaggle account with the phone verified (needed for GPU and internet), and the free MANO file `MANO_RIGHT.pkl` from https://mano.is.tue.mpg.de (not to be shared, licence).

**4.2 Three private Kaggle datasets**

| Name | Content |
|---|---|
| `bone-assets` | `MANO_RIGHT.pkl` and the whole `src` folder |
| `bone-test` | everything inside `C:\datasets\bone_test` |
| `bone-prep` | everything inside `C:\datasets\bone_prep` (including `index.json`) |

**4.3 Notebook.** Kaggle: Code, New Notebook, Import Notebook `wilor_kaggle.ipynb`; Accelerator GPU T4 x2 (or P100), Internet On, add the three datasets as inputs. Cells, run one at a time:

| Cell | What it does |
|---|---|
| 1 | finds the input files |
| 2 | installs WiLoR and its packages (chumpy needed the fix `pip install --no-build-isolation "setuptools<70" wheel`, then `pip install --no-build-isolation git+https://github.com/mattloper/chumpy`) |
| 3 | tries pretrained WiLoR on one video |
| 4 | runs pretrained WiLoR on all test sets (`results\preds\wilor`) |
| 5 | tiny training test |
| 6 | the real fine-tuning |
| 7 | runs the fine-tuned WiLoR on all test sets (`results\preds\wilor_ft`) |
| 8 | packs the results into a zip |

Kaggle notes: an interactive session stops after about 40 minutes without interaction and wipes the machine's disk, so keep interacting with the tab and download outputs promptly; "Save Version" can fail with a ConcurrencyViolation, in which case Download Notebook and Quick Save were used; large downloads from the panel can fail, so `finetuned.pt` was uploaded to a private Hugging Face repo and downloaded from there (delete the cell with the access token afterwards, and revoke the token).

**4.4 Fine-tuning setup (cell 6, `src\11_finetune_wilor.py`)**

| Setting | Value |
|---|---|
| Frozen | early layers of WiLoR |
| Trained | last 4 transformer blocks and final norm, pose / shape / camera decoders, refinement network (87.1 million parameters) |
| Data | FreiHAND and HO3D (and DexYCB train) crops; 4-frame clips, stride 3; 4,011 training and 211 validation clips; FreiHAND samples have no temporal terms |
| Optimisation | batch size 2, learning rate 1e-5, 3 epochs, about 6,000 steps |
| Loss | joint L1 (1.0) + bone-length change across frames (`--w_bone`) + joint jumps (`--w_acc`) + joint-limit violation (`--w_ang`); the two settings are in the table below |

The loss is in `src\losses.py` (`kinematic_loss`). Everything above is the same for both runs; only the penalty weights and the joint limits differ:

| | Option 2a, moderate (`wilor_ft`) | Option 2b, strong (`wilor_ft_strong`) |
|---|---|---|
| Bone-length change `--w_bone` | 1.0 | 50 |
| Joint jumps `--w_acc` | 0.5 | 2.0 |
| Joint-limit violation `--w_ang` | 0.1 | 5.0 |
| Joint limits (`max_deg`, `thumb_max` in `losses.py`) | 110 degrees fingers, 90 thumb | 85 degrees fingers, 63 thumb |
| Notebook | `wilor_kaggle.ipynb` | `wilor_kaggle_strong_.ipynb` |

What "strong" means here: in the first (moderate) run the bone-length term was only about 0.02, about 1% of the loss, and the joint-limit term stayed at 0.00 because hands never reach 110 degrees. The strong run raises the weights so that the bone-length term (50 x about 0.02 = about 1.1) is about half the size of the joint term at the start, and sets the joint limits to the 99th percentile of the bend angles measured in the training data (fingers: median 24, 99th percentile 85, maximum 124 degrees; thumb: median 19, 99th percentile 63, maximum 86). Weights and limits both changed between the two runs, so their separate effects were not measured.

**4.5 Bring the results back to the laptop**
- Unzip the results zip (`wilor_results_all.zip`) into `results\preds\`, so you have `results\preds\wilor` and `results\preds\wilor_ft`.
- Put `finetuned.pt` into `checkpoints\`.

**4.6 Option 2b: strong kinematic penalty (`wilor_kaggle_strong_.ipynb`)**

A second notebook that only trains and runs the strong model (pretrained WiLoR and Option 2a are not repeated). Setup is the same as 4.3 (same three Kaggle datasets, GPU on, Internet on). Cells, run one at a time:

| Cell | What it does |
|---|---|
| 1 | finds the input files |
| 2 and 3 | install WiLoR and the packages (the chumpy fix is cell 3) |
| 4a | measures the bend angles in the training data and sets the joint limits (99th percentile) |
| 4b | writes those limits into `losses.py` (85 degrees fingers, 63 thumb) |
| 4 | quick test (`--tiny`), must finish without error |
| 5 | the real fine-tuning: `python 11_finetune_wilor.py ... --epochs 3 --w_bone 50 --w_acc 2.0 --w_ang 5.0`, saves `ckpt_strong\finetuned.pt` |
| 6 | backs the model up as `finetuned_strong.pt` |
| 7 | runs the strong model on all test sets with `10_wilor_infer.py --name wilor_ft_strong` |
| 8 | zips only the new predictions (`wilor_strong_results.zip`: folders `wilor_ft_strong` and `wilor_ft_strong_medbeta`) |

Training facts from the log: bone-length term about 0.022 (steps 0 to 500), 0.009 (steps 2,000 to 4,000), 0.003 (after 4,000); joint-limit term about 0.02 early and 0.00 from about step 2,000; validation joint term 2.15 (epoch 0) and 2.14 (epoch 2). On a Kaggle T4, inference took about 31 minutes on HO3D and 19 minutes on FreiHAND.

Back on the laptop: unzip `wilor_strong_results.zip` into `results\preds\` (giving `results\preds\wilor_ft_strong` and `results\preds\wilor_ft_strong_medbeta`) and put `finetuned_strong.pt` into `checkpoints\`.

## 5. Scoring (laptop, `bonehand`)

All methods are scored on the same frames (frames where every method and the ground truth are valid). The per-video values are averaged over the videos.

The scoring script is `src\05_evaluate.py` (code in Appendix E). It needs **all methods together in one call**, because it scores every method on the same frames. `--tag` names the output files. Run from the project folder:

```
python src\05_evaluate.py --data data\dexycb_test --methods mediapipe option1 wilor wilor_ft wilor_ft_strong --tag all5_dexycb
python src\05_evaluate.py --data data\ho3d_test --methods mediapipe option1 wilor wilor_ft wilor_ft_strong --tag all5_ho3d
python src\05c_evaluate_stills.py --data data\freihand_test --methods mediapipe wilor wilor_ft wilor_ft_strong
```

Per video, on the shared frames, it computes bone variation (standard deviation of each bone length over time, averaged over the 20 bones), bone length error (against the ground-truth length), MPJPE and PA-MPJPE (wrist-relative, millimetres), jitter (acceleration error) and the share of frames in which the hand was found. Option 1 is not run on FreiHAND (it needs several frames).

Outputs in `results\tables\`: `all5_dexycb_per_sequence.csv`, `all5_ho3d_per_sequence.csv`, the matching `_summary` files and `freihand_stills.csv`. The FreiHAND check scores only the images found by every method (3,592 of 3,960). Columns: `bone_std_mm` (bone variation, main metric), `bone_len_err_mm`, `mpjpe_mm`, `pa_mpjpe_mm`, `accel_err_mm` (jitter), `detected_pct` (hand found).

## 6. Graphs and side-by-side videos

Pick a sequence folder name from `data\dexycb_test` or `data\ho3d_test`:

```
python src\06_make_plots.py --data data\dexycb_test --seq <sequence_name> --methods mediapipe option1 wilor wilor_ft wilor_ft_strong
python src\07_make_video.py --data data\dexycb_test --seq <sequence_name> --methods mediapipe option1 wilor wilor_ft wilor_ft_strong
```

Sequences used in the report: HO3D `AP14` (hardest for MediaPipe) and `AP13`; DexYCB `subject-03__20200820_142529__836212060125` (hard), `subject-03__20200820_135508__836212060125` (calm), `subject-03__20200820_142833__836212060125` and `subject-04__20200903_113012__836212060125`. Graphs go to `results\graphs`, videos to `results\videos`. The bar charts of bone variation, MPJPE and jitter per dataset were drawn from `all5_dexycb_per_sequence.csv` and `all5_ho3d_per_sequence.csv`.

## 7. Final results (mean over videos)

| Dataset | Method | Bone variation (mm) | Bone length error (mm) | MPJPE (mm) | PA-MPJPE (mm) | Jitter (mm) | Hand found (%) |
|---|---|---|---|---|---|---|---|
| DexYCB (40 videos) | MediaPipe | 4.42 | 5.29 | 42.02 | 17.41 | 16.32 | 81.9 |
| | Option 1 | 0.00 | 3.95 | 40.12 | 17.02 | 4.67 | 81.9 |
| | WiLoR | 0.17 | 0.74 | 9.99 | 5.11 | 5.61 | 98.2 |
| | Option 2a (moderate) | 0.11 | 0.68 | 10.22 | 4.94 | 5.43 | 98.2 |
| | Option 2b (strong) | 0.01 | 1.23 | 11.22 | 5.25 | 5.26 | 98.2 |
| HO3D (13 videos) | MediaPipe | 6.22 | 6.58 | 53.05 | 17.06 | 14.68 | 72.6 |
| | Option 1 | 0.00 | 4.47 | 50.91 | 16.50 | 3.07 | 72.6 |
| | WiLoR | 0.36 | 0.96 | 12.34 | 6.71 | 2.97 | 98.4 |
| | Option 2a (moderate) | 0.33 | 0.98 | 12.59 | 6.83 | 2.93 | 98.4 |
| | Option 2b (strong) | 0.32 | 1.01 | 12.67 | 6.85 | 2.89 | 98.4 |

FreiHAND (still images, 3,592 images found by every method; MPJPE / PA-MPJPE / bone length error in mm): MediaPipe 44.90 / 15.91 / 7.37, WiLoR 11.31 / 5.51 / 2.68, Option 2a 11.23 / 5.30 / 2.57, Option 2b 11.42 / 5.39 / 2.62. Option 1 has zero bone variation by construction, so it is not compared on that metric alone.

In short: the strong penalty (2b) makes DexYCB bones almost constant (0.013 mm) and gives the lowest jitter, but costs accuracy on DexYCB (MPJPE +1.2 mm and bone length error +0.5 mm against pretrained WiLoR); on HO3D it changes little. The moderate setting (2a) is the better balance. Both are far more accurate than MediaPipe and Option 1.

## 8. What to hand in

- The report (Word and PDF).
- `code_wilor\`: `09_make_crops.py`, `10_wilor_infer.py`, `11_finetune_wilor.py`, `losses.py`, `wilor_env.py`, `12_download_wilor_assets.py`, `13_pack_for_kaggle.py`, `02b_prepare_ho3d.py`, `02c_prepare_freihand.py`, `wilor_kaggle.ipynb`, `wilor_kaggle_strong_.ipynb`, `requirements_wilor.txt`, and `common.py`.
- `code_mediapipe_cv\`: `common.py`, `01_download_mediapipe_model.py`, `02_prepare_dexycb.py`, `02d_prepare_ho3d_eval.py`, `02e_prepare_freihand_eval.py`, `03_run_mediapipe.py`, `04_run_option1.py`, `05_evaluate.py`, `05c_evaluate_stills.py`, `06_make_plots.py`, `07_make_video.py`.
- `results\tables\`, the graphs used in the report and the videos in `results\videos\`.
- Not needed: the `data` folder, `results\preds`, `models`, `checkpoints\finetuned.pt` and `finetuned_strong.pt` (348 MB each; give a private link if the supervisor wants it).

---

# Appendix: code

## A. Shared code

### `src/common.py`
Joint order, bones, Option 1 (`smooth`, `_clamp_bend`, `fix_bones`, `option1`), metrics (`evaluate`), file helpers.

```python
"""Shared helpers. Joint order everywhere: 0 wrist, 1-4 thumb, 5-8 index, 9-12 middle, 13-16 ring, 17-20 little.
All skeletons are numpy arrays (T, 21, 3) in METRES. NaN = hand not found in that frame."""
from pathlib import Path
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
BONES = [(0 if c % 4 == 1 else c - 1, c) for c in range(1, 21)]      # (parent, child), wrist outwards
HO3D_TO_STD = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
BONE_NAMES = [f"{f}_{i}" for f in ("thumb", "index", "middle", "ring", "little") for i in range(1, 5)]


def ho3d_to_std(j):
    """HO-3D joint order + OpenGL axes -> standard order + normal camera axes."""
    return j[..., HO3D_TO_STD, :] * np.array([1.0, -1.0, -1.0])


def bone_lengths(x):
    return np.stack([np.linalg.norm(x[:, c] - x[:, p], axis=-1) for p, c in BONES], 1)


# ------------------------------------------------------------------ Option 1
def smooth(x, win=5):
    """Centred moving average that skips missing frames (offline)."""
    out, h = np.full_like(x, np.nan), win // 2
    for t in range(len(x)):
        if np.isnan(x[t]).any():
            continue
        w = x[max(0, t - h): t + h + 1]
        out[t] = w[~np.isnan(w).any((1, 2))].mean(0)
    return out


def _clamp_bend(parent_dir, child_dir, max_deg):
    cos = np.clip(parent_dir @ child_dir, -1, 1)
    if np.arccos(cos) <= np.radians(max_deg):
        return child_dir
    side = child_dir - cos * parent_dir
    n = np.linalg.norm(side)
    if n < 1e-8:
        return parent_dir
    a = np.radians(max_deg)
    return np.cos(a) * parent_dir + np.sin(a) * side / n


def fix_bones(x, lengths=None, max_bend=None):
    """Keep each bone's direction, force its length, rebuild from wrist to fingertips."""
    if lengths is None:
        lengths = np.nanmedian(bone_lengths(x), 0)
    out = x.copy()
    for t in range(len(x)):
        if np.isnan(x[t]).any():
            continue
        dirs = {}
        for i, (p, c) in enumerate(BONES):
            d = x[t, c] - x[t, p]
            d = d / (np.linalg.norm(d) + 1e-9)
            if max_bend is not None and p in dirs:
                d = _clamp_bend(dirs[p], d, max_bend)
            dirs[c] = d
            out[t, c] = out[t, p] + lengths[i] * d
    return out


def _smooth_dirs(d, win):
    """Moving average of unit vectors over time (then back to length 1). d: (T,3)."""
    out, h = np.full_like(d, np.nan), win // 2
    for t in range(len(d)):
        if np.isnan(d[t]).any():
            continue
        w = d[max(0, t - h): t + h + 1]
        w = w[~np.isnan(w).any(1)]
        m = w.mean(0)
        n = np.linalg.norm(m)
        out[t] = m / n if n > 1e-8 else d[t]
    return out


def option1(x, win=5, max_bend=110, order="proposal"):
    """Option 1, in the order of the proposal:
       1. measure the 20 bone lengths over the video, keep ONE value per bone (median)
       2. every frame: keep each bone's direction, set it to that length, wrist -> fingertips
       3. smooth the motion between frames and keep joint angles inside natural limits
          (smoothing is done on the wrist position and on the bone DIRECTIONS, so the lengths stay exactly fixed)
       order='smooth_first' = the older variant (smooth joints, then fix lengths) for the ablation table."""
    lengths = np.nanmedian(bone_lengths(x), 0)
    if order == "smooth_first":
        y = smooth(x, win) if win and win > 1 else x
        return fix_bones(y, lengths, max_bend)
    y = fix_bones(x, lengths, None)                                              # steps 1 + 2
    if not (win and win > 1) and not max_bend:
        return y
    T = len(y)
    wrist = smooth(y[:, :1], win) if win and win > 1 else y[:, :1].copy()
    dirs = np.stack([(y[:, c] - y[:, p]) / (np.linalg.norm(y[:, c] - y[:, p], axis=-1, keepdims=True) + 1e-9)
                     for p, c in BONES], 1)                                      # (T,20,3)
    if win and win > 1:
        dirs = np.stack([_smooth_dirs(dirs[:, i], win) for i in range(20)], 1)   # step 3: smooth
    out = y.copy()
    out[:, 0] = wrist[:, 0]
    for t in range(T):
        if np.isnan(out[t, 0]).any() or np.isnan(dirs[t]).any():
            out[t] = np.nan
            continue
        used = {}
        for i, (p, c) in enumerate(BONES):
            d = dirs[t, i]
            if max_bend and p in used:
                d = _clamp_bend(used[p], d, max_bend)                            # step 3: angle limits
            used[c] = d
            out[t, c] = out[t, p] + lengths[i] * d
    return out


# ------------------------------------------------------------------ metrics (mm)
def _root(x):
    return x - x[:, :1]


def _pa(p, g):
    mp, mg = p.mean(0), g.mean(0)
    a, b = p - mp, g - mg
    u, s, vt = np.linalg.svd(a.T @ b)
    d = np.array([1, 1, np.sign(np.linalg.det(u @ vt))])
    r = (u * d) @ vt
    return (s * d).sum() / (a ** 2).sum() * a @ r + mg


def evaluate(pred, gt):
    """One video, one hand. Both (T,21,3) metres, same frames."""
    assert len(pred) == len(gt)
    ok = ~np.isnan(pred).any((1, 2)) & ~np.isnan(gt).any((1, 2))
    p, g = _root(pred), _root(gt)
    res = {
        "bone_std_mm": 1000 * np.nanmean(np.nanstd(bone_lengths(pred), 0)),
        "bone_len_err_mm": 1000 * np.nanmean(np.abs(bone_lengths(pred) - bone_lengths(gt))[ok]) if ok.any() else np.nan,
        "mpjpe_mm": 1000 * np.linalg.norm(p[ok] - g[ok], axis=-1)[:, 1:].mean() if ok.any() else np.nan,
        "pa_mpjpe_mm": 1000 * np.mean([np.linalg.norm(_pa(a, b) - b, axis=-1).mean() for a, b in zip(p[ok], g[ok])]) if ok.any() else np.nan,
    }
    ap = np.diff(p, 2, axis=0)
    ag = np.diff(g, 2, axis=0)
    res["accel_err_mm"] = 1000 * np.nanmean(np.linalg.norm(ap - ag, axis=-1)) if len(p) > 2 and ok.any() else np.nan
    return res


# ------------------------------------------------------------------ folders
def seq_dirs(folder):
    """Every sub-folder that contains gt.npy."""
    return sorted(p for p in Path(folder).iterdir() if (p / "gt.npy").exists())


def read_frames_txt(seq_dir):
    """Image paths of a sequence. Relative paths (packed folders) are resolved against the sequence folder."""
    seq_dir = Path(seq_dir)
    out = []
    for l in open(seq_dir / "frames.txt"):
        l = l.strip()
        if l:
            out.append(l if Path(l).is_absolute() else str(seq_dir / l))
    return out


def save_seq(seq_dir, frames, gt3d, gt2d, side):
    seq_dir = Path(seq_dir)
    seq_dir.mkdir(parents=True, exist_ok=True)
    (seq_dir / "frames.txt").write_text("\n".join(frames))
    np.save(seq_dir / "gt.npy", np.asarray(gt3d, np.float32))
    np.save(seq_dir / "gt2d.npy", np.asarray(gt2d, np.float32))
    (seq_dir / "side.txt").write_text(side)
```

## B. Data preparation

### `src/02_prepare_dexycb.py`
DexYCB test and train folders.

```python
"""Turn the DexYCB download into small 'sequence folders' (frames.txt, gt.npy, gt2d.npy, side.txt).
Test  = official s0 test:  subjects 3-10, every 5th sequence (index 4,9,...).
Train = official s0 train: all subjects, the other sequences.
Example:  python 02_prepare_dexycb.py --root D:\\dex-ycb --split test --subjects 2 3 --cams 1
"""
import argparse, os
from pathlib import Path
import numpy as np, yaml
from common import PROJECT, save_seq

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True, help="folder that contains 20200709-subject-01 ... calibration")
ap.add_argument("--split", choices=["test", "train"], required=True)
ap.add_argument("--subjects", type=int, nargs="*", help="subject NUMBERS you downloaded, e.g. 3 4 (default: every subject folder found)")
ap.add_argument("--cams", type=int, default=1, help="how many camera views per sequence")
ap.add_argument("--max_seqs", type=int, default=None, help="max sequences per subject (quick tests)")
ap.add_argument("--out", default=None)
a = ap.parse_args()

import re
root = Path(a.root)
found = {}                                                     # subject number -> folder (looks 2 levels deep, in case of nested unzip)
for d in [root] + [p for p in root.iterdir() if p.is_dir()]:
    for p in [d] + [q for q in d.iterdir() if q.is_dir()]:
        m = re.search(r"subject-(\d\d)$", p.name)
        if m and any(c.is_dir() for c in p.iterdir()):
            found[int(m.group(1))] = p
print("subject folders found:", {k: str(v) for k, v in sorted(found.items())})
if not found:
    raise SystemExit(f"No folder named like '20200820-subject-03' inside {root}. Run  dir \"{root}\"  and send me the result.")
want = a.subjects if a.subjects else sorted(found)
missing = [n for n in want if n not in found]
if missing:
    raise SystemExit(f"Subject(s) {missing} are not in {root}. You have: {sorted(found)}. Use --subjects {' '.join(map(str, sorted(found)))}")
out = Path(a.out) if a.out else PROJECT / "data" / f"dexycb_{a.split}"
n_saved = 0
for si in want:
    sdir = found[si]
    seqs = sorted(p for p in sdir.iterdir() if p.is_dir())
    pick = [s for i, s in enumerate(seqs) if (i % 5 == 4) == (a.split == "test")]
    for seq in pick[: a.max_seqs]:
        side = yaml.safe_load(open(seq / "meta.yml"))["mano_sides"][0]
        cams = sorted(p for p in seq.iterdir() if p.is_dir())[: a.cams]
        for cam in cams:
            labels = sorted(cam.glob("labels_*.npz"))
            frames, g3, g2 = [], [], []
            for lf in labels:
                z = np.load(lf)
                j3, j2 = z["joint_3d"][0].astype(np.float32), z["joint_2d"][0].astype(np.float32)
                bad = np.all(j3 == -1) or np.all(j3 == 0) or np.all(j2 == -1)
                if bad:
                    j3[:], j2[:] = np.nan, np.nan
                frames.append(str(cam / lf.name.replace("labels_", "color_").replace(".npz", ".jpg")))
                g3.append(j3); g2.append(j2)
            save_seq(out / f"subject-{si:02d}__{seq.name}__{cam.name}", frames, g3, g2, side)
            n_saved += 1
print(f"saved {n_saved} sequences to {out}")
```

### `src/02d_prepare_ho3d_eval.py`
HO3D evaluation videos.

```python
"""HO-3D OFFICIAL evaluation split (test).  Needs 2 things:
   --root : the HO-3D v3 folder (contains  evaluation/  and  evaluation.txt)
   --gt   : the folder you download from the 'GT download link (HO-3D v3)' on the HO-3D GitHub page.
            It must contain  evaluation_xyz.json
Example: python 02d_prepare_ho3d_eval.py --root D:\\HO3D_v3 --gt D:\\HO3D_v3_gt --max_frames 300"""
import argparse, json
from collections import defaultdict
from pathlib import Path
import numpy as np
from common import PROJECT, ho3d_to_std, bone_lengths, save_seq

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True); ap.add_argument("--gt", required=True)
ap.add_argument("--max_frames", type=int, default=None, help="first N frames of each sequence")
a = ap.parse_args()
root, gtdir = Path(a.root), Path(a.gt)
names = [l.strip() for l in open(root / "evaluation.txt") if l.strip()]            # lines like  AP10/0000
xyz = np.array(json.load(open(gtdir / "evaluation_xyz.json")), np.float32)
print("frames listed:", len(names), "| ground-truth entries:", xyz.shape)
assert xyz.shape == (len(names), 21, 3), "ground truth and evaluation.txt do not match - send me this message"

seqs = defaultdict(list)
for n, line in enumerate(names):
    s, i = line.split("/")
    seqs[s].append((i, n))
for s, items in sorted(seqs.items()):
    items = sorted(items)[: a.max_frames]
    frames, g3 = [], []
    for i, n in items:
        ext = ".png" if (root / "evaluation" / s / "rgb" / (i + ".png")).exists() else ".jpg"
        frames.append(str(root / "evaluation" / s / "rgb" / (i + ext)))
        g3.append(ho3d_to_std(xyz[n]))
    g3 = np.array(g3, np.float32)
    save_seq(PROJECT / "data" / "ho3d_test" / s, frames, g3, np.full((len(g3), 21, 2), np.nan), "right")
    print(s, len(frames), "frames")

# sanity check: a real hand has finger bones of roughly 1.5 to 7 cm and sits in FRONT of the camera (z > 0)
chk = np.array([np.load(PROJECT / "data" / "ho3d_test" / s / "gt.npy")[0] for s in seqs])
bl = np.median(bone_lengths(chk)) * 1000
print(f"sanity: median bone {bl:.0f} mm (expect about 25-45), hand depth z > 0: {bool((chk[:, :, 2] > 0).all())}")
assert 10 < bl < 80 and (chk[:, :, 2] > 0).all(), "numbers look wrong (units or axes) - send me this output"
```

### `src/02e_prepare_freihand_eval.py`
FreiHAND evaluation images.

```python
"""FreiHAND evaluation set (3,960 single images) -> test folder for the STILL-IMAGE check.
Needs FreiHAND_pub_v2_eval.zip (724 MB, 'evaluation set with annotations') unzipped; it must contain
evaluation/rgb/, evaluation_xyz.json and evaluation_K.json.
Example: python 02e_prepare_freihand_eval.py --root C:\\datasets\\FreiHAND_pub_v2_eval"""
import argparse, json
from pathlib import Path
import numpy as np
from common import PROJECT, bone_lengths, save_seq

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--n", type=int, default=None, help="use only the first N images (quick test)")
a = ap.parse_args()
root = Path(a.root)
xyz = np.array(json.load(open(root / "evaluation_xyz.json")), np.float32)
K = np.array(json.load(open(root / "evaluation_K.json")), np.float32)
n = len(xyz) if a.n is None else min(a.n, len(xyz))
print("annotations:", xyz.shape, "(expected 3960 x 21 x 3)")
frames = [str(root / "evaluation" / "rgb" / f"{i:08d}.jpg") for i in range(n)]
assert Path(frames[0]).exists(), f"cannot find {frames[0]}"
uvw = np.einsum("nij,nkj->nki", K[:n], xyz[:n])
d = PROJECT / "data" / "freihand_test" / "all"
save_seq(d, frames, xyz[:n], uvw[..., :2] / uvw[..., 2:3], "right")
(d / "single.flag").write_text("single images, no time")
bl = np.median(bone_lengths(xyz[:n])) * 1000
print(f"saved {n} images to {d} | sanity: median bone {bl:.0f} mm (expect about 25-45)")
assert 10 < bl < 80, "numbers look wrong - send me this output"
```

### `src/02b_prepare_ho3d.py`
HO3D training folders.

```python
"""HO-3D v3 'train' folder -> sequence folders. The public 'evaluation' split only gives the wrist, so we
split the TRAIN sequences instead: names ending in 14 (ABF14, GPMF14, ...) = test, the rest = train.
NOTE: the official WiLoR may have seen HO-3D train images, so tell your supervisor / write this in the report.
Example: python 02b_prepare_ho3d.py --root D:\\HO3D_v3 --max_frames 300
"""
import argparse, pickle
from pathlib import Path
import numpy as np
from common import PROJECT, ho3d_to_std, save_seq

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--max_frames", type=int, default=None, help="use only the first N frames of each sequence")
ap.add_argument("--test_suffix", default="14")
ap.add_argument("--no_holdout", action="store_true", help="use ALL train sequences for training (when the official evaluation split is the test set)")
a = ap.parse_args()
root = Path(a.root) / "train"
for seq in sorted(p for p in root.iterdir() if p.is_dir()):
    split = "test" if (seq.name.endswith(a.test_suffix) and not a.no_holdout) else "train"
    ids = sorted(p.stem for p in (seq / "rgb").iterdir())[: a.max_frames]
    frames, g3, g2 = [], [], []
    for i in ids:
        ext = ".png" if (seq / "rgb" / (i + ".png")).exists() else ".jpg"
        m = pickle.load(open(seq / "meta" / (i + ".pkl"), "rb"), encoding="latin1")
        j = m.get("handJoints3D")
        frames.append(str(seq / "rgb" / (i + ext)))
        if j is None or np.shape(j) != (21, 3) or not np.all(np.isfinite(j)):
            g3.append(np.full((21, 3), np.nan, np.float32)); g2.append(np.full((21, 2), np.nan, np.float32)); continue
        j = ho3d_to_std(np.asarray(j, np.float32))
        uvw = (np.asarray(m["camMat"]) @ j.T).T
        g3.append(j); g2.append(uvw[:, :2] / uvw[:, 2:3])
    save_seq(PROJECT / "data" / f"ho3d_{split}" / seq.name, frames, g3, g2, "right")
    print(split, seq.name, len(frames))
```

### `src/02c_prepare_freihand.py`
FreiHAND training folders.

```python
"""FreiHAND (training/ folder, single images) -> one folder used for TRAINING only.
Example: python 02c_prepare_freihand.py --root D:\\FreiHAND_pub_v2 --n 8000"""
import argparse, json
from pathlib import Path
import numpy as np
from common import PROJECT, save_seq

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--n", type=int, default=8000)
a = ap.parse_args()
root = Path(a.root)
xyz = np.array(json.load(open(root / "training_xyz.json")), np.float32)
K = np.array(json.load(open(root / "training_K.json")), np.float32)
n = min(a.n, 32560)                       # first 32560 = one version of each unique sample
rng = np.random.default_rng(0)
ids = np.sort(rng.choice(32560, n, replace=False))
frames = [str(root / "training" / "rgb" / f"{i:08d}.jpg") for i in ids]
g3 = xyz[ids]
uvw = np.einsum("nij,nkj->nki", K[ids], g3)
g2 = uvw[..., :2] / uvw[..., 2:3]
d = PROJECT / "data" / "freihand_train" / "all"
save_seq(d, frames, g3, g2, "right")
(d / "single.flag").write_text("single images, no time")
print("saved", n, "images to", d)
```

### `src/09_make_crops.py`
Hand crops and 4-frame clips for fine-tuning.

```python
"""Make the SMALL training set for WiLoR (run on your laptop, then upload to Kaggle).
Reads sequence folders (from 02*_prepare_*.py), cuts 256x256 hand crops exactly like WiLoR does (box x2, aspect 3:4),
mirrors left hands, and saves clips of consecutive frames.
  python 09_make_crops.py --seqs ../data/dexycb_train ../data/ho3d_train --out D:\\bone_prep --stride 3 --max_clips 3000
  python 09_make_crops.py --seqs ../data/freihand_train --out D:\\bone_prep --max_clips 2000        (single images)"""
import argparse, json, random
from pathlib import Path
import cv2, numpy as np
from tqdm import tqdm
from common import seq_dirs, read_frames_txt

ap = argparse.ArgumentParser()
ap.add_argument("--seqs", nargs="+", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--clip_len", type=int, default=4); ap.add_argument("--stride", type=int, default=3)
ap.add_argument("--max_clips", type=int, default=3000, help="per source folder")
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
random.seed(0)


def crop(img, kp2d, left):
    x0, y0 = kp2d.min(0); x1, y1 = kp2d.max(0)
    cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, 2.0 * (x1 - x0), 2.0 * (y1 - y0)
    w, h = max(w, 8), max(h, 8)
    if h / w < 256 / 192:                                   # same rule as WiLoR's expand_to_aspect_ratio
        h = max(w * 256 / 192, h)
    else:
        w = max(h * 192 / 256, w)
    size = max(w, h)
    s = 256 / size
    M = np.array([[s, 0, -s * (cx - size / 2)], [0, s, -s * (cy - size / 2)]], np.float32)
    patch = cv2.warpAffine(img, M, (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return patch[:, ::-1] if left else patch


index = json.load(open(out / "index.json")) if (out / "index.json").exists() else []
for src in a.seqs:
    name, clips = Path(src).name, []
    for d in seq_dirs(src):
        frames, g3, g2 = read_frames_txt(d), np.load(d / "gt.npy"), np.load(d / "gt2d.npy")
        left = (d / "side.txt").read_text().strip() == "left"
        ok = ~np.isnan(g3).any((1, 2)) & ~np.isnan(g2).any((1, 2))
        if (d / "single.flag").exists():                    # single images: random groups, no time
            ids = np.where(ok)[0]; np.random.default_rng(0).shuffle(ids)
            for k in range(0, len(ids) - a.clip_len, a.clip_len):
                clips.append((d, list(ids[k:k + a.clip_len]), False, left))
        else:                                               # video: consecutive (strided) frames
            ids = list(range(0, len(frames), a.stride))
            for k in range(0, len(ids) - a.clip_len + 1, a.clip_len):
                c = ids[k:k + a.clip_len]
                if all(ok[i] for i in c):
                    clips.append((d, c, True, left))
    random.shuffle(clips)
    for n, (d, c, temporal, left) in enumerate(tqdm(clips[: a.max_clips], desc=name)):
        g3, g2, frames = np.load(d / "gt.npy"), np.load(d / "gt2d.npy"), None
        frames = (d / "frames.txt").read_text().split("\n")
        cd = out / name / f"{d.name}_{n:05d}"; cd.mkdir(parents=True, exist_ok=True)
        J = []
        for k, i in enumerate(c):
            cv2.imwrite(str(cd / f"{k}.jpg"), crop(cv2.imread(frames[i]), g2[i], left), [cv2.IMWRITE_JPEG_QUALITY, 95])
            j = g3[i] - g3[i][0]
            if left:
                j = j * np.array([-1, 1, 1], np.float32)
            J.append(j)
        np.save(cd / "joints.npy", np.array(J, np.float32))
        index.append({"dir": str(cd.relative_to(out)).replace("\\", "/"), "temporal": temporal})
json.dump(index, open(out / "index.json", "w"))
print("total clips in index.json:", len(index))
```

### `src/13_pack_for_kaggle.py`
Packs test data for Kaggle.

```python
"""Pack the TEST sets into one small, portable folder to upload to Kaggle (frames are copied, paths made relative).
Run on your laptop after the 02 / 02d / 02e prepare scripts:
  python 13_pack_for_kaggle.py --out C:\\datasets\\bone_test
Then upload the folder  bone_test  to Kaggle as a private dataset named  bone-test."""
import argparse, shutil
from pathlib import Path
from tqdm import tqdm
from common import PROJECT, seq_dirs, read_frames_txt

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--sets", nargs="+", default=["dexycb_test", "ho3d_test", "freihand_test"])
a = ap.parse_args()
out, total = Path(a.out), 0
for name in a.sets:
    src = PROJECT / "data" / name
    if not src.exists():
        print("skipping (not prepared):", name); continue
    for d in tqdm(seq_dirs(src), desc=name):
        o = out / name / d.name
        (o / "frames").mkdir(parents=True, exist_ok=True)
        rel = []
        for k, f in enumerate(read_frames_txt(d)):
            dst = o / "frames" / f"{k:06d}{Path(f).suffix}"
            if not dst.exists():
                shutil.copy2(f, dst)
            total += dst.stat().st_size
            rel.append(f"frames/{dst.name}")
        (o / "frames.txt").write_text("\n".join(rel))
        for extra in ["gt.npy", "gt2d.npy", "side.txt", "single.flag"]:
            if (d / extra).exists():
                shutil.copy2(d / extra, o / extra)
print(f"done: {out}  ({total / 1e6:.0f} MB of images)")
```

## C. MediaPipe and Option 1

### `src/01_download_mediapipe_model.py`
Downloads the MediaPipe hand model.

```python
import urllib.request
from pathlib import Path
out = Path(__file__).resolve().parents[1] / "models"
out.mkdir(exist_ok=True)
url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
dest = out / "hand_landmarker.task"
urllib.request.urlretrieve(url, dest)
print("Saved", dest, dest.stat().st_size // 1024, "KB")
```

### `src/03_run_mediapipe.py`
Runs MediaPipe.

```python
"""Run MediaPipe on every sequence folder (or on one video of your own).
  python 03_run_mediapipe.py --data ../data/dexycb_test                 -> results/preds/mediapipe/<seq>.npy
  python 03_run_mediapipe.py --video myhand.mp4 --out myhand_mp.npy     -> one video"""
import argparse
from pathlib import Path
import cv2, numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision
from tqdm import tqdm
from common import PROJECT, seq_dirs, read_frames_txt

ap = argparse.ArgumentParser()
ap.add_argument("--data"); ap.add_argument("--video"); ap.add_argument("--out")
ap.add_argument("--model", default=str(PROJECT / "models" / "hand_landmarker.task"))
ap.add_argument("--name", default="mediapipe")
ap.add_argument("--fps", type=float, default=30)
ap.add_argument("--max_seqs", type=int, default=None)
ap.add_argument("--image_mode", action="store_true", help="unrelated still images (FreiHAND): no tracking between frames")
a = ap.parse_args()


def frames_from_video(path):
    cap = cv2.VideoCapture(path)
    assert cap.isOpened(), f"cannot open {path}"
    while True:
        ok, f = cap.read()
        if not ok:
            return
        yield f


def track(frame_iter, fps, stills=False):
    opts = vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=a.model),
                                        running_mode=vision.RunningMode.IMAGE if stills else vision.RunningMode.VIDEO, num_hands=1)
    res = []
    with vision.HandLandmarker.create_from_options(opts) as lm:
        for i, bgr in enumerate(frame_iter):
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            r = lm.detect(img) if stills else lm.detect_for_video(img, int(1000 * i / fps))
            res.append([[p.x, p.y, p.z] for p in r.hand_world_landmarks[0]] if r.hand_world_landmarks
                       else np.full((21, 3), np.nan))
    return np.array(res, np.float32)


if a.video:
    out = np.save(a.out or "mediapipe_out.npy", track(frames_from_video(a.video), a.fps))
    print("saved", a.out)
else:
    dest = PROJECT / "results" / "preds" / a.name
    dest.mkdir(parents=True, exist_ok=True)
    for d in tqdm(seq_dirs(a.data)[: a.max_seqs]):
        if (dest / f"{d.name}.npy").exists():
            continue
        np.save(dest / f"{d.name}.npy", track((cv2.imread(f) for f in read_frames_txt(d)), a.fps, a.image_mode or (d / "single.flag").exists()))
    print("saved to", dest)
```

### `src/04_run_option1.py`
Applies Option 1 to the MediaPipe results.

```python
"""Option 1: fixed bone lengths + angle limits + smoothing, applied to the MediaPipe results.
  python 04_run_option1.py                      -> results/preds/option1
  python 04_run_option1.py --win 1 --name option1_nosmooth     (ablation: no smoothing)
  python 04_run_option1.py --max_bend 0 --name option1_noangle (ablation: no angle limit)"""
import argparse
import numpy as np
from common import PROJECT, option1
ap = argparse.ArgumentParser()
ap.add_argument("--src", default="mediapipe"); ap.add_argument("--name", default="option1")
ap.add_argument("--win", type=int, default=5); ap.add_argument("--max_bend", type=float, default=110)
ap.add_argument("--order", default="proposal", choices=["proposal", "smooth_first"])
a = ap.parse_args()
src, dst = PROJECT / "results" / "preds" / a.src, PROJECT / "results" / "preds" / a.name
dst.mkdir(parents=True, exist_ok=True)
for f in sorted(src.glob("*.npy")):
    np.save(dst / f.name, option1(np.load(f), a.win, a.max_bend or None, a.order))
print("saved to", dst)
```

## D. WiLoR (Option 2)

### `src/12_download_wilor_assets.py`
Gets WiLoR model files.

```python
"""Download WiLoR's model files into the WiLoR folder.   python 12_download_wilor_assets.py C:\\path\\to\\WiLoR"""
import sys, urllib.request
from pathlib import Path
d = Path(sys.argv[1]) / "pretrained_models"; d.mkdir(exist_ok=True)
base = "https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/"
for f in ["detector.pt", "wilor_final.ckpt"]:
    print("downloading", f, "(big, be patient)"); urllib.request.urlretrieve(base + f, d / f)
print("done. Now put MANO_RIGHT.pkl in", Path(sys.argv[1]) / "mano_data")
```

### `src/wilor_env.py`
Environment helpers for WiLoR.

```python
"""Import this FIRST in every WiLoR script. Fixes the known version problems and loads the model."""
import os, sys, inspect, types
import numpy as np
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")     # new PyTorch refuses old checkpoints otherwise
if sys.platform.startswith("linux"):
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")              # headless servers (Kaggle)
for _n, _t in dict(bool=bool, int=int, float=float, complex=complex, object=object, unicode=str, str=str).items():
    if not hasattr(np, _n):
        setattr(np, _n, _t)                                        # old 'chumpy' needs these numpy names
if not hasattr(inspect, "getargspec"):
    inspect.getargspec = inspect.getfullargspec


def load_model(wilor_dir, finetuned=None, device="cuda"):
    """Load WiLoR (no renderer). Run with the WiLoR repo folder as wilor_dir."""
    wilor_dir = os.path.abspath(wilor_dir)
    os.chdir(wilor_dir)
    sys.path.insert(0, wilor_dir)
    import torch
    from wilor.configs import get_config
    from wilor.models import WiLoR
    cfg = get_config("./pretrained_models/model_config.yaml", update_cachedir=True)
    cfg.defrost()
    cfg.MODEL.BBOX_SHAPE = [192, 256]
    if "PRETRAINED_WEIGHTS" in cfg.MODEL.BACKBONE:
        cfg.MODEL.BACKBONE.pop("PRETRAINED_WEIGHTS")
    if "DATA_DIR" in cfg.MANO:
        cfg.MANO.DATA_DIR = cfg.MANO.MODEL_PATH = "./mano_data/"
        cfg.MANO.MEAN_PARAMS = "./mano_data/mano_mean_params.npz"
    cfg.freeze()
    model = WiLoR.load_from_checkpoint("./pretrained_models/wilor_final.ckpt", strict=False, cfg=cfg, init_renderer=False)
    if finetuned:
        sd = torch.load(finetuned, map_location="cpu", weights_only=False)["trainable"]
        print("loading fine-tuned weights:", model.load_state_dict(sd, strict=False).unexpected_keys[:3], "(empty list = good)")
    return model.to(device).eval(), cfg
```

### `src/10_wilor_infer.py`
Runs pretrained or fine-tuned WiLoR.

```python
"""Run WiLoR on every sequence folder. Produces three result sets per run:
  <name>          = WiLoR joints as predicted
  <name>_medbeta  = same, but ONE hand shape (median betas) for the whole video  (no training needed)
Examples (run inside the 'wilor' conda environment):
  python 10_wilor_infer.py --wilor_dir C:\\path\\WiLoR --data ../data/dexycb_test --name wilor
  python 10_wilor_infer.py --wilor_dir C:\\path\\WiLoR --data ../data/dexycb_test --name wilor_ft --finetuned ..\\checkpoints\\finetuned.pt"""
import argparse, os
from pathlib import Path
a_dir = Path(__file__).resolve().parent
import wilor_env                                   # noqa  (must be first)
import cv2, numpy as np, torch
from tqdm import tqdm
from common import PROJECT, seq_dirs, read_frames_txt

ap = argparse.ArgumentParser()
ap.add_argument("--wilor_dir", required=True); ap.add_argument("--data", required=True)
ap.add_argument("--name", default="wilor"); ap.add_argument("--finetuned", default=None)
ap.add_argument("--max_seqs", type=int, default=None)
a = ap.parse_args()
data, finetuned = os.path.abspath(a.data), (os.path.abspath(a.finetuned) if a.finetuned else None)
dest = PROJECT / "results" / "preds"
(dest / a.name).mkdir(parents=True, exist_ok=True); (dest / (a.name + "_medbeta")).mkdir(parents=True, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
model, cfg = wilor_env.load_model(a.wilor_dir, finetuned, device)
from ultralytics import YOLO
from wilor.datasets.vitdet_dataset import ViTDetDataset
detector = YOLO("./pretrained_models/detector.pt").to(device)


@torch.no_grad()
def run_sequence(frames):
    J, GO, HP, B, R = [], [], [], [], []
    for f in frames:
        img = cv2.imread(f)
        det = detector(img, conf=0.3, verbose=False)[0]
        if len(det.boxes) == 0:
            J.append(None); continue
        k = int(det.boxes.conf.argmax())                              # one hand: most confident box
        box = det.boxes.xyxy[k].cpu().numpy()[None]
        right = det.boxes.cls[k].cpu().numpy()[None]
        item = ViTDetDataset(cfg, img, box, right, rescale_factor=2.0)[0]
        batch = {"img": torch.as_tensor(item["img"]).float()[None].to(device)}
        out = model(batch)
        sign = 2 * float(right[0]) - 1                                 # left hands were mirrored: mirror back
        j = out["pred_keypoints_3d"][0, :21].cpu().numpy().copy(); j[:, 0] *= sign
        J.append(j)
        p = out["pred_mano_params"]
        GO.append(p["global_orient"][0].cpu()); HP.append(p["hand_pose"][0].cpu()); B.append(p["betas"][0].cpu()); R.append(sign)
    ok = [j is not None for j in J]
    full = np.full((len(frames), 21, 3), np.nan, np.float32)
    for t, j in enumerate(J):
        if j is not None:
            full[t] = j
    med = np.full_like(full, np.nan)
    if B:
        b_med = torch.stack(B).median(0).values[None].expand(len(B), -1).to(device)
        o = model.mano(global_orient=torch.stack(GO).to(device), hand_pose=torch.stack(HP).to(device), betas=b_med, pose2rot=False)
        jm = o.joints[:, :21].cpu().numpy().copy(); jm[:, :, 0] *= np.array(R)[:, None]
        med[np.where(ok)[0]] = jm
    return full, med


for d in tqdm(seq_dirs(data)[: a.max_seqs]):
    if (dest / a.name / f"{d.name}.npy").exists():
        continue
    full, med = run_sequence(read_frames_txt(d))
    np.save(dest / a.name / f"{d.name}.npy", full)
    if not (d / "single.flag").exists():                                  # one-hand-shape trick only makes sense for videos
        np.save(dest / (a.name + "_medbeta") / f"{d.name}.npy", med)
print("saved to", dest / a.name, "and", dest / (a.name + "_medbeta"))
```

### `src/losses.py`
The values `max_deg=110.0, thumb_max=90.0` are the defaults used for Option 2a. For Option 2b, cell 4b of `wilor_kaggle_strong_.ipynb` rewrites them to 85 and 63 before training.

Kinematic fine-tuning loss.

```python
"""The 'kinematic' penalties from the proposal (all in millimetres). Tensors: (B, T, 21, 3), root = wrist."""
import torch

BONES = [(0 if c % 4 == 1 else c - 1, c) for c in range(1, 21)]
_P = [b[0] for b in BONES]; _C = [b[1] for b in BONES]


def bone_len(j):
    return (j[..., _C, :] - j[..., _P, :]).norm(dim=-1)                  # (B,T,20)


def angle_excess(j, max_deg=110.0, thumb_max=90.0):
    """Degrees by which the bend between neighbouring bones of a finger goes past its limit (bend size only)."""
    b = (j[..., _C, :] - j[..., _P, :]).reshape(*j.shape[:-2], 5, 4, 3)
    u, v = b[..., :-1, :], b[..., 1:, :]
    cos = (u * v).sum(-1) / (u.norm(dim=-1) * v.norm(dim=-1) + 1e-8)
    ang = torch.rad2deg(torch.acos(cos.clamp(-1 + 1e-6, 1 - 1e-6)))     # (B,T,5,3)
    lim = torch.full((5, 1), max_deg, device=j.device); lim[0] = thumb_max
    return torch.relu(ang - lim).mean()


def kinematic_loss(pred, gt, temporal, w_bone=1.0, w_acc=0.5, w_ang=0.1):
    """pred, gt: (B,T,21,3) root-relative mm.  temporal: (B,) 1.0 for real video clips, 0.0 for FreiHAND groups."""
    n = temporal.sum().clamp(min=1.0)
    l_joint = (pred - gt).abs().mean()
    L = bone_len(pred)
    l_bone = ((L - L.mean(1, keepdim=True)).abs().mean((1, 2)) * temporal).sum() / n          # same bone, same length over time
    if pred.shape[1] >= 3:
        ap = pred[:, 2:] - 2 * pred[:, 1:-1] + pred[:, :-2]
        ag = gt[:, 2:] - 2 * gt[:, 1:-1] + gt[:, :-2]
        l_acc = ((ap - ag).abs().mean((1, 2, 3)) * temporal).sum() / n                       # joints must not jump
    else:
        l_acc = pred.sum() * 0
    l_ang = angle_excess(pred)                                                                # joints must not bend too far
    total = l_joint + w_bone * l_bone + w_acc * l_acc + w_ang * l_ang
    return total, dict(joint=l_joint.item(), bone=l_bone.item(), acc=l_acc.item(), ang=l_ang.item())
```

### `src/11_finetune_wilor.py`
Fine-tuning script.

```python
"""Fine-tune the LAST layers of WiLoR with the kinematic loss.  Meant for Kaggle (also works on a laptop with --batch 1 --tiny).
Frozen: patch embedding + first (32 - K) transformer blocks.   Trained: last K blocks, last norm, token heads, refinement net.
  python 11_finetune_wilor.py --wilor_dir /kaggle/working/WiLoR --prep /kaggle/input/bone-prep --out /kaggle/working/ckpt"""
import argparse, json, os, time
from pathlib import Path
import wilor_env                                   # noqa  (must be first)
import cv2, numpy as np, torch
from torch.utils.data import DataLoader, Dataset
from losses import kinematic_loss

ap = argparse.ArgumentParser()
ap.add_argument("--wilor_dir", required=True); ap.add_argument("--prep", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--last_blocks", type=int, default=4); ap.add_argument("--batch", type=int, default=2, help="clips per step")
ap.add_argument("--lr", type=float, default=1e-5); ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--w_bone", type=float, default=1.0); ap.add_argument("--w_acc", type=float, default=0.5); ap.add_argument("--w_ang", type=float, default=0.1)
ap.add_argument("--hours", type=float, default=11.0, help="stop and save after this many hours (Kaggle limit is 12)")
ap.add_argument("--save_every", type=int, default=200); ap.add_argument("--resume", default=None)
ap.add_argument("--tiny", action="store_true", help="only 40 clips: a quick test that everything runs")
a = ap.parse_args()
prep, out = Path(a.prep).resolve(), Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
t_start, dev = time.time(), "cuda"
model, cfg = wilor_env.load_model(a.wilor_dir, None, dev)
MEAN, STD = 255 * np.array(cfg.MODEL.IMAGE_MEAN, np.float32), 255 * np.array(cfg.MODEL.IMAGE_STD, np.float32)


class Clips(Dataset):
    def __init__(self, items): self.items = items
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        it = self.items[i]; d = prep / it["dir"]
        J = np.load(d / "joints.npy") * 1000.0                                   # metres -> mm
        imgs = [(cv2.imread(str(d / f"{k}.jpg"))[:, :, ::-1].astype(np.float32) - MEAN) / STD for k in range(len(J))]
        return torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2), torch.from_numpy(J), float(it["temporal"])


items = json.load(open(prep / "index.json"))
rng = np.random.default_rng(0); rng.shuffle(items)
if a.tiny: items = items[:40]
nval = max(2, len(items) // 20)
val_dl = DataLoader(Clips(items[:nval]), batch_size=a.batch, num_workers=2)
train_dl = DataLoader(Clips(items[nval:]), batch_size=a.batch, shuffle=True, num_workers=2, drop_last=True)
print(f"{len(items) - nval} training clips, {nval} validation clips")

for p in model.parameters():
    p.requires_grad = False
bb = model.backbone
train_mods = list(bb.blocks[-a.last_blocks:]) + [bb.last_norm, bb.decpose, bb.decshape, bb.deccam, model.refine_net]
for m in train_mods:
    for p in m.parameters():
        p.requires_grad = True
params = [p for p in model.parameters() if p.requires_grad]
print(f"training {sum(p.numel() for p in params) / 1e6:.1f}M parameters")
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
step = 0
if a.resume and os.path.exists(a.resume):
    ck = torch.load(a.resume, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["trainable"], strict=False); opt.load_state_dict(ck["opt"]); step = ck["step"]
    print("resumed from step", step)
model.eval()                                                                         # no dropout/batch-norm updates


def trainable_state():
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v.cpu() for k, v in model.state_dict().items() if k in names}


def save(name):
    torch.save({"trainable": trainable_state(), "opt": opt.state_dict(), "step": step}, out / name)


def forward(imgs, J, temporal):
    B, T = imgs.shape[:2]
    o = model({"img": imgs.reshape(B * T, *imgs.shape[2:]).to(dev)})
    pred = o["pred_keypoints_3d"][:, :21].reshape(B, T, 21, 3) * 1000.0
    pred = pred - pred[:, :, :1]
    return kinematic_loss(pred, J.to(dev), temporal.float().to(dev), a.w_bone, a.w_acc, a.w_ang)


done = False
for ep in range(a.epochs):
    for imgs, J, temporal in train_dl:
        loss, parts = forward(imgs, J, temporal)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); step += 1
        if step % 20 == 0:
            print(f"ep {ep} step {step} loss {loss.item():.2f} " + " ".join(f"{k} {v:.2f}" for k, v in parts.items()), flush=True)
        if step % a.save_every == 0:
            save("last.pt")
        if time.time() - t_start > a.hours * 3600:
            done = True; break
    with torch.no_grad():
        v = [forward(i, j, t)[1] for i, j, t in val_dl]
    print(f"== epoch {ep} validation:", {k: round(float(np.mean([x[k] for x in v])), 2) for k in v[0]}, flush=True)
    save("last.pt")
    if done: break
torch.save({"trainable": trainable_state()}, out / "finetuned.pt")
print("saved", out / "finetuned.pt")
```

## E. Scoring, graphs and videos

### `src/05_evaluate.py`
Scores all methods on the same frames.

```python
"""Compare methods on the same frames and write the results table.
  python 05_evaluate.py --data ../data/dexycb_test --methods mediapipe option1 wilor wilor_medbeta wilor_ft"""
import argparse, warnings
import numpy as np, pandas as pd
from common import PROJECT, seq_dirs, evaluate
warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--methods", nargs="+", default=["mediapipe", "option1"])
ap.add_argument("--tag", default=None)
a = ap.parse_args()
P = PROJECT / "results" / "preds"
rows = []
for d in seq_dirs(a.data):
    gt = np.load(d / "gt.npy")
    preds = {m: np.load(P / m / f"{d.name}.npy") for m in a.methods if (P / m / f"{d.name}.npy").exists()}
    if len(preds) < len(a.methods):
        continue                                                     # skip sequences not run by every method
    valid = ~np.isnan(gt).any((1, 2))
    for p in preds.values():
        valid &= ~np.isnan(p).any((1, 2))                            # SAME frames for every method
    if valid.sum() < 10:
        continue
    for m, p in preds.items():
        r = evaluate(np.where(valid[:, None, None], p, np.nan), np.where(valid[:, None, None], gt, np.nan))
        r.update(method=m, seq=d.name, detected_pct=100 * (~np.isnan(p).any((1, 2)) & ~np.isnan(gt).any((1, 2))).sum() / max(1, (~np.isnan(gt).any((1, 2))).sum()))
        rows.append(r)
df = pd.DataFrame(rows)
cols = ["bone_std_mm", "bone_len_err_mm", "mpjpe_mm", "pa_mpjpe_mm", "accel_err_mm", "detected_pct"]
table = df.groupby("method")[cols].mean().reindex(a.methods).round(2)
print(f"\n{df.seq.nunique()} sequences, same frames for every method:\n")
print(table.to_string())
tag = a.tag or a.data.rstrip("/\\").split("/")[-1].split("\\")[-1]
df.to_csv(PROJECT / "results" / "tables" / f"{tag}_per_sequence.csv", index=False)
table.to_csv(PROJECT / "results" / "tables" / f"{tag}_summary.csv")
(PROJECT / "results" / "tables" / f"{tag}_summary.md").write_text(table.to_markdown())
print("\nSaved in results/tables/")
```

### `src/05c_evaluate_stills.py`
FreiHAND still-image scoring.

```python
"""FreiHAND still-image check: joint error and bone-length error per image (no time, so no jitter).
  python 05c_evaluate_stills.py --data ..\\data\\freihand_test --methods mediapipe wilor wilor_ft"""
import argparse, warnings
import numpy as np, pandas as pd
from common import PROJECT, seq_dirs, bone_lengths, _root, _pa
warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--methods", nargs="+", required=True)
a = ap.parse_args()
P = PROJECT / "results" / "preds"
d = seq_dirs(a.data)[0]
gt = np.load(d / "gt.npy")
preds = {m: np.load(P / m / f"{d.name}.npy") for m in a.methods}
valid = ~np.isnan(gt).any((1, 2))
for p in preds.values():
    valid &= ~np.isnan(p).any((1, 2))                                   # SAME images for every method
rows = {}
for m, p in preds.items():
    raw_found = 100 * (~np.isnan(p).any((1, 2)) & ~np.isnan(gt).any((1, 2))).sum() / (~np.isnan(gt).any((1, 2))).sum()
    pr, g = _root(p[valid]), _root(gt[valid])
    rows[m] = {
        "mpjpe_mm": 1000 * np.linalg.norm(pr - g, axis=-1)[:, 1:].mean(),
        "pa_mpjpe_mm": 1000 * np.mean([np.linalg.norm(_pa(x, y) - y, axis=-1).mean() for x, y in zip(pr, g)]),
        "bone_len_err_mm": 1000 * np.abs(bone_lengths(p[valid]) - bone_lengths(gt[valid])).mean(),
        "detected_pct": raw_found,
    }
t = pd.DataFrame(rows).T.round(2)
print(f"\nStill-image check on {valid.sum()} FreiHAND images that every method found:\n")
print(t.to_string())
t.to_csv(PROJECT / "results" / "tables" / "freihand_stills.csv")
```

### `src/06_make_plots.py`
Graphs.

```python
"""Graphs for the report.
  python 06_make_plots.py --data ../data/dexycb_test --seq <sequence folder name> --methods mediapipe option1 wilor"""
import argparse
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from common import PROJECT, bone_lengths, BONE_NAMES
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--seq", required=True)
ap.add_argument("--methods", nargs="+", default=["mediapipe", "option1"]); ap.add_argument("--bone", type=int, default=5)
a = ap.parse_args()
P, G = PROJECT / "results" / "preds", PROJECT / "results" / "graphs"
gt = np.load(f"{a.data}/{a.seq}/gt.npy")
plt.figure(figsize=(9, 4))
plt.plot(1000 * bone_lengths(gt)[:, a.bone], "k--", label="ground truth")
for m in a.methods:
    plt.plot(1000 * bone_lengths(np.load(P / m / f"{a.seq}.npy"))[:, a.bone], label=m)
plt.xlabel("frame"); plt.ylabel("bone length (mm)"); plt.title(f"Bone '{BONE_NAMES[a.bone]}' over time"); plt.legend(); plt.tight_layout()
plt.savefig(G / f"bone_over_time_{a.seq}.png", dpi=200); plt.close()
tag = a.data.rstrip("/\\").replace("\\", "/").split("/")[-1]
try:
    t = pd.read_csv(PROJECT / "results" / "tables" / f"{tag}_summary.csv", index_col=0)
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
    for k, c in zip(["bone_std_mm", "mpjpe_mm", "accel_err_mm"], ax):
        t[k].plot.bar(ax=c, color="#4c72b0"); c.set_title(k); c.set_xlabel("")
    plt.tight_layout(); plt.savefig(G / f"bars_{tag}.png", dpi=200)
except FileNotFoundError:
    print("run 05_evaluate.py first for the bar chart")
print("saved graphs in results/graphs")
```

### `src/07_make_video.py`
Side-by-side videos.

```python
"""Side-by-side video: RGB frame | method 1 | method 2 ... with the chosen bone's length written on each skeleton.
  python 07_make_video.py --data ../data/dexycb_test --seq <name> --methods mediapipe option1 wilor"""
import argparse
import cv2, numpy as np
from common import PROJECT, BONES, bone_lengths, read_frames_txt
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--seq", required=True)
ap.add_argument("--methods", nargs="+", default=["mediapipe", "option1"]); ap.add_argument("--bone", type=int, default=5)
a = ap.parse_args()
P = PROJECT / "results" / "preds"
d = f"{a.data}/{a.seq}"
gt = np.load(f"{d}/gt.npy"); frames = read_frames_txt(d)
preds = [np.load(P / m / f"{a.seq}.npy") for m in a.methods]
S, COLS = 360, [(255, 120, 0), (0, 160, 0), (0, 0, 220), (160, 0, 160), (0, 150, 150)]
def panel(x, title, color, ref):
    img = np.full((S, S, 3), 255, np.uint8)
    cv2.putText(img, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    if not np.isnan(x).any():
        r = x - x[0]
        pts = (S / 2 + r[:, :2] * (S * 0.8 / 0.22)).astype(int)
        pts[:, 1] += 40
        for p, c in BONES:
            cv2.line(img, tuple(pts[p]), tuple(pts[c]), color, 3)
        for q in pts:
            cv2.circle(img, tuple(q), 4, (0, 0, 0), -1)
        bl = np.linalg.norm(x[BONES[a.bone][1]] - x[BONES[a.bone][0]]) * 1000
        cv2.putText(img, f"bone {bl:5.1f} mm (true {ref:5.1f})", (8, S - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
    return img
true_len = 1000 * bone_lengths(gt)[:, a.bone]
vw = cv2.VideoWriter(str(PROJECT / "results" / "videos" / f"{a.seq}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (S * (len(preds) + 2), S))
for t, f in enumerate(frames):
    rgb = cv2.resize(cv2.imread(f), (S, S))
    row = [rgb, panel(gt[t], "ground truth", (0, 0, 0), true_len[t])] + [panel(p[t], m, COLS[i % 5], true_len[t]) for i, (m, p) in enumerate(zip(a.methods, preds))]
    vw.write(np.hstack(row))
vw.release()
print("saved results/videos/" + a.seq + ".mp4")
```

---

## 9. Option 1: analytic kinematic algorithm (Aleha's part, updated)

Option 1 is an analytic kinematic algorithm on MediaPipe's **image** landmarks: wrist depth, lifting into camera space, adaptive low-pass + constant-velocity Kalman filter, then analytic bone-length fitting with fixed T-pose template lengths. It runs frame by frame (live). The algorithm is in `src/hand3d/`. The earlier median-based Option 1 is kept as an ablation row (`option1`).

Run from `src` (any environment with mediapipe, numpy, pandas, opencv, matplotlib, tqdm), after unzipping `datasets/bone_test.zip` so that `datasets/bone_test/dexycb_test` and `datasets/bone_test/ho3d_test` exist:

```
python 14_run_mediapipe_image.py --data ..\datasets\bone_test\dexycb_test
python 14_run_mediapipe_image.py --data ..\datasets\bone_test\ho3d_test
python 15_run_option1_kinematic.py --data ..\datasets\bone_test\dexycb_test
python 15_run_option1_kinematic.py --data ..\datasets\bone_test\ho3d_test
cd ..
python src\05_evaluate.py --data data\dexycb_test --methods mediapipe option1_kin option1_kin_webcam wilor wilor_ft wilor_ft_strong --tag final_dexycb
python src\05_evaluate.py --data data\ho3d_test --methods mediapipe option1_kin option1_kin_webcam wilor wilor_ft wilor_ft_strong --tag final_ho3d
python src\05_evaluate.py --data data\dexycb_test --methods mediapipe option1 mediapipe_cam option1_kin option1_kin_k2 option1_kin_hand option1_kin_webcam wilor --tag ablation_dexycb
python src\05_evaluate.py --data data\ho3d_test --methods mediapipe option1 mediapipe_cam option1_kin option1_kin_k2 option1_kin_hand option1_kin_webcam wilor --tag ablation_ho3d
cd src
python 16_make_option1_figures.py
```

Result sets (`results/preds/`): `option1_kin` (main), `option1_kin_webcam` (no depth sensor: wrist distance from hand size in pixels), and ablations `mediapipe_cam` (lifting only), `option1_kin_k2` (Kalman setting 2), `option1_kin_hand` (measured hand size + angle limits). The test sets have no depth maps, so the true wrist depth stands in for a depth-camera reading. Camera intrinsics are saved in `results/calibration/`. Graphs: `results/graphs/option1_kinematic/`; videos: `results/videos/option1_kinematic/`.

| Dataset | Method | Bone variation | Bone length error | MPJPE | PA-MPJPE | Jitter | Hand found (%) |
|---|---|---|---|---|---|---|---|
| DexYCB | Option 1: kinematic algorithm | 0.00 | 4.23 | 36.85 | 14.86 | 5.83 | 81.9 |
| DexYCB | Option 1, webcam only | 0.00 | 4.23 | 41.15 | 15.76 | 5.99 | 81.9 |
| HO3D | Option 1: kinematic algorithm | 0.00 | 4.65 | 35.24 | 13.87 | 4.36 | 72.6 |
| HO3D | Option 1, webcam only | 0.00 | 4.65 | 38.84 | 14.49 | 5.02 | 72.6 |

### Live demo of Option 1

Runs on a laptop CPU at about 25 frames per second. Left: MediaPipe lifted to 3D; right: Option 1 with constant bones; bottom: the index-finger bone length over time for both.

```
cd src
python 17_live_demo_option1.py                       # laptop webcam, wrist depth from hand size
python 17_live_demo_option1.py --video ..\results\videos\option1_kinematic\demo_input_135508.mp4   # backup: a DexYCB test clip
```

Keys: `q` quit, `r` reset, `m` mirror. `--ref-mm` sets your own wrist-to-middle-knuckle length (default 85 mm). A recorded run is in `results/videos/option1_kinematic/demo_output_135508.mp4`.

The updated report is `Report_Updated.pdf` (built from `report_build/report.html` with `report_build/make_figures.py` and `report_build/build_pdf.py`).

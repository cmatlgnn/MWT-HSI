# -*- coding: utf-8 -*-
"""Export the complete configuration and the split masks (Table S11).

Runs no denoising and no classification. Writes:
  config/config.json    : every experimental setting (noise, preprocessing, splits,
                          SVM, MWT-HSI, destriping, seeds)
  config/versions.json  : Python and library versions
  config/datasets.json  : file names, MD5 checksums, shapes, class and label counts
  config/noise_snr.csv  : input SNR of every (scene, scenario, realization)
  splits/<scene>_splits.npz and .mat : the five block and five random splits

Usage (in mwt_hsi_v10_main.ipynb, after its cells have run):
    >>> %run -i experiments/export_config_and_splits.py
    ...
    Done: config/ and splits/ written.
"""
import os
import sys
import json
import hashlib
import platform
import importlib
import numpy as np
import pandas as pd
from scipy.io import savemat
from sklearn.model_selection import train_test_split

CONFIG_DIR, SPLIT_DIR = "config", "splits"
os.makedirs(CONFIG_DIR, exist_ok=True)
os.makedirs(SPLIT_DIR, exist_ok=True)

loaded = phase1_load_datasets(list(DATASETS))      # all five scenes
assert len(loaded) == len(DATASETS), f"Only {list(loaded)} loaded: check the Dataset/ folder"


def _jsonable(o):
    """Make numpy types JSON-serializable."""
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


# ---------------------------------------------------------------------------
# config.json — global settings of the main notebook, under their own names
# ---------------------------------------------------------------------------
CONFIG_KEYS = [
    # noise and seeds
    "NOISE_SCENARIOS", "N_NOISE_REPS", "RANDOM_SEED", "DS_INDEX", "SC_INDEX",
    # splits and classifier
    "SPATIAL_BLOCK_SIZE", "SPATIAL_TRAIN_FRAC", "SPATIAL_BUFFER", "N_SPLIT_REPEATS",
    "RAND_TEST_SIZE", "SVM_C", "SVM_GAMMA",
    # MWT-HSI
    "WAVELET_FAMILY", "WAVELET_LEVEL", "LL_RANK_SPATIAL_FRAC", "LL_RANK_SPECTRAL_MULT",
    "LL_RANK_CAP", "LL_SPATIAL_CAP_FRAC", "LL_NOISE_SHRINK_FACTOR", "LL_MIN_NOISE_FACTOR",
    "RANK_MIN_DETAIL", "RANK_MAX_DETAIL", "ALPHA_ADAPT", "SIGMA_REF_DETAIL", "HOOI_ITERS",
    "IMPULSE_MEDIAN_SIZE", "IMPULSE_DEV_THRESHOLD", "IMPULSE_FRACTION_THRESHOLD",
    # destriping
    "USE_DESTRIPE_DEFAULT", "DESTRIPE_WAVELET", "DESTRIPE_LEVEL", "DESTRIPE_SIGMA",
    "DESTRIPE_GATE_WINDOW", "DESTRIPE_GATE_ABS", "DESTRIPE_GATE_RATIO", "DESTRIPE_DIRECTION",
    # data
    "DATASETS", "BM_FORCE_BANDWISE", "SENSITIVITY_GRID",
]
config = {k: globals()[k] for k in CONFIG_KEYS if k in globals()}
missing = [k for k in CONFIG_KEYS if k not in globals()]
config["NOISE_IMPLEMENTATION"] = {          # details fixed in apply_noise_scenario
    "order": "gaussian -> impulse -> stripe -> clip to [0, 1]",
    "gaussian": "additive i.i.d. N(0, sigma^2) on every voxel",
    "impulse": "salt-and-pepper on a fraction `impulse` of all H*W*B voxels, "
               "drawn without replacement; half set to 0, half set to 1",
    "stripe": "20% of bands drawn without replacement; in each chosen band, every "
              "column receives a constant offset drawn from N(0, 0.15^2) (vertical stripes)",
    "rng": "numpy.random.default_rng([RANDOM_SEED, DS_INDEX[scene], SC_INDEX[scenario], rep])",
}
config["PREPROCESSING"] = {
    "orientation": "cube axes permuted so that the first two match the GT map",
    "normalization": "cube-level min-max to [0, 1] (single global min and max per scene)",
    "labels": "0 = unlabelled, excluded from training and testing",
}
config["SPLIT_IMPLEMENTATION"] = {
    "spatial": "25x25 block grid; round(10% of labelled blocks) drawn as training blocks; a block "
               "is added for any class absent from training; training blocks dilated by "
               "SPATIAL_BUFFER px (scipy binary_dilation, 3x3 cross); labelled pixels outside the "
               "dilated region form the test set; rng = default_rng(RANDOM_SEED + 1000 + r)",
    "random": "stratified train_test_split of labelled pixels, test_size = RAND_TEST_SIZE, "
              "random_state = RANDOM_SEED + r",
    "classifier": "StandardScaler fitted on training pixels only; SVC(kernel='rbf', C=SVM_C, gamma=SVM_GAMMA)",
}
with open(os.path.join(CONFIG_DIR, "config.json"), "w", encoding="utf-8") as f:
    json.dump(config, f, indent=2, default=_jsonable, ensure_ascii=False)
print("config.json written; keys not found:", missing or "none")

# ---------------------------------------------------------------------------
# versions.json — software versions
# ---------------------------------------------------------------------------
vers = {"python": sys.version.split()[0], "platform": platform.platform()}
for mod in ["numpy", "scipy", "sklearn", "pywt", "tensorly", "skimage", "pandas",
            "matplotlib", "bm3d", "bm4d", "torch"]:
    try:
        vers[mod] = importlib.import_module(mod).__version__
    except Exception:
        vers[mod] = "not installed"
with open(os.path.join(CONFIG_DIR, "versions.json"), "w") as f:
    json.dump(vers, f, indent=2)
print("versions.json:", vers)


# ---------------------------------------------------------------------------
# datasets.json — MD5 checksums and scene properties
# ---------------------------------------------------------------------------
def md5(path, chunk=1 << 20):
    """MD5 checksum of a file, so that users can verify they hold the same data."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


ds_info = {}
for name in loaded:
    info, gt = DATASETS[name], loaded[name]["gt"]
    ds_info[name] = {
        "cube_file": info["cube"], "gt_file": info["gt"],
        "cube_md5": md5(os.path.join(DATASET_DIR, info["cube"])),
        "gt_md5": md5(os.path.join(DATASET_DIR, info["gt"])),
        "shape_HWB": list(loaded[name]["cube"].shape),
        "n_classes": int(loaded[name]["n_classes"]),
        "n_labelled": int((gt > 0).sum()),
        "class_counts": {int(k): int(v) for k, v in zip(*np.unique(gt[gt > 0], return_counts=True))},
    }
with open(os.path.join(CONFIG_DIR, "datasets.json"), "w") as f:
    json.dump(ds_info, f, indent=2)
print(pd.DataFrame(ds_info).T[["shape_HWB", "n_classes", "n_labelled"]])

# ---------------------------------------------------------------------------
# Split masks — five block splits (4 px) and five random splits per scene
# Codes: 0 = not used (unlabelled or inside the guard band), 1 = training, 2 = test
# ---------------------------------------------------------------------------
for name in loaded:
    gt = loaded[name]["gt"]
    H, W = gt.shape
    blk = np.zeros((N_SPLIT_REPEATS, H, W), np.uint8)
    rnd = np.zeros((N_SPLIT_REPEATS, H, W), np.uint8)
    lab = np.flatnonzero(gt.ravel() > 0)
    y = gt.ravel()[lab]
    for r in range(N_SPLIT_REPEATS):
        rng = np.random.default_rng(RANDOM_SEED + 1000 + r)          # as classify_spatial
        trm, tem = spatial_block_split(gt, rng)
        blk[r][trm] = 1; blk[r][tem] = 2
        tr, te = train_test_split(lab, test_size=RAND_TEST_SIZE, stratify=y,
                                  random_state=RANDOM_SEED + r)       # as classify_random
        flat = rnd[r].reshape(-1); flat[tr] = 1; flat[te] = 2
    np.savez_compressed(os.path.join(SPLIT_DIR, f"{name}_splits.npz"), block=blk, random=rnd)
    savemat(os.path.join(SPLIT_DIR, f"{name}_splits.mat"), {"block": blk, "random": rnd},
            do_compression=True)
    print(f"  {name:12s} block train/test (mean): {(blk == 1).sum((1, 2)).mean():.0f}/"
          f"{(blk == 2).sum((1, 2)).mean():.0f} | random: {(rnd == 1).sum((1, 2)).mean():.0f}/"
          f"{(rnd == 2).sum((1, 2)).mean():.0f}")
with open(os.path.join(SPLIT_DIR, "README.txt"), "w") as f:
    f.write("Each <scene>_splits.npz / .mat holds two uint8 arrays of shape (5, H, W):\n"
            "  block  : spatially blocked splits (25-px blocks, 10% training blocks, 4-px guard band)\n"
            "  random : stratified random splits (10% training)\n"
            "Index 0..4 = split repeat r. Codes: 0 = not used (unlabelled or inside the guard band),\n"
            "1 = training pixel, 2 = test pixel. Seeds: block r uses default_rng(42 + 1000 + r);\n"
            "random r uses train_test_split(..., random_state = 42 + r).\n")

# ---------------------------------------------------------------------------
# noise_snr.csv — input SNR of every noisy realization
# ---------------------------------------------------------------------------
rows = []
for name in loaded:
    clean = loaded[name]["cube"]
    sp = np.mean(clean ** 2)
    for sc in NOISE_SCENARIOS:
        for rep in range(N_NOISE_REPS):
            nc = get_noisy_cube(loaded, name, sc, rep)
            rows.append({"Dataset": name, "Scenario": sc, "Rep": rep,
                         "SNR_dB": 10 * np.log10(sp / (np.mean((nc - clean) ** 2) + 1e-12))})
            del nc
snr = pd.DataFrame(rows)
snr.to_csv(os.path.join(CONFIG_DIR, "noise_snr.csv"), index=False)
print("\nInput SNR (dB), scene x scenario (mean of three realizations):")
print(snr.groupby(["Dataset", "Scenario"]).SNR_dB.mean().unstack().round(2).to_string())
print("\nDone: config/ and splits/ written.")

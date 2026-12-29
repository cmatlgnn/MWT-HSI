# -*- coding: utf-8 -*-
"""Guard-band sweep of the spatially blocked protocol (Table S2).

The width of the guard band around the training blocks is varied over
{0, 1, 2, 4, 8, 16} px and OA_spat of MWT-HSI is recomputed. Everything else is
identical to the main pipeline: the same noisy cubes (get_noisy_cube), the same
MWT-HSI settings, the same block split (spatial_block_split, 25-px blocks, 10%
training blocks), the same SVM (_svm_fit_eval) and the same seeds
(default_rng(RANDOM_SEED + 1000 + r)). The 4-px row therefore reproduces the
OA_spat of the paper.

Denoising uses no labels and does not depend on the guard band, so each cube is
denoised once and only the split and the SVM are repeated per width.

Usage (in mwt_hsi_v10_main.ipynb, after its cells have run):
    >>> %run -i experiments/guard_band_sweep.py
    Scenes    : ['IndianPines', 'Salinas', 'PaviaU', 'Botswana', 'Houston13']
    ...
    Saved: results_v10/protocol_controls/buffer_sweep_*.csv
"""
import os
import time
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
BUFFER_GRID = [0, 1, 2, 4, 8, 16]      # guard-band widths (px)
SWEEP_SCENARIOS = ["S4_Mixed"]         # mixed noise, as in the ablation
SWEEP_REPS = [0]                       # noise realization 0, as in the ablation
OUT_DIR = os.path.join(OUTPUT_DIR, "protocol_controls")
os.makedirs(OUT_DIR, exist_ok=True)

if "loaded" not in globals() or len(loaded) < len(DATASETS):
    loaded = phase1_load_datasets(list(DATASETS))      # all five scenes
datasets = list(loaded)
print("Scenes    :", datasets)
print("Scenarios :", SWEEP_SCENARIOS, "| realizations:", SWEEP_REPS)


def spatial_eval_with_buffer(cube, gt, buffer, n_repeats=N_SPLIT_REPEATS, seed=RANDOM_SEED):
    """classify_spatial with the guard-band width as a parameter.

    Returns dict(OA, OA_std, n_train, n_test), OA in percent.

    Example:
        >>> r = spatial_eval_with_buffer(rec, gt, buffer=4)
        >>> round(r["OA"], 2), r["n_test"]
    """
    oas, ntr, nte = [], [], []
    for r in range(n_repeats):
        rng = np.random.default_rng(seed + 1000 + r)                  # same seed as classify_spatial
        trm, tem = spatial_block_split(gt, rng, buffer=buffer)        # only the width changes
        Xtr, ytr, Xte, yte = cube[trm], gt[trm], cube[tem], gt[tem]
        if len(np.unique(ytr)) < 2 or len(yte) == 0:                  # same guard as classify_spatial
            continue
        oa, _, _ = _svm_fit_eval(Xtr, ytr, Xte, yte)
        oas.append(oa * 100.0)
        ntr.append(len(ytr)); nte.append(len(yte))
    if not oas:
        return dict(OA=np.nan, OA_std=np.nan, n_train=0, n_test=0)
    return dict(OA=float(np.mean(oas)), OA_std=float(np.std(oas)),
                n_train=float(np.mean(ntr)), n_test=float(np.mean(nte)))


# ---------------------------------------------------------------------------
# Sweep: denoise once per (scene, scenario, realization), then vary the width
# ---------------------------------------------------------------------------
records = []
for name in datasets:
    gt, n_cls = loaded[name]["gt"], loaded[name]["n_classes"]
    for sc in SWEEP_SCENARIOS:
        for rep in SWEEP_REPS:
            t0 = time.time()
            noisy = get_noisy_cube(loaded, name, sc, rep)
            rec, _ = mwt_hsi_denoise(noisy, n_classes=n_cls)          # full MWT-HSI
            del noisy
            print(f"  {name:12s} {sc:14s} rep{rep} denoised in {time.time() - t0:6.1f} s")
            for b in BUFFER_GRID:
                res = spatial_eval_with_buffer(rec, gt, buffer=b)
                records.append(dict(Dataset=name, Scenario=sc, Rep=rep, buffer=b, **res))
                print(f"      buffer={b:>2d} px  OA_spat={res['OA']:6.2f}%  n_test={res['n_test']:.0f}")
            del rec

# ---------------------------------------------------------------------------
# Summary tables
# ---------------------------------------------------------------------------
df_buf = pd.DataFrame(records)
per_scene = df_buf.pivot_table(index="Dataset", columns="buffer", values="OA", aggfunc="mean").round(2)
summary = (df_buf.groupby("buffer")
                 .agg(OA_mean=("OA", "mean"), OA_sd_across_scenes=("OA", "std"),
                      n_test_mean=("n_test", "mean"))
                 .round(2).reset_index())
oa4 = float(summary.loc[summary["buffer"] == 4, "OA_mean"].iloc[0])
summary["delta_vs_4px_pp"] = (summary["OA_mean"] - oa4).round(2)

print("\n=== OA_spat (%) — scene x guard band ===")
print(per_scene.to_string())
print("\n=== Mean over scenes ===")
print(summary.to_string(index=False))

df_buf.to_csv(os.path.join(OUT_DIR, "buffer_sweep_raw.csv"), index=False)
per_scene.to_csv(os.path.join(OUT_DIR, "buffer_sweep_per_scene.csv"))
summary.to_csv(os.path.join(OUT_DIR, "buffer_sweep_summary.csv"), index=False)
print(f"\nSaved: {OUT_DIR}/buffer_sweep_*.csv")

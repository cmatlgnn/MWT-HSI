# -*- coding: utf-8 -*-
"""Spatially blocked classification maps with test-only accuracy (Fig. 3).

Botswana under Gaussian noise (S1, sigma = 0.05) and Pavia University under
Gaussian and impulse noise (S2), noise realization 0, first block split
(r = 0, same seed as the tables). Only test pixels are coloured; labelled
pixels in the training blocks and in the guard band are grey and not scored;
red contours mark the training blocks. Each panel accuracy is OA over the
test pixels, and the script checks it against the evaluation used for the
tables.

Usage (in mwt_hsi_v10_main.ipynb or after the SETUP cell of the figures notebook):
    >>> %run -i experiments/classification_maps.py
    ...
    Check 1 (must be 0): max |test - _svm_fit_eval| = 0.0
    Check 2 (about 0)  : max |recomputed rep 0 - table| = 0.0
    Saved: figures/Fig3_classification_maps.pdf / .png / .tif
"""
import io
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from PIL import Image
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

if "loaded" not in globals():
    loaded = {}
_missing = [d for d in ("Botswana", "PaviaU") if d not in loaded]
if _missing:
    loaded.update(phase1_load_datasets(_missing))

OUT_DIR = os.path.join(OUTPUT_DIR, "classification_maps")
os.makedirs(OUT_DIR, exist_ok=True)

MAP_TARGETS = [("Botswana", "S1_G05"),           # (a)
               ("PaviaU", "S2_Gauss_Imp")]       # (b)
MAP_METHODS = ["Noisy", "Gaussian", "Global-Tucker", BM_NAME,
               "NGMeet", "LRTDTV", "QRNN3D", "MWT-HSI"]
EXTERNAL_SET = {"NGMeet", "LRTDTV", "QRNN3D"}    # read from results_v10/external
MAP_REP = 0                                      # noise realization shown
MAP_SPLIT = 0                                    # block split shown


def _cube_for_method(method, ds, sc, noisy):
    """Restored cube of one method, produced as for the tables.

    Example:
        >>> rec = _cube_for_method("Gaussian", "PaviaU", "S2_Gauss_Imp", noisy)
        >>> rec.shape == noisy.shape
        True
    """
    if method == "Noisy":
        return noisy
    if method == "MWT-HSI":
        out = mwt_hsi_denoise(noisy, n_classes=loaded[ds]["n_classes"])
        return out[0] if isinstance(out, tuple) else out
    if method in EXTERNAL_SET:
        p = os.path.join(OUTPUT_DIR, "external", f"{method}_{ds}_{sc}_rep{MAP_REP}.mat")
        if not os.path.exists(p):
            return None
        rec = _loadmat_any(p)["denoised"].astype(np.float64)
        if rec.max() > 1.5:                           # 0–255 scale, as in evaluate_external.py
            rec = rec / 255.0
        return np.clip(rec, 0.0, 1.0)
    if method in BASELINES:
        return np.clip(BASELINES[method](noisy), 0.0, 1.0)
    return None


def _fit_predict(cube, gt, train_mask):
    """Train the SVM on the training pixels and predict every labelled pixel.

    Example:
        >>> pm = _fit_predict(cube, gt, train_mask)   # H x W prediction map
    """
    scl = StandardScaler()
    clf = SVC(C=SVM_C, gamma=SVM_GAMMA, kernel="rbf")
    clf.fit(scl.fit_transform(cube[train_mask]), gt[train_mask])
    labeled = gt > 0
    pm = np.zeros_like(gt)
    pm[labeled] = clf.predict(scl.transform(cube[labeled]))
    return pm


def _table_oa_spat(ds, sc, m):
    """OA_spat (%) stored for the tables: realization 0 and the mean over realizations.

    Example:
        >>> rep0, mean_all = _table_oa_spat("PaviaU", "S2_Gauss_Imp", "MWT-HSI")
    """
    rows = ckpt_load("rows_main", {})
    vals = {k[2]: v["OA_spat"] for k, v in rows.items()
            if k[0] == ds and k[1] == sc and k[3] == m and "OA_spat" in v}
    rep0 = 100 * vals[MAP_REP] if MAP_REP in vals else np.nan
    mean_all = 100 * np.mean(list(vals.values())) if vals else np.nan
    return rep0, mean_all


records, scenes = [], []
for ds, sc in MAP_TARGETS:
    print(f"{ds} / {sc}")
    gt = loaded[ds]["gt"]
    labeled = gt > 0
    rng = np.random.default_rng(RANDOM_SEED + 1000 + MAP_SPLIT)   # seed of split r = 0
    train_mask, test_mask = spatial_block_split(gt, rng)
    excluded = labeled & ~train_mask & ~test_mask                  # labelled pixels in the guard band
    print(f"   train={train_mask.sum()}  test={test_mask.sum()}  "
          f"guard band={excluded.sum()}  labelled={labeled.sum()}")
    noisy = get_noisy_cube(loaded, ds, sc, MAP_REP)
    panels = []
    for m in MAP_METHODS:
        cube = _cube_for_method(m, ds, sc, noisy)
        if cube is None:
            print(f"   - skipped (no cube): {m}")
            continue
        pm = _fit_predict(cube, gt, train_mask)
        oa_test = 100 * accuracy_score(gt[test_mask], pm[test_mask])            # shown in the panel
        oa_all = 100 * accuracy_score(gt[labeled], pm[labeled])                 # incl. training pixels
        oa_s0 = 100 * _svm_fit_eval(cube[train_mask], gt[train_mask],
                                    cube[test_mask], gt[test_mask])[0]          # table function, split 0
        rep0_mean = 100 * classify_spatial(cube, gt)["OA_spat"]                 # five splits, recomputed
        tab_rep0, tab_mean = _table_oa_spat(ds, sc, m)
        records.append({"Dataset": ds, "Scenario": sc, "Method": m,
                        "OA_test_map": round(oa_test, 2),
                        "OA_all_labelled": round(oa_all, 2),
                        "OA_split0_svm_fit_eval": round(oa_s0, 2),
                        "OA_spat_rep0_recomputed": round(rep0_mean, 2),
                        "OA_spat_rep0_table": round(tab_rep0, 2),
                        "OA_spat_table_mean": round(tab_mean, 2),
                        "n_train": int(train_mask.sum()), "n_test": int(test_mask.sum()),
                        "n_guard": int(excluded.sum())})
        print(f"   {m:14s} test={oa_test:5.1f}  (all labelled={oa_all:5.1f}; "
              f"_svm_fit_eval={oa_s0:5.1f}; rep 0 recomputed={rep0_mean:5.2f} / "
              f"table={tab_rep0:5.2f}; table mean={tab_mean:5.2f})")
        panels.append((m, pm, oa_test))
    scenes.append((ds, sc, gt, train_mask, test_mask, panels))

df_maps = pd.DataFrame(records)
df_maps.to_csv(os.path.join(OUT_DIR, "map_oa.csv"), index=False)
print("\nCheck 1 (must be 0): max |test - _svm_fit_eval| =",
      float((df_maps.OA_test_map - df_maps.OA_split0_svm_fit_eval).abs().max()))
print("Check 2 (about 0)  : max |recomputed rep 0 - table| =",
      float((df_maps.OA_spat_rep0_recomputed - df_maps.OA_spat_rep0_table).abs().max()))

# ---------------------------------------------------------------------------
# Figure: 2 rows x 9 panels, (a) Botswana, (b) Pavia University
# ---------------------------------------------------------------------------
GREY = (0.55, 0.55, 0.55)                       # labelled pixels that are not scored


def _cmap(n_classes):
    """0 = black background, 1..n = classes, n + 1 = grey (not scored).

    Example:
        >>> cm = _cmap(9)   # 11 colours for Pavia University
    """
    base = list(plt.get_cmap("tab20").colors) + list(plt.get_cmap("tab20b").colors)
    return ListedColormap([(0, 0, 0)] + [base[i % len(base)] for i in range(n_classes)] + [GREY])


def _crop(gt, pad=8):
    """Bounding box of the labelled region.

    Example:
        >>> r0, r1, c0, c1 = _crop(gt)
    """
    ys, xs = np.where(gt > 0)
    return (max(ys.min() - pad, 0), min(ys.max() + pad + 1, gt.shape[0]),
            max(xs.min() - pad, 0), min(xs.max() + pad + 1, gt.shape[1]))


panel_w = 2.7                                   # panel width (inches)
geo = []
for ds, sc, gt, trm, tem, panels in scenes:
    r0, r1, c0, c1 = _crop(gt)
    Hc, Wc = r1 - r0, c1 - c0
    asp = 0.45 if Hc / Wc > 2.5 else 1.0        # horizontal stretch for very tall scenes
    geo.append((r0, r1, c0, c1, asp, panel_w * Hc / Wc * asp + 1.7))

ncols = 1 + len(MAP_METHODS)
fig = plt.figure(figsize=(panel_w * ncols, sum(g[5] for g in geo)))
fig.patch.set_facecolor("white")
subs = fig.subfigures(len(scenes), 1, height_ratios=[g[5] for g in geo])
for k, (sub, (ds, sc, gt, trm, tem, panels)) in enumerate(zip(np.atleast_1d(subs), scenes)):
    r0, r1, c0, c1, asp, _ = geo[k]
    ncls = loaded[ds]["n_classes"]
    cmap = _cmap(ncls)
    shown = [("Ground truth", gt)]
    for m, pm, oa in panels:
        disp = pm.copy()
        disp[(gt > 0) & ~tem] = ncls + 1        # training and guard-band pixels -> grey
        shown.append((f"{m}\n({oa:.1f}%)", disp))
    axes = sub.subplots(1, ncols)
    for ax, (title, img) in zip(axes, shown):
        ax.imshow(img[r0:r1, c0:c1], cmap=cmap, vmin=0, vmax=ncls + 1,
                  interpolation="nearest", aspect=asp)
        ax.contour(trm[r0:r1, c0:c1], levels=[0.5], colors="red", linewidths=0.4)   # training blocks
        ax.set_title(title, fontsize=17, fontweight="bold", pad=10)
        ax.set_xticks([]); ax.set_yticks([])
    for ax in axes[len(shown):]:
        ax.axis("off")
    sub.supxlabel(f"({chr(97 + k)})", fontsize=20, fontweight="bold")
    sub.subplots_adjust(wspace=0.10, left=0.01, right=0.99, top=0.84, bottom=0.10)

FIG_OUT = "figures"
os.makedirs(FIG_OUT, exist_ok=True)
stem = os.path.join(FIG_OUT, "Fig3_classification_maps")
fig.savefig(stem + ".png", dpi=600, facecolor="white")
fig.savefig(stem + ".pdf", facecolor="white")
buf = io.BytesIO()                                            # TIFF via an in-memory PNG
fig.savefig(buf, format="png", dpi=600, facecolor="white")
buf.seek(0)
Image.open(buf).convert("RGB").save(stem + ".tif", compression="tiff_lzw", dpi=(600, 600))
buf.close()
plt.close(fig)
print("Saved:", stem + ".pdf / .png / .tif")
print(df_maps[["Dataset", "Method", "OA_all_labelled", "OA_test_map", "OA_spat_table_mean"]].to_string(index=False))

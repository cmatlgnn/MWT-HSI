# -*- coding: utf-8 -*-
"""Control experiments on the spatially blocked protocol (Tables S3–S5, Fig. S4).

All experiments use mixed noise (S4, realization 0) on every scene:
  E1  Ranking robustness   : all methods x guard band {0, 4, 8, 16} px -> Kendall tau
  E2  No denoising         : the same splits on the clean and on the noisy cube
  E3  Split-then-denoise   : MWT-HSI run separately on every 25 x 25 block
  E4  Gap decomposition    : OA_rand - OA_spat = test-set composition
                             + training-set composition (class counts, size)
                             + train-test spatial adjacency
  E5  Accuracy vs distance : test pixels binned by distance to the nearest training pixel

Splits, seeds, SVM and noisy cubes are those of the main pipeline. Results are
kept in a progress file, so an interrupted run resumes where it stopped. The
checkpoints of the main pipeline are only read, never written.

Usage (in mwt_hsi_v10_main.ipynb, after its cells have run; about 30–60 min):
    >>> %run -i experiments/protocol_controls.py
    ...
    Saved: results_v10/protocol_controls/ (ranking.csv, ranking_tau.csv, decomposition.csv,
           tilewise.csv, distance.csv, distance.png)
"""
import os
import io
import glob
import time
import pickle
import warnings
import contextlib
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
from scipy.stats import kendalltau
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
SCENARIO = "S4_Mixed"                     # mixed noise, as in the ablation
REP = 0                                   # noise realization 0, as in the ablation
BUFFERS = [0, 4, 8, 16]                   # guard-band widths for E1 (px)
REF_BUF = 4                               # guard band of the paper
INCLUDE_BM = True                         # recompute band-wise BM3D (slow)
DECOMP_METHODS = ["Clean", "Noisy", "MWT-HSI"]   # cubes used in E4 and E5
RUN_TILEWISE = True                       # run E3
EXTERNAL_DIR = os.path.join(OUTPUT_DIR, "external")   # NGMeet / LRTDTV / QRNN3D outputs
OUT_DIR = os.path.join(OUTPUT_DIR, "protocol_controls")
os.makedirs(OUT_DIR, exist_ok=True)
PROG_PATH = os.path.join(OUT_DIR, "progress.pkl")

# Distance bins (px): [0, 1.5) = 1, [1.5, 2.5) = 2, [2.5, 4.5) = 3–4, ...
DIST_EDGES = [0, 1.5, 2.5, 4.5, 8.5, 16.5, 32.5, 64.5, np.inf]
DIST_LABELS = ["1", "2", "3–4", "5–8", "9–16", "17–32", "33–64", ">64"]

if "loaded" not in globals() or len(loaded) < len(DATASETS):
    loaded = phase1_load_datasets(list(DATASETS))      # all five scenes

# ---------------------------------------------------------------------------
# Progress file (resume after an interruption)
# ---------------------------------------------------------------------------
if os.path.exists(PROG_PATH):
    with open(PROG_PATH, "rb") as f:
        prog = pickle.load(f)
    print(f"Resuming: {len(prog['rank'])} (scene, method) pairs done")
else:
    prog = {"rank": {}, "decomp": {}, "dist": {}, "tile": {}}


def _save_prog():
    """Write the intermediate results to disk."""
    with open(PROG_PATH, "wb") as f:
        pickle.dump(prog, f)


# ---------------------------------------------------------------------------
# Helpers — all follow the protocol of the paper
# ---------------------------------------------------------------------------
def fit_predict(Xtr, ytr, Xte):
    """The paper's SVM: scaler fitted on training pixels, SVC(C=100, gamma='scale', rbf).

    Same as _svm_fit_eval, but returns the predictions (needed for E5).

    Example:
        >>> pred = fit_predict(X[tr], y[tr], X[te]); (pred == y[te]).mean()
    """
    sc = StandardScaler().fit(Xtr)
    clf = SVC(C=SVM_C, gamma=SVM_GAMMA, kernel="rbf")
    clf.fit(sc.transform(Xtr), ytr)
    return clf.predict(sc.transform(Xte))


def block_split_idx(gt, r, buffer):
    """Split r of classify_spatial, as flat indices.

    Same seed as classify_spatial (RANDOM_SEED + 1000 + r). The guard band only
    changes the test mask; the training blocks are the same for every width.

    Example:
        >>> tr, te, trmask2d = block_split_idx(gt, 0, 4)
    """
    rng = np.random.default_rng(RANDOM_SEED + 1000 + r)
    trm, tem = spatial_block_split(gt, rng, buffer=buffer)
    return np.flatnonzero(trm.ravel()), np.flatnonzero(tem.ravel()), trm


def random_split_idx(gt, r):
    """Split r of classify_random, as flat indices (same y, test_size and random_state).

    Example:
        >>> tr, te = random_split_idx(gt, 0)
    """
    lab = np.flatnonzero(gt.ravel() > 0)
    y = gt.ravel()[lab]
    tr, te = train_test_split(lab, test_size=RAND_TEST_SIZE, stratify=y,
                              random_state=RANDOM_SEED + r)
    return tr, te                         # order kept: the SVM depends on the training order


def oa(X, yflat, tr, te):
    """OA (%) and predictions for the given training and test indices."""
    pred = fit_predict(X[tr], yflat[tr], X[te])
    return float((pred == yflat[te]).mean() * 100.0), pred


def class_matched_random(gt, tr_block, r):
    """Random pixels with the same per-class counts as the block training set.

    Class distribution and training size are matched; only the spatial
    placement of the training pixels differs.
    """
    rng = np.random.default_rng(RANDOM_SEED + 2000 + r)     # seed used only by this control
    yflat = gt.ravel()
    out = []
    for k, cnt in zip(*np.unique(yflat[tr_block], return_counts=True)):
        pool = np.flatnonzero(yflat == k)
        out.append(rng.choice(pool, size=cnt, replace=False))
    return np.sort(np.concatenate(out))


def dist_hist(trmask2d, te, correct):
    """Bin test pixels by Euclidean distance to the nearest training pixel.

    Returns (number of test pixels per bin, number correct per bin).
    """
    d = distance_transform_edt(~trmask2d).ravel()[te]
    b = np.digitize(d, DIST_EDGES[1:-1])
    n = np.bincount(b, minlength=len(DIST_LABELS))
    c = np.bincount(b, weights=correct, minlength=len(DIST_LABELS))
    return n, c


def tile_denoise(noisy, n_cls, bs):
    """E3: apply MWT-HSI separately to every block of the split grid.

    The blocks are exactly those of spatial_block_split (row // bs, col // bs),
    so no restored test pixel uses data from a training block. A block on which
    the method fails (very small edge blocks) is left noisy.
    """
    out = noisy.copy()
    H, W, _ = noisy.shape
    n_tiles, n_fail = 0, 0
    for r0 in range(0, H, bs):
        for c0 in range(0, W, bs):
            n_tiles += 1
            tile = noisy[r0:r0 + bs, c0:c0 + bs]
            try:
                with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
                    warnings.simplefilter("ignore")
                    rec, _ = mwt_hsi_denoise(tile, n_classes=n_cls)
                rec = np.asarray(rec)
                if rec.shape != tile.shape or not np.all(np.isfinite(rec)):
                    raise ValueError("invalid output")
                out[r0:r0 + bs, c0:c0 + bs] = rec
            except Exception:
                n_fail += 1
    return out, n_tiles, n_fail


def method_cubes(ds):
    """List of (method name, function returning its cube) for one scene.

    Cubes are made one at a time and freed after use.
    """
    clean = loaded[ds]["cube"]
    n_cls = loaded[ds]["n_classes"]
    noisy_fn = lambda: get_noisy_cube(loaded, ds, SCENARIO, REP)
    items = [("Clean", lambda: clean)]
    for m, fn in BASELINES.items():                  # Noisy, Gaussian, ..., BM3D
        if m == BM_NAME and not INCLUDE_BM:
            continue
        items.append((m, (lambda fn=fn: fn(noisy_fn()))))
    items.append(("MWT-HSI", lambda: mwt_hsi_denoise(noisy_fn(), n_classes=n_cls)[0]))
    suffix = f"_{ds}_{SCENARIO}_rep{REP}.mat"
    for f in sorted(glob.glob(os.path.join(EXTERNAL_DIR, "*" + suffix))):
        m = os.path.basename(f)[:-len(suffix)]
        def _load(f=f):
            rec = np.asarray(_loadmat_any(f)["denoised"], dtype=np.float64)   # as evaluate_external.py
            if rec.max() > 1.5:
                rec = rec / 255.0
            return np.clip(rec, 0.0, 1.0)
        items.append((m, _load))
    return items


# ---------------------------------------------------------------------------
# Main loop: scene -> method (E1, E2, E4, E5) and scene -> E3
# ---------------------------------------------------------------------------
datasets = list(loaded)
t_all = time.time()
for ds in datasets:
    gt = loaded[ds]["gt"]
    yflat = gt.ravel()
    dr = loaded[ds].get("data_range", 1.0)
    clean = loaded[ds]["cube"]
    B = clean.shape[2]
    blk = {(b, r): block_split_idx(gt, r, b) for b in BUFFERS for r in range(N_SPLIT_REPEATS)}
    rnd = {r: random_split_idx(gt, r) for r in range(N_SPLIT_REPEATS)}

    for m, make in method_cubes(ds):
        if (ds, m) in prog["rank"]:
            continue
        t0 = time.time()
        try:
            cube = make()
        except Exception as e:
            print(f"  WARNING: {ds} {m}: cube not available ({e}), skipped")
            continue
        if cube.shape != clean.shape:
            print(f"  WARNING: {ds} {m}: shape mismatch {cube.shape}, skipped")
            continue
        X = cube.reshape(-1, B)
        t_den = time.time() - t0

        # E1 / E2: OA_spat per guard band and OA_rand
        res = {"PSNR": np.nan}
        if m != "Clean":
            with contextlib.redirect_stdout(io.StringIO()):
                res["PSNR"] = float(restoration_metrics(clean, cube, data_range=dr)["PSNR"])
        for b in BUFFERS:
            v = [oa(X, yflat, blk[(b, r)][0], blk[(b, r)][1])[0] for r in range(N_SPLIT_REPEATS)]
            res[f"OA_spat_{b}"] = float(np.mean(v))
            res[f"n_test_{b}"] = float(np.mean([len(blk[(b, r)][1]) for r in range(N_SPLIT_REPEATS)]))
        rand_runs = [oa(X, yflat, *rnd[r]) for r in range(N_SPLIT_REPEATS)]
        res["OA_rand"] = float(np.mean([x[0] for x in rand_runs]))
        paper = rows_main.get((ds, SCENARIO, REP, m)) if "rows_main" in globals() else None
        res["OA_rand_paper"] = paper["OA_rand"] * 100 if paper else np.nan   # for the check below
        res["OA_spat_paper"] = paper["OA_spat"] * 100 if paper else np.nan

        # E4 and E5: selected cubes only
        if m in DECOMP_METHODS:
            comp = {"OA_rand": [], "A": [], "B": [], "OA_spat": []}
            n_r = np.zeros(len(DIST_LABELS)); c_r = np.zeros(len(DIST_LABELS))
            n_b = np.zeros(len(DIST_LABELS)); c_b = np.zeros(len(DIST_LABELS))
            for r in range(N_SPLIT_REPEATS):
                trR, teR = rnd[r]
                trB, teT, trBmask = blk[(REF_BUF, r)]
                oaR, predR = rand_runs[r]
                teA = np.setdiff1d(teT, trR)                      # A: random training, block test set
                oaA = oa(X, yflat, trR, teA)[0]
                trC = class_matched_random(gt, trB, r)            # B: class-matched random training
                teBc = np.setdiff1d(teT, trC)
                oaBc = oa(X, yflat, trC, teBc)[0]
                comp["OA_rand"].append(oaR); comp["A"].append(oaA)
                comp["B"].append(oaBc); comp["OA_spat"].append(oa(X, yflat, trB, teT)[0])
                trRmask = np.zeros(yflat.size, bool); trRmask[trR] = True   # E5: random split
                n, c = dist_hist(trRmask.reshape(gt.shape), teR, predR == yflat[teR])
                n_r += n; c_r += c
                trB0, teB0, trB0mask = blk[(0, r)]                # E5: block split without guard band
                _, predB0 = oa(X, yflat, trB0, teB0)
                n, c = dist_hist(trB0mask, teB0, predB0 == yflat[teB0])
                n_b += n; c_b += c
            prog["decomp"][(ds, m)] = {k: float(np.mean(v)) for k, v in comp.items()}
            prog["dist"][(ds, m, "Random split")] = (n_r, c_r)
            prog["dist"][(ds, m, "Block split (0 px)")] = (n_b, c_b)

        prog["rank"][(ds, m)] = res
        _save_prog()
        print(f"  {ds:12s} {m:14s} OA_rand={res['OA_rand']:6.2f}  "
              + "  ".join(f"b{b}={res[f'OA_spat_{b}']:6.2f}" for b in BUFFERS)
              + f"  (cube {t_den:5.1f} s, total {time.time() - t0:5.1f} s)")
        del cube, X

    # E3: block-wise denoising (MWT-HSI)
    if RUN_TILEWISE and ds not in prog["tile"]:
        t0 = time.time()
        noisy = get_noisy_cube(loaded, ds, SCENARIO, REP)
        rec_t, n_tiles, n_fail = tile_denoise(noisy, loaded[ds]["n_classes"], SPATIAL_BLOCK_SIZE)
        X = rec_t.reshape(-1, B)
        with contextlib.redirect_stdout(io.StringIO()):
            psnr_t = float(restoration_metrics(clean, rec_t, data_range=dr)["PSNR"])
        spat = np.mean([oa(X, yflat, blk[(REF_BUF, r)][0], blk[(REF_BUF, r)][1])[0]
                        for r in range(N_SPLIT_REPEATS)])
        rand = np.mean([oa(X, yflat, *rnd[r])[0] for r in range(N_SPLIT_REPEATS)])
        prog["tile"][ds] = {"OA_spat": float(spat), "OA_rand": float(rand), "PSNR": psnr_t,
                            "n_tiles": n_tiles, "n_fail": n_fail}
        _save_prog()
        print(f"  {ds:12s} BLOCK-WISE MWT-HSI  OA_rand={rand:6.2f}  OA_spat(4px)={spat:6.2f}  "
              f"PSNR={psnr_t:5.2f}  failed blocks {n_fail}/{n_tiles}  ({time.time() - t0:5.1f} s)")
        del noisy, rec_t, X

print(f"\nTotal time: {(time.time() - t_all) / 60:.1f} min")

# ---------------------------------------------------------------------------
# Summary tables
# ---------------------------------------------------------------------------
pd.set_option("display.width", 200)
rk = pd.DataFrame([{"Dataset": d, "Method": m, **v} for (d, m), v in prog["rank"].items()])
rk.to_csv(os.path.join(OUT_DIR, "ranking.csv"), index=False)

chk = rk.dropna(subset=["OA_spat_paper"])
print("\n=== Check against the stored results (difference in pp; should be about 0) ===")
print(f"  OA_spat (4 px) max |diff| : {np.max(np.abs(chk[f'OA_spat_{REF_BUF}'] - chk['OA_spat_paper'])):.4f}")
print(f"  OA_rand        max |diff| : {np.max(np.abs(chk['OA_rand'] - chk['OA_rand_paper'])):.4f}")

# E1: ranking robustness
meth = rk[rk.Method != "Clean"]                      # the clean cube is a reference, not ranked
print("\n=== E1: OA_spat (%) — method x guard band (mean over scenes) ===")
mean_tbl = meth.groupby("Method")[["OA_rand"] + [f"OA_spat_{b}" for b in BUFFERS]].mean()
mean_tbl = mean_tbl.sort_values(f"OA_spat_{REF_BUF}", ascending=False).round(2)
print(mean_tbl.to_string())
tau_rows = []
for ds in datasets:
    sub = meth[meth.Dataset == ds]
    for b in BUFFERS:
        t, _ = kendalltau(sub[f"OA_spat_{REF_BUF}"], sub[f"OA_spat_{b}"])
        tau_rows.append({"Dataset": ds, "buffer": b, "kendall_tau_vs_4px": t,
                         "MWT_rank": int(sub[f"OA_spat_{b}"].rank(ascending=False)[sub.Method == "MWT-HSI"].iloc[0])
                                     if (sub.Method == "MWT-HSI").any() else np.nan,
                         "n_methods": len(sub)})
for b in BUFFERS:
    t, _ = kendalltau(mean_tbl[f"OA_spat_{REF_BUF}"], mean_tbl[f"OA_spat_{b}"])
    tau_rows.append({"Dataset": "MEAN", "buffer": b, "kendall_tau_vs_4px": t,
                     "MWT_rank": int(mean_tbl[f"OA_spat_{b}"].rank(ascending=False)["MWT-HSI"]),
                     "n_methods": len(mean_tbl)})
tau = pd.DataFrame(tau_rows)
tau.to_csv(os.path.join(OUT_DIR, "ranking_tau.csv"), index=False)
print("\n=== E1: Kendall tau against the 4-px ranking, and rank of MWT-HSI ===")
print(tau.pivot(index="Dataset", columns="buffer", values="kendall_tau_vs_4px").round(3).to_string())
print(tau.pivot(index="Dataset", columns="buffer", values="MWT_rank").to_string())
gap = meth.assign(**{f"gap_{b}": meth["OA_rand"] - meth[f"OA_spat_{b}"] for b in BUFFERS})
print("\n=== E1: inflation OA_rand - OA_spat (pp), min / max over methods ===")
for b in BUFFERS:
    g = gap.groupby("Method")[f"gap_{b}"].mean()
    print(f"  buffer {b:>2d} px : min {g.min():6.2f} ({g.idxmin()})   max {g.max():6.2f} ({g.idxmax()})")

# E2: clean and noisy cube
print("\n=== E2: random–spatial gap at 4 px (pp) without denoising ===")
d2 = rk[rk.Method.isin(["Clean", "Noisy", "MWT-HSI"])].copy()
d2["gap_4px"] = d2["OA_rand"] - d2[f"OA_spat_{REF_BUF}"]
print(d2.pivot(index="Dataset", columns="Method", values="gap_4px").round(2).to_string())

# E3: block-wise denoising
if prog["tile"]:
    tile_df = pd.DataFrame([{"Dataset": d, **v} for d, v in prog["tile"].items()])
    glob_mwt = rk[rk.Method == "MWT-HSI"].set_index("Dataset")
    tile_df["OA_spat_global"] = tile_df.Dataset.map(glob_mwt[f"OA_spat_{REF_BUF}"])
    tile_df["OA_rand_global"] = tile_df.Dataset.map(glob_mwt["OA_rand"])
    tile_df["PSNR_global"] = tile_df.Dataset.map(glob_mwt["PSNR"])
    tile_df["gap_global"] = tile_df.OA_rand_global - tile_df.OA_spat_global
    tile_df["gap_tilewise"] = tile_df.OA_rand - tile_df.OA_spat
    tile_df = tile_df.rename(columns={"OA_spat": "OA_spat_tilewise", "OA_rand": "OA_rand_tilewise",
                                      "PSNR": "PSNR_tilewise"})
    tile_df.to_csv(os.path.join(OUT_DIR, "tilewise.csv"), index=False)
    print("\n=== E3: global vs block-wise (split-then-denoise) MWT-HSI ===")
    print(tile_df.round(2).to_string(index=False))

# E4: gap decomposition
dc = pd.DataFrame([{"Dataset": d, "Method": m, **v} for (d, m), v in prog["decomp"].items()])
dc["total_gap"] = dc.OA_rand - dc.OA_spat
dc["test_composition"] = dc.OA_rand - dc.A
dc["train_composition"] = dc.A - dc.B
dc["spatial_adjacency"] = dc.B - dc.OA_spat
dc["sum_check"] = dc.test_composition + dc.train_composition + dc.spatial_adjacency - dc.total_gap
dc["adjacency_share_pct"] = 100 * dc.spatial_adjacency / dc.total_gap
dc.to_csv(os.path.join(OUT_DIR, "decomposition.csv"), index=False)
print("\n=== E4: decomposition of OA_rand - OA_spat (pp) ===")
print(dc[["Dataset", "Method", "OA_rand", "A", "B", "OA_spat", "total_gap", "test_composition",
          "train_composition", "spatial_adjacency", "adjacency_share_pct", "sum_check"]]
      .round(2).to_string(index=False))

# E5: accuracy vs distance (table; Fig. S4 is drawn in mwt_hsi_v10_paper_figs.ipynb)
dist_rows = []
for (d, m, proto), (n, c) in prog["dist"].items():
    for i, lab in enumerate(DIST_LABELS):
        dist_rows.append({"Dataset": d, "Method": m, "Protocol": proto, "distance_px": lab,
                          "n_test": int(n[i]), "accuracy_pct": 100 * c[i] / n[i] if n[i] else np.nan,
                          "share_of_test_pct": 100 * n[i] / n.sum()})
dd = pd.DataFrame(dist_rows)
dd.to_csv(os.path.join(OUT_DIR, "distance.csv"), index=False)
print("\n=== E5: MWT-HSI, share of test pixels per distance bin (%) ===")
print(dd[dd.Method == "MWT-HSI"].pivot_table(index=["Dataset", "Protocol"], columns="distance_px",
      values="share_of_test_pct", sort=False).round(1).to_string())
print(f"\nSaved: {OUT_DIR}/ (ranking.csv, ranking_tau.csv, decomposition.csv, tilewise.csv, distance.csv)")

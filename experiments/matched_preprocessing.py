# -*- coding: utf-8 -*-
"""Matched-preprocessing control (Table 6, Tables S7–S9).

In the main comparison the classical baselines process the raw noisy cube,
whereas MWT-HSI first applies its gated median pre-filter and gated
destriping. This control applies exactly the same preprocessing (the same
functions and gates) to every classical baseline:
    "Preproc only"              : preprocessing alone, no further filtering
    "Preproc + <baseline>"      : Gaussian, Wavelet-soft, Global-Tucker, LRTA
The baselines on the raw input and MWT-HSI are read from the stored results.
Scenarios: S2 (median only), S3 (destriping only), S4 (both); realization 0.

The run takes a few hours; an interrupted run resumes from its progress file.
The checkpoints of the main pipeline are only read, never written.

Usage (in mwt_hsi_v10_main.ipynb, after its cells have run):
    >>> %run -i experiments/matched_preprocessing.py
    Self-check (IndianPines, S4): max difference = 0.00e+00  (must be 0)
    ...
    Saved: results_v10/component_analysis/matched.csv, tucker_gain.csv
"""
import os
import io
import time
import pickle
import contextlib
import numpy as np
import pandas as pd
import tensorly as tl                      # make sure `tl` is the TensorLy module

SCENARIOS = ["S2_Gauss_Imp", "S3_Gauss_Str", "S4_Mixed"]   # scenarios in which preprocessing is active
REP = 0
BASE_METHODS = ["Gaussian", "Wavelet-soft", "Global-Tucker", "LRTA"]
OUT_DIR = os.path.join(OUTPUT_DIR, "component_analysis")
os.makedirs(OUT_DIR, exist_ok=True)
PROG = os.path.join(OUT_DIR, "matched_progress.pkl")

if "loaded" not in globals() or len(loaded) < len(DATASETS):
    loaded = phase1_load_datasets(list(DATASETS))      # all five scenes


def mwt_preprocess(noisy):
    """The preprocessing of MWT-HSI: gated median pre-filter, then gated destriping.

    Returns (preprocessed cube, info dict).

    Example:
        >>> pre, info = mwt_preprocess(get_noisy_cube(loaded, "Salinas", "S4_Mixed", 0))
        >>> info["median_applied"], info["n_destriped"]
    """
    med = impulse_prefilter(noisy, size=IMPULSE_MEDIAN_SIZE)      # band-wise 3 x 3 median
    frac = impulse_fraction(noisy, med)                           # share of impulse-like pixels
    x = med if frac > IMPULSE_FRACTION_THRESHOLD else noisy       # gate: only if impulses are present
    n_ds = 0
    if USE_DESTRIPE_DEFAULT:                                      # gated, band-wise destriping
        x, rep = destripe_cube(x)
        n_ds = int(rep["n_destriped"])
    return x, {"impulse_fraction": frac,
               "median_applied": bool(frac > IMPULSE_FRACTION_THRESHOLD),
               "n_destriped": n_ds}


# Self-check: mwt_preprocess must equal the preprocessing inside MWT-HSI
_ds0 = list(loaded)[0]
_noisy = get_noisy_cube(loaded, _ds0, "S4_Mixed", REP)
with contextlib.redirect_stdout(io.StringIO()):
    _, _, _stages = mwt_hsi_denoise(_noisy, n_classes=loaded[_ds0]["n_classes"], return_intermediate=True)
_expected = _stages.get("after_destripe", _stages.get("after_prefilter", _stages["noisy_input"]))
_mine, _ = mwt_preprocess(_noisy)
print(f"Self-check ({_ds0}, S4): max difference = {np.max(np.abs(_mine - _expected)):.2e}  (must be 0)")
del _noisy, _stages, _expected, _mine

# ---------------------------------------------------------------------------
# Main loop: scenario -> scene -> (preprocessing only + four baselines)
# ---------------------------------------------------------------------------
prog = pickle.load(open(PROG, "rb")) if os.path.exists(PROG) else {}
if prog:
    print(f"Resuming: {len(prog)} runs done")
t_all = time.time()
for sc in SCENARIOS:
    for ds in loaded:
        clean, gt = loaded[ds]["cube"], loaded[ds]["gt"]
        dr = loaded[ds].get("data_range", 1.0)
        todo = [m for m in ["Preproc only"] + [f"Preproc + {b}" for b in BASE_METHODS]
                if (ds, sc, m) not in prog]
        if not todo:
            continue
        noisy = get_noisy_cube(loaded, ds, sc, REP)
        pre, pinfo = mwt_preprocess(noisy)
        del noisy
        for m in todo:
            t0 = time.time()
            base = m.replace("Preproc + ", "")
            rec = pre if m == "Preproc only" else BASELINES[base](pre)
            rec = np.clip(rec, 0.0, 1.0)
            with contextlib.redirect_stdout(io.StringIO()):
                rmet = restoration_metrics(clean, rec, data_range=dr)   # PSNR, SSIM, SAM
            cmet = classify_dual(rec, gt)                               # OA_rand and OA_spat
            prog[(ds, sc, m)] = {"Dataset": ds, "Scenario": sc, "Method": m, "Preprocessed": True,
                                 **pinfo, **rmet, **cmet, "time_sec": time.time() - t0}
            pickle.dump(prog, open(PROG, "wb"))
            print(f"  {sc:13s} {ds:12s} {m:26s} PSNR={rmet['PSNR']:6.2f}  "
                  f"OA_spat={cmet['OA_spat'] * 100:6.2f}  OA_rand={cmet['OA_rand'] * 100:6.2f}  "
                  f"(median={pinfo['median_applied']}, destriped={pinfo['n_destriped']})  "
                  f"{time.time() - t0:6.1f} s")
        del pre
print(f"\nTotal time: {(time.time() - t_all) / 60:.1f} min")

# Add the raw-input baselines and MWT-HSI from the stored results (no recomputation)
recs = list(prog.values())
for sc in SCENARIOS:
    for ds in loaded:
        for m in ["Noisy"] + BASE_METHODS + ["MWT-HSI"]:
            r = rows_main.get((ds, sc, REP, m))
            if r:
                recs.append({"Dataset": ds, "Scenario": sc, "Method": m, "Preprocessed": False,
                             **{k: r[k] for k in ["PSNR", "SSIM", "SAM", "OA_spat", "OA_rand"]}})
df = pd.DataFrame(recs)
df["OA_spat"] *= 100
df["OA_rand"] *= 100
df.to_csv(os.path.join(OUT_DIR, "matched.csv"), index=False)

# ---------------------------------------------------------------------------
# Summary tables
# ---------------------------------------------------------------------------
pd.set_option("display.width", 250)
for metric in ["PSNR", "OA_spat"]:
    print(f"\n=== {metric} — mean over scenes (rep {REP}) ===")
    print(df.groupby(["Method", "Scenario"])[metric].mean().unstack().round(2).to_string())

print("\n=== MWT-HSI minus the best preprocessed baseline, per scene ===")
rows = []
for sc in SCENARIOS:
    for ds in loaded:
        sub = df[(df.Scenario == sc) & (df.Dataset == ds)]
        mwt = sub[sub.Method == "MWT-HSI"]
        matched = sub[sub.Method.str.startswith("Preproc +")]
        if mwt.empty or matched.empty:
            continue
        for metric in ["PSNR", "OA_spat"]:
            best = matched.loc[matched[metric].idxmax()]
            rows.append({"Scenario": sc, "Dataset": ds, "Metric": metric,
                         "MWT_HSI": mwt[metric].iloc[0], "best_matched": best[metric],
                         "best_matched_method": best.Method,
                         "diff": mwt[metric].iloc[0] - best[metric]})
gain = pd.DataFrame(rows)
gain.to_csv(os.path.join(OUT_DIR, "tucker_gain.csv"), index=False)
print(gain.round(2).to_string(index=False))
print("\nMean difference (MWT-HSI minus best preprocessed baseline):")
print(gain.groupby(["Metric", "Scenario"])["diff"].agg(["mean", "min", "max"]).round(2).to_string())
print(f"\nSaved: {OUT_DIR}/matched.csv, tucker_gain.csv")

# -*- coding: utf-8 -*-
"""Isolate the effect of the adaptive rank rule (Table 6, Table S10).

"Preprocessing + Global-Tucker" (fixed ranks, no sparse term) and A1 (adaptive
ranks, sparse term) differ in two components. This script runs A1 with the
sparse term switched off, so that it differs from the Global-Tucker row only
in the rank rule:
    Preprocessing + Global-Tucker : same preprocessing, tucker_denoise, fixed ranks, no sparse term
    A1 without sparse term        : same preprocessing, tucker_denoise, adaptive ranks, no sparse term

Mixed noise (S4), realization 0, five scenes; about 15–30 min. Needs the
outputs of matched_preprocessing.py and ablation_table.py.

Usage (in mwt_hsi_v10_main.ipynb, after those two scripts):
    >>> %run -i experiments/rank_isolation.py
    ...
    Saved: results_v10/component_analysis/a1_nosparse.csv, rank_isolation.csv
"""
import os
import io
import time
import pickle
import contextlib
import numpy as np
import pandas as pd
import tensorly as tl                      # make sure `tl` is the TensorLy module

SCENARIO, REP = "S4_Mixed", 0
OUT_DIR = os.path.join(OUTPUT_DIR, "component_analysis")
os.makedirs(OUT_DIR, exist_ok=True)
PROG = os.path.join(OUT_DIR, "a1_nosparse_progress.pkl")

if "loaded" not in globals() or len(loaded) < len(DATASETS):
    loaded = phase1_load_datasets(list(DATASETS))      # all five scenes

prog = pickle.load(open(PROG, "rb")) if os.path.exists(PROG) else {}
for ds in loaded:
    if ds in prog:
        continue
    t0 = time.time()
    clean, gt = loaded[ds]["cube"], loaded[ds]["gt"]
    dr = loaded[ds].get("data_range", 1.0)
    noisy = get_noisy_cube(loaded, ds, SCENARIO, REP)
    # A1: no wavelet decomposition (global Tucker), adaptive ranks, sparse term OFF
    rec, info = mwt_hsi_denoise(noisy, n_classes=loaded[ds]["n_classes"],
                                use_multiscale=False, use_sparse=False)
    del noisy
    with contextlib.redirect_stdout(io.StringIO()):
        rmet = restoration_metrics(clean, rec, data_range=dr)
    cmet = classify_dual(rec, gt)
    H, W, B = clean.shape                                  # fixed ranks of the Global-Tucker baseline
    gt_rank = (max(5, min(int(H * 0.3), 30)), max(5, min(int(W * 0.3), 30)), max(5, min(int(B * 0.3), 30)))
    prog[ds] = {"Dataset": ds, **rmet, "OA_spat": cmet["OA_spat"] * 100, "OA_rand": cmet["OA_rand"] * 100,
                "rank_adaptive": tuple(int(x) for x in info["rank"]), "rank_global_tucker": gt_rank,
                "time_sec": time.time() - t0}
    pickle.dump(prog, open(PROG, "wb"))
    print(f"  {ds:12s} PSNR={rmet['PSNR']:6.2f}  OA_spat={cmet['OA_spat'] * 100:6.2f}  "
          f"adaptive ranks={prog[ds]['rank_adaptive']}  fixed={gt_rank}  {time.time() - t0:6.1f} s")

# Preprocessing + Global-Tucker -> A1 without sparse term -> A1 -> A0
res = pd.DataFrame(prog.values()).set_index("Dataset")
m3 = pd.read_csv(os.path.join(OUT_DIR, "matched.csv"))
pgt = m3[(m3.Scenario == SCENARIO) & (m3.Method == "Preproc + Global-Tucker")].set_index("Dataset")
ab = pd.read_csv(os.path.join(OUT_DIR, "ablation.csv"))
a1 = ab[ab.Variant == "A1_no_multiscale"].set_index("Dataset")
a0 = ab[ab.Variant == "A0_full"].set_index("Dataset")
cmp = pd.DataFrame({
    "PSNR_GT_fixed": pgt.PSNR, "PSNR_A1_nosparse": res.PSNR, "PSNR_A1": a1.PSNR, "PSNR_A0": a0.PSNR,
    "OA_GT_fixed": pgt.OA_spat, "OA_A1_nosparse": res.OA_spat, "OA_A1": a1.OA_spat, "OA_A0": a0.OA_spat,
}).dropna()
cmp.loc["Mean"] = cmp.mean()
pd.set_option("display.width", 220)
print("\n=== Preprocessing + Global-Tucker (fixed ranks) -> A1 without sparse term -> A1 -> A0 ===")
print(cmp.round(2).to_string())
m = cmp.loc["Mean"]
print(f"\nAdaptive rank rule only (fixed GT -> A1 without sparse): dPSNR={m.PSNR_A1_nosparse - m.PSNR_GT_fixed:+.2f} dB, "
      f"dOA_spat={m.OA_A1_nosparse - m.OA_GT_fixed:+.2f} pp")
print(f"Sparse term only (A1 without sparse -> A1):              dPSNR={m.PSNR_A1 - m.PSNR_A1_nosparse:+.2f} dB, "
      f"dOA_spat={m.OA_A1 - m.OA_A1_nosparse:+.2f} pp")
res.to_csv(os.path.join(OUT_DIR, "a1_nosparse.csv"))
cmp.to_csv(os.path.join(OUT_DIR, "rank_isolation.csv"))
print(f"\nSaved: {OUT_DIR}/a1_nosparse.csv, rank_isolation.csv")

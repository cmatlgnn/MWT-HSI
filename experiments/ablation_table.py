# -*- coding: utf-8 -*-
"""A0–A6 ablation table with the configuration of every variant (Table 5, Table S6).

Reads the ablation results that the main notebook stores in the
`rows_ablation` checkpoint; computes nothing new and takes a few seconds.

Usage (in mwt_hsi_v10_main.ipynb, after its cells have run):
    >>> %run -i experiments/ablation_table.py
    ...
    Saved: results_v10/component_analysis/ablation.csv
"""
import os
import numpy as np
import pandas as pd

OUT_DIR = os.path.join(OUTPUT_DIR, "component_analysis")
os.makedirs(OUT_DIR, exist_ok=True)

rows_abl = globals().get("rows_ablation") or ckpt_load("rows_ablation", {})
print("Ablation rows:", len(rows_abl))           # 5 scenes x 7 variants = 35 expected

# Configuration of every variant (ABLATIONS in the main notebook)
CONFIG = {
    "A0_full":          dict(prefilter="gated", destripe="gated", decomposition=f"DWT {WAVELET_FAMILY}, L=1",
                             ranks="adaptive", sparse="yes", note="full model"),
    "A1_no_multiscale": dict(prefilter="gated", destripe="gated", decomposition="none (global Tucker on the cube)",
                             ranks="adaptive", sparse="yes", note="no wavelet decomposition"),
    "A2_fixed_rank4":   dict(prefilter="gated", destripe="gated", decomposition=f"DWT {WAVELET_FAMILY}, L=1",
                             ranks="fixed (4,4,4)", sparse="yes", note="non-adaptive ranks"),
    "A3_no_sparse":     dict(prefilter="gated", destripe="gated", decomposition=f"DWT {WAVELET_FAMILY}, L=1",
                             ranks="adaptive", sparse="no", note="no sparse term"),
    "A4_no_prefilter":  dict(prefilter="off", destripe="gated", decomposition=f"DWT {WAVELET_FAMILY}, L=1",
                             ranks="adaptive", sparse="yes", note="no impulse pre-filter"),
    "A5_level2":        dict(prefilter="gated", destripe="gated", decomposition=f"DWT {WAVELET_FAMILY}, L=2",
                             ranks="adaptive", sparse="yes", note="two-level decomposition"),
    "A6_no_destripe":   dict(prefilter="gated", destripe="off", decomposition=f"DWT {WAVELET_FAMILY}, L=1",
                             ranks="adaptive", sparse="yes", note="no destriping"),
}

recs = []
for (ds, a), r in rows_abl.items():
    recs.append({"Variant": a, "Dataset": ds, **CONFIG.get(a, {}),
                 "PSNR": r["PSNR"], "SSIM": r["SSIM"], "SAM": r["SAM"],
                 "OA_spat": r["OA_spat"] * 100, "OA_rand": r["OA_rand"] * 100,
                 "time_sec": r["time_sec"]})
abl = pd.DataFrame(recs)
abl.to_csv(os.path.join(OUT_DIR, "ablation.csv"), index=False)

# Check: A0 must equal MWT-HSI of the main run (S4, realization 0)
print("\n=== Check: A0 minus MWT-HSI of the main run (S4_Mixed, rep 0) ===")
for ds in abl.Dataset.unique():
    a0 = abl[(abl.Dataset == ds) & (abl.Variant == "A0_full")]
    m = rows_main.get((ds, "S4_Mixed", 0, "MWT-HSI"))
    if len(a0) and m:
        print(f"  {ds:12s} dPSNR={a0.PSNR.iloc[0] - m['PSNR']:+.4f}  "
              f"dOA_spat={a0.OA_spat.iloc[0] - m['OA_spat'] * 100:+.4f}")

# Mean over scenes and difference to A0
order = list(CONFIG)
mean = abl.groupby("Variant")[["PSNR", "SSIM", "SAM", "OA_spat", "OA_rand", "time_sec"]].mean().reindex(order)
a0 = mean.loc["A0_full"]
mean["dPSNR_vs_A0"] = mean.PSNR - a0.PSNR
mean["dOA_spat_vs_A0"] = mean.OA_spat - a0.OA_spat
cfg = pd.DataFrame(CONFIG).T[["prefilter", "destripe", "decomposition", "ranks", "sparse"]]
pd.set_option("display.width", 250)
print("\n=== A0–A6: configuration ===")
print(cfg.to_string())
print("\n=== A0–A6: mean over scenes (S4_Mixed, rep 0) ===")
print(mean.round(3).to_string())
print("\n=== OA_spat (%) — variant x scene ===")
print(abl.pivot(index="Variant", columns="Dataset", values="OA_spat").reindex(order).round(2).to_string())
print("\n=== PSNR (dB) — variant x scene ===")
print(abl.pivot(index="Variant", columns="Dataset", values="PSNR").reindex(order).round(2).to_string())
print(f"\nSaved: {OUT_DIR}/ablation.csv")

"""Complete missing results of the internal methods and rebuild the derived CSV files.

The main loop writes the band-wise PSNR of a method only in the run in which
that method is actually computed. If the table rows of a scenario already
existed from an earlier run, a resumed run skips those methods, and their
band-wise PSNR never reaches the `rows_main_bands` checkpoint (and therefore
`bandpsnr_v10.csv`, the source of Fig. 2).

This script loads every definition of the main notebook, computes each missing
(dataset, scenario, realization, method) entry of the internal methods with the
same code path as the main loop, adds it to the checkpoints, and rewrites the
CSV files that the tables and figures read.

  * Internal methods: Noisy, Gaussian, Wavelet-soft, Global-Tucker, LRTA,
                      BM3D-bandwise (if bm3d is installed), MWT-HSI -> this script
  * External methods: NGMeet, LRTDTV, QRNN3D -> evaluate_external.py

Usage (from the folder that holds results_v10/ and mwt_hsi_v10_main.ipynb):
    $ python external/fill_missing_results.py

It only adds missing entries, never changes an existing one, saves the
checkpoint after every addition, and computes every metric with the functions
of the main notebook.
"""

import os
import json
import numpy as np
import pandas as pd

NB_PATH = "mwt_hsi_v10_main.ipynb"
TAG = "v10"

# Methods shown in the band-wise PSNR figure (for the completeness report)
FIGURE_SHOW = ["Noisy", "Gaussian", "Global-Tucker", "BM3D-bandwise",
               "NGMeet", "LRTDTV", "QRNN3D", "MWT-HSI"]
EXTERNAL = {"NGMeet", "LRTDTV", "QRNN3D"}


def load_notebook_defs(path=NB_PATH):
    """Execute the code cells of the main notebook (except %pip and the Main cell).

    Only functions and settings are defined; no experiment is run.
    """
    g = {"__name__": "fill_missing_results"}
    nb = json.load(open(path, encoding="utf-8"))
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
        if src.lstrip().startswith("%pip") or "MAIN — fully resumable" in src:
            continue
        exec(src, g)
    return g


def main():
    g = load_notebook_defs()

    OUTPUT_DIR = g["OUTPUT_DIR"]
    NOISY_DIR = g["NOISY_EXPORT_DIR"]
    NOISE_SCENARIOS = g["NOISE_SCENARIOS"]
    MAIN_METHODS = g["MAIN_METHODS"]                 # BASELINES + ["MWT-HSI"]
    BASELINE_MAX_REPS = g["BASELINE_MAX_REPS"]
    N_NOISE_REPS = g["N_NOISE_REPS"]
    BASELINES = g["BASELINES"]
    DATASETS = g["DATASETS"]
    DATASET_DIR = g["DATASET_DIR"]
    loadmat = g["loadmat"]
    BM_NAME = g.get("BM_NAME")

    print("=" * 72)
    print("Internal methods (this script):", MAIN_METHODS)
    print("BM baseline                   :", BM_NAME or "NONE (bm3d not installed)")
    print("=" * 72)
    if BM_NAME is None:
        print("WARNING: bm3d is not installed, so BM3D-bandwise cannot be computed:  pip install bm3d")

    # Load the scenes that are on disk, with the pipeline's own loader
    avail = [n for n in DATASETS
             if os.path.exists(os.path.join(DATASET_DIR, DATASETS[n]["cube"]))
             and os.path.exists(os.path.join(DATASET_DIR, DATASETS[n]["gt"]))]
    if not avail:
        raise SystemExit("No scene found under Dataset/.")
    loaded = g["phase1_load_datasets"](avail)

    rows = g["ckpt_load"]("rows_main", {})
    bands = g["ckpt_load"]("rows_main_bands", {})

    def get_noisy(name, sc, rep):
        """Exported noisy cube (identical to the one the external methods read); regenerated if absent."""
        p = os.path.join(NOISY_DIR, f"{name}_{sc}_rep{rep}.mat")
        if os.path.exists(p):
            return np.asarray(loadmat(p)["noisy"], dtype=np.float64)
        return g["get_noisy_cube"](loaded, name, sc, rep)

    # 1) Report what is missing
    print("\n" + "=" * 72)
    print("MISSING ENTRIES (internal methods), before filling")
    print("=" * 72)
    miss_band, miss_row = [], []
    for name in loaded:
        for sc in NOISE_SCENARIOS:
            for rep in range(N_NOISE_REPS):
                for m in MAIN_METHODS:
                    if rep >= BASELINE_MAX_REPS.get(m, N_NOISE_REPS):
                        continue
                    if (name, sc, rep, m) not in rows:
                        miss_row.append((name, sc, rep, m))
                    if rep == 0 and (name, sc, m) not in bands:
                        miss_band.append((name, sc, m))
    print(f"  Missing band-wise PSNR (rep 0): {len(miss_band)}")
    for k in miss_band:
        print("     band missing:", k)
    print(f"  Missing table rows            : {len(miss_row)}")
    for k in miss_row[:40]:
        print("     row missing :", k)
    if len(miss_row) > 40:
        print(f"     ... (+{len(miss_row) - 40} more rows)")
    if not miss_band and not miss_row:
        print("  -> Nothing missing for the internal methods (the derived CSV files are still rewritten).")

    # 2) Fill the missing entries with the code path of the main loop
    print("\n" + "=" * 72)
    print("FILLING")
    print("=" * 72)
    n_row_new = n_band_new = 0
    for name in loaded:
        clean, gt = loaded[name]["cube"], loaded[name]["gt"]
        dr = loaded[name].get("data_range", 1.0)
        ncls = loaded[name]["n_classes"]
        for sc in NOISE_SCENARIOS:
            for rep in range(N_NOISE_REPS):
                cand = [m for m in MAIN_METHODS if rep < BASELINE_MAX_REPS.get(m, N_NOISE_REPS)]
                need_row = [m for m in cand if (name, sc, rep, m) not in rows]
                need_band = [m for m in cand if rep == 0 and (name, sc, m) not in bands]
                todo = [m for m in cand if m in set(need_row) | set(need_band)]
                if not todo:
                    continue
                noisy = get_noisy(name, sc, rep)
                for m in todo:
                    if m == "MWT-HSI":                 # one restoration serves the row and the band curve
                        rec, _ = g["mwt_hsi_denoise"](noisy, n_classes=ncls)
                    else:
                        rec = BASELINES[m](noisy)
                    what = []
                    if (name, sc, rep, m) not in rows:
                        rmet = g["restoration_metrics"](clean, rec, data_range=dr)
                        cmet = g["classify_dual"](rec, gt)
                        rows[(name, sc, rep, m)] = {"Dataset": name, "Scenario": sc, "Rep": rep, "Method": m,
                                                    **rmet, **cmet, "time_sec": float("nan")}
                        g["ckpt_save"]("rows_main", rows)
                        n_row_new += 1
                        what.append(f"row(PSNR={rmet['PSNR']:.2f}, OA_spat={cmet['OA_spat'] * 100:.1f}%)")
                    if rep == 0 and (name, sc, m) not in bands:
                        bands[(name, sc, m)] = g["psnr_per_band"](clean, rec, dr)
                        g["ckpt_save"]("rows_main_bands", bands)
                        n_band_new += 1
                        what.append(f"band(mean={np.nanmean(bands[(name, sc, m)]):.2f})")
                    print(f"  + {name:12s} {sc:14s} rep{rep} {m:14s} | " + " ".join(what))
                del noisy

    print(f"\n  New table rows      : {n_row_new}")
    print(f"  New band-wise curves: {n_band_new}")

    # 3) Rewrite the derived CSV files (sources of the figures and tables)
    print("\n" + "=" * 72)
    print("DERIVED CSV FILES")
    print("=" * 72)
    recs = []                                           # bandpsnr_v10.csv, long format, 1-based band
    for (ds_b, sc_b, m_b), vec in bands.items():
        for bi, val in enumerate(np.asarray(vec).ravel(), start=1):
            recs.append({"Dataset": ds_b, "Scenario": sc_b, "Method": m_b, "Band": bi, "PSNR": float(val)})
    p = os.path.join(OUTPUT_DIR, f"bandpsnr_{TAG}.csv")
    pd.DataFrame(recs).to_csv(p, index=False)
    print(f"  {p}  ({len(bands)} curves)")

    df = pd.DataFrame(list(rows.values()))             # every row; the tables read this file
    p = os.path.join(OUTPUT_DIR, f"mwt_hsi_all_results_{TAG}.csv")
    df.to_csv(p, index=False)
    print(f"  {p}  ({len(df)} rows)")

    for metric in ["PSNR", "SSIM", "SAM", "OA_rand", "OA_spat"]:   # scene x scenario means per method
        if metric in df.columns:
            pv = df.pivot_table(values=metric, index=["Dataset", "Scenario"], columns="Method", aggfunc="mean")
            p = os.path.join(OUTPUT_DIR, f"pivot_{metric}_{TAG}.csv")
            pv.to_csv(p)
            print(f"  {p}")

    # 4) Completeness of the band-wise PSNR curves shown in the figure
    print("\n" + "=" * 72)
    print("COMPLETENESS (band-wise PSNR, methods shown in the figure)")
    print("=" * 72)
    present = set(bands)
    all_ok = True
    for name in loaded:
        for sc in NOISE_SCENARIOS:
            have = [m for m in FIGURE_SHOW if (name, sc, m) in present]
            missing = [m for m in FIGURE_SHOW if (name, sc, m) not in present]
            line = f"  {'OK  ' if not missing else 'MISS'} {name:12s} {sc:14s} | {len(have)}/{len(FIGURE_SHOW)}"
            if missing:
                all_ok = False
                int_m = [m for m in missing if m not in EXTERNAL]
                ext_m = [m for m in missing if m in EXTERNAL]
                if int_m:
                    line += f"  | internal missing: {int_m}"
                if ext_m:
                    line += f"  | external missing (evaluate_external.py): {ext_m}"
            print(line)

    print("\n" + "=" * 72)
    if all_ok:
        print("OK: every scene and scenario has all methods of the figure.")
    else:
        print("ATTENTION: some rows above are marked MISS.")
        print("  - 'internal missing': run this script again (e.g. after installing bm3d).")
        print("  - 'external missing': run run_external_methods.m / run_qrnn3d.py, then evaluate_external.py.")
    print("Next: re-run the figure cells of mwt_hsi_v10_paper_figs.ipynb.")
    print("=" * 72)


if __name__ == "__main__":
    main()

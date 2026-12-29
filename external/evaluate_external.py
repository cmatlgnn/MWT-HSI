"""
evaluate_external.py — score NGMeet / LRTDTV outputs and merge them into
the checkpoints so Phases 8-11 include them automatically.

Run from the folder that contains results_v10/ and mwt_hsi_v10_main.ipynb,
AFTER run_external_methods.m has produced files under results_v10/external/:

    python external/evaluate_external.py

For every  {Method}_{Dataset}_{Scenario}_rep{r}.mat  (variable 'denoised',
optional 'time_sec') it computes PSNR/SSIM/SAM + dual-protocol
classification with the SAME functions as the main pipeline (loaded
directly from the notebook — zero code duplication), then writes the row
into results_v10/checkpoints/rows_main.pkl (and band-wise PSNR for rep 0).

Then simply re-run the notebook's Main cell: Wilcoxon tests, pivots,
plots and band-wise figures will include NGMeet/LRTDTV. Already-scored
files are skipped, so the script is resume-safe too.
"""

import glob
import json
import os
import re

import numpy as np
from scipy.io import loadmat

NB_PATH = "mwt_hsi_v10_main.ipynb"
EXTERNAL_DIR = os.path.join("results_v10", "external")


def load_notebook_defs(path=NB_PATH):
    g = {"__name__": "evaluate_external"}
    nb = json.load(open(path, encoding="utf-8"))
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = cell["source"]
        if isinstance(src, list):
            src = "".join(src)
        if src.lstrip().startswith("%pip") or "MAIN — fully resumable" in src:
            continue
        exec(src, g)
    return g


def parse_filename(fname, dataset_names):
    """'{Method}_{Dataset}_{Scenario}_rep{r}.mat' — scenario may contain
    underscores, so split on the known dataset name."""
    stem = os.path.basename(fname)[:-4]
    m = re.match(r"^(.*)_rep(\d+)$", stem)
    if not m:
        return None
    left, rep = m.group(1), int(m.group(2))
    for ds in dataset_names:
        marker = f"_{ds}_"
        if marker in left:
            method = left.split(marker)[0]
            scenario = left.split(marker)[1]
            return method, ds, scenario, rep
    return None


def main():
    g = load_notebook_defs()
    files = sorted(glob.glob(os.path.join(EXTERNAL_DIR, "*.mat")))
    if not files:
        raise SystemExit(f"No .mat files found under {EXTERNAL_DIR} — run "
                         f"run_external_methods.m first.")

    parsed = []
    for f in files:
        p = parse_filename(f, list(g["DATASETS"].keys()))
        if p is None:
            print(f"  WARNING: unrecognized filename, skipped: {f}")
            continue
        parsed.append((f, *p))
    if not parsed:
        raise SystemExit("No parseable external result files.")

    needed = sorted({ds for _, _, ds, _, _ in parsed})
    loaded = g["phase1_load_datasets"](needed)

    rows = g["ckpt_load"]("rows_main", {})
    bands = g["ckpt_load"]("rows_main_bands", {})
    n_new = 0

    for f, method, ds, sc, rep in parsed:
        key = (ds, sc, rep, method)
        if key in rows:
            print(f"  skip (already scored): {method} {ds} {sc} rep{rep}")
            continue
        if ds not in loaded or sc not in g["NOISE_SCENARIOS"]:
            print(f"  WARNING: unknown dataset/scenario, skipped: {f}")
            continue

        mat = g.get("_loadmat_any", loadmat)(f)
        if "denoised" not in mat:
            print(f"  WARNING: no 'denoised' variable, skipped: {f}")
            continue
        rec = mat["denoised"].astype(np.float64)
        if rec.max() > 1.5:                     # 0-255 scale safety net
            rec = rec / 255.0
        rec = np.clip(rec, 0.0, 1.0)

        clean = loaded[ds]["cube"]
        gt = loaded[ds]["gt"]
        if rec.shape != clean.shape:
            print(f"  WARNING: shape mismatch {rec.shape} vs {clean.shape}, "
                  f"skipped: {f}")
            continue

        dt = float(np.squeeze(mat["time_sec"])) if "time_sec" in mat else np.nan
        rmet = g["restoration_metrics"](clean, rec,
                                        data_range=loaded[ds]["data_range"])
        cmet = g["classify_dual"](rec, gt)
        rows[key] = {"Dataset": ds, "Scenario": sc, "Rep": rep,
                     "Method": method, **rmet, **cmet, "time_sec": dt}
        g["ckpt_save"]("rows_main", rows)
        if rep == 0:
            bands[(ds, sc, method)] = g["psnr_per_band"](
                clean, rec, loaded[ds]["data_range"])
            g["ckpt_save"]("rows_main_bands", bands)
        n_new += 1
        print(f"  {method:8s} {ds:12s} {sc:14s} rep{rep} | "
              f"PSNR={rmet['PSNR']:5.2f} SAM={rmet['SAM']:5.2f} "
              f"OA_spat={cmet['OA_spat']*100:5.2f}% "
              f"OA_rand={cmet['OA_rand']*100:5.2f}%")

    print(f"\n{n_new} new external rows merged into rows_main.")
    print("Now re-run the Main cell of mwt_hsi_v10_main.ipynb — statistics, "
          "pivots, plots and band-wise figures will include these methods.")


if __name__ == "__main__":
    main()

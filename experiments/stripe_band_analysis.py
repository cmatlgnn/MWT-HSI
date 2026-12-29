"""PSNR loss on the stripe-injected bands (Section 5, Gaussian and stripe noise S3).

Reproduces the stripe-injected bands of Salinas / S3 / realization 0 with the
same random-number sequence as the noise simulation, and reports for every
method the mean band-wise PSNR on the stripe-free and on the stripe-injected
bands, and the difference between them.

Usage (from the folder that holds results_v10/ and mwt_hsi_v10_main.ipynb):
    $ python experiments/stripe_band_analysis.py
    Salinas S3_Gauss_Str rep0: B=204, stripe-injected bands = 40 (20%)
    Method            clean_dB  stripe_dB    drop_dB
    MWT-HSI              33.60      25.46       8.15
    ...
"""
import os
import json
import numpy as np
import pandas as pd

NB_PATH = "mwt_hsi_v10_main.ipynb"
DS, SC, REP = "Salinas", "S3_Gauss_Str", 0
FOCUS = ["MWT-HSI", "LRTDTV", "NGMeet", "QRNN3D", "BM3D-bandwise"]    # printed first


def load_notebook_defs(path=NB_PATH):
    """Execute the code cells of the main notebook (except the long main run) and return their namespace."""
    g = {"__name__": "stripe_analysis"}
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
    loaded = g["phase1_load_datasets"]([DS])
    B = loaded[DS]["B"]

    # Capture the stripe bands: wrap add_stripe_noise, then call get_noisy_cube,
    # so that the random-number sequence is exactly that of the noise simulation.
    captured = {}

    def wrapped_stripe(cube, frac_bands, rng, strength=0.15):
        H, W, Bb = cube.shape
        n_b = max(1, int(frac_bands * Bb))
        chosen = rng.choice(Bb, size=n_b, replace=False)       # same call as add_stripe_noise
        captured["bands0"] = np.sort(chosen)                    # 0-based
        noisy = cube.copy()
        for b in chosen:                                        # consume the generator identically
            noisy[:, :, b] = noisy[:, :, b] + rng.normal(0.0, strength, size=(1, W))
        return noisy

    orig_stripe = g["add_stripe_noise"]
    g["add_stripe_noise"] = wrapped_stripe
    _ = g["get_noisy_cube"](loaded, DS, SC, REP)
    g["add_stripe_noise"] = orig_stripe

    stripe0 = captured["bands0"]
    stripe_set = set(int(b) for b in stripe0)
    clean_idx = np.array([b for b in range(B) if b not in stripe_set])
    print(f"{DS} {SC} rep{REP}: B={B}, stripe-injected bands = {len(stripe0)} "
          f"({100 * len(stripe0) / B:.0f}%)")
    print("Stripe-injected bands (1-based):", list(stripe0 + 1))

    # Band-wise PSNR curves, the same source as Fig. 2
    bdf = pd.read_csv(os.path.join(g["OUTPUT_DIR"], "bandpsnr_v10.csv"))
    sub = bdf[(bdf.Dataset == DS) & (bdf.Scenario == SC)]
    curves = {m: grp.sort_values("Band")["PSNR"].to_numpy() for m, grp in sub.groupby("Method")}

    print("\n%-16s %10s %10s %10s" % ("Method", "clean_dB", "stripe_dB", "drop_dB"))
    print("-" * 50)
    order = [m for m in FOCUS if m in curves] + sorted(m for m in curves if m not in FOCUS)
    for m in order:
        v = curves[m]
        if len(v) != B:
            continue
        c = float(np.nanmean(v[clean_idx]))
        s = float(np.nanmean(v[stripe0]))
        print("%-16s %10.2f %10.2f %10.2f" % (m, c, s, c - s))


if __name__ == "__main__":
    main()

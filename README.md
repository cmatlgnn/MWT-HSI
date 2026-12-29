# MWT-HSI

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25767101.svg)]
(https://doi.org/10.5281/zenodo.25767101)

Code, configuration and split masks for the paper

> C. Atılgan, *MWT-HSI: A Training-Free Wavelet-Tucker Baseline for Hyperspectral Image Denoising under Leakage-Aware Evaluation*, Signal, Image and Video Processing (submitted).

MWT-HSI is a training-free, CPU-only denoiser for hyperspectral images: a gated 3 × 3 median pre-filter, gated wavelet–Fourier destriping, a single-level db4 DWT and adaptive per-subband Tucker (HOOI) filtering. The repository also contains the evaluation code for the two classification protocols compared in the paper (random pixel split and spatially blocked split with a 4-px guard band).

## Contents

| Path | What it holds |
|---|---|
| `mwt_hsi_v10_main.ipynb` | The full pipeline: data loading, noise simulation, MWT-HSI, baselines, both classification protocols, ablation A0–A6, band-wise PSNR, sensitivity (Table S1). Writes `results_v10/`. |
| `mwt_hsi_v10_paper_figs.ipynb` | Draws every figure of the paper and the supplementary material into `figures/` (PDF, PNG and TIFF), under the file names used in the manuscript. |
| `external/` | External methods on the same exported noisy cubes (`run_external_methods.m` for NGMeet and LRTDTV, `run_qrnn3d.py` for QRNN3D), their scoring (`evaluate_external.py`), and `fill_missing_results.py`, which completes missing internal results and rewrites the derived CSV files. |
| `experiments/` | Further experiments of the paper: protocol controls, guard-band sweep, ablation table, matched-preprocessing control, rank isolation, classification maps, stripe-band analysis, configuration and split export. |
| `config/` | `config.json` (every setting, also listed in Table S11), `datasets.json` (shapes, class counts, MD5 checksums), `noise_snr.csv` (input SNR of all 90 noisy realizations), `versions.json` (software versions). |
| `splits/` | Training/test masks of all splits, as `.npz` and `.mat` (see below). |
| `Dataset/` | Place the scene files here (not redistributed; see `Dataset/README.md`). |

## Requirements

Python 3.13 with the packages in `requirements.txt` (`pip install -r requirements.txt`). `torch` is needed only for QRNN3D. NGMeet and LRTDTV run in MATLAB with their official implementations, which are not redistributed here (`external/run_external_methods.m` says where to get them).

## Reproducing the results

Run everything from the repository folder.

1. **Data.** Put the ten `.mat` files listed in `Dataset/README.md` into `Dataset/` and check their MD5 checksums against `config/datasets.json`.
2. **Main pipeline.** Open `mwt_hsi_v10_main.ipynb` and run all cells. It exports every noisy cube once to `results_v10/noisy_cubes/` (float32 `.mat`); all methods read these files. Long runs are checkpointed and can be resumed.
3. **External methods.** Clone the official NGMeet and LRTDTV code (links in `external/run_external_methods.m`), adjust its two `addpath` lines and run it in MATLAB from the repository folder (NGMeet ParSetH; LRTDTV τ = 1, λ = 10, ranks [0.8M, 0.8N, 10]). Run `python external/run_qrnn3d.py` for QRNN3D (released pretrained complex-noise model, no retraining). Then run `python external/evaluate_external.py` and `python external/fill_missing_results.py`, and re-run the *Main* cell of the notebook.
4. **Further experiments.** In the main notebook, after the pipeline has run, execute the scripts in `experiments/` with `%run -i experiments/<file>.py` (`stripe_band_analysis.py` runs on its own: `python experiments/stripe_band_analysis.py`). Their outputs go to `results_v10/protocol_controls/`, `results_v10/component_analysis/` and `results_v10/classification_maps/`.
5. **Figures.** Run `mwt_hsi_v10_paper_figs.ipynb`: first the SETUP cell, then any figure cell.

| Paper item | Produced by |
|---|---|
| Tables 1–4, Table S1 | `mwt_hsi_v10_main.ipynb` |
| Figs. 1–3, Figs. S1–S4 | `mwt_hsi_v10_paper_figs.ipynb` (Fig. 3 calls `experiments/classification_maps.py`; Fig. S4 reads the output of `experiments/protocol_controls.py`) |
| Table 5 (A0–A6) | main notebook (ablation), `experiments/ablation_table.py` |
| Table 6 (source of the gains), Tables S7–S10 | `experiments/matched_preprocessing.py`, then `experiments/rank_isolation.py` |
| Stripe-band PSNR loss (Section 5) | `experiments/stripe_band_analysis.py` |
| Tables S2–S5 and the data of Fig. S4 (protocol controls) | `experiments/guard_band_sweep.py`, `experiments/protocol_controls.py` |
| Table S11, `config/`, `splits/` | `experiments/export_config_and_splits.py` |

## Noise simulation (summary)

Each scene is min–max normalized to [0, 1] with one global minimum and maximum. Components are applied in the order Gaussian -> impulse -> stripe, then clipped to [0, 1].

| Scenario | Gaussian σ | Impulse (salt-and-pepper) | Stripes |
|---|---|---|---|
| S1 | 0.05, 0.10, 0.20 | — | — |
| S2 | 0.10 | 20% of voxels (half 0, half 1) | — |
| S3 | 0.10 | — | 20% of bands; per-column offset ~ N(0, 0.15²) |
| S4 | 0.10 | 20% of voxels (half 0, half 1) | 20% of bands; per-column offset ~ N(0, 0.15²) |

Every realization has its own generator, `numpy.random.default_rng([42, d, s, k])`, with scene index `d` (Indian Pines 0, Salinas 1, Pavia University 2, Botswana 3, Houston 2013 4), scenario index `s` (S1 σ = 0.05, 0.10, 0.20, S2, S3, S4 -> 0–5) and realization `k` (0–2).

## Split masks

`splits/<scene>_splits.npz` and `.mat` each hold two `uint8` arrays of shape (5, H, W):

- `block`: spatially blocked splits (25 × 25 blocks, 10% of labelled blocks for training, one block added for any missing class, 4-px guard band by binary dilation with a 3 × 3 cross); generator `default_rng(42 + 1000 + r)`.
- `random`: stratified random splits (10% of labelled pixels for training); `train_test_split(..., random_state = 42 + r)`.

Index `r = 0–4` is the split repeat. Codes: `0` = not used (unlabelled or inside the guard band), `1` = training pixel, `2` = test pixel. Classifier for both protocols: scikit-learn `SVC(kernel="rbf", C=100, gamma="scale")`, with `StandardScaler` fitted on the training pixels only.

## Citation

If you use this code, please cite the paper above (see also `CITATION.cff`).

## License

MIT (see `LICENSE`). The benchmark scenes keep the terms of their original providers.

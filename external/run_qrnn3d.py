"""
run_qrnn3d.py — zero-shot QRNN3D inference on the exported noisy cubes.
Python twin of run_external_methods.m; outputs land in the same
results_v10/external/ format, so `evaluate_external.py` scores them
without any change.

SETUP (once):
    1) git clone https://github.com/Vandermode/QRNN3D
    2) Download the pretrained models from the OneDrive link in the
       repo README and place the COMPLEX model exactly as the README
       says:  QRNN3D/checkpoints/qrnn3d/complex/model_epoch_100_159904.pth
       (the gauss model is not needed).
    3) pip install torch  (CUDA build strongly recommended)
    4) Adjust QRNN3D_REPO / CHECKPOINT below, then run from the folder
       that contains results_v10/:

           python external/run_qrnn3d.py

Zero-shot use: the official pretrained complex-noise model is applied
WITHOUT any retraining or fine-tuning, matching the training-free
deployment setting of MWT-HSI.

Resume-safe: existing outputs are skipped.
"""

import os
import sys
import time
import glob

import numpy as np
from scipy.io import loadmat, savemat

# ====================================================================
# CONFIG — adjust these three lines
# ====================================================================
QRNN3D_REPO = "QRNN3D"                                   # path to the cloned repo
CHECKPOINT  = os.path.join(QRNN3D_REPO, "checkpoints", "qrnn3d",
                           "complex", "model_epoch_100_159904.pth")
# ^ official pretrained complex-noise model listed in the QRNN3D README; place it
#   in the repository's own layout: checkpoints/qrnn3d/complex/
OUTPUT_IS_RESIDUAL = False   # !! CHECK: set True if the repo's net predicts the
                             #    NOISE residual instead of the clean cube
                             #    (compare one output against the noisy input:
                             #    if PSNR of `net(x)` vs clean is terrible but
                             #    `x - net(x)` is good, flip this flag).

DATASETS  = ["IndianPines", "PaviaU", "Salinas", "Botswana", "Houston13"]
SCENARIOS = ["S1_G05", "S1_G10", "S1_G20",
             "S2_Gauss_Imp", "S3_Gauss_Str", "S4_Mixed"]
REPS = [0, 1, 2] 

NOISY_DIR = os.path.join("results_v10", "noisy_cubes")
OUT_DIR   = os.path.join("results_v10", "external")

# Spatial tiling for GPU memory (None disables). 3-D convs over ~200 bands
# on a 610x340 scene can exceed 8-12 GB without tiling.
TILE    = 256
OVERLAP = 32
# ====================================================================

import torch  # noqa: E402


def build_model(device):
    """Instantiate QRNN3D and load the pretrained checkpoint.

    The repo's models/__init__.py also imports training-only modules
    (memnet -> utility -> torchvision/lmdb/caffe). We only need the
    qrnn3d architecture (verified: models/qrnn/* imports torch only),
    so we pre-register harmless stub modules for the training-time
    dependencies. This avoids the 'torchvision::nms does not exist'
    crash caused by torch/torchvision version mismatches and removes
    the need to install torchvision/caffe/lmdb at all."""
    import types

    class _Stub(types.ModuleType):
        def __getattr__(self, name):
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)    # behave like a normal module
            def _dummy(*a, **k):              # any other attribute -> dummy
                raise RuntimeError(
                    f"stubbed training-only module used: {self.__name__}.{name}")
            return _dummy

    for mod in ["utility", "torchvision", "caffe", "lmdb", "tensorboardX"]:
        sys.modules.setdefault(mod, _Stub(mod))

    sys.path.insert(0, QRNN3D_REPO)
    from models import qrnn3d                 # repo: models/__init__.py
    net = qrnn3d()
    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    state = ckpt.get("net", ckpt.get("state_dict", ckpt))
    state = { (k[7:] if k.startswith("module.") else k): v
              for k, v in state.items() }
    net.load_state_dict(state)
    net.to(device).eval()
    return net


@torch.no_grad()
def _infer_patch(net, patch, device):
    """patch: (h, w, B) float in [0,1] -> denoised (h, w, B).
    QRNNREDC3D downsamples the spatial dims twice, so H and W must be
    multiples of 4; otherwise the decoder skip-connections mismatch
    (e.g. 'size of tensor a (36) must match b (35)'). We replicate-pad
    to the next multiple of 4 and crop the output back."""
    x = torch.from_numpy(patch.transpose(2, 0, 1)).float()[None, None]  # 1,1,B,h,w
    x = x.to(device)
    _, _, _, H, W = x.shape
    ph, pw = (-H) % 4, (-W) % 4
    if ph or pw:
        x = torch.nn.functional.pad(x, (0, pw, 0, ph, 0, 0), mode="replicate")
    y = net(x)
    if OUTPUT_IS_RESIDUAL:
        y = x - y
    y = y[..., :H, :W]
    return y[0, 0].clamp(0, 1).cpu().numpy().transpose(1, 2, 0)


@torch.no_grad()
def infer_cube(net, cube, device, tile=TILE, overlap=OVERLAP):
    H, W, B = cube.shape
    if tile is None or (H <= tile and W <= tile):
        return _infer_patch(net, cube, device)

    # overlapped tiling with linear blending weights
    step = tile - overlap
    out = np.zeros_like(cube)
    wsum = np.zeros((H, W, 1))
    ramp = np.minimum(np.arange(1, tile + 1), overlap) / overlap
    w1d = np.minimum(ramp, ramp[::-1])                 # trapezoid weights
    w2d = np.outer(w1d, w1d)[:, :, None]
    ys = list(range(0, max(H - tile, 0) + 1, step)) or [0]
    xs = list(range(0, max(W - tile, 0) + 1, step)) or [0]
    if ys[-1] + tile < H: ys.append(H - tile)
    if xs[-1] + tile < W: xs.append(W - tile)
    for y0 in ys:
        for x0 in xs:
            y1, x1 = min(y0 + tile, H), min(x0 + tile, W)
            patch = cube[y0:y1, x0:x1, :]
            den = _infer_patch(net, patch, device)
            w = w2d[:y1 - y0, :x1 - x0, :]
            out[y0:y1, x0:x1, :] += den * w
            wsum[y0:y1, x0:x1, :] += w
    return out / np.maximum(wsum, 1e-8)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("WARNING: CUDA not available — running on CPU will be very slow "
              "(possibly hours per cube).")
    print(f"Device: {device}")
    net = build_model(device)

    for ds in DATASETS:
        for sc in SCENARIOS:
            for rep in REPS:
                out_file = os.path.join(
                    OUT_DIR, f"QRNN3D_{ds}_{sc}_rep{rep}.mat")
                if os.path.exists(out_file):
                    print(f"skip (exists): {out_file}")     # existing outputs are skipped
                    continue
                in_file = os.path.join(NOISY_DIR, f"{ds}_{sc}_rep{rep}.mat")
                if not os.path.exists(in_file):
                    print(f"MISSING noisy cube: {in_file}")
                    continue
                noisy = loadmat(in_file)["noisy"].astype(np.float32)
                print(f"QRNN3D | {ds} {sc} rep{rep} | shape={noisy.shape} ... ",
                      end="", flush=True)
                t0 = time.time()
                try:
                    den = infer_cube(net, noisy, device)
                except RuntimeError as e:
                    print(f"FAILED ({e}) — try reducing TILE")
                    continue
                dt = time.time() - t0
                savemat(out_file,
                        {"denoised": np.clip(den, 0, 1).astype(np.float32),
                         "time_sec": dt})
                print(f"done in {dt:.1f}s -> {out_file}")

    n = len(glob.glob(os.path.join(OUT_DIR, "QRNN3D_*.mat")))
    print(f"\n{n} QRNN3D outputs ready. Now run:  python external/evaluate_external.py")


if __name__ == "__main__":
    main()

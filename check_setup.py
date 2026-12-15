#!/usr/bin/env python3
"""
check_setup.py - verify that the starter kit works on this computer.

  python check_setup.py

Checks the Python version and every package, then runs a small end-to-end test:
make a scar, save it losslessly, read it back, and score a reconstruction.
Everything happens in a temporary folder; nothing in the kit is changed.
"""
import importlib
import sys
import tempfile
from pathlib import Path

OK, FAIL, WARN = "  [ok]  ", "  [FAIL]", "  [warn]"
problems = []

print("Python")
v = sys.version_info
if v < (3, 9):
    print(f"{FAIL} Python {v.major}.{v.minor} is too old: use 3.9 or newer")
    problems.append("python")
else:
    print(f"{OK} Python {v.major}.{v.minor}.{v.micro}  ({sys.executable})")

print("\nPackages")
required = [("numpy", "numpy"), ("scipy", "scipy"), ("skimage", "scikit-image"), ("PIL", "pillow"),
            ("tifffile", "tifffile"), ("matplotlib", "matplotlib"), ("pandas", "pandas")]
notebook = [("jupyterlab", "jupyterlab"), ("ipykernel", "ipykernel")]
optional = [("torch", "torch"), ("torchvision", "torchvision")]

for mod, pip_name in required:
    try:
        m = importlib.import_module(mod)
        print(f"{OK} {pip_name:14s} {getattr(m, '__version__', '')}")
    except Exception:  # noqa: BLE001
        print(f"{FAIL} {pip_name:14s} missing  ->  pip install -r requirements.txt")
        problems.append(pip_name)
for mod, pip_name in notebook:
    try:
        m = importlib.import_module(mod)
        print(f"{OK} {pip_name:14s} {getattr(m, '__version__', '')}")
    except Exception:  # noqa: BLE001
        print(f"{WARN} {pip_name:14s} missing  (only needed for the notebook)")
for mod, pip_name in optional:
    try:
        m = importlib.import_module(mod)
        extra = ""
        if mod == "torch":
            if m.cuda.is_available():
                extra = f"  GPU: {m.cuda.get_device_name(0)}"
            elif getattr(m.backends, "mps", None) and m.backends.mps.is_available():
                extra = "  GPU: Apple (mps)"
            else:
                extra = "  (CPU only)"
        print(f"{OK} {pip_name:14s} {getattr(m, '__version__', '')}{extra}  (optional)")
    except Exception:  # noqa: BLE001
        print(f"  [ -- ] {pip_name:14s} not installed  (optional: pip install -r requirements-ml.txt)")

if problems:
    print("\nSome required packages are missing. Fix those first, then run this check again.")
    sys.exit(1)

print("\nStarter kit test")
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
try:
    import numpy as np
    import scar
    import evaluate

    images = sorted(p for p in (here / "images").iterdir() if p.suffix.lower() in scar.IMG_EXTS) \
        if (here / "images").is_dir() else []
    if images:
        img = scar.read_image(images[0])
        src = images[0].name
    else:
        img = (np.random.default_rng(0).random((128, 128)) * 65535).astype(np.uint16)
        src = "random test image"
    print(f"{OK} loaded {src}: {img.shape}, {img.dtype}")

    mask = scar.make_mask(scar.spatial_shape(img), scar.RECIPES["afm_scan"], seed=0)
    damaged = scar.apply_scar(img, mask)
    print(f"{OK} scarred it ({mask.mean():.1%} of pixels missing)")

    with tempfile.TemporaryDirectory() as tmp:
        saved = scar.write_image(Path(tmp) / "test.tif", damaged)    # raises if not lossless
        back = scar.read_image(saved)
        assert back.dtype == img.dtype and back.shape == img.shape
        assert np.array_equal(back[~mask], np.asarray(img)[~mask])
    print(f"{OK} saved and reloaded without any quality loss")

    recon = np.asarray(damaged, float).copy()
    recon[mask] = np.asarray(img, float)[~mask].mean()
    scores = evaluate.compute_metrics(img, recon, mask)
    print(f"{OK} evaluate.py works (flat-fill test: PSNR {scores['PSNR']:.1f} dB, SSIM {scores['SSIM']:.3f})")
except Exception as e:  # noqa: BLE001
    print(f"{FAIL} {type(e).__name__}: {e}")
    sys.exit(1)

print("\nAll good. Next: open scar_notebook.ipynb (jupyter lab) or run  python scar.py --list")

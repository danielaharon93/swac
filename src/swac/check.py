"""`swac check`: is this computer set up for each part of SWaC, and what to install if not.

Nothing heavy is imported (a package is looked for, not loaded), so it runs in a second or two."""

import importlib.util
import os
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path

from swac import paths

# Each part of SWaC: the packages it needs (import name, pip name) and what installs them.
CORE = [("numpy", "numpy"), ("requests", "requests"), ("PIL", "pillow"), ("matplotlib", "matplotlib"),
        ("xarray", "xarray"), ("netCDF4", "netCDF4"), ("skyfield", "skyfield")]
PLAYGROUND = [("PyQt5", "PyQt5"), ("mayavi", "mayavi"), ("traits", "traits"), ("traitsui", "traitsui"),
              ("pyface", "pyface"), ("vtk", "vtk")]
PROCESSING = [("PyQt6", "PyQt6")]
SIMULATE = [("smartg", "SMART-G (https://github.com/hygeos/smartg)"), ("pycuda", "pycuda"),
            ("smartg.cdf", "a newer SMART-G: this one has no smartg.cdf (install it from SMART-G's master branch)")]

PARTS = {
    "process": ("swac process (no window)", [CORE], "pip install -e ."),
    "process-gui": ("swac process-gui", [CORE, PROCESSING], 'pip install -e ".[processing]"'),
    "playground": ("swac playground", [CORE, PLAYGROUND], 'pip install -e ".[playground]"'),
    "simulate": ("swac simulate / the playground's Render", [CORE, SIMULATE],
                 "install SMART-G and pycuda (see the README)"),
}


def _version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return ""


def _found(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except ImportError:  # a submodule of a package that is not installed (or cannot be imported)
        return False


def _missing(packages) -> list[str]:
    """What of `packages` is not installed. A submodule (smartg.cdf) is only reported when its package is there."""
    return [pip for module, pip in packages
            if not _found(module) and ("." not in module or _found(module.split(".")[0]))]


def _gpu() -> str | None:
    """The NVIDIA GPU's name, or None when there is none (or no driver)."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True,
                             timeout=15, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return out.splitlines()[0] if out else None


def check(parts: list[str] | None = None) -> int:
    """Print the report. Returns 1 when a part named in `parts` is not ready (with no `parts`, when the core
    packages are missing), else 0."""
    print(f"Python {sys.version.split()[0]} ({sys.executable})")
    if sys.version_info < (3, 10):
        print("  PROBLEM: SWaC needs Python 3.10 or newer.")
    if sys.version_info >= (3, 13):
        print("  note: tested with Python 3.10; Mayavi and VTK may have no wheel for this version.")
    print()

    ready = {}
    for key, (label, groups, fix) in PARTS.items():
        missing = [pip for group in groups for pip in _missing(group)]
        ready[key] = not missing
        if missing:
            print(f"[MISSING] {label}: {', '.join(missing)}\n          fix: {fix}")
        else:
            print(f"[ok]      {label}")

    if "PyQt5" not in _missing(PLAYGROUND) and "PyQt6" not in _missing(PROCESSING):
        print("          (PyQt5 and PyQt6 are both installed: `swac playground` selects PyQt5 itself.)")
    if os.environ.get("QT_API", "pyqt5").lower() not in ("pyqt5", "pyside2"):
        print(f"[WARNING] QT_API={os.environ['QT_API']} is set; the playground needs Qt 5 "
              "(`swac playground` keeps your value).")

    print("\nSMART-G (for simulate and Render):")
    if importlib.util.find_spec("smartg") is None:
        smartg = "not installed"
    else:
        smartg = "version " + _version("smartg") if _version("smartg") else "installed"
    print("  SMART-G: " + smartg)
    version = _version("smartg")
    if version and version.split(".")[0].isdigit() and int(version.split(".")[0]) < 2:
        print(f"  PROBLEM: SMART-G {version} is too old for SWaC (it needs 2.0.6 or newer).")
        if sys.version_info < (3, 11):
            print(f"           This Python is {sys.version.split()[0]}, and SMART-G 2 needs Python 3.11 or newer, so pip "
                  "installed the newest release this Python can use. Make a Python 3.11+ environment, install SWaC "
                  'and `pip install "smartg>=2.0.6"` in it.')
        else:
            print('           Update it: pip install -U "smartg>=2.0.6" (or install from its master branch).')
    parts_of_version = version.split(".") if version else []
    if len(parts_of_version) >= 2 and all(p.isdigit() for p in parts_of_version[:2]):
        if (int(parts_of_version[0]), int(parts_of_version[1])) >= (2, 1):
            print("  3D ocean (the sea's water body under a cloud): available (experimental, SMART-G 2.1)")
        else:
            print("  3D ocean (the sea's water body under a cloud): not in this SMART-G; it needs "
                  '`uv pip install "smartg==2.1.0"` (yanked on PyPI, experimental). The other features work.')
    gpu = _gpu() or ("none found (no nvidia-smi, or no driver): fine for the playground without Render, "
                     "for processing and for --clouds-only")
    print("  NVIDIA GPU: " + gpu)
    nvcc = shutil.which("nvcc") or ("not on PATH (SMART-G compiles a CUDA kernel; on Windows it also needs "
                                    "Visual Studio's compiler)")
    print("  CUDA compiler (nvcc): " + nvcc)
    aux = paths.auxdata_dir()
    aux_state = str(aux) if aux.is_dir() and any(aux.iterdir()) else "not downloaded: run `swac auxdata` (about 0.5 GB)"
    print("  auxiliary data: " + aux_state)

    print(f"\nCache folder: {paths.user_dir()}")
    texture = "present" if (paths.user_dir() / "earth_texture.jpg").exists() else (
        "absent (downloaded when the playground starts; the 3D view uses a plain sphere without it)")
    print("  Earth texture: " + texture)
    tle = "present" if (paths.user_dir() / "tle_cache.txt").exists() else "absent (downloaded when needed)"
    print("  satellite orbital elements: " + tle)

    wanted = parts or ["process"]
    failed = [key for key in wanted if not ready[key]]
    if failed:
        print(f"\nNot ready for: {', '.join(failed)}.")
    return 1 if failed else 0

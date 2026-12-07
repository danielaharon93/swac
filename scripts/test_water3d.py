"""Server test of the 3D ocean (SWaC branch smartg-2.1, SMART-G 2.1.0): the same cloud over three seas.

Usage (from the swac folder, in the environment where swac and smartg 2.1.0 are installed):

    python scripts/test_water3d.py configs/scenario.json --bomex-dir /path/to/BOMEX

It takes your scenario (the cloud, the view, the band set), keeps everything but the sea, and renders it
three times with few photons (`swac simulate`, the real code path):

  rough   - the rough sea alone (glint and its polarization, no water colour): today's "ocean"
  ocean3d - the rough sea over the 3D ocean (water_model "chlorophyll" with a cloud): the new model
  matte   - the measured sea colour as a flat matte surface (no glint, no sea polarization)

and prints the mean reflectance and degree of linear polarization (DoLP) of each channel. What to expect
if the 3D ocean works:
  * ocean3d is a little brighter than rough, most in the blue (the water-leaving light), by about the
    matte sea's colour; in the cloud it changes little;
  * ocean3d keeps the polarization pattern of rough (the matte sea has a lower DoLP over the sea);
  * all values finite, no crash.
Nothing in the scenario file is changed. The runs are in runs/test_water3d/<sea>.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

SEAS = {
    "rough": {"surface": "ocean", "water_body": False},
    "ocean3d": {"surface": "ocean", "water_body": True, "water_model": "chlorophyll"},
    "matte": {"surface": "ocean", "water_body": True, "water_model": "matte"},
}


def summary(run_dir: Path) -> str:
    import numpy as np

    lines = []
    for f in sorted(run_dir.rglob("*.npy")):
        if f.stem.endswith(("_stokes", "_radiance")):
            continue
        refl = np.load(f)
        line = f"    {f.relative_to(run_dir)}: shape {refl.shape}, finite={bool(np.isfinite(refl).all())}"
        line += "\n      mean reflectance per channel: " + ", ".join(
            f"{float(refl[..., k].mean()):.4f}" for k in range(refl.shape[-1]))
        stokes_file = f.with_name(f.stem + "_stokes.npy")
        if stokes_file.exists():
            i, q, u = np.load(stokes_file)[:3]
            dolp = np.hypot(q, u) / np.where(i > 0, i, np.nan)
            line += "\n      mean DoLP per channel:        " + ", ".join(
                f"{float(np.nanmean(dolp[..., k])):.4f}" for k in range(dolp.shape[-1]))
        lines.append(line)
    return "\n".join(lines) or "    (no result found)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario", type=Path)
    ap.add_argument("--bomex-dir", type=Path)
    ap.add_argument("--photons", type=float, default=500.0, help="photons per pixel (default 500)")
    ap.add_argument("--output", type=Path, default=Path("runs/test_water3d"))
    ap.add_argument("--seas", nargs="+", choices=list(SEAS), default=list(SEAS))
    args = ap.parse_args()

    from importlib.metadata import version
    try:
        from smartg.water import Water3D  # noqa: F401
    except ImportError as exc:
        sys.exit(f"[FAIL] this SMART-G has no Water3D ({exc}); install smartg==2.1.0")
    print(f"SMART-G {version('smartg')}, Python {sys.version.split()[0]}")

    base = json.loads(args.scenario.read_text(encoding="utf-8"))
    if base.get("cloud_source") == "none":
        sys.exit("[FAIL] the scenario has no cloud (cloud_source 'none'): the test is the sea under a cloud")
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        for sea in args.seas:
            scenario = {**base, **SEAS[sea], "photons_per_pixel": args.photons}
            path = Path(tmp) / f"{sea}.json"
            path.write_text(json.dumps(scenario, indent=2), encoding="utf-8")
            out = args.output / sea
            cmd = [sys.executable, "-m", "swac.cli", "simulate", str(path), "--output", str(out), "--overwrite"]
            if args.bomex_dir:
                cmd += ["--bomex-dir", str(args.bomex_dir)]
            print(f"\n=== {sea} ===\nrunning: {' '.join(cmd)}", flush=True)
            results[sea] = subprocess.call(cmd)

    print("\n================ summary ================")
    for sea, code in results.items():
        print(f"[{'ok' if code == 0 else 'FAIL'}] {sea} (swac simulate exit code {code})")
        if code == 0:
            print(summary(args.output / sea))
    sys.exit(0 if all(code == 0 for code in results.values()) else 1)


if __name__ == "__main__":
    main()

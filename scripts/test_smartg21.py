"""Quick check, on the GPU server, that SWaC runs with the installed SMART-G.

Usage (from the swac folder, in the environment where swac and smartg are installed):

    python scripts/test_smartg21.py configs/scenario.json --bomex-dir /path/to/BOMEX

--bomex-dir is only needed if the scenario's BOMEX path is not valid on this machine.
It copies the scenario with few photons, runs `swac simulate` on it (the real
code path), and reports the SMART-G version and whether the result is finite
and non-trivial. Nothing in the scenario file is changed.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario", type=Path)
    ap.add_argument("--bomex-dir", type=Path)
    ap.add_argument("--photons", type=float, default=200.0, help="photons per pixel for the test (default 200)")
    ap.add_argument("--output", type=Path, default=Path("runs/test_smartg21"))
    args = ap.parse_args()

    try:
        import smartg
        from importlib.metadata import version
        ver = version("smartg")
    except Exception as exc:  # noqa: BLE001
        sys.exit(f"[FAIL] SMART-G cannot be imported: {exc}")
    print(f"SMART-G {ver}, Python {sys.version.split()[0]}")
    if int(ver.split(".")[0]) < 2:
        sys.exit("[FAIL] SMART-G is older than 2.0; install Python 3.11+ and `uv pip install smartg==2.1.0`")

    scenario = json.loads(args.scenario.read_text(encoding="utf-8"))
    scenario["photons_per_pixel"] = args.photons
    with tempfile.TemporaryDirectory() as tmp:
        test_scenario = Path(tmp) / "scenario_test.json"
        test_scenario.write_text(json.dumps(scenario, indent=2), encoding="utf-8")
        cmd = [sys.executable, "-m", "swac.cli", "simulate", str(test_scenario),
               "--output", str(args.output), "--overwrite"]
        if args.bomex_dir:
            cmd += ["--bomex-dir", str(args.bomex_dir)]
        print("running:", " ".join(cmd))
        code = subprocess.call(cmd)
    if code != 0:
        sys.exit(f"[FAIL] swac simulate exited with code {code} (the message above says why)")

    import numpy as np
    files = sorted(Path(args.output).rglob("*.npy"))
    if not files:
        sys.exit(f"[FAIL] no .npy result found under {args.output}")
    ok = True
    for f in files:
        data = np.load(f, allow_pickle=True)
        arr = np.asarray(data, dtype=float) if data.dtype != object else None
        if arr is None:
            print(f"[info] {f.name}: object array, not checked numerically")
            continue
        finite = bool(np.isfinite(arr).all())
        print(f"[{'ok' if finite and arr.std() > 0 else 'FAIL'}] {f.name}: shape {arr.shape}, "
              f"min {np.nanmin(arr):.4g}, mean {np.nanmean(arr):.4g}, max {np.nanmax(arr):.4g}, finite={finite}")
        ok = ok and finite and arr.std() > 0
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

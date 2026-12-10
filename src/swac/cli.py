"""The swac command.

    swac playground [scenario.json]               define a scenario (a window)
    swac simulate scenario.json [options]         render it with SMART-G on every cloud it names
    swac process processing.json --input RUN --output FOLDER
                                                  process raw results into images, without a window
    swac process-gui [raw.npy]                    process raw results in a window
    swac auxdata [--data-type all]                download SMART-G's auxiliary data
    swac check [--for PART ...]                   check the setup and say what to install

See docs/SWAC_PIPELINES.pdf.
"""

import argparse
import os
import sys
from pathlib import Path


def _missing(window: str, extra: str, module: str, exc: ImportError) -> int:
    print(f"Cannot open the {window}: {module} is not installed ({exc}).\n"
          f"Install what it needs with:  pip install -e \".[{extra}]\"\n"
          f"(see 'Installing' in the README).", file=sys.stderr)
    return 2


def _playground(args) -> int:
    # The playground is built on pyface/traitsui, which still call QSignalMapper.mapped, removed from Qt 6: it
    # needs PyQt5. Choose it explicitly, so that PyQt6 (the processing window's) installed beside it is not picked.
    os.environ.setdefault("ETS_TOOLKIT", "qt")
    os.environ.setdefault("QT_API", "pyqt5")
    try:
        import PyQt5  # noqa: F401
        import mayavi  # noqa: F401
    except ImportError as exc:
        return _missing("playground", "playground", exc.name or "a GUI package", exc)
    from swac.gui.playground import run_playground

    run_playground(args.scenario)
    return 0


def _simulate(args) -> int:
    from swac.simulate import simulate

    return simulate(args.scenario, output=args.output, bomex_dir=args.bomex_dir, cloud_cache=args.cloud_cache,
                    cloud_cache_limit=args.cloud_cache_limit, clouds_only=args.clouds_only,
                    overwrite=args.overwrite)


def _process(args) -> int:
    from swac.processing.batch import find_raw_results, process_many
    from swac.processing.settings import Settings

    try:
        settings = Settings.load_file(args.settings)
        items = find_raw_results(args.input)
    except (OSError, ValueError) as exc:
        print(f"Cannot process: {exc}", file=sys.stderr)
        return 2
    if not items:
        print(f"No raw results (<name>.npy) in {', '.join(map(str, args.input))}.", file=sys.stderr)
        return 2
    output = args.output or Path.cwd() / "processed" / Path(args.input[0]).name
    try:
        report = process_many(items, settings, output, overwrite=args.overwrite)
    except ValueError as exc:
        print(f"Cannot process: {exc}", file=sys.stderr)
        return 2
    return 1 if report.failed else 0


def _process_gui(args) -> int:
    try:
        import PyQt6  # noqa: F401
    except ImportError as exc:
        return _missing("processing window", "processing", "PyQt6", exc)
    from swac.gui.processing_window import run_window

    return run_window(str(args.raw) if args.raw else None)


def _check(args) -> int:
    from swac.check import check

    return check(args.parts)


def _auxdata(args) -> int:
    from swac import base, paths

    target = paths.auxdata_dir()
    print(f"Downloading SMART-G's auxiliary data ({args.data_type}) into {target} ...")
    base.ensure_smartg_auxdata(target, data_type=args.data_type)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="swac", description="SWaC: a SMART-G wrapper for CloudCT.")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("playground", help="define a scenario in a window")
    p.add_argument("scenario", nargs="?", type=Path, help="a saved scenario to open (its settings and satellite geometry)")
    p.set_defaults(run=_playground)

    p = commands.add_parser("simulate", help="render a scenario with SMART-G on every cloud it names")
    p.add_argument("scenario", type=Path, help="the scenario (scenario.json, saved by the playground)")
    p.add_argument("--output", type=Path, help="the run folder (default: runs/<the scenario file's name>)")
    p.add_argument("--bomex-dir", type=Path, help="the folder of the BOMEX files on this machine (replaces the scenario's)")
    p.add_argument("--cloud-cache", type=Path, help="where the cloud files built from BOMEX are kept (default: ~/.swac/generated_clouds)")
    p.add_argument("--cloud-cache-limit", metavar="SIZE",
                   help="limit the cloud cache to SIZE (e.g. 2GB): when it is full, the cloud files used least "
                        "recently are removed (default: $SWAC_CLOUD_CACHE_LIMIT, else the limit saved by the "
                        "playground's Memory tab, else no limit)")
    p.add_argument("--clouds-only", action="store_true", help="only build the cloud files (no GPU, no render)")
    p.add_argument("--overwrite", action="store_true", help="render again the clouds already done")
    p.set_defaults(run=_simulate)

    p = commands.add_parser("process", help="process raw results into images, without a window")
    p.add_argument("settings", type=Path, help="the processing settings (processing.json)")
    p.add_argument("--input", type=Path, nargs="+", required=True,
                   help="a run folder (searched with its subfolders), or raw results (<name>.npy)")
    p.add_argument("--output", type=Path, help="the output folder (default: processed/<the first input's name>)")
    p.add_argument("--overwrite", action="store_true",
                   help="process again results already done, or into a folder processed with other settings")
    p.set_defaults(run=_process)

    p = commands.add_parser("process-gui", help="process raw results in a window")
    p.add_argument("raw", nargs="?", type=Path, help="a raw result (<name>.npy) to open")
    p.set_defaults(run=_process_gui)

    p = commands.add_parser("check", help="check this computer's setup and say what to install")
    p.add_argument("--for", dest="parts", nargs="+", choices=["process", "process-gui", "playground", "simulate"],
                   help="exit with 1 unless these parts are ready (default: only the core packages)")
    p.set_defaults(run=_check)

    p = commands.add_parser("auxdata", help="download SMART-G's auxiliary data")
    p.add_argument("--data-type", default="all", help="what to download (SMART-G's data types; default: all)")
    p.set_defaults(run=_auxdata)

    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())

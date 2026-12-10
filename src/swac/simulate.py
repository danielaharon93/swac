"""Step 2: render a scenario with SMART-G on every cloud it names (`swac simulate`).

For each BOMEX file the scenario chooses (one file, several, or a folder: see core.bomex_datasets()), the cloud
file is built from the droplet spectrum (or reused from the cloud cache) and the scenario is rendered on it.
A scenario with the bundled cloud or no cloud is rendered once. Everything about the scene comes from the
scenario; the arguments only say where things are.

The run folder holds a copy of the scenario (scenario.json), the log (run_log.txt) and one folder per cloud
with the raw results (<name>.npy, <name>_stokes.npy, <name>_radiance.json, ...). A cloud whose folder is
marked done is skipped, so a run that stopped can be started again and continues; `overwrite` renders it again.
"""

import dataclasses
import json
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from swac import core

DONE_MARKER = ".done"  # written in a cloud's folder when its render finished
LOG_NAME = "run_log.txt"
SCENARIO_COPY = "scenario.json"


class _Log:
    """Prints a line and appends it to the run's log file."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def __call__(self, text: str = "") -> None:
        print(text, flush=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(f"{text}\n")


def has_droplet_spectrum(path: Path) -> bool:
    from netCDF4 import Dataset

    with Dataset(path) as ds:
        return "FNCD" in ds.variables


def default_output(scenario_path: Path) -> Path:
    return Path.cwd() / "runs" / scenario_path.stem


def _scenario_settings(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    data.pop("version", None)
    return data


def _has_finished_render(output: Path) -> bool:
    """True when the run folder holds at least one finished render (a DONE_MARKER, here or in a cloud's folder)."""
    return (output / DONE_MARKER).exists() or any(output.glob(f"*/{DONE_MARKER}"))


def simulate(
    scenario_path: str | Path,
    output: str | Path | None = None,
    bomex_dir: str | Path | None = None,
    cloud_cache: str | Path | None = None,
    cloud_cache_limit: str | None = None,
    clouds_only: bool = False,
    overwrite: bool = False,
) -> int:
    """Run the scenario; returns 0 when every cloud was done (or skipped for a reason), 1 when one failed,
    2 when nothing could start (a bad scenario or folder). `cloud_cache_limit` (e.g. "2GB") limits the cloud
    cache: see core.prune_cloud_cache()."""
    try:
        if cloud_cache_limit is not None:
            core.GENERATED_CLOUD_LIMIT_BYTES = core.parse_size(cloud_cache_limit)
        limit = core.cloud_cache_limit_bytes()
    except ValueError as exc:
        print(f"Cannot run: --cloud-cache-limit {exc}" if cloud_cache_limit is not None else f"Cannot run: {exc}")
        return 2
    scenario_path = Path(scenario_path).expanduser()
    try:
        config = core.PlaygroundConfig.load(scenario_path, require_dataset=False)
    except (OSError, ValueError) as exc:
        print(f"Could not load the scenario {scenario_path}: {exc}")
        return 2
    output = Path(output).expanduser() if output else default_output(scenario_path)
    output.mkdir(parents=True, exist_ok=True)

    # the run folder belongs to one scenario: refuse to mix the results of two. A folder with no finished
    # render (a run that stopped before producing anything) holds nothing to mix, so it is simply reused.
    copy = output / SCENARIO_COPY
    if (copy.exists() and _has_finished_render(output)
            and _scenario_settings(copy) != _scenario_settings(scenario_path) and not overwrite):
        print(f"{output} holds a run of a different scenario ({copy} differs from {scenario_path}). "
              "Choose another --output, or --overwrite to render this scenario there.")
        return 2
    copy.write_text(scenario_path.read_text(encoding="utf-8"), encoding="utf-8")

    log = _Log(output / LOG_NAME)
    log(f"=== swac simulate {scenario_path} ({datetime.now(timezone.utc).isoformat(timespec='seconds')}) ===")
    log(f"Run folder: {output}")
    if cloud_cache:
        core.GENERATED_CLOUD_DIR = Path(cloud_cache).expanduser()
    core.SAVE_RADIANCE = True
    if limit is not None:
        log(f"Cloud cache {core.GENERATED_CLOUD_DIR}: limited to {core.format_size(limit)}, now "
            f"{core.format_size(core.cloud_cache_size_bytes())}; the cloud files used least recently are removed "
            "when it is full.")

    if config.cloud_source != core.CLOUD_BOMEX:
        if clouds_only:
            log("The scenario has no BOMEX cloud: there is no cloud file to build.")
            return 0
        return _render_once(config, output, overwrite, log)

    try:
        datasets = core.bomex_datasets(config, bomex_dir)
    except ValueError as exc:
        log(f"Cannot run: {exc}")
        return 2
    if not datasets:
        log(f"No BOMEX file matches {config.bomex_pattern} in {bomex_dir or config.bomex_folder}.")
        return 2
    log(f"{len(datasets)} BOMEX file(s); extinction {config.extinction_method}, crop {config.bomex_crop_cells or 'none'}, "
        f"phase function {config.phase_function}; {'cloud files only' if clouds_only else 'render ' + config.resolution}")
    if clouds_only and limit is not None:
        log(f"Warning: with the cloud cache limit ({core.format_size(limit)}), cloud files built early in this run "
            "may be removed before it ends, if they do not all fit.")

    done, already, skipped, failed = [], [], [], []
    for number, path in enumerate(datasets, 1):
        log(f"\n===== [{number}/{len(datasets)}] {path.name} =====")
        folder = output / path.name.split(".")[0]
        started = time.time()
        try:
            if not path.is_file():
                raise FileNotFoundError(f"{path} does not exist")
            if not has_droplet_spectrum(path):
                log("No FNCD droplet spectrum in this file: skipped.")
                skipped.append(path.name)
                continue
            if clouds_only:
                cloud_file = core.bomex_cloud_file(path, config.extinction_method, config.bomex_crop_cells, on_status=log)
                log(f"Cloud file: {cloud_file}")
                done.append(path.name)
                continue
            if (folder / DONE_MARKER).exists() and not overwrite:
                log(f"Already rendered ({folder}): skipped. --overwrite renders it again.")
                already.append(path.name)
                continue
            cloud_config = dataclasses.replace(config, bomex_netcdf=str(path))
            _render(cloud_config, folder, log)
            done.append(path.name)
            log(f"Done in {time.time() - started:.0f} s.")
        except Exception:  # one bad cloud should not stop the others
            log(traceback.format_exc())
            failed.append(path.name)

    log(f"\nRendered: {len(done)}, already done: {len(already)}, skipped (no FNCD): {len(skipped)}, failed: {len(failed)}")
    for name in failed:
        log(f"  failed: {name}")
    return 1 if failed else 0


def _render(config: core.PlaygroundConfig, folder: Path, log) -> None:
    """One render of the scenario into `folder`, then the done marker."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / DONE_MARKER).unlink(missing_ok=True)
    core.OUTPUT_DIR = folder
    core.run_config(config, log=log)
    core.save_wavelength_distribution_figure(
        core.config_spectrum(config), folder / "wavelength_distribution.pdf", title=f"{config.band_set} band set"
    )
    (folder / DONE_MARKER).write_text(datetime.now(timezone.utc).isoformat(timespec="seconds") + "\n", encoding="utf-8")
    log(f"Raw results in {folder}")


def _render_once(config: core.PlaygroundConfig, output: Path, overwrite: bool, log) -> int:
    if (output / DONE_MARKER).exists() and not overwrite:
        log(f"Already rendered ({output}). --overwrite renders it again.")
        return 0
    try:
        _render(config, output, log)
    except Exception:
        log(traceback.format_exc())
        return 1
    return 0

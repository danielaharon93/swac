"""Many raw results -> a folder of images: "Process many..." in the processing window, and `swac process`.

Both use process_many(), so the same settings give the same images in the window and on a server.
"""

import os
import time
import traceback
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from swac.processing.core import Loaded, balanced, base_channels, load, polarization_image, process
from swac.processing.settings import Settings

# The files a render writes beside its raw result <name>.npy, and the processing's own outputs: not raw results.
NOT_RAW_SUFFIXES = ("_stokes", "_radiance", "_spectral", "_stokes_spectral", "_linear", "_processed", "_polarization")
SETTINGS_COPY = "processing.json"
LOG_NAME = "process_log.txt"
# Pixels per result that the shared normalisation level is taken from (all of them when fewer): enough for a
# percentile to a fraction of a percent, without holding every pixel of a large run in memory.
LEVEL_SAMPLE = 2_000_000


def writable(path: Path) -> Path:
    """`path` in a form Windows writes even when it is longer than its classic 260-character limit (the render's
    file names are long, and a run's folders add to them). Elsewhere `path` as it is."""
    if os.name != "nt" or len(str(path)) < 240:
        return path
    text = str(path.resolve())
    return Path(text if text.startswith("\\\\?\\") else "\\\\?\\" + text)


def is_raw_result(path: Path) -> bool:
    return path.suffix == ".npy" and not path.stem.endswith(NOT_RAW_SUFFIXES)


def find_raw_results(inputs: list[str | Path]) -> list[tuple[Path, Path]]:
    """(raw result, the folder its output path is relative to) for every raw result of the inputs: a folder is
    searched with its subfolders; a file is taken as it is."""
    found = []
    for item in inputs:
        item = Path(item).expanduser()
        if item.is_dir():
            found += [(p, item) for p in sorted(item.rglob("*.npy")) if is_raw_result(p)]
        elif item.is_file():
            found.append((item, item.parent))
        else:
            raise FileNotFoundError(f"{item} does not exist")
    return found


@dataclass
class BatchReport:
    done: list[Path] = field(default_factory=list)
    failed: list[tuple[Path, str]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # outputs that could not be made for a result, and why
    level: float | None = None  # the shared normalisation level, when one was used


def _settings_for(loaded: Loaded, settings: Settings) -> Settings:
    """The settings for one result: its own sun zenith, when it records one."""
    return replace(settings, sza_deg=loaded.sza_deg) if loaded.sza_deg is not None else settings


def shared_level(items: list[tuple[Path, Path]], settings: Settings, log: Callable[[str], None] = print) -> float | None:
    """The normalisation level of a whole batch: the settings' percentile over the pixels of all its results
    (after white balance and gains). None when the settings do not normalise over the run."""
    if settings.normalisation != "percentile" or settings.normalise_over != "run" or len(items) < 2:
        return None
    samples = []
    for path, _ in items:
        try:
            loaded = load(path)
            s = _settings_for(loaded, settings)
            values = balanced(*base_channels(loaded, s), s).ravel()
        except Exception as exc:  # the file fails again, and is reported, when it is processed
            log(f"  (not in the shared level: {path.name}: {exc})")
            continue
        step = max(1, values.size // LEVEL_SAMPLE)
        samples.append(values[::step].astype(np.float32))
    if not samples:
        return None
    return float(np.percentile(np.concatenate(samples), settings.percentile))


def _save_map(loaded: Loaded, settings: Settings, what: str, path: Path) -> None:
    image, _, _ = polarization_image(loaded, replace(settings, map=what))
    Image.fromarray(image, mode="RGB").save(writable(path))


# Settings that do not change a batch's outputs: what the window's image pane and plot show, and the sun zenith,
# which each raw result records itself.
WINDOW_ONLY = ("map", "plot", "sza_deg")


def _batch_part(settings: Settings) -> dict:
    data = asdict(settings)
    for name in WINDOW_ONLY:
        data.pop(name)
    return data


def settings_conflict(output: str | Path, settings: Settings) -> bool:
    """True when `output` was processed before with other settings (its processing.json differs in a setting
    that changes the outputs)."""
    copy = Path(output).expanduser() / SETTINGS_COPY
    if not copy.exists():
        return False
    try:
        return _batch_part(Settings.load_file(copy)) != _batch_part(settings)
    except (OSError, ValueError):
        return True


def _outputs(target: Path, stem: str, settings: Settings) -> list[Path]:
    names = {"png": f"{stem}.png", "linear": f"{stem}_linear.npy", "dolp": f"{stem}_dolp.png", "aolp": f"{stem}_aolp.png"}
    return [target / names[k] for k, on in settings.save.items() if on]


def process_many(
    items: list[tuple[Path, Path]],
    settings: Settings,
    output: str | Path,
    on_progress: Callable[[int, int, str], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    log: Callable[[str], None] = print,
    overwrite: bool = False,
) -> BatchReport:
    """Process every (raw result, root) of `items` with `settings` into `output`, keeping each result's folder
    relative to its root. Writes processing.json and process_log.txt in `output`. `on_progress(i, n, name)`
    is called before each result; `should_stop()` returning True stops after the current one.

    An output folder belongs to one set of settings: when it was processed with others, this raises
    ValueError unless `overwrite`. With the same settings, results whose outputs exist are skipped (a stopped
    batch continues); `overwrite` processes them again."""
    settings.validate()
    output = Path(output).expanduser()
    if settings_conflict(output, settings) and not overwrite:
        raise ValueError(f"{output} was processed with other settings ({output / SETTINGS_COPY}): choose another "
                         "output folder, or overwrite")
    output.mkdir(parents=True, exist_ok=True)
    settings.save_file(output / SETTINGS_COPY)
    log_file = output / LOG_NAME

    def say(text: str) -> None:
        log(text)
        with log_file.open("a", encoding="utf-8") as handle:
            handle.write(text + "\n")

    say(f"=== processing {len(items)} raw result(s) into {output} ({datetime.now(timezone.utc).isoformat(timespec='seconds')}) ===")
    report = BatchReport()
    report.level = shared_level(items, settings, say)
    if report.level is not None:
        say(f"Normalisation: one level for all, {report.level:.6g} (the {settings.percentile:g} % percentile of all the results)")
    wanted = [name for name, on in settings.save.items() if on]
    if not wanted:
        say("Nothing to save: every output of 'save' is off.")
        return report

    for number, (path, root) in enumerate(items, 1):
        if should_stop is not None and should_stop():
            say("Stopped.")
            break
        if on_progress is not None:
            on_progress(number, len(items), path.name)
        target = output / path.parent.relative_to(root)
        stem = path.stem
        if not overwrite and all(writable(p).exists() for p in _outputs(target, stem, settings)):
            report.done.append(path)
            say(f"[{number}/{len(items)}] {path.relative_to(root)}: already done")
            continue
        started = time.time()
        try:
            loaded = load(path)
            s = _settings_for(loaded, settings)
            result = process(loaded, s, level=report.level)
            writable(target).mkdir(parents=True, exist_ok=True)
            if settings.save.get("png"):
                Image.fromarray(result.image, mode="RGB").save(writable(target / f"{stem}.png"))
            if settings.save.get("linear"):
                np.save(writable(target / f"{stem}_linear.npy"), result.linear)  # blue, green, red, like the input
            for what in ("dolp", "aolp"):
                if settings.save.get(what):
                    try:
                        _save_map(loaded, s, what, target / f"{stem}_{what}.png")
                    except ValueError as exc:  # no polarization in this result, or channels it cannot rebuild
                        report.notes.append(f"{path.name}: no {what.upper()} map ({exc})")
            report.done.append(path)
            say(f"[{number}/{len(items)}] {path.relative_to(root)}  ({time.time() - started:.1f} s)")
        except Exception as exc:  # one bad result should not stop the others
            report.failed.append((path, str(exc)))
            say(f"[{number}/{len(items)}] {path.relative_to(root)} FAILED: {exc}\n{traceback.format_exc()}")
    for note in report.notes:
        say(f"  note: {note}")
    say(f"Processed: {len(report.done)}, failed: {len(report.failed)}")
    return report

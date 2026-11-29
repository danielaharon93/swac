"""Where SWaC finds its own data and keeps what it downloads or builds.

- DATA_DIR: the files that come with SWaC (camera responses, the sea spectrum), inside the package.
- user_dir(): what SWaC downloads or builds and can rebuild (the TLE cache, the Earth texture, the cloud
  files built from BOMEX datasets): $SWAC_HOME, or ~/.swac.
- auxdata_dir(): SMART-G's auxiliary data: $SMARTG_DIR_AUXDATA (SMART-G's own setting), or
  user_dir()/smartg_auxdata, where `swac auxdata` downloads it.
"""

import os
from pathlib import Path

DATA_DIR = Path(__file__).with_name("data")


def user_dir() -> Path:
    path = Path(os.environ.get("SWAC_HOME") or Path.home() / ".swac").expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return path


def auxdata_dir() -> Path:
    return Path(os.environ.get("SMARTG_DIR_AUXDATA") or user_dir() / "smartg_auxdata").expanduser()


def data_file(path: str | Path) -> Path:
    """A data file named in a scenario (e.g. the sea spectrum): an absolute path as it is; a relative one from
    the current folder when it exists there, otherwise from SWaC's own data. Scenarios saved by the older
    playground name SWaC's files as "configs/<folder>/<file>"; that prefix is accepted too."""
    path = Path(path).expanduser()
    if path.is_absolute() or path.exists():
        return path
    parts = path.parts
    if parts and parts[0] == "configs":
        parts = parts[1:]
    return DATA_DIR.joinpath(*parts)

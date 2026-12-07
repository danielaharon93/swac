# SWaC — SMART-G Wrapper for CloudCT

SWaC simulates what a CloudCT satellite camera sees: a scene defined in a window, rendered with the
[SMART-G](https://github.com/hygeos/smartg) Monte Carlo radiative-transfer code on BOMEX cloud fields, and
processed into images. It is an independent wrapper around SMART-G, not part of SMART-G or of the CloudCT
mission's own software.

The full guide is [docs/SWAC_PIPELINES.pdf](docs/SWAC_PIPELINES.pdf). How to use the two windows is in the
[GUI user manual](docs/SWAC_GUI_manual.pdf).

> **Experimental branch `smartg-2.1` (SWaC 0.2.0.dev0).** This branch is not an official release. It adds a sea
> with both its colour and its glint and polarization under a 3D cloud, using SMART-G 2.1.0's 3D ocean
> (`Water3D`). SMART-G 2.1.0 is yanked on PyPI ("Published too soon. Use 2.0.6 instead."), and SMART-G has tested
> its 3D ocean only under a clear 3D atmosphere, not under a cloud. Treat its results as unvalidated. The official
> SWaC is the `main` branch, with SMART-G 2.0.6. See [The 3D ocean (experimental)](#the-3d-ocean-experimental).

## The three steps

| Step | Where | Command | Writes |
|---|---|---|---|
| 1. Define the scenario and the processing | your computer | `swac playground` | `scenario.json`, `processing.json` |
| 2. Simulate every chosen BOMEX cloud | a GPU server | `swac simulate scenario.json` | `runs/<run>/`: the raw results |
| 3a. Process in a window | your computer | `swac process-gui` | `processed/<run>/`: images |
| 3b. Process without a window | the server | `swac process processing.json --input runs/<run>` | `processed/<run>/`: images |

### 1. Define

```
swac playground                    # a new scenario, the satellite at the current time
swac playground scenario.json      # open a saved one
```

The tabs set the satellite's view, the sun, the image, the cloud and sea, the atmosphere and the pointing
error. With the BOMEX cloud, **BOMEX clouds** chooses one file, several files of one folder, or every file of a
folder that matches a pattern; the **Preview cloud** is the one the window's own **Render** button uses (to
check a scenario on this computer, when it has a GPU). The two **Process** tabs hold the processing settings.
The **Scenario** tab saves `scenario.json` and `processing.json`, and shows the commands for the server.

### 2. Simulate

```
swac simulate scenario.json
```

For each chosen cloud it builds the cloud file (kept in a cache and reused) and renders the scenario on it. The
scenario names the BOMEX folder, and the results go to `runs/<the scenario file's name>` (`--output` chooses
another run folder). If the BOMEX files are elsewhere on this machine, `--bomex-dir /data/bomex` replaces the
scenario's folder. A file without the droplet spectrum
`FNCD` is skipped; a cloud that fails does not stop the others. The run folder holds a copy of the scenario,
`run_log.txt`, and one folder per cloud with its raw results (`<name>.npy`, `<name>_stokes.npy`,
`<name>_radiance.json`, ...). Started again, a run skips the clouds already done (`--overwrite` renders them
again). `--clouds-only` only builds the cloud files (no GPU needed).

### 3. Process

In a window: `swac process-gui [<name>.npy]`. Open a raw result, change the settings and watch the image;
**Save settings...** writes a `processing.json`, **Load settings...** reads one, and **Process many...** applies
the settings to a whole run folder (with its subfolders) or to chosen files.

Without a window:

```
swac process processing.json --input runs/my_run --output processed/my_run
```

Both use the same code, so the same settings give the same images. Each raw result's own sun zenith is used.
With normalisation on, `"normalise_over": "run"` scales all the images of a run alike (so they can be
compared), `"image"` each on its own. `"save"` chooses the outputs: the image (PNG), its linear values
(`.npy`), the DoLP and AoLP maps (PNG). The output folder keeps the run's subfolders and gets a copy of the
settings and `process_log.txt`.

## Installing

`swac simulate` and the playground's Render button need [SMART-G](https://github.com/hygeos/smartg), which needs
an NVIDIA GPU (Pascal, 10xx series, or newer) with its driver and the CUDA toolkit, and **Python 3.11 or newer**
(SMART-G supports 3.11 to 3.14). Processing and the windows need no GPU.

**1. Get Python 3.11 or newer first.** Check with `python --version`. On Python 3.10 or older, `pip install smartg`
does not fail: it quietly installs SMART-G 1.2.0, which SWaC cannot use. The easiest way to a newer Python, with no
administrator rights, is [uv](https://docs.astral.sh/uv/): it downloads the Python itself and makes the environment.

```
curl -LsSf https://astral.sh/uv/install.sh | sh                   # Linux/macOS: installs uv, once (then open a new terminal)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"   # Windows PowerShell instead
uv venv --python 3.12 .venv                                       # an environment with Python 3.12, in the folder .venv
```

Any Python from 3.11 to 3.14 satisfies SMART-G; 3.12 is a safe middle choice, because the newest versions may lack
ready-made packages for some of what SMART-G needs (such as pycuda), and then pip tries to build them. Other ways: conda
(`conda create -n swac python=3.12`), or Python 3.11+ from python.org or the system's package manager (on Ubuntu,
`python3.12` and `python3.12-venv` from the deadsnakes package source).

**2. Install, in that environment:**

```
source .venv/bin/activate             # Linux/macOS; Windows PowerShell: .venv\Scripts\Activate.ps1
python --version                      # must say 3.11 or newer
uv pip install -e .                   # SWaC without windows: for a server (the dot is the folder; do not leave it out)
uv pip install -e ".[gui]"            # instead, on a computer with the playground and the processing window
uv pip install "smartg>=2.0.6"        # SMART-G (with pycuda); only on the computer that simulates
swac auxdata                          # SMART-G's auxiliary data (about 0.5 GB), once
swac check --for playground simulate  # checks that it all worked
```

Use `uv pip`, not plain `pip`, in an environment made by `uv`: it has no `pip` of its own, so a plain `pip` is the
system's, for the old Python, and installs there (then pip says that no `smartg` 2.x matches). If you made the
environment another way (conda, `python -m venv`), plain `pip install` is right. `which swac` should print a path
inside `.venv`.

To install only one window, name it instead of `gui`: `pip install -e ".[playground]"` or
`pip install -e ".[processing]"`. Without an extra, only the core is installed: enough for a server that
simulates and processes without windows. Keep the quotes around the extra in PowerShell.

`pip show smartg` must say 2.x. With the version named as above, pip stops with "No matching distribution" on
a Python that is too old, instead of installing 1.2.0.

SWaC needs a SMART-G that has the module `smartg.cdf` (SMART-G 2.0.6, its `master` branch, has it; an older
install fails with `No module named 'smartg.cdf'`; `swac check` tests for it). If `pip install smartg` gives an older
one, install from a clone: `git clone https://github.com/hygeos/smartg.git`, then `pip install -e smartg`. The
auxiliary data of `swac auxdata` is only data files and does not update SMART-G itself.

SMART-G also has these installs, described on [its page](https://github.com/hygeos/smartg): `conda install -c
conda-forge smartg`, or a clone of its repository for development (with pixi or conda). Its first simulation
compiles a CUDA kernel, so the CUDA toolkit has to be installed (its page links NVIDIA's driver guide;
`conda install nvidia::cuda` is its alternative). SMART-G's own instructions do not cover Windows (its pixi
setup lists Linux only); SWaC looks for Visual Studio 2022's compiler there, and `swac check` shows whether
`nvcc` is found.

Python version: SWaC's own packages were tested on Python 3.10, and Mayavi and VTK may have no wheel for the
newest versions, so a 3.11 or 3.12 is the safest choice for the whole install. With Python 3.10 you can still define
scenarios and process results, only not simulate.

`swac check` reports what this computer is ready for (the packages of each command, SMART-G, the GPU and CUDA
compiler, the downloaded data) and what to install; `swac check --for playground simulate` exits with 1 unless
those are ready. If a command says a package is missing, it names the extra to install. Known problems:

- `'QSignalMapper' object has no attribute 'mapped'`: the playground ran on PyQt6. It needs PyQt5, which
  `.[playground]` installs and `swac playground` selects itself.
- `Could not get the Earth texture`: this computer cannot reach NASA's server (a firewall, proxy or VPN). Only
  the 3D view's look is affected. Set `HTTPS_PROXY`, retry elsewhere, or save a world map there yourself, mirrored
  left-right (`ImageOps.mirror`) as `~/.swac/earth_texture.jpg`.

What SWaC downloads or builds is kept in `~/.swac` (or `$SWAC_HOME`): the satellite's orbital elements, the
Earth texture of the 3D view, the cloud files built from BOMEX, and SMART-G's auxiliary data unless
`$SMARTG_DIR_AUXDATA` points elsewhere.

Example settings files are in [configs/](configs/).

## The 3D ocean (experimental)

On this branch, with a cloud, the sea's water model **chlorophyll** is SMART-G's 3D ocean: the rough sea (glint,
Fresnel reflection and its polarization) over a water body of pure water and chlorophyll-bearing particles, so the
sea has its colour too. On `main`, only the **matte** model (colour, but no glint and no sea polarization) works
with a cloud. The **measured** model is still cloud-free only.

Install it on the computer that simulates (`git switch smartg-2.1` in the SWaC folder first):

```
uv pip install -e .
uv pip install "smartg==2.1.0"        # yanked on PyPI: uv and pip warn, and install it because the version is named
swac check --for simulate             # says whether the 3D ocean is available
```

In the playground: surface **ocean**, tick **Sea water body**, water model **chlorophyll**, and set the
**Chlorophyll**, **Sea depth** and **Seafloor albedo**. The sea is the same everywhere, of uniform depth, and extends
far beyond the cloud. The default (1000 m, black floor) is close to the bottomless sea of the clear-sky render; a
shallow, clear sea shows its floor. In `scenario.json` these are `water_depth_m` and `seafloor_albedo`. A
scenario saved on this branch names them, so `main` refuses it ("unknown config setting(s)").

To check it on the GPU server, render your scenario's cloud over three seas (rough sea only, 3D ocean, matte sea)
and compare their brightness and polarization:

```
python scripts/test_water3d.py scenario.json
```

## What else is in here

- `docs/`: this guide (`SWAC_PIPELINES.pdf`); the GUI user manual (`SWAC_GUI_manual.pdf`) for the playground and
  the processing window, with its HTML source in `gui_manual/`; and the playground's manual and the processing
  window's guide (`SMARTG_Playground_manual.pdf`, `PROCESS_REFLECTANCE_GUI.pdf`). The last two were written for the
  scripts SWaC grew out of and still name them (`smartg_playground.py`, `process_reflectance_gui.py`); the GUI
  user manual describes the windows as they are now.
- `src/swac/data/`: the CloudCT camera's spectral response, the MODIS Terra and Aqua responses, and measured sea
  spectra (MOBY, NOMAD), each with its source.

"""GUI-free core of the SMART-G playground (see smartg_playground.py for
the interactive front end, and run_from_config.py for the headless one).

Holds everything that doesn't need a display: the SMART-G render functions,
the pointing-error application, the saved-scenario file format
(PlaygroundConfig) and the simulation object that turns a config into
rendered images. Both front ends call PlaygroundSimulation.render() with a
PlaygroundConfig, so a scenario set up in the GUI and saved to a file
renders identically when run headlessly from that file.

Still imports base.py (for the geometry/SMART-G helpers), which in turn
imports Mayavi/Traits - installed, but no display is needed to import them
(see run_from_config.py).
"""

import functools
import hashlib
import json
import os
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from swac import base, paths, pointing_noise
from swac.clouds import microphysics as cloud_microphysics

OUTPUT_DIR = Path.cwd() / "playground_images"
CONFIG_DIR = Path.cwd() / "configs"
# Every saved image gets <name>_radiance.json next to its reflectance (the solar irradiance,
# sun zenith angle and the scene's geometry, enough to convert it to radiance). True: it also
# gets its radiance (W m-2 um-1 sr-1) as <name>_radiance.npy. A module setting,
# not a scenario one: run_bomex_headless.py turns it on.
SAVE_RADIANCE = False

# Small/fast presets for quick iteration - this is a sandbox, not the
# production renderer (see base.SMARTG_3D_RESOLUTION_PRESETS for that).
RESOLUTION_PRESETS = {
    "Tiny (16x16)": (16, 16),
    "Small (32x32)": (32, 32),
    "Medium (64x64)": (64, 64),
    # Higher-resolution options. SMART-G uses one Sensor per pixel, so run
    # time and memory grow roughly with the pixel count - expect the larger
    # ones to be slow.
    "Large (128x128)": (128, 128),
    "XL (256x256)": (256, 256),
    "XXL (512x512)": (512, 512),
    "Huge (1024x1024)": (1024, 1024),
    "Low 4:3 (256x192)": (256, 192),
    "High 4:3 (1024x768)": (1024, 768),
}
DEFAULT_RESOLUTION = "Small (32x32)"

# Kept safely inside the true horizon (~66 deg for a ~594 km CLOUDCT-
# altitude orbit, see the horizon half-angle formula in
# viewing_direction_km()'s docstring) so the chosen direction always hits
# Earth well short of grazing incidence.
MAX_OFF_NADIR_DEG = 55.0

SINGLE_MODE = "Single satellite"
FORMATION_MODE = "Formation (frozen)"
MODES = (SINGLE_MODE, FORMATION_MODE)

CONFIG_VERSION = 1

# The settings that are file or folder paths. A scenario saved on Windows has backslashes in them, which Linux
# does not read as separators; forward slashes are read by both (Windows accepts them too).
PATH_SETTINGS = ("bomex_folder", "bomex_netcdf", "sea_spectrum_file")


def portable_path(text: str) -> str:
    return text.replace("\\", "/")

# Surface under the cloud field: SMART-G's flat Lambertian ground (the
# original behaviour), or a wind-roughened sea reflecting by the Cox-Munk
# slope distribution (sun glint and Fresnel reflection, polarised) - see
# build_surface().

SURFACE_LAMBERTIAN = "lambertian"
SURFACE_OCEAN = "ocean"
SURFACES = (SURFACE_LAMBERTIAN, SURFACE_OCEAN)
DEFAULT_WIND_SPEED_MS = 5.0
MAX_WIND_SPEED_MS = 30.0

# The aerosol of the atmosphere: none (the original behaviour) or one of SMART-G's
# OPAC mixtures, with its optical depth at 550 nm - see Environment.
AEROSOL_NONE = "none"
AEROSOL_MODELS = (AEROSOL_NONE, "maritime_clean", "maritime_polluted", "maritime_tropical", "continental_clean",
                  "continental_average", "continental_polluted", "urban", "desert")
DEFAULT_AOD_550 = 0.1
# With an aerosol every optical cell of the 3D atmosphere gets its own phase function (the
# cloud, the aerosol and the molecules are mixed in different proportions in each), tens
# of thousands of them, and SMART-G stores each at n_icdf angles (default 1e6: 28 MB per
# phase function). The phase matrices themselves carry 721 angles (0.25 deg), so that many
# are used for the table instead; without an aerosol the default is kept.
AEROSOL_N_ICDF = 721
MAX_AOD_550 = 3.0
AEROSOL_RH_PERCENT = 80.0  # relative humidity of the aerosol's mixing layer
# What the GUI's atmosphere fields start with: a typical set from SMART-G's demo_notebook.py
# (the scripts and saved configs keep their own defaults above).
GUI_DEFAULT_AEROSOL_MODEL = "continental_clean"
GUI_DEFAULT_AOD_550 = 0.3
GUI_DEFAULT_OZONE_DOBSON = 300.0
GUI_DEFAULT_WATER_VAPOUR_G_CM2 = 2.0
GUI_DEFAULT_PRESSURE_HPA = 1013.25
DEFAULT_CHLOROPHYLL_MG_M3 = 0.05
MAX_CHLOROPHYLL_MG_M3 = 10.0
# How the sea's water body is represented (Environment.water_model): "chlorophyll" is a
# column of pure water and chlorophyll-bearing particles (its colour follows from the
# chlorophyll concentration), "measured" is a diffuse reflector just under the surface
# (SMART-G's WaterRw) with a measured spectrum, read from a CSV file (wavelength in nm,
# Rrs in 1/sr): the default is a very clear open-ocean spectrum measured by MOBY.
WATER_CHLOROPHYLL = "chlorophyll"
WATER_MEASURED = "measured"
# "matte" is the same measured spectrum as a flat Lambertian surface, a "painted sea" with
# albedo pi * Rrs + an offset (MATTE_OFFSET_*): no glint, no Fresnel reflection (so no
# polarization from the sea surface), but SMART-G's 3D mode accepts it, so it works with a cloud.
WATER_MATTE = "matte"
WATER_MODELS = (WATER_CHLOROPHYLL, WATER_MEASURED, WATER_MATTE)
# The offset stands for the sky light the real sea reflects, which pi * Rrs leaves out. It is the
# constant that made the matte sea match the full model ("measured") in the three MODIS bands, for
# the sun zenith 39 deg, view zenith 13 deg geometry of the test pixel (see theory/SMARTG_sea_model.pdf):
# it depends on the geometry, and is held constant outside these wavelengths.
MATTE_OFFSET_WAVELENGTH_NM = (469.0, 555.0, 645.0)
MATTE_OFFSET = (0.0104, 0.0047, 0.0029)
DEFAULT_SEA_SPECTRUM_FILE = "sea_colour/moby_clear_water_rrs.csv"
# Rrs (above the surface) -> the subsurface irradiance reflectance R(0-) that WaterRw takes.
# Rrs = ZETA * rrs / (1 - GAMMA * rrs) relates it to the subsurface remote-sensing
# reflectance rrs (Lee et al., 2002, Appl. Opt. 41, 5755), and R(0-) = Q * rrs with
# Q = Eu/Lu (about 3.4 for clear water at a mid sun angle; pi for a Lambertian
# reflector). Q varies with the sun angle and the water: a few % in R(0-).
RRS_ZETA = 0.52
RRS_GAMMA = 1.7
SEA_Q_FACTOR = 3.4

DEFAULT_NOISE_PARAMS = pointing_noise.PRESETS[pointing_noise.DEFAULT_PRESET]

# The 3D cloud: SMART-G's bundled cumulus.dat (the original behaviour), or a
# cloud built from a BOMEX droplet-spectrum dataset (see cloud_microphysics.py
# and cumulus_file.py). The BOMEX cloud is written once to a compressed netCDF
# file in GENERATED_CLOUD_DIR and reused while the dataset and the settings
# that shape it (extinction method, crop) stay the same.
# "none" is no cloud at all: the clear-sky scene of an atmosphere over the sea or the
# ground, which SMART-G computes in 1D (see render_clear_sky()); only there can the sea
# have its water body.
CLOUD_BUNDLED = "bundled"
CLOUD_BOMEX = "bomex"
CLOUD_NONE = "none"
CLOUD_SOURCES = (CLOUD_BUNDLED, CLOUD_BOMEX, CLOUD_NONE)
GENERATED_CLOUD_DIR = paths.user_dir() / "generated_clouds"
GENERATED_CLOUD_VERSION = 2  # bump when the generated file's content changes (2: netCDF, was text)
# The cloud cache's size limit, off by default: with a limit, building a cloud file removes the cloud files
# used least recently until the cache fits (see prune_cloud_cache()). Where it comes from, first found first:
# GENERATED_CLOUD_LIMIT_BYTES (set by `swac simulate --cloud-cache-limit`, or by the playground's Memory tab
# while it runs; NO_CLOUD_CACHE_LIMIT there means "no limit"), the environment variable (e.g. "2GB"), and the
# limit saved on this computer by the Memory tab (USER_SETTINGS_PATH).
GENERATED_CLOUD_LIMIT_BYTES: int | None = None
NO_CLOUD_CACHE_LIMIT = 0
CLOUD_CACHE_LIMIT_ENV = "SWAC_CLOUD_CACHE_LIMIT"
# This computer's own SWaC settings (not a scenario's: a scenario travels to the server, these do not).
USER_SETTINGS_PATH = paths.user_dir() / "settings.json"
CLOUD_CACHE_LIMIT_SETTING = "cloud_cache_limit"
# A cloud file used this recently is not removed: another SWaC run sharing the cache may be about to read it.
CLOUD_CACHE_RECENT_USE_S = 60.0
# Only files named as bomex_cloud_file() names them are ever removed (never other files in a --cloud-cache
# folder); .dat is the text format of GENERATED_CLOUD_VERSION 1.
GENERATED_CLOUD_NAME = re.compile(r".+_(q2|mie)_(full|crop\d+)_[0-9a-f]{10}\.(nc|dat)")
_SIZE_UNITS = {"": 1024**2, "B": 1, "KB": 1024, "MB": 1024**2, "GB": 1024**3, "TB": 1024**4}
EXTINCTION_METHODS = (cloud_microphysics.EXTINCTION_Q2, cloud_microphysics.EXTINCTION_MIE)
# Scattering phase function of the cloud droplets: the Mie phase functions of
# SMART-G's water-cloud table (the original behaviour), or Henyey-Greenstein
# with asymmetry parameter hg_g. Applies to either cloud source.
PHASE_FUNCTIONS = (cloud_microphysics.PHASE_MIE, cloud_microphysics.PHASE_HG)
DEFAULT_HG_G = 0.85
MIN_CROP_CELLS = 16
# Which BOMEX clouds a scenario uses (see PlaygroundConfig.bomex_selection and bomex_datasets()): one file,
# a list of files, or every file of a folder that matches a pattern. The files are named inside one folder,
# so that a run on another machine (`swac simulate --bomex-dir`) only has to replace that folder.
BOMEX_ONE_FILE = "file"
BOMEX_SEVERAL_FILES = "files"
BOMEX_FOLDER = "folder"
BOMEX_SELECTIONS = (BOMEX_ONE_FILE, BOMEX_SEVERAL_FILES, BOMEX_FOLDER)
DEFAULT_BOMEX_PATTERN = "*.com3D_int_2.nc"

# Which wavelengths SMART-G simulates: all three channels (blue, green, red -
# the original behaviour), or just one of them, which gives a grayscale image.
CHANNEL_ALL = "all"
CHANNEL_BAND = {"blue": 0, "green": 1, "red": 2}  # index into base.SMARTG_WAVELENGTHS_NM
CHANNELS = (CHANNEL_ALL, *CHANNEL_BAND)

# What a channel is: a single wavelength of base.SMARTG_WAVELENGTHS_NM (440,
# 550, 670 nm - the original behaviour), or a MODIS (Terra) channel, simulated
# as a REPTRAN band: the few representative wavelengths that SMART-G's
# parameterization uses for the channel, combined with their weights (see
# Spectrum). The MODIS visible channels are b03 (blue), b04 (green) and b01
# (red); each is one representative wavelength.
BAND_SET_RGB = "rgb"
BAND_SET_MODIS = "modis"
# A grid of wavelengths over the camera's range, sampled the way a band is: each
# photon gets a wavelength drawn from the distribution camera response x solar
# irradiance (SMART-G's `wavelength_proba`), and a channel is the weighted mean
# over its wavelengths (see make_spectrum()). The range is split into equal
# thirds for the blue, green and red channels.
BAND_SET_GRID = "grid"
# The three MODIS bands (b03, b04, b01), each simulated in its own SMART-G run on a grid of
# wavelengths covering that band only (see _grid_modis_spectrum()): a run's photons are only ever
# given wavelengths inside its band, and the channel is the response x solar irradiance weighted mean.
BAND_SET_GRID_MODIS = "grid_modis"
# ONE wavelength of your choice (`wavelength_nm`, a single gray channel): a SMART-G run with a single
# wavelength, which also gives a cloud its Mie phase function (and so the cloudbow) where a run with several
# wavelengths did not in the voxel tests of run_cloudbow_voxel_headless.py. Single wavelengths carry only
# the continuum gas absorption, as the "rgb" band set does.
BAND_SET_SINGLE = "single"
DEFAULT_WAVELENGTH_NM = 645.0
# The CloudCT camera (configs/cloudct/, see cloudct_response.py) as ONE channel: a grid of wavelengths over
# the camera's support (where its response is at least cloudct_response.SUPPORT_THRESHOLD of its peak, about
# 588-704 nm), every photon's wavelength drawn in proportion to
#   grid_cloudct:          response x solar irradiance x bin width  (the actual response in the importance
#                          sampling: the channel is the CloudCT-weighted mean),
#   grid_cloudct_support:  solar irradiance x bin width  (the response taken as uniform over the support,
#                          to see what the response in the sampling changes).
# Both simulate the same wavelengths; processing the per-wavelength data with the CloudCT response gives
# the same estimator from either, with a different noise. The "channel" setting is not used.
BAND_SET_GRID_CLOUDCT = "grid_cloudct"
BAND_SET_GRID_CLOUDCT_SUPPORT = "grid_cloudct_support"
# The same two, as REPTRAN bands (SMART-G's correlated-k gas absorption, which single wavelengths lack: the
# O2 B band near 688 nm lies inside the camera's band): the internal bands of SMART-G's coarse solar REPTRAN
# file inside the support, each weighted by response x solar irradiance x its share of its band's width.
# Many more wavelengths than a coarse grid (about 240), so slower; the photons' wavelengths are drawn in
# proportion to the same weights (`reptran_cloudct`) or with the response taken as uniform.
BAND_SET_REPTRAN_CLOUDCT = "reptran_cloudct"
BAND_SET_REPTRAN_CLOUDCT_SUPPORT = "reptran_cloudct_support"
CLOUDCT_BAND_SETS = (
    BAND_SET_GRID_CLOUDCT, BAND_SET_GRID_CLOUDCT_SUPPORT, BAND_SET_REPTRAN_CLOUDCT, BAND_SET_REPTRAN_CLOUDCT_SUPPORT,
)
BAND_SETS = (BAND_SET_RGB, BAND_SET_MODIS, BAND_SET_GRID, BAND_SET_GRID_MODIS, BAND_SET_SINGLE, *CLOUDCT_BAND_SETS)
# The band sets with a wavelength grid: the per-wavelength reflectance (and Stokes parameters) are saved.
SPECTRAL_BAND_SETS = (BAND_SET_GRID, BAND_SET_GRID_MODIS, *CLOUDCT_BAND_SETS)
GRID_DEFAULT_RANGE_NM = (400.0, 700.0)
GRID_DEFAULT_STEP_NM = 10.0
GRID_MIN_NM, GRID_MAX_NM = 300.0, 4000.0  # inside the water-cloud table's 253-4441 nm
SOLAR_REPTRAN_FILE = "reptran_solar_coarse"  # its `extra` is the solar irradiance
GRID_REFF_ACC = 0  # droplet radius rounded to 1 um in the grid band set, see Spectrum.reff_acc
MODIS_REPTRAN_FILE = "reptran_solar_modis"
MODIS_CHANNELS = {"blue": "modis_terra_b03", "green": "modis_terra_b04", "red": "modis_terra_b01"}


def channel_wavelengths_nm(channel: str) -> np.ndarray:
    """The wavelengths (nm) a `channel` setting simulates in the "rgb" band set."""
    if channel == CHANNEL_ALL:
        return np.array(base.SMARTG_WAVELENGTHS_NM)
    if channel not in CHANNEL_BAND:
        raise ValueError(f"channel must be one of {CHANNELS}, not {channel!r}")
    return np.array([base.SMARTG_WAVELENGTHS_NM[CHANNEL_BAND[channel]]])


@dataclass(frozen=True)
class Spectrum:
    """What a render simulates, and how its output becomes image channels.

    `run_wavelength` is what is passed to SMART-G as `wavelength`: an array of
    wavelengths (nm), or a smartg BandSet of REPTRAN internal bands. SMART-G
    returns one value per entry of it; `channels()` turns those into one value
    per image channel, named by `labels`.

    For REPTRAN bands, `group[i]` is the channel that internal band i belongs
    to and `weight[i]` its weight - the band's quadrature weight times the
    extraterrestrial solar irradiance at its wavelength - so that a channel's
    reflectance is sum(weight * reflectance) / sum(weight) over its internal
    bands, the reflectance of the radiance the channel collects. (A channel
    with a single internal band, as the MODIS visible channels have, is just
    that band's reflectance.) For plain wavelengths both are None."""

    labels: tuple[str, ...]
    run_wavelength: object
    group: np.ndarray | None = None
    weight: np.ndarray | None = None
    # Grid band set only: the inverse CDF that SMART-G draws each photon's
    # wavelength from (`wavelength_proba`), and the resulting share of the
    # photons that each wavelength gets.
    wavelength_proba: np.ndarray | None = None
    sampling: np.ndarray | None = None
    # Grid band set only, for the wavelength-distribution figure: the mean solar
    # irradiance (mW m-2 nm-1) and the width (nm) of each wavelength's bin.
    solar: np.ndarray | None = None
    bin_width: np.ndarray | None = None
    # Decimals to which the droplet radius is rounded when SMART-G picks the cloud's
    # phase matrices (None: base.SMARTG_3D_CLOUD_REFF_ACC). SMART-G computes one
    # phase matrix per wavelength and per distinct radius, so many wavelengths
    # with radii rounded to 0.1 um need tens of GB; the grid band set rounds to
    # 1 um, the spacing of SMART-G's own water-cloud table.
    reff_acc: int | None = None
    # The solar irradiance (mW m-2 nm-1, the same numbers as W m-2 um-1) that each channel's
    # reflectance is relative to: the response-weighted mean over the channel. With the
    # reflectance it gives the channel's radiance, see radiance_from_reflectance().
    channel_irradiance: np.ndarray | None = None
    # MODIS band set only: the representative wavelength (nm) of each REPTRAN internal band
    # (`run_wavelength` is then a BandSet, which does not give them directly).
    representative_nm: np.ndarray | None = None
    # "grid_modis" band set only: the Spectrum of each SMART-G run (one per MODIS band, each with
    # its own wavelengths and wavelength_proba). The fields above then describe all the runs
    # together: the wavelengths one after another, `sampling` the share of ALL the photons.
    parts: tuple | None = None
    # Said under the wavelength-distribution figure, when the default text does not describe the sampling.
    sampling_note: str = ""

    @property
    def wavelengths_nm(self) -> np.ndarray:
        """The simulated wavelengths (nm) as an array: `run_wavelength`, or for REPTRAN bands the
        representative wavelength of each internal band."""
        return self.representative_nm if self.representative_nm is not None else np.asarray(self.run_wavelength, float)

    @property
    def runs(self) -> tuple:
        """What each SMART-G run simulates: the parts, or this Spectrum alone."""
        return self.parts if self.parts else (self,)

    @property
    def n_channels(self) -> int:
        return len(self.labels)

    def channels(self, values: np.ndarray) -> np.ndarray:
        """(n_sensors, n_run_wavelengths) SMART-G output -> (n_sensors, n_channels).
        (SMART-G drops the wavelength axis when only one wavelength is run.)"""
        values = np.asarray(values).reshape(len(values), -1)
        if self.group is None:
            return values
        out = np.empty((values.shape[0], self.n_channels))
        for channel in range(self.n_channels):
            mine = self.group == channel
            v, w = values[:, mine], self.weight[mine]
            # A wavelength that got no photon in a sensor has no value (NaN: SMART-G divides by the photon
            # count): it is left out of that sensor's weighted mean, not allowed to spoil it. Only wavelengths
            # with a tiny sampling probability, and few photons per sensor, are ever missing.
            valid = np.isfinite(v)
            with np.errstate(invalid="ignore", divide="ignore"):
                out[:, channel] = np.where(valid, v, 0.0) @ w / (valid @ w)
        return out


def camera_response(wavelength_nm: np.ndarray) -> np.ndarray:
    """The camera's spectral response at the given wavelengths, for the "grid"
    band set. Uniform for now (the camera is assumed to respond equally over
    its whole range); replace the body, e.g. with an interpolated curve, to use
    a real camera. Only relative values matter."""
    return np.ones_like(np.asarray(wavelength_nm, dtype=float))


def solar_irradiance_at(wavelength_nm: np.ndarray) -> np.ndarray:
    """Extraterrestrial solar irradiance (mW m-2 nm-1) at the given wavelengths,
    interpolated between the values SMART-G's solar REPTRAN file stores."""
    from smartg.reptran import Reptran

    reptran = Reptran(SOLAR_REPTRAN_FILE)
    order = np.argsort(reptran.wvl)
    return np.interp(
        np.asarray(wavelength_nm, float),
        np.asarray(reptran.wvl, float)[order],
        np.asarray(reptran.extra, float)[order],
    )


def radiance_from_reflectance(reflectance: np.ndarray, sza_deg: float, spectrum: "Spectrum") -> np.ndarray:
    """The radiance (W m-2 um-1 sr-1, the unit of MODIS L1B radiances) that the
    reflectance (last axis: the spectrum's channels) stands for:
        L = reflectance * E0 * cos(sza) / pi
    with E0 the channel's mean solar irradiance (`spectrum.channel_irradiance`).
    The sun is taken at one astronomical unit (no Earth-Sun distance factor)."""
    return np.asarray(reflectance) * spectrum.channel_irradiance * np.cos(np.radians(sza_deg)) / np.pi


@functools.lru_cache(maxsize=32)
def solar_irradiance_bins(edges_nm: tuple[float, ...]) -> np.ndarray:
    """Mean extraterrestrial solar irradiance (mW m-2 nm-1) in each wavelength
    bin [edges[i], edges[i+1]), from the `extra` values that SMART-G's solar
    REPTRAN file stores at its representative wavelengths (a bin with none uses
    the interpolated value at its centre). Only relative values are used."""
    from smartg.reptran import Reptran

    reptran = Reptran(SOLAR_REPTRAN_FILE)
    order = np.argsort(reptran.wvl)
    wvl, extra = np.asarray(reptran.wvl, float)[order], np.asarray(reptran.extra, float)[order]
    out = []
    for lo, hi in zip(edges_nm[:-1], edges_nm[1:]):
        inside = (wvl >= lo) & (wvl < hi)
        out.append(extra[inside].mean() if inside.any() else float(np.interp(0.5 * (lo + hi), wvl, extra)))
    return np.array(out)


@functools.lru_cache(maxsize=32)
def make_spectrum(
    band_set: str = BAND_SET_RGB,
    channel: str = CHANNEL_ALL,
    grid_range_nm: tuple[float, float] = GRID_DEFAULT_RANGE_NM,
    grid_step_nm: float = GRID_DEFAULT_STEP_NM,
    wavelength_nm: float = DEFAULT_WAVELENGTH_NM,
) -> Spectrum:
    """The Spectrum for a `band_set` ("rgb", "modis", "grid", "grid_modis", "grid_cloudct" or
    "grid_cloudct_support") and a `channel` ("all", or one of "blue", "green", "red"; the CloudCT
    band sets are one channel and ignore it). `grid_range_nm` only matters for the "grid" band
    set (pass it as a tuple); `grid_step_nm` for the grid band sets; `wavelength_nm` for the "single" band set
    (one wavelength, one channel, which ignores `channel`)."""
    if channel not in CHANNELS:
        raise ValueError(f"channel must be one of {CHANNELS}, not {channel!r}")
    if band_set == BAND_SET_SINGLE:
        wavelength = np.array([float(wavelength_nm)])
        return Spectrum((f"{wavelength[0]:g} nm",), wavelength, channel_irradiance=solar_irradiance_at(wavelength))
    if band_set in (BAND_SET_GRID_CLOUDCT, BAND_SET_GRID_CLOUDCT_SUPPORT):
        return _grid_cloudct_spectrum(float(grid_step_nm), weighted=band_set == BAND_SET_GRID_CLOUDCT)
    if band_set in (BAND_SET_REPTRAN_CLOUDCT, BAND_SET_REPTRAN_CLOUDCT_SUPPORT):
        return _reptran_cloudct_spectrum(weighted=band_set == BAND_SET_REPTRAN_CLOUDCT)
    if band_set == BAND_SET_RGB:
        wavelengths = channel_wavelengths_nm(channel)
        return Spectrum(
            tuple(f"{w:.0f} nm" for w in wavelengths), wavelengths, channel_irradiance=solar_irradiance_at(wavelengths)
        )
    if band_set == BAND_SET_GRID:
        return _grid_spectrum(channel, tuple(grid_range_nm), float(grid_step_nm))
    if band_set == BAND_SET_GRID_MODIS:
        return _grid_modis_spectrum(channel, float(grid_step_nm))
    if band_set != BAND_SET_MODIS:
        raise ValueError(f"band_set must be one of {BAND_SETS}, not {band_set!r}")

    import re

    from smartg.bandset import BandSet
    from smartg.reptran import Reptran

    wanted = [name for name in CHANNEL_BAND if channel in (CHANNEL_ALL, name)]  # blue, green, red order
    reptran = Reptran(MODIS_REPTRAN_FILE)
    matches = [(re.search(r"modis_(?:terra|aqua)_b\d\d", str(n)), i) for i, n in enumerate(reptran.band_names)]
    by_name = {m.group(0): i for m, i in matches if m is not None}
    indices = [by_name[MODIS_CHANNELS[name]] for name in wanted]
    internal = reptran.to_smartg(band_indices=indices).l  # sorted by wavelength
    channel_of = {MODIS_CHANNELS[name]: k for k, name in enumerate(wanted)}
    group = np.array([channel_of[re.search(r"modis_terra_b\d\d", str(i.band.name)).group(0)] for i in internal])
    weight = np.array([float(i.weight) * float(i.extra) for i in internal])
    quadrature = np.array([float(i.weight) for i in internal])
    irradiance = np.array(
        [weight[group == k].sum() / quadrature[group == k].sum() for k in range(len(wanted))]
    )  # the quadrature-weighted mean of the solar irradiance over each channel's internal bands
    labels = []
    for name in wanted:
        band = reptran.band(by_name[MODIS_CHANNELS[name]])
        labels.append(f"MODIS {MODIS_CHANNELS[name][-3:]} ({band.wmin:.0f}-{band.wmax:.0f} nm)")
    return Spectrum(
        tuple(labels),
        BandSet(internal),
        group,
        weight,
        channel_irradiance=irradiance,
        representative_nm=np.array([float(i.w) for i in internal]),
    )


def _grid_spectrum(channel: str, grid_range_nm: tuple[float, float], grid_step_nm: float) -> Spectrum:
    """The "grid" band set: the camera range, split into equal thirds (blue,
    green, red), each divided into bins of about `grid_step_nm`; one wavelength
    per bin, at its centre.

    A channel's reflectance is sum(w * reflectance) / sum(w) over its
    wavelengths, with w = response x solar irradiance x bin width. The photons'
    wavelengths are drawn with probability proportional to those weights (within
    a channel, and equally between the channels that are simulated): this
    importance sampling gives each channel the precision of a single wavelength
    simulated with all of its photons."""
    from smartg.cdf import icdf

    low, high = grid_range_nm
    third = (high - low) / 3.0
    wanted = [name for name in CHANNEL_BAND if channel in (CHANNEL_ALL, name)]  # blue, green, red
    centres, group, weight, share, labels, solar, width = [], [], [], [], [], [], []
    for k, name in enumerate(wanted):
        index = list(CHANNEL_BAND).index(name)
        start, stop = low + index * third, low + (index + 1) * third
        n_bins = max(1, int(round((stop - start) / grid_step_nm)))
        edges = np.linspace(start, stop, n_bins + 1)
        mid = 0.5 * (edges[:-1] + edges[1:])
        irradiance = solar_irradiance_bins(tuple(float(e) for e in edges))
        w = camera_response(mid) * irradiance * np.diff(edges)
        centres += mid.tolist()
        solar += irradiance.tolist()
        width += np.diff(edges).tolist()
        group += [k] * n_bins
        weight += w.tolist()
        share += (w / w.sum() / len(wanted)).tolist()
        labels.append(f"grid {start:.0f}-{stop:.0f} nm")
    share = np.array(share)
    group, weight, solar = np.array(group), np.array(weight), np.array(solar)
    # weight = response x solar x width, so response x width = weight / solar and the
    # response-weighted mean of the solar irradiance over a channel is sum(weight) / sum(weight / solar)
    irradiance = np.array(
        [weight[group == k].sum() / (weight[group == k] / solar[group == k]).sum() for k in range(len(wanted))]
    )
    return Spectrum(
        tuple(labels),
        np.array(centres),
        group,
        weight,
        icdf(share).astype(np.int64),
        share,
        solar,
        np.array(width),
        reff_acc=GRID_REFF_ACC,
        channel_irradiance=irradiance,
    )


def _grid_cloudct_spectrum(grid_step_nm: float, weighted: bool) -> Spectrum:
    """The "grid_cloudct" (`weighted`) and "grid_cloudct_support" band sets: the CloudCT camera as one
    channel. The camera's support (cloudct_response.support_nm()) is divided into bins of about
    `grid_step_nm`, one wavelength per bin at its centre, and every photon's wavelength is drawn with
    probability proportional to w = response x solar irradiance x bin width, the response being the
    camera's own curve (`weighted`) or 1 (the support only). The channel is sum(w x reflectance) / sum(w),
    so with `weighted` it is the CloudCT-weighted mean the camera records, and without it the mean over the
    support; all the photons go to this one channel."""
    from swac import cloudct_response
    from smartg.cdf import icdf

    low, high = cloudct_response.support_nm()
    n_bins = max(1, int(round((high - low) / grid_step_nm)))
    edges = np.linspace(low, high, n_bins + 1)
    mid = 0.5 * (edges[:-1] + edges[1:])
    width = np.diff(edges)
    irradiance = solar_irradiance_bins(tuple(float(e) for e in edges))
    if weighted:
        nm, eta = cloudct_response.load_cloudct_response()
        response = np.interp(mid, nm, eta, left=0.0, right=0.0)
        label = f"CloudCT camera {low:.0f}-{high:.0f} nm"
        note = (
            "One channel (the CloudCT camera): all the photons are shared over the camera's support in proportion to\n"
            "the camera's response x irradiance x bin width"
        )
    else:
        response = np.ones_like(mid)
        label = f"CloudCT support {low:.0f}-{high:.0f} nm, uniform response"
        note = (
            "One channel (the CloudCT camera's support, response taken as uniform): all the photons are shared\n"
            "in proportion to irradiance x bin width"
        )
    weight = response * irradiance * width
    share = weight / weight.sum()
    return Spectrum(
        (label,),
        mid,
        np.zeros(n_bins, dtype=int),
        weight,
        icdf(share).astype(np.int64) if n_bins > 1 else None,  # one wavelength: nothing to draw from
        share,
        irradiance,
        width,
        reff_acc=GRID_REFF_ACC,
        channel_irradiance=np.array([weight.sum() / (weight / irradiance).sum()]),
        sampling_note=note,
    )


def _reptran_cloudct_spectrum(weighted: bool) -> Spectrum:
    """The "reptran_cloudct" (`weighted`) and "reptran_cloudct_support" band sets: the CloudCT camera as one
    channel of REPTRAN internal bands. The bands are those of SMART-G's coarse solar REPTRAN file
    (SOLAR_REPTRAN_FILE) over the camera's support (cloudct_response.support_nm()); SMART-G treats the gas
    absorption of each internal band by the correlated-k method. An internal band stands for the fraction
    `weight` (the quadrature weight) of its band's width, so it gets
        w = response x solar irradiance (`extra`) x band width x weight,
    the response being the camera's curve at the band's centre (`weighted`) or 1. The channel is
    sum(w x reflectance) / sum(w), and the photons' wavelengths are drawn in proportion to w, as in the grid
    band sets. The saved per-wavelength data use the internal bands' representative wavelengths, with
    `bin_width` = band width x weight and `solar` = extra, so the processing tool's
    response x solar x bin width is the same w."""
    from swac import cloudct_response
    from smartg.bandset import BandSet
    from smartg.cdf import icdf
    from smartg.reptran import Reptran

    low, high = cloudct_response.support_nm()
    internal = Reptran(SOLAR_REPTRAN_FILE).to_smartg(lmin=low, lmax=high).l  # sorted by representative wavelength
    if not internal:
        raise ValueError(f"no REPTRAN internal band between {low:g} and {high:g} nm")
    centre = np.array([0.5 * (float(i.band.wmin) + float(i.band.wmax)) for i in internal])
    band_width = np.array([float(i.band.wmax) - float(i.band.wmin) for i in internal])
    quadrature = np.array([float(i.weight) for i in internal])
    extra = np.array([float(i.extra) for i in internal])
    representative = np.array([float(i.w) for i in internal])
    bin_width = band_width * quadrature
    if weighted:
        nm, eta = cloudct_response.load_cloudct_response()
        response = np.interp(centre, nm, eta, left=0.0, right=0.0)
        label = f"CloudCT camera {low:.0f}-{high:.0f} nm (REPTRAN)"
        note = (
            "One channel (the CloudCT camera, REPTRAN internal bands): all the photons are shared in proportion to\n"
            "the camera's response x irradiance x band width x quadrature weight"
        )
    else:
        response = np.ones_like(centre)
        label = f"CloudCT support {low:.0f}-{high:.0f} nm, uniform response (REPTRAN)"
        note = (
            "One channel (the CloudCT camera's support, response taken as uniform, REPTRAN internal bands): all the\n"
            "photons are shared in proportion to irradiance x band width x quadrature weight"
        )
    weight = response * extra * bin_width
    share = weight / weight.sum()
    return Spectrum(
        (label,),
        BandSet(internal),
        np.zeros(len(internal), dtype=int),
        weight,
        icdf(share).astype(np.int64),
        share,
        extra,
        bin_width,
        reff_acc=GRID_REFF_ACC,
        channel_irradiance=np.array([weight.sum() / (weight / extra).sum()]),
        representative_nm=representative,
        sampling_note=note,
    )


def _grid_modis_spectrum(channel: str, grid_step_nm: float) -> Spectrum:
    """The "grid_modis" band set: one SMART-G run per MODIS band (b03 blue, b04 green, b01 red).
    A run simulates only the wavelengths inside its band (the band limits stored in SMART-G's
    MODIS REPTRAN file), in bins of about `grid_step_nm`, and draws each photon's wavelength with
    probability proportional to the solar irradiance x bin width (the response is 1 inside the
    band): no wavelength has probability zero, so SMART-G's sampling table stays small. The
    channel is the weighted mean sum(w x reflectance) / sum(w) over its band, w = irradiance x
    bin width, as in the "grid" band set. Each run gets an equal share of the photons."""
    import re

    from smartg.cdf import icdf
    from smartg.reptran import Reptran

    wanted = [name for name in CHANNEL_BAND if channel in (CHANNEL_ALL, name)]  # blue, green, red
    reptran = Reptran(MODIS_REPTRAN_FILE)
    matches = [(re.search(r"modis_(?:terra|aqua)_b\d\d", str(n)), i) for i, n in enumerate(reptran.band_names)]
    by_name = {m.group(0): i for m, i in matches if m is not None}
    parts = []
    for name in wanted:
        band = reptran.band(by_name[MODIS_CHANNELS[name]])
        low, high = float(band.wmin), float(band.wmax)
        n_bins = max(1, int(round((high - low) / grid_step_nm)))
        edges = np.linspace(low, high, n_bins + 1)
        mid = 0.5 * (edges[:-1] + edges[1:])
        width = np.diff(edges)
        irradiance = solar_irradiance_bins(tuple(float(e) for e in edges))
        weight = irradiance * width
        share = weight / weight.sum()
        parts.append(
            Spectrum(
                (f"MODIS {MODIS_CHANNELS[name][-3:]} ({low:.0f}-{high:.0f} nm), grid",),
                mid,
                np.zeros(n_bins, dtype=int),
                weight,
                icdf(share).astype(np.int64) if n_bins > 1 else None,  # one wavelength: nothing to draw from
                share,
                irradiance,
                width,
                reff_acc=GRID_REFF_ACC,
                channel_irradiance=np.array([weight.sum() / width.sum()]),
            )
        )
    n_runs = len(parts)
    return Spectrum(
        tuple(part.labels[0] for part in parts),
        np.concatenate([part.run_wavelength for part in parts]),
        np.concatenate([np.full(len(part.run_wavelength), k) for k, part in enumerate(parts)]),
        np.concatenate([part.weight for part in parts]),
        None,  # each part has its own wavelength_proba
        np.concatenate([part.sampling for part in parts]) / n_runs,  # the share of all the photons
        np.concatenate([part.solar for part in parts]),
        np.concatenate([part.bin_width for part in parts]),
        reff_acc=GRID_REFF_ACC,
        channel_irradiance=np.concatenate([part.channel_irradiance for part in parts]),
        parts=tuple(parts),
    )


def config_spectrum(config: "PlaygroundConfig") -> Spectrum:
    """The Spectrum a config asks for: its band set, channel and grid settings."""
    return make_spectrum(
        config.band_set, config.channel, tuple(config.grid_range_nm), float(config.grid_step_nm),
        float(config.wavelength_nm),
    )


def viewing_direction_km(
    satellite_position_km: np.ndarray, off_nadir_deg: float, azimuth_deg: float
) -> np.ndarray:
    """Unit vector, from the satellite, pointing `off_nadir_deg` away from
    straight down (nadir, i.e. toward Earth's center) at `azimuth_deg` -
    the same convention as base.zenith_azimuth_deg() (counterclockwise
    from local east, see base.enu_basis_km()), just built the opposite
    way: an angle in, rather than a vector out.

    0 deg off-nadir is straight down regardless of azimuth. The true
    horizon (ray exactly tangent to Earth) is at
    ``degrees(arccos(EARTH_RADIUS_KM / |satellite_position_km|))`` from
    nadir; azimuth_deg is unused there but must still be given."""
    east, north, up = base.enu_basis_km(satellite_position_km)
    down = -up
    theta = np.radians(off_nadir_deg)
    phi = np.radians(azimuth_deg)
    horizontal = east * np.cos(phi) + north * np.sin(phi)
    direction = down * np.cos(theta) + horizontal * np.sin(theta)
    return direction / np.linalg.norm(direction)


def build_surface(
    surface: str = SURFACE_LAMBERTIAN, wind_speed_ms: float = DEFAULT_WIND_SPEED_MS
):
    """The surface under the cloud field.

    SURFACE_LAMBERTIAN is base.py's flat dark ground (albedo
    base.SMARTG_SURFACE_ALBEDO). SURFACE_OCEAN is a Cox-Munk rough sea at
    `wind_speed_ms` (m/s), reflection only (sur=1, brdf=True) with wave
    shadowing: it gives sun glint and angle-dependent Fresnel reflection,
    but no light enters the water, so there is no water-leaving radiance
    (no blue-green sea colour). It applies over the whole domain."""
    from smartg.albedo import AlbedoCst
    from smartg.surface import LambSurface, RoughSurface

    if surface == SURFACE_OCEAN:
        return RoughSurface(wind=wind_speed_ms, sur=1, brdf=True, wave_shadow=True)
    if surface == SURFACE_LAMBERTIAN:
        return LambSurface(alb=AlbedoCst(base.SMARTG_SURFACE_ALBEDO))
    raise ValueError(f"surface must be one of {SURFACES}, not {surface!r}")


@dataclass(frozen=True)
class Environment:
    """What surrounds the cloud: the aerosol and the gas amounts of the
    atmosphere, and whether light enters the sea. The defaults (no aerosol,
    the AFGL profile's own gas amounts, a reflecting-only sea) are what the
    playground simulated before these settings existed.

    `aerosol_model` is an OPAC mixture (AEROSOL_MODELS) with optical depth
    `aod_550` at 550 nm, or "none". `ozone_dobson`, `water_vapour_g_cm2` and
    `surface_pressure_hpa` rescale the AFGL profile when not None.
    `water_body` (ocean surface only) lets light through the air-water interface into
    a water column of pure water and chlorophyll-bearing particles
    (`chlorophyll_mg_m3`), so the sea has its water-leaving light (its colour). With
    `water_model` "measured" the colour is instead that of the measured spectrum in
    `sea_spectrum_file` (see load_sea_spectrum()), and the chlorophyll is not used."""

    aerosol_model: str = AEROSOL_NONE
    aod_550: float = DEFAULT_AOD_550
    ozone_dobson: float | None = None
    water_vapour_g_cm2: float | None = None
    surface_pressure_hpa: float | None = None
    water_body: bool = False
    chlorophyll_mg_m3: float = DEFAULT_CHLOROPHYLL_MG_M3
    atmosphere_profile: str | None = None  # an AFGL profile name; None: base.SMARTG_AFGL_PROFILE
    water_model: str = WATER_CHLOROPHYLL
    sea_spectrum_file: str = DEFAULT_SEA_SPECTRUM_FILE  # relative: see paths.data_file()
    matte_offset: float | None = None  # water_model "matte": the albedo offset, None = MATTE_OFFSET
    # True: no atmosphere at all (no air molecules, gases or aerosol): the sun lights the surface
    # directly and the sensor sees it without path radiance or attenuation. Clear sky only.
    no_atmosphere: bool = False


def build_atmosphere_1d(lat_deg: float, environment: Environment | None = None):
    """The molecular atmosphere (AFGL profile at `lat_deg`, rescaled by the
    environment's gas amounts) with its aerosol, as an Atm1D."""
    from smartg.atmosphere import AerOPAC, Atm1D

    environment = environment or Environment()
    aerosols = []
    if environment.aerosol_model != AEROSOL_NONE and environment.aod_550 > 0.0:
        aerosols.append(AerOPAC(environment.aerosol_model, environment.aod_550, 550.0, rh_mix=AEROSOL_RH_PERCENT))
    return Atm1D(
        environment.atmosphere_profile or base.SMARTG_AFGL_PROFILE,
        comp=aerosols or None,
        lat=lat_deg,
        p0=environment.surface_pressure_hpa,
        tco3=environment.ozone_dobson,
        tcwp=environment.water_vapour_g_cm2,
    )


def smartg_run_options(environment: Environment | None = None) -> dict:
    """Extra keyword arguments for Smartg.run() that the environment needs."""
    if (environment is not None and not environment.no_atmosphere
            and environment.aerosol_model != AEROSOL_NONE and environment.aod_550 > 0.0):
        return {"n_icdf": AEROSOL_N_ICDF}
    return {}


def load_sea_spectrum(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """(wavelength in nm, Rrs in 1/sr) of a sea spectrum CSV: two columns, `#` lines are
    comments. A relative path is taken from the current folder, or else from SWaC's own data
    (see paths.data_file())."""
    path = paths.data_file(path)
    data = np.loadtxt(path, delimiter=",", comments="#", ndmin=2)
    if data.shape[1] != 2 or data.shape[0] < 2:
        raise ValueError(f"{path}: expected two columns (wavelength in nm, Rrs in 1/sr) and at least two rows")
    order = np.argsort(data[:, 0])
    wavelength_nm, rrs = data[order, 0], data[order, 1]
    if np.any(np.diff(wavelength_nm) <= 0) or np.any(rrs < 0.0):
        raise ValueError(f"{path}: wavelengths must be distinct and Rrs not negative")
    return wavelength_nm, rrs


def subsurface_reflectance(rrs: np.ndarray) -> np.ndarray:
    """The subsurface irradiance reflectance R(0-) = Eu(0-)/Ed(0-) that SMART-G's WaterRw
    takes, from the remote-sensing reflectance Rrs above the surface (1/sr): see
    RRS_ZETA, RRS_GAMMA and SEA_Q_FACTOR."""
    rrs = np.asarray(rrs, dtype=float)
    subsurface_rrs = rrs / (RRS_ZETA + RRS_GAMMA * rrs)  # inverts Rrs = ZETA rrs / (1 - GAMMA rrs)
    return SEA_Q_FACTOR * subsurface_rrs


def build_sea_reflector(sea_spectrum_file: str):
    """SMART-G's WaterRw for the measured sea spectrum in `sea_spectrum_file`: a diffuse
    reflector just under the surface with R(0-) from subsurface_reflectance(). The
    spectrum is held constant beyond its first and last wavelength (SMART-G would extend
    it linearly, to negative values)."""
    from smartg.albedo import AlbedoSpectrum
    from smartg.water import WaterRw

    wavelength_nm, rrs = load_sea_spectrum(sea_spectrum_file)
    wavelength_nm = np.concatenate([[100.0], wavelength_nm, [4000.0]])
    rrs = np.concatenate([[rrs[0]], rrs, [rrs[-1]]])
    return WaterRw(alb=AlbedoSpectrum(subsurface_reflectance(rrs), wavelength_nm))


def build_matte_sea(sea_spectrum_file: str, matte_offset: float | None = None):
    """SMART-G's LambSurface for the "matte" sea: a flat diffuse surface of albedo
    pi * Rrs + offset for the measured Rrs spectrum of `sea_spectrum_file`. pi * Rrs
    reproduces the measured water-leaving radiance (a Lambertian surface of albedo A under an
    irradiance E sends the radiance A E / pi); the offset stands for the sky light the real sea
    reflects, which depends on how bright the sky is. `matte_offset` is that offset, the same
    at every wavelength; None: the per-wavelength MATTE_OFFSET fitted for a clear sky. There
    is no rough sea, so no glint and no Fresnel reflection (and no polarization from the sea
    surface). The spectrum is held constant beyond its first and last wavelength."""
    from smartg.albedo import AlbedoSpectrum
    from smartg.surface import LambSurface

    wavelength_nm, rrs = load_sea_spectrum(sea_spectrum_file)
    wavelength_nm = np.concatenate([[100.0], wavelength_nm, [4000.0]])
    rrs = np.concatenate([[rrs[0]], rrs, [rrs[-1]]])
    if matte_offset is None:
        offset = np.interp(wavelength_nm, MATTE_OFFSET_WAVELENGTH_NM, MATTE_OFFSET)  # held constant outside
    else:
        offset = matte_offset
    return LambSurface(alb=AlbedoSpectrum(np.pi * rrs + offset, wavelength_nm))


def build_ocean(surface: str, wind_speed_ms: float, environment: Environment | None = None):
    """(surface, water) to pass to SMART-G. For SURFACE_OCEAN with the environment's
    `water_body`: a rough sea that also transmits (sur=3), over either a Water1D column
    (water_model "chlorophyll") or a measured-spectrum reflector (water_model "measured",
    see build_sea_reflector()), so the water-leaving light is simulated; or, for water_model
    "matte", a Lambertian surface (build_matte_sea()) and no water; otherwise build_surface()
    and no water."""
    environment = environment or Environment()
    if surface == SURFACE_OCEAN and environment.water_body and environment.water_model == WATER_MATTE:
        return build_matte_sea(environment.sea_spectrum_file, environment.matte_offset), None
    if surface == SURFACE_OCEAN and environment.water_body:
        from smartg.surface import RoughSurface
        from smartg.water import HydrosolPR, Water1D

        sea = RoughSurface(wind=wind_speed_ms, sur=3, wave_shadow=True)
        if environment.water_model == WATER_MEASURED:
            return sea, build_sea_reflector(environment.sea_spectrum_file)
        return sea, Water1D(comp=[HydrosolPR(chl=environment.chlorophyll_mg_m3)])
    return build_surface(surface, wind_speed_ms), None


@dataclass(frozen=True)
class CloudSource:
    """The 3D cloud a render uses: a cloud file (a netCDF file built from BOMEX,
    or a text file in the format of cumulus.dat; see cumulus_file.read_cloud_field()),
    and the droplet phase function ("mie": SMART-G's water-cloud table, or "hg":
    Henyey-Greenstein with asymmetry parameter `g`)."""

    path: Path
    phase_function: str = cloud_microphysics.PHASE_MIE
    g: float = DEFAULT_HG_G

    @property
    def center_height_km(self) -> float:
        """Height of the middle of the cloud layers, which the satellites aim at."""
        return base.cloud_field_center_height_km(self.path)


def bundled_cloud(
    phase_function: str = cloud_microphysics.PHASE_MIE, g: float = DEFAULT_HG_G
) -> CloudSource:
    """SMART-G's bundled cumulus.dat (base.SMARTG_3D_CLOUD_PATH)."""
    return CloudSource(base.SMARTG_3D_CLOUD_PATH, phase_function, g)


def bomex_cloud_file(
    netcdf_path: Path | str,
    extinction: str,
    crop_cells: int = 0,
    on_status: Callable[[str], None] | None = None,
) -> Path:
    """The cloud file for a BOMEX dataset, a compressed netCDF file (see
    cumulus_file.write_cloud_netcdf()) created in GENERATED_CLOUD_DIR if it is
    not there yet (a full dataset takes about half a minute) and reused after
    that. The file name carries a hash of the
    dataset (path, size, modification time) and of the settings that shape the
    cloud: the extinction method and the crop. `crop_cells` > 0 crops a square
    of that many cells around the column with the largest optical depth, 0
    keeps the whole field.

    With a cloud cache limit (cloud_cache_limit_bytes()), a reused file is
    marked as used, and building one removes the files used least recently
    until the cache fits (prune_cloud_cache())."""
    from swac.clouds import cumulus_file

    netcdf_path = Path(netcdf_path).expanduser().resolve()
    if not netcdf_path.is_file():
        raise FileNotFoundError(f"BOMEX dataset not found: {netcdf_path}")
    stat = netcdf_path.stat()
    key = hashlib.sha1(
        f"{netcdf_path}|{stat.st_size}|{int(stat.st_mtime)}|{extinction}|{crop_cells}|"
        f"{GENERATED_CLOUD_VERSION}".encode()
    ).hexdigest()[:10]
    crop_label = f"crop{crop_cells}" if crop_cells else "full"
    cloud_path = GENERATED_CLOUD_DIR / (
        f"{netcdf_path.stem}_{extinction}_{crop_label}_{key}{cumulus_file.NETCDF_SUFFIX}"
    )
    if cloud_path.exists():
        try:
            os.utime(cloud_path)  # marks it as used: the cache limit removes the files used least recently
        except OSError:
            pass
        return cloud_path

    if on_status:
        on_status(f"Building the cloud file from {netcdf_path.name} (takes a while the first time)...")
    optics = cloud_microphysics.load_cloud_optics(netcdf_path, extinction=extinction)
    crop = cumulus_file.crop_around_thickest_column(optics, crop_cells) if crop_cells else None
    comment = (
        f"{netcdf_path.name}; extinction {extinction} (Q = "
        f"{'2' if extinction == cloud_microphysics.EXTINCTION_Q2 else 'Mie'}); "
        f"w_ref {cloud_microphysics.SMARTG_W_REF_NM:g} nm; "
        f"{crop_label}; made by cumulus_file.py"
    )
    # Write under a temporary name so that a failed run leaves no half-written
    # file for the next one to reuse.
    partial = cloud_path.with_name(cloud_path.name + ".partial")
    cumulus_file.write_cloud_netcdf(optics, partial, crop, comment)
    partial.replace(cloud_path)
    prune_cloud_cache(keep=cloud_path, on_status=on_status)
    return cloud_path


def parse_size(text: str) -> int:
    """Bytes in a size such as "500MB", "2GB" or "1.5 GB" (B, KB, MB, GB, TB, in powers of 1024; a plain
    number is in MB)."""
    match = re.fullmatch(r"\s*(\d+(?:\.\d*)?|\.\d+)\s*([KMGT]?B)?\s*", text.upper())
    if not match:
        raise ValueError(f"{text!r} is not a size: write it like 500MB or 2GB")
    size = int(float(match.group(1)) * _SIZE_UNITS[match.group(2) or ""])
    if size <= 0:
        raise ValueError(f"the cloud cache limit must be more than 0, not {text!r}")
    return size


def format_size(size: int) -> str:
    for unit in ("TB", "GB", "MB", "KB"):
        if size >= _SIZE_UNITS[unit]:
            return f"{size / _SIZE_UNITS[unit]:.1f} {unit}"
    return f"{size} B"


def load_user_settings() -> dict:
    """This computer's SWaC settings (USER_SETTINGS_PATH); {} when there are none or the file is unreadable."""
    try:
        data = json.loads(USER_SETTINGS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_user_setting(name: str, value) -> None:
    """Store one of this computer's SWaC settings; None removes it."""
    data = load_user_settings()
    if value is None:
        data.pop(name, None)
    else:
        data[name] = value
    USER_SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    USER_SETTINGS_PATH.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def saved_cloud_cache_limit_bytes() -> int | None:
    """The cloud cache limit saved on this computer (the playground's Memory tab); None when there is none or
    it is not a size."""
    text = load_user_settings().get(CLOUD_CACHE_LIMIT_SETTING)
    try:
        return parse_size(text) if isinstance(text, str) and text.strip() else None
    except ValueError:
        return None


def save_cloud_cache_limit(limit_bytes: int | None) -> None:
    """Save the cloud cache limit on this computer (None: no limit), as a size such as "2GB"."""
    text = None if limit_bytes is None else f"{limit_bytes / _SIZE_UNITS['GB']:.6g}GB"
    save_user_setting(CLOUD_CACHE_LIMIT_SETTING, text)


def cloud_cache_limit_bytes() -> int | None:
    """The cloud cache's size limit in bytes, None for no limit (the default): GENERATED_CLOUD_LIMIT_BYTES
    when set (NO_CLOUD_CACHE_LIMIT: no limit), otherwise the environment variable CLOUD_CACHE_LIMIT_ENV,
    otherwise the limit saved on this computer (saved_cloud_cache_limit_bytes())."""
    if GENERATED_CLOUD_LIMIT_BYTES is not None:
        return None if GENERATED_CLOUD_LIMIT_BYTES == NO_CLOUD_CACHE_LIMIT else GENERATED_CLOUD_LIMIT_BYTES
    text = os.environ.get(CLOUD_CACHE_LIMIT_ENV, "").strip()
    if not text:
        return saved_cloud_cache_limit_bytes()
    try:
        return parse_size(text)
    except ValueError as exc:
        raise ValueError(f"${CLOUD_CACHE_LIMIT_ENV}: {exc}") from None


def cloud_cache_file_count() -> int:
    """The number of cloud files in GENERATED_CLOUD_DIR."""
    return len(_cloud_cache_files())


def cloud_cache_size_bytes() -> int:
    """The size of the cloud files in GENERATED_CLOUD_DIR."""
    return sum(size for _, size, _ in _cloud_cache_files())


def _cloud_cache_files() -> list[tuple[Path, int, float]]:
    """(path, size, last use) of the cloud files in GENERATED_CLOUD_DIR, the files used least recently first.
    Only the files bomex_cloud_file() makes (GENERATED_CLOUD_NAME) are listed."""
    files = []
    if GENERATED_CLOUD_DIR.is_dir():
        for path in GENERATED_CLOUD_DIR.iterdir():
            if not GENERATED_CLOUD_NAME.fullmatch(path.name):
                continue
            try:
                stat = path.stat()
            except OSError:  # removed meanwhile (another run)
                continue
            if path.is_file():
                files.append((path, stat.st_size, stat.st_mtime))
    return sorted(files, key=lambda item: item[2])


def prune_cloud_cache(
    keep: Path | None = None,
    limit_bytes: int | None = None,
    on_status: Callable[[str], None] | None = None,
    protect_recent: bool = True,
) -> list[Path]:
    """Remove the cloud files used least recently from GENERATED_CLOUD_DIR until the cache is no larger
    than `limit_bytes` (default: cloud_cache_limit_bytes(); nothing is removed without a limit; 0 empties
    the cache). Never removes `keep` (the file just built), a file used in the last CLOUD_CACHE_RECENT_USE_S
    seconds unless `protect_recent` is False (another run may be about to read it), or a file that cannot be
    removed (open in another program); the cache may stay over the limit because of them, which is
    reported. Returns the files removed."""
    limit = cloud_cache_limit_bytes() if limit_bytes is None else limit_bytes
    if limit is None:
        return []
    files = _cloud_cache_files()
    total = sum(size for _, size, _ in files)
    removed, freed = [], 0
    recent = datetime.now(timezone.utc).timestamp() - CLOUD_CACHE_RECENT_USE_S
    for path, size, last_use in files:
        if total <= limit:
            break
        if (keep is not None and path == keep) or (protect_recent and last_use > recent):
            continue
        try:
            path.unlink()
        except FileNotFoundError:  # removed meanwhile (another run)
            total -= size
            continue
        except OSError:  # e.g. open in another program (Windows)
            continue
        total -= size
        freed += size
        removed.append(path)
    if on_status and removed:
        on_status(f"Cloud cache over its limit ({format_size(limit)}): removed {len(removed)} cloud file(s) "
                  f"used least recently ({format_size(freed)}).")
    if on_status and total > limit:
        on_status(f"The cloud cache ({format_size(total)}) stays over its limit ({format_size(limit)}): the "
                  "files left are in use" + (" or were used in the last minute." if protect_recent else "."))
    return removed


def resolve_cloud(
    config: "PlaygroundConfig", on_status: Callable[[str], None] | None = None
) -> CloudSource | None:
    """The cloud a config asks for (building the BOMEX cloud file if needed); None
    for the clear sky."""
    if config.cloud_source == CLOUD_NONE:
        return None
    if config.cloud_source == CLOUD_BUNDLED:
        return bundled_cloud(config.phase_function, config.hg_g)
    cloud_path = bomex_cloud_file(
        config.bomex_netcdf, config.extinction_method, config.bomex_crop_cells, on_status
    )
    return CloudSource(cloud_path, config.phase_function, config.hg_g)


def build_scene_3d(
    lat_deg: float,
    periodic: bool,
    surface: str = SURFACE_LAMBERTIAN,
    wind_speed_ms: float = DEFAULT_WIND_SPEED_MS,
    cloud: CloudSource | None = None,
    spectrum: Spectrum | None = None,
    environment: Environment | None = None,
):
    """Like base.build_smartg_scene_3d(), except the domain's horizontal
    boundary condition (periodic vs. non-periodic + extended margin) is a
    parameter instead of a fixed choice - this sandbox exists specifically
    to compare the two (see the finding that led to base.py fixing on
    non-periodic, in build_smartg_scene_3d()'s own docstring), and the cloud
    (see CloudSource; default: the bundled cumulus field with its own
    water-cloud-table phase function) is a parameter too, and so is the
    `spectrum` (see Spectrum; default: the three RGB wavelengths).

    `environment` (see Environment) adds the aerosol, rescales the gas amounts and
    can add the water body of the sea.

    Returns (wavelength, atmosphere, surface, grid_3d, water): the first four as
    base.build_smartg_scene_3d() does, and the water column to pass to SMART-G's
    `water` (None unless the environment asks for a water body); `wavelength` is
    `spectrum.run_wavelength`: the array of wavelengths, or the REPTRAN bands, to
    pass to SMART-G."""
    from smartg.atmosphere import Atm3D, Cloud3D
    from smartg.grid3d import Grid3D

    from swac.clouds import cumulus_file

    cloud = cloud or bundled_cloud()
    spectrum = spectrum or make_spectrum()
    if not cloud.path.exists():
        raise FileNotFoundError(
            f"{cloud.path} not found; the bundled cumulus.dat is downloaded with "
            "base.ensure_smartg_auxdata(data_type='IPRT')."
        )

    field = cumulus_file.read_cloud_field(cloud.path)
    phase = (
        cloud_microphysics.henyey_greenstein_phase(cloud.g)
        if cloud.phase_function == cloud_microphysics.PHASE_HG
        else None  # Cloud3D then uses the phase functions of its water-cloud table
    )
    cloud_3d = Cloud3D(
        base.SMARTG_CLOUD_FNAME,
        w_ref=base.SMARTG_3D_CLOUD_W_REF_NM,
        ds=field,
        reff_acc=base.SMARTG_3D_CLOUD_REFF_ACC if spectrum.reff_acc is None else spectrum.reff_acc,
        reff_min=base.SMARTG_3D_CLOUD_REFF_MIN_UM,
        phase=phase,
    )
    grid_kwargs = {"periodic": periodic}
    if not periodic:
        grid_kwargs["horiz_extend_length"] = base.SMARTG_3D_HORIZ_EXTEND_KM
    grid_3d = Grid3D(
        field["x_bounds"].values,
        field["y_bounds"].values,
        field["z_bounds"].values,
        **grid_kwargs,
    )
    if environment is not None and environment.water_body and environment.water_model != WATER_MATTE:
        raise NotImplementedError(
            "The water body of the sea is not supported in the 3D render: SMART-G's 3D mode failed with it "
            "(KeyError 'iabs_oc'). Use water_model 'matte' for a sea colour with a cloud, or a cloud-free scene "
            "for the water body."
        )
    atm_1d = build_atmosphere_1d(lat_deg, environment)
    atmosphere = Atm3D(atm_1d=atm_1d, grid_3d=grid_3d, comp_3d=[cloud_3d])
    surface, water = build_ocean(surface, wind_speed_ms, environment)
    return spectrum.run_wavelength, atmosphere, surface, grid_3d, water


def footprint_sensors(
    grid_3d,
    width_px: int,
    height_px: int,
    pos_z: float,
    th_deg: float,
    ph_deg: float,
    periodic: bool,
    offset_east_km: float = 0.0,
    offset_north_km: float = 0.0,
    rotation_rad: float = 0.0,
    target_height_km: float | None = None,
):
    """The image's sensor grid: one sensor per pixel over the cloud field,
    all sharing one viewing direction - base.render_formation_images_3d()'s
    layout, but each pixel samples a point (a base.SENSOR_CELL_KM start cell
    kept inside one voxel), not the pixel's whole area - optionally moved by a pointing error: shifted by the ground
    offset of the actual line of sight (domain x = local east, y = local
    north, the same frame as SMART-G's azimuths) and rotated about its
    centre by the yaw error's component about the local vertical.

    Shifted pixels wrap around on a periodic domain; on a non-periodic one
    they may land in the horizontal extension (cloud-free) but not beyond."""
    xgrid = np.linspace(grid_3d.xgrid[0], grid_3d.xgrid[-1], width_px + 1)
    ygrid = np.linspace(grid_3d.ygrid[0], grid_3d.ygrid[-1], height_px + 1)

    # Same pixel order as get_sensors_grid(): row by row, x varying first.
    xx, yy = np.meshgrid(xgrid[:-1] + np.diff(xgrid) / 2.0, ygrid[:-1] + np.diff(ygrid) / 2.0)
    center_x = (xgrid[0] + xgrid[-1]) / 2.0
    center_y = (ygrid[0] + ygrid[-1]) / 2.0
    dx, dy = xx - center_x, yy - center_y
    cos_r, sin_r = np.cos(rotation_rad), np.sin(rotation_rad)
    # Move the footprint so the line of sight passes through the field's
    # centre at the cloud field's centre height (see base.slant_offset_km()).
    drift_east_km, drift_north_km = base.slant_offset_km(th_deg, ph_deg, pos_z, target_height_km)
    xx = center_x + cos_r * dx - sin_r * dy + offset_east_km - drift_east_km
    yy = center_y + sin_r * dx + cos_r * dy + offset_north_km - drift_north_km

    if periodic:
        x0, x1 = grid_3d.xgrid[0], grid_3d.xgrid[-1]
        y0, y1 = grid_3d.ygrid[0], grid_3d.ygrid[-1]
        xx = x0 + (xx - x0) % (x1 - x0)
        yy = y0 + (yy - y0) % (y1 - y0)
    elif (
        xx.min() <= grid_3d.xGRID[0]
        or xx.max() >= grid_3d.xGRID[-1]
        or yy.min() <= grid_3d.yGRID[0]
        or yy.max() >= grid_3d.yGRID[-1]
    ):
        raise ValueError(
            f"the image footprint was moved past the simulation domain's edge "
            f"(+-{grid_3d.xGRID[-1]:.1f} km) by the pointing error "
            f"({offset_east_km:+.2f} km E, {offset_north_km:+.2f} km N) and the "
            f"oblique view ({-drift_east_km:+.2f} km E, {-drift_north_km:+.2f} km N)"
        )

    return base.sensors_at(grid_3d, xx, yy, pos_z, th_deg, ph_deg)


def pointing_offset(
    commanded_point_km: np.ndarray, true_point_km: np.ndarray
) -> tuple[float, float]:
    """(east, north) km from the commanded ground point to the one the
    camera actually looks at, in the commanded point's local frame - the
    cloud field's own (x, y) frame."""
    east, north, _ = base.enu_basis_km(commanded_point_km)
    delta = true_point_km - commanded_point_km
    return float(np.dot(delta, east)), float(np.dot(delta, north))


def _run_parts(spectrum: Spectrum, n_photons: float, run) -> list:
    """Call `run(part, photons, index)` once for each SMART-G run of `spectrum` (one, except for the
    "grid_modis" band set, which has one per MODIS band) and return the results in order. With several
    runs each gets an equal share of `n_photons`, so the total is what it would be in a single run."""
    parts = spectrum.runs
    photons = n_photons if len(parts) == 1 else n_photons / len(parts)
    return [run(part, photons, index) for index, part in enumerate(parts)]


def _clear_sky_toa(ds, name: str) -> np.ndarray:
    """(views, wavelengths) of one TOA variable of a clear-sky run. SMART-G drops the wavelength
    axis when a run has a single wavelength, which then counts as one column."""
    values = ds[name]
    if "wavelength" in values.dims:
        values = values.transpose("Zenith angles", "wavelength")
    return np.asarray(values.values).reshape(values.sizes["Zenith angles"], -1)


def _toa_3d(datasets: list, name: str = "I_up (TOA)") -> np.ndarray:
    """(n_sensors, n_wavelengths): one TOA variable (the reflectance "I_up (TOA)", or a Stokes
    parameter "Q_up (TOA)", ...) of the 3D runs' datasets, the wavelengths of each run after those
    of the one before."""
    arrays = []
    for ds in datasets:
        values = np.asarray(ds[name].isel(**{"Azimuth angles": 0, "Zenith angles": 0}).values)
        arrays.append(values.reshape(len(values), -1))
    return np.concatenate(arrays, axis=1)


def _stokes_3d(datasets: list, spectrum: "Spectrum", height_px: int, width_px: int) -> dict:
    """The Stokes parameters I, Q, U, V of a 3D render, in the form render_clear_sky() gives its
    `stokes_out`: {"channels": (4, height, width, n_channels), "spectral": (4, height, width,
    n_wavelengths)}. SMART-G's backward mode (the 3D one) returns them with its backward-mode
    sign convention, kept as it is: render_clear_sky() flips the sign of U of its forward-mode run
    to match. The channel weights are linear, so they apply to each Stokes parameter alike."""
    stokes_toa = np.stack([_toa_3d(datasets, f"{name}_up (TOA)") for name in "IQUV"])  # (4, pixels, wavelengths)
    channels = np.stack([spectrum.channels(component) for component in stokes_toa])  # (4, pixels, channels)
    return {
        "channels": channels.reshape(4, height_px, width_px, spectrum.n_channels),
        "spectral": stokes_toa.reshape(4, height_px, width_px, -1),
    }


def render_view(
    satellite_position_km: np.ndarray,
    point_a_km: np.ndarray,
    sza_deg: float,
    saa_deg: float,
    periodic: bool,
    width_px: int,
    height_px: int,
    n_photons: float | None = None,
    true_point_km: np.ndarray | None = None,
    footprint_rotation_rad: float = 0.0,
    surface: str = SURFACE_LAMBERTIAN,
    wind_speed_ms: float = DEFAULT_WIND_SPEED_MS,
    cloud: CloudSource | None = None,
    channel: str = CHANNEL_ALL,
    band_set: str = BAND_SET_RGB,
    grid_range_nm: tuple[float, float] = GRID_DEFAULT_RANGE_NM,
    grid_step_nm: float = GRID_DEFAULT_STEP_NM,
    wavelength_nm: float = DEFAULT_WAVELENGTH_NM,
    spectral_out: dict | None = None,
    environment: Environment | None = None,
    stokes_out: dict | None = None,
) -> tuple[np.ndarray, float, float]:
    """Run one SMART-G 3D radiative-transfer view of the cloud field,
    centred on point_a_km, as seen from satellite_position_km, under a
    directly-chosen (not ephemeris-derived) sun direction.

    Same technique as base.render_formation_images_3d() for a single
    satellite: backward mode, one Sensor grid at the field's top aimed
    along the satellite's viewing direction, a LocalEstimate toward the
    chosen sun direction.

    Returns (reflectance array of shape (height_px, width_px,
    n_wavelengths), vza_deg, vaa_deg) - the ground-based viewing angles
    at point_a_km this run actually used (see base.viewing_angles_deg()),
    which generally differ from the satellite's own off-nadir angle.

    With a pointing error (see pointing_noise.py), `true_point_km` is where
    the actual line of sight hits the ground: the cloud field stays centred
    on the commanded point_a_km, while the image footprint moves to
    true_point_km (and turns by `footprint_rotation_rad`), viewed along the
    actual line of sight. The returned angles are then the actual ones.

    `surface`/`wind_speed_ms`: see build_surface(). `cloud`: see build_scene_3d()
    (default: the bundled cumulus field). `band_set`, `channel`, `grid_range_nm`
    and `grid_step_nm` choose what is simulated, see make_spectrum(); the
    returned reflectance has one band per channel. If `spectral_out` is a dict,
    the reflectance at every simulated wavelength, (height, width, n_wavelengths),
    is stored in it under "single". If `stokes_out` is a dict, the Stokes parameters I, Q, U, V
    of the view are stored under 0 (see _stokes_3d())."""
    base.ensure_cuda_compatible_msvc_on_path()
    from smartg.smartg import LocalEstimate, Smartg

    if n_photons is None:
        n_photons = base.SMARTG_3D_PHOTONS_PER_PIXEL * width_px * height_px
    if true_point_km is None:
        true_point_km = point_a_km
    cloud = cloud or bundled_cloud()

    lat_deg = base.geocentric_latitude_deg(point_a_km)
    spectrum = make_spectrum(band_set, channel, tuple(grid_range_nm), float(grid_step_nm), float(wavelength_nm))
    wavelength_nm, atmosphere, surface, grid_3d, water = build_scene_3d(
        lat_deg, periodic, surface, wind_speed_ms, cloud, spectrum, environment
    )
    atmosphere_profiles = [atmosphere.calc(part.run_wavelength) for part in spectrum.runs]

    pos_z = grid_3d.zGRID[-1] - base.SMARTG_3D_SENSOR_TOP_OFFSET_KM

    vza_deg, vaa_deg = base.viewing_angles_deg(
        satellite_position_km, base.aim_point_km(true_point_km, cloud.center_height_km)
    )
    offset_east_km, offset_north_km = pointing_offset(point_a_km, true_point_km)
    sensors = footprint_sensors(
        grid_3d,
        width_px,
        height_px,
        pos_z,
        th_deg=180.0 - vza_deg,
        ph_deg=(vaa_deg + 180.0) % 360.0,
        periodic=periodic,
        offset_east_km=offset_east_km,
        offset_north_km=offset_north_km,
        rotation_rad=footprint_rotation_rad,
        target_height_km=cloud.center_height_km,
    )
    le = LocalEstimate(
        th_deg=np.array([sza_deg]),
        phi_deg=np.array([saa_deg]),
        count_level=np.array([0]),  # 0 = UPTOA, see smartg.sensor.Sensor
    )

    sg = Smartg(back=True, opt3d=True)

    def run(part, photons, index):
        return sg.run(
            wavelength=part.run_wavelength,
            wavelength_proba=part.wavelength_proba,
            atmosphere=atmosphere_profiles[index],
            surface=surface,
            water=water,
            sensor=sensors,
            le=le,
            n_photons=photons,
            progress=False,
            **smartg_run_options(environment),
        )

    datasets = _run_parts(spectrum, n_photons, run)
    toa = _toa_3d(datasets)  # (pixels, wavelengths)
    reflectance = spectrum.channels(toa).reshape(height_px, width_px, spectrum.n_channels)
    if spectral_out is not None:
        spectral_out["single"] = toa.reshape(height_px, width_px, -1)
    if stokes_out is not None:
        stokes_out[0] = _stokes_3d(datasets, spectrum, height_px, width_px)
    return reflectance, vza_deg, vaa_deg


def render_clear_sky(
    views_km: list[tuple[np.ndarray, np.ndarray]],
    sza_deg: float,
    saa_deg: float,
    width_px: int,
    height_px: int,
    n_photons: float | None = None,
    surface: str = SURFACE_LAMBERTIAN,
    wind_speed_ms: float = DEFAULT_WIND_SPEED_MS,
    channel: str = CHANNEL_ALL,
    band_set: str = BAND_SET_RGB,
    grid_range_nm: tuple[float, float] = GRID_DEFAULT_RANGE_NM,
    grid_step_nm: float = GRID_DEFAULT_STEP_NM,
    wavelength_nm: float = DEFAULT_WAVELENGTH_NM,
    spectral_out: dict | None = None,
    environment: Environment | None = None,
    stokes_out: dict | None = None,
) -> list[tuple[np.ndarray, float, float]]:
    """The clear-sky scene: the atmosphere (molecules and, with the environment,
    aerosol) over the surface, no cloud. SMART-G computes it as a plane-parallel 1D
    scene, which can hold what its 3D mode cannot: the sea with its water body
    (`environment.water_body`, see build_ocean()).

    `views_km` lists the views as (satellite position, ground point) pairs, in km;
    one SMART-G run gives all of them, each as a local estimate in its own viewing
    direction. The scene is the same everywhere, so every image is uniform: the
    reflectance of the view, repeated over the (height_px, width_px) pixels. Returns,
    per view, (that image, VZA, VAA) - the ground viewing angles, as in render_view().
    `n_photons` (default: per-pixel photons x pixels) is the total of the one run.

    If `spectral_out` is a dict, the reflectance at every simulated wavelength of
    view i is stored in it under i, as an array of shape (1, 1, n_wavelengths).
    If `stokes_out` is a dict, the polarized reflectance of view i is stored under i as
    {"channels": (4, height_px, width_px, n_channels), "spectral": (4, 1, 1,
    n_wavelengths)}: the Stokes parameters I, Q, U, V (see stokes_to_polarization())."""
    base.ensure_cuda_compatible_msvc_on_path()
    from smartg.smartg import LocalEstimate, Smartg

    if n_photons is None:
        n_photons = base.SMARTG_3D_PHOTONS_PER_PIXEL * width_px * height_px
    spectrum = make_spectrum(band_set, channel, tuple(grid_range_nm), float(grid_step_nm), float(wavelength_nm))
    angles = [base.viewing_angles_deg(position_km, ground_km) for position_km, ground_km in views_km]
    lat_deg = base.geocentric_latitude_deg(views_km[0][1])
    sea, water = build_ocean(surface, wind_speed_ms, environment)

    # The sun direction goes to the run, the viewing directions to the local estimate;
    # both in the frame of viewing_angles_deg(), where the sun glint is at the sun's
    # azimuth + 180 deg.
    atmosphere = (
        None if (environment is not None and environment.no_atmosphere) else build_atmosphere_1d(lat_deg, environment)
    )

    def run(part, photons, index):
        return Smartg().run(
            wavelength=part.run_wavelength,
            wavelength_proba=part.wavelength_proba,
            atmosphere=atmosphere,
            surface=sea,
            water=water,
            th_deg=sza_deg,
            ph_deg=saa_deg,
            le=LocalEstimate(
                th_deg=np.array([vza for vza, _ in angles]),
                phi_deg=np.array([vaa for _, vaa in angles]),
                zip=True,
            ),
            n_photons=photons,
            progress=False,
        )

    datasets = _run_parts(spectrum, n_photons, run)  # one run, or one per MODIS band ("grid_modis")
    toa = np.concatenate(
        [_clear_sky_toa(ds, "I_up (TOA)") for ds in datasets], axis=1
    )  # (views, wavelengths), the wavelengths of each run after those of the one before
    channels = spectrum.channels(toa)
    if stokes_out is not None:
        # I, Q, U, V come out of the same run; the channel weights are linear, so they
        # apply to each Stokes parameter alike (DoLP and AoLP follow from the channel values).
        stokes_toa = np.concatenate(
            [
                np.stack([_clear_sky_toa(ds, f"{name}_up (TOA)") for name in "IQUV"])
                for ds in datasets
            ],
            axis=2,
        )  # (4, views, wavelengths)
        # SMART-G's forward mode (this clear-sky run) reports U with the opposite sign to its backward
        # mode (the 3D cloud run, see _stokes_3d()): the IPRT validation notebook multiplies U of a forward
        # run by -1 to reconcile them. U is flipped here so that the clear sky and the cloud scenes follow
        # the backward convention. (Verified on an empty scene: forward U = -backward U, I and Q equal.)
        stokes_toa[2] = -stokes_toa[2]
        stokes_channels = np.stack([spectrum.channels(component) for component in stokes_toa])  # (4, views, channels)
    results = []
    for index, (vza_deg, vaa_deg) in enumerate(angles):
        image = np.broadcast_to(channels[index], (height_px, width_px, spectrum.n_channels)).copy()
        results.append((image, vza_deg, vaa_deg))
        if spectral_out is not None:
            spectral_out[index] = toa[index].reshape(1, 1, -1)
        if stokes_out is not None:
            stokes_out[index] = {
                "channels": np.broadcast_to(
                    stokes_channels[:, index, None, None, :], (4, height_px, width_px, spectrum.n_channels)
                ).copy(),
                "spectral": stokes_toa[:, index].reshape(4, 1, 1, -1),
            }
    return results


def stokes_to_polarization(stokes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(4, ...) Stokes parameters I, Q, U, V -> (DoLP, AoLP in degrees), each of shape (...).
    DoLP = sqrt(Q^2 + U^2) / I is the degree of linear polarization (0 to 1);
    AoLP = atan2(U, Q) / 2 is the angle of the polarization, in [-90, 90) (a cyclic
    quantity: -90 and 90 are the same), from the reference plane SMART-G's Q and U are
    defined against: the meridian plane of the viewing direction (Q < 0 when the light is
    polarized perpendicular to it, as the Rayleigh sky is in the principal plane, i.e.
    AoLP = +-90 deg there)."""
    intensity, q, u = stokes[0], stokes[1], stokes[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        dolp = np.where(intensity > 0, np.hypot(q, u) / intensity, 0.0)
    aolp = (np.degrees(0.5 * np.arctan2(u, q)) + 90.0) % 180.0 - 90.0
    return dolp, aolp


def render_formation_frozen(
    target_km: np.ndarray,
    positions_km: np.ndarray,
    satellite_indices: list[int],
    sza_deg: float,
    saa_deg: float,
    periodic: bool,
    width_px: int,
    height_px: int,
    n_photons: float | None = None,
    pointing: dict[int, tuple[np.ndarray, float]] | None = None,
    surface: str = SURFACE_LAMBERTIAN,
    wind_speed_ms: float = DEFAULT_WIND_SPEED_MS,
    cloud: CloudSource | None = None,
    channel: str = CHANNEL_ALL,
    band_set: str = BAND_SET_RGB,
    grid_range_nm: tuple[float, float] = GRID_DEFAULT_RANGE_NM,
    grid_step_nm: float = GRID_DEFAULT_STEP_NM,
    wavelength_nm: float = DEFAULT_WAVELENGTH_NM,
    spectral_out: dict | None = None,
    environment: Environment | None = None,
    stokes_out: dict | None = None,
) -> dict[int, np.ndarray]:
    """Render the CloudCT formation's frozen-in-time geometry, exactly as
    base.py defines it (base.formation_positions_km(): satellite index
    base.NADIR_REFERENCE_INDEX looks at its own nadir, every other
    satellite looks at that same shared ground target - see
    base.render_formation_images_3d()), under a directly-chosen sun
    direction and a togglable periodic/non-periodic domain.

    Unlike base.render_formation_images_3d(), which always derives the
    sun direction from real ephemeris and always uses a non-periodic
    domain, both are free parameters here - the point of this sandbox.
    Otherwise the same technique: one shared atmosphere, built and
    `.calc()`-ed once, and one `Smartg` instance reused across a
    sequential per-satellite `run()` loop (see that function's own
    docstring for why - GPU memory scales with sensor count, so the
    satellites aren't batched into a single combined run).

    `positions_km` are the formation's satellite positions at the single
    frozen moment being rendered (see base.formation_positions_km());
    `target_km` is the shared nadir target their images are centred on
    (see base.nadir_target_km()).

    `pointing` optionally gives, per satellite index, (true ground point
    km, footprint rotation rad) for a pointing error - same meaning as
    render_view()'s `true_point_km`/`footprint_rotation_rad`; satellites
    missing from it point exactly at the target.

    Returns {satellite_index: (height_px, width_px, n_wavelengths)
    reflectance array}, for each index in `satellite_indices`. If `stokes_out` is a dict, the
    Stokes parameters I, Q, U, V of satellite i are stored under i (see _stokes_3d())."""
    base.ensure_cuda_compatible_msvc_on_path()
    from smartg.smartg import LocalEstimate, Smartg

    if n_photons is None:
        n_photons = base.SMARTG_3D_PHOTONS_PER_PIXEL * width_px * height_px
    pointing = pointing or {}
    cloud = cloud or bundled_cloud()

    lat_deg = base.geocentric_latitude_deg(target_km)
    spectrum = make_spectrum(band_set, channel, tuple(grid_range_nm), float(grid_step_nm), float(wavelength_nm))
    wavelength_nm, atmosphere, surface, grid_3d, water = build_scene_3d(
        lat_deg, periodic, surface, wind_speed_ms, cloud, spectrum, environment
    )
    atmosphere_profiles = [atmosphere.calc(part.run_wavelength) for part in spectrum.runs]

    pos_z = grid_3d.zGRID[-1] - base.SMARTG_3D_SENSOR_TOP_OFFSET_KM

    le = LocalEstimate(
        th_deg=np.array([sza_deg]),
        phi_deg=np.array([saa_deg]),
        count_level=np.array([0]),  # 0 = UPTOA, see smartg.sensor.Sensor
    )

    sg = Smartg(back=True, opt3d=True)

    images = {}
    for index in satellite_indices:
        true_point_km, rotation_rad = pointing.get(index, (target_km, 0.0))
        vza_deg, vaa_deg = base.viewing_angles_deg(
            positions_km[index], base.aim_point_km(true_point_km, cloud.center_height_km)
        )
        offset_east_km, offset_north_km = pointing_offset(target_km, true_point_km)
        sensors = footprint_sensors(
            grid_3d,
            width_px,
            height_px,
            pos_z,
            th_deg=180.0 - vza_deg,
            ph_deg=(vaa_deg + 180.0) % 360.0,
            periodic=periodic,
            offset_east_km=offset_east_km,
            offset_north_km=offset_north_km,
            rotation_rad=rotation_rad,
            target_height_km=cloud.center_height_km,
        )
        def run(part, photons, part_index, sensors=sensors):
            return sg.run(
                wavelength=part.run_wavelength,
                wavelength_proba=part.wavelength_proba,
                atmosphere=atmosphere_profiles[part_index],
                surface=surface,
                water=water,
                sensor=sensors,
                le=le,
                n_photons=photons,
                progress=False,
                **smartg_run_options(environment),
            )

        datasets = _run_parts(spectrum, n_photons, run)
        toa = _toa_3d(datasets)  # (pixels, wavelengths)
        images[index] = spectrum.channels(toa).reshape(height_px, width_px, spectrum.n_channels)
        if spectral_out is not None:
            spectral_out[index] = toa.reshape(height_px, width_px, -1)
        if stokes_out is not None:
            stokes_out[index] = _stokes_3d(datasets, spectrum, height_px, width_px)

    return images


@dataclass
class PlaygroundConfig:
    """Every setting of one playground scenario - the GUI's controls, plus
    the moment in time and the orbital elements the satellite geometry was
    computed from (the GUI places satellites at "now" from a live TLE, so a
    later headless run needs those pinned down or it would silently render
    a different geometry)."""

    tle: str  # TLE text (name line + 2 element lines) the orbit comes from
    time_utc: str  # ISO 8601 UTC moment all positions/frozen formation are at

    mode: str = SINGLE_MODE
    off_nadir_deg: float = 0.0
    view_azimuth_deg: float = 0.0
    satellites_to_render: list[int] = field(
        default_factory=lambda: [base.NADIR_REFERENCE_INDEX]
    )
    sza_deg: float = 30.0
    saa_deg: float = 90.0
    periodic: bool = False
    surface: str = SURFACE_LAMBERTIAN
    wind_speed_ms: float = DEFAULT_WIND_SPEED_MS  # only used by the ocean surface
    resolution: str = DEFAULT_RESOLUTION
    photons_per_pixel: float = base.SMARTG_3D_PHOTONS_PER_PIXEL
    # Brightness gain of the saved PNGs: (gain * reflectance) ** (1/1.8),
    # clipped to [0, 1] - see base.reflectance_to_image(). The raw reflectance
    # is saved next to each PNG (.npy), unaffected by it.
    display_gain: float = base.SMARTG_3D_DEFAULT_GAIN

    # The 3D cloud (see CLOUD_SOURCES). With "bomex", the cloud is built from
    # the droplet spectra of the netCDF dataset `bomex_netcdf`: beta (the
    # extinction coefficient) from Eq. 3 with Q = 2 ("q2") or the Mie Q of each
    # radius bin ("mie"), optionally cropped to a square of `bomex_crop_cells`
    # cells around the thickest column (0 = the whole field).
    # Which wavelengths to simulate (see CHANNELS): "all" (the three bands of
    # base.SMARTG_WAVELENGTHS_NM, the default) or one of "blue", "green", "red".
    # A single channel gives grayscale PNGs.
    channel: str = CHANNEL_ALL
    # What a channel is (see BAND_SETS): "rgb" (single wavelengths: 440, 550, 670 nm)
    # or "modis" (the MODIS Terra channels b03, b04, b01, as REPTRAN bands).
    band_set: str = BAND_SET_RGB
    # The "grid" band set: the camera's wavelength range (split into equal thirds
    # for blue, green and red) and the bin width of the wavelength grid.
    grid_range_nm: list[float] = field(default_factory=lambda: list(GRID_DEFAULT_RANGE_NM))
    grid_step_nm: float = GRID_DEFAULT_STEP_NM
    # The "single" band set: its one wavelength (nm).
    wavelength_nm: float = DEFAULT_WAVELENGTH_NM

    # The atmosphere and the sea beyond the cloud (see Environment): an OPAC aerosol
    # with optical depth `aod_550` ("none" = no aerosol), optional ozone (Dobson units),
    # water vapour (g/cm2) and surface pressure (hPa) that rescale the AFGL profile
    # (None = the profile's own).
    aerosol_model: str = AEROSOL_NONE
    aod_550: float = DEFAULT_AOD_550
    ozone_dobson: float | None = None
    water_vapour_g_cm2: float | None = None
    surface_pressure_hpa: float | None = None
    # The sea's water body (Environment.water_body, `chlorophyll_mg_m3`): only with the
    # ocean surface and no cloud (cloud_source "none"), see validate().
    water_body: bool = False
    chlorophyll_mg_m3: float = DEFAULT_CHLOROPHYLL_MG_M3
    # How the water body is represented (see WATER_MODELS): "chlorophyll", or "measured": the
    # sea has the colour of the measured spectrum in `sea_spectrum_file` (a CSV of
    # wavelength in nm and Rrs in 1/sr; a relative path is taken relative to playground_core.py).
    water_model: str = WATER_CHLOROPHYLL
    sea_spectrum_file: str = DEFAULT_SEA_SPECTRUM_FILE
    # water_model "matte" only: the albedo offset added to pi * Rrs (the sky light the sea
    # reflects), the same at every wavelength; None: MATTE_OFFSET, fitted for a clear sky.
    # About 0.02-0.03 suits an overcast sky (see theory/SMARTG_sea_model.pdf).
    matte_offset: float | None = None
    # True: no atmosphere at all (see Environment.no_atmosphere); the aerosol, gas and pressure
    # settings are then ignored. Clear sky only (cloud_source "none"), see validate().
    no_atmosphere: bool = False
    # (The polarization, the Stokes parameters I, Q, U, V per channel, is always saved, in the clear sky
    # and with a cloud: SMART-G computes it anyway. A cloud with the Henyey-Greenstein phase function
    # is not polarizing, that phase function being a scalar one; the Mie phase function is.)

    cloud_source: str = CLOUD_BUNDLED
    # The BOMEX clouds (cloud_source "bomex"), see bomex_datasets(): `bomex_selection` is "file", "files" or
    # "folder"; `bomex_folder` the folder they are in; `bomex_files` their names inside it ("file": the first
    # one; "files": all); `bomex_pattern` the files of the folder to use ("folder"; "**/" in front of it
    # includes the subfolders). `bomex_netcdf` is the one cloud a single render uses: the preview cloud of the
    # playground's Render button, or the cloud `swac simulate` is rendering. A scenario that names only
    # `bomex_netcdf` (an older one) uses that file.
    bomex_selection: str = BOMEX_ONE_FILE
    bomex_folder: str = ""
    bomex_files: list[str] = field(default_factory=list)
    bomex_pattern: str = DEFAULT_BOMEX_PATTERN
    bomex_netcdf: str = ""
    extinction_method: str = cloud_microphysics.EXTINCTION_Q2
    bomex_crop_cells: int = 0
    # Droplet phase function (either cloud source) and, for "hg", its asymmetry
    # parameter.
    phase_function: str = cloud_microphysics.PHASE_MIE
    hg_g: float = DEFAULT_HG_G

    pointing_noise_enabled: bool = False
    sigma_bias_deg: float = DEFAULT_NOISE_PARAMS["sigma_bias_deg"]
    sigma_acquisition_deg: float = DEFAULT_NOISE_PARAMS["sigma_acquisition_deg"]
    sigma_drift_deg: float = DEFAULT_NOISE_PARAMS["sigma_drift_deg"]
    drift_tau_s: float = DEFAULT_NOISE_PARAMS["drift_tau_s"]
    sigma_jitter_deg: float = DEFAULT_NOISE_PARAMS["sigma_jitter_deg"]
    yaw_factor: float = pointing_noise.DEFAULT_YAW_FACTOR
    acquisition_interval_s: float = pointing_noise.DEFAULT_ACQUISITION_INTERVAL_S
    noise_seed: int = 0

    # Headless runs only: how many renders (acquisitions) to do. Each one
    # draws fresh pointing errors, so it only means something with the
    # noise enabled.
    renders: int = 1

    def environment(self) -> Environment:
        return Environment(
            aerosol_model=self.aerosol_model,
            aod_550=self.aod_550,
            ozone_dobson=self.ozone_dobson,
            water_vapour_g_cm2=self.water_vapour_g_cm2,
            surface_pressure_hpa=self.surface_pressure_hpa,
            water_body=self.water_body,
            chlorophyll_mg_m3=self.chlorophyll_mg_m3,
            water_model=self.water_model,
            sea_spectrum_file=self.sea_spectrum_file,
            matte_offset=self.matte_offset,
            no_atmosphere=self.no_atmosphere,
        )

    def noise_params(self) -> pointing_noise.PointingNoiseParams:
        return pointing_noise.PointingNoiseParams(
            sigma_bias_deg=self.sigma_bias_deg,
            sigma_acquisition_deg=self.sigma_acquisition_deg,
            sigma_drift_deg=self.sigma_drift_deg,
            drift_tau_s=self.drift_tau_s,
            sigma_jitter_deg=self.sigma_jitter_deg,
            yaw_factor=self.yaw_factor,
            acquisition_interval_s=self.acquisition_interval_s,
        )

    def validate(self, require_dataset: bool = True) -> None:
        """Raise ValueError for a setting no front end could have produced,
        e.g. a hand-edited config file. `require_dataset=False` accepts the bomex
        cloud without a dataset path: the GUI (on a computer without the dataset) saves
        such a scenario for a server that has it, and run_bomex_headless.py supplies the path."""
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {self.mode!r}")
        if self.resolution not in RESOLUTION_PRESETS:
            raise ValueError(
                f"resolution must be one of {list(RESOLUTION_PRESETS)}, "
                f"not {self.resolution!r}"
            )
        if self.surface not in SURFACES:
            raise ValueError(f"surface must be one of {SURFACES}, not {self.surface!r}")
        if not 0.0 <= self.wind_speed_ms <= MAX_WIND_SPEED_MS:
            raise ValueError(f"wind_speed_ms must be in [0, {MAX_WIND_SPEED_MS}]")
        if self.aerosol_model not in AEROSOL_MODELS:
            raise ValueError(f"aerosol_model must be one of {AEROSOL_MODELS}, not {self.aerosol_model!r}")
        if not 0.0 <= self.aod_550 <= MAX_AOD_550:
            raise ValueError(f"aod_550 must be in [0, {MAX_AOD_550}]")
        for name, low, high in (("ozone_dobson", 100.0, 600.0), ("water_vapour_g_cm2", 0.01, 10.0), ("surface_pressure_hpa", 500.0, 1100.0)):
            value = getattr(self, name)
            if value is not None and not low <= value <= high:
                raise ValueError(f"{name} must be in [{low:g}, {high:g}] or null")
        if not 0.0 < self.chlorophyll_mg_m3 <= MAX_CHLOROPHYLL_MG_M3:
            raise ValueError(f"chlorophyll_mg_m3 must be in (0, {MAX_CHLOROPHYLL_MG_M3:g}]")
        if self.water_model not in WATER_MODELS:
            raise ValueError(f"water_model must be one of {WATER_MODELS}, not {self.water_model!r}")
        if self.water_body and self.surface != SURFACE_OCEAN:
            raise ValueError("water_body needs the ocean surface")
        if self.water_body and self.cloud_source != CLOUD_NONE and self.water_model != WATER_MATTE:
            raise ValueError(
                "with a cloud the water body needs water_model 'matte': SMART-G's 3D mode cannot hold "
                f"the water column of the sea ('{self.water_model}' needs cloud_source 'none')"
            )
        if self.matte_offset is not None and not 0.0 <= self.matte_offset <= 0.1:
            raise ValueError("matte_offset must be in [0, 0.1] or null")
        if self.water_body and self.water_model in (WATER_MEASURED, WATER_MATTE):
            try:
                load_sea_spectrum(self.sea_spectrum_file)
            except (OSError, ValueError) as exc:
                raise ValueError(f"sea_spectrum_file: {exc}") from exc
        if self.no_atmosphere and self.cloud_source != CLOUD_NONE:
            raise ValueError("no_atmosphere is only available for the clear sky (cloud_source 'none'): a cloud needs its atmosphere")
        if not 0.0 <= self.off_nadir_deg <= MAX_OFF_NADIR_DEG:
            raise ValueError(f"off_nadir_deg must be in [0, {MAX_OFF_NADIR_DEG}]")
        if not all(0 <= i < base.NUM_SATELLITES for i in self.satellites_to_render):
            raise ValueError(
                f"satellites_to_render must be indices in [0, {base.NUM_SATELLITES - 1}]"
            )
        if self.mode == FORMATION_MODE and not self.satellites_to_render:
            raise ValueError("satellites_to_render is empty")
        if not self.display_gain > 0:
            raise ValueError("display_gain must be > 0")
        if self.photons_per_pixel < 1:
            raise ValueError("photons_per_pixel must be >= 1")
        if self.renders < 1:
            raise ValueError("renders must be >= 1")
        if self.channel not in CHANNELS:
            raise ValueError(f"channel must be one of {CHANNELS}, not {self.channel!r}")
        if self.band_set not in BAND_SETS:
            raise ValueError(f"band_set must be one of {BAND_SETS}, not {self.band_set!r}")
        if len(self.grid_range_nm) != 2 or not GRID_MIN_NM <= self.grid_range_nm[0] < self.grid_range_nm[1] <= GRID_MAX_NM:
            raise ValueError(
                f"grid_range_nm must be [low, high] with {GRID_MIN_NM:g} <= low < high <= {GRID_MAX_NM:g}"
            )
        if not 0 < self.grid_step_nm <= (self.grid_range_nm[1] - self.grid_range_nm[0]) / 3:
            raise ValueError("grid_step_nm must be > 0 and at most a third of the grid range")
        if not GRID_MIN_NM <= self.wavelength_nm <= GRID_MAX_NM:
            raise ValueError(f"wavelength_nm must be between {GRID_MIN_NM:g} and {GRID_MAX_NM:g}")
        if self.cloud_source not in CLOUD_SOURCES:
            raise ValueError(f"cloud_source must be one of {CLOUD_SOURCES}, not {self.cloud_source!r}")
        if require_dataset and self.cloud_source == CLOUD_BOMEX and not self.bomex_netcdf.strip():
            raise ValueError("bomex_netcdf (the dataset's path) is required for the bomex cloud")
        if self.bomex_selection not in BOMEX_SELECTIONS:
            raise ValueError(f"bomex_selection must be one of {BOMEX_SELECTIONS}, not {self.bomex_selection!r}")
        if any(Path(name).is_absolute() or len(Path(name).parts) != 1 for name in self.bomex_files):
            raise ValueError("bomex_files are file names inside bomex_folder, not paths")
        if self.bomex_selection == BOMEX_FOLDER and not self.bomex_pattern.strip():
            raise ValueError("bomex_pattern is required for bomex_selection 'folder'")
        if self.extinction_method not in EXTINCTION_METHODS:
            raise ValueError(
                f"extinction_method must be one of {EXTINCTION_METHODS}, not {self.extinction_method!r}"
            )
        if self.bomex_crop_cells != 0 and self.bomex_crop_cells < MIN_CROP_CELLS:
            raise ValueError(f"bomex_crop_cells must be 0 (no crop) or >= {MIN_CROP_CELLS}")
        if self.phase_function not in PHASE_FUNCTIONS:
            raise ValueError(
                f"phase_function must be one of {PHASE_FUNCTIONS}, not {self.phase_function!r}"
            )
        if not -1.0 < self.hg_g < 1.0:
            raise ValueError("hg_g must be in (-1, 1)")
        if self.drift_tau_s <= 0:
            raise ValueError("drift_tau_s must be > 0")
        parse_time_utc(self.time_utc)  # raises ValueError if unparseable

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"version": CONFIG_VERSION, **asdict(self)}
        for name in PATH_SETTINGS:  # forward slashes: they work on Windows too, and on the server
            data[name] = portable_path(data[name])
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str, require_dataset: bool = True) -> "PlaygroundConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        version = data.pop("version", None)
        if version != CONFIG_VERSION:
            raise ValueError(
                f"unsupported config version {version!r} (expected {CONFIG_VERSION})"
            )
        data.pop("polarization", None)  # an older setting: the polarization is always saved now
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown config setting(s): {', '.join(unknown)}")
        missing = [name for name in ("tle", "time_utc") if name not in data]
        if missing:
            raise ValueError(f"config is missing required setting(s): {', '.join(missing)}")
        for name in PATH_SETTINGS:  # a scenario saved on Windows (older ones) has backslashes
            if isinstance(data.get(name), str):
                data[name] = portable_path(data[name])
        config = cls(**data)
        config.validate(require_dataset)
        return config


def bomex_datasets(config: PlaygroundConfig, bomex_dir: str | Path | None = None) -> list[Path]:
    """The BOMEX files the scenario's bomex_selection names, in order. `bomex_dir` replaces the scenario's
    bomex_folder (the same files, in another machine's folder). Raises ValueError when the scenario names no
    file, or its folder does not exist. The files are not opened here: one without the droplet spectrum is
    found (and skipped) by the simulation."""
    folder_text = str(bomex_dir) if bomex_dir else config.bomex_folder.strip()
    folder = Path(folder_text).expanduser() if folder_text else None

    def need_folder() -> Path:
        if folder is None:
            raise ValueError("the scenario names no BOMEX folder (bomex_folder); give one with --bomex-dir")
        return folder

    if config.bomex_selection == BOMEX_FOLDER:
        where = need_folder()
        if not where.is_dir():
            hint = ""
            if os.name != "nt" and re.match(r"^([A-Za-z]:|//)", str(where)):  # a Windows drive or network path
                hint = " (it is a Windows path: give this machine's folder with --bomex-dir)"
            raise ValueError(f"the BOMEX folder {where} does not exist{hint}")
        return sorted(p for p in where.glob(config.bomex_pattern) if p.is_file())
    if config.bomex_selection == BOMEX_SEVERAL_FILES:
        if not config.bomex_files:
            raise ValueError("bomex_selection is 'files' but bomex_files is empty")
        return [need_folder() / name for name in config.bomex_files]
    if config.bomex_files:  # one file
        return [need_folder() / config.bomex_files[0]]
    if config.bomex_netcdf.strip():  # an older scenario: only the file's full path
        path = Path(config.bomex_netcdf.strip()).expanduser()
        return [Path(bomex_dir).expanduser() / path.name if bomex_dir else path]
    raise ValueError("the scenario names no BOMEX file")


def parse_time_utc(time_utc: str) -> datetime:
    parsed = datetime.fromisoformat(time_utc)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


class PlaygroundSimulation:
    """The satellite/formation geometry frozen at one moment, plus the
    pointing-error random state - everything needed to turn a
    PlaygroundConfig into rendered images."""

    def __init__(self, satellite, t, tle_text: str, noise_seed: int = 0) -> None:
        self.satellite = satellite
        self.t = t
        self.tle_text = tle_text
        self.position_km = satellite.at(t).frame_xyz(base.itrs).km

        # The formation's positions, frozen at this same single moment t -
        # see base.formation_positions_km()/base.render_formation_images_3d().
        self.formation_time_offsets_seconds = base.formation_time_offsets_seconds(
            satellite, t
        )
        self.formation_positions_km = base.formation_positions_km(
            satellite, t, self.formation_time_offsets_seconds
        )
        self.formation_target_km = base.nadir_target_km(
            self.formation_positions_km[base.NADIR_REFERENCE_INDEX]
        )

        # Along-track direction for each satellite's camera frame (roll
        # axis): the orbit normal crossed with its position. Every
        # satellite shares the orbital plane, so one normal serves all.
        self._orbit_normal = base.orbital_normal_itrs(satellite, t)
        self.noise = pointing_noise.PointingNoise(noise_seed)

    @classmethod
    def from_config(cls, config: PlaygroundConfig) -> "PlaygroundSimulation":
        from skyfield.api import load

        satellite = base.build_satellite(config.tle)
        t = load.timescale().from_datetime(parse_time_utc(config.time_utc))
        return cls(satellite, t, config.tle, config.noise_seed)

    @property
    def time_utc(self) -> str:
        return self.t.utc_datetime().isoformat()

    def reset_noise(self, seed: int) -> None:
        self.noise.reset(seed)

    def point_a_km(self, off_nadir_deg: float, view_azimuth_deg: float) -> np.ndarray:
        """Single-satellite mode's ground point: where the chosen viewing
        ray from the satellite hits Earth's surface."""
        direction = viewing_direction_km(
            self.position_km, off_nadir_deg, view_azimuth_deg
        )
        return base.ray_sphere_intersection_km(
            self.position_km, direction, base.EARTH_RADIUS_KM
        )

    def render(
        self,
        config: PlaygroundConfig,
        on_status: Callable[[str], None] | None = None,
        cloud: CloudSource | None = None,
    ) -> str:
        """Run one acquisition of the configured scenario, save its
        image(s) under OUTPUT_DIR, and return a one-line (single) or
        multi-line (formation) description of what was done.

        With the pointing error enabled, this starts a new acquisition (see
        PointingNoise.begin_acquisition()), so successive calls walk the
        same seeded random sequence. `on_status` is called with a progress
        message just before the (slow) SMART-G run starts. `cloud` is a
        CloudSource to use instead of the one the config asks for (a script's
        own cloud file, e.g. a single voxel); the config's cloud_source must
        still be valid."""
        config.validate()
        width_px, height_px = RESOLUTION_PRESETS[config.resolution]
        if cloud is None:
            cloud = resolve_cloud(config, on_status)  # may build the BOMEX cloud file first
        if config.pointing_noise_enabled:
            self.noise.begin_acquisition()
        if config.mode == SINGLE_MODE:
            return self._render_single(config, width_px, height_px, on_status, cloud)
        return self._render_formation(config, width_px, height_px, on_status, cloud)

    def pixel_voxel_views(
        self,
        config: PlaygroundConfig,
        on_status: Callable[[str], None] | None = None,
        resolutions: list[str] | None = None,
    ) -> list[dict]:
        """pixel_voxel_statistics() for each view of the configured scenario
        (the single satellite's, or each satellite to render in formation
        mode) at each of the named `resolutions` (default: the config's own).
        Nothing is rendered; the pointing error is not applied. Uses the cloud
        the config asks for (building the BOMEX cloud file first if needed),
        read once. Returns one dict per (resolution, view): `resolution`,
        `width_px`, `height_px`, `label`, `vza_deg` and `stats`."""
        from swac.clouds import cumulus_file

        config.validate()
        resolutions = resolutions or [config.resolution]
        unknown = [name for name in resolutions if name not in RESOLUTION_PRESETS]
        if unknown:
            raise ValueError(f"unknown resolution(s) {unknown}; choose from {list(RESOLUTION_PRESETS)}")
        cloud = resolve_cloud(config, on_status)
        if cloud is None:
            raise ValueError("there is no cloud (clear sky): no voxels to count")
        field = cumulus_file.read_cloud_field(cloud.path)
        cloudy = field["ext"].values > 0
        height_km = cloud.center_height_km

        if config.mode == SINGLE_MODE:
            point_a_km = self.point_a_km(config.off_nadir_deg, config.view_azimuth_deg)
            views = [("Single satellite", self.position_km, point_a_km)]
        else:
            views = [
                (f"Satellite {index}", self.formation_positions_km[index], self.formation_target_km)
                for index in sorted(config.satellites_to_render)
            ]

        results = []
        for name in resolutions:
            width_px, height_px = RESOLUTION_PRESETS[name]
            for label, position_km, target_km in views:
                vza_deg, vaa_deg = base.viewing_angles_deg(
                    position_km, base.aim_point_km(target_km, height_km)
                )
                stats = pixel_voxel_statistics(
                    field["x_bounds"].values,
                    field["y_bounds"].values,
                    field["z_bounds"].values,
                    cloudy,
                    width_px,
                    height_px,
                    vza_deg,
                    vaa_deg,
                    height_km,
                    periodic=config.periodic,
                )
                results.append(
                    dict(resolution=name, width_px=width_px, height_px=height_px,
                         label=label, vza_deg=vza_deg, stats=stats)
                )
        return results

    def estimate_pixel_voxels(
        self,
        config: PlaygroundConfig,
        on_status: Callable[[str], None] | None = None,
    ) -> tuple[str, str]:
        """How many voxels a pixel of the configured scenario takes in, at the
        config's resolution (see pixel_voxel_views()). Returns (summary,
        details): one line per view, and the full report. Use it to pick a
        resolution: when a pixel's footprint is much smaller than a voxel,
        neighbouring pixels see the same voxels and a lower resolution gives
        the same information."""
        views = self.pixel_voxel_views(config, on_status)
        summaries = [
            format_pixel_voxel_summary(v["label"], v["stats"], v["vza_deg"], v["width_px"], v["height_px"])
            for v in views
        ]
        reports = [
            format_pixel_voxel_report(v["label"], v["stats"], v["vza_deg"], v["width_px"], v["height_px"])
            for v in views
        ]
        return "\n".join(summaries), "\n".join(reports)

    def _draw_pointing(
        self,
        key,
        position_km: np.ndarray,
        commanded_point_km: np.ndarray,
        params: pointing_noise.PointingNoiseParams,
    ):
        """Draw this acquisition's pointing error for one satellite and
        ray-trace it: returns (true ground point km, footprint rotation rad,
        short summary text)."""
        boresight = commanded_point_km - position_km
        boresight /= np.linalg.norm(boresight)
        along_track = np.cross(self._orbit_normal, position_km)
        error_rad = self.noise.draw_error_rad(key, params)
        true_direction = pointing_noise.perturbed_boresight(boresight, along_track, error_rad)
        true_point_km = base.ray_sphere_intersection_km(
            position_km, true_direction, base.EARTH_RADIUS_KM
        )
        # The yaw error turns the footprint about the boresight; on the
        # ground that's its component about the local vertical (exact at
        # nadir, an approximation off-nadir).
        _, _, up = base.enu_basis_km(commanded_point_km)
        rotation_rad = float(error_rad[2] * np.dot(boresight, up))

        los_error_deg = np.degrees(
            np.arccos(np.clip(np.dot(boresight, true_direction), -1.0, 1.0))
        )
        east_km, north_km = pointing_offset(commanded_point_km, true_point_km)
        summary = (
            f"LOS error {los_error_deg:.4f} deg, ground offset "
            f"{np.hypot(east_km, north_km):.2f} km (E {east_km:+.2f}, N {north_km:+.2f}), "
            f"yaw {np.degrees(error_rad[2]):+.4f} deg"
        )
        return true_point_km, rotation_rad, summary

    def _surface_file_suffix(self, config: PlaygroundConfig) -> str:
        """Names the sea (_ocean5ms) and the atmosphere's aerosol and gas amounts; empty
        for the original settings."""
        suffix = ""
        if config.surface == SURFACE_OCEAN:
            suffix += f"_ocean{config.wind_speed_ms:g}ms"
            if config.water_body and config.water_model in (WATER_MEASURED, WATER_MATTE):
                suffix += f"_{config.water_model}-{Path(config.sea_spectrum_file).stem}"
            elif config.water_body:
                suffix += f"_chl{config.chlorophyll_mg_m3:g}"
        if config.no_atmosphere:
            return suffix + "_noatm"
        if config.aerosol_model != AEROSOL_NONE:
            suffix += f"_{config.aerosol_model}{config.aod_550:g}"
        if any(v is not None for v in (config.ozone_dobson, config.water_vapour_g_cm2, config.surface_pressure_hpa)):
            suffix += "_gas"
        return suffix

    def _cloud_file_suffix(self, config: PlaygroundConfig) -> str:
        """Tells apart the images of different clouds and phase functions (_clearsky
        for no cloud); empty for the original settings (bundled cloud,
        water-cloud-table phase)."""
        if config.cloud_source == CLOUD_NONE:
            return "_clearsky"
        suffix = ""
        if config.cloud_source == CLOUD_BOMEX:
            crop = f"_crop{config.bomex_crop_cells}" if config.bomex_crop_cells else ""
            suffix += f"_bomex_{config.extinction_method}{crop}"
        if config.phase_function == cloud_microphysics.PHASE_HG:
            suffix += f"_hg{config.hg_g:g}"
        return suffix

    def _save_spectral(self, config: PlaygroundConfig, cube: np.ndarray | None, png_path: Path) -> None:
        """For the "grid" band set, save the reflectance at every simulated
        wavelength next to the image (<name>_spectral.npz), so that another
        camera response or sun spectrum can be applied later without a new
        render. The arrays: `reflectance` (height, width, n_wavelengths; (1, 1,
        n_wavelengths) for the clear sky, whose image is uniform),
        `wavelength_nm`, `sampling_probability` (the share of the photons each
        wavelength got), `channel_weight` and `channel_of_wavelength` (how the
        channels were combined), `channel_labels`, and `solar_irradiance_mW_m2_nm` and
        `bin_width_nm` (the sun and the width of each wavelength's bin). A wavelength that got few
        photons is noisy; only the weighted sums over a channel are smooth."""
        if config.band_set not in SPECTRAL_BAND_SETS or cube is None:
            return
        spectrum = config_spectrum(config)
        np.savez_compressed(
            png_path.with_name(f"{png_path.stem}_spectral.npz"),
            reflectance=cube.astype(np.float32),
            wavelength_nm=spectrum.wavelengths_nm,
            sampling_probability=spectrum.sampling,
            channel_weight=spectrum.weight,
            channel_of_wavelength=spectrum.group,
            channel_labels=np.array(spectrum.labels),
            solar_irradiance_mW_m2_nm=spectrum.solar,
            bin_width_nm=spectrum.bin_width,
        )
        save_wavelength_distribution_figure(
            spectrum, png_path.with_name(f"{png_path.stem}_wavelength_distribution.svg")
        )

    def _save_radiance(
        self, config: PlaygroundConfig, reflectance: np.ndarray, png_path: Path, satellite_index: int | None = None
    ) -> str:
        """Save <name>_radiance.json next to a view's reflectance, always: what is needed to turn
        the reflectance into a radiance (the channels' solar irradiance and the sun zenith angle)
        and how the image was made (band set, wavelengths, sun and view directions, time,
        satellite position, the whole scenario). With SAVE_RADIANCE, also <name>_radiance.npy
        (W m-2 um-1 sr-1, the shape of the reflectance image). Returns a line of text, or ""."""
        spectrum = config_spectrum(config)
        wavelengths = (
            spectrum.representative_nm if spectrum.representative_nm is not None
            else np.asarray(spectrum.run_wavelength, float)
        )
        group = spectrum.group if spectrum.group is not None else np.arange(len(wavelengths))
        channel_range = {
            label: [float(wavelengths[group == k].min()), float(wavelengths[group == k].max())]
            for k, label in enumerate(spectrum.labels)
            if (group == k).any()
        }
        if satellite_index is None:
            position = self.position_km
            view = {"off_nadir_deg": config.off_nadir_deg, "azimuth_deg": config.view_azimuth_deg}
        else:
            position = self.formation_positions_km[satellite_index]
            view = {"satellite_index": satellite_index, "looking_at": "the formation's common ground point"}
        description = {
            "unit": "W m-2 um-1 sr-1 (the unit of MODIS L1B radiances)",
            "formula": "radiance = reflectance * channel_irradiance * cos(sza) / pi",
            "channels": list(spectrum.labels),
            "channel_irradiance_mW_m2_nm": [float(e) for e in spectrum.channel_irradiance],
            "sza_deg": config.sza_deg,
            "saa_deg": config.saa_deg,
            "sun_distance": "1 astronomical unit (no Earth-Sun distance factor)",
            "band_set": config.band_set,
            "simulated_wavelengths_nm": [float(w) for w in wavelengths],
            "channel_of_wavelength": [int(g) for g in group],
            "channel_wavelength_range_nm": channel_range,
            "view": view,
            "time_utc": self.time_utc,
            "satellite_position_itrs_km": [float(x) for x in np.asarray(position, float)],
            "scenario": asdict(config),
        }
        png_path.with_name(f"{png_path.stem}_radiance.json").write_text(json.dumps(description, indent=2, default=str))
        if not SAVE_RADIANCE:
            return ""
        radiance = radiance_from_reflectance(reflectance, config.sza_deg, spectrum)
        np.save(png_path.with_name(f"{png_path.stem}_radiance.npy"), radiance)
        means = ", ".join(f"{label} {float(radiance[..., k].mean()):.1f}" for k, label in enumerate(spectrum.labels))
        return f"Mean radiance (W m-2 um-1 sr-1): {means}"

    def _save_polarization(self, config: PlaygroundConfig, stokes: dict | None, png_path: Path) -> str:
        """Save the polarization of one view next to its image: <name>_stokes.npy (the
        Stokes parameters I, Q, U, V per channel, shape (4, height, width, channels)), a
        figure of the degree (DoLP) and angle (AoLP) of linear polarization
        (<name>_polarization.png), and for the "grid" band set <name>_stokes_spectral.npz
        (Stokes at every simulated wavelength, shape (4, 1, 1, n_wavelengths)). Returns
        a line of text with the values, per channel."""
        if stokes is None:
            return ""
        cube = stokes["channels"]
        np.save(png_path.with_name(f"{png_path.stem}_stokes.npy"), cube)
        labels = config_spectrum(config).labels
        save_polarization_figure(cube, png_path.with_name(f"{png_path.stem}_polarization.png"), png_path.stem, labels)
        if config.band_set in SPECTRAL_BAND_SETS:
            np.savez_compressed(
                png_path.with_name(f"{png_path.stem}_stokes_spectral.npz"),
                stokes=stokes["spectral"].astype(np.float32),
                wavelength_nm=config_spectrum(config).wavelengths_nm,
            )
        dolp, aolp = stokes_to_polarization(cube)
        center = (cube.shape[1] // 2, cube.shape[2] // 2)
        return "  ".join(
            f"{label}: DoLP {100 * dolp[center][i]:.1f}% AoLP {aolp[center][i]:+.0f} deg"
            for i, label in enumerate(labels)
        )

    def _channel_file_suffix(self, config: PlaygroundConfig) -> str:
        """Names the band set (_modis) and a single-channel render (_blue, _green,
        _red); empty for the original settings."""
        if config.band_set == BAND_SET_SINGLE:  # one wavelength: the channel setting is not used
            return f"_single{config.wavelength_nm:g}nm"
        band_set = "" if config.band_set == BAND_SET_RGB else f"_{config.band_set}"
        one_channel = config.channel != CHANNEL_ALL and config.band_set not in CLOUDCT_BAND_SETS
        return band_set + (f"_{config.channel}" if one_channel else "")

    def _noise_file_suffix(self, config: PlaygroundConfig) -> str:
        if not config.pointing_noise_enabled:
            return ""
        return f"_noise_seed{config.noise_seed}_render{self.noise.acquisition}"

    def _render_single(
        self, config: PlaygroundConfig, width_px: int, height_px: int, on_status, cloud: CloudSource
    ) -> str:
        point_a_km = self.point_a_km(config.off_nadir_deg, config.view_azimuth_deg)
        if on_status:
            on_status(
                f"Rendering at {width_px}x{height_px} "
                f"(periodic={config.periodic}, off-nadir={config.off_nadir_deg:.1f} deg, "
                f"view az={config.view_azimuth_deg:.1f} deg)..."
            )

        true_point_km, rotation_rad, pointing_summary = point_a_km, 0.0, ""
        if config.pointing_noise_enabled:
            true_point_km, rotation_rad, pointing_summary = self._draw_pointing(
                "single", self.position_km, point_a_km, config.noise_params()
            )
            pointing_summary += "  |  "

        spectral: dict = {}
        stokes: dict = {}
        if cloud is None:
            [(reflectance, vza_deg, vaa_deg)] = render_clear_sky(
                [(self.position_km, true_point_km)],
                config.sza_deg,
                config.saa_deg,
                width_px,
                height_px,
                n_photons=config.photons_per_pixel * width_px * height_px,
                surface=config.surface,
                wind_speed_ms=config.wind_speed_ms,
                channel=config.channel,
                band_set=config.band_set,
                grid_range_nm=tuple(config.grid_range_nm),
                grid_step_nm=config.grid_step_nm,
                wavelength_nm=config.wavelength_nm,
                spectral_out=spectral,
                environment=config.environment(),
                stokes_out=stokes,
            )
            spectral["single"] = spectral.get(0)
        else:
            reflectance, vza_deg, vaa_deg = render_view(
                self.position_km,
                point_a_km,
                config.sza_deg,
                config.saa_deg,
                config.periodic,
                width_px,
                height_px,
                n_photons=config.photons_per_pixel * width_px * height_px,
                true_point_km=true_point_km,
                footprint_rotation_rad=rotation_rad,
                surface=config.surface,
                wind_speed_ms=config.wind_speed_ms,
                cloud=cloud,
                channel=config.channel,
                band_set=config.band_set,
                grid_range_nm=tuple(config.grid_range_nm),
                grid_step_nm=config.grid_step_nm,
                wavelength_nm=config.wavelength_nm,
                spectral_out=spectral,
                environment=config.environment(),
                stokes_out=stokes,
            )
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        path = OUTPUT_DIR / (
            f"single_offnadir{config.off_nadir_deg:.0f}_az{config.view_azimuth_deg:.0f}_"
            f"sza{config.sza_deg:.0f}_saa{config.saa_deg:.0f}_"
            f"{'periodic' if config.periodic else 'nonperiodic'}"
            f"{self._surface_file_suffix(config)}"
            f"{self._cloud_file_suffix(config)}"
            f"{self._channel_file_suffix(config)}"
            f"{self._noise_file_suffix(config)}.png"
        )
        gain = config.display_gain
        base.reflectance_to_image(reflectance, gain=gain, gamma=1.8).save(path)
        np.save(path.with_suffix(".npy"), reflectance)  # raw, un-clipped
        self._save_spectral(config, spectral.get("single"), path)
        radiance_summary = self._save_radiance(config, reflectance, path)
        polarization_summary = self._save_polarization(config, stokes.get(0), path)
        figure_path = path.with_name(f"{path.stem}_raw.png")
        save_reflectance_figure(
            reflectance, figure_path, path.stem, gain, config_spectrum(config).labels
        )
        return (
            f"{pointing_summary}"
            f"Ground VZA={vza_deg:.1f} VAA={vaa_deg:.1f} deg at point a  |  "
            f"saved {path} (+ .npy, {figure_path.name})\n"
            f"Raw reflectance:\n{reflectance_stats(reflectance, gain, labels=config_spectrum(config).labels)}"
            + (f"\n{radiance_summary}" if radiance_summary else "")
            + (f"\nPolarization: {polarization_summary}" if polarization_summary else "")
        )

    def _render_formation(
        self, config: PlaygroundConfig, width_px: int, height_px: int, on_status, cloud: CloudSource
    ) -> str:
        satellite_indices = sorted(config.satellites_to_render)
        if on_status:
            on_status(
                f"Rendering {len(satellite_indices)} satellite(s) at {width_px}x{height_px} "
                f"(periodic={config.periodic})..."
            )

        pointing = {}
        summaries = []
        if config.pointing_noise_enabled:
            params = config.noise_params()
            for index in satellite_indices:
                true_point_km, rotation_rad, summary = self._draw_pointing(
                    index,
                    self.formation_positions_km[index],
                    self.formation_target_km,
                    params,
                )
                pointing[index] = (true_point_km, rotation_rad)
                summaries.append(f"Sat {index}: {summary}")

        spectral: dict = {}
        stokes: dict = {}
        if cloud is None:
            views = [
                (self.formation_positions_km[index], pointing.get(index, (self.formation_target_km, 0.0))[0])
                for index in satellite_indices
            ]
            clear = render_clear_sky(
                views,
                config.sza_deg,
                config.saa_deg,
                width_px,
                height_px,
                n_photons=config.photons_per_pixel * width_px * height_px,
                surface=config.surface,
                wind_speed_ms=config.wind_speed_ms,
                channel=config.channel,
                band_set=config.band_set,
                grid_range_nm=tuple(config.grid_range_nm),
                grid_step_nm=config.grid_step_nm,
                wavelength_nm=config.wavelength_nm,
                spectral_out=spectral,
                environment=config.environment(),
                stokes_out=stokes,
            )
            images = {index: image for index, (image, _, _) in zip(satellite_indices, clear)}
            spectral = {index: spectral[position] for position, index in enumerate(satellite_indices)}
            stokes = {index: stokes[position] for position, index in enumerate(satellite_indices) if position in stokes}
        else:
            images = render_formation_frozen(
                self.formation_target_km,
                self.formation_positions_km,
                satellite_indices,
                config.sza_deg,
                config.saa_deg,
                config.periodic,
                width_px,
                height_px,
                n_photons=config.photons_per_pixel * width_px * height_px,
                pointing=pointing,
                surface=config.surface,
                wind_speed_ms=config.wind_speed_ms,
                cloud=cloud,
                channel=config.channel,
                band_set=config.band_set,
                grid_range_nm=tuple(config.grid_range_nm),
                grid_step_nm=config.grid_step_nm,
                wavelength_nm=config.wavelength_nm,
                spectral_out=spectral,
                environment=config.environment(),
                stokes_out=stokes,
            )
        subdir = OUTPUT_DIR / (
            f"formation_sza{config.sza_deg:.0f}_saa{config.saa_deg:.0f}_"
            f"{'periodic' if config.periodic else 'nonperiodic'}"
            f"{self._surface_file_suffix(config)}"
            f"{self._cloud_file_suffix(config)}"
            f"{self._channel_file_suffix(config)}"
            f"{self._noise_file_suffix(config)}"
        )
        subdir.mkdir(parents=True, exist_ok=True)
        gain = config.display_gain
        for index in sorted(images):
            path = subdir / f"satellite_{index:02d}.png"
            base.reflectance_to_image(images[index], gain=gain, gamma=1.8).save(path)
            np.save(path.with_suffix(".npy"), images[index])  # raw, un-clipped
            self._save_spectral(config, spectral.get(index), path)
            radiance_summary = self._save_radiance(config, images[index], path, satellite_index=index)
            polarization_summary = self._save_polarization(config, stokes.get(index), path)
            save_reflectance_figure(
                images[index],
                path.with_name(f"{path.stem}_raw.png"),
                f"{subdir.name} / satellite {index}",
                gain,
                config_spectrum(config).labels,
            )
            summaries.append(
                f"Sat {index} raw reflectance:\n{reflectance_stats(images[index], gain, labels=config_spectrum(config).labels)}"
                + (f"\nSat {index} {radiance_summary[0].lower()}{radiance_summary[1:]}" if radiance_summary else "")
                + (f"\nSat {index} polarization: {polarization_summary}" if polarization_summary else "")
            )
        return "\n".join([f"Saved {len(images)} image(s) to {subdir}", *summaries])


def pixel_voxel_statistics(
    x_bounds_km: np.ndarray,
    y_bounds_km: np.ndarray,
    z_bounds_km: np.ndarray,
    cloudy: np.ndarray,
    width_px: int,
    height_px: int,
    vza_deg: float,
    vaa_deg: float,
    target_height_km: float,
    periodic: bool = False,
    n_samples: int = 800,
    seed: int = 0,
) -> dict[str, float]:
    """How many voxels one pixel of an image takes in, for the geometry of
    footprint_sensors(): the pixels are points on a regular grid spanning the
    cloud field (pitch = field size / pixels), all looking along the same
    direction (view zenith `vza_deg`, view azimuth `vaa_deg`), the lines of
    sight crossing the field's centre at `target_height_km`.

    `cloudy` is the (nz, ny, nx) mask of voxels that hold cloud; the bounds are
    those of the cloud file. Two measures, both over the cloud layers (the
    layers from the lowest to the highest cloudy voxel):

    - `voxels_per_pixel`: the pixel's footprint area divided by the area
      a voxel casts on the plane across the line of sight (a box seen along
      direction d casts dx*dy*|dz_d| + dy*dz*|dx_d| + dx*dz*|dy_d|). Below 1
      the pixels are finer than the voxels, so neighbours see the same ones.
    - the voxels that the line of sight of sampled pixels (marched through the
      grid) crosses, and the share of them that the neighbouring pixel's line
      of sight (right and up) crosses too.

    Only the geometric line of sight is counted: photons that scatter reach
    more voxels than the line of sight does."""
    xb, yb, zb = (np.asarray(a, dtype=float) for a in (x_bounds_km, y_bounds_km, z_bounds_km))
    nz, ny, nx = cloudy.shape
    layers = np.flatnonzero(cloudy.any(axis=(1, 2)))
    if layers.size == 0:
        raise ValueError("the cloud has no cloudy voxel")
    k_lo, k_hi = int(layers[0]), int(layers[-1])  # cloud layers, inclusive
    z_lo, z_hi = float(zb[k_lo]), float(zb[k_hi + 1])

    theta = np.radians(vza_deg)
    travel_az = np.radians((vaa_deg + 180.0) % 360.0)  # direction of travel, as in the sensors
    # Horizontal shift of the line of sight per km it descends, as in slant_offset_km().
    shift_x, shift_y = np.tan(theta) * np.cos(travel_az), np.tan(theta) * np.sin(travel_az)

    x0, x1, y0, y1 = xb[0], xb[-1], yb[0], yb[-1]
    pitch_x, pitch_y = (x1 - x0) / width_px, (y1 - y0) / height_px
    cell_x = np.diff(xb).mean()
    cell_y = np.diff(yb).mean()
    cell_z = np.diff(zb[k_lo : k_hi + 2]).mean()

    direction = np.array([np.sin(theta) * np.cos(travel_az), np.sin(theta) * np.sin(travel_az), np.cos(theta)])
    voxel_area = (
        cell_x * cell_y * abs(direction[2])
        + cell_y * cell_z * abs(direction[0])
        + cell_x * cell_z * abs(direction[1])
    )
    pixel_area = pitch_x * pitch_y * np.cos(theta)
    ratio = pixel_area / voxel_area

    # March sample pixels' lines of sight through the cloud layers.
    step_km = 0.25 * min(np.diff(xb).min(), np.diff(yb).min(), np.diff(zb[k_lo : k_hi + 2]).min())
    heights = np.arange(z_hi - 1e-9, z_lo, -step_km * np.cos(theta))
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0

    def voxel_ids(i: int, j: int) -> tuple[np.ndarray, np.ndarray]:
        """(all voxels crossed, cloudy voxels crossed) by pixel column i, row j."""
        px = x0 + (i + 0.5) * pitch_x - cx
        py = y0 + (j + 0.5) * pitch_y - cy
        x = cx + px + (target_height_km - heights) * shift_x
        y = cy + py + (target_height_km - heights) * shift_y
        if periodic:
            x = x0 + (x - x0) % (x1 - x0)
            y = y0 + (y - y0) % (y1 - y0)
        ix = np.searchsorted(xb, x, side="right") - 1
        iy = np.searchsorted(yb, y, side="right") - 1
        iz = np.searchsorted(zb, heights, side="right") - 1
        inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        ix, iy, iz = ix[inside], iy[inside], iz[inside]
        ids = np.unique((iz * ny + iy) * nx + ix)
        cloudy_flat = cloudy.reshape(-1)
        return ids, ids[cloudy_flat[ids]]

    rng = np.random.default_rng(seed)
    columns = rng.integers(0, max(width_px - 1, 1), n_samples)
    rows = rng.integers(0, max(height_px - 1, 1), n_samples)
    crossed, crossed_cloudy, shared, shared_cloudy = [], [], [], []
    for i, j in zip(columns, rows):
        own_all, own_cloudy = voxel_ids(int(i), int(j))
        if own_cloudy.size == 0:
            continue  # a line of sight that misses the cloud entirely
        crossed.append(own_all.size)
        crossed_cloudy.append(own_cloudy.size)
        for di, dj in ((1, 0), (0, 1)):
            if i + di >= width_px or j + dj >= height_px:
                continue
            other_all, other_cloudy = voxel_ids(int(i) + di, int(j) + dj)
            shared.append(np.intersect1d(own_all, other_all).size / own_all.size)
            shared_cloudy.append(np.intersect1d(own_cloudy, other_cloudy).size / own_cloudy.size)

    return {
        "pitch_x_km": pitch_x,
        "pitch_y_km": pitch_y,
        "voxel_km": (cell_x, cell_y, cell_z),
        "voxels_per_pixel": ratio,
        "crossed_voxels": float(np.mean(crossed)) if crossed else 0.0,
        "crossed_cloudy_voxels": float(np.mean(crossed_cloudy)) if crossed_cloudy else 0.0,
        "shared_fraction": float(np.mean(shared)) if shared else 0.0,
        "shared_cloudy_fraction": float(np.mean(shared_cloudy)) if shared_cloudy else 0.0,
        "samples": len(crossed),
        "layers_km": (z_lo, z_hi),
        "matched_width_px": width_px * float(np.sqrt(ratio)),
        "matched_height_px": height_px * float(np.sqrt(ratio)),
    }


def format_pixel_voxel_report(
    label: str, stats: dict[str, float], vza_deg: float, width_px: int, height_px: int
) -> str:
    cx, cy, cz = stats["voxel_km"]
    ratio = stats["voxels_per_pixel"]
    if ratio < 0.9:
        verdict = (
            f"finer than the voxels: neighbouring pixels see the same ones. About "
            f"{stats['matched_width_px']:.0f} x {stats['matched_height_px']:.0f} pixels "
            f"would match the voxel size."
        )
    elif ratio > 1.1:
        verdict = (
            f"coarser than the voxels: each pixel covers several voxels but samples one line of "
            f"sight. About {stats['matched_width_px']:.0f} x {stats['matched_height_px']:.0f} pixels "
            f"would match the voxel size."
        )
    else:
        verdict = "about the size of a voxel's projection."
    return (
        f"{label} (view zenith {vza_deg:.1f} deg, {width_px}x{height_px} pixels):\n"
        f"  pixel pitch {stats['pitch_x_km'] * 1000:.0f} x {stats['pitch_y_km'] * 1000:.0f} m; "
        f"voxel {cx * 1000:.0f} x {cy * 1000:.0f} x {cz * 1000:.0f} m in the cloud layers "
        f"({stats['layers_km'][0]:.2f}-{stats['layers_km'][1]:.2f} km)\n"
        f"  voxels in a pixel's footprint: {ratio:.2f} (pixel footprint / voxel projection) - {verdict}\n"
        f"  a line of sight crosses {stats['crossed_voxels']:.0f} voxels in the cloud layers, "
        f"{stats['crossed_cloudy_voxels']:.0f} of them cloudy; its right/upper neighbour crosses "
        f"{stats['shared_fraction']:.0%} of the same voxels ({stats['shared_cloudy_fraction']:.0%} of the "
        f"cloudy ones), {stats['samples']} lines of sight sampled"
    )


def format_pixel_voxel_summary(
    label: str, stats: dict[str, float], vza_deg: float, width_px: int, height_px: int
) -> str:
    """One line per view: format_pixel_voxel_report() without the details,
    short enough for several satellites to fit in the GUI's status line."""
    return (
        f"{label} (zenith {vza_deg:.0f} deg): pixel {stats['pitch_x_km'] * 1000:.0f} m, "
        f"voxel {stats['voxel_km'][0] * 1000:.0f} m -> {stats['voxels_per_pixel']:.2f} voxels per pixel "
        f"(about {stats['matched_width_px']:.0f}x{stats['matched_height_px']:.0f} px match the voxels); "
        f"neighbours share {stats['shared_fraction']:.0%} of the voxels along the line of sight"
    )


def reflectance_stats(
    reflectance: np.ndarray,
    gain: float,
    indent: str = "  ",
    labels: tuple[str, ...] | list[str] | None = None,
) -> str:
    """One line per wavelength band describing the raw reflectance (min,
    median, 99th percentile, max) and the share of pixels the PNG's display
    gain clips to pure white, so saturation can be judged without the
    image. `labels` names the bands (default: the three RGB wavelengths)."""
    labels = make_spectrum().labels if labels is None else labels
    lines = []
    for band, label in enumerate(labels):
        values = reflectance[..., band]
        q50, q99 = np.percentile(values, [50, 99])
        clipped = float(np.mean(values * gain >= 1.0))
        lines.append(
            f"{indent}{label}: min={values.min():.4f} median={q50:.4f} "
            f"p99={q99:.4f} max={values.max():.4f}  |  clipped at gain {gain:g}: {clipped:.1%}"
        )
    return "\n".join(lines)


def save_reflectance_figure(
    reflectance: np.ndarray,
    path: Path,
    title: str,
    gain: float,
    labels: tuple[str, ...] | list[str] | None = None,
) -> None:
    """Save the raw reflectance as one heat map per wavelength band, in
    reflectance units on a shared 0-to-max colour scale (no display gain,
    gamma or clipping), with a colour bar each. Uses matplotlib's Agg
    canvas directly, so it needs no display and doesn't touch pyplot's
    global backend. `labels` names the bands (default: the three RGB wavelengths)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    labels = make_spectrum().labels if labels is None else labels

    n_bands = reflectance.shape[-1]
    vmax = float(reflectance.max())
    figure = Figure(figsize=(4.4 * n_bands, 4.6), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, n_bands, squeeze=False)[0]
    for band, axis in enumerate(axes):
        image = axis.imshow(reflectance[..., band], vmin=0.0, vmax=vmax, cmap="viridis")
        axis.set_title(labels[band])
        axis.set_xticks([])
        axis.set_yticks([])
        figure.colorbar(image, ax=axis, shrink=0.8, label="TOA reflectance")
    figure.suptitle(f"{title}  (raw; PNG gain {gain:g} clips at {1 / gain:.3g})")
    figure.savefig(path, dpi=110)


def save_polarization_figure(stokes: np.ndarray, path: Path, title: str, labels: tuple[str, ...] | list[str]) -> None:
    """Save the degree (top row, percent) and angle (bottom row, degrees, a cyclic
    colour map) of linear polarization, one column per band, from the (4, height,
    width, bands) Stokes parameters. See stokes_to_polarization()."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    dolp, aolp = stokes_to_polarization(stokes)
    n_bands = stokes.shape[-1]
    vmax = max(100.0 * float(dolp.max()), 1e-6)
    figure = Figure(figsize=(4.4 * n_bands, 8.6), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, n_bands, squeeze=False)
    for band in range(n_bands):
        top = axes[0][band].imshow(100.0 * dolp[..., band], vmin=0.0, vmax=vmax, cmap="viridis")
        axes[0][band].set_title(labels[band])
        figure.colorbar(top, ax=axes[0][band], shrink=0.8, label="DoLP (%)")
        bottom = axes[1][band].imshow(aolp[..., band], vmin=-90.0, vmax=90.0, cmap="twilight")
        figure.colorbar(bottom, ax=axes[1][band], shrink=0.8, label="AoLP (deg)")
        for axis in (axes[0][band], axes[1][band]):
            axis.set_xticks([])
            axis.set_yticks([])
    figure.suptitle(f"{title}  (linear polarization; AoLP from the view's meridian plane)")
    figure.savefig(path, dpi=110)


def save_wavelength_distribution_figure(spectrum: Spectrum, path: Path, title: str = "") -> None:
    """Save a figure of the probability that a photon is given each simulated wavelength, the
    distribution SMART-G draws the wavelength from. The format is the file's extension (".svg", a
    vector graphic, or ".pdf"). Uses matplotlib's Agg canvas directly, so it needs no display.

    "grid" band set: two panels, the solar irradiance in each wavelength bin (top) and the
    share of the photons that each wavelength gets (bottom, response x irradiance x bin
    width), the bars coloured by channel. Other band sets: SMART-G draws uniformly among the
    simulated wavelengths (the three of "rgb", the REPTRAN representative wavelengths of the
    MODIS channels), so one panel with each wavelength's probability."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    colours = ("tab:blue", "tab:green", "tab:red")
    file_format = Path(path).suffix.lstrip(".").lower() or "svg"
    if spectrum.sampling is None:
        wavelength = (
            spectrum.representative_nm
            if spectrum.representative_nm is not None
            else np.asarray(spectrum.run_wavelength, float)
        )
        group = spectrum.group if spectrum.group is not None else np.arange(len(wavelength))
        share = 100.0 / len(wavelength)
        figure = Figure(figsize=(8.0, 4.2), layout="constrained")
        FigureCanvasAgg(figure)
        axis = figure.subplots()
        for channel, label in enumerate(spectrum.labels):
            colour = colours[channel] if spectrum.n_channels == 3 else "tab:gray"
            for value in wavelength[group == channel]:
                axis.bar(value, share, width=6.0, color=colour, alpha=0.85, label=label if value == wavelength[group == channel][0] else None)
                axis.annotate(f"{share:.1f} %\n{value:.0f} nm", (value, share), ha="center", va="bottom", fontsize=9)
        axis.set_ylim(0.0, 1.7 * share)  # room for the legend above the bars
        axis.set_xlim(wavelength.min() - 60.0, wavelength.max() + 60.0)
        axis.set_xlabel("Wavelength (nm)")
        axis.set_ylabel("Probability that a photon gets the wavelength (%)")
        axis.set_title(
            f"Uniform draw among the {len(wavelength)} simulated wavelengths (SMART-G's default: no wavelength_proba)",
            fontsize=10,
        )
        axis.legend(title="channel", loc="upper center", ncol=max(1, spectrum.n_channels))
        axis.grid(alpha=0.3)
        if title:
            figure.suptitle(title)
        figure.savefig(path, format=file_format)
        return

    wavelength = spectrum.wavelengths_nm
    figure = Figure(figsize=(8.0, 6.0), layout="constrained")
    FigureCanvasAgg(figure)
    top, bottom = figure.subplots(2, 1, sharex=True)
    for channel, label in enumerate(spectrum.labels):
        mine = spectrum.group == channel
        colour = colours[channel]
        top.bar(wavelength[mine], spectrum.solar[mine], width=spectrum.bin_width[mine], color=colour, alpha=0.8, label=label)
        bottom.bar(wavelength[mine], 100.0 * spectrum.sampling[mine], width=spectrum.bin_width[mine], color=colour, alpha=0.8)
    top.set_ylabel("Solar irradiance (mW m$^{-2}$ nm$^{-1}$)")
    top.set_title("Extraterrestrial solar irradiance, mean per wavelength bin")
    top.legend(title="channel")
    if spectrum.sampling_note:
        bottom_title = spectrum.sampling_note
    elif spectrum.parts is None:
        # what the probability would be if the wavelength were drawn in proportion to the irradiance over
        # the whole range: the same shape within a channel, without the per-channel normalisation
        bottom.plot(
            wavelength, 100.0 * spectrum.solar / spectrum.solar.sum(), "k--o", ms=3, lw=1,
            label="if drawn from the solar shape over the whole range",
        )
        bottom.legend(loc="upper left", fontsize=8)
        bottom_title = (
            "Probability that a photon gets each wavelength: each channel gets 1/3 of the photons,\n"
            "shared in proportion to response x irradiance x bin width"
        )
    else:
        bottom_title = (
            f"Probability that a photon gets each wavelength: {len(spectrum.parts)} SMART-G runs, one per band,\n"
            "each with 1/3 of the photons, shared in proportion to irradiance x bin width"
        )
    bottom.set_ylabel("Probability (%)")
    bottom.set_xlabel("Wavelength (nm)")
    bottom.set_title(bottom_title, fontsize=10)
    bottom.set_ylim(0.0, 1.25 * float(spectrum.sampling.max()) * 100.0)  # room for the legend
    top.set_ylim(0.0, 1.35 * float(spectrum.solar.max()))  # room for the legend
    for axis in (top, bottom):
        axis.grid(alpha=0.3)
    if title:
        figure.suptitle(title)
    figure.savefig(path, format=file_format)


def run_config(config: PlaygroundConfig, log: Callable[[str], None] = print) -> None:
    """Run a saved scenario end to end, headlessly: build the geometry it
    was set up with, then do `config.renders` acquisitions (just one if the
    pointing error is off, since repeating a noise-free render only
    rewrites the same file)."""
    config.validate()
    simulation = PlaygroundSimulation.from_config(config)
    log(
        f"Scenario: {config.mode}, satellite geometry at {simulation.time_utc} "
        f"(TLE: {config.tle.splitlines()[0].strip()})"
    )
    spectrum = config_spectrum(config)
    labels = ", ".join(spectrum.labels)
    log(f"Band set: {config.band_set}; channel: {config.channel} ({labels})")
    if config.band_set == BAND_SET_GRID:
        log(f"Grid: {len(spectrum.run_wavelength)} wavelengths between {config.grid_range_nm[0]:g} and "
            f"{config.grid_range_nm[1]:g} nm, photons drawn in proportion to response x solar irradiance")
    if config.band_set == BAND_SET_SINGLE:
        log(f"One wavelength: {config.wavelength_nm:g} nm (the channel setting is not used)")
    if config.band_set in CLOUDCT_BAND_SETS:
        wavelengths = spectrum.wavelengths_nm
        log(f"CloudCT camera as one channel: {len(wavelengths)} wavelengths over its support "
            f"({wavelengths.min():.0f}-{wavelengths.max():.0f} nm), photons drawn in proportion to "
            + (
                "the camera's response"
                if config.band_set in (BAND_SET_GRID_CLOUDCT, BAND_SET_REPTRAN_CLOUDCT)
                else "a uniform response over the support"
            )
            + " x solar irradiance x bin width")
    if config.band_set == BAND_SET_GRID_MODIS:
        counts =", ".join(f"{len(part.run_wavelength)} in {part.labels[0]}" for part in spectrum.runs)
        log(f"{len(spectrum.runs)} SMART-G run(s), one per MODIS band, each with an equal share of the photons "
            f"(step about {config.grid_step_nm:g} nm: {counts}); photons drawn in proportion to solar irradiance x bin width")
    renders = config.renders
    if renders > 1 and not config.pointing_noise_enabled:
        log("Pointing error is off, so repeated renders would be identical: doing 1.")
        renders = 1

    for k in range(1, renders + 1):
        log(f"--- render {k}/{renders} ---")
        log(simulation.render(config, on_status=log))

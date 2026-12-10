import functools
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import requests
from PIL import Image
from skyfield.api import EarthSatellite, load
from skyfield.framelib import itrs

from swac import paths

CELESTRAK_GP_URL = "https://celestrak.org/NORAD/elements/gp.php"
CLOUDCT_SAT_NAME = "CLOUDCT"
EARTH_RADIUS_KM = 6371.0

# The formation: all satellites fly the same orbit, trailing one another
# along-track by a fixed spacing. Satellite 0's position comes straight from
# the TLE; satellites 1..N-1 are positioned relative to it.
NUM_SATELLITES = 10
SATELLITE_SPACING_KM = 100.0
# Smaller than SATELLITE_SPACING_KM so neighbours render as distinct dots
# instead of a fused chain of overlapping spheres.
SATELLITE_MARKER_SCALE_KM = 40.0
# The "5th satellite" (0-indexed) whose nadir point the whole formation
# points at.
NADIR_REFERENCE_INDEX = 4

# Each satellite's imaging sensor is modeled as a rectilinear (pinhole)
# camera with these half-angles: FOV_HALF_ANGLE_X_DEG along the formation's
# cross-track ("right") axis, FOV_HALF_ANGLE_Y_DEG along its along-track /
# orbital-normal ("up") axis.
FOV_HALF_ANGLE_X_DEG = 5.773
FOV_HALF_ANGLE_Y_DEG = 4.235


# SMART-G auxiliary datasets (aerosols, clouds, gas absorption, etc.), cached
# locally alongside base.py, same pattern as the Earth texture and TLE cache.
SMARTG_AUXDATA_DIR = paths.auxdata_dir()

# SMART-G scene setup for rendering each satellite's acquired image via
# radiative transfer. RGB-ish "true color" bands (blue/green/red), matching
# the wavelengths commonly used for true-color satellite composites.
SMARTG_WAVELENGTHS_NM = [440.0, 550.0, 670.0]

# AFGL standard atmosphere profile (auxdata data_type='atm'); a fixed
# default here rather than one picked from the ground target's latitude
# per render, for a first working pipeline - see Atm1D's `fname` doc for
# the other available profiles (tropical, sub-arctic, ...).
SMARTG_AFGL_PROFILE = "afglus"

# Uniform synthetic water-cloud layer (auxdata data_type='cld'), standing
# in for a real cloud field until/unless this app gets one - see the
# "Cloud source" decision in the project's SMART-G integration notes.
SMARTG_CLOUD_FNAME = "wc"  # water-cloud droplet model

# Flat Lambertian surface (dark, ocean-like default) beneath the cloud layer.
SMARTG_SURFACE_ALBEDO = 0.05

# SMARTG_WAVELENGTHS_NM is [blue, green, red]; this indexes it into (R, G, B)
# order for building a displayable image.
SMARTG_RGB_CHANNEL_ORDER = (2, 1, 0)


# --- 3D scene setup (real cloud spatial structure, --render-mode 3d) ---
# A real LES-simulated cumulus field (I3RC/IPRT benchmark "Case 4"), from
# the 'IPRT' SMART-G auxdata (see ensure_smartg_auxdata(data_type='IPRT')):
# 100x100x53 cells, a 6.67 x 6.67 km horizontal domain, 0-30 km altitude.
SMARTG_3D_CLOUD_PATH = SMARTG_AUXDATA_DIR / "IPRT" / "phaseB" / "grids" / "cumulus.dat"
# The file's own reference wavelength (nm) its extinction values are given
# at (see read_i3rc_cloud()) - unlike the uniform layer's cloud, this can't
# be chosen freely, since it's baked into the file's raw data.
SMARTG_3D_CLOUD_W_REF_NM = 670.0
# The bulk 'wc' cloud optical-property file only supports effective radii
# in [5, 30] um; the raw field has a few cells slightly below 5, clamped
# here rather than left to raise - the same fix SMART-G's own IPRT Phase B
# reference implementation (smartg.iprt.phase_b.build_cloud_c3) applies.
SMARTG_3D_CLOUD_REFF_MIN_UM = 5.0
SMARTG_3D_CLOUD_REFF_ACC = 1

# Non-periodic: the domain's horizontal (x, y) boundary is a hard edge
# rather than wrapping infinitely - see build_smartg_scene_3d(). An extra
# boundary margin (km, added on every side) gives photons that leave the
# native field a defined empty region to travel through before they're
# lost, rather than exiting right at the field's own edge.
#
# Confirmed by a direct comparison: turning periodicity off cuts the
# signal by roughly 30-50x for an oblique-viewing satellite (most of that
# run's signal came from multiply-scattered paths long enough to wrap
# around the domain) and removes the "grid" pattern periodic wrapping was
# producing - see SMARTG_3D_DEFAULT_GAIN.
#
# 30 km, not less: the sensors sit at the domain's top (30 km up) and an
# oblique view's sideways drift down to the clouds - see slant_offset_km() -
# moves a satellite's footprint by up to 28 km * tan(VZA), 24.6 km for the
# formation's outermost satellite (VZA 41 deg), so the margin must hold the
# footprint (the field's half-width, 3.3 km, plus that). Going from 20 to 30
# km changed a satellite's mean reflectance by about 1% (cloud-free pixels
# by 4-6%: photons can wander further out and back).
SMARTG_3D_HORIZ_EXTEND_KM = 30.0


# Photon budget per satellite image, scaled by its pixel count so noise
# stays roughly constant across resolutions (rather than a flat photon
# count spread over a growing or shrinking number of pixels). Tuned
# against a real run at 20x20: noticeably noisy already at this level: an
# actual "clean" image likely wants several times more, at the cost of
# runtime - see SMARTG_3D_RESOLUTION_PRESETS for how fast this compounds.
SMARTG_3D_PHOTONS_PER_PIXEL = 2000.0

# Tiny offset below the field's own top altitude, keeping sensors placed
# there just inside the domain instead of exactly on its boundary.
SMARTG_3D_SENSOR_TOP_OFFSET_KM = 1e-6

# Image resolution choices for the interactive "Acquire Images" GUI
# control. 4096x3000 is a real acquisition resolution, but - one Sensor
# object per pixel, in current SMART-G - is impractical to actually run at
# that count (tens of minutes of pure-Python sensor-list setup alone per
# satellite, and GPU output buffers scaling with pixel count reaching
# multi-GB per satellite): kept selectable for when that cost is
# acceptable, default is far lower.
SMARTG_3D_RESOLUTION_PRESETS = {
    "Low (64x48)": (64, 48),
    "Medium (256x192)": (256, 192),
    "High (1024x768)": (1024, 768),
    "Full (4096x3000)": (4096, 3000),
}

# Start cell of a pixel's photons. SMART-G's 3D mode only counts photons that
# start in the voxel under the sensor's centre, so a pixel-sized cell (not a
# whole number of voxels, and not aligned to them) loses part of its photons,
# unevenly from pixel to pixel: images come out too dark (by about the pixel's
# area in voxels, e.g. 25x for the default 20x20 grid over the 100x100 cloud
# field) with a grid-like pattern over the dark, flat surface. A cell of a few
# metres, kept VOXEL_EDGE_MARGIN_KM away from every voxel edge by
# inside_voxels(), loses none - see image_sensors().
SENSOR_CELL_KM = 1e-3
VOXEL_EDGE_MARGIN_KM = 2e-3

# Default brightness gain for saved 3D-mode images (see
# reflectance_to_image()): 1.0 shows the reflectance as it is, which keeps
# the bright cloud pixels unsaturated (in a 64x64 nadir render over an ocean
# surface at zenith sun the brightest reach 0.96, and reflectance_to_image()
# clips at 1); the sea is correspondingly dark. Raise it to brighten dark
# scenes at the cost of clipping the clouds, or lower it for brighter
# clouds - override with --render-gain, or display_gain in a playground
# config. (Was 25 while pixel-sized start cells darkened the images - see
# SENSOR_CELL_KM - then 9, to keep that look.)
SMARTG_3D_DEFAULT_GAIN = 1.0


# CelesTrak's own usage policy: orbital data is only refreshed server-side
# every 2 hours, and re-requesting more often than that risks a temporary
# IP block ("excessive downloads"). Cache the TLE locally and only refetch
# once it's older than this.
TLE_CACHE_PATH = paths.user_dir() / "tle_cache.txt"
TLE_CACHE_MAX_AGE_SECONDS = 2 * 3600


def fetch_tle(name: str = CLOUDCT_SAT_NAME) -> str:
    """Request the current TLE for the given satellite name from CelesTrak."""
    response = requests.get(
        CELESTRAK_GP_URL,
        params={"NAME": name, "FORMAT": "TLE"},
        timeout=10,
    )
    response.raise_for_status()

    # CelesTrak sends CRLF line endings; normalize to plain "\n" so caching
    # it with path.write_text() doesn't double them up into "\r\r\n"
    # (Windows text-mode writes translate "\n" -> "\r\n" on top of whatever
    # line endings are already in the string).
    tle = response.text.strip().replace("\r\n", "\n").replace("\r", "\n")
    if not tle:
        raise ValueError(f"No TLE data found for satellite name '{name}'")

    return tle


def get_tle(
    name: str = CLOUDCT_SAT_NAME, path: Path = TLE_CACHE_PATH
) -> str:
    """Return a TLE for `name`, preferring a fresh local cache over hitting
    CelesTrak. Falls back to a stale cache if a live fetch fails (e.g. rate
    limited), so the app keeps working - it just uses slightly older
    orbital elements - rather than hard-failing."""
    if path.exists():
        age_seconds = time.time() - path.stat().st_mtime
        if age_seconds < TLE_CACHE_MAX_AGE_SECONDS:
            return path.read_text().strip()

    try:
        tle = fetch_tle(name)
        path.write_text(tle)
        return tle
    except requests.RequestException as exc:
        if path.exists():
            print(
                f"Live TLE fetch failed ({exc}); using cached TLE from "
                f"{(time.time() - path.stat().st_mtime) / 60:.0f} min ago instead.",
                file=sys.stderr,
            )
            return path.read_text().strip()
        raise


def build_satellite(tle_text: str) -> EarthSatellite:
    """Parse raw TLE text (2 or 3 line form) into a Skyfield EarthSatellite."""
    lines = tle_text.strip().splitlines()
    if len(lines) == 3:
        name, line1, line2 = (line.strip() for line in lines)
    elif len(lines) == 2:
        name = CLOUDCT_SAT_NAME
        line1, line2 = (line.strip() for line in lines)
    else:
        raise ValueError(f"Unexpected TLE format:\n{tle_text}")

    ts = load.timescale()
    return EarthSatellite(line1, line2, name, ts)


def orbital_speed_km_per_s(satellite: EarthSatellite, t) -> float:
    """Instantaneous orbital speed (km/s) at time t."""
    return float(np.linalg.norm(satellite.at(t).velocity.km_per_s))


def formation_time_offsets_seconds(
    satellite: EarthSatellite,
    t0,
    num_satellites: int = NUM_SATELLITES,
    spacing_km: float = SATELLITE_SPACING_KM,
) -> np.ndarray:
    """Along-track time lag (seconds) for each satellite in the formation,
    trailing satellite 0 (the TLE's own position). Computed once from the
    orbital speed at t0: since every satellite flies the identical orbit
    just time-shifted, a fixed time lag keeps a ~fixed arc-length spacing
    between neighbours (exact for a circular orbit; this orbit's
    eccentricity is ~0.0008, so the approximation is essentially exact)."""
    dt_seconds = spacing_km / orbital_speed_km_per_s(satellite, t0)
    return dt_seconds * np.arange(num_satellites)


def formation_positions_km(
    satellite: EarthSatellite, t, time_offsets_seconds: np.ndarray
) -> np.ndarray:
    """Earth-fixed (ITRS) positions (num_satellites, 3) km for the whole
    formation, all *simultaneously* at time t: satellite i's inertial
    (GCRS) position equals satellite 0's own position `time_offsets_seconds`
    earlier - since every satellite retraces the identical orbital path,
    that's exactly where a trailing satellite sits right now.

    Crucially, that per-satellite GCRS position must then be converted to
    ITRS using Earth's rotation state at the single shared time t, not at
    each satellite's own shifted time - all satellites exist at the same
    real moment, against the same real, currently-rotating Earth. Using the
    per-satellite rotation instead (frame_xyz(itrs) on the shifted times)
    silently inflates the along-track spacing (~100km came out ~101km when
    tried the naive way)."""
    times = t + (-time_offsets_seconds / 86400.0)
    positions_gcrs = satellite.at(times).position.km  # shape (3, N)
    rotation = itrs.rotation_at(t)
    return positions_gcrs.T @ rotation.T


def nadir_target_km(position_km: np.ndarray) -> np.ndarray:
    """The point on Earth's (spherical) surface where the straight line
    through this position and Earth's center crosses - i.e. this position's
    nadir / sub-satellite point."""
    return EARTH_RADIUS_KM * position_km / np.linalg.norm(position_km)


def formation_pointing_vectors_km(
    positions_km: np.ndarray, reference_index: int = NADIR_REFERENCE_INDEX
) -> np.ndarray:
    """The vector (km, from each satellite toward the shared ground target)
    every satellite in the formation points along: the nadir point of
    `reference_index` (the "5th satellite"). That satellite's own vector
    comes out to nadir too, since the target is derived from its own
    position - satellite, target and Earth's center are collinear for it,
    same as the geometry the task describes."""
    target = nadir_target_km(positions_km[reference_index])
    return target - positions_km  # shape (N, 3), one row per satellite


def enu_basis_km(position_km: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The (east, north, up) unit vectors of the local East-North-Up frame
    at an Earth-fixed (ITRS) position - the reference frame SMART-G's own
    geometry convention (sun angles, and each Sensor's viewing angles) is
    defined in, see zenith_azimuth_deg().

    `up` is the local vertical: the position's own direction from Earth's
    center, exact for a sphere - the same spherical-Earth approximation
    `nadir_target_km()` uses. `east`/`north` complete a right-handed frame;
    like any ENU frame this degenerates at the geographic poles (`east` is
    undefined there), never reached by any ground target this app uses."""
    up = position_km / np.linalg.norm(position_km)
    north_pole = np.array([0.0, 0.0, 1.0])
    east = np.cross(north_pole, up)
    east /= np.linalg.norm(east)
    north = np.cross(up, east)
    return east, north, up


def zenith_azimuth_deg(direction_km: np.ndarray, origin_km: np.ndarray) -> tuple[float, float]:
    """The (zenith, azimuth) angles in degrees of `direction_km` (a vector
    from `origin_km` toward whatever is being measured - a satellite
    position, the Sun's position, ...; only its direction matters, not its
    length), in SMART-G's own local-frame convention (matches
    geoclide.vec2ang with vec_view='zenith', which is what a SMART-G
    `Sensor`'s default th_deg=0/ph_deg direction and the sun angles passed
    to `Smartg.run()` are defined against): zenith is measured from
    straight up (0 deg) at `origin_km`, and azimuth counterclockwise from
    local east (matching vec2ang's "from x+, trigonometric around z")."""
    east, north, up = enu_basis_km(origin_km)
    direction = direction_km / np.linalg.norm(direction_km)

    x = np.dot(direction, east)
    y = np.dot(direction, north)
    z = np.dot(direction, up)

    zenith_deg = np.degrees(np.arccos(np.clip(z, -1.0, 1.0)))
    azimuth_deg = np.degrees(np.arctan2(y, x)) % 360.0
    return float(zenith_deg), float(azimuth_deg)


def viewing_angles_deg(
    satellite_position_km: np.ndarray, target_km: np.ndarray
) -> tuple[float, float]:
    """Viewing zenith and azimuth angles (degrees), i.e. VZA/VAA, of a
    satellite as seen from `target_km` on the ground - the `th_deg`/`ph_deg`
    a SMART-G `Sensor` placed at `target_km` and looking up toward that
    satellite would use for backward-mode imaging, in SMART-G's local-frame
    convention (see zenith_azimuth_deg())."""
    return zenith_azimuth_deg(satellite_position_km - target_km, target_km)


def orbital_normal_itrs(satellite: EarthSatellite, t) -> np.ndarray:
    """Unit vector normal to the orbital plane (specific angular momentum
    direction, r x v), rotated into the Earth-fixed ITRS frame at time t.
    Used as a stable "up" direction for the nadir-following camera, since
    it stays perpendicular to the formation's orbital plane."""
    geocentric = satellite.at(t)
    r_gcrs = geocentric.position.km
    v_gcrs = geocentric.velocity.km_per_s
    normal_gcrs = np.cross(r_gcrs, v_gcrs)
    normal_gcrs /= np.linalg.norm(normal_gcrs)
    return itrs.rotation_at(t) @ normal_gcrs


def ray_sphere_intersection_km(
    position_km: np.ndarray,
    directions_unit: np.ndarray,
    radius_km: float = EARTH_RADIUS_KM,
) -> np.ndarray:
    """Nearest intersection of rays from `position_km` (3,), each along a
    unit direction in `directions_unit` (..., 3), with a sphere of
    `radius_km` centered on the origin. Vectorized over any leading shape
    of `directions_unit`. Discriminant is clipped at 0 (grazing hit)
    instead of going negative, so this never returns NaN even for a
    direction that technically misses the sphere - harmless here since
    every ray used in this app is within a few degrees of a boresight that
    is already known to hit Earth."""
    b = np.tensordot(directions_unit, position_km, axes=([-1], [0]))
    c = np.dot(position_km, position_km) - radius_km**2
    discriminant = np.clip(b * b - c, 0.0, None)
    t = -b - np.sqrt(discriminant)
    return position_km + t[..., None] * directions_unit


def ensure_smartg_auxdata(
    path: Path = SMARTG_AUXDATA_DIR, data_type: str | list[str] = "all"
) -> None:
    """Download SMART-G's auxiliary datasets (aerosols, clouds, gas
    absorption tables, etc.) into `path` if not already present there.
    Files already on disk are skipped automatically by `smartg.auxdata`, so
    this is safe to call on every run. Non-fatal on failure (e.g. offline),
    matching the fallback pattern used by ensure_earth_texture()."""
    from smartg.auxdata import download

    try:
        path.mkdir(parents=True, exist_ok=True)
        download(path, data_type=data_type)
    except Exception as exc:  # smartg.auxdata doesn't document a narrower type
        print(f"Could not download SMART-G auxiliary data ({exc}).", file=sys.stderr)


def build_smartg_scene_3d(lat_deg: float):
    """Build the SMART-G 3D atmosphere + surface scene used to render each
    satellite's acquired image with real cloud spatial structure: a
    standard AFGL background atmosphere carrying the real LES-simulated
    cumulus field at SMARTG_3D_CLOUD_PATH, over a flat Lambertian surface.

    Unlike build_smartg_scene()'s uniform layer, this scene is *not*
    horizontally homogeneous, so a single simulation's result is only
    valid at the specific (x, y) positions it was computed for - see
    render_formation_images_3d(), which can no longer reuse one run
    across the whole formation the way render_formation_images() does.

    The domain's horizontal boundary is non-periodic (a hard edge, with
    an empty extra margin - see SMARTG_3D_HORIZ_EXTEND_KM): a photon path
    that strays past the native 6.67 km field is lost rather than
    wrapping back into it. This trades away some real signal - a
    multiply-scattered path that would have wrapped back in under
    periodic boundaries instead just exits and is lost, so especially for
    oblique-viewing satellites the render comes out dimmer than a
    (perfectly tileable, but visually patterned) periodic domain would
    give - see SMARTG_3D_DEFAULT_GAIN and render_formation_images_3d().

    `lat_deg` feeds `Atm1D`'s Rayleigh optical-depth calculation, same as
    build_smartg_scene().

    Requires the 'atm', 'cld' and 'IPRT' SMART-G auxdata (see
    ensure_smartg_auxdata()) to already be downloaded.

    Returns (wavelength_nm, atmosphere, surface, grid_3d): pass the first
    three straight to `Smartg(opt3d=True).run(wavelength=wavelength_nm,
    atmosphere=atmosphere, surface=surface, ...)`; `grid_3d` is needed to
    place `Sensor`s in the field (see smartg.sensor.get_sensors_grid)."""
    from smartg.albedo import AlbedoCst
    from smartg.atmosphere import Atm1D, Atm3D, Cloud3D, read_i3rc_cloud
    from smartg.grid3d import Grid3D
    from smartg.surface import LambSurface

    if not SMARTG_3D_CLOUD_PATH.exists():
        raise FileNotFoundError(
            f"{SMARTG_3D_CLOUD_PATH} not found; download it with "
            "ensure_smartg_auxdata(data_type='IPRT')."
        )

    field = read_i3rc_cloud(SMARTG_3D_CLOUD_PATH)
    cloud_3d = Cloud3D(
        SMARTG_CLOUD_FNAME,
        w_ref=SMARTG_3D_CLOUD_W_REF_NM,
        ds=field,
        reff_acc=SMARTG_3D_CLOUD_REFF_ACC,
        reff_min=SMARTG_3D_CLOUD_REFF_MIN_UM,
    )
    grid_3d = Grid3D(
        field["x_bounds"].values,
        field["y_bounds"].values,
        field["z_bounds"].values,
        periodic=False,
        horiz_extend_length=SMARTG_3D_HORIZ_EXTEND_KM,
    )
    atm_1d = Atm1D(SMARTG_AFGL_PROFILE, lat=lat_deg)
    atmosphere = Atm3D(atm_1d=atm_1d, grid_3d=grid_3d, comp_3d=[cloud_3d])
    surface = LambSurface(alb=AlbedoCst(SMARTG_SURFACE_ALBEDO))

    return np.array(SMARTG_WAVELENGTHS_NM), atmosphere, surface, grid_3d


def geocentric_latitude_deg(position_km: np.ndarray) -> float:
    """The geocentric latitude (degrees) of an Earth-fixed (ITRS) position,
    on the same spherical-Earth approximation used throughout this app
    (see nadir_target_km())."""
    return float(np.degrees(np.arcsin(position_km[2] / np.linalg.norm(position_km))))


def _find_vs2022_msvc_bin_dir() -> Path | None:
    """Locate the MSVC host-compiler bin directory from a Visual Studio
    2022 install (Build Tools/Community/Professional/Enterprise, any of
    them), via Microsoft's own `vswhere` tool. Returns None if `vswhere`,
    a matching VS2022 install, or its compiler can't be found.

    Needed because SMART-G compiles a CUDA kernel via pycuda/nvcc the
    first time a `Smartg()` is built, and nvcc only accepts MSVC from
    VS2019 through VS2022 as its host compiler - a newer (or older) cl.exe
    that happens to come first on PATH makes the compile fail with
    "unsupported Microsoft Visual Studio version"."""
    vswhere = (
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
        / "Microsoft Visual Studio"
        / "Installer"
        / "vswhere.exe"
    )
    if not vswhere.exists():
        return None

    try:
        result = subprocess.run(
            [
                str(vswhere),
                "-products", "*",
                "-version", "[17.0,18.0)",  # the VS2022 generation only
                "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property", "installationPath",
                "-latest",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
    except (subprocess.SubprocessError, OSError):
        return None

    install_path = result.stdout.strip()
    if not install_path:
        return None

    version_file = (
        Path(install_path)
        / "VC" / "Auxiliary" / "Build" / "Microsoft.VCToolsVersion.default.txt"
    )
    try:
        toolset_version = version_file.read_text().strip()
    except OSError:
        return None

    bin_dir = (
        Path(install_path)
        / "VC" / "Tools" / "MSVC" / toolset_version / "bin" / "Hostx64" / "x64"
    )
    return bin_dir if (bin_dir / "cl.exe").exists() else None


def ensure_cuda_compatible_msvc_on_path() -> None:
    """Prepend a VS2022 MSVC bin directory to PATH, if one can be found
    (see _find_vs2022_msvc_bin_dir()) and isn't there already, so pycuda's
    nvcc invocation picks a host compiler it actually supports instead of
    whichever cl.exe happens to come first on PATH.

    Safe to call more than once (a no-op once applied). Also a no-op if no
    VS2022 install is found - the CUDA compile then fails on its own with
    a clearer nvcc error, rather than this function raising."""
    bin_dir = _find_vs2022_msvc_bin_dir()
    if bin_dir is None:
        return

    bin_dir_str = str(bin_dir)
    path_entries = os.environ.get("PATH", "").split(os.pathsep)
    if bin_dir_str in path_entries:
        return

    os.environ["PATH"] = bin_dir_str + os.pathsep + os.environ.get("PATH", "")
    print(f"Using MSVC host compiler for CUDA: {bin_dir_str}", file=sys.stderr)


@functools.lru_cache(maxsize=8)
def cloud_field_center_height_km(cloud_path: Path | None = None) -> float:
    """Height (km) of the middle of the cloud field's vertical extent: halfway
    between the base of its lowest and the top of its highest cloudy layer
    (1.0 and 2.44 km for the cumulus field, so 1.72 km). Read once per file
    from `cloud_path` (default: SMARTG_3D_CLOUD_PATH)."""
    from swac.clouds.cumulus_file import read_cloud_field

    field = read_cloud_field(cloud_path or SMARTG_3D_CLOUD_PATH)
    layers = np.flatnonzero((field["ext"].values > 0).any(axis=(1, 2)))
    z_bounds = field["z_bounds"].values
    return float((z_bounds[layers[0]] + z_bounds[layers[-1] + 1]) / 2.0)


def aim_point_km(ground_target_km: np.ndarray, height_km: float | None = None) -> np.ndarray:
    """The point the satellites look at: `ground_target_km` raised along its
    local vertical to `height_km` (default: the cloud field's centre height,
    cloud_field_center_height_km()). Aiming at the ground instead makes every
    slanted line of sight cross the cloud layer far from the field centre -
    see slant_offset_km()."""
    if height_km is None:
        height_km = cloud_field_center_height_km()
    up = enu_basis_km(ground_target_km)[2]
    return ground_target_km + height_km * up


def slant_offset_km(
    th_deg: float, ph_deg: float, pos_z: float, target_height_km: float | None = None
) -> tuple[float, float]:
    """(east, north) km a ray launched at height `pos_z` along the sensor
    direction (th_deg, ph_deg) - th_deg > 90 pointing down - has drifted
    sideways by the time it reaches `target_height_km` (default: the cloud
    field's centre height). A sensor is placed at the point it should see
    minus this offset, so that its line of sight passes through that point
    at the target height: the sensors sit at the domain's top (tens of km
    above the clouds), so without it an oblique view lands far from where the
    sensor is."""
    if target_height_km is None:
        target_height_km = cloud_field_center_height_km()
    drift = (pos_z - target_height_km) * np.tan(np.radians(180.0 - th_deg))
    return float(drift * np.cos(np.radians(ph_deg))), float(drift * np.sin(np.radians(ph_deg)))


def inside_voxels(coords: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Move each coordinate that lies within VOXEL_EDGE_MARGIN_KM of a
    voxel edge to that distance inside the voxel it is in (a move of a few
    metres at most), so that a sensor's whole start cell lies in a single
    voxel - see SENSOR_CELL_KM."""
    edges = np.asarray(edges, dtype=float)
    upper = np.clip(np.searchsorted(edges, coords, side="right"), 1, len(edges) - 1)
    return np.clip(
        coords,
        edges[upper - 1] + VOXEL_EDGE_MARGIN_KM,
        edges[upper] - VOXEL_EDGE_MARGIN_KM,
    )


def sensors_at(grid_3d, xx, yy, pos_z: float, th_deg: float, ph_deg: float):
    """One backward-mode `Sensor` per (xx, yy) point (km, same-shaped
    arrays, row by row), all at height pos_z and aimed alike: each samples
    a SENSOR_CELL_KM start cell kept inside the voxel under it, with its
    `icell` set - see SENSOR_CELL_KM for why."""
    from smartg.grid3d import locate_voxel_index
    from smartg.sensor import Sensor

    xx = inside_voxels(np.ravel(xx), grid_3d.xGRID)
    yy = inside_voxels(np.ravel(yy), grid_3d.yGRID)
    icells = locate_voxel_index(
        grid_3d.xGRID, grid_3d.yGRID, grid_3d.zGRID, xx, yy, np.full(xx.size, pos_z)
    )
    return [
        Sensor(
            pos_x=float(x),
            pos_y=float(y),
            pos_z=pos_z,
            th_deg=th_deg,
            ph_deg=ph_deg,
            loc="ATMOS",
            cell_size=SENSOR_CELL_KM,
            icell=int(icell),
        )
        for x, y, icell in zip(xx, yy, icells, strict=True)
    ]


def reflectance_to_image(
    reflectance: np.ndarray, gain: float = 1.0, gamma: float = 1.0
) -> Image.Image:
    """Convert a (h, w, n_wavelengths >= 3) SMART-G reflectance array
    (dimensionless, roughly 0-1 for a sunlit cloud/atmosphere scene) into a
    displayable 8-bit RGB image: pick out (red, green, blue) via
    SMARTG_RGB_CHANNEL_ORDER, apply a brightness `gain` and a display
    `gamma` correction (`output = (gain * reflectance) ** (1 / gamma)`),
    then clip to [0, 1] and scale to [0, 255]. A single-wavelength array
    (h, w, 1) gives a grayscale image (the one band in all three colours)."""
    if reflectance.shape[-1] == 1:
        rgb = np.repeat(reflectance, 3, axis=-1)
    else:
        rgb = reflectance[..., SMARTG_RGB_CHANNEL_ORDER]
    scaled = np.clip(rgb * gain, 0.0, None) ** (1.0 / gamma)
    scaled = np.clip(scaled, 0.0, 1.0)
    return Image.fromarray((scaled * 255).astype(np.uint8), mode="RGB")



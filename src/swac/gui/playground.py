"""The SWaC playground (`swac playground`): step 1, define a scenario.

The window sets up a scene - the satellite and its view, the sun, the cloud (one BOMEX file, several, or a
folder of them), the sea and the atmosphere - shows its geometry in 3D, and can render it with SMART-G on this
computer (the preview cloud) to check it. It also holds the processing settings of the results (the two
Process tabs). The Scenario tab saves the two files the other steps read: scenario.json (`swac simulate`) and
processing.json (`swac process`, or the processing window's Load settings). Every viewing and illumination
angle is under direct control instead of being derived from the real ephemeris.

Two sandbox modes (the "Sandbox mode" control)
-----------------------------------------------
"Single satellite": a lone satellite at its real current TLE position,
with a freely chosen viewing direction. The user picks it as an
(off-nadir angle, azimuth) pair relative to the satellite's OWN nadir
(straight down, toward Earth's center). Casting a ray from the satellite
in that direction and intersecting it with Earth's surface gives a
ground point, "point a". The 3D cloud field (see
base.build_smartg_scene_3d()) is centered on the axis from Earth's
center through point a - see base.viewing_angles_deg(), which
independently recovers the correct ground-based viewing (zenith,
azimuth) angles at point a (they are *not* simply the satellite's own
off-nadir angle, because of Earth's curvature).

"Formation (frozen)": the CloudCT formation exactly as base.py defines
it (base.formation_positions_km(): satellite index
base.NADIR_REFERENCE_INDEX looks at its own nadir, every other satellite
looks at that same shared ground target - see
base.render_formation_images_3d()), frozen at a single moment - no
orbital motion, unlike base.py's animated simulation. The user picks
which of the formation's satellites to render.

Both modes let the sun's direction be chosen directly - as a (zenith,
azimuth) pair relative to the target point's own local zenith/nadir -
rather than computed from real ephemeris, and let the domain's
periodic/non-periodic boundary (see build_scene_3d()) be switched at
will.

Choosing the image resolution
-----------------------------
Every pixel is one line of sight (a sensor with no field of view), on a regular
grid over the cloud field, so a pixel's footprint is the field's width divided by
the pixel count. The "Voxels per pixel" button estimates, without rendering, how
many voxels that footprint covers at the chosen resolution, and how many voxels a
line of sight shares with its neighbours' (see
playground_core.pixel_voxel_statistics()). When pixels are much smaller than the
voxels, neighbours see the same voxels and a lower resolution loses nothing.

Saving and running scenarios
----------------------------
"Save scenario..." writes every setting - plus the moment in time and the
TLE the satellite geometry was computed from - to a JSON file (see
swac.core.PlaygroundConfig); `swac simulate` renders it without any window,
e.g. on a remote server with a GPU, on every BOMEX cloud it names. "Save
processing settings..." writes the Process tabs to processing.json.

Run: swac playground [scenario.json]
(with a scenario file, opens the window with that scenario's settings and
satellite geometry restored)
"""

import os
import textwrap
from pathlib import Path

import numpy as np
from mayavi.core.ui.api import MayaviScene, MlabSceneModel, SceneEditor
from pyface.api import GUI, OK, YES, FileDialog, confirm
from skyfield.api import load
from traits.api import Bool, Button, Enum, Float, HasTraits, Instance, Int, List, Range, Str, observe
from traitsui.api import CheckListEditor, EnumEditor, HGroup, Item, ListStrEditor, Tabbed, VGroup, View

from swac import base, core, pointing_noise
from swac.gui import earth
from swac.processing.settings import (
    CLOUDCT_G_EFF,
    HIGHLIGHTS,
    NORMALISATIONS,
    NORMALISE_OVER,
    QUANTITIES,
    SPECTRAL_CHOICES,
    TONES,
    VIEWS,
    WHITE_BALANCES,
    Settings,
)
from swac.core import (
    AEROSOL_MODELS,
    BAND_SETS,
    BOMEX_FOLDER,
    BOMEX_ONE_FILE,
    BOMEX_SEVERAL_FILES,
    CHANNELS,
    CLOUD_BOMEX,
    GRID_DEFAULT_RANGE_NM,
    GRID_DEFAULT_STEP_NM,
    CLOUD_SOURCES,
    CONFIG_DIR,
    DEFAULT_BOMEX_PATTERN,
    DEFAULT_WAVELENGTH_NM,
    GUI_DEFAULT_AEROSOL_MODEL,
    GUI_DEFAULT_AOD_550,
    GUI_DEFAULT_OZONE_DOBSON,
    GUI_DEFAULT_PRESSURE_HPA,
    GUI_DEFAULT_WATER_VAPOUR_G_CM2,
    DEFAULT_CHLOROPHYLL_MG_M3,
    DEFAULT_SEA_SPECTRUM_FILE,
    DEFAULT_HG_G,
    DEFAULT_NOISE_PARAMS,
    DEFAULT_WIND_SPEED_MS,
    EXTINCTION_METHODS,
    FORMATION_MODE,
    MAX_AOD_550,
    MAX_CHLOROPHYLL_MG_M3,
    MAX_OFF_NADIR_DEG,
    MAX_WIND_SPEED_MS,
    PHASE_FUNCTIONS,
    RESOLUTION_PRESETS,
    SURFACES,
    WATER_MODELS,
    PlaygroundConfig,
    PlaygroundSimulation,
    bomex_datasets,
    parse_time_utc,
    viewing_direction_km,
)

# The labels of the choices (the values are what the files hold).
BOMEX_SELECTION_LABELS = {BOMEX_ONE_FILE: "1:One file", BOMEX_SEVERAL_FILES: "2:Several files", BOMEX_FOLDER: "3:A folder"}
LABELS = {
    "p_quantity": {"reflectance": "1:Reflectance (the sun's spectrum divided out)", "radiance": "2:Radiance (the sun's spectrum kept)",
                   "dn": "3:Digital number (CloudCT camera: G_eff x L_eff x exposure)"},
    "p_spectral": {"saved": "1:As simulated", "gaussian": "2:Gaussian filters (needs the wavelengths)",
                   "csv": "3:Response file (needs the wavelengths)", "modis_terra": "4:MODIS Terra response, b03 b04 b01",
                   "modis_aqua": "5:MODIS Aqua response, b03 b04 b01", "cloudct": "6:CloudCT camera response, one gray channel"},
    "p_white_balance": {"none": "1:None", "sun": "2:Divide out the sun's colour (radiance only)", "gray": "3:Gray world"},
    "p_normalisation": {"none": "1:None", "percentile": "2:The percentile below becomes 1"},
    "p_normalise_over": {"run": "1:The same for all images of a run", "image": "2:Each image on its own"},
    "p_highlights": {"clip": "1:Clip at 1", "rolloff": "2:Roll off, x / (1 + x)"},
    "p_tone": {"gamma": "1:Gamma", "srgb": "2:sRGB", "linear": "3:Linear"},
    "p_view": {"colour": "1:Colour", "blue": "2:Blue only", "green": "3:Green only", "red": "4:Red only"},
}
# A run's folder name for the commands shown in the Scenario tab.
RUN_FOLDER_HINT = "runs/{stem}"

MARKER_SCALE_KM = base.SATELLITE_MARKER_SCALE_KM
POINT_A_MARKER_SCALE_KM = MARKER_SCALE_KM * 0.6
# Length of the target -> sun arrow; the sun is effectively infinitely far
# away, so only its direction means anything, this just sets how visible it is.
SUN_ARROW_LENGTH_KM = 1500.0


# Where the two windows open, in pixels from the screen's top-left corner, and the scene
# window's size: the settings window on the left, the scene next to it.
CONTROLS_WINDOW_POSITION = (0, 30)
CONTROLS_WINDOW_WIDTH = 740
SCENE_WINDOW_POSITION = (760, 30)
SCENE_WINDOW_SIZE = (900, 700)

# The Memory tab's cloud cache limit, in GB (powers of 1024, as swac.core.parse_size()).
GB = 1024**3
CACHE_LIMIT_MIN_GB = 0.01
CACHE_LIMIT_MAX_GB = 100000.0
CACHE_LIMIT_DEFAULT_GB = 2.0
CACHE_NOTE_WIDTH = 95  # characters per line of the tab's note


class SmartgPlayground(HasTraits):
    """3D scene plus controls for two sandbox modes (see the module
    docstring), the sun direction, the domain's periodic/non-periodic
    boundary, and a Render button that runs SMART-G and saves the
    resulting image(s).

    "Single satellite": the satellite, and the chosen viewing ray down to
    point a. "Formation (frozen)": the CloudCT formation's 10 satellites,
    their pointing arrows, and the shared nadir target they all point at.
    """

    scene = Instance(MlabSceneModel, ())

    mode = Enum("Single satellite", "Formation (frozen)")

    off_nadir_deg = Range(0.0, MAX_OFF_NADIR_DEG, 0.0)
    view_azimuth_deg = Range(0.0, 360.0, 0.0)
    # Formation mode: which satellites to render - all 10 checked would
    # mean 10 sequential Smartg.run() calls, so this defaults to just the
    # nadir reference satellite for a fast first render.
    satellites_to_render = List(Str, [f"Sat {base.NADIR_REFERENCE_INDEX}"])

    sza_deg = Range(0.0, 100.0, 30.0)
    saa_deg = Range(0.0, 360.0, 90.0)
    periodic = Bool(False)
    surface = Enum(list(SURFACES))
    wind_speed_ms = Range(0.0, MAX_WIND_SPEED_MS, DEFAULT_WIND_SPEED_MS)
    display_gain = Range(0.05, 50.0, base.SMARTG_3D_DEFAULT_GAIN)
    resolution = Enum(list(RESOLUTION_PRESETS))
    # Default matches what render_view()/render_formation_frozen() assume
    # when n_photons isn't given; the total sent to SMART-G is this times
    # the pixel count.
    photons_per_pixel = Range(
        1.0, 1.0e6, base.SMARTG_3D_PHOTONS_PER_PIXEL, mode="text"
    )

    # The 3D cloud (see playground_core.PlaygroundConfig): SMART-G's bundled
    # cumulus field, or one built from a BOMEX droplet-spectrum dataset.
    # Which wavelengths to simulate (see playground_core.CHANNELS).
    channel = Enum(list(CHANNELS))
    # What a channel is: single wavelengths, or MODIS channels (see BAND_SETS).
    band_set = Enum(list(BAND_SETS))
    # The "grid" band set: the camera's wavelength range and the grid's bin width.
    grid_range_low_nm = Range(300.0, 4000.0, GRID_DEFAULT_RANGE_NM[0], mode="text")
    grid_range_high_nm = Range(300.0, 4000.0, GRID_DEFAULT_RANGE_NM[1], mode="text")
    grid_step_nm = Range(0.5, 1000.0, GRID_DEFAULT_STEP_NM, mode="text")
    # The "single" band set: its one wavelength.
    wavelength_nm = Range(300.0, 4000.0, DEFAULT_WAVELENGTH_NM, mode="text")

    # "none" is the clear sky: only the atmosphere and the sea or ground, one uniform
    # image per view; there the sea can have its water body (chlorophyll).
    cloud_source = Enum(list(CLOUD_SOURCES))
    water_body = Bool(False)
    chlorophyll_mg_m3 = Range(0.001, MAX_CHLOROPHYLL_MG_M3, DEFAULT_CHLOROPHYLL_MG_M3, mode="text")
    # The water body is a chlorophyll-bearing column of water, or a reflector with a
    # measured spectrum (a CSV file of wavelength in nm and Rrs in 1/sr).
    water_model = Enum(list(WATER_MODELS))
    sea_spectrum_file = Str(DEFAULT_SEA_SPECTRUM_FILE)
    matte_offset = Float(0.0)  # water_model "matte": 0 means the clear-sky table (config: None)
    no_atmosphere = Bool(False)  # clear sky only: no air, gases or aerosol at all
    # The BOMEX clouds (see swac.core.bomex_datasets()): one file, several files of one folder, or every
    # matching file of a folder. The preview cloud is the one the Render and Voxels per pixel buttons use.
    bomex_selection = Enum(BOMEX_ONE_FILE, BOMEX_SEVERAL_FILES, BOMEX_FOLDER)
    bomex_netcdf = Str()  # "One file": its full path
    bomex_browse_button = Button("Browse...")
    bomex_list_folder = Str()  # "Several files": the folder they are in (set by Add files)
    bomex_file_names = List(Str)
    bomex_add_button = Button("Add files...")
    bomex_remove_button = Button("Remove all")
    bomex_folder = Str()  # "A folder"
    bomex_folder_button = Button("Browse...")
    bomex_pattern = Str(DEFAULT_BOMEX_PATTERN)
    bomex_found_text = Str()
    bomex_preview_choices = List(Str)
    bomex_preview = Str()
    extinction_method = Enum(list(EXTINCTION_METHODS))
    bomex_crop_cells = Range(0, 4096, 0, mode="text")
    phase_function = Enum(list(PHASE_FUNCTIONS))
    hg_g = Range(-0.99, 0.99, DEFAULT_HG_G, mode="text")

    # The atmosphere beyond the cloud (see playground_core.Environment).
    # For the three gas amounts 0 means "the AFGL profile's own value".
    aerosol_model = Enum(list(AEROSOL_MODELS))
    # The GUI starts from a typical set taken from SMART-G's demo_notebook.py:
    # continental_clean aerosol of optical depth 0.3 (its line 1615), ozone 300 DU
    # (line 717), water vapour 2 g/cm2 (line 312), standard sea-level pressure.
    aod_550 = Range(0.0, MAX_AOD_550, GUI_DEFAULT_AOD_550, mode="text")
    ozone_dobson = Float(GUI_DEFAULT_OZONE_DOBSON)
    water_vapour_g_cm2 = Float(GUI_DEFAULT_WATER_VAPOUR_G_CM2)
    surface_pressure_hpa = Float(GUI_DEFAULT_PRESSURE_HPA)

    def _aerosol_model_default(self):
        return GUI_DEFAULT_AEROSOL_MODEL

    # Pointing error (see pointing_noise.py). Sigmas are 1 sigma per
    # cross-boresight axis; picking a preset fills them in, editing any of
    # them switches the preset to "Custom".
    pointing_noise_enabled = Bool(False)
    noise_preset = Enum(
        pointing_noise.DEFAULT_PRESET, [*pointing_noise.PRESETS, "Custom"]
    )
    sigma_bias_deg = Range(0.0, 10.0, DEFAULT_NOISE_PARAMS["sigma_bias_deg"], mode="text")
    sigma_acquisition_deg = Range(
        0.0, 10.0, DEFAULT_NOISE_PARAMS["sigma_acquisition_deg"], mode="text"
    )
    sigma_drift_deg = Range(0.0, 10.0, DEFAULT_NOISE_PARAMS["sigma_drift_deg"], mode="text")
    drift_tau_s = Range(1.0, 1.0e7, DEFAULT_NOISE_PARAMS["drift_tau_s"], mode="text")
    sigma_jitter_deg = Range(0.0, 10.0, DEFAULT_NOISE_PARAMS["sigma_jitter_deg"], mode="text")
    yaw_factor = Range(0.0, 10.0, pointing_noise.DEFAULT_YAW_FACTOR, mode="text")
    acquisition_interval_s = Range(
        0.0, 1.0e7, pointing_noise.DEFAULT_ACQUISITION_INTERVAL_S, mode="text"
    )
    noise_seed = Int(0)
    new_run_button = Button("New Monte-Carlo run")
    noise_budget_text = Str()

    # The processing of the results (the two Process tabs): the settings of the processing window, saved as
    # processing.json for `swac process` (see swac.processing.settings.Settings).
    p_quantity = Enum(*QUANTITIES)
    p_responsivity = Float(CLOUDCT_G_EFF)
    p_exposure_s = Float(1.0)
    p_spectral = Enum(*SPECTRAL_CHOICES)
    p_centre_blue = Float(Settings.centres_nm[0])
    p_centre_green = Float(Settings.centres_nm[1])
    p_centre_red = Float(Settings.centres_nm[2])
    p_fwhm_blue = Float(Settings.fwhm_nm[0])
    p_fwhm_green = Float(Settings.fwhm_nm[1])
    p_fwhm_red = Float(Settings.fwhm_nm[2])
    p_response_csv = Str()
    p_response_button = Button("Choose...")
    p_white_balance = Enum(*WHITE_BALANCES)
    p_gain_blue = Float(1.0)
    p_gain_green = Float(1.0)
    p_gain_red = Float(1.0)
    p_normalisation = Enum(*NORMALISATIONS)
    p_percentile = Range(0.1, 100.0, Settings.percentile, mode="text")
    p_normalise_over = Enum(*NORMALISE_OVER)
    p_gain = Float(1.0)
    p_saturation = Float(1.0)
    p_highlights = Enum(*HIGHLIGHTS)
    p_tone = Enum(*TONES)
    p_gamma = Float(Settings.gamma)
    p_view = Enum(*VIEWS)
    p_save_png = Bool(True)
    p_save_linear = Bool(True)
    p_save_dolp = Bool(True)
    p_save_aolp = Bool(False)
    p_pol_channel = Enum("red", "green", "blue")
    p_dolp_max = Range(0.0, 100.0, 0.0, mode="text")

    # Saved scenarios (see swac.core.PlaygroundConfig) and processing settings.
    headless_renders = Range(1, 100000, 1, mode="text")
    save_config_button = Button("Save scenario...")
    load_config_button = Button("Load scenario...")
    save_processing_button = Button("Save processing settings...")
    load_processing_button = Button("Load processing settings...")
    commands_text = Str()
    scenario_name = Str("scenario.json")  # the last saved files' names, for the commands shown
    processing_name = Str("processing.json")

    # The Memory tab: the cloud cache, the cloud files built from BOMEX (see swac.core.prune_cloud_cache()). Its
    # size limit belongs to this computer, not to the scenario: it is saved in ~/.swac/settings.json, and
    # swac simulate on this computer uses it too.
    cache_folder_text = Str()
    cache_usage_text = Str()
    cache_limit_enabled = Bool(False)
    cache_limit_gb = Range(CACHE_LIMIT_MIN_GB, CACHE_LIMIT_MAX_GB, CACHE_LIMIT_DEFAULT_GB, mode="text")
    cache_limit_note = Str()
    cache_refresh_button = Button("Refresh")
    cache_apply_button = Button("Apply the limit now")
    cache_clear_button = Button("Empty the cache...")

    render_button = Button("Render")
    estimate_voxels_button = Button("Voxels per pixel")
    status_text = Str()

    # Two windows on the same object: the scene illustration, and the settings. They are
    # separate so that the settings, which are many, never overlap the animation.
    scene_view = View(
        Item("scene", editor=SceneEditor(scene_class=MayaviScene), show_label=False),
        resizable=True,
        width=SCENE_WINDOW_SIZE[0],
        height=SCENE_WINDOW_SIZE[1],
        x=SCENE_WINDOW_POSITION[0],
        y=SCENE_WINDOW_POSITION[1],
        title="SWaC playground - scene",
    )

    controls_view = View(
        VGroup(
          Tabbed(
            VGroup(
            Item("mode", label="Sandbox mode"),
            VGroup(
                Item("off_nadir_deg", label="Off-nadir angle (deg)"),
                Item("view_azimuth_deg", label="View azimuth (deg)"),
                visible_when="mode == 'Single satellite'",
            ),
            Item(
                "satellites_to_render",
                label="Satellites to render",
                style="custom",
                editor=CheckListEditor(
                    values=[f"Sat {i}" for i in range(base.NUM_SATELLITES)],
                    cols=base.NUM_SATELLITES,
                ),
                visible_when="mode == 'Formation (frozen)'",
            ),
            VGroup(
                Item("sza_deg", label="Sun zenith angle (deg)"),
                Item("saa_deg", label="Sun azimuth (deg)"),
            ),
            label="View",
            ),
            VGroup(
            VGroup(
                Item("surface", label="Surface"),
                Item(
                    "wind_speed_ms",
                    label="Wind speed (m/s)",
                    enabled_when="surface == 'ocean'",
                ),
            ),
            VGroup(
                Item(
                    "band_set",
                    label="Band set",
                    tooltip=(
                        "rgb: single wavelengths (440, 550, 670 nm); modis: the MODIS Terra "
                        "channels b03, b04, b01, simulated as REPTRAN bands; grid: a grid of "
                        "wavelengths over the camera's range, sampled by response x solar irradiance; "
                        "grid_modis: three SMART-G runs, one per MODIS band, each on a grid of wavelengths "
                        "inside that band only; grid_cloudct: the CloudCT camera as ONE channel, a grid over "
                        "its support (about 588-704 nm), photons drawn in proportion to its response x solar "
                        "irradiance; grid_cloudct_support: the same wavelengths with the response taken as "
                        "uniform over the support (to see what the response in the sampling changes); "
                        "reptran_cloudct and reptran_cloudct_support: the same two as REPTRAN internal bands "
                        "(about 240, so slower), which include the gas absorption lines (e.g. the O2 B band) "
                        "that single wavelengths lack; single: ONE wavelength of your choice (a gray image) - "
                        "a run with a single wavelength gives a cloud its Mie phase function (and so the cloudbow) "
                        "where, in tests, a run with several wavelengths did not"
                    ),
                ),
                Item(
                    "channel",
                    label="Color channel",
                    enabled_when=(
                        "band_set not in ('single', 'grid_cloudct', 'grid_cloudct_support', "
                        "'reptran_cloudct', 'reptran_cloudct_support')"
                    ),
                    tooltip=(
                        "all: blue, green and red (440, 550, 670 nm); or just one of them, "
                        "which gives a grayscale image. Not used by the single and CloudCT band sets (one channel)"
                    ),
                ),
                Item(
                    "wavelength_nm",
                    label="Wavelength (nm)",
                    tooltip="The one wavelength of the single band set (300 to 4000 nm)",
                    visible_when="band_set == 'single'",
                ),
            ),
            VGroup(
                Item("grid_range_low_nm", label="Camera range from (nm)", enabled_when="band_set == 'grid'"),
                Item("grid_range_high_nm", label="to (nm)", enabled_when="band_set == 'grid'"),
                Item(
                    "grid_step_nm",
                    label="Grid step (nm)",
                    tooltip=(
                        "Bin width of the wavelength grid. grid: the range is split into equal thirds for blue, green and "
                        "red. grid_modis: the step inside each MODIS band (about 2 nm is a good start; the range is not used). "
                        "grid_cloudct and grid_cloudct_support: the step over the camera's support (the range is not used)"
                    ),
                ),
                visible_when="band_set in ('grid', 'grid_modis', 'grid_cloudct', 'grid_cloudct_support')",
            ),
            VGroup(
                Item("periodic", label="Periodic domain", enabled_when="cloud_source != 'none'"),
                Item("resolution", label="Image resolution"),
            ),
            VGroup(
                Item("photons_per_pixel", label="Photons per pixel"),
                Item("display_gain", label="Display gain"),
            ),
            label="Image",
            ),
            VGroup(
                VGroup(
                    Item(
                        "cloud_source",
                        label="Cloud",
                        tooltip=(
                            "bundled: SMART-G's cumulus.dat; bomex: built from a BOMEX droplet-spectrum "
                            "netCDF file; none: no cloud, only the atmosphere over the sea or ground "
                            "(a uniform image per view, with the sea's water body as an option)"
                        ),
                    ),
                    Item(
                        "phase_function",
                        label="Phase function",
                        tooltip="mie: the water-cloud table of SMART-G; hg: Henyey-Greenstein with the asymmetry parameter g",
                        enabled_when="cloud_source != 'none'",
                    ),
                    Item(
                        "hg_g",
                        label="g",
                        tooltip="Asymmetry parameter of the Henyey-Greenstein phase function (about 0.85 for water clouds)",
                        enabled_when="phase_function == 'hg' and cloud_source != 'none'",
                    ),
                ),
                VGroup(
                    Item(
                        "water_body",
                        label="Sea water body",
                        tooltip=(
                            "The sea has its own colour (water-leaving light). Needs the ocean surface. With a cloud only "
                            "the 'matte' water model works (SMART-G's 3D mode cannot hold a water body); cloud-free, "
                            "the other models cost more run time"
                        ),
                        enabled_when="surface == 'ocean'",
                    ),
                    Item(
                        "chlorophyll_mg_m3",
                        label="Chlorophyll (mg/m3)",
                        tooltip="Chlorophyll concentration of the water; about 0.03-0.1 in clear open ocean",
                        enabled_when="surface == 'ocean' and water_body and water_model == 'chlorophyll'",
                    ),
                    visible_when="surface == 'ocean'",
                ),
                VGroup(
                    Item(
                        "water_model",
                        label="Water model",
                        tooltip=(
                            "chlorophyll: a column of water with chlorophyll (the sea's colour follows from "
                            "the concentration); measured: the sea has the colour of the spectrum in the file "
                            "(a reflector under the surface; quicker); matte: the same spectrum as a flat matte "
                            "surface (no glint, no sea-surface polarization), the only one that works with a cloud"
                        ),
                        enabled_when="surface == 'ocean' and water_body",
                    ),
                    Item(
                        "sea_spectrum_file",
                        label="Sea spectrum (CSV)",
                        tooltip=(
                            "Wavelength in nm and Rrs in 1/sr, one pair per line; the default is a very "
                            "clear-water spectrum measured by MOBY off Hawaii. A relative path starts in "
                            "the program's folder"
                        ),
                        enabled_when="surface == 'ocean' and water_body and water_model != 'chlorophyll'",
                    ),
                    Item(
                        "matte_offset",
                        label="Matte offset",
                        tooltip=(
                            "Matte model: the albedo added to pi x Rrs for the sky light a real sea reflects. 0 uses the "
                            "values fitted for a clear sky (0.003-0.010); about 0.02-0.03 suits an overcast sky"
                        ),
                        enabled_when="surface == 'ocean' and water_body and water_model == 'matte'",
                    ),
                    visible_when="surface == 'ocean'",
                ),
                VGroup(
                    Item(
                        "bomex_selection",
                        label="BOMEX clouds",
                        editor=EnumEditor(values=BOMEX_SELECTION_LABELS),
                        tooltip="One file, several files of one folder, or every file of a folder that matches a pattern. "
                        "swac simulate renders the scenario on each; the Render button here uses the preview cloud",
                    ),
                    HGroup(
                        Item("bomex_netcdf", label="BOMEX file", springy=True),
                        Item("bomex_browse_button", show_label=False),
                        visible_when="bomex_selection == 'file'",
                    ),
                    VGroup(
                        Item("bomex_list_folder", label="In the folder", style="readonly"),
                        Item("bomex_file_names", show_label=False, editor=ListStrEditor(editable=False), height=-80),
                        HGroup(Item("bomex_add_button", show_label=False), Item("bomex_remove_button", show_label=False)),
                        visible_when="bomex_selection == 'files'",
                    ),
                    VGroup(
                        HGroup(
                            Item("bomex_folder", label="Folder", springy=True),
                            Item("bomex_folder_button", show_label=False),
                        ),
                        Item(
                            "bomex_pattern",
                            label="File pattern",
                            tooltip="Which files of the folder; **/ in front of it includes the subfolders",
                        ),
                        visible_when="bomex_selection == 'folder'",
                    ),
                    Item("bomex_found_text", show_label=False, style="readonly"),
                    Item(
                        "bomex_preview",
                        label="Preview cloud (Render button)",
                        editor=EnumEditor(name="bomex_preview_choices"),
                        visible_when="bomex_selection != 'file'",
                    ),
                    label="BOMEX clouds",
                    show_border=True,
                    visible_when="cloud_source == 'bomex'",
                ),
                VGroup(
                    Item(
                        "extinction_method",
                        label="Extinction",
                        tooltip="q2: Q = 2 (the paper's approximation); mie: the Mie extinction efficiency of each radius bin",
                    ),
                    Item(
                        "bomex_crop_cells",
                        label="Crop (cells, 0 = whole field)",
                        tooltip="Square of this many cells around the thickest column; 0 keeps the whole field",
                    ),
                    visible_when="cloud_source == 'bomex'",
                ),
                label="Cloud, sea",
            ),
            VGroup(
                Item(
                    "no_atmosphere",
                    label="No atmosphere",
                    enabled_when="cloud_source == 'none'",
                    tooltip=(
                        "Remove the atmosphere altogether (air molecules, gases, aerosol): the sun lights the "
                        "surface directly and the sensor sees it with no haze or attenuation. Clear sky only: "
                        "greyed out until Cloud (Cloud, sea tab) is set to none. The settings below are then ignored"
                    ),
                ),
                VGroup(
                    Item(
                        "aerosol_model",
                        label="Aerosol",
                        tooltip="An OPAC aerosol mixture, or none (the atmosphere is then molecules only)",
                    ),
                    Item(
                        "aod_550",
                        label="Optical depth (550 nm)",
                        enabled_when="aerosol_model != 'none' and not (no_atmosphere and cloud_source == 'none')",
                        tooltip="Aerosol optical depth at 550 nm; about 0.05-0.15 over the clean ocean",
                    ),
                ),
                VGroup(
                    Item(
                        "ozone_dobson",
                        label="Ozone (DU)",
                        tooltip="Total ozone column in Dobson units; 0 keeps the AFGL profile's own (about 300)",
                    ),
                    Item(
                        "water_vapour_g_cm2",
                        label="Water vapour (g/cm2)",
                        tooltip="Precipitable water vapour; 0 keeps the AFGL profile's own",
                    ),
                ),
                VGroup(
                    Item(
                        "surface_pressure_hpa",
                        label="Pressure (hPa)",
                        tooltip="Surface pressure; 0 keeps the AFGL profile's own",
                    ),
                ),
                label="Atmosphere",
            ),
            VGroup(
                VGroup(
                    Item("pointing_noise_enabled", label="Enable"),
                    Item("noise_preset", label="Preset"),
                    Item("noise_seed", label="Random seed"),
                    Item("new_run_button", show_label=False),
                ),
                VGroup(
                    Item("sigma_bias_deg", label="Static bias sigma (deg)"),
                    Item("sigma_acquisition_deg", label="Per-acquisition sigma (deg)"),
                    enabled_when="pointing_noise_enabled",
                ),
                VGroup(
                    Item("sigma_drift_deg", label="Drift sigma (deg)"),
                    Item("drift_tau_s", label="Drift time constant (s)"),
                    enabled_when="pointing_noise_enabled",
                ),
                VGroup(
                    Item("sigma_jitter_deg", label="Jitter sigma (deg)"),
                    Item("yaw_factor", label="Yaw sigma factor"),
                    enabled_when="pointing_noise_enabled",
                ),
                VGroup(
                    Item("acquisition_interval_s", label="Time between renders (s)"),
                    enabled_when="pointing_noise_enabled",
                ),
                Item("noise_budget_text", show_label=False, style="readonly", width=-480),
                label="Pointing",
            ),
            VGroup(
                VGroup(
                    Item("p_quantity", label="Quantity", editor=EnumEditor(values=LABELS["p_quantity"]),
                         tooltip="Radiance = reflectance x solar irradiance x cos(sun zenith) / pi, in W m-2 um-1 sr-1. "
                         "DN needs the CloudCT camera response: DN = G_eff x L_eff x exposure time"),
                    Item("p_responsivity", label="Responsivity G_eff (DN/(W m-2 sr-1 s))", enabled_when="p_quantity == 'dn'"),
                    Item("p_exposure_s", label="Exposure time (s)", enabled_when="p_quantity == 'dn'"),
                    label="1  What the numbers are (each raw result's own sun zenith is used)",
                    show_border=True,
                ),
                VGroup(
                    Item("p_spectral", label="Channels", editor=EnumEditor(values=LABELS["p_spectral"]),
                         tooltip="The wavelength options rebuild the channels from <name>_spectral.npz (grid band sets only)"),
                    HGroup(Item("p_centre_blue", label="Filter blue: centre (nm)"), Item("p_fwhm_blue", label="FWHM"),
                           enabled_when="p_spectral == 'gaussian'"),
                    HGroup(Item("p_centre_green", label="Filter green: centre (nm)"), Item("p_fwhm_green", label="FWHM"),
                           enabled_when="p_spectral == 'gaussian'"),
                    HGroup(Item("p_centre_red", label="Filter red: centre (nm)"), Item("p_fwhm_red", label="FWHM"),
                           enabled_when="p_spectral == 'gaussian'"),
                    HGroup(Item("p_response_csv", label="Response file (CSV)", springy=True),
                           Item("p_response_button", show_label=False), enabled_when="p_spectral == 'csv'"),
                    label="2  How the channels are made",
                    show_border=True,
                ),
                label="Process: values",
            ),
            VGroup(
                VGroup(
                    Item("p_white_balance", label="White balance", editor=EnumEditor(values=LABELS["p_white_balance"])),
                    HGroup(Item("p_gain_blue", label="Channel gains: blue"), Item("p_gain_green", label="green"),
                           Item("p_gain_red", label="red")),
                    HGroup(Item("p_normalisation", label="Normalise", editor=EnumEditor(values=LABELS["p_normalisation"])),
                           Item("p_percentile", label="Percentile (%)", enabled_when="p_normalisation == 'percentile'")),
                    Item("p_normalise_over", label="Normalise over", editor=EnumEditor(values=LABELS["p_normalise_over"]),
                         enabled_when="p_normalisation == 'percentile'"),
                    HGroup(Item("p_gain", label="Gain"), Item("p_saturation", label="Saturation")),
                    label="3  Colour",
                    show_border=True,
                ),
                VGroup(
                    HGroup(Item("p_highlights", label="Highlights", editor=EnumEditor(values=LABELS["p_highlights"])),
                           Item("p_tone", label="Tone curve", editor=EnumEditor(values=LABELS["p_tone"])),
                           Item("p_gamma", label="Gamma", enabled_when="p_tone == 'gamma'")),
                    Item("p_view", label="Show", editor=EnumEditor(values=LABELS["p_view"])),
                    label="4  Display",
                    show_border=True,
                ),
                VGroup(
                    HGroup(Item("p_save_png", label="Image (PNG)"), Item("p_save_linear", label="Linear data (.npy)")),
                    HGroup(Item("p_save_dolp", label="DoLP map"), Item("p_save_aolp", label="AoLP map"),
                           Item("p_pol_channel", label="of the channel"),
                           Item("p_dolp_max", label="DoLP full scale (%, 0 = auto)")),
                    label="5  What is saved for each raw result",
                    show_border=True,
                ),
                label="Process: image",
            ),
            VGroup(
                VGroup(
                    HGroup(
                        Item("save_config_button", show_label=False),
                        Item("load_config_button", show_label=False),
                    ),
                    Item(
                        "headless_renders",
                        label="Renders in a headless run",
                        tooltip="Saved with the scenario; each render draws fresh pointing errors",
                    ),
                    label="Simulation: scenario.json",
                    show_border=True,
                ),
                VGroup(
                    HGroup(
                        Item("save_processing_button", show_label=False),
                        Item("load_processing_button", show_label=False),
                    ),
                    label="Processing: processing.json (the two Process tabs)",
                    show_border=True,
                ),
                Item("commands_text", show_label=False, style="readonly"),
                label="Scenario",
            ),
            VGroup(
                VGroup(
                    Item("cache_folder_text", label="Folder", style="readonly"),
                    HGroup(
                        Item("cache_usage_text", label="Holds", style="readonly", springy=True),
                        Item("cache_refresh_button", show_label=False),
                    ),
                    label="Cloud cache: the cloud files built from BOMEX, reused by later renders",
                    show_border=True,
                ),
                VGroup(
                    Item(
                        "cache_limit_enabled",
                        label="Limit the cache size",
                        tooltip="When a new cloud file makes the cache larger than the limit, the cloud files "
                                "used least recently are removed",
                    ),
                    Item("cache_limit_gb", label="Limit (GB)", enabled_when="cache_limit_enabled"),
                    Item("cache_limit_note", show_label=False, style="readonly"),
                    label="Size limit (this computer's setting, not the scenario's)",
                    show_border=True,
                ),
                HGroup(
                    Item(
                        "cache_apply_button",
                        show_label=False,
                        enabled_when="cache_limit_enabled",
                        tooltip="Remove the cloud files used least recently now, until the cache fits the limit",
                    ),
                    Item(
                        "cache_clear_button",
                        show_label=False,
                        tooltip="Remove every cloud file; each is built again when a cloud is rendered again",
                    ),
                ),
                label="Memory",
            ),
          ),
            # always visible, whichever tab is open
            HGroup(
                Item(
                    "estimate_voxels_button",
                    show_label=False,
                    tooltip=(
                        "Estimate how many voxels one pixel's footprint covers at the chosen "
                        "resolution, and how many voxels neighbouring pixels share - without rendering"
                    ),
                ),
                Item("render_button", show_label=False),
            ),
            Item("status_text", show_label=False, style="readonly", width=-480),
        ),
        resizable=True,
        width=CONTROLS_WINDOW_WIDTH,
        x=CONTROLS_WINDOW_POSITION[0],
        y=CONTROLS_WINDOW_POSITION[1],
        title="SWaC playground - settings",
    )

    def __init__(
        self,
        simulation: PlaygroundSimulation,
        config: PlaygroundConfig | None = None,
        **traits,
    ) -> None:
        super().__init__(**traits)
        self._sim = simulation
        self.position_km = simulation.position_km
        # The formation's positions, frozen at the simulation's single
        # moment - see base.formation_positions_km().
        self._formation_positions_km = simulation.formation_positions_km
        self._formation_target_km = simulation.formation_target_km

        self._satellite_marker = None
        self._direction_line = None
        self._point_a_marker = None
        self.point_a_km = None

        self._formation_points = None
        self._formation_arrows = None
        self._formation_target_marker = None
        self._sun_arrow = None

        self._applying_preset = False
        self._loading_cache_limit = False
        if config is not None:
            self._apply_config(config)
        self._recompute_point_a()
        self._update_noise_budget()
        self._update_bomex_found()
        self._update_commands()
        self._load_cache_limit()

    @observe("scene.activated")
    def _setup_scene(self, event=None) -> None:
        self.scene.background = (0.0, 0.0, 0.0)
        texture_path = earth.ensure_earth_texture()
        earth.add_earth(self.scene, texture_path)

        self._satellite_marker = self.scene.mlab.points3d(
            [self.position_km[0]],
            [self.position_km[1]],
            [self.position_km[2]],
            color=(1.0, 0.1, 0.1),
            scale_factor=MARKER_SCALE_KM,
        )
        self._redraw_direction()

        self._setup_formation_actors()
        self._apply_mode_visibility()
        self._center_view_on_target()

    def _setup_formation_actors(self) -> None:
        positions = self._formation_positions_km
        pointing_vectors = base.formation_pointing_vectors_km(positions)
        self._formation_points = self.scene.mlab.points3d(
            positions[:, 0],
            positions[:, 1],
            positions[:, 2],
            color=(1.0, 0.1, 0.1),
            scale_factor=MARKER_SCALE_KM,
        )
        self._formation_arrows = self.scene.mlab.quiver3d(
            positions[:, 0],
            positions[:, 1],
            positions[:, 2],
            pointing_vectors[:, 0],
            pointing_vectors[:, 1],
            pointing_vectors[:, 2],
            color=(0.2, 1.0, 1.0),
            mode="arrow",
            scale_factor=1.0,
            scale_mode="vector",
        )
        target = self._formation_target_km
        self._formation_target_marker = self.scene.mlab.points3d(
            [target[0]],
            [target[1]],
            [target[2]],
            color=(1.0, 0.85, 0.0),
            scale_factor=POINT_A_MARKER_SCALE_KM,
        )

    def _apply_mode_visibility(self) -> None:
        if self._satellite_marker is None or self._formation_points is None:
            return  # scene not yet activated
        single = self.mode == "Single satellite"
        self._satellite_marker.visible = single
        self._direction_line.visible = single
        self._point_a_marker.visible = single
        self._formation_points.visible = not single
        self._formation_arrows.visible = not single
        self._formation_target_marker.visible = not single

    def _current_target_km(self) -> np.ndarray:
        """The spot on Earth's surface the satellite(s) look at."""
        if self.mode == "Single satellite":
            return self.point_a_km
        return self._formation_target_km

    def _center_view_on_target(self) -> None:
        """Make the camera orbit/zoom about the spot the satellite(s) look
        at (point a, or the formation's shared nadir target) instead of the
        Earth's centre. Only the focal point moves; the viewing direction
        and distance are kept. Also keeps the sun arrow anchored there."""
        if self._satellite_marker is None:
            return  # scene not yet activated
        # Arrow first: creating a new actor can make Mayavi re-fit the
        # camera to the whole scene (i.e. back onto Earth's centre), which
        # would undo the focal point set below.
        self._redraw_sun_arrow()
        target = self._current_target_km()
        self.scene.mlab.view(focalpoint=[float(c) for c in target])

    def _redraw_sun_arrow(self) -> None:
        """Arrow from the target spot toward the sun, per the GUI's SZA/SAA
        (zenith from local up, azimuth counterclockwise from local east -
        same convention as viewing_direction_km() and base.enu_basis_km())."""
        if self._satellite_marker is None:
            return  # scene not yet activated
        target = self._current_target_km()
        east, north, up = base.enu_basis_km(target)
        zenith = np.radians(self.sza_deg)
        azimuth = np.radians(self.saa_deg)
        horizontal = east * np.cos(azimuth) + north * np.sin(azimuth)
        direction = up * np.cos(zenith) + horizontal * np.sin(zenith)
        direction = direction / np.linalg.norm(direction)
        x, y, z = ([float(c)] for c in target)
        u, v, w = ([float(c)] for c in direction)
        if self._sun_arrow is None:
            self._sun_arrow = self.scene.mlab.quiver3d(
                x,
                y,
                z,
                u,
                v,
                w,
                color=(1.0, 0.5, 0.0),
                mode="arrow",
                scale_factor=SUN_ARROW_LENGTH_KM,
                scale_mode="vector",
            )
        else:
            self._sun_arrow.mlab_source.reset(x=x, y=y, z=z, u=u, v=v, w=w)

    def _sza_deg_changed(self) -> None:
        self._redraw_sun_arrow()

    def _saa_deg_changed(self) -> None:
        self._redraw_sun_arrow()

    def _mode_changed(self) -> None:
        self._apply_mode_visibility()
        self._center_view_on_target()
        self.status_text = f"Switched to {self.mode} mode."

    def _recompute_point_a(self) -> None:
        direction = viewing_direction_km(
            self.position_km, self.off_nadir_deg, self.view_azimuth_deg
        )
        self.point_a_km = base.ray_sphere_intersection_km(
            self.position_km, direction, base.EARTH_RADIUS_KM
        )

    def _redraw_direction(self) -> None:
        if self._satellite_marker is None:
            return  # scene not yet activated
        self._recompute_point_a()
        xs = [self.position_km[0], self.point_a_km[0]]
        ys = [self.position_km[1], self.point_a_km[1]]
        zs = [self.position_km[2], self.point_a_km[2]]
        if self._direction_line is None:
            self._direction_line = self.scene.mlab.plot3d(
                xs, ys, zs, color=(0.2, 1.0, 0.2), tube_radius=None, line_width=2.0
            )
            self._point_a_marker = self.scene.mlab.points3d(
                [self.point_a_km[0]],
                [self.point_a_km[1]],
                [self.point_a_km[2]],
                color=(1.0, 0.85, 0.0),
                scale_factor=POINT_A_MARKER_SCALE_KM,
            )
        else:
            self._direction_line.mlab_source.reset(x=xs, y=ys, z=zs)
            self._point_a_marker.mlab_source.reset(
                x=[self.point_a_km[0]], y=[self.point_a_km[1]], z=[self.point_a_km[2]]
            )

    def _off_nadir_deg_changed(self) -> None:
        self._redraw_direction()
        self._center_view_on_target()

    def _view_azimuth_deg_changed(self) -> None:
        self._redraw_direction()
        self._center_view_on_target()

    def _noise_params(self) -> pointing_noise.PointingNoiseParams:
        return pointing_noise.PointingNoiseParams(
            sigma_bias_deg=self.sigma_bias_deg,
            sigma_acquisition_deg=self.sigma_acquisition_deg,
            sigma_drift_deg=self.sigma_drift_deg,
            drift_tau_s=self.drift_tau_s,
            sigma_jitter_deg=self.sigma_jitter_deg,
            yaw_factor=self.yaw_factor,
            acquisition_interval_s=self.acquisition_interval_s,
        )

    def _update_noise_budget(self) -> None:
        """Budget check (the document's step 7): APE 1 sigma per axis by
        RSS, its cone CE90 by Rayleigh statistics, and roughly what that
        means on the ground at nadir."""
        sigma_deg = self._noise_params().ape_sigma_deg()
        ce90_deg = pointing_noise.CE90_PER_SIGMA * sigma_deg
        altitude_km = np.linalg.norm(self.position_km) - base.EARTH_RADIUS_KM
        ce90_ground_km = altitude_km * np.radians(ce90_deg)
        self.noise_budget_text = (
            f"APE 1-sigma per axis = {sigma_deg:.4f} deg  |  "
            f"cone CE90 = {ce90_deg:.4f} deg = ~{ce90_ground_km:.2f} km on the ground at nadir  |  "
            f"Monte-Carlo run seed {self.noise_seed}, renders so far: {self._sim.noise.acquisition}"
        )

    @observe(
        [
            "sigma_bias_deg",
            "sigma_acquisition_deg",
            "sigma_drift_deg",
            "drift_tau_s",
            "sigma_jitter_deg",
        ]
    )
    def _noise_sigma_changed(self, event) -> None:
        if not self._applying_preset:
            self.noise_preset = self._matching_noise_preset()
        self._update_noise_budget()

    @observe(["yaw_factor", "acquisition_interval_s"])
    def _noise_other_changed(self, event) -> None:
        self._update_noise_budget()

    def _noise_preset_changed(self) -> None:
        if self.noise_preset == "Custom":
            return
        self._applying_preset = True
        try:
            for name, value in pointing_noise.PRESETS[self.noise_preset].items():
                setattr(self, name, value)
        finally:
            self._applying_preset = False
        self._update_noise_budget()

    def _noise_seed_changed(self) -> None:
        self._sim.reset_noise(self.noise_seed)
        self._update_noise_budget()

    def _new_run_button_fired(self) -> None:
        # A new seed = new static biases and drift states for every satellite.
        self.noise_seed += 1

    def _noise_values(self) -> dict:
        return {name: getattr(self, name) for name in DEFAULT_NOISE_PARAMS}

    def _matching_noise_preset(self) -> str:
        values = self._noise_values()
        return next(
            (name for name, preset in pointing_noise.PRESETS.items() if preset == values),
            "Custom",
        )

    def _current_config(self) -> PlaygroundConfig:
        """Every setting as currently shown in the GUI, plus the geometry
        moment/TLE this window was opened with."""
        return PlaygroundConfig(
            tle=self._sim.tle_text,
            time_utc=self._sim.time_utc,
            mode=self.mode,
            off_nadir_deg=self.off_nadir_deg,
            view_azimuth_deg=self.view_azimuth_deg,
            satellites_to_render=sorted(
                int(label.split()[1]) for label in self.satellites_to_render
            ),
            sza_deg=self.sza_deg,
            saa_deg=self.saa_deg,
            periodic=self.periodic,
            surface=self.surface,
            wind_speed_ms=self.wind_speed_ms,
            display_gain=self.display_gain,
            resolution=self.resolution,
            photons_per_pixel=self.photons_per_pixel,
            channel=self.channel,
            band_set=self.band_set,
            grid_range_nm=[self.grid_range_low_nm, self.grid_range_high_nm],
            grid_step_nm=self.grid_step_nm,
            wavelength_nm=self.wavelength_nm,
            cloud_source=self.cloud_source,
            **self._bomex_settings(),
            extinction_method=self.extinction_method,
            bomex_crop_cells=self.bomex_crop_cells,
            phase_function=self.phase_function,
            hg_g=self.hg_g,
            aerosol_model=self.aerosol_model,
            aod_550=self.aod_550,
            ozone_dobson=self.ozone_dobson or None,
            water_vapour_g_cm2=self.water_vapour_g_cm2 or None,
            surface_pressure_hpa=self.surface_pressure_hpa or None,
            # a ticked box that is hidden or greyed out (cloud, land) does not count
            # a ticked box that is hidden or greyed out (land) does not count; with a cloud only the
            # matte model is valid, validate() says so otherwise
            water_body=self.water_body and self.surface == "ocean",
            chlorophyll_mg_m3=self.chlorophyll_mg_m3,
            water_model=self.water_model,
            sea_spectrum_file=self.sea_spectrum_file,
            matte_offset=self.matte_offset or None,
            no_atmosphere=self.no_atmosphere and self.cloud_source == "none",
            pointing_noise_enabled=self.pointing_noise_enabled,
            yaw_factor=self.yaw_factor,
            acquisition_interval_s=self.acquisition_interval_s,
            noise_seed=self.noise_seed,
            renders=self.headless_renders,
            **self._noise_values(),
        )

    def _apply_config(self, config: PlaygroundConfig) -> None:
        """Set the GUI's controls from a config (its geometry moment/TLE
        are not applied - see PlaygroundSimulation.from_config())."""
        self.mode = config.mode
        self.off_nadir_deg = config.off_nadir_deg
        self.view_azimuth_deg = config.view_azimuth_deg
        self.satellites_to_render = [f"Sat {i}" for i in config.satellites_to_render]
        self.sza_deg = config.sza_deg
        self.saa_deg = config.saa_deg
        self.periodic = config.periodic
        self.surface = config.surface
        self.wind_speed_ms = config.wind_speed_ms
        self.display_gain = config.display_gain
        self.resolution = config.resolution
        self.photons_per_pixel = config.photons_per_pixel
        self.channel = config.channel
        self.band_set = config.band_set
        self.grid_range_low_nm, self.grid_range_high_nm = config.grid_range_nm
        self.grid_step_nm = config.grid_step_nm
        self.wavelength_nm = config.wavelength_nm
        self.cloud_source = config.cloud_source
        self._apply_bomex(config)
        self.extinction_method = config.extinction_method
        self.bomex_crop_cells = config.bomex_crop_cells
        self.phase_function = config.phase_function
        self.hg_g = config.hg_g
        self.aerosol_model = config.aerosol_model
        self.aod_550 = config.aod_550
        self.ozone_dobson = config.ozone_dobson or 0.0
        self.water_vapour_g_cm2 = config.water_vapour_g_cm2 or 0.0
        self.surface_pressure_hpa = config.surface_pressure_hpa or 0.0
        self.water_body = config.water_body
        self.chlorophyll_mg_m3 = config.chlorophyll_mg_m3
        self.water_model = config.water_model
        self.sea_spectrum_file = config.sea_spectrum_file
        self.matte_offset = config.matte_offset or 0.0
        self.no_atmosphere = config.no_atmosphere
        self.pointing_noise_enabled = config.pointing_noise_enabled
        self.yaw_factor = config.yaw_factor
        self.acquisition_interval_s = config.acquisition_interval_s
        self.headless_renders = config.renders
        # Set the sigmas without the preset logic reacting to each one, then
        # name the resulting set (a preset if it matches one, else Custom).
        self._applying_preset = True
        try:
            for name in DEFAULT_NOISE_PARAMS:
                setattr(self, name, getattr(config, name))
        finally:
            self._applying_preset = False
        self.noise_preset = self._matching_noise_preset()
        self.noise_seed = config.noise_seed
        self._sim.reset_noise(config.noise_seed)

    def _show_status(self, text: str) -> None:
        self.status_text = text
        GUI.process_events()

    # ---- the BOMEX clouds
    def _bomex_settings(self) -> dict:
        """The scenario's BOMEX fields from the controls (see PlaygroundConfig.bomex_selection). bomex_netcdf is
        the preview cloud: the one the Render and Voxels per pixel buttons use."""
        if self.bomex_selection == BOMEX_ONE_FILE:
            path = Path(self.bomex_netcdf.strip()) if self.bomex_netcdf.strip() else None
            return {"bomex_selection": BOMEX_ONE_FILE, "bomex_folder": str(path.parent) if path else "",
                    "bomex_files": [path.name] if path else [], "bomex_pattern": self.bomex_pattern,
                    "bomex_netcdf": str(path) if path else ""}
        if self.bomex_selection == BOMEX_SEVERAL_FILES:
            folder = self.bomex_list_folder.strip()
            preview = self.bomex_preview if self.bomex_preview in self.bomex_file_names else ""
            return {"bomex_selection": BOMEX_SEVERAL_FILES, "bomex_folder": folder, "bomex_files": list(self.bomex_file_names),
                    "bomex_pattern": self.bomex_pattern, "bomex_netcdf": str(Path(folder) / preview) if preview else ""}
        folder = self.bomex_folder.strip()
        preview = self.bomex_preview if self.bomex_preview in self.bomex_preview_choices else ""
        return {"bomex_selection": BOMEX_FOLDER, "bomex_folder": folder, "bomex_files": [],
                "bomex_pattern": self.bomex_pattern, "bomex_netcdf": str(Path(folder) / preview) if preview and folder else ""}

    def _apply_bomex(self, config: PlaygroundConfig) -> None:
        self.bomex_pattern = config.bomex_pattern
        self.bomex_selection = config.bomex_selection
        preview = Path(config.bomex_netcdf) if config.bomex_netcdf else None
        if config.bomex_selection == BOMEX_ONE_FILE:
            if config.bomex_files and config.bomex_folder:
                self.bomex_netcdf = str(Path(config.bomex_folder) / config.bomex_files[0])
            else:  # an older scenario: only the file's path
                self.bomex_netcdf = config.bomex_netcdf
        elif config.bomex_selection == BOMEX_SEVERAL_FILES:
            self.bomex_list_folder = config.bomex_folder
            self.bomex_file_names = list(config.bomex_files)
        else:
            self.bomex_folder = config.bomex_folder
        self._update_bomex_found()
        if preview is not None:
            try:
                name = str(preview.relative_to(config.bomex_folder)) if config.bomex_folder else preview.name
            except ValueError:
                name = preview.name
            if name in self.bomex_preview_choices:
                self.bomex_preview = name

    def _bomex_browse_button_fired(self) -> None:
        dialog = FileDialog(
            action="open",
            default_directory=str(Path(self.bomex_netcdf).parent) if self.bomex_netcdf else "",
            wildcard="NetCDF files (*.nc)|*.nc|",
        )
        if dialog.open() == OK:
            self.bomex_netcdf = dialog.path

    def _bomex_add_button_fired(self) -> None:
        dialog = FileDialog(
            action="open files",
            default_directory=self.bomex_list_folder or "",
            wildcard="NetCDF files (*.nc)|*.nc|",
        )
        if dialog.open() != OK:
            return
        paths = [Path(p) for p in dialog.paths]
        folders = {p.parent for p in paths} | ({Path(self.bomex_list_folder)} if self.bomex_file_names else set())
        if len(folders) > 1:
            self.status_text = ("The BOMEX files must be in one folder (so that a server can name its own with "
                                "--bomex-dir). Choose them from one folder, or use 'A folder' with a pattern.")
            return
        self.bomex_list_folder = str(paths[0].parent)
        self.bomex_file_names = list(dict.fromkeys([*self.bomex_file_names, *(p.name for p in paths)]))

    def _bomex_remove_button_fired(self) -> None:
        self.bomex_file_names = []

    def _bomex_folder_button_fired(self) -> None:
        from pyface.api import DirectoryDialog

        dialog = DirectoryDialog(default_path=self.bomex_folder or "")
        if dialog.open() == OK:
            self.bomex_folder = dialog.path

    @observe(["bomex_selection", "bomex_netcdf", "bomex_file_names", "bomex_list_folder", "bomex_folder", "bomex_pattern",
              "cloud_source"])
    def _bomex_changed(self, event) -> None:
        self._update_bomex_found()

    def _update_bomex_found(self) -> None:
        """How many files the BOMEX choice names, and how many have the droplet spectrum; the preview choices."""
        if self.cloud_source != CLOUD_BOMEX:
            return
        settings = self._bomex_settings()
        if self.bomex_selection == BOMEX_ONE_FILE and not settings["bomex_files"]:
            self.bomex_found_text, self.bomex_preview_choices = "No file chosen.", []
            return
        probe = PlaygroundConfig(tle="", time_utc="", **{k: v for k, v in settings.items() if k != "bomex_netcdf"})
        try:
            paths = bomex_datasets(probe)
        except ValueError as exc:
            self.bomex_found_text, self.bomex_preview_choices = str(exc), []
            return
        folder = Path(settings["bomex_folder"]) if settings["bomex_folder"] else None
        names = [str(p.relative_to(folder)) if folder else p.name for p in paths]
        self.bomex_preview_choices = names
        if self.bomex_preview not in names:
            self.bomex_preview = names[0] if names else ""
        if not paths:
            self.bomex_found_text = "No file matches."
            return
        here = [p for p in paths if p.is_file()]
        text = f"{len(paths)} file(s)"
        if len(here) < len(paths):
            text += f", {len(paths) - len(here)} not on this computer (they can be on the server)"
        if here and len(here) <= 100:
            from swac.simulate import has_droplet_spectrum

            without = []
            for p in here:
                try:
                    if not has_droplet_spectrum(p):
                        without.append(p.name)
                except OSError:
                    without.append(p.name)
            text += f"; {len(here) - len(without)} with the droplet spectrum FNCD"
            if without:
                text += f", {len(without)} without (skipped by the simulation)"
                usable = [n for n, p in zip(names, paths) if p.name not in without]
                if usable and Path(self.bomex_preview).name in without:  # a preview that cannot be rendered
                    self.bomex_preview = usable[0]
        self.bomex_found_text = text

    # ---- the processing settings (the Process tabs)
    def processing_settings(self) -> Settings:
        return Settings(
            quantity=self.p_quantity,
            spectral=self.p_spectral,
            centres_nm=(self.p_centre_blue, self.p_centre_green, self.p_centre_red),
            fwhm_nm=(self.p_fwhm_blue, self.p_fwhm_green, self.p_fwhm_red),
            response_csv=self.p_response_csv,
            responsivity=self.p_responsivity,
            exposure_s=self.p_exposure_s,
            white_balance=self.p_white_balance,
            gains=(self.p_gain_blue, self.p_gain_green, self.p_gain_red),
            normalisation=self.p_normalisation,
            percentile=self.p_percentile,
            normalise_over=self.p_normalise_over,
            gain=self.p_gain,
            saturation=self.p_saturation,
            highlights=self.p_highlights,
            tone=self.p_tone,
            gamma=self.p_gamma,
            view=self.p_view,
            pol_channel=self.p_pol_channel,
            dolp_max_pct=self.p_dolp_max,
            save={"png": self.p_save_png, "linear": self.p_save_linear, "dolp": self.p_save_dolp, "aolp": self.p_save_aolp},
        )

    def apply_processing_settings(self, s: Settings) -> None:
        self.p_quantity, self.p_spectral = s.quantity, s.spectral
        self.p_centre_blue, self.p_centre_green, self.p_centre_red = s.centres_nm
        self.p_fwhm_blue, self.p_fwhm_green, self.p_fwhm_red = s.fwhm_nm
        self.p_response_csv = s.response_csv
        self.p_responsivity, self.p_exposure_s = s.responsivity, s.exposure_s
        self.p_white_balance = s.white_balance
        self.p_gain_blue, self.p_gain_green, self.p_gain_red = s.gains
        self.p_normalisation, self.p_percentile, self.p_normalise_over = s.normalisation, s.percentile, s.normalise_over
        self.p_gain, self.p_saturation = s.gain, s.saturation
        self.p_highlights, self.p_tone, self.p_gamma, self.p_view = s.highlights, s.tone, s.gamma, s.view
        self.p_pol_channel, self.p_dolp_max = s.pol_channel, s.dolp_max_pct
        self.p_save_png, self.p_save_linear = bool(s.save.get("png")), bool(s.save.get("linear"))
        self.p_save_dolp, self.p_save_aolp = bool(s.save.get("dolp")), bool(s.save.get("aolp"))

    def _p_response_button_fired(self) -> None:
        dialog = FileDialog(action="open", wildcard="CSV files (*.csv;*.txt)|*.csv;*.txt|")
        if dialog.open() == OK:
            self.p_response_csv = dialog.path

    def _ask_json_path(self, action: str, default_name: str) -> Path | None:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        dialog = FileDialog(
            action=action,
            default_directory=str(CONFIG_DIR),
            default_filename=default_name if action == "save as" else "",
            wildcard="JSON files (*.json)|*.json|",
        )
        if dialog.open() != OK:
            return None
        path = Path(dialog.path)
        if action == "save as" and path.suffix.lower() != ".json":
            path = path.with_suffix(".json")
        return path

    def _save_processing_button_fired(self) -> None:
        path = self._ask_json_path("save as", "processing.json")
        if path is None:
            return
        try:
            settings = self.processing_settings()
            settings.validate()
            settings.save_file(path)
        except Exception as exc:
            self.status_text = f"Could not save the processing settings: {exc}"
            return
        self.processing_name = path.name
        self.status_text = f"Saved the processing settings to {path}."

    def _load_processing_button_fired(self) -> None:
        path = self._ask_json_path("open", "")
        if path is None:
            return
        try:
            self.apply_processing_settings(Settings.load_file(path))
        except Exception as exc:
            self.status_text = f"Could not load the processing settings: {exc}"
            return
        self.processing_name = path.name
        self.status_text = f"Loaded the processing settings of {path}."

    @observe(["scenario_name", "processing_name"])
    def _names_changed(self, event) -> None:
        self._update_commands()

    def _update_commands(self) -> None:
        stem = Path(self.scenario_name).stem
        run = RUN_FOLDER_HINT.format(stem=stem)
        self.commands_text = (
            "On the server, after copying the two files there:\n"
            f"  swac simulate {self.scenario_name} --output {run} --bomex-dir <the server's BOMEX folder>\n"
            f"  swac process {self.processing_name} --input {run} --output processed/{stem}"
        )

    # ---- the scenario
    def _save_config_button_fired(self) -> None:
        path = self._ask_json_path("save as", "scenario.json")
        if path is None:
            return
        try:
            config = self._current_config()
            config.validate(require_dataset=False)  # the dataset may be only on the server that runs it
            config.save(path)
        except Exception as exc:
            self.status_text = f"Could not save the scenario: {exc}"
        else:
            self.scenario_name = path.name
            self.status_text = f"Saved the scenario to {path} (geometry at {config.time_utc}): run it with swac simulate {path.name}"

    def _load_config_button_fired(self) -> None:
        path = self._ask_json_path("open", "")
        if path is None:
            return
        try:
            config = PlaygroundConfig.load(path, require_dataset=False)
        except Exception as exc:
            self.status_text = f"Could not load the scenario: {exc}"
            return
        self._apply_config(config)
        self._recompute_point_a()
        self._update_noise_budget()
        self.scenario_name = path.name
        same_geometry = (
            parse_time_utc(config.time_utc) == parse_time_utc(self._sim.time_utc)
            and config.tle.strip() == self._sim.tle_text.strip()
        )
        self.status_text = f"Loaded the scenario {path}." + (
            ""
            if same_geometry
            else (
                f" Note: its satellite geometry (time {config.time_utc}) differs from "
                f"this window's ({self._sim.time_utc}) and was not applied - open it "
                f"with 'swac playground {path.name}' to restore it."
            )
        )

    # ---- the Memory tab
    def _load_cache_limit(self) -> None:
        """Show the cloud cache limit in force on this computer (swac.core.cloud_cache_limit_bytes()), without
        saving it again."""
        env_text = os.environ.get(core.CLOUD_CACHE_LIMIT_ENV, "").strip()
        try:
            limit = core.cloud_cache_limit_bytes()
            env_error = ""
        except ValueError as exc:  # a bad environment variable: show it, start from the saved limit
            limit = core.saved_cloud_cache_limit_bytes()
            env_error = f" It is not a size ({exc}), so it is ignored here."
        self._loading_cache_limit = True
        try:
            self.cache_limit_enabled = limit is not None
            if limit is not None:
                self.cache_limit_gb = min(max(round(limit / GB, 3), CACHE_LIMIT_MIN_GB), CACHE_LIMIT_MAX_GB)
        finally:
            self._loading_cache_limit = False
        paragraphs = [
            "When a new cloud file makes the cache larger than the limit, the cloud files used least recently "
            "are removed; they are built again if their clouds are rendered again.",
            f"Saved on this computer ({core.USER_SETTINGS_PATH}), not in the scenario. swac simulate on this "
            "computer uses it too, unless its --cloud-cache-limit option is given.",
        ]
        if env_text:
            paragraphs.append(
                f"The environment variable {core.CLOUD_CACHE_LIMIT_ENV} is set ({env_text}): it was this tab's "
                "starting value, and swac simulate uses it before the limit saved here." + env_error
            )
        # a read-only text does not wrap: break the lines here, or the window grows to fit the longest
        self.cache_limit_note = "\n".join(
            textwrap.fill(p, CACHE_NOTE_WIDTH, break_long_words=False, break_on_hyphens=False) for p in paragraphs
        )
        self._update_cache_info()

    @observe(["cache_limit_enabled", "cache_limit_gb"])
    def _cache_limit_changed(self, event) -> None:
        if self._loading_cache_limit:
            return
        limit = int(self.cache_limit_gb * GB) if self.cache_limit_enabled else None
        # this window's choice applies to its renders whatever the environment says
        core.GENERATED_CLOUD_LIMIT_BYTES = core.NO_CLOUD_CACHE_LIMIT if limit is None else limit
        try:
            core.save_cloud_cache_limit(limit)
        except OSError as exc:
            self.status_text = f"Could not save the cloud cache limit: {exc}"
        self._update_cache_info()

    def _current_cache_limit(self) -> int | None:
        try:
            return core.cloud_cache_limit_bytes()
        except ValueError:
            return None

    def _update_cache_info(self) -> None:
        self.cache_folder_text = str(core.GENERATED_CLOUD_DIR)
        size = core.cloud_cache_size_bytes()
        limit = self._current_cache_limit()
        self.cache_usage_text = f"{core.cloud_cache_file_count()} cloud file(s), {core.format_size(size)}" + (
            f" (limit {core.format_size(limit)})" if limit is not None else " (no limit)"
        )

    def _cache_refresh_button_fired(self) -> None:
        self._update_cache_info()

    def _cache_apply_button_fired(self) -> None:
        limit = self._current_cache_limit()
        if limit is None:
            self.status_text = "There is no cloud cache limit to apply."
            return
        removed = core.prune_cloud_cache(on_status=self._show_status)
        if not removed and core.cloud_cache_size_bytes() <= limit:
            self.status_text = f"The cloud cache is within its limit ({core.format_size(limit)}): nothing removed."
        self._update_cache_info()

    def _cache_clear_button_fired(self) -> None:
        count = core.cloud_cache_file_count()
        if count == 0:
            self.status_text = "The cloud cache is already empty."
            return
        size = core.format_size(core.cloud_cache_size_bytes())
        if confirm(None, f"Remove the {count} cloud file(s) ({size}) in {core.GENERATED_CLOUD_DIR}?\n"
                         "Each is built again when its cloud is rendered again.", title="Empty the cloud cache") != YES:
            return
        removed = core.prune_cloud_cache(limit_bytes=0, protect_recent=False)
        left = core.cloud_cache_file_count()
        self.status_text = f"Removed {len(removed)} cloud file(s) from the cloud cache." + (
            f" {left} could not be removed (open in another program)." if left else ""
        )
        self._update_cache_info()

    def _estimate_voxels_button_fired(self) -> None:
        if self.mode == FORMATION_MODE and not self.satellites_to_render:
            self.status_text = "Select at least one satellite first."
            return
        try:
            summary, details = self._sim.estimate_pixel_voxels(
                self._current_config(), on_status=self._show_status
            )
        except Exception as exc:  # e.g. the BOMEX file is missing
            self.status_text = details = f"Could not estimate the voxels per pixel: {exc}"
        else:
            # One line per view in the window, so that several satellites fit;
            # the full report goes to the terminal, where it is easy to read and copy.
            self.status_text = summary + "\n(details in the terminal)"
        print(details, flush=True)
        self._update_cache_info()  # it may have built a cloud file

    def _render_button_fired(self) -> None:
        if self.mode == FORMATION_MODE and not self.satellites_to_render:
            self.status_text = "Select at least one satellite first."
            return
        try:
            self.status_text = self._sim.render(
                self._current_config(), on_status=self._show_status
            )
        except Exception as exc:  # a GPU/auxdata/SMART-G failure shouldn't crash the GUI
            self.status_text = f"Render failed: {exc}"
        self._update_noise_budget()
        self._update_cache_info()  # it may have built a cloud file


def run_playground(config_path: Path | None = None) -> None:
    """Entry point. Named to avoid colliding with the `main` module this
    file imports everything from.

    Without `config_path`, places the satellites at the current time from
    a live TLE. With one, restores that saved scenario's settings *and* its
    exact satellite geometry (time + TLE)."""
    if config_path is None:
        tle_text = base.get_tle()
        simulation = PlaygroundSimulation(
            base.build_satellite(tle_text), load.timescale().now(), tle_text
        )
        config = None
    else:
        config = PlaygroundConfig.load(config_path, require_dataset=False)
        simulation = PlaygroundSimulation.from_config(config)
    app = SmartgPlayground(simulation, config)
    # The scene window first (it only lives while the settings window does), then the
    # settings window, which runs the GUI's event loop.
    scene_ui = app.edit_traits(view="scene_view")
    app.configure_traits(view="controls_view")
    scene_ui.dispose()

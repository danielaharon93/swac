"""The processing settings: one list, used by the processing window, the playground's Process tabs and
`swac process`, and kept in processing.json.

The file is the settings below as JSON. It may also hold "source" (the raw result the processing window had
open when it saved them), which is ignored. Older files without the newer settings get their defaults.
"""

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

CHANNEL_NAMES = ("blue", "green", "red")  # the order of the arrays' last axis

QUANTITIES = ("reflectance", "radiance", "dn")
SPECTRAL_CHOICES = ("saved", "gaussian", "csv", "modis_terra", "modis_aqua", "cloudct")
# The CloudCT camera's normalised spectral responsivity (one curve: the camera is monochrome); see
# data/cloudct/README.md. Its radiance is the integral of L(lambda) x response, in W m-2 sr-1, and its
# signal in digital numbers is DN = G_eff x that x the exposure time.
CLOUDCT_G_EFF = 18.3  # DN / (W m-2 sr-1 s), from the camera's radiometric calibration
WHITE_BALANCES = ("none", "sun", "gray")
NORMALISATIONS = ("none", "percentile")
# With normalisation on, a batch of raw results is scaled either with one level for all of them ("run", so
# that the images can be compared) or each on its own ("image"). One result alone is always on its own.
NORMALISE_OVER = ("run", "image")
HIGHLIGHTS = ("clip", "rolloff")
TONES = ("gamma", "srgb", "linear")
VIEWS = ("colour", *CHANNEL_NAMES)
MAPS = ("image", "dolp", "aolp")  # what the window's image pane shows: the colour image, or a polarization map
PLOTS = ("spectrum", "dolp", "aolp")  # what the window's plot shows against wavelength
# What a batch writes for each raw result: the image (PNG), its linear values (.npy), the DoLP and AoLP maps (PNG).
SAVE_CHOICES = ("png", "linear", "dolp", "aolp")
DEFAULT_SAVE = {"png": True, "linear": True, "dolp": True, "aolp": False}


@dataclass
class Settings:
    quantity: str = "reflectance"
    spectral: str = "saved"
    centres_nm: tuple = (460.0, 540.0, 610.0)  # blue, green, red filters (Gaussian)
    fwhm_nm: tuple = (70.0, 80.0, 90.0)
    response_csv: str = ""  # columns: nm, blue, green, red
    # The sun zenith for the radiance. A raw result that records its own (in its _radiance.json) uses that.
    sza_deg: float = 0.0
    responsivity: float = CLOUDCT_G_EFF  # G_eff, DN / (W m-2 sr-1 s): for quantity "dn"
    exposure_s: float = 1.0  # the exposure time, for quantity "dn"
    white_balance: str = "none"
    gains: tuple = (1.0, 1.0, 1.0)  # blue, green, red
    normalisation: str = "none"
    percentile: float = 99.5
    normalise_over: str = "run"  # a batch: one level for all the results, or each on its own
    gain: float = 1.0
    saturation: float = 1.0
    highlights: str = "clip"
    tone: str = "gamma"
    gamma: float = 1.8
    view: str = "colour"
    map: str = "image"  # "dolp" or "aolp": show that polarization map instead of the image
    pol_channel: str = "green"  # the channel the polarization maps are of
    dolp_max_pct: float = 0.0  # the DoLP map's full scale, in percent; 0: the largest value
    plot: str = "spectrum"  # what the plot shows against wavelength: "spectrum", "dolp" or "aolp"
    save: dict = field(default_factory=lambda: dict(DEFAULT_SAVE))  # what a batch writes, see SAVE_CHOICES

    def validate(self) -> None:
        """Raise ValueError for a value no window could have set (e.g. in a hand-edited file)."""
        for name, choices in (
            ("quantity", QUANTITIES), ("spectral", SPECTRAL_CHOICES), ("white_balance", WHITE_BALANCES),
            ("normalisation", NORMALISATIONS), ("normalise_over", NORMALISE_OVER), ("highlights", HIGHLIGHTS),
            ("tone", TONES), ("view", VIEWS), ("map", MAPS), ("pol_channel", CHANNEL_NAMES), ("plot", PLOTS),
        ):
            if getattr(self, name) not in choices:
                raise ValueError(f"{name} must be one of {choices}, not {getattr(self, name)!r}")
        for name in ("centres_nm", "fwhm_nm", "gains"):
            if len(getattr(self, name)) != 3:
                raise ValueError(f"{name} needs three values (blue, green, red)")
        unknown = sorted(set(self.save) - set(SAVE_CHOICES))
        if unknown:
            raise ValueError(f"save: unknown output(s) {unknown}; the choices are {SAVE_CHOICES}")
        if not 0.0 < self.percentile <= 100.0:
            raise ValueError("percentile must be in (0, 100]")
        if self.gamma <= 0 or self.gain <= 0:
            raise ValueError("gamma and gain must be > 0")

    def to_json(self, source: str | Path | None = None) -> str:
        data = {**({"source": str(source)} if source else {}), **asdict(self)}
        return json.dumps(data, indent=2) + "\n"

    def save_file(self, path: str | Path, source: str | Path | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(source), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: dict) -> "Settings":
        data = dict(data)
        data.pop("source", None)
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown processing setting(s): {', '.join(unknown)}")
        for name in ("centres_nm", "fwhm_nm", "gains"):
            if name in data:
                data[name] = tuple(float(v) for v in data[name])
        if "save" in data:
            data["save"] = {**DEFAULT_SAVE, **data["save"]}
        settings = cls(**data)
        settings.validate()
        return settings

    @classmethod
    def load_file(cls, path: str | Path) -> "Settings":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

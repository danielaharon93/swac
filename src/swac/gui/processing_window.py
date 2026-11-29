"""The processing window: one raw result, its processing settings, and (Process many...) a whole run."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from swac.processing import batch
from swac.processing.settings import DEFAULT_SAVE
from swac.processing.core import (
    CHANNEL_NAMES,
    CLOUDCT_G_EFF,
    Legend,
    Loaded,
    Result,
    Settings,
    base_channels,
    draw_spectrum,
    load,
    polarization_array,
    polarization_image,
    process,
    spectrum_plot_data,
)


def run_window(initial: str | None = None, run: bool = True):
    from PyQt6 import QtCore, QtGui, QtWidgets  # before matplotlib's Qt backend, which follows it

    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
    from matplotlib.figure import Figure

    class ImageView(QtWidgets.QLabel):
        """The image, scaled to the widget with hard pixel edges; a click gives the pixel."""

        clicked = QtCore.pyqtSignal(int, int)  # the pixel's x (column) and y (row from the top)

        def mousePressEvent(self, event):
            pixmap = self.pixmap()
            if self._image is None or pixmap is None or pixmap.isNull():
                return
            x = (event.position().x() - (self.width() - pixmap.width()) / 2) / pixmap.width()
            y = (event.position().y() - (self.height() - pixmap.height()) / 2) / pixmap.height()
            if 0 <= x < 1 and 0 <= y < 1:
                self.clicked.emit(int(x * self._image.width()), int(y * self._image.height()))

        def __init__(self):
            super().__init__()
            self.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            self.setMinimumSize(320, 320)
            self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Ignored)
            self._image = None
            self._marker = None

        def show_array(self, rgb: np.ndarray):
            rgb = np.ascontiguousarray(rgb)
            h, w, _ = rgb.shape
            self._image = QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format.Format_RGB888).copy()
            self._refresh()

        def set_marker(self, pixel: tuple[int, int] | None):
            """Outline this pixel (x, y) on the image, e.g. the one a plot is for; None: no outline."""
            self._marker = pixel
            self._refresh()

        def _refresh(self):
            if self._image is None:
                return
            pixmap = QtGui.QPixmap.fromImage(self._image).scaled(
                self.size(),
                QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                QtCore.Qt.TransformationMode.FastTransformation,
            )
            if self._marker is not None:
                x, y = self._marker
                if 0 <= x < self._image.width() and 0 <= y < self._image.height():
                    scale = pixmap.width() / self._image.width()
                    size = max(scale, 9.0)  # a pixel drawn smaller than this would be hard to see
                    left, top = (x + 0.5) * scale - size / 2, (y + 0.5) * scale - size / 2
                    painter = QtGui.QPainter(pixmap)
                    for colour, width in ((QtCore.Qt.GlobalColor.black, 4), (QtCore.Qt.GlobalColor.white, 2)):
                        painter.setPen(QtGui.QPen(colour, width))
                        painter.drawRect(QtCore.QRectF(left, top, size, size))
                    painter.end()
            self.setPixmap(pixmap)

        def resizeEvent(self, event):
            super().resizeEvent(event)
            self._refresh()

    class Window(QtWidgets.QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("SWaC - process raw results")
            self.loaded: Loaded | None = None
            self.result: Result | None = None
            self._cache_key = None
            self._cache = None
            self._building = True
            # the settings that only a batch uses (set in the Process many dialog, kept in processing.json)
            self.batch_settings = {"normalise_over": Settings.normalise_over, "save": dict(DEFAULT_SAVE)}

            self.view = ImageView()
            self.info = QtWidgets.QLabel("Open a raw result (<name>.npy).")
            self.info.setWordWrap(True)
            self.message = QtWidgets.QLabel("")
            self.message.setWordWrap(True)
            self.message.setStyleSheet("color: #b00020;")
            self.stats = QtWidgets.QPlainTextEdit()
            self.stats.setReadOnly(True)
            self.stats.setMaximumHeight(110)
            self.stats.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
            self.stats.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.NoWrap)

            controls = QtWidgets.QWidget()
            column = QtWidgets.QVBoxLayout(controls)
            column.addLayout(self._buttons())
            column.addWidget(self.info)
            column.addWidget(self._group_values())
            column.addWidget(self._group_channels())
            column.addWidget(self._group_colour())
            column.addWidget(self._group_display())
            column.addWidget(self._group_plot())
            column.addWidget(self._group_polarization())
            column.addWidget(self.message)
            column.addStretch(1)
            scroll = QtWidgets.QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(controls)
            natural = controls.sizeHint().width()  # the controls' own width, so nothing is clipped
            scroll.setMinimumWidth(natural + 40)  # room for the scroll bar and the frame
            scroll.setMaximumWidth(natural + 100)

            self.figure = Figure(figsize=(6, 3), layout=None)
            self.canvas = FigureCanvasQTAgg(self.figure)
            self.plot_box = QtWidgets.QWidget()
            plot_layout = QtWidgets.QVBoxLayout(self.plot_box)
            plot_layout.setContentsMargins(0, 0, 0, 0)
            plot_layout.addWidget(NavigationToolbar2QT(self.canvas, self.plot_box))
            plot_layout.addWidget(self.canvas, 1)
            self.plot_box.setMinimumHeight(220)
            self.view.clicked.connect(self._pixel_clicked)

            right = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
            self.legend_figure = Figure(figsize=(6, 0.8), layout=None)
            self.legend_canvas = FigureCanvasQTAgg(self.legend_figure)
            self.legend_canvas.setFixedHeight(64)
            view_box = QtWidgets.QWidget()
            view_layout = QtWidgets.QVBoxLayout(view_box)
            view_layout.setContentsMargins(0, 0, 0, 0)
            view_layout.setSpacing(0)
            view_layout.addWidget(self.view, 1)
            view_layout.addWidget(self.legend_canvas)
            right.addWidget(view_box)
            right.addWidget(self.plot_box)
            right.addWidget(self.stats)
            right.setStretchFactor(0, 3)
            right.setStretchFactor(1, 2)
            right.setCollapsible(0, False)
            self.show_plot.setChecked(True)  # the plot is on from the start; click a pixel to choose it
            splitter = QtWidgets.QSplitter()
            splitter.addWidget(scroll)
            splitter.addWidget(right)
            splitter.setStretchFactor(1, 1)
            self.setCentralWidget(splitter)
            self.resize(1280, 780)
            self._building = False
            self._sync_enabled()

        # ---- building the controls
        def _buttons(self):
            rows = QtWidgets.QVBoxLayout()
            for group in (
                (("Open...", self.open_dialog), ("Save image...", self.save_image),
                 ("Save linear data...", self.save_linear), ("Save settings...", self.save_settings)),
                (("Load settings...", self.load_settings), ("Process many...", self.process_many)),
            ):
                row = QtWidgets.QHBoxLayout()
                for text, slot in group:
                    button = QtWidgets.QPushButton(text)
                    button.clicked.connect(slot)
                    row.addWidget(button)
                if len(group) < 4:
                    row.addStretch(1)
                rows.addLayout(row)
            return rows

        def _combo(self, items, tooltip=""):
            box = QtWidgets.QComboBox()
            for value, label in items:
                box.addItem(label, value)
            box.setToolTip(tooltip)
            box.currentIndexChanged.connect(self._changed)
            return box

        def _spin(self, low, high, value, step, decimals=2, suffix="", tooltip=""):
            box = QtWidgets.QDoubleSpinBox()
            box.setRange(low, high)
            box.setDecimals(decimals)
            box.setSingleStep(step)
            box.setValue(value)
            box.setSuffix(suffix)
            box.setToolTip(tooltip)
            box.valueChanged.connect(self._changed)
            return box

        def _group_values(self):
            group = QtWidgets.QGroupBox("1  What the numbers are")
            form = QtWidgets.QFormLayout(group)
            self.quantity = self._combo(
                [
                    ("reflectance", "Reflectance (the sun's spectrum divided out)"),
                    ("radiance", "Radiance (the sun's spectrum kept)"),
                    ("dn", "Digital number (CloudCT camera: G_eff x L_eff x exposure)"),
                ],
                "Radiance = reflectance x solar irradiance x cos(sun zenith) / pi, in W m-2 um-1 sr-1 (with the "
                "CloudCT camera response: the integral of L x eta_hat, in W m-2 sr-1). DN needs the CloudCT camera "
                "response: DN = G_eff x L_eff x exposure time.",
            )
            self.sza = self._spin(0, 89.9, 0, 1, 2, " deg", "Sun zenith angle, for the radiance")
            self.responsivity = self._spin(
                0.001, 1e6, CLOUDCT_G_EFF, 1, 3, " DN/(W m-2 sr-1 s)",
                "The CloudCT camera's radiometric responsivity G_eff, from its radiometric calibration",
            )
            self.exposure = self._spin(1e-6, 1e4, Settings.exposure_s, 0.01, 6, " s", "The exposure time the simulation assumes")
            form.addRow("Quantity", self.quantity)
            form.addRow("Sun zenith", self.sza)
            form.addRow("Responsivity G_eff", self.responsivity)
            form.addRow("Exposure time", self.exposure)
            return group

        def _group_channels(self):
            group = QtWidgets.QGroupBox("2  How the channels are made")
            form = QtWidgets.QFormLayout(group)
            self.spectral = self._combo(
                [
                    ("saved", "As simulated"),
                    ("gaussian", "Gaussian filters (needs the wavelengths)"),
                    ("csv", "Response file (needs the wavelengths)"),
                    ("modis_terra", "MODIS Terra response, b03 b04 b01 (needs the wavelengths)"),
                    ("modis_aqua", "MODIS Aqua response, b03 b04 b01 (needs the wavelengths)"),
                    ("cloudct", "CloudCT camera response, one gray channel (needs the wavelengths)"),
                ],
                "The wavelength options rebuild the channels from <name>_spectral.npz (grid band set only)",
            )
            form.addRow("Channels", self.spectral)
            self.centre, self.fwhm = [], []
            for k, name in enumerate(CHANNEL_NAMES):
                centre = self._spin(300, 1000, Settings.centres_nm[k], 5, 0, " nm")
                fwhm = self._spin(5, 500, Settings.fwhm_nm[k], 5, 0, " nm")
                self.centre.append(centre)
                self.fwhm.append(fwhm)
                row = QtWidgets.QHBoxLayout()
                row.addWidget(QtWidgets.QLabel("centre"))
                row.addWidget(centre)
                row.addWidget(QtWidgets.QLabel("width (FWHM)"))
                row.addWidget(fwhm)
                form.addRow(f"Filter {name}", row)
            self.csv_label = QtWidgets.QLabel("(none)")
            self.csv_button = QtWidgets.QPushButton("Choose...")
            self.csv_button.clicked.connect(self.choose_csv)
            self.csv_button.setToolTip("A CSV with the columns nm, blue, green, red (a header line is skipped)")
            row = QtWidgets.QHBoxLayout()
            row.addWidget(self.csv_button)
            row.addWidget(self.csv_label, 1)
            form.addRow("Response file", row)
            self.csv_path = ""
            return group

        def _group_colour(self):
            group = QtWidgets.QGroupBox("3  Colour")
            form = QtWidgets.QFormLayout(group)
            self.white_balance = self._combo(
                [
                    ("none", "None"),
                    ("sun", "Divide out the sun's colour (radiance only)"),
                    ("gray", "Gray world (equal channel means)"),
                ]
            )
            form.addRow("White balance", self.white_balance)
            self.gains = []
            row = QtWidgets.QHBoxLayout()
            for name in CHANNEL_NAMES:
                gain = self._spin(0.0, 10.0, 1.0, 0.05, 2)
                self.gains.append(gain)
                row.addWidget(QtWidgets.QLabel(name))
                row.addWidget(gain)
            form.addRow("Channel gains", row)
            self.normalisation = self._combo(
                [("none", "None"), ("percentile", "The percentile below becomes 1")],
                "Switching to radiance turns this on, since radiances are far above 1",
            )
            self.percentile = self._spin(50, 100, 99.5, 0.5, 1, " %")
            form.addRow("Normalise", self.normalisation)
            form.addRow("Percentile", self.percentile)
            self.gain = self._spin(0.001, 1000, 1.0, 0.1, 3)
            self.saturation = self._spin(0.0, 3.0, 1.0, 0.1, 2, tooltip="0: gray, 1: as is, above 1: more colour")
            form.addRow("Gain", self.gain)
            form.addRow("Saturation", self.saturation)
            return group

        def _group_display(self):
            group = QtWidgets.QGroupBox("4  Display")
            form = QtWidgets.QFormLayout(group)
            self.highlights = self._combo(
                [("clip", "Clip at 1"), ("rolloff", "Roll off, x / (1 + x)")],
                "Roll-off keeps bright clouds from saturating; it also darkens the midtones",
            )
            self.tone = self._combo([("gamma", "Gamma"), ("srgb", "sRGB"), ("linear", "Linear")])
            self.gamma = self._spin(0.5, 4.0, 1.8, 0.1, 2, tooltip="The playground's PNGs use 1.8")
            self.show_channel = self._combo([("colour", "Colour")] + [(n, n.capitalize() + " only") for n in CHANNEL_NAMES])
            form.addRow("Highlights", self.highlights)
            form.addRow("Tone curve", self.tone)
            form.addRow("Gamma", self.gamma)
            form.addRow("Show", self.show_channel)
            return group

        def _group_plot(self):
            group = QtWidgets.QGroupBox("5  Spectrum plot")
            form = QtWidgets.QFormLayout(group)
            self.show_plot = QtWidgets.QCheckBox("Plot reflectance (or radiance) against wavelength")
            self.show_plot.setToolTip(
                "For one pixel: click it in the image. The values at the simulated wavelengths (grid band "
                "set), with each channel's value over the wavelengths it covers. A wavelength that got few "
                "photons is noisy."
            )
            self.show_plot.toggled.connect(self._plot_toggled)
            self.pixel_x = QtWidgets.QSpinBox()
            self.pixel_y = QtWidgets.QSpinBox()
            for box in (self.pixel_x, self.pixel_y):
                box.setRange(0, 0)
                box.valueChanged.connect(self._changed)
            row = QtWidgets.QHBoxLayout()
            row.addWidget(QtWidgets.QLabel("x"))
            row.addWidget(self.pixel_x)
            row.addWidget(QtWidgets.QLabel("y"))
            row.addWidget(self.pixel_y)
            form.addRow(self.show_plot)
            form.addRow("Pixel (or click the image)", row)
            return group

        def _group_polarization(self):
            group = QtWidgets.QGroupBox("6  Polarization")
            form = QtWidgets.QFormLayout(group)
            self.pol_note = QtWidgets.QLabel("")
            self.pol_note.setWordWrap(True)
            self.pol_map = self._combo(
                [
                    ("image", "The image above"),
                    ("dolp", "Degree of linear polarization (DoLP)"),
                    ("aolp", "Angle of linear polarization (AoLP)"),
                ],
                "DoLP = sqrt(Q^2 + U^2) / I, 0 to 100 %. AoLP = atan2(U, Q) / 2, -90 to 90 deg, from the "
                "meridian plane of the viewing direction",
            )
            self.pol_channel = self._combo([(n, n.capitalize()) for n in CHANNEL_NAMES], "The channel the map is of")
            self.pol_channel.setCurrentIndex(CHANNEL_NAMES.index(Settings.pol_channel))
            self.dolp_max = self._spin(0, 100, 0.0, 5, 1, " %", "The DoLP map's full scale; 0: the largest value in the image")
            self.pol_plot = self._combo(
                [
                    ("spectrum", "Reflectance (or radiance)"),
                    ("dolp", "DoLP (%)"),
                    ("aolp", "AoLP (deg)"),
                ],
                "What the plot of group 5 shows against wavelength, for the clicked pixel",
            )
            form.addRow(self.pol_note)
            form.addRow("Show", self.pol_map)
            form.addRow("Of the channel", self.pol_channel)
            form.addRow("DoLP full scale", self.dolp_max)
            form.addRow("Plot (group 5)", self.pol_plot)
            self.pol_group = group
            return group

        def _plot_toggled(self, shown):
            self.plot_box.setVisible(shown)
            self._changed()

        def _pixel_clicked(self, x, y):
            if not self.show_plot.isChecked():
                return
            self._building = True
            self.pixel_x.setValue(x)
            self.pixel_y.setValue(y)
            self._building = False
            self._changed()

        def update_plot(self, s: Settings):
            """Redraw the spectrum plot; a problem is said in the message, the plot stays."""
            if not self.show_plot.isChecked() or self.loaded is None:
                self.view.set_marker(None)
                return
            pixel = (self.pixel_x.value(), self.pixel_y.value())
            self.view.set_marker(pixel)  # outline the pixel on the image
            try:
                data = spectrum_plot_data(self.loaded, s, pixel, self._cache)
            except Exception as exc:
                self.say(f"Spectrum plot: {exc}")
                return
            draw_spectrum(self.figure, data)
            self.canvas.draw_idle()

        # ---- reading the controls
        def settings(self) -> Settings:
            return Settings(
                quantity=self.quantity.currentData(),
                spectral=self.spectral.currentData(),
                centres_nm=tuple(b.value() for b in self.centre),
                fwhm_nm=tuple(b.value() for b in self.fwhm),
                response_csv=self.csv_path,
                sza_deg=self.sza.value(),
                responsivity=self.responsivity.value(),
                exposure_s=self.exposure.value(),
                white_balance=self.white_balance.currentData(),
                gains=tuple(b.value() for b in self.gains),
                normalisation=self.normalisation.currentData(),
                percentile=self.percentile.value(),
                gain=self.gain.value(),
                saturation=self.saturation.value(),
                highlights=self.highlights.currentData(),
                tone=self.tone.currentData(),
                gamma=self.gamma.value(),
                view=self.show_channel.currentData(),
                map=self.pol_map.currentData(),
                pol_channel=self.pol_channel.currentData(),
                dolp_max_pct=self.dolp_max.value(),
                plot=self.pol_plot.currentData(),
                normalise_over=self.batch_settings["normalise_over"],
                save=dict(self.batch_settings["save"]),
            )

        def apply_settings(self, s: Settings):
            """Set the controls from `s` (e.g. a processing.json) and refresh the image."""
            def choose(box, value):
                index = box.findData(value)
                if index >= 0:
                    box.setCurrentIndex(index)

            self._building = True
            try:
                choose(self.quantity, s.quantity)
                choose(self.spectral, s.spectral)
                for boxes, values in ((self.centre, s.centres_nm), (self.fwhm, s.fwhm_nm), (self.gains, s.gains)):
                    for box, value in zip(boxes, values):
                        box.setValue(value)
                self.csv_path = s.response_csv
                self.csv_label.setText(Path(s.response_csv).name if s.response_csv else "(none)")
                if self.loaded is None or self.loaded.sza_deg is None:  # an opened result keeps its own sun
                    self.sza.setValue(s.sza_deg)
                self.responsivity.setValue(s.responsivity)
                self.exposure.setValue(s.exposure_s)
                choose(self.white_balance, s.white_balance)
                choose(self.normalisation, s.normalisation)
                self.percentile.setValue(s.percentile)
                self.gain.setValue(s.gain)
                self.saturation.setValue(s.saturation)
                choose(self.highlights, s.highlights)
                choose(self.tone, s.tone)
                self.gamma.setValue(s.gamma)
                choose(self.show_channel, s.view)
                choose(self.pol_map, s.map)
                choose(self.pol_channel, s.pol_channel)
                self.dolp_max.setValue(s.dolp_max_pct)
                choose(self.pol_plot, s.plot)
                self.batch_settings = {"normalise_over": s.normalise_over, "save": dict(s.save)}
            finally:
                self._building = False
            self._sync_enabled()
            self.refresh()

        def _sync_enabled(self):
            spectral = self.spectral.currentData()
            for box in (*self.centre, *self.fwhm):
                box.setEnabled(spectral == "gaussian")
            self.csv_button.setEnabled(spectral == "csv")
            self.percentile.setEnabled(self.normalisation.currentData() == "percentile")
            self.gamma.setEnabled(self.tone.currentData() == "gamma")
            self.sza.setEnabled(self.quantity.currentData() != "reflectance")
            for box in (self.responsivity, self.exposure):
                box.setEnabled(self.quantity.currentData() == "dn")
            self.white_balance.model().item(1).setEnabled(self.quantity.currentData() != "reflectance")
            has_polarization = self.loaded is not None and self.loaded.has_polarization
            for box in (self.pol_map, self.pol_channel, self.pol_plot):
                box.setEnabled(has_polarization)
            self.dolp_max.setEnabled(has_polarization and self.pol_map.currentData() == "dolp")
            self.pol_channel.setEnabled(has_polarization and self.pol_map.currentData() != "image")

        def _changed(self, *_):
            if self._building:
                return
            sender = self.sender()
            if sender is self.quantity:  # radiances are far above 1: normalise them, reflectances not
                self._building = True
                not_reflectance = self.quantity.currentData() != "reflectance"
                self.normalisation.setCurrentIndex(self.normalisation.findData("percentile" if not_reflectance else "none"))
                if not not_reflectance and self.white_balance.currentData() == "sun":
                    self.white_balance.setCurrentIndex(0)
                if self.quantity.currentData() == "dn" and self.loaded is not None and self.loaded.has_spectral:
                    self.spectral.setCurrentIndex(self.spectral.findData("cloudct"))  # DN is that camera's signal
                self._building = False
            self._sync_enabled()
            self.refresh()

        # ---- loading and saving
        def choose_csv(self):
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Camera response", "", "CSV (*.csv *.txt);;All files (*)")
            if path:
                self.csv_path = path
                self.csv_label.setText(Path(path).name)
                self.refresh()

        def open_dialog(self):
            start = str(self.loaded.path.parent) if self.loaded else ""
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Raw result", start, "NumPy arrays (*.npy)")
            if path:
                self.open_file(path)

        def open_file(self, path):
            try:
                loaded = load(path)
            except Exception as exc:  # a bad file should not close the window
                self.say(f"Could not open {path}: {exc}")
                return
            self.loaded = loaded
            self._cache_key = None
            parts = [f"{loaded.path.name.replace('_', '_' + chr(0x200b))}: {loaded.reflectance.shape[1]} x {loaded.reflectance.shape[0]} pixels, "
                     f"{loaded.reflectance.shape[2]} channel(s)."]
            parts.append("Sun zenith " + (f"{loaded.sza_deg:g} deg." if loaded.sza_deg is not None else "unknown."))
            if loaded.description is not None:
                d = loaded.description
                parts.append(
                    f"From the _radiance.json: band set {d.get('band_set', '?')}, sun azimuth {d.get('saa_deg', '?')} deg, "
                    f"time {d.get('time_utc', '?')}."
                )
            else:
                parts.append(
                    "WARNING: no _radiance.json beside the file, so the sun zenith (from the file name, rounded) "
                    "and the solar irradiance (a built-in table) are guesses; check them before trusting a radiance."
                )
            parts.append(
                "Solar irradiance per channel: " + ", ".join(f"{e:.0f}" for e in loaded.irradiance)
                + f" mW m-2 nm-1 ({loaded.irradiance_source})."
                if loaded.irradiance is not None
                else "No solar irradiance for the saved channels (no _radiance.json); the per-wavelength data may give it."
            )
            parts.append(
                f"Per-wavelength data: {len(loaded.wavelength_nm)} wavelengths, "
                f"{loaded.wavelength_nm.min():.0f}-{loaded.wavelength_nm.max():.0f} nm."
                if loaded.has_spectral
                else "No per-wavelength data (only the saved channels can be used)."
            )
            parts.append(
                "Polarization: Stokes I, Q, U, V of the channels"
                + (" and at every wavelength." if loaded.stokes_spectral is not None else ".")
                if loaded.has_polarization
                else "No polarization data (no _stokes.npy beside the file)."
            )
            self.info.setText("\n".join(parts))
            self.pol_note.setText(
                "Needs <name>_stokes.npy (written by the current renders)." if not loaded.has_polarization
                else "The map replaces the image above; DoLP and AoLP do not depend on the quantity or the gains."
            )
            self._building = True
            if not loaded.has_polarization:  # nothing to show: back to the image and the spectrum
                self.pol_map.setCurrentIndex(0)
                self.pol_plot.setCurrentIndex(0)
            if loaded.sza_deg is not None:
                self.sza.setValue(loaded.sza_deg)
            if not loaded.has_spectral:  # the wavelength options need <name>_spectral.npz
                self.spectral.setCurrentIndex(0)
            height, width = loaded.reflectance.shape[:2]
            self.pixel_x.setRange(0, width - 1)
            self.pixel_y.setRange(0, height - 1)
            self.pixel_x.setValue(width // 2)
            self.pixel_y.setValue(height // 2)
            self._sync_enabled()
            self._building = False
            self.setWindowTitle(f"Process a raw SMART-G result - {loaded.path.name}")
            self.refresh()

        def refresh(self):
            if self.loaded is None:
                return
            s = self.settings()
            try:
                key = (s.quantity, s.spectral, s.centres_nm, s.fwhm_nm, s.response_csv, s.sza_deg, s.responsivity, s.exposure_s)
                if key != self._cache_key:
                    self._cache, self._cache_key = base_channels(self.loaded, s), key
                self.result = process(self.loaded, s, self._cache)
            except Exception as exc:  # keep the last image and say what is wrong
                self._cache_key = None
                self.say(str(exc))
                return
            if s.map != "image":
                try:
                    self.result.image, self.result.text, self.result.legend = polarization_image(self.loaded, s)
                except Exception as exc:  # no polarization data, or rebuilt channels it cannot make
                    self.say(str(exc))
                    return
            self.say("")
            self.view.show_array(self.result.image)
            self.draw_legend(self.result.legend)
            self.stats.setPlainText(self.result.text)
            self.update_plot(s)

        def draw_legend(self, legend: Legend | None):
            """The colour bar under the image: what value each colour or brightness stands for."""
            fig = self.legend_figure
            fig.clear()
            if legend is not None:
                ax = fig.add_axes((0.04, 0.58, 0.92, 0.32))
                ax.imshow(legend.ramp[None, :, :], aspect="auto", extent=(legend.low, legend.high, 0, 1), interpolation="nearest")
                ax.set_yticks([])
                ax.tick_params(axis="x", labelsize=8)
                ax.set_xlabel(legend.label, fontsize=8)
            self.legend_canvas.draw_idle()

        def say(self, text: str, ok: bool = False):
            self.message.setStyleSheet("color: #1b5e20;" if ok else "color: #b00020;")
            self.message.setText(text)

        def _stem(self):
            return self.loaded.path.stem if self.loaded else "result"

        def save_image(self):
            if self.result is None:
                return
            path, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, "Save the image", str(self.loaded.path.with_name(f"{self._stem()}_processed.png")), "PNG (*.png)"
            )
            if path:
                Image.fromarray(self.result.image, mode="RGB").save(path)
                Path(path).with_suffix(".json").write_text(self._settings_json())
                self.say(f"Saved {Path(path).name} and its settings (.json).", ok=True)

        def save_linear(self):
            if self.result is None:
                return
            path, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, "Save the linear data", str(self.loaded.path.with_name(f"{self._stem()}_processed.npy")), "NumPy (*.npy)"
            )
            if path:
                np.save(path, self.result.linear)  # blue, green, red, like the input
                Path(path).with_suffix(".json").write_text(self._settings_json())
                text = f"Saved {Path(path).name} (blue, green, red) and its settings (.json)."
                if self.loaded.has_polarization:
                    try:
                        pol_path = Path(path).with_name(f"{Path(path).stem}_polarization.npy")
                        np.save(pol_path, polarization_array(self.loaded, self.settings()))
                        text += f" And {pol_path.name}: DoLP (0-1) and AoLP (deg), shape (2, height, width, 3)."
                    except Exception as exc:
                        text += f" The polarization was not saved: {exc}"
                self.say(text, ok=True)

        def _settings_json(self) -> str:
            return self.settings().to_json(self.loaded.path if self.loaded else None)

        def save_settings(self):
            """Save the settings as a processing.json, for `swac process`, the playground, or Load settings."""
            start = self.loaded.path.with_name("processing.json") if self.loaded else Path.cwd() / "processing.json"
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save the processing settings", str(start), "JSON (*.json)")
            if path:
                Path(path).write_text(self._settings_json(), encoding="utf-8")
                self.say(f"Saved the settings to {Path(path).name}.", ok=True)

        def load_settings(self):
            start = str(self.loaded.path.parent) if self.loaded else ""
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load processing settings", start, "JSON (*.json)")
            if not path:
                return
            try:
                settings = Settings.load_file(path)
            except (OSError, ValueError) as exc:
                self.say(f"Could not load {Path(path).name}: {exc}")
                return
            self.apply_settings(settings)
            self.say(f"Loaded the settings of {Path(path).name}.", ok=True)

        def process_many(self):
            dialog = BatchDialog(self)
            dialog.exec()

    class BatchThread(QtCore.QThread):
        """Runs batch.process_many() off the window's thread, reporting through signals."""

        progress = QtCore.pyqtSignal(int, int, str)
        line = QtCore.pyqtSignal(str)
        finished_report = QtCore.pyqtSignal(object)

        def __init__(self, items, settings, output, overwrite):
            super().__init__()
            self.items, self.settings, self.output, self.overwrite = items, settings, output, overwrite
            self.stop_requested = False

        def run(self):
            try:
                report = batch.process_many(
                    self.items, self.settings, self.output, on_progress=self.progress.emit,
                    should_stop=lambda: self.stop_requested, log=self.line.emit, overwrite=self.overwrite,
                )
            except Exception as exc:  # e.g. the output folder cannot be written
                report = exc
            self.finished_report.emit(report)

    class BatchDialog(QtWidgets.QDialog):
        """Process many raw results: a run folder or chosen files, the settings, and the output folder."""

        def __init__(self, window):
            super().__init__(window)
            self.window = window
            self.setWindowTitle("Process many raw results")
            self.items = []
            self.chosen_files = []
            self.file_settings = None
            self.thread = None
            layout = QtWidgets.QVBoxLayout(self)

            source = QtWidgets.QGroupBox("Raw results")
            form = QtWidgets.QFormLayout(source)
            self.kind = QtWidgets.QComboBox()
            self.kind.addItem("A run folder (searched with its subfolders)", "folder")
            self.kind.addItem("Chosen raw results", "files")
            self.kind.currentIndexChanged.connect(self._kind_changed)
            form.addRow("Take", self.kind)
            start = window.loaded.path.parent if window.loaded else Path.cwd()
            self.folder = QtWidgets.QLineEdit(str(start))
            self.folder.editingFinished.connect(self.find)
            self.folder_button = QtWidgets.QPushButton("Browse...")
            self.folder_button.clicked.connect(self.choose_folder)
            row = QtWidgets.QHBoxLayout()
            row.addWidget(self.folder, 1)
            row.addWidget(self.folder_button)
            form.addRow("Folder", row)
            self.files_button = QtWidgets.QPushButton("Choose raw results...")
            self.files_button.clicked.connect(self.choose_files)
            form.addRow("Files", self.files_button)
            self.found_label = QtWidgets.QLabel("")
            self.found = QtWidgets.QListWidget()
            self.found.setMaximumHeight(110)
            form.addRow(self.found_label, self.found)
            layout.addWidget(source)

            how = QtWidgets.QGroupBox("Processing")
            form = QtWidgets.QFormLayout(how)
            self.use = QtWidgets.QComboBox()
            self.use.addItem("The settings of this window", "window")
            self.use.addItem("A settings file (processing.json)...", "file")
            self.use.currentIndexChanged.connect(self._use_changed)
            form.addRow("Settings", self.use)
            self.normalise_over = QtWidgets.QComboBox()
            self.normalise_over.addItem("The same for all images", "run")
            self.normalise_over.addItem("Each image on its own", "image")
            self.normalise_over.setToolTip("Used when the settings normalise (the percentile becomes 1)")
            form.addRow("Normalise over", self.normalise_over)
            form.addRow(QtWidgets.QLabel("Sun zenith: each raw result's own (from its _radiance.json)"))
            layout.addWidget(how)

            out = QtWidgets.QGroupBox("Output")
            form = QtWidgets.QFormLayout(out)
            self.output = QtWidgets.QLineEdit(str(Path.cwd() / "processed" / start.name))
            button = QtWidgets.QPushButton("Browse...")
            button.clicked.connect(self.choose_output)
            row = QtWidgets.QHBoxLayout()
            row.addWidget(self.output, 1)
            row.addWidget(button)
            form.addRow("Folder", row)
            self.save_boxes = {}
            row = QtWidgets.QHBoxLayout()
            for key, text in (("png", "Image (PNG)"), ("linear", "Linear data (.npy)"), ("dolp", "DoLP map"), ("aolp", "AoLP map")):
                box = QtWidgets.QCheckBox(text)
                self.save_boxes[key] = box
                row.addWidget(box)
            form.addRow("Save", row)
            form.addRow(QtWidgets.QLabel("The run folder's subfolders are kept; processing.json is written beside the images."))
            layout.addWidget(out)

            self.progress = QtWidgets.QProgressBar()
            self.progress.setFormat("%v / %m")
            self.status = QtWidgets.QLabel("")
            self.status.setWordWrap(True)
            layout.addWidget(self.progress)
            layout.addWidget(self.status)
            buttons = QtWidgets.QHBoxLayout()
            buttons.addStretch(1)
            self.start_button = QtWidgets.QPushButton("Process")
            self.start_button.clicked.connect(self.start)
            self.stop_button = QtWidgets.QPushButton("Stop")
            self.stop_button.setEnabled(False)
            self.stop_button.clicked.connect(self.stop)
            close = QtWidgets.QPushButton("Close")
            close.clicked.connect(self.close)
            for b in (self.start_button, self.stop_button, close):
                buttons.addWidget(b)
            layout.addLayout(buttons)
            self._show_batch_settings(window.settings())
            self.resize(680, 560)
            self._kind_changed()

        # ---- choosing
        def _show_batch_settings(self, s: Settings):
            self.normalise_over.setCurrentIndex(self.normalise_over.findData(s.normalise_over))
            for key, box in self.save_boxes.items():
                box.setChecked(bool(s.save.get(key)))

        def _kind_changed(self, *_):
            folder = self.kind.currentData() == "folder"
            for widget in (self.folder, self.folder_button):
                widget.setEnabled(folder)
            self.files_button.setEnabled(not folder)
            self.find()

        def _use_changed(self, *_):
            if self.use.currentData() != "file":
                self.file_settings = None
                self._show_batch_settings(self.window.settings())
                return
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Processing settings", "", "JSON (*.json)")
            try:
                self.file_settings = Settings.load_file(path) if path else None
            except (OSError, ValueError) as exc:
                self.status.setText(f"Could not load {Path(path).name}: {exc}")
                self.file_settings = None
            if self.file_settings is None:
                self.use.setCurrentIndex(0)
                return
            self.use.setItemText(1, f"A settings file: {Path(path).name}")
            self._show_batch_settings(self.file_settings)

        def choose_folder(self):
            path = QtWidgets.QFileDialog.getExistingDirectory(self, "Run folder", self.folder.text())
            if path:
                self.folder.setText(path)
                self.output.setText(str(Path.cwd() / "processed" / Path(path).name))
                self.find()

        def choose_files(self):
            paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Raw results", self.folder.text(), "NumPy arrays (*.npy)")
            if paths:
                self.chosen_files = paths
                self.find()

        def choose_output(self):
            path = QtWidgets.QFileDialog.getExistingDirectory(self, "Output folder", self.output.text())
            if path:
                self.output.setText(path)

        def find(self):
            try:
                inputs = [self.folder.text()] if self.kind.currentData() == "folder" else self.chosen_files
                self.items = batch.find_raw_results(inputs) if inputs else []
            except (OSError, ValueError) as exc:
                self.items = []
                self.status.setText(str(exc))
            self.found.clear()
            for path, root in self.items[:200]:
                self.found.addItem(str(path.relative_to(root)))
            if len(self.items) > 200:
                self.found.addItem(f"... {len(self.items) - 200} more")
            self.found_label.setText(f"Found: {len(self.items)} raw result(s)")

        # ---- running
        def chosen_settings(self) -> Settings:
            base = self.file_settings if self.file_settings is not None else self.window.settings()
            return replace(base, normalise_over=self.normalise_over.currentData(),
                           save={k: b.isChecked() for k, b in self.save_boxes.items()})

        def start(self):
            if not self.items:
                self.status.setText("No raw results to process.")
                return
            settings = self.chosen_settings()
            output = Path(self.output.text()).expanduser()
            overwrite = False
            if batch.settings_conflict(output, settings):
                answer = QtWidgets.QMessageBox.question(
                    self, "Other settings",
                    f"{output} was processed with other settings. Process into it again with these settings "
                    "(the results there are replaced)?",
                )
                if answer != QtWidgets.QMessageBox.StandardButton.Yes:
                    return
                overwrite = True
            self.progress.setRange(0, len(self.items))
            self.progress.setValue(0)
            self.thread = BatchThread(self.items, settings, output, overwrite)
            self.thread.progress.connect(lambda i, n, name: (self.progress.setValue(i - 1), self.status.setText(name)))
            self.thread.finished_report.connect(self.finished)
            self.start_button.setEnabled(False)
            self.stop_button.setEnabled(True)
            self.thread.start()

        def stop(self):
            if self.thread is not None:
                self.thread.stop_requested = True
                self.status.setText("Stopping after the current result...")

        def finished(self, report):
            self.start_button.setEnabled(True)
            self.stop_button.setEnabled(False)
            if isinstance(report, Exception):
                self.status.setText(f"Could not process: {report}")
                return
            self.progress.setValue(len(report.done) + len(report.failed))
            text = f"Processed {len(report.done)}, failed {len(report.failed)}: see process_log.txt in {self.output.text()}."
            if report.failed:
                text += " Failed: " + ", ".join(p.name for p, _ in report.failed[:5]) + (" ..." if len(report.failed) > 5 else "")
            if report.notes:
                text += f" {len(report.notes)} note(s) in the log (e.g. results without polarization)."
            self.status.setText(text)

        def closeEvent(self, event):
            if self.thread is not None and self.thread.isRunning():
                self.thread.stop_requested = True
                self.thread.wait()
            super().closeEvent(event)

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    window = Window()
    window.show()
    if initial:
        window.open_file(initial)
    return app.exec() if run else (app, window)  # run=False: for tests, which drive the window themselves


if __name__ == "__main__":
    sys.exit(run_window(sys.argv[1] if len(sys.argv) > 1 else None))

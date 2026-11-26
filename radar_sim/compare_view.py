"""'Real vs simulated' tab: compare a real recording with the simulator, interactively.

Like photo comparisons between phone cameras, the same scene is shown three ways:

* Side by side: real (left) and simulated (right), zoom and pan are linked.
* Swipe:        one picture; drag the divider to wipe between real and simulated.
* Difference:   simulated minus real (dB): red = the simulation is too strong there,
                blue = too weak.

Both spectrograms come from identical processing (radar_sim.validation.compare_recording),
each scaled to its own peak, so only the shape is compared.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt6 import QtCore, QtWidgets

from .validation import FITTED_LIMB_RCS_SCALE_5P8GHZ, compare_recording

METRIC_ROWS = [("torso_speed_mps", "Body speed", "m/s"),
               ("envelope_speed_mps", "Fastest limbs", "m/s"),
               ("step_rate_hz", "Step rate", "Hz"),
               ("spread_mps", "Doppler spread (90 %)", "m/s")]
MODES = ["Side by side", "Swipe", "Difference"]
DIFFERENCE_SCALE_DB = 20.0


def describe_result(result) -> str:
    """What is in the recording, in plain words (HTML)."""
    d = result.description or {}
    who = ""
    if "subject" in d:
        who = f"person {d['subject']}"
        if "age" in d:
            who += f" ({d['gender']}, {d['age']} years, {d['height_cm']} cm)"
        who += f", {d['activity']}, repetition {d['repetition']}"
        if "place" in d:
            who += f"; {d['place']}"
        who += ". "
    motion = ""
    if "turns" in d:
        motion = (f"Starts walking {d['starts']}, between {d['nearest_m']:.1f} and "
                  f"{d['farthest_m']:.1f} m, turns around {d['turns']} times, mean "
                  f"{d['mean_speed_mps']:.2f} m/s (peak {d['peak_speed_mps']:.2f}), moving "
                  f"{100 * d['moving_fraction']:.0f} % of the time. ")
    radar = result.radar
    return (f"<b>{result.name}</b> ({result.duration_s:.0f} s): {who}{motion}"
            f"<br>The simulated person <b>replays this measured motion second by second</b> "
            f"(dashed green line) on the same radar ({radar.carrier_freq_hz / 1e9:.1f} GHz, "
            f"{radar.bandwidth_hz / 1e6:.0f} MHz, {radar.chirp_duration_s * 1e3:.1f} ms chirps), "
            f"so differences at the same second come from the body model and the sensor, not "
            f"from the walking pattern. Body-line difference: "
            f"{result.body_line_error_mps:.2f} m/s rms.")


class _ComparisonWorker(QtCore.QThread):
    """Runs the comparison (load, simulate, process) away from the GUI thread."""
    succeeded = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, path, limb_rcs_scale, parent=None):
        super().__init__(parent)
        self.path = path
        self.limb_rcs_scale = limb_rcs_scale

    def run(self):
        try:
            self.succeeded.emit(compare_recording(self.path,
                                                  limb_rcs_scale=self.limb_rcs_scale))
        except Exception as error:                      # report, never crash the GUI
            self.failed.emit(f"Could not compare {Path(self.path).name}: {error}")


def _image_plot(title):
    plot = pg.PlotItem(title=title)
    plot.setLabel("bottom", "time", "s")
    plot.setLabel("left", "radial speed", "m/s")
    image = pg.ImageItem()
    plot.addItem(image)
    return plot, image


class RecordingCompareView(QtWidgets.QWidget):
    def __init__(self, color_map_name="inferno", parent=None):
        super().__init__(parent)
        self.result = None
        self._worker = None
        self._path = None
        self.color_map = pg.colormap.get(color_map_name)
        self._build()

    # ------------------------------------------------------------------- build
    def _build(self):
        layout = QtWidgets.QVBoxLayout(self)
        bar = QtWidgets.QHBoxLayout()
        self.open_button = QtWidgets.QPushButton("Open recording…")
        self.open_button.clicked.connect(self._choose_file)
        bar.addWidget(self.open_button)
        self.mode_buttons = QtWidgets.QButtonGroup(self)
        for index, mode in enumerate(MODES):
            button = QtWidgets.QPushButton(mode)
            button.setCheckable(True)
            button.setChecked(index == 0)
            self.mode_buttons.addButton(button, index)
            bar.addWidget(button)
        self.mode_buttons.idClicked.connect(lambda _: self._show())
        bar.addWidget(QtWidgets.QLabel("Dynamic range"))
        self.range_spin = QtWidgets.QDoubleSpinBox()
        self.range_spin.setRange(10.0, 90.0)
        self.range_spin.setSingleStep(5.0)
        self.range_spin.setValue(40.0)
        self.range_spin.setSuffix(" dB")
        self.range_spin.valueChanged.connect(lambda _: self._show())
        bar.addWidget(self.range_spin)
        bar.addWidget(QtWidgets.QLabel("Simulated limb echo"))
        self.limb_spin = QtWidgets.QDoubleSpinBox()
        self.limb_spin.setRange(0.0, 2.0)
        self.limb_spin.setDecimals(2)
        self.limb_spin.setSingleStep(0.01)
        self.limb_spin.setValue(FITTED_LIMB_RCS_SCALE_5P8GHZ)
        self.limb_spin.setSuffix(" ×")
        self.limb_spin.setToolTip(
            "How strongly arms and legs echo compared with the default model. 0.03 fits the "
            "Glasgow 5.8 GHz recordings best; 1.0 is the default.")
        self.limb_spin.editingFinished.connect(self._reload)
        bar.addWidget(self.limb_spin)
        self.track_checkbox = QtWidgets.QCheckBox("Show measured body track")
        self.track_checkbox.setChecked(True)
        self.track_checkbox.setToolTip(
            "The real person's body speed, measured from the recording. The simulated "
            "person replays exactly this motion, so the same second can be compared.")
        self.track_checkbox.toggled.connect(lambda _: self._draw_track())
        bar.addWidget(self.track_checkbox)
        bar.addStretch(1)
        layout.addLayout(bar)
        self.status = QtWidgets.QLabel(
            "<i>Open a real recording (Ancortek .dat, e.g. the University of Glasgow walking "
            "files in data/glasgow/walking). The simulator measures the walk, simulates the "
            "same walk on the same radar, and processes both identically.</i>")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        self.graphics = pg.GraphicsLayoutWidget()
        self.real_plot, self.real_image = _image_plot("Real recording")
        self.sim_plot, self.sim_image = _image_plot("Simulated")
        self.sim_plot.setXLink(self.real_plot)               # zoom / pan together
        self.sim_plot.setYLink(self.real_plot)
        self.swipe_plot, self.swipe_image = _image_plot(
            "Swipe: real ◀ drag the line ▶ simulated")
        self.swipe_line = pg.InfiniteLine(angle=90, movable=True,
                                          pen=pg.mkPen("w", width=2))
        self.swipe_line.sigPositionChanged.connect(self._update_swipe)
        self.swipe_plot.addItem(self.swipe_line)
        self.difference_plot, self.difference_image = _image_plot(
            "Difference: simulated − real (red = sim too strong, blue = too weak)")
        layout.addWidget(self.graphics, 3)

        bottom = QtWidgets.QHBoxLayout()
        self.metrics_table = QtWidgets.QTableWidget(len(METRIC_ROWS) + 1, 3)
        self.metrics_table.setHorizontalHeaderLabels(["Real", "Simulated", "Difference"])
        self.metrics_table.setVerticalHeaderLabels(
            [f"{label} [{unit}]" for _, label, unit in METRIC_ROWS] + ["Profile shape match"])
        self.metrics_table.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeMode.Stretch)
        bottom.addWidget(self.metrics_table, 1)
        self.profile_plot = pg.PlotWidget(title="Average Doppler profile around the body")
        self.profile_plot.setLabel("bottom", "speed relative to the body", "m/s")
        self.profile_plot.setLabel("left", "power", "dB")
        self.profile_plot.addLegend()
        bottom.addWidget(self.profile_plot, 1)
        layout.addLayout(bottom, 2)
        self._show()

    # ------------------------------------------------------------------- data
    def _choose_file(self):
        start = Path("data/glasgow/walking")
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open a radar recording", str(start if start.exists() else Path.cwd()),
            "Ancortek recordings (*.dat);;All files (*)")
        if path:
            self.load(path)

    def _reload(self):
        if self.result is not None and self._path is not None:
            self.load(self._path)

    def load(self, path):
        """Start comparing a recording in the background."""
        if self._worker is not None and self._worker.isRunning():
            return
        self._path = path
        self.status.setText(f"Analysing <b>{Path(path).name}</b>: measuring the walk, "
                            "simulating it and processing both… (a few seconds)")
        self.open_button.setEnabled(False)
        self._worker = _ComparisonWorker(path, float(self.limb_spin.value()), self)
        self._worker.succeeded.connect(self.set_result)
        self._worker.failed.connect(self._on_failed)
        self._worker.finished.connect(lambda: self.open_button.setEnabled(True))
        self._worker.start()

    def _on_failed(self, message):
        self.status.setText(f"<span style='color:#ff6060'>{message}</span>")

    def set_result(self, result):
        self.result = result
        self.status.setText(describe_result(result))
        self._fill_metrics()
        self._fill_profiles()
        span = 1.5 * max(result.real["envelope_speed_mps"],
                         result.simulated["envelope_speed_mps"], 1.0)
        for plot in (self.real_plot, self.swipe_plot, self.difference_plot):
            plot.setXRange(result.times_s[0], result.times_s[-1], padding=0)
            plot.setYRange(-span, span, padding=0)
        self.swipe_line.setValue(0.5 * (result.times_s[0] + result.times_s[-1]))
        self._draw_track()
        self._show()

    def _draw_track(self):
        """The measured body speed (the motion both pictures share), as a thin line."""
        for item in getattr(self, "_track_items", []):
            item.getViewBox() and item.getViewBox().removeItem(item)
        self._track_items = []
        result = self.result
        if result is None or result.track_times_s is None or not self.track_checkbox.isChecked():
            return
        speed = np.gradient(result.track_ranges_m, result.track_times_s)
        for plot in (self.real_plot, self.sim_plot, self.swipe_plot):
            line = pg.PlotDataItem(result.track_times_s, speed,
                                   pen=pg.mkPen((80, 255, 120), width=1,
                                                style=QtCore.Qt.PenStyle.DashLine))
            plot.addItem(line)
            self._track_items.append(line)

    # ------------------------------------------------------------------ views
    def _normalised(self, spectrogram_db):
        """dB relative to the peak, clipped to the dynamic range: (Doppler, time) for display."""
        floor = -float(self.range_spin.value())
        return np.clip(spectrogram_db - spectrogram_db.max(), floor, 0.0).T

    def _place(self, image_item, image, levels, color_map):
        result = self.result
        velocities, times = result.velocities_mps, result.times_s
        step_v = velocities[1] - velocities[0]
        step_t = times[1] - times[0] if times.size > 1 else 1.0
        image_item.setImage(image, levels=levels)
        image_item.setColorMap(color_map)
        image_item.setRect(QtCore.QRectF(times[0] - step_t / 2, velocities[0] - step_v / 2,
                                         step_t * times.size, step_v * velocities.size))

    def _show(self):
        mode = self.mode_buttons.checkedId()
        self.graphics.clear()
        if mode == 0:
            self.graphics.addItem(self.real_plot, 0, 0)
            self.graphics.addItem(self.sim_plot, 0, 1)
        elif mode == 1:
            self.graphics.addItem(self.swipe_plot, 0, 0)
        else:
            self.graphics.addItem(self.difference_plot, 0, 0)
        if self.result is None:
            return
        levels = (-float(self.range_spin.value()), 0.0)
        real, simulated = (self._normalised(self.result.real_db),
                           self._normalised(self.result.simulated_db))
        if mode == 0:
            self._place(self.real_image, real, levels, self.color_map)
            self._place(self.sim_image, simulated, levels, self.color_map)
        elif mode == 1:
            self._update_swipe()
        else:
            self._place(self.difference_image, simulated - real,
                        (-DIFFERENCE_SCALE_DB, DIFFERENCE_SCALE_DB), pg.colormap.get("CET-D1"))

    def _update_swipe(self):
        if self.result is None or self.mode_buttons.checkedId() != 1:
            return
        real = self._normalised(self.result.real_db)
        simulated = self._normalised(self.result.simulated_db)
        right_of_line = self.result.times_s > self.swipe_line.value()
        composite = np.where(right_of_line[None, :], simulated, real)
        self._place(self.swipe_image, composite, (-float(self.range_spin.value()), 0.0),
                    self.color_map)

    def _fill_metrics(self):
        result = self.result
        for row, (key, _, _) in enumerate(METRIC_ROWS):
            real, simulated = result.real[key], result.simulated[key]
            difference = 100 * (simulated - real) / max(abs(real), 1e-9)
            for column, text in enumerate([f"{real:.2f}", f"{simulated:.2f}",
                                           f"{difference:+.0f} %"]):
                self.metrics_table.setItem(row, column, QtWidgets.QTableWidgetItem(text))
        last = len(METRIC_ROWS)
        self.metrics_table.setItem(last, 0, QtWidgets.QTableWidgetItem(
            f"correlation {result.profile_correlation:.2f}"))
        self.metrics_table.setItem(last, 1, QtWidgets.QTableWidgetItem("(1 = same shape)"))
        self.metrics_table.setItem(last, 2, QtWidgets.QTableWidgetItem(""))

    def _fill_profiles(self):
        self.profile_plot.clear()
        legend = self.profile_plot.getPlotItem().legend
        if legend is not None:
            legend.clear()
        for metrics, name, color in ((self.result.real, "Real", (255, 196, 0)),
                                     (self.result.simulated, "Simulated", (0, 200, 255))):
            self.profile_plot.plot(metrics["profile_axis"],
                                   10 * np.log10(metrics["profile"] + 1e-6),
                                   pen=pg.mkPen(color, width=2), name=name)

    def set_color_map(self, name):
        self.color_map = pg.colormap.get(name)
        self._show()

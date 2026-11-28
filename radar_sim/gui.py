"""Interactive Qt GUI for the FMCW radar simulator (PyQt6 + pyqtgraph)."""
from __future__ import annotations

import dataclasses
import sys
import time
from collections import deque

import numpy as np
import pyqtgraph as pg
from PyQt6 import QtCore, QtGui, QtWidgets

from . import wav2vec2_analysis
from .config import RadarParams
from .environment import GROUND_TYPES, POLARISATIONS
from .datasheet import (DETECTION_PD, EXAMPLE_SPECS, FALSE_ALARM_RATE, GOOD, MARGINAL, NA,
                        POOR, RadarSpec, detection_range_m, evaluate, params_to_spec, spec_to_params)
from .compare_view import RecordingCompareView
from .simulator import RadarSimulator
from .targets import (KIND_LABELS, KINDS, LIBRARY, MOTION_LABELS, MOTIONS, RCS_MODEL_LABELS, RCS_MODELS,
                      SCENARIOS, TARGET_COLORS, Target, default_scenario, make_preset,
                      make_scenario)

pg.setConfigOptions(imageAxisOrder="row-major", antialias=True,
                    background="#0f1317", foreground="#c9d1d9")

Qt = QtCore.Qt
COLOR_MAP_NAMES = ["inferno", "viridis", "turbo", "plasma", "magma", "CET-L16", "CET-R4"]
EMPTY_PIXEL_DB = -5.0          # value shown before any data arrives (just below the noise floor)

# Engineering tab (FMCW internals):
# (RadarParams attribute, label, unit, display-unit-to-SI factor, min, max, step, decimals)
ENGINEERING_FIELDS = [
    ("carrier_freq_hz", "Carrier frequency", "GHz", 1e9, 1.0, 300.0, 1.0, 2),
    ("bandwidth_hz", "Chirp bandwidth", "MHz", 1e6, 1.0, 5000.0, 10.0, 1),
    ("chirp_duration_s", "Chirp duration (PRI)", "µs", 1e-6, 2.0, 5000.0, 1.0, 1),
    ("frame_period_s", "Frame period", "ms", 1e-3, 10.0, 2000.0, 5.0, 0),
    ("tx_power_dbm", "Tx power", "dBm", 1.0, -60.0, 70.0, 1.0, 1),
    ("antenna_gain_dbi", "Antenna gain", "dBi", 1.0, 0.0, 50.0, 1.0, 1),
    ("noise_figure_db", "Noise figure", "dB", 1.0, 0.0, 30.0, 0.5, 1),
    ("system_loss_db", "System losses", "dB", 1.0, 0.0, 30.0, 0.5, 1),
    ("azimuth_beamwidth_deg", "Beamwidth, horizontal", "°", 1.0, 5.0, 180.0, 5.0, 0),
    ("elevation_beamwidth_deg", "Beamwidth, vertical", "°", 1.0, 5.0, 180.0, 5.0, 0),
    ("phase_noise_dbc_hz_at_1mhz", "Phase noise at 1 MHz", "dBc/Hz", 1.0, -140.0, -60.0, 1.0, 0),
    ("tx_rx_isolation_db", "Tx→Rx isolation", "dB", 1.0, 0.0, 100.0, 1.0, 0),
    ("if_highpass_hz", "IF high-pass corner", "kHz", 1e3, 0.0, 5000.0, 10.0, 0),
    ("adc_noise_lsb", "Thermal noise in ADC steps", "LSB", 1.0, 0.1, 100.0, 0.5, 1),
]
ENGINEERING_CHOICES = [
    ("samples_per_chirp", "ADC samples / chirp", [64, 128, 256, 512, 1024]),
    ("chirps_per_frame", "Chirps / frame", [16, 32, 64, 128, 256, 512]),
    ("adc_bits", "ADC bits", [8, 10, 12, 14, 16]),
]

# Datasheet tab (what a shop lists): (RadarSpec attribute, label, min, max, step, decimals, suffix)
DATASHEET_FIELDS = [
    ("price_usd", "Price", 0.0, 1e6, 10.0, 0, " $"),
    ("frequency_ghz", "Frequency band", 1.0, 300.0, 1.0, 1, " GHz"),
    ("detection_range_m", "Detection range", 0.5, 20000.0, 5.0, 1, " m"),
    ("reference_rcs_dbsm", "   …for a target of", -40.0, 40.0, 1.0, 1, " dBsm"),
    ("range_resolution_m", "Range resolution", 0.005, 50.0, 0.05, 3, " m"),
    ("max_speed_mps", "Max speed", 0.1, 500.0, 1.0, 1, " m/s"),
    ("speed_resolution_mps", "Speed resolution", 0.01, 20.0, 0.05, 2, " m/s"),
    ("horizontal_fov_deg", "Field of view, horizontal", 5.0, 180.0, 5.0, 0, " °"),
    ("vertical_fov_deg", "Field of view, vertical", 5.0, 180.0, 5.0, 0, " °"),
    ("update_rate_hz", "Update rate", 0.5, 100.0, 1.0, 1, " Hz"),
]

KIND_SYMBOL = {"point": "o", "car": "s", "truck": "s", "cyclist": "t1", "pedestrian": "t", "drone": "star",
               "fixed_wing": "arrow_up", "helicopter": "h", "bird": "d", "flock": "t3",
               "turbine": "+"}
# per kind: labels of the (rotation_rate_hz, blade_length_m) fields
ROTOR_FIELD_LABELS = {
    "drone": ("Rotor rate", "Blade length"),
    "fixed_wing": ("Propeller rate", "Propeller blade length"),
    "helicopter": ("Main rotor rate", "Main blade length"),
    "turbine": ("Rotor rate", "Blade length"),
    "bird": ("Wing-flap rate", "Wing length (half span)"),
    "flock": ("Wing-flap rate", "Wing length (half span)"),
}

# target editor: (Target attribute, label, min, max, step, decimals, suffix)
TARGET_FIELDS = [
    ("start_x_m", "Start X", -5000.0, 5000.0, 1.0, 1, " m"),
    ("start_y_m", "Start Y", -5000.0, 5000.0, 1.0, 1, " m"),
    ("altitude_m", "Altitude", 0.0, 5000.0, 1.0, 1, " m"),
    ("speed_mps", "Speed", 0.0, 400.0, 0.5, 2, " m/s"),
    ("heading_deg", "Heading", -360.0, 360.0, 5.0, 0, " °"),
    ("rcs_dbsm", "RCS", -50.0, 60.0, 1.0, 1, " dBsm"),
    ("patrol_length_m", "Patrol length", 0.5, 5000.0, 1.0, 1, " m"),
    ("turn_radius_m", "Turn radius", 0.5, 5000.0, 1.0, 1, " m"),
    ("rotation_rate_hz", "Rotation rate", 0.0, 500.0, 0.5, 2, " Hz"),
    ("blade_length_m", "Blade length", 0.01, 100.0, 0.01, 2, " m"),
    ("flapping_fraction", "Time spent flapping", 0.05, 1.0, 0.05, 2, ""),
    ("rotor_count", "Rotors", 1.0, 8.0, 1.0, 0, ""),
    ("limb_rcs_scale", "Limb echo strength", 0.0, 2.0, 0.01, 2, " ×"),
]
# changing any of these restarts the target's motion from its start point
MOTION_FIELDS = ("start_x_m", "start_y_m", "altitude_m", "speed_mps", "heading_deg",
                 "patrol_length_m", "turn_radius_m")

STATUS_BACKGROUND = {GOOD: "#1d4a2c", MARGINAL: "#5a4712", POOR: "#5e1f22", NA: "#1c2128"}
STATUS_ICON = {GOOD: "✔", MARGINAL: "⚠", POOR: "✘", NA: "–"}


def _float_spin(value, minimum, maximum, step, decimals, suffix=""):
    spin = QtWidgets.QDoubleSpinBox()
    spin.setRange(minimum, maximum)
    spin.setSingleStep(step)
    spin.setDecimals(decimals)
    spin.setValue(value)
    spin.setSuffix(suffix)
    spin.setKeyboardTracking(False)       # apply when editing finishes, not on every keystroke
    return spin


def _int_spin(value, minimum, maximum):
    spin = QtWidgets.QSpinBox()
    spin.setRange(minimum, maximum)
    spin.setValue(value)
    spin.setKeyboardTracking(False)
    return spin


def _nice_ring_spacing(max_range_m):
    """Range-ring spacing that gives at most ~6 rings."""
    for spacing in (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 5000):
        if max_range_m / spacing <= 6:
            return spacing
    return 10000


def _make_image_plot(title, x_label, y_label, color_levels_db, color_map,
                     colorbar_label="dB above noise"):
    """A plot holding one image with an interactive colour bar."""
    plot_widget = pg.PlotWidget(title=title)
    plot_item = plot_widget.getPlotItem()
    plot_item.setLabel("bottom", x_label)
    plot_item.setLabel("left", y_label)
    image = pg.ImageItem()
    plot_item.addItem(image)
    colorbar = pg.ColorBarItem(values=color_levels_db, colorMap=color_map, label=colorbar_label,
                               interactive=True, width=12)
    colorbar.setImageItem(image, insert_in=plot_item)
    return plot_widget, image, colorbar


class _SignalsBlocked:
    """Context manager: change widgets without triggering their change handlers."""

    def __init__(self, widgets):
        self.widgets = widgets

    def __enter__(self):
        for widget in self.widgets:
            widget.blockSignals(True)

    def __exit__(self, *exc):
        for widget in self.widgets:
            widget.blockSignals(False)


def _wrap_velocity(velocity_mps, max_velocity_mps):
    """Fold a velocity into [-v_max, v_max) the way Doppler aliasing does."""
    span = 2 * max_velocity_mps
    return ((np.asarray(velocity_mps) + span / 2) % span) - span / 2


class _Wav2Vec2Worker(QtCore.QThread):
    """Runs the wav2vec2 analysis off the GUI thread (loading + inference take seconds)."""

    succeeded = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, slow_time, start_time_s, prf_hz, parent=None):
        super().__init__(parent)
        self.slow_time = slow_time
        self.start_time_s = start_time_s
        self.prf_hz = prf_hz

    def run(self):
        try:
            result = wav2vec2_analysis.analyse(self.slow_time, self.start_time_s, self.prf_hz)
        except ImportError:
            self.failed.emit("wav2vec2 needs torch and transformers. Install them with: "
                             ".venv\\Scripts\\python.exe -m pip install -r requirements-ml.txt")
            return
        except Exception as error:          # e.g. no internet on the first (download) run
            self.failed.emit(f"wav2vec2 analysis failed: {error}")
            return
        self.succeeded.emit(result)


class Wav2Vec2Window(QtWidgets.QWidget):
    """Shows what wav2vec2 'sees' in the analysed slow-time signal, layer by layer."""

    def __init__(self, result, source_text, wavelength_m, color_map):
        super().__init__(None, Qt.WindowType.Window)
        self.setWindowTitle(f"wav2vec2 representation — {source_text}")
        self.resize(1350, 880)
        self.result = result
        num_layers = result.hidden_states.shape[0] - 1
        frames = result.frame_times_s
        self.frame_step_s = (frames[1] - frames[0]) if frames.size > 1 else 0.01
        self.first_frame_s = frames[0] if frames.size else result.start_time_s

        layout = QtWidgets.QVBoxLayout(self)
        stretch = result.audio_seconds / max(result.radar_seconds, 1e-9)
        load_text = (f", model load {result.load_seconds:.1f} s" if result.load_seconds else "")
        info = QtWidgets.QLabel(
            f"<b>{result.model_name}</b> on {result.radar_seconds:.2f} s of slow-time signal "
            f"({source_text}). Played as {result.audio_seconds:.1f} s of 16 kHz audio "
            f"(time stretched ×{stretch:.2f}); Doppler → pitch: approaching = lower, 0 m/s = "
            f"4 kHz, receding = higher. {frames.size} feature frames "
            f"(one per {self.frame_step_s * 1e3:.1f} ms of radar time). "
            f"Inference {result.inference_seconds:.2f} s{load_text}.<br>"
            "<i>Self-similarity: how alike every moment is to every other (repeating "
            "patterns = stripes). Colour strip: the 3 strongest directions of change as "
            "R, G, B (same colour = similar representation). Heatmap: each of the 768 "
            "features over time, in standard deviations from its mean.</i>")
        info.setWordWrap(True)
        layout.addWidget(info)

        controls = QtWidgets.QHBoxLayout()
        controls.addWidget(QtWidgets.QLabel("Layer"))
        self.layer_slider = QtWidgets.QSlider(Qt.Orientation.Horizontal)
        self.layer_slider.setRange(0, num_layers)
        self.layer_slider.setValue(min(6, num_layers))
        self.layer_slider.setTickPosition(QtWidgets.QSlider.TickPosition.TicksBelow)
        self.layer_slider.setTickInterval(1)
        self.layer_slider.valueChanged.connect(self._show_layer)
        controls.addWidget(self.layer_slider, 1)
        self.layer_label = QtWidgets.QLabel()
        self.layer_label.setMinimumWidth(420)
        controls.addWidget(self.layer_label)
        layout.addLayout(controls)

        grid = QtWidgets.QGridLayout()
        layout.addLayout(grid, 1)

        # input spectrogram of exactly the analysed signal (for lining things up)
        self.input_plot, input_image, _ = _make_image_plot(
            "Analysed signal (spectrogram)", "Time [s]", "Radial velocity [m/s]", (0, 55),
            color_map)
        power_db, centre_sample = wav2vec2_analysis.slow_time_spectrogram(result.slow_time)
        if power_db.shape[0]:
            window = power_db.shape[1]
            hop_s = (centre_sample[1] - centre_sample[0]) / result.prf_hz if centre_sample.size > 1 \
                else window / result.prf_hz
            max_velocity = wavelength_m * result.prf_hz / 4.0        # lambda / (4 T_chirp)
            input_image.setImage(power_db.T, autoLevels=False)
            first_centre_s = result.start_time_s + centre_sample[0] / result.prf_hz
            input_image.setRect(QtCore.QRectF(first_centre_s - hop_s / 2, -max_velocity,
                                              power_db.shape[0] * hop_s, 2 * max_velocity))

        self.colors_plot = pg.PlotWidget(title="Principal components as colour")
        self.colors_plot.hideAxis("left")
        self.colors_plot.setLabel("bottom", "Time [s]")
        self.colors_image = pg.ImageItem()
        self.colors_plot.addItem(self.colors_image)
        self.colors_plot.setMaximumHeight(130)

        self.heatmap_plot, self.heatmap_image, _ = _make_image_plot(
            "Features over time", "Time [s]", "Feature (of 768)", (-3, 3),
            pg.colormap.get("CET-D1"), colorbar_label="std from mean")

        self.similarity_plot, self.similarity_image, _ = _make_image_plot(
            "Self-similarity (cosine)", "Time [s]", "Time [s]", (-0.2, 1.0),
            pg.colormap.get("viridis"), colorbar_label="similarity")
        self.similarity_plot.getPlotItem().setAspectLocked(True)

        for plot in (self.colors_plot, self.heatmap_plot):
            plot.setXLink(self.input_plot)
        grid.addWidget(self.input_plot, 0, 0)
        grid.addWidget(self.colors_plot, 1, 0)
        grid.addWidget(self.heatmap_plot, 2, 0)
        grid.addWidget(self.similarity_plot, 0, 1, 3, 1)
        grid.setColumnStretch(0, 3)
        grid.setColumnStretch(1, 2)
        grid.setRowStretch(0, 3)
        grid.setRowStretch(2, 3)
        self._show_layer(self.layer_slider.value())
        # linked plots don't auto-range to images reliably: show the analysed span explicitly
        span_left = self.first_frame_s - self.frame_step_s / 2
        span_right = span_left + frames.size * self.frame_step_s
        self.input_plot.setXRange(span_left, span_right, padding=0)
        self.input_plot.setYRange(-wavelength_m * result.prf_hz / 4.0,
                                  wavelength_m * result.prf_hz / 4.0, padding=0)
        self.colors_plot.setYRange(0, 1, padding=0)
        self.heatmap_plot.setYRange(0, result.hidden_states.shape[2], padding=0)
        self.similarity_plot.setXRange(span_left, span_right, padding=0)
        self.similarity_plot.setYRange(span_left, span_right, padding=0)

    def _show_layer(self, layer):
        features = self.result.hidden_states[layer]          # (frames, 768)
        num_frames = features.shape[0]
        left = self.first_frame_s - self.frame_step_s / 2
        width = num_frames * self.frame_step_s
        if layer == 0:
            meaning = "input to the transformer (convolutional features)"
        elif layer <= 4:
            meaning = "early layer: mostly local sound texture"
        elif layer <= 8:
            meaning = "middle layer: patterns over a few hundred ms"
        else:
            meaning = "late layer: most speech-specific"
        colors, explained = wav2vec2_analysis.principal_component_colors(features)
        self.layer_label.setText(
            f"layer {layer} of {self.result.hidden_states.shape[0] - 1} — {meaning}. "
            f"PCA explains {100 * explained.sum():.0f}% of the variance")

        similarity = wav2vec2_analysis.self_similarity(features)
        self.similarity_image.setImage(similarity, autoLevels=False)
        self.similarity_image.setRect(QtCore.QRectF(left, left, width, width))

        rgb = (colors[None, :, :] * 255).astype(np.uint8)    # (1 row, frames, RGB)
        self.colors_image.setImage(rgb, levels=(0, 255))
        self.colors_image.setRect(QtCore.QRectF(left, 0, width, 1))

        heatmap = wav2vec2_analysis.standardized_features(features)   # (768, frames)
        self.heatmap_image.setImage(heatmap, autoLevels=False)
        self.heatmap_image.setRect(QtCore.QRectF(left, 0, width, heatmap.shape[0]))


class RadarWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("FMCW Radar Simulator — can this radar see a drone?")
        self.resize(1700, 1000)

        self.radar = RadarParams()
        self.targets: list[Target] = default_scenario()
        self.simulator = RadarSimulator(self.radar, self.targets)
        self.simulator.stft_hop_chirps = self.simulator.stft_window_chirps // 2
        # the opening scene is the basic question: keep the view on the drone (static clutter
        # removed, wind-blown bushes off); every effect can be switched back on in the panel
        self.simulator.mti_enabled = True
        self.simulator.vegetation_enabled = False
        self.simulator.reconfigure()
        self._recent_detections: dict[str, deque] = {}
        self.candidate_specs: list[RadarSpec] = [spec.copy() for spec in EXAMPLE_SPECS]

        self.sim_time_s = 0.0
        self.playing = True
        self._updating_widgets = False       # True while code (not the user) fills the editor
        self.target_trails: dict[int, deque] = {}
        self.color_map = pg.colormap.get("inferno")
        self.spectrogram_history_s = 5.0
        self.range_time_columns = 240
        self._frame_wall_times = deque(maxlen=20)
        self._wav2vec2_worker = None
        self._wav2vec2_source_text = ""
        self._wav2vec2_windows = []

        self._engineering_apply_timer = QtCore.QTimer(self, singleShot=True, interval=250)
        self._engineering_apply_timer.timeout.connect(self._apply_engineering_params)
        self._datasheet_apply_timer = QtCore.QTimer(self, singleShot=True, interval=300)
        self._datasheet_apply_timer.timeout.connect(self._apply_datasheet)

        self._build_ui()
        self._fill_datasheet_widgets(params_to_spec(self.radar, "Custom radar", 0.0, 10.0))
        self._reset_display_buffers()
        self._configure_plot_axes()
        self._populate_target_list(select=0)
        self._update_capabilities_label()

        self.frame_timer = QtCore.QTimer(self)
        self.frame_timer.timeout.connect(self._on_frame_timer)
        self._update_frame_timer_interval()
        self.frame_timer.start()
        self._advance(0.0)

    # ================================================================ UI build
    def _build_ui(self):
        splitter = QtWidgets.QSplitter(Qt.Orientation.Horizontal)
        self.setCentralWidget(splitter)

        # ----- left: control panel in a scroll area
        panel = QtWidgets.QWidget()
        panel_layout = QtWidgets.QVBoxLayout(panel)
        panel_layout.setContentsMargins(6, 6, 6, 6)
        panel_layout.addWidget(self._build_simulation_group())
        panel_layout.addWidget(self._build_installation_group())
        panel_layout.addWidget(self._build_radar_group())
        panel_layout.addWidget(self._build_target_group())
        panel_layout.addWidget(self._build_display_group())
        panel_layout.addStretch(1)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(390)
        scroll.setMaximumWidth(480)
        splitter.addWidget(scroll)

        # ----- right: main tabs (live simulation / radar comparison)
        self.main_tabs = QtWidgets.QTabWidget()
        self.main_tabs.addTab(self._build_live_view(), "Live simulation")
        self.main_tabs.addTab(self._build_compare_view(), "Will it work for me?  (compare radars)")
        self.recording_view = RecordingCompareView()
        self.main_tabs.addTab(self.recording_view, "Real vs simulated  (recordings)")
        self.main_tabs.currentChanged.connect(self._on_main_tab_changed)
        splitter.addWidget(self.main_tabs)
        splitter.setStretchFactor(1, 1)

    def _build_live_view(self):
        live_splitter = QtWidgets.QSplitter(Qt.Orientation.Vertical)
        plots = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(plots)
        grid.setContentsMargins(2, 2, 2, 2)
        grid.setSpacing(4)
        self._build_scene_plot()
        (self.range_doppler_plot, self.range_doppler_image,
         self.range_doppler_colorbar) = _make_image_plot(
            "Range-Doppler map", "Radial velocity [m/s]  (+ = moving away)", "Range [m]",
            (0, 55), self.color_map)
        (self.range_azimuth_plot, self.range_azimuth_image,
         self.range_azimuth_colorbar) = _make_image_plot(
            "Range-azimuth map (bird's-eye)", "x [m]", "y [m]", (0, 55), self.color_map)
        self.range_azimuth_plot.getPlotItem().setAspectLocked(True)
        (self.spectrogram_plot, self.spectrogram_image,
         self.spectrogram_colorbar) = _make_image_plot(
            "Micro-Doppler spectrogram", "Time [s]", "Radial velocity [m/s]", (0, 55),
            self.color_map)
        self.spectrogram_plot.setMouseEnabled(x=False, y=True)
        self.analysis_tabs = self._build_analysis_tabs()

        detection_pen = pg.mkPen("#00e5ff", width=1.5)
        self.range_doppler_detections = pg.ScatterPlotItem(symbol="x", size=9, pen=detection_pen,
                                                           brush=None)
        self.range_doppler_truth_markers = pg.ScatterPlotItem(symbol="o", size=16, brush=None)
        self.range_doppler_plot.addItem(self.range_doppler_detections)
        self.range_doppler_plot.addItem(self.range_doppler_truth_markers)
        self.range_azimuth_detections = pg.ScatterPlotItem(symbol="x", size=9, pen=detection_pen)
        self.range_azimuth_plot.addItem(self.range_azimuth_detections)
        self.spectrogram_truth_line = pg.PlotDataItem(
            pen=pg.mkPen((255, 255, 255, 140), width=1, style=Qt.PenStyle.DashLine))
        self.spectrogram_plot.addItem(self.spectrogram_truth_line)

        grid.addWidget(self.scene_plot, 0, 0)
        grid.addWidget(self.range_doppler_plot, 0, 1)
        grid.addWidget(self.range_azimuth_plot, 0, 2)
        grid.addWidget(self.spectrogram_plot, 1, 0, 1, 2)
        grid.addWidget(self.analysis_tabs, 1, 2)
        for column in range(3):
            grid.setColumnStretch(column, 1)
        live_splitter.addWidget(plots)

        bottom = QtWidgets.QWidget()
        bottom_layout = QtWidgets.QVBoxLayout(bottom)
        bottom_layout.setContentsMargins(2, 0, 2, 2)
        self.status_label = QtWidgets.QLabel()
        bottom_layout.addWidget(self.status_label)
        self.truth_table = QtWidgets.QTableWidget(0, 9)
        self.truth_table.setHorizontalHeaderLabels(
            ["Target", "Type", "Slant range [m]", "Radial vel. [m/s]", "Azimuth [°]",
             "Elevation [°]", "Position x, y, z [m]", "Predicted SNR [dB]", "Detected"])
        self.truth_table.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.truth_table.verticalHeader().setVisible(False)
        self.truth_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.truth_table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
        bottom_layout.addWidget(self.truth_table)
        live_splitter.addWidget(bottom)
        live_splitter.setStretchFactor(0, 5)
        live_splitter.setStretchFactor(1, 1)
        live_splitter.setSizes([800, 180])
        # the project's question, answered in plain words above the plots
        self.verdict_label = QtWidgets.QLabel()
        self.verdict_label.setWordWrap(True)
        self.verdict_label.setStyleSheet(
            "QLabel { font-size: 15pt; padding: 6px 10px; border-radius: 6px; }")
        live = QtWidgets.QWidget()
        live_layout = QtWidgets.QVBoxLayout(live)
        live_layout.setContentsMargins(0, 0, 0, 0)
        live_layout.addWidget(self.verdict_label)
        live_layout.addWidget(live_splitter, 1)
        return live

    def _build_simulation_group(self):
        box = QtWidgets.QGroupBox("Simulation")
        layout = QtWidgets.QGridLayout(box)
        self.play_button = QtWidgets.QPushButton("Pause")
        self.play_button.clicked.connect(self._toggle_play)
        step_button = QtWidgets.QPushButton("Step")
        step_button.clicked.connect(lambda: self._advance(self._time_per_frame_s()))
        reset_button = QtWidgets.QPushButton("Reset")
        reset_button.clicked.connect(self._reset)
        layout.addWidget(self.play_button, 0, 0)
        layout.addWidget(step_button, 0, 1)
        layout.addWidget(reset_button, 0, 2)

        layout.addWidget(QtWidgets.QLabel("Speed"), 1, 0)
        self.sim_speed_spin = _float_spin(1.0, 0.05, 20.0, 0.25, 2, " ×")
        layout.addWidget(self.sim_speed_spin, 1, 1, 1, 2)

        self.noise_checkbox = QtWidgets.QCheckBox("Thermal noise")
        self.clutter_checkbox = QtWidgets.QCheckBox("Static environment clutter")
        self.mti_checkbox = QtWidgets.QCheckBox("Static clutter removal (MTI)")
        self.cfar_checkbox = QtWidgets.QCheckBox("CFAR detection")
        self.fluctuation_checkbox = QtWidgets.QCheckBox("Echo fluctuation (Swerling)")
        self.fluctuation_checkbox.setToolTip(
            "Real echoes get stronger and weaker as the viewing angle changes. "
            "Untick for an idealised, steady echo.")
        checkboxes = [(self.noise_checkbox, "noise_enabled"),
                      (self.clutter_checkbox, "clutter_enabled"),
                      (self.fluctuation_checkbox, "fluctuation_enabled"),
                      (self.mti_checkbox, "mti_enabled"),
                      (self.cfar_checkbox, "cfar_enabled")]
        for row, (checkbox, simulator_flag) in enumerate(checkboxes):
            checkbox.setChecked(getattr(self.simulator, simulator_flag))
            checkbox.toggled.connect(
                lambda checked, flag=simulator_flag: setattr(self.simulator, flag, checked))
            layout.addWidget(checkbox, 2 + row, 0, 1, 3)
        row = 2 + len(checkboxes)
        self.frame_gaps_checkbox = QtWidgets.QCheckBox("Real frame timing in the spectrogram")
        self.frame_gaps_checkbox.setToolTip(
            "A real radar sends its chirps in short bursts, one per frame, and is silent in "
            "between. Untick for an idealised radar that never stops chirping.")
        self.frame_gaps_checkbox.setChecked(self.simulator.frame_gaps_enabled)
        self.frame_gaps_checkbox.toggled.connect(self._on_frame_gaps_toggled)
        layout.addWidget(self.frame_gaps_checkbox, row, 0, 1, 3)
        self.hardware_checkbox = QtWidgets.QCheckBox("Radar hardware flaws (low-cost chip)")
        self.hardware_checkbox.setToolTip(
            "IF high-pass filter, Tx→Rx leakage, DC offset, I/Q imbalance, oscillator "
            "phase noise and ADC quantisation/clipping. Untick for an ideal receiver.")
        self.hardware_checkbox.setChecked(True)
        self.hardware_checkbox.toggled.connect(self._on_environment_changed)
        row += 1
        layout.addWidget(self.hardware_checkbox, row, 0, 1, 3)
        self.dc_removal_checkbox = QtWidgets.QCheckBox("DC removal (subtract each chirp's mean)")
        self.dc_removal_checkbox.setChecked(self.simulator.dc_removal_enabled)
        self.dc_removal_checkbox.toggled.connect(
            lambda checked: setattr(self.simulator, "dc_removal_enabled", checked))
        layout.addWidget(self.dc_removal_checkbox, row + 1, 0, 1, 3)
        row += 2
        self.absorption_checkbox = QtWidgets.QCheckBox("Air absorption (oxygen, water vapour)")
        self.absorption_checkbox.setToolTip(
            "Air absorbs radio waves, strongly near 60 GHz (about 15 dB per km each way).")
        self.absorption_checkbox.setChecked(True)
        self.absorption_checkbox.toggled.connect(self._on_environment_changed)
        layout.addWidget(self.absorption_checkbox, row + 1, 0, 1, 3)
        layout.addWidget(QtWidgets.QLabel("Rain"), row + 2, 0)
        self.rain_spin = _float_spin(0.0, 0.0, 150.0, 1.0, 1, " mm/h")
        self.rain_spin.setToolTip("Light rain ~2 mm/h, heavy ~25 mm/h, cloudburst ~100 mm/h")
        self.rain_spin.valueChanged.connect(self._on_environment_changed)
        layout.addWidget(self.rain_spin, row + 2, 1, 1, 2)
        row += 3
        layout.addWidget(QtWidgets.QLabel("False alarms"), row, 0)
        self.false_alarm_combo = QtWidgets.QComboBox()
        for exponent in range(3, 10):
            self.false_alarm_combo.addItem(f"1 in 10^{exponent} cells", 10.0 ** -exponent)
        self.false_alarm_combo.setCurrentIndex(3)                       # 1e-6
        self.false_alarm_combo.setToolTip(
            "How often noise alone may trigger a detection. Fewer false alarms means a "
            "higher threshold, so weak targets are missed more often.")
        self.false_alarm_combo.currentIndexChanged.connect(self._on_false_alarm_rate_changed)
        layout.addWidget(self.false_alarm_combo, row, 1, 1, 2)
        self.cfar_threshold_label = QtWidgets.QLabel()
        layout.addWidget(self.cfar_threshold_label, row + 1, 0, 1, 3)
        self._on_false_alarm_rate_changed()
        return box

    def _build_installation_group(self):
        box = QtWidgets.QGroupBox("Installation && ground")
        form = QtWidgets.QFormLayout(box)
        self.radar_height_spin = _float_spin(1.0, 0.0, 500.0, 0.25, 2, " m")
        self.radar_height_spin.setToolTip("Height of the radar above the ground. Target "
                                          "altitudes are heights above the ground.")
        self.radar_height_spin.valueChanged.connect(self._on_environment_changed)
        form.addRow("Radar height", self.radar_height_spin)
        self.beam_tilt_spin = _float_spin(0.0, -45.0, 90.0, 1.0, 1, " °")
        self.beam_tilt_spin.setToolTip("Beam pointing above the horizon (+ = up)")
        self.beam_tilt_spin.valueChanged.connect(self._on_environment_changed)
        form.addRow("Beam tilt", self.beam_tilt_spin)
        self.ground_combo = QtWidgets.QComboBox()
        for key, ground in GROUND_TYPES.items():
            self.ground_combo.addItem(ground.name, key)
        self.ground_combo.setCurrentIndex(list(GROUND_TYPES).index(self.simulator.ground_type))
        self.ground_combo.currentIndexChanged.connect(self._on_environment_changed)
        form.addRow("Ground", self.ground_combo)
        self.polarisation_combo = QtWidgets.QComboBox()
        for polarisation in POLARISATIONS:
            self.polarisation_combo.addItem(polarisation.capitalize(), polarisation)
        self.polarisation_combo.currentIndexChanged.connect(self._on_environment_changed)
        form.addRow("Polarisation", self.polarisation_combo)
        self.multipath_checkbox = QtWidgets.QCheckBox("Ground bounce (multipath)")
        self.multipath_checkbox.setToolTip(
            "Echoes also reach the target and come back via the ground. Low targets then "
            "fade in and out with range.")
        self.multipath_checkbox.setChecked(self.simulator.multipath_enabled)
        self.multipath_checkbox.toggled.connect(self._on_environment_changed)
        form.addRow(self.multipath_checkbox)
        self.ground_clutter_checkbox = QtWidgets.QCheckBox("Ground clutter (spread out)")
        self.ground_clutter_checkbox.setToolTip(
            "Every patch of ground reflects a little (constant-gamma model).")
        self.ground_clutter_checkbox.setChecked(self.simulator.ground_clutter_enabled)
        self.ground_clutter_checkbox.toggled.connect(self._on_environment_changed)
        form.addRow(self.ground_clutter_checkbox)
        self.vegetation_checkbox = QtWidgets.QCheckBox("Bushes and trees moving in the wind")
        self.vegetation_checkbox.setToolTip(
            "Leaves and branches give a narrow Doppler spread around 0 m/s that clutter "
            "removal (MTI) cannot fully remove (Billingsley model).")
        self.vegetation_checkbox.setChecked(self.simulator.vegetation_enabled)
        self.vegetation_checkbox.toggled.connect(self._on_environment_changed)
        form.addRow(self.vegetation_checkbox)
        self.wind_spin = _float_spin(self.simulator.wind_speed_mps, 0.0, 30.0, 1.0, 1, " m/s")
        self.wind_spin.valueChanged.connect(self._on_environment_changed)
        form.addRow("Wind", self.wind_spin)
        return box

    def _apply_environment(self, radar):
        """Weather, air, installation and ground are part of the scene, not of the radar."""
        radar.atmospheric_absorption = self.absorption_checkbox.isChecked()
        radar.rain_rate_mm_per_h = float(self.rain_spin.value())
        radar.hardware_impairments = self.hardware_checkbox.isChecked()
        if hasattr(self, "radar_height_spin"):
            radar.radar_height_m = float(self.radar_height_spin.value())
            radar.beam_tilt_deg = float(self.beam_tilt_spin.value())
            self.simulator.ground_type = self.ground_combo.currentData()
            self.simulator.polarisation = self.polarisation_combo.currentData()
            self.simulator.multipath_enabled = self.multipath_checkbox.isChecked()
            self.simulator.ground_clutter_enabled = self.ground_clutter_checkbox.isChecked()
            self.simulator.vegetation_enabled = self.vegetation_checkbox.isChecked()
            self.simulator.wind_speed_mps = float(self.wind_spin.value())
        return radar

    def _on_environment_changed(self):
        self._on_radar_changed()

    def _on_frame_gaps_toggled(self, checked):
        self.simulator.frame_gaps_enabled = bool(checked)
        self.simulator.reset()
        self._reset_display_buffers()
        self._configure_plot_axes()

    def _on_false_alarm_rate_changed(self):
        self.simulator.cfar_false_alarm_rate = float(self.false_alarm_combo.currentData())
        self.cfar_threshold_label.setText(
            f"<i>CFAR threshold: {self.simulator.cfar_threshold_db:.1f} dB above the local "
            f"noise ({self.radar.num_rx_channels} channels averaged)</i>")

    # ---------------------------------------------------------- radar group
    def _build_radar_group(self):
        box = QtWidgets.QGroupBox("Radar")
        layout = QtWidgets.QVBoxLayout(box)
        self.radar_tabs = QtWidgets.QTabWidget()
        self.radar_tabs.addTab(self._build_datasheet_tab(), "Datasheet (shop specs)")
        self.radar_tabs.addTab(self._build_engineering_tab(), "Engineering (FMCW)")
        layout.addWidget(self.radar_tabs)
        self.capabilities_label = QtWidgets.QLabel()
        self.capabilities_label.setWordWrap(True)
        self.capabilities_label.setTextFormat(Qt.TextFormat.RichText)
        layout.addWidget(self.capabilities_label)
        return box

    def _build_datasheet_tab(self):
        tab = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(tab)
        self.example_combo = QtWidgets.QComboBox()
        self.example_combo.addItem("Load an example radar…")
        for spec in EXAMPLE_SPECS:
            self.example_combo.addItem(f"{spec.name}  (~${spec.price_usd:,.0f})")
        self.example_combo.activated.connect(self._on_example_chosen)
        form.addRow(self.example_combo)
        self.datasheet_name_edit = QtWidgets.QLineEdit("Custom radar")
        form.addRow("Name", self.datasheet_name_edit)
        self.datasheet_spins = {}
        for attr, label, minimum, maximum, step, decimals, suffix in DATASHEET_FIELDS:
            spin = _float_spin(0.0, minimum, maximum, step, decimals, suffix)
            spin.valueChanged.connect(self._datasheet_apply_timer.start)
            self.datasheet_spins[attr] = spin
            form.addRow(label, spin)
        antennas_row = QtWidgets.QHBoxLayout()
        self.tx_antenna_spin = _int_spin(1, 1, 4)
        self.rx_antenna_spin = _int_spin(8, 1, 16)
        for spin in (self.tx_antenna_spin, self.rx_antenna_spin):
            spin.valueChanged.connect(self._datasheet_apply_timer.start)
        antennas_row.addWidget(self.tx_antenna_spin)
        antennas_row.addWidget(QtWidgets.QLabel("Tx  ×"))
        antennas_row.addWidget(self.rx_antenna_spin)
        antennas_row.addWidget(QtWidgets.QLabel("Rx"))
        form.addRow("Antennas", antennas_row)
        self.speed_kmh_hint = QtWidgets.QLabel()
        form.addRow(self.speed_kmh_hint)
        self.datasheet_spins["max_speed_mps"].valueChanged.connect(self._update_speed_kmh_hint)
        hint = QtWidgets.QLabel(
            "<i>Typical target sizes (RCS): car ≈ 10 dBsm, person ≈ 0, small drone ≈ −15, "
            "bird ≈ −20. Datasheets often give speed in km/h: divide by 3.6 for m/s.</i>")
        hint.setWordWrap(True)
        form.addRow(hint)
        self.datasheet_notes_label = QtWidgets.QLabel()
        self.datasheet_notes_label.setWordWrap(True)
        form.addRow(self.datasheet_notes_label)
        add_button = QtWidgets.QPushButton("Add this radar to the comparison ➜")
        add_button.clicked.connect(self._add_current_radar_to_comparison)
        form.addRow(add_button)
        return tab

    def _build_engineering_tab(self):
        tab = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(tab)
        self.engineering_widgets = {}     # RadarParams attribute -> (widget, display-to-SI factor)
        for attr, label, unit, to_si, minimum, maximum, step, decimals in ENGINEERING_FIELDS:
            spin = _float_spin(getattr(self.radar, attr) / to_si, minimum, maximum, step,
                               decimals, f" {unit}")
            spin.valueChanged.connect(self._engineering_apply_timer.start)
            self.engineering_widgets[attr] = (spin, to_si)
            form.addRow(label, spin)
        for attr, label, choices in ENGINEERING_CHOICES:
            combo = QtWidgets.QComboBox()
            for choice in choices:
                combo.addItem(str(choice), choice)
            combo.setCurrentIndex(choices.index(getattr(self.radar, attr)))
            combo.currentIndexChanged.connect(self._engineering_apply_timer.start)
            self.engineering_widgets[attr] = (combo, None)
            form.addRow(label, combo)
        channels_spin = _int_spin(self.radar.num_rx_channels, 1, 32)
        channels_spin.valueChanged.connect(self._engineering_apply_timer.start)
        self.engineering_widgets["num_rx_channels"] = (channels_spin, None)
        form.addRow("Rx channels (λ/2 array)", channels_spin)
        return tab

    # ---------------------------------------------------------- target group
    def _build_target_group(self):
        box = QtWidgets.QGroupBox("Targets")
        layout = QtWidgets.QVBoxLayout(box)
        self.target_list = QtWidgets.QListWidget()
        self.target_list.setMaximumHeight(120)
        self.target_list.currentRowChanged.connect(self._on_target_selected)
        layout.addWidget(self.target_list)

        buttons_row = QtWidgets.QHBoxLayout()
        add_button = QtWidgets.QToolButton()
        add_button.setText("Add ▾")
        add_button.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        add_menu = QtWidgets.QMenu(add_button)
        for kind in KINDS:
            add_menu.addAction(KIND_LABELS[kind], lambda kind=kind: self._add_target(kind))
        add_menu.addSeparator()
        library_menu = add_menu.addMenu("Real-world objects")
        for label in LIBRARY:
            library_menu.addAction(label, lambda label=label: self._add_library_object(label))
        add_button.setMenu(add_menu)
        duplicate_button = QtWidgets.QPushButton("Duplicate")
        duplicate_button.clicked.connect(self._duplicate_target)
        remove_button = QtWidgets.QPushButton("Remove")
        remove_button.clicked.connect(self._remove_target)
        scenario_button = QtWidgets.QToolButton()
        scenario_button.setText("Scenario ▾")
        scenario_button.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        scenario_menu = QtWidgets.QMenu(scenario_button)
        for scenario_name in SCENARIOS:
            scenario_menu.addAction(scenario_name,
                                    lambda name=scenario_name: self._load_scenario(name))
        scenario_button.setMenu(scenario_menu)
        for button in (add_button, duplicate_button, remove_button, scenario_button):
            buttons_row.addWidget(button)
        layout.addLayout(buttons_row)

        self.target_form = QtWidgets.QFormLayout()
        self.name_edit = QtWidgets.QLineEdit()
        self.name_edit.editingFinished.connect(self._on_target_edited)
        self.kind_combo = QtWidgets.QComboBox()
        for kind in KINDS:
            self.kind_combo.addItem(KIND_LABELS[kind], kind)
        self.kind_combo.currentIndexChanged.connect(self._on_kind_changed)
        self.motion_combo = QtWidgets.QComboBox()
        for motion in MOTIONS:
            self.motion_combo.addItem(MOTION_LABELS[motion], motion)
        self.motion_combo.currentIndexChanged.connect(self._on_target_edited)
        self.rcs_model_combo = QtWidgets.QComboBox()
        for rcs_model in RCS_MODELS:
            self.rcs_model_combo.addItem(RCS_MODEL_LABELS[rcs_model], rcs_model)
        self.rcs_model_combo.setToolTip(
            "How the echo strength flickers as the viewing angle changes")
        self.rcs_model_combo.currentIndexChanged.connect(self._on_target_edited)
        self.target_form.addRow("Name", self.name_edit)
        self.target_form.addRow("Type", self.kind_combo)
        self.target_form.addRow("Motion", self.motion_combo)
        self.target_form.addRow("Echo fluctuation", self.rcs_model_combo)
        self.target_spins = {}
        for attr, label, minimum, maximum, step, decimals, suffix in TARGET_FIELDS:
            spin = _float_spin(0.0, minimum, maximum, step, decimals, suffix)
            spin.valueChanged.connect(self._on_target_edited)
            self.target_spins[attr] = spin
            self.target_form.addRow(label, spin)
        layout.addLayout(self.target_form)
        hint = QtWidgets.QLabel(
            "<i>Click the scene to move the selected target there (its motion restarts from "
            "that point). Click a target to select it. Heading 0° = away from the radar, "
            "90° = to the right.</i>")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        return box

    def _build_display_group(self):
        box = QtWidgets.QGroupBox("Spectrogram & display")
        form = QtWidgets.QFormLayout(box)
        self.gate_mode_combo = QtWidgets.QComboBox()
        self.gate_mode_combo.addItem("Range gate on selected target", "target")
        self.gate_mode_combo.addItem("All ranges", "all")
        self.gate_mode_combo.currentIndexChanged.connect(self._on_gate_mode_changed)
        form.addRow("Spectrogram input", self.gate_mode_combo)
        self.gate_width_spin = _float_spin(self.simulator.spectrogram_gate_width_m, 0.5, 200.0,
                                           0.5, 1, " m")
        self.gate_width_spin.valueChanged.connect(
            lambda value: setattr(self.simulator, "spectrogram_gate_width_m", value))
        form.addRow("Range gate width", self.gate_width_spin)
        self.stft_window_combo = QtWidgets.QComboBox()
        for chirps in (64, 128, 256, 512, 1024):
            self.stft_window_combo.addItem(f"{chirps} chirps", chirps)
        self.stft_window_combo.setCurrentIndex(2)
        self.stft_window_combo.currentIndexChanged.connect(self._on_stft_window_changed)
        form.addRow("STFT window", self.stft_window_combo)
        self.spectrogram_history_spin = _float_spin(self.spectrogram_history_s, 1.0, 60.0, 1.0,
                                                    0, " s")
        self.spectrogram_history_spin.valueChanged.connect(self._on_spectrogram_history_changed)
        form.addRow("Spectrogram history", self.spectrogram_history_spin)
        self.color_map_combo = QtWidgets.QComboBox()
        self.color_map_combo.addItems(COLOR_MAP_NAMES)
        self.color_map_combo.currentTextChanged.connect(self._on_color_map_changed)
        form.addRow("Colour map", self.color_map_combo)
        self.truth_overlay_checkbox = QtWidgets.QCheckBox("Show ground-truth overlays")
        self.truth_overlay_checkbox.setChecked(True)
        form.addRow(self.truth_overlay_checkbox)
        self.trails_checkbox = QtWidgets.QCheckBox("Show target trails")
        self.trails_checkbox.setChecked(True)
        form.addRow(self.trails_checkbox)
        note = QtWidgets.QLabel("<i>All maps are in dB above the thermal noise floor. Drag the "
                                "colour bars to change the scale.</i>")
        note.setWordWrap(True)
        form.addRow(note)

        analysis_row = QtWidgets.QHBoxLayout()
        self.wav2vec2_button = QtWidgets.QPushButton("Analyse with wav2vec2…")
        self.wav2vec2_button.clicked.connect(self._on_wav2vec2_clicked)
        self.wav2vec2_seconds_spin = _float_spin(3.0, 0.5, 10.0, 0.5, 1, " s")
        self.wav2vec2_seconds_spin.setToolTip("How much of the most recent signal to analyse")
        analysis_row.addWidget(self.wav2vec2_button, 1)
        analysis_row.addWidget(QtWidgets.QLabel("last"))
        analysis_row.addWidget(self.wav2vec2_seconds_spin)
        form.addRow(analysis_row)
        wav2vec2_note = QtWidgets.QLabel(
            f"<i>Runs {wav2vec2_analysis.MODEL_NAME} on the spectrogram's input signal and opens "
            "a window with its representation. Only runs when pressed. The first run downloads "
            "the model (~360 MB).</i>")
        wav2vec2_note.setWordWrap(True)
        form.addRow(wav2vec2_note)
        return box

    def _build_scene_plot(self):
        self.scene_plot = pg.PlotWidget(title="Scene (top view) — radar at origin, looking +y")
        plot_item = self.scene_plot.getPlotItem()
        plot_item.setAspectLocked(True)
        plot_item.showGrid(x=True, y=True, alpha=0.15)
        plot_item.setLabel("bottom", "x [m]")
        plot_item.setLabel("left", "y [m]")
        self.scene_background_items = []      # range rings, beam edges (rebuilt on param change)
        self.radar_marker = pg.ScatterPlotItem([0], [0], symbol="t1", size=16,
                                               brush=pg.mkBrush("#00e5ff"), pen=None)
        plot_item.addItem(self.radar_marker)
        self.range_gate_arcs = [pg.PlotDataItem(pen=pg.mkPen((255, 255, 255, 90), width=1,
                                                             style=Qt.PenStyle.DashLine))
                                for _ in range(2)]
        for arc in self.range_gate_arcs:
            plot_item.addItem(arc)
        self.scene_target_markers = pg.ScatterPlotItem()
        self.scene_detection_markers = pg.ScatterPlotItem(
            symbol="x", size=9, pen=pg.mkPen("#00e5ff", width=1.5))
        self.target_graphics = []             # per target: (trail, velocity arrow, name label)
        plot_item.addItem(self.scene_detection_markers)
        plot_item.addItem(self.scene_target_markers)
        self.scene_plot.scene().sigMouseClicked.connect(self._on_scene_click)

    def _build_analysis_tabs(self):
        tabs = QtWidgets.QTabWidget()
        (self.range_time_plot, self.range_time_image,
         self.range_time_colorbar) = _make_image_plot(
            "Range-time intensity", "Time [s]", "Range [m]", (0, 35), self.color_map)
        self.range_time_plot.setMouseEnabled(x=False, y=True)
        tabs.addTab(self.range_time_plot, "Range-time")

        self.range_profile_plot = pg.PlotWidget(title="Range profile (mean over chirps & antennas)")
        self.range_profile_plot.setLabel("bottom", "Range [m]")
        self.range_profile_plot.setLabel("left", "dB above noise")
        self.range_profile_plot.showGrid(x=True, y=True, alpha=0.2)
        self.range_profile_curve = self.range_profile_plot.plot(pen=pg.mkPen("#ffc400", width=1.2))
        tabs.addTab(self.range_profile_plot, "Range profile")

        self.if_signal_plot = pg.PlotWidget(title="Dechirped IF signal (rx 0, chirp 0)")
        self.if_signal_plot.setLabel("bottom", "Fast time [µs]")
        self.if_signal_plot.setLabel("left", "Amplitude (noise σ = 1)")
        self.if_signal_plot.addLegend(offset=(5, 5))
        self.if_i_curve = self.if_signal_plot.plot(pen=pg.mkPen("#00e5ff", width=1), name="I")
        self.if_q_curve = self.if_signal_plot.plot(pen=pg.mkPen("#ff5aa0", width=1), name="Q")
        tabs.addTab(self.if_signal_plot, "IF signal")

        self.snr_budget_plot = pg.PlotWidget(title="Radar equation: predicted SNR vs range")
        self.snr_budget_plot.setLabel("bottom", "Slant range [m]")
        self.snr_budget_plot.setLabel("left", "SNR after range+Doppler FFT [dB]")
        self.snr_budget_plot.showGrid(x=True, y=True, alpha=0.2)
        self.snr_budget_plot.addLegend(offset=(5, 5))
        self.snr_threshold_line = pg.InfiniteLine(
            angle=0, pen=pg.mkPen("#ff4040", style=Qt.PenStyle.DashLine), label="CFAR threshold",
            labelOpts={"position": 0.85, "color": "#ff8080"})
        self.snr_budget_plot.addItem(self.snr_threshold_line)
        self.snr_budget_curves = []
        self.snr_target_markers = pg.ScatterPlotItem(size=10)
        self.snr_budget_plot.addItem(self.snr_target_markers)
        tabs.addTab(self.snr_budget_plot, "SNR budget")
        return tabs

    # ------------------------------------------------------ comparison view
    def _build_compare_view(self):
        view = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(view)
        intro = QtWidgets.QLabel(
            "<b>Is a cheap radar good enough, or do you need a better one?</b> Each column is a "
            "radar described by its datasheet. Each row checks it against the targets in your "
            "current scene, following their motion over the time span below. "
            "<span style='background:#1d4a2c'>&nbsp;✔ good&nbsp;</span> "
            "<span style='background:#5a4712'>&nbsp;⚠ marginal&nbsp;</span> "
            "<span style='background:#5e1f22'>&nbsp;✘ poor&nbsp;</span>. "
            "Build the scene you care about on the left (or pick a Scenario), add your own radars "
            "from the Datasheet tab, then click a column to read why it got its score.")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        controls_row = QtWidgets.QHBoxLayout()
        controls_row.addWidget(QtWidgets.QLabel("Judge over"))
        self.compare_duration_spin = _float_spin(30.0, 5.0, 600.0, 5.0, 0, " s of target motion")
        self.compare_duration_spin.valueChanged.connect(self._refresh_comparison)
        controls_row.addWidget(self.compare_duration_spin)
        for text, handler in [("Re-evaluate", self._refresh_comparison),
                              ("Load selected radar into the simulator",
                               self._load_selected_candidate),
                              ("Remove selected radar", self._remove_selected_candidate),
                              ("Reset to examples", self._reset_candidates)]:
            button = QtWidgets.QPushButton(text)
            button.clicked.connect(handler)
            controls_row.addWidget(button)
        controls_row.addStretch(1)
        layout.addLayout(controls_row)

        self.compare_table = QtWidgets.QTableWidget()
        self.compare_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        # no Qt selection highlight (it would hide the good/marginal/poor colours);
        # the chosen column is marked in its header instead
        self.compare_table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
        self.compare_table.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.compare_table.verticalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self.compare_table.cellClicked.connect(lambda row, column: self._select_candidate(column))
        self.compare_table.horizontalHeader().sectionClicked.connect(self._select_candidate)
        self._selected_candidate_column = -1
        layout.addWidget(self.compare_table, 1)

        self.compare_details_label = QtWidgets.QLabel("<i>Click a column to see the details.</i>")
        self.compare_details_label.setWordWrap(True)
        self.compare_details_label.setTextFormat(Qt.TextFormat.RichText)
        self.compare_details_label.setAlignment(Qt.AlignmentFlag.AlignTop)
        details_scroll = QtWidgets.QScrollArea()
        details_scroll.setWidget(self.compare_details_label)
        details_scroll.setWidgetResizable(True)
        details_scroll.setMaximumHeight(200)
        layout.addWidget(details_scroll)
        self._compare_results = []        # per candidate: (spec, radar params, notes, evaluations)
        return view

    # ============================================================ buffers/axes
    def _reset_display_buffers(self):
        radar = self.radar
        window = self.simulator.effective_stft_window
        self.spectrogram_column_step_s = self.simulator.spectrogram_column_spacing_s
        if hasattr(self, "stft_window_combo"):
            label = self.stft_window_combo.parentWidget().layout().labelForField(
                self.stft_window_combo)
            if label is not None:
                label.setText("STFT window" if window == self.simulator.stft_window_chirps
                              else f"STFT window (one burst: {window})")
        self.spectrogram_columns = int(np.clip(
            self.spectrogram_history_s / self.spectrogram_column_step_s, 10, 3000))
        self.spectrogram_buffer_db = np.full((self.spectrogram_columns, window), EMPTY_PIXEL_DB,
                                             dtype=np.float32)
        self.spectrogram_end_time_s = self.sim_time_s
        self.spectrogram_truth_history = deque(maxlen=4000)     # (time, true radial velocity)
        self.range_time_buffer_db = np.full((self.range_time_columns, radar.samples_per_chirp),
                                            EMPTY_PIXEL_DB, dtype=np.float32)
        self.range_time_has_data = False

    def _configure_plot_axes(self):
        radar = self.radar
        max_range = radar.max_range_m
        max_velocity = radar.max_velocity_mps
        range_bin = radar.range_resolution_m
        velocity_bin = radar.velocity_resolution_mps
        self.range_doppler_image.setImage(
            np.full((radar.samples_per_chirp, radar.chirps_per_frame), EMPTY_PIXEL_DB),
            autoLevels=False)
        self.range_doppler_image.setRect(QtCore.QRectF(-max_velocity - velocity_bin / 2,
                                                       -range_bin / 2, 2 * max_velocity, max_range))
        self.range_doppler_plot.setXRange(-max_velocity, max_velocity, padding=0)
        self.range_doppler_plot.setYRange(0, max_range, padding=0)
        x_m, y_m = self.simulator.bird_eye_x_m, self.simulator.bird_eye_y_m
        pixel_m = x_m[1] - x_m[0]
        self.range_azimuth_image.setImage(np.full((y_m.size, x_m.size), EMPTY_PIXEL_DB),
                                          autoLevels=False)
        self.range_azimuth_image.setRect(QtCore.QRectF(x_m[0] - pixel_m / 2, y_m[0] - pixel_m / 2,
                                                       x_m.size * pixel_m, y_m.size * pixel_m))
        self.range_azimuth_plot.setXRange(x_m[0], x_m[-1], padding=0)
        self.range_azimuth_plot.setYRange(0, y_m[-1], padding=0)
        self.spectrogram_plot.setYRange(-max_velocity, max_velocity, padding=0)
        self.range_time_plot.setYRange(0, max_range, padding=0)
        self.range_profile_plot.setXRange(0, max_range, padding=0)

        # scene background: range rings, max-range arc, beam edges
        plot_item = self.scene_plot.getPlotItem()
        for item in self.scene_background_items:
            plot_item.removeItem(item)
        self.scene_background_items = []
        ring_spacing = _nice_ring_spacing(max_range)
        arc_angles = np.radians(np.linspace(-90, 90, 181))
        ring_pen = pg.mkPen((120, 140, 160, 90), width=1)
        for ring_range in np.arange(ring_spacing, max_range + 1e-9, ring_spacing):
            ring = pg.PlotDataItem(ring_range * np.sin(arc_angles), ring_range * np.cos(arc_angles),
                                   pen=ring_pen)
            ring_label = pg.TextItem(f"{ring_range:g} m", color=(140, 160, 180), anchor=(0, 1))
            ring_label.setPos(ring_range * np.sin(np.radians(3)), ring_range * np.cos(np.radians(3)))
            self.scene_background_items += [ring, ring_label]
        max_range_arc = pg.PlotDataItem(
            max_range * np.sin(arc_angles), max_range * np.cos(arc_angles),
            pen=pg.mkPen((255, 80, 80, 140), width=1, style=Qt.PenStyle.DashLine))
        self.scene_background_items.append(max_range_arc)
        beam_half_angle = np.radians(min(radar.azimuth_beamwidth_deg / 2, 90))
        beam_pen = pg.mkPen((0, 229, 255, 110), width=1, style=Qt.PenStyle.DashLine)
        for side in (-1, 1):
            self.scene_background_items.append(pg.PlotDataItem(
                [0, max_range * np.sin(side * beam_half_angle)],
                [0, max_range * np.cos(side * beam_half_angle)], pen=beam_pen))
        for item in self.scene_background_items:
            plot_item.addItem(item)
            item.setZValue(-10)
        farthest = max([np.hypot(target.start_x_m, target.start_y_m) for target in self.targets]
                       + [10.0])
        view_range = min(max_range, 1.15 * farthest)
        self.scene_plot.setXRange(-0.75 * view_range, 0.75 * view_range, padding=0.02)
        self.scene_plot.setYRange(-0.05 * view_range, view_range, padding=0.02)
        self._update_snr_budget_curves()

    # ================================================================ targets
    def _populate_target_list(self, select=None):
        with _SignalsBlocked([self.target_list]):
            self.target_list.clear()
            for target in self.targets:
                item = QtWidgets.QListWidgetItem(f"{target.name}  —  {KIND_LABELS[target.kind]}")
                swatch = QtGui.QPixmap(12, 12)
                swatch.fill(QtGui.QColor(*target.color))
                item.setIcon(QtGui.QIcon(swatch))
                self.target_list.addItem(item)
        self._rebuild_target_graphics()
        if select is not None and self.targets:
            row = min(select, len(self.targets) - 1)
            if self.target_list.currentRow() == row:
                self._on_target_selected(row)
            else:
                self.target_list.setCurrentRow(row)
        elif not self.targets:
            self._on_target_selected(-1)
        self._on_targets_changed()

    def _rebuild_target_graphics(self):
        plot_item = self.scene_plot.getPlotItem()
        for trail, velocity_arrow, name_label in self.target_graphics:
            for item in (trail, velocity_arrow, name_label):
                plot_item.removeItem(item)
        self.target_graphics = []
        for target in self.targets:
            color = target.color
            trail = pg.PlotDataItem(pen=pg.mkPen((*color, 110), width=1.5))
            velocity_arrow = pg.PlotDataItem(pen=pg.mkPen((*color, 230), width=2))
            name_label = pg.TextItem(target.name, color=color, anchor=(-0.1, 1.1))
            for item in (trail, velocity_arrow, name_label):
                plot_item.addItem(item)
            self.target_graphics.append((trail, velocity_arrow, name_label))
            self.target_trails.setdefault(id(target), deque(maxlen=300))
        live_ids = {id(target) for target in self.targets}
        for target_id in list(self.target_trails):
            if target_id not in live_ids:
                del self.target_trails[target_id]
        self._update_snr_budget_curves()

    def _on_targets_changed(self):
        """The scene changed: refresh the comparison if it is on screen."""
        if self.main_tabs.currentIndex() == 1:
            self._refresh_comparison()

    def _selected_target(self):
        row = self.target_list.currentRow()
        return self.targets[row] if 0 <= row < len(self.targets) else None

    def _on_target_selected(self, row):
        self.simulator.spectrogram_target_index = row
        self.simulator.clear_slow_time_history()     # the gate now follows another target
        target = self._selected_target()
        self._updating_widgets = True
        has_target = target is not None
        for widget in [self.name_edit, self.kind_combo, self.motion_combo, self.rcs_model_combo,
                       *self.target_spins.values()]:
            widget.setEnabled(has_target)
        if target is not None:
            self.name_edit.setText(target.name)
            self.kind_combo.setCurrentIndex(KINDS.index(target.kind))
            self.motion_combo.setCurrentIndex(MOTIONS.index(target.motion))
            self.rcs_model_combo.setCurrentIndex(RCS_MODELS.index(target.rcs_model))
            for attr, spin in self.target_spins.items():
                spin.setValue(getattr(target, attr))
        self._updating_widgets = False
        self._update_target_form_rows()
        self.spectrogram_truth_history.clear()

    def _update_target_form_rows(self):
        """Show only the editor rows that matter for this kind of target and motion."""
        target = self._selected_target()
        if target is None:
            return
        has_rotor = target.kind in ROTOR_FIELD_LABELS
        row_visible = {
            "speed_mps": target.motion != "static",
            "patrol_length_m": target.motion == "back_and_forth",
            "turn_radius_m": target.motion == "circular",
            "rotation_rate_hz": has_rotor,
            "blade_length_m": has_rotor,
            "flapping_fraction": target.kind in ("bird", "flock"),
            "rotor_count": target.kind == "drone",
            "limb_rcs_scale": target.kind == "pedestrian",
        }
        for attr, spin in self.target_spins.items():
            self.target_form.setRowVisible(spin, row_visible.get(attr, True))
        if has_rotor:
            rate_label, length_label = ROTOR_FIELD_LABELS[target.kind]
            self.target_form.labelForField(self.target_spins["rotation_rate_hz"]).setText(rate_label)
            self.target_form.labelForField(self.target_spins["blade_length_m"]).setText(length_label)
        self.target_form.labelForField(self.target_spins["rcs_dbsm"]).setText(
            "RCS (per bird)" if target.kind == "flock" else "RCS")
        self.target_form.labelForField(self.target_spins["altitude_m"]).setText(
            "Hub height" if target.kind == "turbine" else "Altitude")

    def _on_kind_changed(self):
        if self._updating_widgets:
            return
        target = self._selected_target()
        if target is None:
            return
        new_kind = self.kind_combo.currentData()
        if new_kind != target.kind:
            # a different kind of object: start from that kind's typical size and altitude
            typical = make_preset(new_kind)
            self._updating_widgets = True
            for attr in ("rotation_rate_hz", "blade_length_m", "flapping_fraction", "rcs_dbsm",
                         "altitude_m"):
                self.target_spins[attr].setValue(getattr(typical, attr))
            self._updating_widgets = False
        self._on_target_edited()

    def _on_target_edited(self):
        if self._updating_widgets:
            return
        target = self._selected_target()
        if target is None:
            return
        motion_before = (target.motion, *[getattr(target, attr) for attr in MOTION_FIELDS])
        target.name = self.name_edit.text() or target.name
        target.kind = self.kind_combo.currentData()
        target.motion = self.motion_combo.currentData()
        target.rcs_model = self.rcs_model_combo.currentData()
        for attr, spin in self.target_spins.items():
            setattr(target, attr, float(spin.value()))
        if (target.motion, *[getattr(target, attr) for attr in MOTION_FIELDS]) != motion_before:
            target.motion_start_time_s = self.sim_time_s   # restart motion from the start point
        row = self.target_list.currentRow()
        self.target_list.item(row).setText(f"{target.name}  —  {KIND_LABELS[target.kind]}")
        self._update_target_form_rows()
        self._update_snr_budget_curves()
        self._on_targets_changed()
        if not self.playing:
            self._advance(0.0)

    def _add_library_object(self, label):
        target = LIBRARY[label](len(self.targets))
        target.motion_start_time_s = self.sim_time_s
        self.targets.append(target)
        self._populate_target_list(select=len(self.targets) - 1)

    def _add_target(self, kind):
        target = make_preset(kind, len(self.targets))
        target.motion_start_time_s = self.sim_time_s
        self.targets.append(target)
        self._populate_target_list(select=len(self.targets) - 1)

    def _duplicate_target(self):
        target = self._selected_target()
        if target is None:
            return
        duplicate = target.copy(name=target.name + " copy", start_x_m=target.start_x_m + 5.0,
                                motion_start_time_s=self.sim_time_s,
                                color=TARGET_COLORS[len(self.targets) % len(TARGET_COLORS)])
        self.targets.append(duplicate)
        self._populate_target_list(select=len(self.targets) - 1)

    def _remove_target(self):
        row = self.target_list.currentRow()
        if 0 <= row < len(self.targets):
            self.targets.pop(row)
            self._populate_target_list(select=max(row - 1, 0))

    def _load_scenario(self, scenario_name):
        self.targets[:] = make_scenario(scenario_name)
        for target in self.targets:
            target.motion_start_time_s = self.sim_time_s
        self.target_trails.clear()
        self._populate_target_list(select=0)
        self._configure_plot_axes()

    def _on_scene_click(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return
        view_box = self.scene_plot.getPlotItem().vb
        if not view_box.sceneBoundingRect().contains(event.scenePos()):
            return
        clicked = view_box.mapSceneToView(event.scenePos())
        click_x, click_y = clicked.x(), clicked.y()
        (view_left, view_right), _ = view_box.viewRange()
        nearest_index, nearest_distance = None, 0.03 * (view_right - view_left)
        for index, target in enumerate(self.targets):
            position, _, _ = target.body_state(self.sim_time_s)
            distance = np.hypot(position[0, 0] - click_x, position[0, 1] - click_y)
            if distance < nearest_distance:
                nearest_index, nearest_distance = index, distance
        if nearest_index is not None:             # clicked on a target: select it
            self.target_list.setCurrentRow(nearest_index)
            return
        target = self._selected_target()          # clicked elsewhere: move the selected target
        if target is None:
            return
        self._updating_widgets = True
        self.target_spins["start_x_m"].setValue(round(click_x, 1))
        self.target_spins["start_y_m"].setValue(round(click_y, 1))
        self._updating_widgets = False
        self.target_trails.get(id(target), deque()).clear()
        self._on_target_edited()

    # ============================================================ radar params
    def _read_datasheet_widgets(self) -> RadarSpec:
        values = {attr: float(spin.value()) for attr, spin in self.datasheet_spins.items()}
        return RadarSpec(name=self.datasheet_name_edit.text() or "Custom radar",
                         num_tx_antennas=int(self.tx_antenna_spin.value()),
                         num_rx_antennas=int(self.rx_antenna_spin.value()), **values)

    def _fill_datasheet_widgets(self, spec: RadarSpec):
        widgets = list(self.datasheet_spins.values()) + [self.tx_antenna_spin,
                                                         self.rx_antenna_spin,
                                                         self.datasheet_name_edit]
        with _SignalsBlocked(widgets):
            self.datasheet_name_edit.setText(spec.name)
            for attr, spin in self.datasheet_spins.items():
                spin.setValue(getattr(spec, attr))
            self.tx_antenna_spin.setValue(int(spec.num_tx_antennas))
            self.rx_antenna_spin.setValue(int(spec.num_rx_antennas))
        self._update_speed_kmh_hint()

    def _fill_engineering_widgets(self):
        with _SignalsBlocked([widget for widget, _ in self.engineering_widgets.values()]):
            for attr, (widget, to_si) in self.engineering_widgets.items():
                value = getattr(self.radar, attr)
                if isinstance(widget, QtWidgets.QComboBox):
                    widget.setCurrentIndex(max(widget.findData(int(value)), 0))
                elif to_si is None:
                    widget.setValue(int(value))
                else:
                    widget.setValue(value / to_si)

    def _update_speed_kmh_hint(self):
        speed = self.datasheet_spins["max_speed_mps"].value()
        self.speed_kmh_hint.setText(f"<i>Max speed {speed:.1f} m/s = {speed * 3.6:.0f} km/h</i>")

    def _on_example_chosen(self, index):
        if index <= 0:
            return
        self._fill_datasheet_widgets(EXAMPLE_SPECS[index - 1].copy())
        self._apply_datasheet()
        with _SignalsBlocked([self.example_combo]):
            self.example_combo.setCurrentIndex(0)

    def _apply_datasheet(self):
        """Datasheet tab changed: convert it to FMCW parameters and apply them."""
        self._datasheet_apply_timer.stop()
        converted, notes = spec_to_params(self._read_datasheet_widgets())
        for param in dataclasses.fields(RadarParams):    # copy into the shared object
            setattr(self.radar, param.name, getattr(converted, param.name))
        self._fill_engineering_widgets()
        self.datasheet_notes_label.setText(
            "".join(f"<p style='color:#ffb347'>⚠ {note}</p>" for note in notes))
        self._on_radar_changed()

    def _apply_engineering_params(self):
        """Engineering tab changed: apply it and show what it means as a datasheet."""
        for attr, (widget, to_si) in self.engineering_widgets.items():
            if isinstance(widget, QtWidgets.QComboBox):
                value = int(widget.currentData())
            elif to_si is None:
                value = int(widget.value())
            else:
                value = float(widget.value()) * to_si
            setattr(self.radar, attr, value)
        previous = self._read_datasheet_widgets()
        # a datasheet states clear-weather performance
        clear_weather = dataclasses.replace(self.radar, atmospheric_absorption=True,
                                            rain_rate_mm_per_h=0.0)
        self._fill_datasheet_widgets(params_to_spec(clear_weather, previous.name,
                                                    previous.price_usd,
                                                    previous.reference_rcs_dbsm))
        self.datasheet_notes_label.setText("")
        self._on_radar_changed()

    def _on_radar_changed(self):
        self._apply_environment(self.radar)
        self.simulator.reconfigure()
        self._on_false_alarm_rate_changed()          # the threshold depends on the channels
        self._reset_display_buffers()
        self._configure_plot_axes()
        self._update_capabilities_label()
        self._update_frame_timer_interval()
        self._advance(0.0)

    def _update_capabilities_label(self):
        radar = self.radar

        def detects_to(rcs_dbsm):
            return detection_range_m(radar, 10 ** (rcs_dbsm / 10))

        rows = [
            ("Range resolution", f"{radar.range_resolution_m:.3f} m"),
            ("Max range (instrumented)", f"{radar.max_range_m:.1f} m"),
            ("Detects a car (10 dBsm) to", f"{detects_to(10):.0f} m"),
            ("Detects a person (0 dBsm) to", f"{detects_to(0):.0f} m"),
            ("Detects a small drone (−15 dBsm) to", f"{detects_to(-15):.0f} m"),
            ("Detects a bird (−20 dBsm) to", f"{detects_to(-20):.0f} m"),
            ("Velocity resolution", f"{radar.velocity_resolution_mps:.3f} m/s"),
            ("Max velocity", f"± {radar.max_velocity_mps:.2f} m/s "
                             f"({radar.max_velocity_mps * 3.6:.0f} km/h)"),
            ("Angle resolution", f"≈ {radar.angle_resolution_deg:.1f}°"),
            ("Wavelength", f"{radar.wavelength_m * 1e3:.2f} mm"),
            ("Chirp: B / T", f"{radar.bandwidth_hz / 1e6:.0f} MHz / "
                             f"{radar.chirp_duration_s * 1e6:.1f} µs"),
            ("ADC rate (complex)", f"{radar.adc_sample_rate_hz / 1e6:.2f} MS/s"),
            ("Frame", f"{radar.samples_per_chirp} samples × {radar.chirps_per_frame} chirps × "
                      f"{radar.num_rx_channels} rx, "
                      f"{radar.chirping_time_per_frame_s * 1e3:.1f} ms "
                      f"({radar.duty_cycle * 100:.0f}% duty)"),
            ("Equivalent Tx power", f"{radar.tx_power_dbm:.1f} dBm"),
        ]
        html = ("<b>What this radar can do</b> (detection = boresight, "
                f"detected {DETECTION_PD:.0%} of the time, false-alarm rate {FALSE_ALARM_RATE:.0e}, "
                f"fluctuating target):<table cellspacing=1>"
                + "".join(f"<tr><td>{name}:&nbsp;</td><td><b>{value}</b></td></tr>"
                          for name, value in rows) + "</table>")
        for warning in radar.validate():
            html += f"<p style='color:#ff6060'>⚠ {warning}</p>"
        cube_cells = radar.samples_per_chirp * radar.chirps_per_frame * radar.num_rx_channels
        if cube_cells > 1_000_000:
            html += ("<p style='color:#ffb347'>⚠ Large radar frame: the live simulation will "
                     "update slowly with these settings (the comparison tab is not affected).</p>")
        self.capabilities_label.setText(html)

    def _time_per_frame_s(self):
        return self.radar.frame_period_s * self.sim_speed_spin.value()

    def _update_frame_timer_interval(self):
        if hasattr(self, "frame_timer"):
            self.frame_timer.setInterval(max(15, int(self.radar.frame_period_s * 1000)))

    # ============================================================== comparison
    def _on_main_tab_changed(self, index):
        if index == 1:
            self._refresh_comparison()

    def _add_current_radar_to_comparison(self):
        self.candidate_specs.append(self._read_datasheet_widgets())
        self._selected_candidate_column = len(self.candidate_specs) - 1
        if self.main_tabs.currentIndex() == 1:
            self._refresh_comparison()
        else:
            self.main_tabs.setCurrentIndex(1)       # switching tabs refreshes it

    def _select_candidate(self, column):
        self._selected_candidate_column = column
        names = [spec.name for spec, _, _, _ in self._compare_results]
        self.compare_table.setHorizontalHeaderLabels(
            [f"▶ {name} ◀" if index == column else name for index, name in enumerate(names)])
        self._show_candidate_details(column)

    def _remove_selected_candidate(self):
        column = self._selected_candidate_column
        if 0 <= column < len(self.candidate_specs):
            self.candidate_specs.pop(column)
            self._selected_candidate_column = -1
            self._refresh_comparison()

    def _reset_candidates(self):
        self.candidate_specs = [spec.copy() for spec in EXAMPLE_SPECS]
        self._selected_candidate_column = -1
        self._refresh_comparison()

    def _load_selected_candidate(self):
        column = self._selected_candidate_column
        if 0 <= column < len(self.candidate_specs):
            self._fill_datasheet_widgets(self.candidate_specs[column].copy())
            self._apply_datasheet()
            self.radar_tabs.setCurrentIndex(0)
            self.main_tabs.setCurrentIndex(0)

    def _refresh_comparison(self):
        QtWidgets.QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            duration_s = float(self.compare_duration_spin.value())
            self._compare_results = []
            for spec in self.candidate_specs:
                candidate_radar, notes = spec_to_params(spec)
                self._apply_environment(candidate_radar)
                self._compare_results.append(
                    (spec, candidate_radar, notes,
                     evaluate(candidate_radar, self.targets, duration_s)))
            self._fill_comparison_table()
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

    def _fill_comparison_table(self):
        results = self._compare_results
        table_rows: list[tuple[str, list[tuple[str, str]], bool]] = []   # label, cells, is_header

        def radar_row(label, describe):
            table_rows.append((label, [describe(spec, radar) for spec, radar, _, _ in results],
                               False))

        def overall_cell(evaluations):
            if not evaluations:
                return "no targets", NA
            num_good = sum(e.verdict == GOOD for e in evaluations)
            num_poor = sum(e.verdict == POOR for e in evaluations)
            status = (GOOD if num_good == len(evaluations)
                      else POOR if num_poor > len(evaluations) / 2 else MARGINAL)
            return f"{num_good} of {len(evaluations)} targets handled well", status

        table_rows.append(("OVERALL", [overall_cell(evaluations)
                                       for _, _, _, evaluations in results], False))
        radar_row("Price", lambda spec, radar: (
            f"${spec.price_usd:,.0f}" if spec.price_usd else "—", NA))
        radar_row("Frequency band", lambda spec, radar: (f"{spec.frequency_ghz:g} GHz", NA))
        radar_row("Range resolution", lambda spec, radar: (
            f"{radar.range_resolution_m:.2f} m", NA))
        radar_row("Max range (instrumented)", lambda spec, radar: (
            f"{radar.max_range_m:.0f} m", NA))
        radar_row("Max speed", lambda spec, radar: (
            f"±{radar.max_velocity_mps:.1f} m/s ({radar.max_velocity_mps * 3.6:.0f} km/h)", NA))
        radar_row("Speed resolution", lambda spec, radar: (
            f"{radar.velocity_resolution_mps:.2f} m/s", NA))
        radar_row("Field of view (h × v)", lambda spec, radar: (
            f"{radar.azimuth_beamwidth_deg:.0f}° × {radar.elevation_beamwidth_deg:.0f}°", NA))
        radar_row("Angle resolution", lambda spec, radar: (
            f"≈ {radar.angle_resolution_deg:.0f}° ({radar.num_rx_channels} channels)", NA))
        radar_row("Update rate", lambda spec, radar: (f"{1 / radar.frame_period_s:.0f} Hz", NA))

        for target_index, target in enumerate(self.targets):
            table_rows.append((f"{target.name}  ({KIND_LABELS[target.kind].split(' (')[0]})",
                               [], True))

            def target_row(label, describe, target_index=target_index):
                cells = [describe(evaluations[target_index], radar)
                         for _, radar, _, evaluations in results]
                table_rows.append((label, cells, False))

            target_row("   Verdict", lambda e, radar: (
                f"{STATUS_ICON[e.verdict]} {e.verdict}"
                + (f": {e.reasons[0]}" if e.reasons and e.verdict != GOOD else ""), e.verdict))
            target_row("   Detected", lambda e, radar: (
                f"{e.detected_fraction:.0%} of the time",
                GOOD if e.detected_fraction >= 0.9
                else MARGINAL if e.detected_fraction >= 0.5 else POOR))
            target_row("   Detection range for its size", lambda e, radar: (
                f"{e.detection_range_m:.0f} m  (target is at {e.min_range_m:.0f}–"
                f"{e.max_range_m:.0f} m)",
                GOOD if e.detection_range_m >= e.max_range_m
                else MARGINAL if e.detection_range_m >= e.min_range_m else POOR))
            target_row("   Inside field of view (angle)", lambda e, radar: (
                f"{e.in_fov_fraction:.0%} of the time"
                + (" (still seen at the beam edge)"
                   if e.detected_fraction > e.in_fov_fraction + 0.1 else ""),
                GOOD if e.in_fov_fraction >= 0.9
                else MARGINAL if e.in_fov_fraction >= 0.5 or e.detected_fraction >= 0.9
                else POOR))
            target_row("   Speed measured correctly", lambda e, radar: (
                f"yes (up to {e.max_radial_speed_mps:.1f} m/s)" if e.speed_measured_ok
                else f"no: {e.max_radial_speed_mps:.1f} m/s > ±{radar.max_velocity_mps:.1f}",
                GOOD if e.speed_measured_ok else POOR))
            target_row("   Moving parts visible (bird vs drone)", lambda e, radar: (
                "n/a (no moving parts)" if e.micro_doppler_rating == NA else
                f"{e.micro_doppler_rating}: spread {e.micro_doppler_spread_mps:.1f} m/s = "
                f"{e.micro_doppler_spread_mps / radar.velocity_resolution_mps:.0f} speed bins"
                + (" (aliased)" if e.fastest_part_speed_mps > radar.max_velocity_mps else ""),
                e.micro_doppler_rating))
            target_row("   Separated from other targets", lambda e, radar: (
                f"{1 - e.merged_fraction:.0%} of the time",
                GOOD if e.merged_fraction <= 0.05
                else MARGINAL if e.merged_fraction <= 0.3 else POOR))

        table = self.compare_table
        table.clear()
        table.clearSpans()
        table.setColumnCount(len(results))
        table.setRowCount(len(table_rows))
        table.setHorizontalHeaderLabels([spec.name for spec, _, _, _ in results])
        table.setVerticalHeaderLabels([label for label, _, _ in table_rows])
        bold = QtGui.QFont()
        bold.setBold(True)
        for row, (label, cells, is_header) in enumerate(table_rows):
            if is_header:
                table.setSpan(row, 0, 1, max(len(results), 1))
                item = QtWidgets.QTableWidgetItem(label)
                item.setFont(bold)
                item.setBackground(QtGui.QColor("#2a3340"))
                table.setItem(row, 0, item)
                table.verticalHeaderItem(row).setText("")
                continue
            for column, (text, status) in enumerate(cells):
                item = QtWidgets.QTableWidgetItem(text)
                item.setBackground(QtGui.QColor(STATUS_BACKGROUND[status]))
                item.setForeground(QtGui.QColor("#e6edf3"))
                if label == "OVERALL":
                    item.setFont(bold)
                table.setItem(row, column, item)
        selected = self._selected_candidate_column
        self._select_candidate(selected if selected < len(results) else -1)

    def _show_candidate_details(self, column):
        if not 0 <= column < len(self._compare_results):
            self.compare_details_label.setText(
                "<i>Click a column to see why a radar got its score.</i>")
            return
        spec, _, notes, evaluations = self._compare_results[column]
        html = f"<b>{spec.name}</b><br>"
        for note in notes:
            html += f"<span style='color:#ffb347'>⚠ {note}</span><br>"
        verdict_color = {GOOD: "#5be37a", MARGINAL: "#ffb347", POOR: "#ff6b6b"}
        for evaluation in evaluations:
            why = ("; ".join(evaluation.reasons) if evaluation.reasons
                   else "detected reliably with correct speed")
            html += (f"<span style='color:{verdict_color[evaluation.verdict]}'>"
                     f"{STATUS_ICON[evaluation.verdict]} <b>{evaluation.name}</b></span>: {why}.<br>")
        self.compare_details_label.setText(html)

    # ============================================================== display
    def _on_gate_mode_changed(self):
        self.simulator.spectrogram_gate_mode = self.gate_mode_combo.currentData()
        self.simulator.clear_slow_time_history()

    def _on_wav2vec2_clicked(self):
        if self._wav2vec2_worker is not None and self._wav2vec2_worker.isRunning():
            return
        prf_hz = self.radar.chirp_repetition_freq_hz
        slow_time, start_s = self.simulator.recent_slow_time(self.wav2vec2_seconds_spin.value())
        if slow_time.size < 0.3 * self.simulator.slow_time_sample_rate_hz:
            self.status_label.setText(
                "<span style='color:#ffb347'>Not enough signal for wav2vec2 yet: let the "
                "simulation run for a moment (the kept signal restarts when the gated target "
                "changes).</span>")
            return
        target = self._selected_target()
        if self.simulator.spectrogram_gate_mode == "target" and target is not None:
            self._wav2vec2_source_text = f"range gate on {target.name}"
        else:
            self._wav2vec2_source_text = "all ranges"
        if self.simulator.mti_enabled:     # same clutter removal as the live spectrogram
            slow_time = wav2vec2_analysis.remove_static_returns(
                slow_time, self.simulator.effective_stft_window)
            self._wav2vec2_source_text += ", static clutter removed"
        self.wav2vec2_button.setEnabled(False)
        self.wav2vec2_button.setText("Running wav2vec2…")
        self._wav2vec2_wavelength_m = self.radar.wavelength_m
        worker = _Wav2Vec2Worker(slow_time, start_s, prf_hz, self)
        worker.succeeded.connect(self._on_wav2vec2_done)
        worker.failed.connect(self._on_wav2vec2_failed)
        worker.finished.connect(self._restore_wav2vec2_button)
        self._wav2vec2_worker = worker
        worker.start()

    def _on_wav2vec2_done(self, result):
        window = Wav2Vec2Window(result, self._wav2vec2_source_text, self._wav2vec2_wavelength_m,
                                self.color_map)
        window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        window.destroyed.connect(lambda *_: self._wav2vec2_windows.remove(window)
                                 if window in self._wav2vec2_windows else None)
        self._wav2vec2_windows.append(window)
        window.show()

    def _on_wav2vec2_failed(self, message):
        self.status_label.setText(f"<span style='color:#ff6060'>{message}</span>")

    def _restore_wav2vec2_button(self):
        self.wav2vec2_button.setEnabled(True)
        self.wav2vec2_button.setText("Analyse with wav2vec2…")

    def _on_stft_window_changed(self):
        self.simulator.stft_window_chirps = int(self.stft_window_combo.currentData())
        self.simulator.stft_hop_chirps = self.simulator.stft_window_chirps // 2
        self.simulator.reconfigure()
        self._reset_display_buffers()
        self._configure_plot_axes()
        self._update_capabilities_label()

    def _on_spectrogram_history_changed(self, seconds):
        self.spectrogram_history_s = float(seconds)
        self._reset_display_buffers()

    def _on_color_map_changed(self, name):
        self.color_map = pg.colormap.get(name)
        for colorbar in (self.range_doppler_colorbar, self.range_azimuth_colorbar,
                         self.spectrogram_colorbar, self.range_time_colorbar):
            colorbar.setColorMap(self.color_map)
        if hasattr(self, "recording_view"):
            self.recording_view.set_color_map(name)

    def _update_snr_budget_curves(self):
        if not hasattr(self, "snr_budget_plot"):
            return
        radar = self.radar
        for curve in self.snr_budget_curves:
            self.snr_budget_plot.removeItem(curve)
        self.snr_budget_curves = []
        legend = self.snr_budget_plot.getPlotItem().legend
        if legend is not None:
            legend.clear()
        ranges_m = np.linspace(max(radar.range_resolution_m, 0.5), radar.max_range_m, 400)
        for target in self.targets:
            rcs_m2 = target.total_rcs_m2()
            snr = radar.snr_per_sample(ranges_m, rcs_m2) * radar.map_snr_gain
            curve = self.snr_budget_plot.plot(
                ranges_m, 10 * np.log10(snr), pen=pg.mkPen(target.color, width=1.5),
                name=f"{target.name} ({10 * np.log10(rcs_m2):.0f} dBsm, boresight)")
            self.snr_budget_curves.append(curve)
        self.snr_budget_plot.setXRange(0, radar.max_range_m, padding=0)

    # ============================================================== main loop
    def _toggle_play(self):
        self.playing = not self.playing
        self.play_button.setText("Pause" if self.playing else "Play")

    def _reset(self):
        self.sim_time_s = 0.0
        for target in self.targets:
            target.motion_start_time_s = 0.0
        self.simulator.reset()
        self._reset_display_buffers()
        for trail in self.target_trails.values():
            trail.clear()
        self._advance(0.0)

    def _on_frame_timer(self):
        if self.playing and self.main_tabs.currentIndex() == 0:
            self._advance(self._time_per_frame_s())

    def _advance(self, step_s):
        """Move simulation time forward by step_s, simulate one frame and draw it."""
        self.sim_time_s += step_s
        try:
            frame = self.simulator.step(self.sim_time_s)
        except Exception as error:          # keep the GUI alive on bad parameter combos
            self.status_label.setText(
                f"<span style='color:#ff6060'>Simulation error: {error}</span>")
            return
        self._draw_frame(frame, time_advanced=step_s > 0)
        self._frame_wall_times.append(time.perf_counter())

    def _draw_frame(self, frame, time_advanced=True):
        radar = self.radar
        show_truth = self.truth_overlay_checkbox.isChecked()
        selected_index = self.target_list.currentRow()
        max_velocity = radar.max_velocity_mps
        detections = frame.detections

        # ---- scene
        markers = []
        for index, (target, truth) in enumerate(zip(self.targets, frame.truth)):
            now_and_in_1s, _, _ = target.body_state(np.array([self.sim_time_s,
                                                              self.sim_time_s + 1.0]))
            trail, velocity_arrow, name_label = self.target_graphics[index]
            history = self.target_trails.setdefault(id(target), deque(maxlen=300))
            if time_advanced:
                history.append((truth.x_m, truth.y_m))
            if self.trails_checkbox.isChecked() and len(history) > 1:
                points = np.asarray(history)
                trail.setData(points[:, 0], points[:, 1])
            else:
                trail.setData([], [])
            velocity_arrow.setData(now_and_in_1s[:, 0], now_and_in_1s[:, 1])  # where it is in 1 s
            name_label.setPos(truth.x_m, truth.y_m)
            name_label.setText(f"{target.name} ↑{truth.z_m:.0f} m" if truth.z_m >= 1.0
                               else target.name)
            is_selected = index == selected_index
            markers.append(dict(pos=(truth.x_m, truth.y_m), symbol=KIND_SYMBOL[target.kind],
                                size=16 if is_selected else 12, brush=pg.mkBrush(*target.color),
                                pen=pg.mkPen("w", width=2) if is_selected else pg.mkPen(None)))
        self.scene_target_markers.setData(markers)
        self.scene_detection_markers.setData([d.x_m for d in detections],
                                             [d.y_m for d in detections])

        gate_on_target = (self.simulator.spectrogram_gate_mode == "target"
                          and 0 <= selected_index < len(frame.truth))
        if gate_on_target:
            # the gate is in slant range: draw it at the matching ground range
            truth = frame.truth[selected_index]
            half_width = max(self.simulator.spectrogram_gate_width_m / 2, radar.range_resolution_m)
            arc_angles = np.radians(np.linspace(-90, 90, 121))
            for arc, slant in zip(self.range_gate_arcs,
                                  (truth.range_m - half_width, truth.range_m + half_width)):
                ground = np.sqrt(max(slant * slant - truth.z_m * truth.z_m, 0.0))
                arc.setData(ground * np.sin(arc_angles), ground * np.cos(arc_angles))
        else:
            for arc in self.range_gate_arcs:
                arc.setData([], [])

        # ---- range-Doppler map
        self.range_doppler_image.setImage(frame.range_doppler_db, autoLevels=False)
        self.range_doppler_detections.setData([d.velocity_mps for d in detections],
                                              [d.range_m for d in detections])
        if show_truth:
            self.range_doppler_truth_markers.setData(
                _wrap_velocity([truth.radial_velocity_mps for truth in frame.truth], max_velocity),
                [truth.range_m for truth in frame.truth],
                pen=[pg.mkPen(target.color, width=1.5) for target in self.targets])
        else:
            self.range_doppler_truth_markers.setData([], [])

        # ---- range-azimuth map
        self.range_azimuth_image.setImage(frame.range_azimuth_db, autoLevels=False)
        self.range_azimuth_detections.setData([d.x_m for d in detections],
                                              [d.y_m for d in detections])

        # ---- spectrogram (scrolling buffer of STFT columns)
        new_columns = frame.spectrogram_columns_db
        if new_columns.shape[0]:
            count = min(new_columns.shape[0], self.spectrogram_columns)
            self.spectrogram_buffer_db = np.roll(self.spectrogram_buffer_db, -count, axis=0)
            self.spectrogram_buffer_db[-count:] = new_columns[-count:]
            self.spectrogram_end_time_s = float(frame.spectrogram_column_times_s[-1])
        end_s, column_step_s = self.spectrogram_end_time_s, self.spectrogram_column_step_s
        self.spectrogram_image.setImage(self.spectrogram_buffer_db.T, autoLevels=False)
        self.spectrogram_image.setRect(QtCore.QRectF(
            end_s - (self.spectrogram_columns - 0.5) * column_step_s, -max_velocity,
            self.spectrogram_columns * column_step_s, 2 * max_velocity))
        self.spectrogram_plot.setXRange(end_s - self.spectrogram_columns * column_step_s, end_s,
                                        padding=0)
        if 0 <= selected_index < len(frame.truth):
            name = self.targets[selected_index].name
            gate_text = (f"range gate on {name} (±{self.simulator.spectrogram_gate_width_m / 2:g} m)"
                         if self.simulator.spectrogram_gate_mode == "target" else "all ranges")
            self.spectrogram_plot.setTitle(f"Micro-Doppler spectrogram — {gate_text}")
            if time_advanced:
                self.spectrogram_truth_history.append(
                    (self.sim_time_s, frame.truth[selected_index].radial_velocity_mps))
        if show_truth and len(self.spectrogram_truth_history) > 1:
            history = np.asarray(self.spectrogram_truth_history)
            self.spectrogram_truth_line.setData(history[:, 0],
                                                _wrap_velocity(history[:, 1], max_velocity),
                                                connect="finite")
        else:
            self.spectrogram_truth_line.setData([], [])

        # ---- range-time intensity (one column per frame)
        if time_advanced or not self.range_time_has_data:
            self.range_time_buffer_db = np.roll(self.range_time_buffer_db, -1, axis=0)
            self.range_time_buffer_db[-1] = frame.range_profile_db
            self.range_time_has_data = True
        frame_step_s = self._time_per_frame_s()
        self.range_time_image.setImage(self.range_time_buffer_db.T, autoLevels=False)
        self.range_time_image.setRect(QtCore.QRectF(
            self.sim_time_s - (self.range_time_columns - 0.5) * frame_step_s,
            -radar.range_resolution_m / 2, self.range_time_columns * frame_step_s,
            radar.max_range_m))
        self.range_time_plot.setXRange(self.sim_time_s - self.range_time_columns * frame_step_s,
                                       self.sim_time_s, padding=0)

        # ---- line plots (only the visible tab is updated)
        visible_tab = self.analysis_tabs.currentIndex()
        if visible_tab == 1:
            self.range_profile_curve.setData(radar.range_bin_centers_m(), frame.range_profile_db)
        elif visible_tab == 2:
            fast_time_us = np.arange(radar.samples_per_chirp) / radar.adc_sample_rate_hz * 1e6
            self.if_i_curve.setData(fast_time_us, frame.if_samples.real)
            self.if_q_curve.setData(fast_time_us, frame.if_samples.imag)
        elif visible_tab == 3:
            self.snr_threshold_line.setValue(self.simulator.cfar_threshold_db)
            self.snr_target_markers.setData(
                [truth.range_m for truth in frame.truth],
                [truth.snr_db if np.isfinite(truth.snr_db) else -50 for truth in frame.truth],
                brush=[pg.mkBrush(target.color) for target in self.targets], pen=None)

        self._update_truth_table(frame)
        self._update_verdict(frame)
        frames_per_second = 0.0
        if len(self._frame_wall_times) > 2:
            frames_per_second = (len(self._frame_wall_times) - 1) / max(
                self._frame_wall_times[-1] - self._frame_wall_times[0], 1e-6)
        num_detections = len(detections) if self.simulator.cfar_enabled else 0
        self.status_label.setText(
            f"Sim time <b>{self.sim_time_s:7.2f} s</b> &nbsp;|&nbsp; display "
            f"{frames_per_second:4.1f} fps &nbsp;|&nbsp; CFAR detections: <b>{num_detections}</b>"
            f" &nbsp;|&nbsp; "
            f"{'MTI on (static returns removed)' if self.simulator.mti_enabled else 'MTI off'}")

    def _update_verdict(self, frame):
        """Banner: is the drone (or the selected target) detected right now?"""
        if not frame.truth:
            self.verdict_label.setText("Add a target to see whether the radar detects it.")
            self.verdict_label.setStyleSheet(self.verdict_label.styleSheet().split("QLabel")[0]
                                             + "QLabel { font-size: 15pt; padding: 6px 10px; }")
            return
        drones = [i for i, t in enumerate(self.targets) if t.kind in ("drone", "fixed_wing")]
        selected = self.target_list.currentRow()
        index = drones[0] if drones and selected not in drones else max(selected, 0)
        index = min(index, len(frame.truth) - 1)
        truth = frame.truth[index]
        recent = self._recent_detections.setdefault(truth.name, deque(maxlen=40))
        recent.append(bool(truth.detected and self.simulator.cfar_enabled))
        text = detection_verdict(truth, self.radar, list(recent),
                                 self.simulator.cfar_threshold_db)
        colour = "#1d4a2c" if truth.detected else "#5e1f22"
        self.verdict_label.setStyleSheet(
            "QLabel { font-size: 15pt; padding: 6px 10px; border-radius: 6px; "
            f"background: {colour}; color: white; }}")
        self.verdict_label.setText(text)

    def _update_truth_table(self, frame):
        radar = self.radar
        table = self.truth_table
        if table.rowCount() != len(frame.truth):
            table.setRowCount(len(frame.truth))
            for row in range(len(frame.truth)):
                for column in range(table.columnCount()):
                    table.setItem(row, column, QtWidgets.QTableWidgetItem())
        normal = QtGui.QColor("#c9d1d9")
        warning = QtGui.QColor("#ffb347")
        for row, (target, truth) in enumerate(zip(self.targets, frame.truth)):
            in_range = truth.range_m < radar.max_range_m
            texts = [truth.name, KIND_LABELS[target.kind].split(" (")[0], f"{truth.range_m:.1f}",
                     f"{truth.radial_velocity_mps:+.2f}", f"{truth.azimuth_deg:+.1f}",
                     f"{truth.elevation_deg:+.1f}",
                     f"{truth.x_m:.1f}, {truth.y_m:.1f}, {truth.z_m:.1f}",
                     f"{truth.snr_db:.1f}" if np.isfinite(truth.snr_db) else "beyond max range",
                     ("✔ yes" if truth.detected else "✘ no")
                     if self.simulator.cfar_enabled else "—"]
            colors = [QtGui.QColor(*target.color), normal,
                      normal if in_range else QtGui.QColor("#ff6b6b"),
                      warning if abs(truth.radial_velocity_mps) > radar.max_velocity_mps else normal,
                      warning if abs(truth.azimuth_deg) > radar.azimuth_beamwidth_deg / 2 else normal,
                      warning if abs(truth.elevation_deg) > radar.elevation_beamwidth_deg / 2
                      else normal,
                      normal, normal,
                      QtGui.QColor("#5be37a" if truth.detected else "#ff6b6b")]
            for column, (text, color) in enumerate(zip(texts, colors)):
                item = table.item(row, column)
                item.setText(text)
                item.setForeground(color)


def detection_verdict(truth, radar, recent, threshold_db):
    """One plain sentence: is this target detected, and why (not)?"""
    seen = 100 * np.mean(recent) if recent else 0.0
    where = (f"{truth.range_m:.0f} m away, {abs(truth.radial_velocity_mps):.1f} m/s "
             f"{'away' if truth.radial_velocity_mps > 0 else 'toward the radar'}")
    history = f" · detected in {seen:.0f} % of the last {len(recent)} frames"
    if truth.detected:
        return (f"✔ {truth.name} DETECTED — {where}, signal {truth.snr_db:.0f} dB above "
                f"the noise{history}")
    if not np.isfinite(truth.snr_db) or truth.range_m >= radar.max_range_m:
        why = f"beyond the radar's {radar.max_range_m:.0f} m maximum range"
    elif (abs(truth.azimuth_deg) > radar.azimuth_beamwidth_deg / 2
          or abs(truth.elevation_deg - radar.beam_tilt_deg) > radar.elevation_beamwidth_deg / 2):
        why = "outside the radar's field of view"
    elif truth.snr_db < threshold_db + 3.0:
        why = f"too weak: signal {truth.snr_db:.0f} dB, the detector needs ≈{threshold_db:.0f} dB"
    else:
        why = "masked right now (slow, near clutter, or a fading echo)"
    return f"✘ {truth.name} NOT DETECTED — {where}; {why}{history}"


def apply_dark_theme(app):
    app.setStyle("Fusion")
    palette = QtGui.QPalette()
    for role, color in [(QtGui.QPalette.ColorRole.Window, "#161b22"),
                        (QtGui.QPalette.ColorRole.WindowText, "#c9d1d9"),
                        (QtGui.QPalette.ColorRole.Base, "#0d1117"),
                        (QtGui.QPalette.ColorRole.AlternateBase, "#161b22"),
                        (QtGui.QPalette.ColorRole.Text, "#c9d1d9"),
                        (QtGui.QPalette.ColorRole.Button, "#21262d"),
                        (QtGui.QPalette.ColorRole.ButtonText, "#c9d1d9"),
                        (QtGui.QPalette.ColorRole.Highlight, "#1f6feb"),
                        (QtGui.QPalette.ColorRole.HighlightedText, "#ffffff"),
                        (QtGui.QPalette.ColorRole.ToolTipBase, "#161b22"),
                        (QtGui.QPalette.ColorRole.ToolTipText, "#c9d1d9")]:
        palette.setColor(role, QtGui.QColor(color))
    app.setPalette(palette)


def main():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    apply_dark_theme(app)
    window = RadarWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())

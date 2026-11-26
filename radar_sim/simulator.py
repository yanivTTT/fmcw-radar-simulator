"""FMCW radar signal simulation and processing chain.

Per frame:
    scatterers (3-D) -> range spectrum per (rx channel, chirp), synthesised directly from
    the exact DFT of each windowed beat tone (equivalent to IF samples + range FFT) + noise
    -> [static clutter removal] -> Doppler FFT -> range-Doppler map
    -> CA-CFAR detections -> angle estimate per detection (Bartlett beamformer)
    -> range-azimuth map (spatial covariance + beamforming)

Continuously (independent of frames):
    slow-time signal at PRF = 1/chirp duration inside a range gate -> STFT
    -> micro-Doppler spectrogram.

All power maps are normalised so that the thermal noise floor sits at 0 dB.

Array shapes use these letters:
    K = rx channels, M = chirps per frame, N = samples per chirp (= range bins),
    S = scatterers, T = time samples, A = angles in the beamforming grid.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np

from .config import SPEED_OF_LIGHT, RadarParams
from . import hardware
from .detection import threshold_for_pfa
from .environment import GROUND_TYPES, VegetationModel, distributed_clutter, multipath_paths
from .targets import Target

_TINY = 1e-12                  # keeps log10 away from zero
MIGRATION_STEP_BINS = 0.05     # range-bin update blocks: echoes move < 0.05 bin per block
MIN_MIGRATION_BLOCK_CHIRPS = 4
KERNEL_HALF_WIDTH_BINS = 12    # range bins kept each side of a target (Hann sidelobes < -70 dB)
GATE_MARGIN_M = 30.0           # targets whose body is farther than this outside the gate are skipped
MAX_PHASE_NOISE_SKIRTS = 24   # strongest echoes that get a phase-noise skirt
NEGLIGIBLE_ENERGY = 1e-3      # frame energy (noise floor = 1) below which a scatterer is skipped


def _hann_window_dft(bin_offset, num_bins):
    """DFT of a periodic-Hann-windowed complex tone, `bin_offset` bins away from the tone.

    sum_n w_n exp(j 2 pi bin_offset n / N), with w_n = 0.5 - 0.5 cos(2 pi n / N).
    The Hann window is three complex exponentials, so this is three Dirichlet kernels.
    """
    def dirichlet_kernel(offset):
        denominator = np.sin(np.pi * offset / num_bins)
        at_peak = np.abs(denominator) < 1e-9
        ratio = np.sin(np.pi * offset) / np.where(at_peak, 1.0, denominator)
        return (np.where(at_peak, float(num_bins), ratio)
                * np.exp(1j * np.pi * offset * (num_bins - 1) / num_bins))
    return (0.5 * dirichlet_kernel(bin_offset) - 0.25 * dirichlet_kernel(bin_offset + 1)
            - 0.25 * dirichlet_kernel(bin_offset - 1))


def _power(values):
    """|x|^2 (cheaper than np.abs(x) ** 2)."""
    return values.real * values.real + values.imag * values.imag


def _slant_range(positions_m):
    """Straight-line distance from the radar to positions (..., 3)."""
    return np.maximum(np.sqrt(np.einsum("...i,...i->...", positions_m, positions_m)), 1e-3)


def segment_weight(positions_m, half_vectors_m, wavelength_m):
    """Relative amplitude of a straight line scatterer (rotor blade segment).

    Integrating the echo phase 4 pi R / lambda along a straight segment gives
    sin(x) / x with x = (4 pi / lambda) * (u . h): u is the unit line of sight to the
    segment centre and h is half the segment. It is 1 when the segment lies across the
    line of sight (the blade "flash") and drops fast otherwise. Points (h = 0) give 1.
    """
    projection = (np.einsum("...i,...i->...", positions_m, half_vectors_m)
                  / _slant_range(positions_m))
    return np.sinc(4.0 * projection / wavelength_m)      # np.sinc(z) = sin(pi z) / (pi z)


def _look_angles(positions_m):
    """Slant range, azimuth, elevation and array direction cosine of positions (..., 3).

    The Rx array lies along x, so the phase step between antennas depends on the
    direction cosine x / R (= sin(azimuth) * cos(elevation)), not on the azimuth alone.
    """
    x, y, z = positions_m[..., 0], positions_m[..., 1], positions_m[..., 2]
    ground_range = np.hypot(x, y)
    slant_range = np.maximum(np.hypot(ground_range, z), 1e-3)
    azimuth = np.arctan2(x, y)
    elevation = np.arctan2(z, ground_range)
    return slant_range, azimuth, elevation, x / slant_range


@dataclass
class EchoPaths:
    """Echo paths of scatterers (one per scatterer and multipath path), ready to synthesise.

    range_m:           (P, T) effective range of the path at every time
    amplitude:         (P,) per-ADC-sample amplitude (sqrt SNR) at mid-chunk
    direction_cosine:  (P,) array phase step / pi (x / R) at mid-chunk
    phasor:            (P, T) complex factor: path weight x flashes x fluctuation
    """
    range_m: np.ndarray
    amplitude: np.ndarray
    direction_cosine: np.ndarray
    phasor: np.ndarray

    @property
    def size(self):
        return self.amplitude.size


@dataclass
class Detection:
    range_m: float
    velocity_mps: float
    azimuth_deg: float
    x_m: float
    y_m: float
    power_db: float


@dataclass
class TargetTruth:
    name: str
    x_m: float
    y_m: float
    z_m: float
    range_m: float                  # slant range
    radial_velocity_mps: float      # + = moving away
    azimuth_deg: float
    elevation_deg: float
    snr_db: float                   # predicted SNR in the range-Doppler map (after windows)
    detected: bool


@dataclass
class FrameResult:
    time_s: float
    if_samples: np.ndarray            # (N,) raw beat signal of rx 0 / chirp 0
    range_profile_db: np.ndarray      # (N,)
    range_doppler_db: np.ndarray      # (N range bins, M Doppler bins)
    range_azimuth_db: np.ndarray      # (ny, nx) bird's-eye image
    spectrogram_columns_db: np.ndarray       # (new columns, STFT window)
    spectrogram_column_times_s: np.ndarray   # (new columns,)
    detections: list[Detection] = field(default_factory=list)
    truth: list[TargetTruth] = field(default_factory=list)


def make_clutter(seed: int = 7):
    """Static objects: 45 small ones (posts, signs, kerbs) and 3 strong ones (buildings).

    Heights above the ground: 0.3-3 m for the small objects, 1-5 m for the strong ones.
    """
    random = np.random.default_rng(seed)
    count = 45
    range_m = random.uniform(8.0, 170.0, count)
    azimuth = np.radians(random.uniform(-65.0, 65.0, count))
    rcs_dbsm = random.uniform(-15.0, 5.0, count)
    strong_range = random.uniform(50.0, 150.0, 3)
    strong_azimuth = np.radians(random.uniform(-30.0, 30.0, 3))
    strong = np.stack([strong_range * np.sin(strong_azimuth),
                       strong_range * np.cos(strong_azimuth),
                       random.uniform(15.0, 20.0, 3)], axis=1)                  # x, y, dBsm
    ground_xy = np.concatenate([np.stack([range_m * np.sin(azimuth), range_m * np.cos(azimuth)],
                                         axis=1), strong[:, :2]])
    heights = np.concatenate([random.uniform(0.3, 3.0, count), random.uniform(1.0, 5.0, 3)])
    positions_m = np.concatenate([ground_xy, heights[:, None]], axis=1)
    rcs_m2 = 10 ** (np.concatenate([rcs_dbsm, strong[:, 2]]) / 10.0)
    return positions_m, rcs_m2


def _box_sum(power_map, half_rows, half_cols):
    """Sum over a (2*half_rows+1) x (2*half_cols+1) box around every cell.

    Rows (range) reflect at the edges; columns (Doppler) wrap around, because
    Doppler is circular (aliasing).
    """
    padded = np.pad(power_map, ((half_rows, half_rows), (0, 0)), mode="reflect")
    padded = np.pad(padded, ((0, 0), (half_cols, half_cols)), mode="wrap")
    running = np.cumsum(padded, axis=0)
    running = np.concatenate([np.zeros((1, running.shape[1])), running], axis=0)
    row_sums = running[2 * half_rows + 1:] - running[:-2 * half_rows - 1]
    running = np.cumsum(row_sums, axis=1)
    running = np.concatenate([np.zeros((running.shape[0], 1)), running], axis=1)
    return running[:, 2 * half_cols + 1:] - running[:, :-2 * half_cols - 1]


def ca_cfar_2d(power_map, guard_cells=(2, 2), training_cells=(8, 4), threshold_db=13.0):
    """Cell-averaging CFAR on a (range, Doppler) power map. Returns a boolean mask.

    For every cell, the noise level is the mean of the training cells around it
    (skipping the guard cells next to it). A cell is a detection when it is
    `threshold_db` above that local noise AND is a local maximum.
    """
    guard_rows, guard_cols = guard_cells
    outer_rows = min(guard_rows + training_cells[0], power_map.shape[0] - 1)
    outer_cols = guard_cols + training_cells[1]
    guard_rows = min(guard_rows, outer_rows - 1)
    outer_sum = _box_sum(power_map, outer_rows, outer_cols)
    guard_sum = _box_sum(power_map, guard_rows, guard_cols)
    num_training = ((2 * outer_rows + 1) * (2 * outer_cols + 1)
                    - (2 * guard_rows + 1) * (2 * guard_cols + 1))
    local_noise = (outer_sum - guard_sum) / num_training
    above_threshold = power_map > local_noise * 10 ** (threshold_db / 10.0)
    # keep only local maxima (3x3 neighbourhood, Doppler wraps)
    is_peak = np.ones_like(above_threshold)
    for row_shift in (-1, 0, 1):
        for col_shift in (-1, 0, 1):
            if row_shift == 0 and col_shift == 0:
                continue
            neighbour = np.roll(np.roll(power_map, row_shift, axis=0), col_shift, axis=1)
            is_peak &= power_map >= neighbour
    return above_threshold & is_peak


class RadarSimulator:
    def __init__(self, params: RadarParams | None = None, targets: list[Target] | None = None,
                 seed: int | None = None):
        self.params = params or RadarParams()
        self.targets: list[Target] = targets if targets is not None else []
        self.noise_enabled = True
        self.clutter_enabled = True
        self.mti_enabled = False                  # static clutter removal
        self.fluctuation_enabled = True           # aspect-dependent RCS (Swerling models)
        self.frame_gaps_enabled = True            # slow time only during chirp bursts (real timing)
        self.multipath_enabled = True             # ground bounce (two-ray)
        self.ground_type = 'asphalt'              # key of environment.GROUND_TYPES
        self.polarisation = 'horizontal'
        self.ground_clutter_enabled = True        # distributed ground clutter (constant gamma)
        self.vegetation_enabled = True            # bushes and trees moving in the wind
        self.wind_speed_mps = 5.0
        self.vegetation_count = 150
        self.dc_removal_enabled = True            # subtract each chirp's mean (standard step)
        self._environment_cache = (None, None)
        self.cfar_enabled = True
        self.cfar_false_alarm_rate = 1e-6         # chance that noise alone crosses the threshold
        self.spectrogram_gate_mode = "target"     # "target" (follow selected target) or "all"
        self.spectrogram_gate_width_m = 4.0
        self.spectrogram_target_index = 0
        self.stft_window_chirps = 256
        self.stft_hop_chirps = 64
        self.slow_time_history_s = 10.0           # raw slow-time kept for on-demand analysis
        self.max_detections = 64
        self.random = np.random.default_rng(seed)
        # the background (objects, ground, bushes) differs from seed to seed
        self.environment_seed = (int(seed) if seed is not None
                                 else int(self.random.integers(0, 2 ** 31)))
        self.clutter_positions_m, self.clutter_rcs_m2 = make_clutter(self.environment_seed)
        self.reconfigure()

    # ----------------------------------------------------------------- setup
    def reconfigure(self):
        """Rebuild everything that depends on the radar parameters."""
        radar = self.params
        num_samples = radar.samples_per_chirp
        # periodic Hann: its DFT is three Dirichlet kernels, used for analytic synthesis
        self.range_window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(num_samples)
                                                / num_samples)).astype(np.float32)
        self.kernel_bin_offsets = np.arange(-KERNEL_HALF_WIDTH_BINS, KERNEL_HALF_WIDTH_BINS + 1)
        if 2 * KERNEL_HALF_WIDTH_BINS + 1 > num_samples:
            self.kernel_bin_offsets = np.arange(num_samples) - num_samples // 2
        self.doppler_window = np.hanning(radar.chirps_per_frame).astype(np.float32)
        self.antenna_taper = np.hanning(radar.num_rx_channels + 2)[1:-1]
        self.stft_window = np.hanning(self.effective_stft_window)
        self.rx_channel_index = np.arange(radar.num_rx_channels)
        # beamforming grid: steering vector a(theta) for every angle, shape (A, K)
        self.angle_grid_deg = np.arange(-90.0, 90.5, 1.0)
        self.steering_vectors = np.exp(1j * np.pi * np.outer(
            np.sin(np.radians(self.angle_grid_deg)), self.rx_channel_index))
        # noise power after each processing step -> dividing by it puts noise at 0 dB
        self.noise_power_range_fft = float(np.sum(self.range_window.astype(float) ** 2))
        self.noise_power_range_doppler = (self.noise_power_range_fft
                                          * float(np.sum(self.doppler_window.astype(float) ** 2))
                                          * radar.num_rx_channels)
        self.noise_power_range_azimuth = (self.noise_power_range_fft * radar.chirps_per_frame
                                          * float(np.sum(self.antenna_taper ** 2)))
        self.noise_power_stft = float(np.sum(self.stft_window ** 2))
        self._build_bird_eye_lookup()
        self._clutter_cache = None         # static clutter (range spectrum, IF), built lazily
        self.reset()

    def _build_bird_eye_lookup(self):
        """For every (x, y) pixel of the bird's-eye image: which range bin and angle it shows."""
        radar = self.params
        max_range = radar.max_range_m
        pixel_m = max(max_range / 200.0, radar.range_resolution_m)
        self.bird_eye_x_m = np.arange(-max_range, max_range + pixel_m / 2, pixel_m)
        self.bird_eye_y_m = np.arange(0.0, max_range + pixel_m / 2, pixel_m)
        grid_x, grid_y = np.meshgrid(self.bird_eye_x_m, self.bird_eye_y_m)
        pixel_range = np.hypot(grid_x, grid_y)
        pixel_angle_deg = np.degrees(np.arctan2(grid_x, grid_y))
        self.bird_eye_range_bin = np.clip(np.round(pixel_range / radar.range_resolution_m)
                                          .astype(int), 0, radar.samples_per_chirp - 1)
        self.bird_eye_angle_bin = np.clip(np.round(pixel_angle_deg - self.angle_grid_deg[0])
                                          .astype(int), 0, self.angle_grid_deg.size - 1)
        self.bird_eye_in_range = pixel_range < max_range

    def reset(self):
        self._next_slow_time_s = 0.0
        self._slow_time_buffer = np.zeros(0, dtype=complex)   # samples not yet used by the STFT
        self.clear_slow_time_history()

    def clear_slow_time_history(self):
        """Forget the kept slow-time signal (e.g. when the gate moves to another target)."""
        self._slow_time_history = np.zeros(0, dtype=complex)
        self._slow_time_history_end_s = self._next_slow_time_s

    def recent_slow_time(self, duration_s: float):
        """The most recent gated slow-time samples (complex, one per chirp).

        Returns (samples, time of the first sample [s]). Fewer samples are returned
        when less history is available.
        """
        rate_hz = self.slow_time_sample_rate_hz
        count = min(int(round(duration_s * rate_hz)), self._slow_time_history.size)
        samples = self._slow_time_history[self._slow_time_history.size - count:].copy()
        start_s = self._slow_time_history_end_s - count / rate_hz
        return samples, start_s

    @property
    def cfar_threshold_db(self) -> float:
        """CFAR threshold above the local noise level, set by the false-alarm rate."""
        return float(10 * np.log10(threshold_for_pfa(self.cfar_false_alarm_rate,
                                                     self.params.num_rx_channels)))

    @property
    def spectrogram_velocity_bins_mps(self):
        window = self.effective_stft_window
        return (np.arange(window) - window // 2) / window * 2.0 * self.params.max_velocity_mps

    # ------------------------------------------------------------ scatterers
    def _target_scatterers(self, times_s, target_indices=None):
        """Scatterers of the targets (all, or `target_indices`): positions (S, T, 3),
        RCS (S,) and the complex amplitude factor (S, T) of each one (blade flashes)."""
        positions, rcs, factors = [], [], []
        if target_indices is None:
            target_indices = range(len(self.targets))
        for index in target_indices:
            target = self.targets[index]
            model = target.scatterer_model(times_s)
            model.positions_m = self.to_radar_frame(model.positions_m)
            positions.append(model.positions_m)
            rcs.append(model.rcs_m2)
            factor = segment_weight(model.positions_m, model.half_vectors_m,
                                    self.params.wavelength_m).astype(complex)
            if self.fluctuation_enabled:
                fluctuating = model.groups >= 0
                group_factors = target.fluctuation(times_s, self.params.wavelength_m,
                                                   self.params.radar_height_m)
                factor[fluctuating] *= group_factors[model.groups[fluctuating]]
            factors.append(factor)
        if not positions:
            num_times = np.size(times_s)
            return np.zeros((0, num_times, 3)), np.zeros(0), np.zeros((0, num_times))
        return (np.concatenate(positions, axis=0), np.concatenate(rcs),
                np.concatenate(factors, axis=0))

    def to_radar_frame(self, positions_m):
        """Ground-frame positions (z = height above ground) -> relative to the radar."""
        return positions_m - np.array([0.0, 0.0, self.params.radar_height_m])

    def _environment(self):
        """Static clutter (ground frame positions, RCS) and the vegetation model (or None).

        Rebuilt only when something it depends on changes.
        """
        key = self._scene_key()
        if self._environment_cache[0] != key:
            radar = self.params
            positions, rcs = [self.clutter_positions_m], [self.clutter_rcs_m2]
            is_patch = [np.zeros(self.clutter_rcs_m2.size, dtype=bool)]
            ground = GROUND_TYPES.get(self.ground_type, GROUND_TYPES["off"])
            if self.ground_clutter_enabled and self.ground_type != "off":
                patches = distributed_clutter(radar, ground, seed=self.environment_seed + 1)
                positions.append(patches.positions_m)
                rcs.append(patches.rcs_m2)
                is_patch.append(np.ones(patches.rcs_m2.size, dtype=bool))
            vegetation = None
            if self.vegetation_enabled and self.vegetation_count > 0:
                vegetation = VegetationModel.create(radar, self.vegetation_count,
                                                    seed=self.environment_seed + 2,
                                                    wind_speed_mps=self.wind_speed_mps)
                positions.append(vegetation.positions_m)                 # steady (dc) part
                rcs.append(vegetation.rcs_m2 * vegetation.dc_fraction)
                is_patch.append(np.zeros(vegetation.rcs_m2.size, dtype=bool))
            self._environment_cache = (key, (np.concatenate(positions), np.concatenate(rcs),
                                             vegetation, np.concatenate(is_patch)))
            self._clutter_cache = None
        return self._environment_cache[1][:3]

    def _scene_key(self):
        """Everything the static clutter depends on (radar and scene settings)."""
        return (dataclasses.astuple(self.params), self.ground_type, self.polarisation,
                self.multipath_enabled, self.ground_clutter_enabled, self.vegetation_enabled,
                self.wind_speed_mps, self.vegetation_count, self.environment_seed)

    def _static_clutter_paths(self) -> EchoPaths:
        """Echo paths of all static clutter. Ground patches get no ground bounce: their
        reflectivity (constant gamma) already describes the ground's own echo."""
        positions, rcs, _ = self._environment()
        is_patch = self._environment_cache[1][3]
        radar_frame = self.to_radar_frame(positions)[:, None, :]
        objects = self._echo_paths(radar_frame[~is_patch], rcs[~is_patch])
        multipath = self.multipath_enabled
        self.multipath_enabled = False
        try:
            patches = self._echo_paths(radar_frame[is_patch], rcs[is_patch])
        finally:
            self.multipath_enabled = multipath
        return EchoPaths(*(np.concatenate([getattr(objects, name), getattr(patches, name)])
                           for name in ("range_m", "amplitude", "direction_cosine", "phasor")))

    def _vegetation_spectra(self, times_s):
        """Range spectra of the moving part of the vegetation (or None)."""
        vegetation = self._environment()[2]
        if vegetation is None:
            return None
        positions = np.broadcast_to(self.to_radar_frame(vegetation.positions_m)[:, None, :],
                                    (vegetation.rcs_m2.size, times_s.size, 3))
        return self._synthesize_range_spectra(
            positions, vegetation.rcs_m2,
            vegetation.moving_factors(times_s, self.params.wavelength_m))

    def _echo_paths(self, positions_m, rcs_m2, factors=None) -> EchoPaths:
        """Echo paths for scatterers at radar-frame positions (S, T, 3).

        With ground bounce on, every scatterer has 3 paths (direct, one bounce, two
        bounces; see environment.multipath_paths). The radar-equation amplitude, beam
        gain and angle are taken at mid-chunk; the range (carrier phase) at every time.
        """
        radar = self.params
        num_scatterers, num_times = positions_m.shape[:2]
        mid = num_times // 2
        if factors is None:
            factors = np.ones((num_scatterers, num_times), dtype=complex)
        azimuth = np.arctan2(positions_m[:, mid, 0], positions_m[:, mid, 1])
        x_mid = positions_m[:, mid, 0]
        ground = GROUND_TYPES.get(self.ground_type, GROUND_TYPES["off"])
        if self.multipath_enabled and self.ground_type != "off" and radar.radar_height_m > 0:
            paths = multipath_paths(positions_m, radar.radar_height_m, ground,
                                    self.polarisation, radar.wavelength_m)
            ranges, weights = paths.range_m, paths.weight                 # (3, S, T)
            elevation_tx = paths.elevation_tx_rad[:, :, mid]
            elevation_rx = paths.elevation_rx_rad[:, :, mid]
        else:
            ranges = _slant_range(positions_m)[None]
            weights = np.ones(ranges.shape, dtype=complex)
            elevation = np.arctan2(positions_m[:, mid, 2],
                                   np.hypot(positions_m[:, mid, 0], positions_m[:, mid, 1]))
            elevation_tx = elevation_rx = elevation[None]
        num_paths = ranges.shape[0]
        beam = np.sqrt(radar.beam_gain(azimuth[None], elevation_tx)
                       * radar.beam_gain(azimuth[None], elevation_rx))          # (P, S)
        mid_range = ranges[:, :, mid]
        amplitude = np.sqrt(radar.snr_per_sample(
            mid_range, np.broadcast_to(rcs_m2, mid_range.shape), beam))
        # IF high-pass filter acts on the beat frequency f_b = R / dR / T_chirp
        amplitude = amplitude * hardware.if_filter_gain(
            mid_range / radar.range_resolution_m / radar.chirp_duration_s, radar)
        keep = (np.abs(weights).max(axis=2) > 0.0).ravel()
        # the amplitude was evaluated at mid-chunk; 1/R^2 makes it follow the range exactly
        spreading = (mid_range[:, :, None] / np.maximum(ranges, 1e-3)) ** 2
        return EchoPaths(
            range_m=ranges.reshape(num_paths * num_scatterers, num_times)[keep],
            amplitude=amplitude.ravel()[keep],
            direction_cosine=(x_mid[None] / mid_range).ravel()[keep],
            phasor=(weights * factors[None] * spreading).reshape(
                num_paths * num_scatterers, num_times)[keep])

    # ------------------------------------------------------------- data cube
    def simulate_range_cube(self, frame_start_s: float):
        """Range-FFT output (rx, chirp, range bin) and the raw IF samples of rx 0 / chirp 0.

        Instead of synthesising every ADC sample and running the range FFT, each
        scatterer's windowed beat tone is written straight into the range spectrum
        (its exact Hann-window DFT, kept within KERNEL_HALF_WIDTH_BINS of the peak).
        The result is the same, at a fraction of the cost for large radars.
        """
        radar = self.params
        chirp_start_times_s = frame_start_s + np.arange(radar.chirps_per_frame) * radar.chirp_duration_s
        positions_m, rcs_m2, factors = self._target_scatterers(chirp_start_times_s)
        num_rx, num_chirps, num_samples = (radar.num_rx_channels, radar.chirps_per_frame,
                                           radar.samples_per_chirp)
        range_cube = np.zeros((num_rx, num_chirps, num_samples), dtype=np.complex64)
        if_samples = np.zeros(num_samples, dtype=complex)
        strong_echoes = []                   # echo paths that may need a phase-noise skirt
        if rcs_m2.size:
            target_paths = self._echo_paths(positions_m, rcs_m2, factors)
            target_spectra, target_if = self._synthesize_paths(target_paths, num_chirps)
            range_cube += target_spectra
            if_samples += target_if
            strong_echoes.append(target_paths)
        if self.clutter_enabled:
            # static returns are identical on every chirp: synthesise once, broadcast
            key = self._scene_key()
            if self._clutter_cache is None or self._clutter_cache[3] != key:
                clutter_paths = self._static_clutter_paths()
                self._clutter_cache = (*self._synthesize_paths(clutter_paths, 1), clutter_paths,
                                       key)
            range_cube += self._clutter_cache[0]
            if_samples += self._clutter_cache[1]
            strong_echoes.append(self._clutter_cache[2])
            vegetation = self._vegetation_spectra(chirp_start_times_s)
            if vegetation is not None:
                range_cube += vegetation[0]
                if_samples += vegetation[1]
        if self.noise_enabled and not radar.hardware_impairments:
            # unit-power white noise per ADC sample -> variance sum(w^2) per range bin
            # (with the hardware model on, the noise is added in time, before the ADC)
            noise = self.random.standard_normal(2 * num_rx * num_chirps * num_samples,
                                                dtype=np.float32)
            noise *= np.float32(np.sqrt(0.5 * self.noise_power_range_fft))
            range_cube += noise.view(np.complex64).reshape(num_rx, num_chirps, num_samples)
        if self.noise_enabled:
            if_samples += (self.random.standard_normal(num_samples)
                           + 1j * self.random.standard_normal(num_samples)) * np.sqrt(0.5)
        if radar.hardware_impairments:
            range_cube, if_samples = self._apply_hardware(range_cube, if_samples, strong_echoes)
        return range_cube, if_samples

    def _apply_hardware(self, range_cube, if_samples, strong_echoes):
        """Leakage, DC offset, phase-noise skirts, I/Q imbalance and the ADC."""
        radar = self.params
        num_rx, num_chirps, num_samples = range_cube.shape
        sample_index = np.arange(num_samples)
        # Tx -> Rx leakage (through the IF filter) and DC offset: same on every chirp
        leak, leak_hz = hardware.leakage_amplitude(radar)
        leak *= float(hardware.if_filter_gain(leak_hz, radar))
        leak_bin = leak_hz * radar.chirp_duration_s
        dc = hardware.dc_offset_amplitude(radar)
        dc_phase = np.exp(1j * 2 * np.pi * np.random.default_rng(
            self.environment_seed + 3).uniform(size=num_rx))
        def wrapped(offset):            # bin offsets within +/- N/2 (the kernel is not periodic)
            return np.mod(offset + num_samples / 2, num_samples) - num_samples / 2
        lines = (leak * _hann_window_dft(wrapped(leak_bin - sample_index), num_samples)[None, :]
                 + dc * dc_phase[:, None] * _hann_window_dft(wrapped(0.0 - sample_index),
                                                             num_samples)[None, :])
        range_cube += lines[:, None, :].astype(np.complex64)
        if_samples = if_samples + leak * np.exp(2j * np.pi * leak_bin * sample_index
                                                / num_samples) + dc * dc_phase[0]
        # phase-noise skirts of the strongest echoes (leakage included)
        candidates = [(leak, 2 * hardware.LEAKAGE_RANGE_M / SPEED_OF_LIGHT, leak_bin, 0.0)]
        for paths in strong_echoes:
            if paths.size:
                mid = paths.range_m.shape[1] // 2
                peak = paths.amplitude * np.abs(paths.phasor[:, mid])
                ranges = paths.range_m[:, mid]
                for index in np.argsort(peak)[::-1][:MAX_PHASE_NOISE_SKIRTS]:
                    candidates.append((peak[index], 2 * ranges[index] / SPEED_OF_LIGHT,
                                       ranges[index] / radar.range_resolution_m,
                                       paths.direction_cosine[index]))
        candidates = np.array(candidates)
        skirt_power = hardware.phase_noise_skirt_power(
            candidates[:, :1], candidates[:, 1:2], candidates[:, 2:3], radar)   # (C, N)
        worth_it = np.nonzero(skirt_power.max(axis=1) > 0.1)[0]
        worth_it = worth_it[np.argsort(skirt_power[worth_it].max(axis=1))[::-1]]
        skirts = np.zeros_like(range_cube)
        for index in worth_it[:MAX_PHASE_NOISE_SKIRTS]:
            peak, delay, beat_bin, direction_cosine = candidates[index]
            skirt = hardware.phase_noise_skirt(peak, delay, beat_bin, radar, self.random,
                                               num_chirps)                       # (M, N)
            antenna = np.exp(1j * np.pi * direction_cosine * self.rx_channel_index)
            skirts += (antenna[:, None, None] * skirt[None]).astype(np.complex64)
        # I/Q imbalance, then thermal noise + ADC in time. The skirts are noise-like and far
        # below full scale, so they are added after the ADC (spectral noise cannot go
        # through the time-domain round trip).
        range_cube = hardware.apply_iq_imbalance(range_cube, radar)
        range_cube = hardware.adc_round_trip(
            range_cube, self.range_window, radar, remove_dc=self.dc_removal_enabled,
            noise_rng=self.random if self.noise_enabled else None) + skirts
        alpha, beta = hardware.iq_coefficients(radar)
        if_samples = hardware.quantise(alpha * if_samples + beta * np.conj(if_samples), radar)
        if self.dc_removal_enabled:
            if_samples = if_samples - if_samples.mean()
        return range_cube, if_samples

    def _synthesize_range_spectra(self, positions_m, rcs_m2, factors=None):
        """Range spectra (K, M, N) and rx0/chirp0 IF samples (N,) for scatterers at
        radar-frame positions (S, M, 3).

        `factors` (S, M) are extra complex amplitude factors per scatterer and chirp
        (blade flashes, RCS fluctuation); None means 1.
        """
        return self._synthesize_paths(self._echo_paths(positions_m, rcs_m2, factors),
                                      positions_m.shape[1])

    def migration_block_chirps(self, range_per_chirp_m) -> np.ndarray:
        """Chirps per range-bin update for every echo (S,): each echo moves less than
        MIGRATION_STEP_BINS of a range bin per block. Powers of two, so echoes can be
        grouped (fast blade tips get short blocks, bodies long ones)."""
        range_per_chirp_m = np.atleast_2d(range_per_chirp_m)
        num_echoes, num_chirps = range_per_chirp_m.shape
        if num_chirps < 2:
            return np.ones(num_echoes, dtype=int)
        fastest = np.max(np.abs(np.diff(range_per_chirp_m, axis=1)), axis=1)
        block = MIGRATION_STEP_BINS * self.params.range_resolution_m / np.maximum(fastest, 1e-12)
        block = 2 ** np.floor(np.log2(np.clip(block, MIN_MIGRATION_BLOCK_CHIRPS, num_chirps)))
        return block.astype(int)

    def _synthesize_paths(self, paths: EchoPaths, num_chirps: int):
        """Range spectra (K, M, N) and rx0/chirp0 IF samples (N,) of echo paths."""
        radar = self.params
        num_rx, num_samples = radar.num_rx_channels, radar.samples_per_chirp
        if paths.size == 0:
            return (np.zeros((num_rx, num_chirps, num_samples), dtype=np.complex64),
                    np.zeros(num_samples, complex))
        range_per_chirp_m = np.broadcast_to(paths.range_m, (paths.size, num_chirps))
        mid_range_m = range_per_chirp_m[:, num_chirps // 2]
        amplitude = paths.amplitude
        within_max_range = (mid_range_m < radar.max_range_m * 0.999) & (amplitude > 0)  # IF filter
        # Doppler: exact carrier phase 4 pi R / lambda on every chirp (-> Doppler, micro-Doppler).
        # The beat frequency (range bin) follows the range in blocks of MIGRATION_BLOCK_CHIRPS
        # chirps (range migration); the angle uses the mid-frame direction.
        chirp_phasor = amplitude[:, None] * np.exp(
            1j * 4 * np.pi * range_per_chirp_m / radar.wavelength_m) * paths.phasor  # (S, M)
        antenna_phasor = np.exp(1j * np.pi * np.outer(paths.direction_cosine,
                                                      self.rx_channel_index))  # (S, K)
        beat_freq_in_bins = mid_range_m / radar.range_resolution_m             # = f_beat N / Fs

        # skip scatterers whose whole-frame return would sit > 30 dB under the noise floor
        # (e.g. blade segments that do not flash during this frame)
        frame_energy = np.sum(_power(chirp_phasor), axis=1) * num_samples
        audible = np.nonzero(within_max_range & (frame_energy > NEGLIGIBLE_ENERGY))[0]
        chirp_antenna_coeff = (chirp_phasor[audible, :, None]
                               * antenna_phasor[audible, None, :]).astype(np.complex64)  # (S, M, K)
        spectra = np.zeros((num_samples, num_chirps, num_rx), dtype=np.complex64)
        block_sizes = self.migration_block_chirps(range_per_chirp_m[audible])
        for block_chirps in np.unique(block_sizes):
            group = np.nonzero(block_sizes == block_chirps)[0]          # echoes sharing a size
            rows = np.repeat(np.arange(group.size), self.kernel_bin_offsets.size)
            for first in range(0, num_chirps, int(block_chirps)):
                block = slice(first, min(first + int(block_chirps), num_chirps))
                middle = (block.start + block.stop - 1) // 2
                beat_bins = range_per_chirp_m[audible[group], middle] / radar.range_resolution_m
                kernel_bins = (np.round(beat_bins).astype(int)[:, None]
                               + self.kernel_bin_offsets[None, :])              # (S, B)
                kernel_values = _hann_window_dft(beat_bins[:, None] - kernel_bins,
                                                 num_samples).astype(np.complex64)
                # each echo's windowed tone is a row of a (S, N) matrix (B non-zeros);
                # the block is then one matrix product: (N, S) @ (S, block x K)
                kernel_matrix = np.zeros((group.size, num_samples), dtype=np.complex64)
                np.add.at(kernel_matrix, (rows, (kernel_bins % num_samples).ravel()),
                          kernel_values.ravel())
                coefficients = chirp_antenna_coeff[group, block]
                spectra[:, block] += (kernel_matrix.T @ coefficients.reshape(
                    group.size, coefficients.shape[1] * num_rx)
                                      ).reshape(num_samples, coefficients.shape[1], num_rx)
        spectra = spectra.transpose(2, 1, 0)                                   # -> (K, M, N)

        # raw IF samples of rx 0, chirp 0 (for the "IF signal" tab)
        tones = np.exp(1j * 2 * np.pi * np.outer(beat_freq_in_bins[within_max_range],
                                                 np.arange(num_samples)) / num_samples)
        if np.any(within_max_range):
            if_samples = (chirp_phasor[within_max_range, 0]
                          * antenna_phasor[within_max_range, 0]) @ tones
        else:
            if_samples = np.zeros(num_samples, complex)
        return spectra, if_samples

    # ------------------------------------------------------- slow-time chain
    def slow_time_sample_times(self, start_s: float, end_s: float) -> np.ndarray:
        """Times of the chirps the radar transmits in [start_s, end_s).

        Frame gaps on (real radar): only the chirp bursts at the start of every frame,
        k * frame_period + m * chirp_duration for m < chirps per frame, and only frames
        whose whole burst has finished by end_s. Off (ideal): back-to-back chirps.
        """
        radar = self.params
        chirp_s = radar.chirp_duration_s
        if not self.frame_gaps_enabled:
            count = max(int(np.floor((end_s - start_s) / chirp_s + 1e-9)), 0)
            return start_s + np.arange(count) * chirp_s
        frame_s, burst_s = radar.frame_period_s, radar.chirps_per_frame * chirp_s
        first_frame = int(np.ceil(start_s / frame_s - 1e-9))
        last_frame = int(np.floor((end_s - burst_s) / frame_s + 1e-9))
        if last_frame < first_frame:
            return np.zeros(0)
        frame_starts = np.arange(first_frame, last_frame + 1) * frame_s
        return (frame_starts[:, None]
                + np.arange(radar.chirps_per_frame)[None, :] * chirp_s).ravel()

    @property
    def effective_stft_window(self) -> int:
        """STFT length in chirps: with frame gaps it cannot be longer than one burst."""
        if self.frame_gaps_enabled:
            return int(min(self.stft_window_chirps, self.params.chirps_per_frame))
        return int(self.stft_window_chirps)

    @property
    def effective_stft_hop(self) -> int:
        """STFT hop in chirps, keeping the chosen overlap when the window is clamped."""
        ratio = self.stft_hop_chirps / max(self.stft_window_chirps, 1)
        return max(1, int(round(ratio * self.effective_stft_window)))

    @property
    def columns_per_frame(self) -> float:
        """Spectrogram columns produced per frame period."""
        radar = self.params
        if self.frame_gaps_enabled:
            return float((radar.chirps_per_frame - self.effective_stft_window)
                         // self.effective_stft_hop + 1)
        return radar.frame_period_s / (self.effective_stft_hop * radar.chirp_duration_s)

    @property
    def spectrogram_column_spacing_s(self) -> float:
        """Average time between spectrogram columns (for display)."""
        return self.params.frame_period_s / self.columns_per_frame

    @property
    def slow_time_sample_rate_hz(self) -> float:
        """Average slow-time samples per second (chirps per second actually sent)."""
        radar = self.params
        if self.frame_gaps_enabled:
            return radar.chirps_per_frame / radar.frame_period_s
        return radar.chirp_repetition_freq_hz

    def _slow_time_signal(self, end_time_s: float):
        """Slow-time samples (one per chirp) inside the range gate, from the last sample to
        end_time_s. Returns (samples, their times)."""
        radar = self.params
        chirp_s = radar.chirp_duration_s
        max_new = 1 << 14
        if (end_time_s - self._next_slow_time_s) * self.slow_time_sample_rate_hz > max_new:
            # too far behind: skip ahead (the kept signal would have a gap)
            skip_to = end_time_s - max_new / self.slow_time_sample_rate_hz
            if self.frame_gaps_enabled:
                skip_to = np.ceil(skip_to / radar.frame_period_s) * radar.frame_period_s
            self._next_slow_time_s = skip_to
            self._slow_time_buffer = np.zeros(0, dtype=complex)
            self.clear_slow_time_history()
        sample_times_s = self.slow_time_sample_times(self._next_slow_time_s, end_time_s)
        num_new = sample_times_s.size
        if num_new == 0:
            return np.zeros(0, dtype=complex), sample_times_s
        if self.frame_gaps_enabled:
            self._next_slow_time_s = (np.floor(sample_times_s[-1] / radar.frame_period_s + 1e-9)
                                      + 1) * radar.frame_period_s
        else:
            self._next_slow_time_s = sample_times_s[-1] + chirp_s
        target_index = self.spectrogram_target_index
        gated = self.spectrogram_gate_mode == "target" and 0 <= target_index < len(self.targets)
        gate_half_width_m = max(self.spectrogram_gate_width_m / 2.0, radar.range_resolution_m)
        nearby_targets = None
        if gated:
            body_centre, _, _ = self.targets[target_index].body_state(sample_times_s)
            gate_centre_m = _slant_range(self.to_radar_frame(body_centre))
            # a range gate does not see targets far outside it: skip them entirely
            nearby_targets = [
                index for index, target in enumerate(self.targets)
                if np.min(np.abs(_slant_range(self.to_radar_frame(
                    target.body_state(sample_times_s)[0])) - gate_centre_m))
                < gate_half_width_m + GATE_MARGIN_M]
        positions_m, rcs_m2, factors = self._target_scatterers(sample_times_s, nearby_targets)

        def range_gate_weight(range_m):
            """Flat-top gate: 1 inside, falls to half amplitude at +/- half width."""
            if not gated:
                return 1.0
            offset_sq = ((range_m - gate_centre_m[None, :]) / gate_half_width_m) ** 2
            return 1.0 / (1.0 + offset_sq ** 4)

        signal = np.zeros(num_new, dtype=complex)
        if rcs_m2.size:
            # radar-equation amplitude varies slowly: it is evaluated once per chunk
            paths = self._echo_paths(positions_m, rcs_m2, factors)
            range_m = paths.range_m                                        # (P, T)
            amplitude = paths.amplitude * np.sqrt(radar.samples_per_chirp)  # x N: range-FFT gain
            amplitude = (amplitude[:, None] * (range_m < radar.max_range_m * 0.999)
                         * range_gate_weight(range_m) * paths.phasor)
            signal = np.sum(amplitude * np.exp(1j * 4 * np.pi * range_m / radar.wavelength_m),
                            axis=0)
        if self.clutter_enabled:
            # static scatterers: a constant complex value, only the gate varies in time
            vegetation = self._environment()[2]
            clutter = self._static_clutter_paths()
            clutter_range = clutter.range_m[:, 0]
            if gated:                       # only clutter near the gate can get through it
                near = ((clutter_range > gate_centre_m.min() - gate_half_width_m - GATE_MARGIN_M)
                        & (clutter_range < gate_centre_m.max() + gate_half_width_m
                           + GATE_MARGIN_M))
                clutter = EchoPaths(clutter.range_m[near], clutter.amplitude[near],
                                    clutter.direction_cosine[near], clutter.phasor[near])
                clutter_range = clutter_range[near]
            clutter_amplitude = clutter.amplitude * np.sqrt(radar.samples_per_chirp)
            clutter_amplitude = np.where(clutter_range < radar.max_range_m * 0.999,
                                         clutter_amplitude, 0.0)
            clutter_value = clutter_amplitude * clutter.phasor[:, 0] * np.exp(
                1j * 4 * np.pi * clutter_range / radar.wavelength_m)
            if gated:
                signal = signal + clutter_value @ range_gate_weight(clutter_range[:, None])
            else:
                signal = signal + np.full(num_new, clutter_value.sum())
            if vegetation is not None:
                positions = np.broadcast_to(
                    self.to_radar_frame(vegetation.positions_m)[:, None, :],
                    (vegetation.rcs_m2.size, num_new, 3))
                leaves = self._echo_paths(positions, vegetation.rcs_m2,
                                          vegetation.moving_factors(sample_times_s,
                                                                    radar.wavelength_m))
                leaf_amplitude = (leaves.amplitude[:, None] * np.sqrt(radar.samples_per_chirp)
                                  * (leaves.range_m < radar.max_range_m * 0.999)
                                  * range_gate_weight(leaves.range_m) * leaves.phasor)
                signal = signal + np.sum(leaf_amplitude * np.exp(
                    1j * 4 * np.pi * leaves.range_m / radar.wavelength_m), axis=0)
        if self.noise_enabled:
            signal = signal + (self.random.standard_normal(num_new)
                               + 1j * self.random.standard_normal(num_new)) * np.sqrt(0.5)
        return signal, sample_times_s

    def _stft_columns(self, segments):
        """dB spectrum of each slow-time segment (rows), noise floor at 0 dB."""
        window = segments.shape[1]
        if self.stft_window.size != window:
            self.stft_window = np.hanning(window)
            self.noise_power_stft = float(np.sum(self.stft_window ** 2))
        if self.mti_enabled:
            segments = segments - segments.mean(axis=1, keepdims=True)  # zero-Doppler notch
        spectrum = np.fft.fftshift(np.fft.fft(segments * self.stft_window[None, :], axis=1),
                                   axes=1)
        return 10 * np.log10(_power(spectrum) / self.noise_power_stft + _TINY)

    def _spectrogram(self, end_time_s: float):
        """STFT of the slow-time signal: returns new columns (dB) and their times."""
        radar = self.params
        chirp_s = radar.chirp_duration_s
        new_samples, new_times_s = self._slow_time_signal(end_time_s)
        window, hop = self.effective_stft_window, self.effective_stft_hop
        if new_samples.size:
            # keep the last slow_time_history_s seconds of raw signal for on-demand analysis
            max_kept = int(self.slow_time_history_s * self.slow_time_sample_rate_hz)
            self._slow_time_history = np.concatenate(
                [self._slow_time_history, new_samples])[-max_kept:]
            self._slow_time_history_end_s = new_times_s[-1] + chirp_s

        if self.frame_gaps_enabled:
            # a real radar's slow time stops between frames: one STFT per chirp burst
            if not new_samples.size:
                return np.zeros((0, window)), np.zeros(0)
            bursts = new_samples.reshape(-1, radar.chirps_per_frame)        # (frames, M)
            burst_starts_s = new_times_s[::radar.chirps_per_frame]
            num_columns = (radar.chirps_per_frame - window) // hop + 1
            offsets = np.arange(num_columns)[:, None] * hop + np.arange(window)[None, :]
            segments = bursts[:, offsets].reshape(-1, window)
            column_times_s = (burst_starts_s[:, None]
                              + (np.arange(num_columns) * hop + window / 2)[None, :] * chirp_s
                              ).ravel()
            return self._stft_columns(segments), column_times_s

        first_new_time_s = new_times_s[0] if new_samples.size else self._next_slow_time_s
        buffer_start_s = first_new_time_s - self._slow_time_buffer.size * chirp_s
        samples = np.concatenate([self._slow_time_buffer, new_samples])
        if samples.size < window:
            self._slow_time_buffer = samples
            return np.zeros((0, window)), np.zeros(0)
        num_columns = (samples.size - window) // hop + 1
        segment_index = np.arange(num_columns)[:, None] * hop + np.arange(window)[None, :]
        column_times_s = buffer_start_s + (np.arange(num_columns) * hop + window / 2) * chirp_s
        self._slow_time_buffer = samples[num_columns * hop:]            # keep for overlap
        return self._stft_columns(samples[segment_index]), column_times_s

    # ------------------------------------------------------------ main step
    def step(self, time_s: float) -> FrameResult:
        """Simulate and process one frame starting at time_s."""
        range_cube, if_samples = self.simulate_range_cube(time_s)       # (K, M, N) after range FFT
        if self.mti_enabled:
            # static clutter removal: subtract the average over chirps (zero-Doppler notch)
            range_cube = range_cube - range_cube.mean(axis=1, keepdims=True)
        range_profile = np.mean(_power(range_cube), axis=(0, 1)) / self.noise_power_range_fft

        # Doppler FFT over chirps, then add the power of all rx channels
        range_doppler_cube = np.fft.fftshift(
            np.fft.fft(range_cube * self.doppler_window[None, :, None], axis=1), axes=1)
        range_doppler_power = (np.sum(_power(range_doppler_cube), axis=0)
                               / self.noise_power_range_doppler).T     # (range bin, Doppler bin)

        # range-azimuth: spatial covariance per range bin + Bartlett beamformer a^H R a
        tapered = (range_cube * self.antenna_taper[:, None, None].astype(np.float32)
                   ).transpose(2, 0, 1)                                 # (N, K, M)
        spatial_covariance = tapered @ np.conj(tapered).transpose(0, 2, 1)   # (N, K, K)
        steering = self.steering_vectors.astype(np.complex64)                 # (A, K)
        range_angle_power = np.real(np.sum((spatial_covariance @ steering.T)
                                           * np.conj(steering.T)[None], axis=1)
                                    ).T / self.noise_power_range_azimuth      # (A, N)
        range_angle_power = np.maximum(range_angle_power, 0.0)   # float32 round-off can dip < 0
        bird_eye_power = range_angle_power[self.bird_eye_angle_bin, self.bird_eye_range_bin]
        bird_eye_power = np.where(self.bird_eye_in_range, bird_eye_power, _TINY)

        detections = (self._detect(range_doppler_power, range_doppler_cube)
                      if self.cfar_enabled else [])
        spectrogram_db, spectrogram_times_s = self._spectrogram(time_s)

        return FrameResult(
            time_s=time_s,
            if_samples=if_samples,
            range_profile_db=10 * np.log10(range_profile + _TINY),
            range_doppler_db=10 * np.log10(range_doppler_power + _TINY),
            range_azimuth_db=10 * np.log10(bird_eye_power + _TINY),
            spectrogram_columns_db=spectrogram_db,
            spectrogram_column_times_s=spectrogram_times_s,
            detections=detections,
            truth=self.ground_truth(time_s, detections),
        )

    def _detect(self, range_doppler_power, range_doppler_cube):
        """CFAR + angle estimate. The array only measures the angle off its axis, not
        elevation, so detections are placed at (slant range, that angle) on the ground."""
        radar = self.params
        mask = ca_cfar_2d(range_doppler_power, threshold_db=self.cfar_threshold_db)
        range_bins, doppler_bins = np.nonzero(mask)
        if range_bins.size == 0:
            return []
        strongest_first = np.argsort(range_doppler_power[range_bins, doppler_bins])[::-1]
        strongest_first = strongest_first[: self.max_detections]
        range_bins, doppler_bins = range_bins[strongest_first], doppler_bins[strongest_first]
        ranges_m = radar.range_bin_centers_m()[range_bins]
        velocities_mps = radar.velocity_bin_centers_mps()[doppler_bins]
        # one antenna snapshot per detection, beamformed over the angle grid
        snapshots = range_doppler_cube[:, doppler_bins, range_bins].T * self.antenna_taper[None, :]
        angle_spectrum = np.abs(snapshots @ np.conj(self.steering_vectors).T) ** 2   # (D, A)
        azimuths = np.radians(self.angle_grid_deg[np.argmax(angle_spectrum, axis=1)])
        detections = []
        for range_m, velocity, azimuth, power in zip(ranges_m, velocities_mps, azimuths,
                                                     range_doppler_power[range_bins, doppler_bins]):
            detections.append(Detection(
                range_m=float(range_m), velocity_mps=float(velocity),
                azimuth_deg=float(np.degrees(azimuth)),
                x_m=float(range_m * np.sin(azimuth)), y_m=float(range_m * np.cos(azimuth)),
                power_db=float(10 * np.log10(power + _TINY))))
        return detections

    def ground_truth(self, time_s: float, detections=()):
        """True geometry and predicted SNR of every target, and whether CFAR found it."""
        radar = self.params
        step_s = 1e-3
        truths = []
        for target in self.targets:
            position, _, _ = target.body_state(np.array([time_s, time_s + step_s]))
            range_m, azimuth, elevation, _ = _look_angles(self.to_radar_frame(position))
            radial_velocity = (range_m[1] - range_m[0]) / step_s
            range_m, azimuth, elevation = range_m[0], azimuth[0], elevation[0]
            snr = radar.snr_per_sample(range_m, target.total_rcs_m2(),
                                       radar.beam_gain(azimuth, elevation))
            snr_db = 10 * np.log10(snr * radar.map_snr_gain + _TINY)
            if range_m >= radar.max_range_m:
                snr_db = -np.inf
            detected = False
            velocity_span = 2 * radar.max_velocity_mps
            range_tolerance = 2.5 * radar.range_resolution_m + (5.0 if target.kind == "flock" else 0.0)
            for detection in detections:
                # compare speeds modulo the Doppler span (aliasing)
                speed_error = ((detection.velocity_mps - radial_velocity + velocity_span / 2)
                               % velocity_span - velocity_span / 2)
                if (abs(detection.range_m - range_m) <= range_tolerance
                        and abs(speed_error) <= 2.5 * radar.velocity_resolution_mps):
                    detected = True
                    break
            truths.append(TargetTruth(
                name=target.name, x_m=float(position[0, 0]), y_m=float(position[0, 1]),
                z_m=float(position[0, 2]), range_m=float(range_m),
                radial_velocity_mps=float(radial_velocity),
                azimuth_deg=float(np.degrees(azimuth)), elevation_deg=float(np.degrees(elevation)),
                snr_db=float(snr_db), detected=detected))
        return truths

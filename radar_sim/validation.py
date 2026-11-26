"""Compare the simulator with real radar recordings.

Real and simulated data go through the *same* processing:

    beat samples -> Hann window + range FFT -> range matrix (chirps x range bins)
    -> static clutter removal per range bin -> STFT per range bin -> power summed over
    the chosen range bins -> micro-Doppler spectrogram -> signature metrics

Supported recording format: the Ancortek .dat files of the University of Glasgow
"Radar signatures of human activities" dataset (DOI 10.5525/gla.researchdata.848): a
text column of complex numbers. The first four values are the carrier frequency, the
chirp duration, the samples per chirp and the bandwidth; then the beat samples follow,
chirp after chirp.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import SPEED_OF_LIGHT, RadarParams


# ------------------------------------------------------------------ loading
def load_ancortek_dat(path) -> tuple[dict, np.ndarray]:
    """Read an Ancortek .dat recording. Returns (header, beat samples (chirps, N))."""
    text = Path(path).read_text(encoding="ascii", errors="strict")
    tokens = text.replace(" ", "").replace("\t", "").replace("i", "j").split()
    values = np.array([complex(token) for token in tokens])
    if values.size < 5:
        raise ValueError(f"{path}: too short to be an Ancortek recording")
    chirp = float(values[1].real)
    if chirp > 0.05:              # the Glasgow files store it in milliseconds ("1.000000")
        chirp *= 1e-3
    header = {"carrier_freq_hz": float(values[0].real),
              "chirp_duration_s": chirp,
              "samples_per_chirp": int(round(values[2].real)),
              "bandwidth_hz": float(values[3].real)}
    samples = header["samples_per_chirp"]
    num_chirps = (values.size - 4) // samples
    return header, values[4:4 + num_chirps * samples].reshape(num_chirps, samples)


def radar_from_header(header: dict, **changes) -> RadarParams:
    """Simulator parameters matching a recording (continuous chirping, one channel)."""
    settings = dict(carrier_freq_hz=header["carrier_freq_hz"],
                    bandwidth_hz=header["bandwidth_hz"],
                    chirp_duration_s=header["chirp_duration_s"],
                    samples_per_chirp=header["samples_per_chirp"],
                    chirps_per_frame=128, num_rx_channels=1)
    settings["frame_period_s"] = settings["chirps_per_frame"] * settings["chirp_duration_s"]
    settings.update(changes)
    return RadarParams(**settings)


# --------------------------------------------------------------- processing
def range_matrix(beat_samples: np.ndarray) -> np.ndarray:
    """Hann-windowed range FFT of every chirp (the simulator's window)."""
    num_samples = beat_samples.shape[1]
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(num_samples) / num_samples)
    return np.fft.fft(beat_samples * window[None, :], axis=1)


def simulate_range_matrix(simulator, duration_s: float, channel: int = 0) -> np.ndarray:
    """Range matrix (chirps, N) of the simulator for continuous chirping."""
    radar = simulator.params
    burst_s = radar.chirps_per_frame * radar.chirp_duration_s
    if abs(radar.frame_period_s - burst_s) > 1e-9:
        raise ValueError("simulate_range_matrix needs continuous chirping: "
                         "frame_period_s = chirps_per_frame * chirp_duration_s")
    num_chirps = int(round(duration_s / radar.chirp_duration_s))
    frames = []
    for frame in range(int(np.ceil(num_chirps / radar.chirps_per_frame))):
        cube, _ = simulator.simulate_range_cube(frame * burst_s)
        frames.append(cube[channel])
    return np.concatenate(frames, axis=0)[:num_chirps]


def micro_doppler(matrix: np.ndarray, radar: RadarParams, range_bins=(2, 20),
                  window_s: float = 0.2, hop_s: float = 0.01, fft_size: int = 256,
                  remove_static: bool = True):
    """Micro-Doppler spectrogram (dB, columns x Doppler bins), velocities and times.

    Every range bin in [range_bins[0], range_bins[1]) gets its own STFT; their powers
    are summed (non-coherently), which is the usual processing for these datasets.
    """
    prf = 1.0 / radar.chirp_duration_s
    window = int(round(window_s * prf))
    hop = max(1, int(round(hop_s * prf)))
    fft_size = max(fft_size, window)
    slow_time = matrix[:, range_bins[0]:range_bins[1]].T                 # (bins, chirps)
    num_columns = (slow_time.shape[1] - window) // hop + 1
    taper = np.hanning(window)
    index = np.arange(num_columns)[:, None] * hop + np.arange(window)[None, :]
    power = np.zeros((num_columns, fft_size))
    for row in slow_time:
        segments = row[index]                                            # (columns, window)
        if remove_static:
            segments = segments - segments.mean(axis=1, keepdims=True)
        spectrum = np.fft.fftshift(np.fft.fft(segments * taper, n=fft_size, axis=1), axes=1)
        power += np.abs(spectrum) ** 2
    frequencies = (np.arange(fft_size) - fft_size // 2) / fft_size * prf
    velocities = frequencies * radar.wavelength_m / 2.0
    times = (np.arange(num_columns) * hop + window / 2) / prf
    return 10 * np.log10(power + 1e-30), velocities, times


# ------------------------------------------------------------------- metrics
def signature_metrics(spectrogram_db: np.ndarray, velocities: np.ndarray, times: np.ndarray,
                      envelope_margin_db: float = 10.0, active_margin_db: float = 20.0,
                      envelope_below_peak_db: float = 30.0):
    """Physical numbers that describe a walking signature, comparable real vs simulated.

    torso_speed_mps:    median |speed| of the strongest Doppler line (the torso)
    envelope_speed_mps: median of the fastest speed whose power is within
                        envelope_below_peak_db of the column's peak (and above the noise),
                        on the torso's side (feet and hands). Relative to the peak, so it
                        does not depend on how noisy the recording is.
    step_rate_hz:       main rhythm of the envelope (one peak per step)
    spread_mps:         width holding 90 % of the power around the torso
    profile:            mean normalised power vs (speed - torso speed), on 'profile_axis'
    """
    noise_db = float(np.median(spectrogram_db))
    peak_db = spectrogram_db.max(axis=1)
    active = peak_db > noise_db + active_margin_db
    if active.sum() < 10:
        raise ValueError("no clear target in the spectrogram")
    strongest = velocities[np.argmax(spectrogram_db, axis=1)]
    above = ((spectrogram_db > noise_db + envelope_margin_db)
             & (spectrogram_db > peak_db[:, None] - envelope_below_peak_db))
    envelope = np.zeros(times.size)
    for column in np.nonzero(active)[0]:
        same_side = above[column] & (np.sign(velocities) == np.sign(strongest[column]))
        envelope[column] = np.abs(velocities[same_side]).max() if same_side.any() else 0.0

    # step rhythm: fill inactive columns, remove slow trends, strongest line 0.8-4 Hz
    filled = np.interp(times, times[active], envelope[active])
    step_s = times[1] - times[0]
    smooth = int(max(1, round(1.0 / step_s)))
    trend = np.convolve(filled, np.ones(smooth) / smooth, mode="same")
    rhythm = np.abs(np.fft.rfft((filled - trend) * np.hanning(filled.size)))
    rhythm_hz = np.fft.rfftfreq(filled.size, step_s)
    band = (rhythm_hz > 0.8) & (rhythm_hz < 4.0)
    step_rate = float(rhythm_hz[band][np.argmax(rhythm[band])])

    # power profile around the torso, torso direction made positive
    axis = np.linspace(-6.0, 6.0, 241)
    profiles = []
    for column in np.nonzero(active)[0]:
        sign = 1.0 if strongest[column] >= 0 else -1.0
        linear = 10 ** ((spectrogram_db[column] - peak_db[column]) / 10)
        profiles.append(np.interp(axis, np.sort(sign * velocities - abs(strongest[column])),
                                  linear[np.argsort(sign * velocities)], left=0, right=0))
    profile = np.mean(profiles, axis=0)
    cumulative = np.cumsum(profile) / profile.sum()
    spread = float(np.interp(0.95, cumulative, axis) - np.interp(0.05, cumulative, axis))
    return {"torso_speed_mps": float(np.median(np.abs(strongest[active]))),
            "envelope_speed_mps": float(np.median(envelope[active])),
            "step_rate_hz": step_rate, "spread_mps": spread,
            "active_fraction": float(active.mean()), "noise_db": noise_db,
            "profile": profile, "profile_axis": axis}


def compare_profiles(real: dict, simulated: dict) -> float:
    """Similarity of two Doppler power profiles: correlation of their dB shapes (1 = same)."""
    a = 10 * np.log10(real["profile"] + 1e-6)
    b = 10 * np.log10(simulated["profile"] + 1e-6)
    return float(np.corrcoef(a, b)[0, 1])


def range_bins_for(radar: RadarParams, near_m: float, far_m: float) -> tuple[int, int]:
    """Range-FFT bins covering [near_m, far_m]."""
    resolution = SPEED_OF_LIGHT / (2 * radar.bandwidth_hz)
    return int(np.floor(near_m / resolution)), int(np.ceil(far_m / resolution)) + 1


# ------------------------------------------------- recording vs simulation
# Ancortek SDR-KIT 580B as described in the Glasgow dataset readme: +18 dBm, Yagi ~17 dBi.
# Its receiver imperfections are not published, so the comparison uses an ideal receiver
# (the processing removes static returns anyway).
ANCORTEK_RADAR = dict(tx_power_dbm=18.0, antenna_gain_dbi=17.0, azimuth_beamwidth_deg=30.0,
                      elevation_beamwidth_deg=30.0, noise_figure_db=10.0,
                      hardware_impairments=False)


def walk_geometry(matrix, radar, chirps_per_column=100):
    """Range of the strongest moving thing over time, as (times, ranges)."""
    usable = matrix.shape[1] // 2                      # first half of the bins: positive ranges
    columns = matrix.shape[0] // chirps_per_column
    blocks = matrix[:columns * chirps_per_column, :usable].reshape(
        columns, chirps_per_column, usable)
    moving = blocks - blocks.mean(axis=1, keepdims=True)
    power = np.mean(np.abs(moving) ** 2, axis=1)       # (columns, bins)
    power[:, :2] = 0.0                                 # skip leakage / DC bins
    ranges = np.argmax(power, axis=1) * radar.range_resolution_m
    times = (np.arange(columns) + 0.5) * chirps_per_column * radar.chirp_duration_s
    return times, ranges


# Limb echo strength that best matches the six Glasgow walking recordings at 5.8 GHz, for
# both the 14-segment body (spread 0.58 vs 0.67 m/s real, profile match 0.95) and the old
# 8-point body. Real limbs echo far less than the geometric-optics ellipsoid predicts at this
# band (legs are only ~2 wavelengths wide; clothing). Not a general default: at 77 GHz limbs
# are optically large and need their own calibration.
FITTED_LIMB_RCS_SCALE_5P8GHZ = 0.03


def simulated_walker(near_m, far_m, speed_mps, limb_rcs_scale=1.0):
    """A person walking straight toward / away from the radar between near_m and far_m."""
    from .targets import Target
    return Target(name="Walker", kind="pedestrian", motion="back_and_forth", start_x_m=0.0,
                  start_y_m=near_m, altitude_m=0.0, speed_mps=speed_mps, heading_deg=0.0,
                  rcs_dbsm=-1.0, patrol_length_m=max(far_m - near_m, 0.5),
                  limb_rcs_scale=limb_rcs_scale)


@dataclass
class RecordingComparison:
    name: str
    radar: RadarParams
    duration_s: float
    near_m: float
    far_m: float
    real_db: np.ndarray            # (columns, Doppler bins)
    simulated_db: np.ndarray
    velocities_mps: np.ndarray
    times_s: np.ndarray
    real: dict                     # signature_metrics of the recording
    simulated: dict                # signature_metrics of the simulation
    profile_correlation: float
    track_times_s: np.ndarray = None    # measured body track the simulation replays
    track_ranges_m: np.ndarray = None
    description: dict = None            # what is in the recording (file name + motion)
    body_line_error_mps: float = 0.0    # rms difference of the body speed lines (sim - real)


def compare_recording(path, radar_settings=None, seed=1,
                      limb_rcs_scale=FITTED_LIMB_RCS_SCALE_5P8GHZ) -> RecordingComparison:
    """Measure the walk in a recording, simulate the same walk, process both identically."""
    from .simulator import RadarSimulator
    path = Path(path)
    header, beat = load_ancortek_dat(path)
    radar = radar_from_header(header, **(radar_settings or ANCORTEK_RADAR))
    real_matrix = range_matrix(beat)
    duration_s = beat.shape[0] * radar.chirp_duration_s
    _, ranges = walk_geometry(real_matrix, radar)
    near, far = float(np.percentile(ranges, 10)), float(np.percentile(ranges, 90))
    bins = (max(int(near / radar.range_resolution_m) - 3, 2),
            int(far / radar.range_resolution_m) + 4)
    real_db, velocities, times = micro_doppler(real_matrix, radar, range_bins=bins)
    real = signature_metrics(real_db, velocities, times)

    # the simulated person replays the real person's measured body motion, second by
    # second, so both pictures can be compared at the same moment
    track_times, track_ranges = measure_body_track(real_matrix, radar, bins)
    motion = describe_motion(track_times, track_ranges)
    walker = simulated_walker(near, far, max(motion["mean_speed_mps"], 0.1), limb_rcs_scale)
    walker = walker.copy(motion="recorded", start_y_m=float(track_ranges[0]),
                         track_times_s=tuple(track_times), track_ranges_m=tuple(track_ranges))
    simulator = RadarSimulator(radar, [walker], seed=seed)
    simulator.ground_type = "off"            # indoor lab: no floor-bounce model
    simulator.clutter_enabled = False        # static clutter is removed by the processing
    simulated_db, _, _ = micro_doppler(simulate_range_matrix(simulator, duration_s), radar,
                                       range_bins=bins)
    simulated = signature_metrics(simulated_db, velocities, times)

    def body_line(spectrogram_db):
        return velocities[np.argmax(spectrogram_db, axis=1)]
    line_error = float(np.sqrt(np.mean((body_line(simulated_db) - body_line(real_db)) ** 2)))
    description = {**describe_glasgow_name(path.name), **motion,
                   "duration_s": duration_s}
    return RecordingComparison(path.name, radar, duration_s, near, far, real_db, simulated_db,
                               velocities, times, real, simulated,
                               compare_profiles(real, simulated), track_times, track_ranges,
                               description, line_error)


# ------------------------------------------------------- measured body track
def measure_body_track(matrix, radar, range_bins=None, smooth_s=0.15):
    """The body's distance from the radar over time, measured from a range matrix.

    The body is the strongest Doppler line: its speed is read in every spectrogram column
    (refined between bins), smoothed, and added up into a position. The position is anchored
    to the coarse range track (where the moving echo sits in range), and the Doppler sign is
    checked against that track. Returns (times, ranges).
    """
    coarse_times, coarse_ranges = walk_geometry(matrix, radar)
    if range_bins is None:
        near, far = np.percentile(coarse_ranges, 10), np.percentile(coarse_ranges, 90)
        range_bins = (max(int(near / radar.range_resolution_m) - 3, 2),
                      int(far / radar.range_resolution_m) + 4)
    spectrogram_db, velocities, times = micro_doppler(matrix, radar, range_bins=range_bins)
    noise_db = np.median(spectrogram_db)
    peak = np.argmax(spectrogram_db, axis=1)
    columns = np.arange(times.size)
    speed = np.empty(times.size)
    for column in columns:                       # power-weighted centre of the peak +-2 bins
        window = np.arange(max(peak[column] - 2, 0), min(peak[column] + 3, velocities.size))
        weights = 10 ** ((spectrogram_db[column, window] - spectrogram_db[column].max()) / 10)
        speed[column] = np.sum(weights * velocities[window]) / np.sum(weights)
    clear = spectrogram_db.max(axis=1) > noise_db + 20.0
    if clear.sum() >= 2:
        speed = np.interp(times, times[clear], speed[clear])
    step_s = times[1] - times[0]
    width = max(int(round(smooth_s / step_s)), 1)
    padded = np.pad(speed, width, mode="edge")
    speed = np.convolve(padded, np.ones(width) / width, mode="same")[width:-width]
    position = np.concatenate([[0.0], np.cumsum(0.5 * (speed[1:] + speed[:-1]) * step_s)])
    on_coarse = np.interp(coarse_times, times, position)
    if np.corrcoef(on_coarse, coarse_ranges)[0, 1] < 0:      # opposite Doppler sign convention
        position = -position
        on_coarse = -on_coarse
    return times, position + np.median(coarse_ranges - on_coarse)


# ------------------------------------------- the Glasgow dataset's file names
GLASGOW_ACTIVITIES = {1: "walking back and forth", 2: "sitting down on a chair",
                      3: "standing up from a chair", 4: "bending to pick up an object",
                      5: "drinking from a cup or glass", 6: "simulated frontal fall"}
# December 2017, University of Glasgow laboratory room (readme of the dataset):
# subject -> (age, height cm, gender); all right-handed except where unknown.
GLASGOW_SUBJECTS_DEC_2017 = {
    "P36": (27, 182, "male"), "P37": (27, 176, "male"), "P38": (28, 182, "male"),
    "P39": (23, 182, "male"), "P40": (22, 183, "male"), "P41": (23, 185, "male"),
    "P42": (22, 180, "male"), "P43": (25, 181, "male"), "P44": (27, 167, "male"),
    "P45": (25, 173, "male"), "P46": (31, 167, "male"), "P47": (27, 180, "male"),
    "P48": (34, 172, "male"), "P50": (24, 182, "male"), "P51": (26, 178, "male"),
    "P52": (26, 170, "male"), "P53": (21, 180, "male"), "P54": (21, 180, "male"),
    "P55": (23, 188, "male"), "P56": (32, 170, "male")}


def describe_glasgow_name(name) -> dict:
    """Decode a file name like 1P36A01R01.dat: activity, subject, repetition (+ subject data)."""
    import re
    match = re.match(r"(\d)P(\d+)A(\d+)R(\d+)", Path(name).stem)
    if match is None:
        return {}
    activity, subject, _, repetition = match.groups()
    subject = f"P{int(subject):02d}"
    info = {"activity": GLASGOW_ACTIVITIES.get(int(activity), f"activity {activity}"),
            "subject": subject, "repetition": int(repetition)}
    if subject in GLASGOW_SUBJECTS_DEC_2017:
        age, height, gender = GLASGOW_SUBJECTS_DEC_2017[subject]
        info.update(age=age, height_cm=height, gender=gender,
                    place="University of Glasgow laboratory room, December 2017")
    return info


def describe_motion(times, ranges, stop_speed_mps=0.15) -> dict:
    """Plain numbers about a measured walk: span, speeds, direction changes."""
    speed = np.gradient(ranges, times)
    moving = np.abs(speed) > stop_speed_mps
    direction = np.sign(speed[moving])
    turns = int(np.sum(direction[1:] != direction[:-1]))
    first = "toward the radar" if direction.size and direction[0] < 0 else "away from the radar"
    return {"nearest_m": float(np.min(ranges)), "farthest_m": float(np.max(ranges)),
            "mean_speed_mps": float(np.mean(np.abs(speed[moving]))) if moving.any() else 0.0,
            "peak_speed_mps": float(np.max(np.abs(speed))),
            "turns": turns, "starts": first,
            "moving_fraction": float(np.mean(moving))}

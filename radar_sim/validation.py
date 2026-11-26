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
                      envelope_margin_db: float = 10.0, active_margin_db: float = 20.0):
    """Physical numbers that describe a walking signature, comparable real vs simulated.

    torso_speed_mps:    median |speed| of the strongest Doppler line (the torso)
    envelope_speed_mps: median of the fastest speed with power > noise + margin, on the
                        torso's side (feet and hands)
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
    above = spectrogram_db > noise_db + envelope_margin_db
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

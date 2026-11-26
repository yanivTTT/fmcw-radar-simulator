"""Imperfections of a low-cost FMCW radar chip.

All of these are what makes data from a real board look different from an ideal radar:

* IF high-pass filter: cuts very low beat frequencies (very near targets, leakage, DC).
* Tx -> Rx leakage: part of the transmitted chirp couples straight into the receiver,
  giving a very strong echo at almost zero range.
* DC offset: a constant added by the receiver / ADC.
* I/Q imbalance: the I and Q branches differ slightly in gain and phase, which creates a
  weaker "image" of every target at the mirrored (negative) beat frequency.
* LO phase noise: the oscillator's phase jitters. After dechirping, the jitter of the
  echo and of the reference partly cancel (range correlation): a near target stays
  clean, a far strong one gets a "skirt" of noise around it in range.
* ADC: finite number of bits (quantisation noise) and a full scale (clipping).

Units: amplitudes are per ADC sample, in units where thermal noise has power 1.
"""
from __future__ import annotations

import numpy as np

from .config import BOLTZMANN_CONSTANT, REFERENCE_TEMPERATURE_K, SPEED_OF_LIGHT

LEAKAGE_RANGE_M = 0.05     # equivalent one-way range of antenna coupling + radome reflection


def if_filter_gain(beat_freq_hz, radar):
    """Amplitude gain of the IF high-pass filter: (f/fc)^n / sqrt(1 + (f/fc)^(2n))."""
    beat_freq_hz = np.abs(np.asarray(beat_freq_hz, dtype=float))
    if not radar.hardware_impairments or radar.if_highpass_hz <= 0.0:
        return np.ones_like(beat_freq_hz)
    ratio = (beat_freq_hz / radar.if_highpass_hz) ** radar.if_highpass_order
    return ratio / np.sqrt(1.0 + ratio ** 2)


def phase_noise_dbc_hz(offset_hz, radar):
    """Single-sideband phase noise L(f): -20 dB/decade from its 1 MHz value, with a floor."""
    offset_hz = np.maximum(np.abs(np.asarray(offset_hz, dtype=float)), 1e4)
    level = radar.phase_noise_dbc_hz_at_1mhz - 20.0 * np.log10(offset_hz / 1e6)
    return np.maximum(level, radar.phase_noise_floor_dbc_hz)


def phase_noise_skirt_power(peak_amplitude, delay_s, beat_bin, radar):
    """Expected skirt power per range bin (N,), relative to the per-bin thermal noise.

    power = |a|^2 * Fs * L(df) * 4 sin^2(pi df tau)   (times sum w^2, like the noise)
    df is the offset from the target's beat frequency; tau its round-trip delay.
    """
    num_samples = radar.samples_per_chirp
    offset_bins = np.mod(np.arange(num_samples) - beat_bin + num_samples / 2,
                         num_samples) - num_samples / 2
    offset_hz = offset_bins / radar.chirp_duration_s           # bin spacing = 1 / T_chirp
    level = 10 ** (phase_noise_dbc_hz(offset_hz, radar) / 10)
    correlation = 4 * np.sin(np.pi * offset_hz * delay_s) ** 2
    return (np.abs(peak_amplitude) ** 2 * radar.adc_sample_rate_hz * level * correlation)


def phase_noise_skirt(peak_amplitude, delay_s, beat_bin, radar, rng, num_chirps):
    """Random phase-noise skirt (M, N) to add to one channel's range spectrum.

    It is independent from chirp to chirp and the same in every receive channel (one LO);
    the caller multiplies it by the scatterer's antenna phase.
    """
    num_samples = radar.samples_per_chirp
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(num_samples) / num_samples)
    variance = phase_noise_skirt_power(peak_amplitude, delay_s, beat_bin, radar) * np.sum(
        window ** 2)
    draws = (rng.standard_normal((num_chirps, num_samples))
             + 1j * rng.standard_normal((num_chirps, num_samples))) * np.sqrt(0.5)
    return (draws * np.sqrt(variance)[None, :]).astype(np.complex64)


def iq_coefficients(radar):
    """y = alpha x + beta conj(x) for gain imbalance g and phase imbalance phi."""
    gain = 10 ** (radar.iq_gain_imbalance_db / 20)
    phase = np.radians(radar.iq_phase_imbalance_deg)
    return (1 + gain * np.exp(-1j * phase)) / 2, (1 - gain * np.exp(1j * phase)) / 2


def apply_iq_imbalance(range_cube, radar):
    """Y[k] = alpha X[k] + beta conj(X[-k]) on the range axis (the last axis)."""
    if not radar.hardware_impairments:
        return range_cube
    alpha, beta = iq_coefficients(radar)
    mirrored = np.roll(range_cube[..., ::-1], 1, axis=-1)          # X[(-k) mod N]
    return (alpha * range_cube + beta * np.conj(mirrored)).astype(range_cube.dtype)


def adc_step_and_full_scale(radar):
    """LSB and full scale in thermal-noise units (noise is 1/sqrt(2) rms per I or Q)."""
    lsb = np.sqrt(0.5) / max(radar.adc_noise_lsb, 1e-9)
    return lsb, 2.0 ** (radar.adc_bits - 1) * lsb


def quantise(samples, radar):
    """Round I and Q to the ADC step and clip them to the full scale."""
    lsb, full_scale = adc_step_and_full_scale(radar)

    def convert(values):
        return np.clip(np.round(values / lsb) * lsb, -full_scale, full_scale - lsb)
    return convert(samples.real) + 1j * convert(samples.imag)


def shaped_noise(shape, radar, rng):
    """Thermal noise samples (unit power where the IF filter is flat).

    Most receiver noise comes from the front end (LNA, mixer), before the IF high-pass
    filter, so that share is shaped by the filter like the echoes; the rest (IF amplifier,
    ADC) is white.
    """
    noise = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) * np.sqrt(0.5)
    if not radar.hardware_impairments or radar.if_highpass_hz <= 0.0:
        return noise
    num_samples = shape[-1]
    signed_bins = np.fft.fftfreq(num_samples) * num_samples
    gain = if_filter_gain(np.abs(signed_bins) / radar.chirp_duration_s, radar)
    share = radar.front_end_noise_fraction
    shaping = np.sqrt((1.0 - share) + share * gain ** 2)
    return np.fft.ifft(np.fft.fft(noise, axis=-1) * shaping, axis=-1)


def adc_round_trip(range_cube, range_window, radar, remove_dc=False, noise_rng=None):
    """Go back to ADC samples, quantise and clip them, and redo the range FFT.

    ifft(range spectrum) = samples x window. Dividing by the window recovers the samples
    wherever the window is not tiny; the few edge samples where it is are passed through
    unchanged (their contribution is multiplied by that same tiny window anyway).

    noise_rng: add the thermal noise here, in time (unit power per sample), before the
    ADC, as in a real receiver. (Noise added to the spectrum beforehand would not be
    windowed and would blow up when divided by the window.)
    remove_dc: subtract each chirp's mean sample after the ADC, the standard first
    processing step of real radar pipelines (it removes the DC offset). The mean is
    window-weighted, so the edge samples do not disturb it.
    """
    if not radar.hardware_impairments:
        return range_cube
    windowed = np.fft.ifft(range_cube, axis=-1)
    window = np.asarray(range_window, dtype=float)
    valid = window > 1e-3
    samples = np.where(valid, windowed / np.where(valid, window, 1.0), 0.0)
    if noise_rng is not None:
        noise = shaped_noise(samples.shape, radar, noise_rng)
        samples = samples + noise
        windowed = windowed + noise * window
    digital = quantise(samples, radar)
    if remove_dc:
        weights = np.where(valid, window, 0.0)
        digital = digital - (np.sum(digital * weights, axis=-1, keepdims=True)
                             / np.sum(weights))
    converted = np.where(valid, digital * window, windowed)
    return np.fft.fft(converted, axis=-1).astype(range_cube.dtype)


def leakage_amplitude(radar):
    """Per-sample amplitude (noise units, before the IF filter) and beat frequency of the
    Tx -> Rx leakage: P_leak = P_t - isolation."""
    if not radar.hardware_impairments:
        return 0.0, 0.0
    leak_w = 10 ** ((radar.tx_power_dbm - 30.0 - radar.tx_rx_isolation_db) / 10)
    noise_w = (BOLTZMANN_CONSTANT * REFERENCE_TEMPERATURE_K * radar.adc_sample_rate_hz
               * 10 ** (radar.noise_figure_db / 10))
    beat_hz = radar.chirp_slope_hz_per_s * 2 * LEAKAGE_RANGE_M / SPEED_OF_LIGHT
    return float(np.sqrt(leak_w / noise_w)), float(beat_hz)


def dc_offset_amplitude(radar):
    """Per-sample amplitude of the receiver DC offset (noise units)."""
    if not radar.hardware_impairments:
        return 0.0
    return float(np.sqrt(10 ** (radar.dc_offset_db / 10)))

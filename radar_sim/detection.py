"""Detection statistics for the CFAR detector on the range-Doppler map.

The range-Doppler map is the average power of K receive channels, normalised so that
noise has mean 1. In one cell:

    noise only:      Y = (1/K) * sum_k |n_k|^2            (K * Y ~ Gamma(K, 1))
    noise + target:  Y = (1/K) * sum_k |a * sqrt(SNR) + n_k|^2

n_k is complex Gaussian noise with unit power, SNR the per-channel signal-to-noise
ratio after the range and Doppler FFTs, and `a` the target's fluctuation (1 for a
steady target, random for Swerling 1 / 3; the same in all channels).

A cell is a detection when Y > T. The threshold T comes from the false-alarm rate
(Pfa): the chance that noise alone crosses it.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

SNR_TABLE_DB = np.arange(-10.0, 50.01, 0.25)
MONTE_CARLO_DRAWS = 6000


def _log_upper_gamma_regularized(k: int, x: float) -> float:
    """log Q(k, x) = log( e^-x * sum_{i<k} x^i / i! ) for integer k (exact)."""
    if x <= 0.0:
        return 0.0
    terms = [i * math.log(x) - math.lgamma(i + 1) for i in range(k)]
    largest = max(terms)
    return -x + largest + math.log(sum(math.exp(term - largest) for term in terms))


@lru_cache(maxsize=256)
def threshold_for_pfa(pfa: float, num_channels: int) -> float:
    """CFAR threshold T (relative to the mean noise power) for a false-alarm rate.

    Solves P(Y > T) = Q(K, K T) = Pfa by bisection. K = 1 gives T = -ln(Pfa).
    """
    k = max(int(num_channels), 1)
    target = math.log(pfa)
    low, high = 0.0, 1.0
    while _log_upper_gamma_regularized(k, k * high) > target:
        high *= 2.0
    for _ in range(200):
        middle = 0.5 * (low + high)
        if _log_upper_gamma_regularized(k, k * middle) > target:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def _fluctuation_draws(rcs_model: str, rng, count):
    if rcs_model == "swerling0":
        return np.ones(count, dtype=complex)
    first = (rng.standard_normal(count) + 1j * rng.standard_normal(count)) * np.sqrt(0.5)
    if rcs_model == "swerling1":
        return first
    if rcs_model == "swerling3":
        second = (rng.standard_normal(count) + 1j * rng.standard_normal(count)) * np.sqrt(0.5)
        power = 0.5 * (np.abs(first) ** 2 + np.abs(second) ** 2)
        return np.sqrt(power) * np.exp(1j * np.angle(first))
    raise ValueError(f"unknown RCS model {rcs_model!r}")


@lru_cache(maxsize=128)
def _pd_table(num_channels: int, threshold: float, rcs_model: str) -> np.ndarray:
    """Pd at every SNR in SNR_TABLE_DB (Monte Carlo, fixed seed, so it is repeatable)."""
    k = max(int(num_channels), 1)
    rng = np.random.default_rng(12345)
    noise = (rng.standard_normal((MONTE_CARLO_DRAWS, k))
             + 1j * rng.standard_normal((MONTE_CARLO_DRAWS, k))) * np.sqrt(0.5)
    fluctuation = _fluctuation_draws(rcs_model, rng, MONTE_CARLO_DRAWS)[:, None]
    table = np.empty(SNR_TABLE_DB.size)
    for index, snr_db in enumerate(SNR_TABLE_DB):
        signal = fluctuation * np.sqrt(10 ** (snr_db / 10))
        cell_power = np.mean(np.abs(signal + noise) ** 2, axis=1)
        table[index] = np.mean(cell_power > threshold)
    return np.maximum.accumulate(table)          # remove Monte Carlo wiggles: Pd never falls


def probability_of_detection(snr_linear, num_channels, threshold, rcs_model="swerling0"):
    """Pd for a per-channel SNR (linear, after range + Doppler FFT and window loss)."""
    table = _pd_table(int(num_channels), float(threshold), rcs_model)
    snr_db = 10 * np.log10(np.maximum(np.asarray(snr_linear, dtype=float), 1e-30))
    return np.interp(snr_db, SNR_TABLE_DB, table, left=0.0, right=table[-1])


def snr_needed(pd: float, num_channels, threshold, rcs_model="swerling1") -> float:
    """Smallest per-channel SNR (linear) that gives probability of detection `pd`."""
    table = _pd_table(int(num_channels), float(threshold), rcs_model)
    above = np.nonzero(table >= pd)[0]
    if above.size == 0:
        return float(10 ** (SNR_TABLE_DB[-1] / 10))
    index = above[0]
    if index == 0:
        return float(10 ** (SNR_TABLE_DB[0] / 10))
    # linear interpolation between the two table points around pd
    fraction = (pd - table[index - 1]) / max(table[index] - table[index - 1], 1e-12)
    snr_db = SNR_TABLE_DB[index - 1] + fraction * (SNR_TABLE_DB[index] - SNR_TABLE_DB[index - 1])
    return float(10 ** (snr_db / 10))

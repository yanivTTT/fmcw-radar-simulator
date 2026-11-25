"""Radar parameters and the quantities derived from them (FMCW radar model)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SPEED_OF_LIGHT = 299_792_458.0        # [m/s]
BOLTZMANN_CONSTANT = 1.380649e-23     # [J/K]
REFERENCE_TEMPERATURE_K = 290.0       # standard noise temperature T0 [K]


@dataclass
class RadarParams:
    """FMCW radar configuration.

    The radar sits at the origin and looks along +y. Its receive antennas form a
    uniform linear array along x with half-wavelength spacing.
    """

    carrier_freq_hz: float = 77e9          # chirp start frequency
    bandwidth_hz: float = 200e6            # how far the chirp sweeps in frequency
    chirp_duration_s: float = 40e-6        # one chirp = time between chirps
    samples_per_chirp: int = 256           # ADC samples per chirp ("fast time")
    chirps_per_frame: int = 128            # chirps per frame ("slow time")
    num_rx_channels: int = 8               # receive channels (lambda/2 array, Tx x Rx virtual)
    frame_period_s: float = 0.05           # time between frames
    tx_power_dbm: float = 12.0             # transmit power
    antenna_gain_dbi: float = 20.0         # boresight antenna gain (used for Tx and Rx)
    noise_figure_db: float = 12.0          # noise added by the receiver
    system_loss_db: float = 3.0            # cables, radome, processing losses
    azimuth_beamwidth_deg: float = 120.0   # 3 dB beam width, horizontal
    elevation_beamwidth_deg: float = 60.0  # 3 dB beam width, vertical

    # ---- derived quantities -------------------------------------------------
    @property
    def wavelength_m(self) -> float:
        return SPEED_OF_LIGHT / self.carrier_freq_hz

    @property
    def chirp_slope_hz_per_s(self) -> float:
        """How fast the chirp frequency rises: S = B / T_chirp."""
        return self.bandwidth_hz / self.chirp_duration_s

    @property
    def adc_sample_rate_hz(self) -> float:
        """Complex ADC sample rate (the samples are spread over the whole chirp)."""
        return self.samples_per_chirp / self.chirp_duration_s

    @property
    def chirp_repetition_freq_hz(self) -> float:
        """Chirps per second (PRF). This is the sample rate of the slow-time signal."""
        return 1.0 / self.chirp_duration_s

    @property
    def range_resolution_m(self) -> float:
        """Smallest range difference the radar can separate: c / 2B."""
        return SPEED_OF_LIGHT / (2.0 * self.bandwidth_hz)

    @property
    def max_range_m(self) -> float:
        """Max unambiguous range for complex sampling (beat frequency < sample rate)."""
        return self.samples_per_chirp * self.range_resolution_m

    @property
    def max_velocity_mps(self) -> float:
        """Max unambiguous radial speed (+/-): lambda / (4 T_chirp)."""
        return self.wavelength_m / (4.0 * self.chirp_duration_s)

    @property
    def velocity_resolution_mps(self) -> float:
        """Smallest speed difference one frame can separate: lambda / (2 M T_chirp)."""
        return self.wavelength_m / (2.0 * self.chirps_per_frame * self.chirp_duration_s)

    @property
    def angle_resolution_deg(self) -> float:
        """Approximate boresight angular resolution of the array: 2 / K radians."""
        return float(np.degrees(2.0 / self.num_rx_channels))

    @property
    def chirping_time_per_frame_s(self) -> float:
        return self.chirps_per_frame * self.chirp_duration_s

    @property
    def duty_cycle(self) -> float:
        return self.chirping_time_per_frame_s / self.frame_period_s

    def range_bin_centers_m(self) -> np.ndarray:
        """Range of every range-FFT bin."""
        return np.arange(self.samples_per_chirp) * self.range_resolution_m

    def velocity_bin_centers_mps(self) -> np.ndarray:
        """Radial velocity of every (fft-shifted) Doppler bin."""
        num_bins = self.chirps_per_frame
        return (np.arange(num_bins) - num_bins // 2) / num_bins * 2.0 * self.max_velocity_mps

    # ---- radar equation ------------------------------------------------------
    def snr_per_sample(self, range_m, rcs_m2, beam_gain=1.0):
        """SNR (linear) of one ADC sample, from the radar range equation.

        received power = Pt G^2 lambda^2 sigma / ((4 pi)^3 R^4 L)
        noise power    = k T0 Fs F
        `beam_gain` is the antenna pattern relative to boresight (1 = on boresight).
        """
        tx_power_w = 10 ** ((self.tx_power_dbm - 30.0) / 10.0)
        antenna_gain = 10 ** (self.antenna_gain_dbi / 10.0) * beam_gain
        losses = 10 ** (self.system_loss_db / 10.0)
        noise_figure = 10 ** (self.noise_figure_db / 10.0)
        range_m = np.maximum(range_m, 0.5)
        received_power_w = (tx_power_w * antenna_gain ** 2 * self.wavelength_m ** 2 * rcs_m2
                            / ((4 * np.pi) ** 3 * range_m ** 4 * losses))
        noise_power_w = (BOLTZMANN_CONSTANT * REFERENCE_TEMPERATURE_K
                         * self.adc_sample_rate_hz * noise_figure)
        return received_power_w / noise_power_w

    @property
    def processing_gain(self) -> float:
        """SNR gain of the range + Doppler FFTs (what the range-Doppler map shows).

        Rx channels are summed non-coherently in the range-Doppler map, which does
        not raise the mean SNR, so they are not counted. Hann window losses
        (~3.5 dB) are not included either.
        """
        return float(self.samples_per_chirp * self.chirps_per_frame)

    @property
    def window_loss(self) -> float:
        """SNR loss of the Hann windows on the range and Doppler FFTs (linear, ~0.44 = -3.5 dB).

        A window lowers the peak more than the noise: loss = (sum w)^2 / (N sum w^2).
        """
        def loss(window):
            return float(np.sum(window) ** 2 / (window.size * np.sum(window ** 2)))
        n = np.arange(self.samples_per_chirp)
        range_window = 0.5 - 0.5 * np.cos(2 * np.pi * n / self.samples_per_chirp)
        return loss(range_window) * loss(np.hanning(self.chirps_per_frame))

    @property
    def map_snr_gain(self) -> float:
        """Per-sample SNR -> SNR of a target in the range-Doppler map (per channel)."""
        return self.processing_gain * self.window_loss

    def beam_gain(self, azimuth_rad, elevation_rad=0.0):
        """One-way antenna power pattern relative to boresight (Gaussian main lobe)."""
        az_width = np.radians(max(self.azimuth_beamwidth_deg, 1.0))
        el_width = np.radians(max(self.elevation_beamwidth_deg, 1.0))
        gain = np.exp(-4.0 * np.log(2.0) * ((azimuth_rad / az_width) ** 2
                                            + (elevation_rad / el_width) ** 2))
        return np.where(np.abs(azimuth_rad) < np.pi / 2, gain, 0.0)   # nothing behind

    def validate(self) -> list[str]:
        warnings = []
        if self.chirping_time_per_frame_s > self.frame_period_s:
            warnings.append(
                f"Chirps take {self.chirping_time_per_frame_s * 1e3:.1f} ms but the frame "
                f"period is only {self.frame_period_s * 1e3:.1f} ms."
            )
        return warnings

"""Radar parameters and the quantities derived from them (FMCW radar model)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SPEED_OF_LIGHT = 299_792_458.0        # [m/s]
BOLTZMANN_CONSTANT = 1.380649e-23     # [J/K]
REFERENCE_TEMPERATURE_K = 290.0       # standard noise temperature T0 [K]


# One-way attenuation of clear air at sea level (15 degC, 1013 hPa, 7.5 g/m^3 water
# vapour), dB/km. Approximate values read from ITU-R P.676 (oxygen + water vapour). Note the
# water line at 22 GHz and the oxygen peak at 60 GHz (why 60 GHz radars are short-range).
_GAS_ATTENUATION_DB_PER_KM = np.array([
    (1, 0.0055), (5, 0.0075), (10, 0.012), (15, 0.025), (20, 0.10), (22.2, 0.19),
    (24, 0.16), (30, 0.10), (35, 0.11), (40, 0.14), (45, 0.20), (50, 0.45), (52, 0.9),
    (54, 2.6), (56, 6.5), (58, 11.0), (60, 15.0), (62, 13.0), (64, 6.0), (66, 2.0),
    (68, 0.9), (70, 0.55), (77, 0.40), (80, 0.37), (90, 0.38), (94, 0.40), (100, 0.45),
    (110, 0.65), (115, 1.2), (118.75, 2.5), (122, 1.2), (130, 0.8), (140, 0.85),
    (150, 0.95)])
# Rain: attenuation = k * R^alpha dB/km (R in mm/h), coefficients from ITU-R P.838-3
# (horizontal polarisation).
_RAIN_COEFFICIENTS = np.array([
    (1, 0.0000259, 0.9691), (4, 0.0001071, 1.6009), (6, 0.0007056, 1.5900),
    (8, 0.004115, 1.3905), (10, 0.01217, 1.2571), (12, 0.02386, 1.1825),
    (15, 0.04481, 1.1233), (20, 0.09164, 1.0568), (25, 0.1571, 0.9991),
    (30, 0.2403, 0.9485), (35, 0.3374, 0.9047), (40, 0.4431, 0.8673), (50, 0.6600, 0.8084),
    (60, 0.8606, 0.7656), (70, 1.0315, 0.7345), (80, 1.1704, 0.7115), (90, 1.2807, 0.6944),
    (100, 1.3671, 0.6815), (120, 1.4866, 0.6640), (150, 1.5823, 0.6494)])


def atmospheric_attenuation_db_per_km(freq_hz: float, rain_mm_per_h: float = 0.0) -> float:
    """One-way attenuation of the air (and rain) at this frequency, dB/km."""
    freq_ghz = float(np.clip(freq_hz / 1e9, 1.0, 150.0))
    gas = np.exp(np.interp(freq_ghz, _GAS_ATTENUATION_DB_PER_KM[:, 0],
                           np.log(_GAS_ATTENUATION_DB_PER_KM[:, 1])))
    rain = 0.0
    if rain_mm_per_h > 0.0:
        log_freq = np.log(freq_ghz)
        k = np.exp(np.interp(log_freq, np.log(_RAIN_COEFFICIENTS[:, 0]),
                             np.log(_RAIN_COEFFICIENTS[:, 1])))
        alpha = np.interp(log_freq, np.log(_RAIN_COEFFICIENTS[:, 0]), _RAIN_COEFFICIENTS[:, 2])
        rain = k * rain_mm_per_h ** alpha
    return float(gas + rain)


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
    atmospheric_absorption: bool = True    # oxygen / water vapour loss (big at 60 GHz)
    rain_rate_mm_per_h: float = 0.0        # rain between radar and target (0 = dry)
    radar_height_m: float = 1.0            # radar above the ground (targets' altitude is above ground)
    beam_tilt_deg: float = 0.0             # beam pointing above the horizon (+ = up)
    # ---- hardware imperfections of a typical low-cost chip (see hardware.py)
    hardware_impairments: bool = True
    phase_noise_dbc_hz_at_1mhz: float = -95.0
    phase_noise_floor_dbc_hz: float = -145.0
    if_highpass_hz: float = 175e3
    if_highpass_order: int = 2
    tx_rx_isolation_db: float = 40.0
    dc_offset_db: float = 20.0             # above the thermal noise of one sample
    iq_gain_imbalance_db: float = 0.3
    iq_phase_imbalance_deg: float = 2.0
    adc_bits: int = 12
    adc_noise_lsb: float = 2.0             # thermal noise rms, in ADC steps
    front_end_noise_fraction: float = 0.8  # share of the noise made before the IF filter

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
        received_power_w = received_power_w * self.propagation_loss(range_m)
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
    def attenuation_db_per_km(self) -> float:
        """One-way air + rain attenuation used by the radar equation (0 when switched off)."""
        if not self.atmospheric_absorption and self.rain_rate_mm_per_h <= 0.0:
            return 0.0
        total = atmospheric_attenuation_db_per_km(self.carrier_freq_hz, self.rain_rate_mm_per_h)
        if not self.atmospheric_absorption:          # rain only
            total -= atmospheric_attenuation_db_per_km(self.carrier_freq_hz)
        return total

    def propagation_loss(self, range_m):
        """Two-way air + rain loss (linear, <= 1): 10^(-2 * gamma * R / 10)."""
        return 10 ** (-2.0 * self.attenuation_db_per_km * np.asarray(range_m) / 1000.0 / 10.0)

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
        off_axis_elevation = elevation_rad - np.radians(self.beam_tilt_deg)
        gain = np.exp(-4.0 * np.log(2.0) * ((azimuth_rad / az_width) ** 2
                                            + (off_axis_elevation / el_width) ** 2))
        return np.where(np.abs(azimuth_rad) < np.pi / 2, gain, 0.0)   # nothing behind

    def validate(self) -> list[str]:
        warnings = []
        if self.chirping_time_per_frame_s > self.frame_period_s:
            warnings.append(
                f"Chirps take {self.chirping_time_per_frame_s * 1e3:.1f} ms but the frame "
                f"period is only {self.frame_period_s * 1e3:.1f} ms."
            )
        return warnings

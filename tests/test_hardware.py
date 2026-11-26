"""Low-cost radar hardware impairments."""
import numpy as np

from radar_sim import RadarParams
from radar_sim.hardware import (adc_round_trip, apply_iq_imbalance, if_filter_gain,
                                iq_coefficients, leakage_amplitude, phase_noise_dbc_hz,
                                phase_noise_skirt)


def _window(num_samples):
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(num_samples) / num_samples)


def test_if_filter_rejects_dc_and_passes_far():
    radar = RadarParams()
    gains = if_filter_gain(np.array([1e3, 175e3, 2e6]), radar)
    assert gains[0] < 1e-4                         # 2nd order: (1 kHz / 175 kHz)^2
    assert np.isclose(gains[1], 1 / np.sqrt(2))    # -3 dB at the corner
    assert gains[2] > 0.99
    assert np.allclose(if_filter_gain(np.array([1e3]), RadarParams(hardware_impairments=False)), 1)


def test_phase_noise_profile():
    radar = RadarParams()
    assert np.isclose(phase_noise_dbc_hz(np.array([1e6]), radar)[0], -95.0)
    assert np.isclose(phase_noise_dbc_hz(np.array([10e6]), radar)[0], -115.0)
    assert phase_noise_dbc_hz(np.array([1e10]), radar)[0] == -145.0


def test_phase_noise_skirt_far_strong_target_only():
    radar = RadarParams()
    rng = np.random.default_rng(0)
    amplitude = 1e3                                           # 60 dB per-sample SNR
    far = phase_noise_skirt(amplitude, 2 * 150 / 3e8, 200.0, radar, rng, 64)
    near = phase_noise_skirt(amplitude, 2 * 1.0 / 3e8, 1.3, radar, rng, 64)
    noise_per_bin = np.sum(_window(radar.samples_per_chirp) ** 2)
    far_power = np.mean(np.abs(far[:, 190]) ** 2) / noise_per_bin      # 10 bins from the target
    near_power = np.mean(np.abs(near[:, 12]) ** 2) / noise_per_bin
    assert far_power > 1.0                    # skirt above thermal noise next to a far target
    # range correlation: at the same offset the near target's skirt is far weaker
    # (with L ~ 1/f^2 and sin^2 ~ f^2 it is flat: |a|^2 Fs L(1MHz) (2 pi 1MHz tau)^2)
    assert far_power > 10 * near_power
    expected_near = 1e6 * radar.adc_sample_rate_hz * 10 ** (-9.5) * (2 * np.pi * 1e6 * 2 / 3e8) ** 2
    assert np.isclose(near_power, expected_near, rtol=0.25)


def test_iq_image_level_matches_formula():
    radar = RadarParams(iq_gain_imbalance_db=0.5, iq_phase_imbalance_deg=3.0)
    num_samples = radar.samples_per_chirp
    tone = np.exp(2j * np.pi * 40 * np.arange(num_samples) / num_samples)
    spectrum = np.fft.fft(tone * _window(num_samples))[None, None, :]
    image = apply_iq_imbalance(spectrum, radar)[0, 0]
    alpha, beta = iq_coefficients(radar)
    measured = np.abs(image[num_samples - 40]) ** 2 / np.abs(image[40]) ** 2
    assert np.isclose(measured, abs(beta / alpha) ** 2, rtol=1e-6)
    assert 20 < -10 * np.log10(measured) < 35


def test_adc_round_trip_is_identity_without_quantisation_or_clipping():
    radar = RadarParams(adc_bits=40, adc_noise_lsb=1e6)           # tiny LSB, huge full scale
    rng = np.random.default_rng(1)
    cube = np.fft.fft(rng.standard_normal((2, 8, radar.samples_per_chirp)) * _window(256))
    out = adc_round_trip(cube, _window(256), radar)
    assert np.max(np.abs(out - cube)) < 1e-6 * np.max(np.abs(cube))


def test_adc_clips_a_huge_target_and_makes_harmonics():
    radar = RadarParams()
    num_samples = radar.samples_per_chirp
    tone = 1e5 * np.exp(2j * np.pi * 30 * np.arange(num_samples) / num_samples)   # >> full scale
    cube = np.fft.fft(tone * _window(num_samples))[None, None, :]
    out = np.abs(adc_round_trip(cube, _window(num_samples), radar)[0, 0])
    assert out[30] < 0.1 * np.abs(cube[0, 0, 30])          # clipped
    # I and Q clip separately (square-ish waves): the 3rd harmonic lands at -3f = N - 90
    assert out[num_samples - 90] > 1e-2 * out[30]


def test_quantisation_noise_floor_rises_with_few_bits():
    num_samples = 256
    rng = np.random.default_rng(2)
    tone = 200.0 * np.exp(2j * np.pi * 40.3 * np.arange(num_samples) / num_samples)
    noise = (rng.standard_normal((1, 64, num_samples))
             + 1j * rng.standard_normal((1, 64, num_samples))) * np.sqrt(0.5)
    cube = np.fft.fft((tone + noise) * _window(num_samples))
    fine = adc_round_trip(cube, _window(num_samples), RadarParams(adc_bits=40, adc_noise_lsb=1e6))
    coarse = adc_round_trip(cube, _window(num_samples), RadarParams(adc_bits=6, adc_noise_lsb=0.1))
    far_bins = np.r_[100:200]                                # well away from the tone
    ratio = np.mean(np.abs(coarse[..., far_bins]) ** 2) / np.mean(np.abs(fine[..., far_bins]) ** 2)
    assert ratio > 3.0                                       # LSB = 10 sigma: quantisation noise


def test_leakage_amplitude_is_strong_before_the_filter():
    radar = RadarParams()
    amplitude, beat_hz = leakage_amplitude(radar)
    assert 20 * np.log10(amplitude) > 50                    # Pt - 40 dB is far above noise
    assert beat_hz < 20e3                                   # a few cm: nearly DC
    assert leakage_amplitude(RadarParams(hardware_impairments=False))[0] == 0.0


# ------------------------------------------------------------ in the simulator
def _quiet_simulator(targets, **radar_changes):
    from radar_sim import RadarSimulator
    simulator = RadarSimulator(RadarParams(**radar_changes), targets, seed=3)
    simulator.clutter_enabled = False
    simulator.fluctuation_enabled = False
    simulator.multipath_enabled = False
    return simulator


def _reflector(range_m, rcs_dbsm=10.0):
    from radar_sim import Target
    return Target(name="Reflector", kind="point", motion="static", start_y_m=range_m,
                  altitude_m=1.0, speed_mps=0.0, rcs_dbsm=rcs_dbsm)


def test_leakage_and_dc_show_at_zero_range_unless_dc_is_removed():
    raw = _quiet_simulator([])
    raw.dc_removal_enabled = False
    profile = raw.step(0.0).range_profile_db
    assert 10.0 < profile[:2].max() < 60.0                 # visible, but tamed by the filter
    assert np.median(profile[20:]) < 1.0                   # the rest is thermal noise
    cleaned = _quiet_simulator([]).step(0.0).range_profile_db    # standard DC removal
    assert cleaned[:2].max() < 3.0
    ideal = _quiet_simulator([], hardware_impairments=False).step(0.0).range_profile_db
    assert ideal[:2].max() < 3.0


def test_iq_image_appears_at_the_mirrored_range():
    simulator = _quiet_simulator([_reflector(60.0, 20.0)])
    simulator.noise_enabled = False
    profile = simulator.step(0.0).range_profile_db
    radar = simulator.params
    target_bin = int(round(60.0 / radar.range_resolution_m))
    alpha, beta = iq_coefficients(radar)
    image_db = profile[radar.samples_per_chirp - target_bin] - profile[target_bin]
    assert abs(image_db - 20 * np.log10(abs(beta / alpha))) < 3.0


def test_strong_far_reflector_gets_a_phase_noise_skirt():
    far = _reflector(100.0, 50.0)          # a building: phase noise matters for big echoes
    noisy = _quiet_simulator([far]).step(0.0).range_profile_db
    ideal = _quiet_simulator([far], hardware_impairments=False).step(0.0).range_profile_db
    target_bin = int(round(100.0 / RadarParams().range_resolution_m))
    nearby = np.r_[target_bin - 30:target_bin - 15]
    assert np.mean(noisy[nearby]) > np.mean(ideal[nearby]) + 6.0    # by hand: ~ +16 dB


def test_impairments_switch_off_restores_the_ideal_target_peak():
    target = _reflector(40.0)
    with_hw = _quiet_simulator([target])
    without = _quiet_simulator([target], hardware_impairments=False)
    with_hw.noise_enabled = without.noise_enabled = False
    target_rows = slice(48, 60)            # 40 m / 0.75 m = bin 53 (leakage sits at bin 0)
    peak_hw = with_hw.step(0.0).range_doppler_db[target_rows].max()
    peak_ideal = without.step(0.0).range_doppler_db[target_rows].max()
    assert abs(peak_hw - peak_ideal) < 1.0                 # 40 m: far above the filter corner


def test_if_highpass_also_shapes_front_end_noise():
    simulator = _quiet_simulator([])
    simulator.dc_removal_enabled = False
    profile = np.mean([simulator.step(0.05 * i).range_profile_db for i in range(4)], axis=0)
    radar = simulator.params
    low_bin = 2                                   # 2 / 40 us = 50 kHz, well below 175 kHz
    assert profile[low_bin] < np.median(profile[40:100]) - 3.0

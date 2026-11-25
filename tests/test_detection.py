"""Detection statistics: CFAR threshold from a false-alarm rate, probability of detection."""
import numpy as np
import pytest

from radar_sim import RadarParams, RadarSimulator
from radar_sim.datasheet import EXAMPLE_SPECS, detection_range_m, spec_to_params
from radar_sim.detection import probability_of_detection, snr_needed, threshold_for_pfa


def test_threshold_k1_closed_form():
    assert np.isclose(threshold_for_pfa(1e-6, 1), -np.log(1e-6), rtol=1e-6)


def test_threshold_matches_monte_carlo_k8():
    threshold = threshold_for_pfa(1e-3, 8)
    rng = np.random.default_rng(0)
    noise = rng.exponential(1.0, (400_000, 8)).mean(axis=1)     # K-averaged noise power
    assert abs(np.mean(noise > threshold) - 1e-3) < 2.5e-4


def test_more_channels_lower_the_threshold():
    assert threshold_for_pfa(1e-6, 12) < threshold_for_pfa(1e-6, 1) / 2


def test_pd_is_about_half_near_threshold_for_swerling0_k1():
    threshold = threshold_for_pfa(1e-6, 1)
    pd = probability_of_detection(threshold - 1.0, 1, threshold, "swerling0")
    assert 0.4 < pd < 0.65


def test_pd_rises_with_snr():
    threshold = threshold_for_pfa(1e-6, 4)
    snr = 10 ** (np.arange(-5, 35, 1.0) / 10)
    pd = probability_of_detection(snr, 4, threshold, "swerling1")
    assert np.all(np.diff(pd) >= -1e-9)
    assert pd[0] < 0.01 and pd[-1] > 0.99


def test_swerling1_needs_more_snr_than_swerling0():
    threshold = threshold_for_pfa(1e-6, 1)
    steady = snr_needed(0.9, 1, threshold, "swerling0")
    fluctuating = snr_needed(0.9, 1, threshold, "swerling1")
    assert 10 * np.log10(fluctuating / steady) > 5.0     # textbook: ~8 dB at Pd 0.9
    assert 12.0 < 10 * np.log10(steady) < 15.0           # textbook Albersheim: ~13.2 dB


def test_window_loss_of_two_hann_windows():
    assert np.isclose(10 * np.log10(RadarParams().window_loss), -3.52, atol=0.05)


@pytest.mark.parametrize("spec", EXAMPLE_SPECS, ids=lambda spec: spec.name)
def test_datasheet_radar_still_meets_its_stated_range(spec):
    radar, _ = spec_to_params(spec)
    stated = detection_range_m(radar, 10 ** (spec.reference_rcs_dbsm / 10))
    assert abs(stated / spec.detection_range_m - 1.0) < 0.02


def test_simulator_threshold_follows_false_alarm_rate():
    simulator = RadarSimulator(RadarParams(num_rx_channels=1), [], seed=0)
    simulator.cfar_false_alarm_rate = 1e-6
    assert np.isclose(simulator.cfar_threshold_db, 10 * np.log10(-np.log(1e-6)), atol=0.01)


def test_false_alarms_in_pure_noise_are_rare():
    radar = RadarParams(samples_per_chirp=128, chirps_per_frame=64, num_rx_channels=4)
    simulator = RadarSimulator(radar, [], seed=5)
    simulator.clutter_enabled = False
    simulator.cfar_false_alarm_rate = 1e-4
    cells = radar.samples_per_chirp * radar.chirps_per_frame
    false_alarms = sum(len(simulator.step(0.05 * i).detections) for i in range(20))
    # expected ~1e-4 x cells x frames (local-maximum rule removes some) -> allow up to 4x
    assert false_alarms <= 4 * 1e-4 * cells * 20 + 3

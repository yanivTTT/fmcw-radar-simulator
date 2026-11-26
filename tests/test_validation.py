"""Comparing the simulator with real recordings (Ancortek .dat format, micro-Doppler metrics)."""
import numpy as np

from radar_sim import RadarParams, RadarSimulator, Target
from radar_sim.validation import (load_ancortek_dat, micro_doppler, radar_from_header, range_matrix,
                                  signature_metrics, simulate_range_matrix)


def _write_dat(path, beat, carrier=5.8e9, chirp=1e-3, samples=128, bandwidth=4e8):
    header = [carrier, chirp, samples, bandwidth]
    with open(path, "w") as handle:
        for value in header:
            handle.write(f"{value}\n")
        for value in beat.ravel():
            handle.write(f"{value.real:.6g}{value.imag:+.6g}i\n")


def test_load_ancortek_dat_reads_header_and_chirps(tmp_path):
    rng = np.random.default_rng(0)
    beat = rng.standard_normal((10, 128)) + 1j * rng.standard_normal((10, 128))
    path = tmp_path / "1P36A01R1.dat"
    _write_dat(path, beat)
    header, loaded = load_ancortek_dat(path)
    assert header == {"carrier_freq_hz": 5.8e9, "chirp_duration_s": 1e-3,
                      "samples_per_chirp": 128, "bandwidth_hz": 4e8}
    assert loaded.shape == (10, 128)
    assert np.allclose(loaded, beat, rtol=1e-5, atol=1e-5)


def test_range_matrix_puts_a_tone_in_the_right_bin():
    tone = np.exp(2j * np.pi * 7 * np.arange(128) / 128)
    spectra = range_matrix(np.tile(tone, (4, 1)))
    assert spectra.shape == (4, 128)
    assert np.all(np.argmax(np.abs(spectra), axis=1) == 7)


def _ancortek_like_radar():
    return RadarParams(carrier_freq_hz=5.8e9, bandwidth_hz=4e8, chirp_duration_s=1e-3,
                       samples_per_chirp=128, chirps_per_frame=128, num_rx_channels=1,
                       frame_period_s=0.128, tx_power_dbm=18.0, antenna_gain_dbi=17.0,
                       azimuth_beamwidth_deg=30.0, elevation_beamwidth_deg=30.0)


def test_simulated_walker_metrics_are_physical():
    radar = _ancortek_like_radar()
    walker = Target(name="Walker", kind="pedestrian", motion="back_and_forth", start_x_m=0.0,
                    start_y_m=1.5, speed_mps=1.2, heading_deg=0.0, rcs_dbsm=-1.0,
                    patrol_length_m=3.5)
    simulator = RadarSimulator(radar, [walker], seed=0)
    simulator.clutter_enabled = False
    matrix = simulate_range_matrix(simulator, duration_s=8.0)
    assert matrix.shape == (8000, 128)
    spectrogram_db, velocities, times = micro_doppler(matrix, radar, range_bins=(2, 20))
    metrics = signature_metrics(spectrogram_db, velocities, times)
    assert abs(metrics["torso_speed_mps"] - 1.2) < 0.35
    assert 1.5 < metrics["envelope_speed_mps"] / metrics["torso_speed_mps"] < 4.5
    # true average step rate: two steps per stride over the distance actually walked (the
    # walker slows down to turn). The rhythm metric is only ~+-35 % precise on a short walk
    # whose step rate keeps changing, so the tolerance is wide.
    stride_m = 1.4 * np.sqrt(1.2 / 1.4)
    true_rate = 2 * walker.distance_travelled(np.array([8.0]))[0] / stride_m / 8.0
    assert abs(metrics["step_rate_hz"] / true_rate - 1) < 0.4


def test_compare_script_finds_a_simulated_walker_in_a_dat_file(tmp_path):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "compare_glasgow", Path(__file__).resolve().parents[1] / "tools" / "compare_glasgow.py")
    compare_glasgow = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(compare_glasgow)
    radar = radar_from_header({"carrier_freq_hz": 5.8e9, "chirp_duration_s": 1e-3,
                               "samples_per_chirp": 128, "bandwidth_hz": 4e8},
                              **compare_glasgow.RECORDING_RADAR)
    from radar_sim.validation import FITTED_LIMB_RCS_SCALE_5P8GHZ, simulated_walker
    simulator = RadarSimulator(
        radar, [simulated_walker(1.5, 4.5, 1.1, FITTED_LIMB_RCS_SCALE_5P8GHZ)], seed=3)
    simulator.ground_type = "off"
    beat = np.fft.ifft(simulate_range_matrix(simulator, 6.0), axis=1)   # windowed beat samples
    beat = beat / np.maximum(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(128) / 128), 1e-3)
    path = tmp_path / "1P99A01R1.dat"
    _write_dat(path, beat)
    row = compare_glasgow.compare(path)
    assert 1.0 < row["near_m"] < 2.5 and 3.5 < row["far_m"] < 5.5
    for key in ("torso_speed_mps", "envelope_speed_mps"):
        assert abs(row["simulated"][key] / row["real"][key] - 1) < 0.25
    assert row["profile_correlation"] > 0.8
    assert row["image"].exists()


def test_ancortek_header_stores_the_chirp_duration_in_milliseconds(tmp_path):
    path = tmp_path / "1P01A01R1.dat"
    path.write_text("5800000000.000000\r\n1.000000\r\n128\r\n400000000.000000\r\n"
                    + "1812+1897i\r\n" * 256)
    header, beat = load_ancortek_dat(path)
    assert header["chirp_duration_s"] == 1e-3
    assert beat.shape == (2, 128)


def test_limb_speed_metric_does_not_depend_on_the_noise_level():
    rng = np.random.default_rng(0)
    velocities = np.linspace(-10, 10, 256)
    times = np.arange(200) * 0.01
    body = np.exp(-((velocities - 1.0) / 0.2) ** 2)
    limbs = 10 ** (-2.5) * np.exp(-((velocities - 3.0) / 0.3) ** 2)   # -25 dB limb line
    clean = 10 * np.log10(np.tile(body + limbs, (times.size, 1)) + 1e-9)
    noisy = 10 * np.log10(np.tile(body + limbs, (times.size, 1))
                          + 10 ** (-4.5) * rng.exponential(1.0, (times.size, velocities.size)))
    fast_clean = signature_metrics(clean, velocities, times)["envelope_speed_mps"]
    fast_noisy = signature_metrics(noisy, velocities, times)["envelope_speed_mps"]
    assert abs(fast_clean - 3.3) < 0.2                   # the limb line, not the noise floor
    assert abs(fast_clean - fast_noisy) < 0.3            # same answer at 90 dB and 45 dB SNR


def test_measure_body_track_recovers_a_known_walk():
    from radar_sim.validation import measure_body_track
    radar = _ancortek_like_radar()
    track_times = np.arange(0.0, 8.0, 0.05)
    track_ranges = 5.0 - 1.3 * np.sin(2 * np.pi * track_times / 7.0)     # toward, then away
    walker = Target(name="Walker", kind="pedestrian", motion="recorded", start_y_m=5.0,
                    speed_mps=0.8, heading_deg=0.0, limb_rcs_scale=0.03,
                    track_times_s=tuple(track_times), track_ranges_m=tuple(track_ranges))
    simulator = RadarSimulator(radar, [walker], seed=0)
    simulator.clutter_enabled = False
    simulator.ground_type = "off"
    matrix = simulate_range_matrix(simulator, 8.0)
    times, ranges = measure_body_track(matrix, radar)
    truth = 5.0 - 1.3 * np.sin(2 * np.pi * times / 7.0)
    inner = (times > 0.5) & (times < 7.5)
    assert np.sqrt(np.mean((ranges[inner] - truth[inner]) ** 2)) < 0.2       # metres


def test_glasgow_file_names_are_decoded():
    from radar_sim.validation import describe_glasgow_name
    info = describe_glasgow_name("1P36A01R01.dat")
    assert info["activity"] == "walking back and forth"
    assert info["subject"] == "P36" and info["repetition"] == 1
    assert info["age"] == 27 and info["height_cm"] == 182

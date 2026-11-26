import time

import numpy as np
import pytest

from radar_sim import RadarParams, RadarSimulator, Target, default_scenario


def _simulator_with(target, **settings):
    simulator = RadarSimulator(RadarParams(), [target], seed=1)
    simulator.clutter_enabled = False
    for name, value in settings.items():
        setattr(simulator, name, value)
    return simulator


@pytest.mark.parametrize("start_y_m, speed_mps, heading_deg, start_x_m", [
    (60.0, 5.0, 0.0, 0.0),      # receding, boresight
    (40.0, 8.0, 180.0, 0.0),    # approaching
    (50.0, 0.0, 0.0, 25.0),     # static, off boresight
])
def test_point_target_lands_in_right_cell(start_y_m, speed_mps, heading_deg, start_x_m):
    motion = "static" if speed_mps == 0 else "linear"
    target = Target(kind="point", motion=motion, start_x_m=start_x_m, start_y_m=start_y_m,
                    altitude_m=1.0, speed_mps=speed_mps, heading_deg=heading_deg,
                    rcs_dbsm=10.0)              # 1 m up: a point on the ground cancels its image
    simulator = _simulator_with(target, multipath_enabled=False)   # truth SNR is free space
    frame = simulator.step(0.0)
    radar = simulator.params
    range_bin, doppler_bin = np.unravel_index(np.argmax(frame.range_doppler_db),
                                              frame.range_doppler_db.shape)
    truth = frame.truth[0]
    assert abs(radar.range_bin_centers_m()[range_bin] - truth.range_m) \
        <= radar.range_resolution_m * 1.01
    assert abs(radar.velocity_bin_centers_mps()[doppler_bin] - truth.radial_velocity_mps) \
        <= radar.velocity_resolution_mps * 1.01
    assert truth.detected
    strongest = max(frame.detections, key=lambda detection: detection.power_db)
    assert abs(strongest.azimuth_deg - truth.azimuth_deg) < 4.0
    # predicted SNR roughly matches the measured peak (window losses ~ 3.5 dB)
    assert truth.snr_db - 6 < strongest.power_db < truth.snr_db + 1


def test_mti_removes_static_target():
    target = Target(kind="point", motion="static", start_x_m=0, start_y_m=50, speed_mps=0,
                    rcs_dbsm=10)
    simulator = _simulator_with(target, mti_enabled=True)
    frame = simulator.step(0.0)
    assert not frame.truth[0].detected


def test_noise_floor_is_zero_db():
    simulator = RadarSimulator(RadarParams(), [], seed=2)
    simulator.clutter_enabled = False
    frame = simulator.step(0.0)
    mean_power = np.mean(10 ** (frame.range_doppler_db / 10))
    assert 0.9 < mean_power < 1.1


def test_spectrogram_shows_doppler_of_moving_target():
    target = Target(kind="point", motion="linear", start_x_m=0, start_y_m=30, speed_mps=6.0,
                    heading_deg=0.0)
    simulator = _simulator_with(target)
    simulator.step(0.0)
    frame = simulator.step(0.05)
    assert frame.spectrogram_columns_db.shape[0] > 0
    velocities = simulator.spectrogram_velocity_bins_mps
    peak_velocity = velocities[np.argmax(frame.spectrogram_columns_db.mean(axis=0))]
    assert abs(peak_velocity - 6.0) < 0.5


def test_pedestrian_has_micro_doppler_spread():
    target = Target(kind="pedestrian", motion="linear", start_x_m=0, start_y_m=20,
                    speed_mps=1.4, heading_deg=0.0)
    simulator = _simulator_with(target, noise_enabled=False)
    columns = [simulator.step(i * 0.05).spectrogram_columns_db for i in range(1, 30)]
    spectrogram = np.concatenate(columns)
    velocities = simulator.spectrogram_velocity_bins_mps
    strong = spectrogram.max(axis=0) > spectrogram.max() - 30
    assert velocities[strong].max() > 2.5          # feet move faster than the torso


def test_frame_is_fast_enough():
    simulator = RadarSimulator(RadarParams(), default_scenario(), seed=3)
    simulator.step(0.0)
    start = time.perf_counter()
    for i in range(1, 6):
        simulator.step(i * 0.05)
    seconds_per_frame = (time.perf_counter() - start) / 5
    print(f"{seconds_per_frame * 1e3:.1f} ms per frame")
    assert seconds_per_frame < 0.5

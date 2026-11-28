import numpy as np
import pytest

from radar_sim import RadarParams, RadarSimulator, Target
from radar_sim.datasheet import (EXAMPLE_SPECS, RadarSpec, detection_range_m, evaluate,
                                 spec_to_params)
from radar_sim import hardware
from radar_sim import simulator as simulator_module
from radar_sim.simulator import _look_angles, _slant_range
from radar_sim.targets import (BIRDS_PER_FLOCK, KINDS, MOTIONS, SCENARIOS, make_preset,
                               make_scenario)


def test_skipping_weak_scatterers_stays_far_below_the_noise(monkeypatch):
    radar = RadarParams(samples_per_chirp=128, chirps_per_frame=16, num_rx_channels=4)
    simulator = RadarSimulator(radar, make_scenario("Airspace: drones vs birds"), seed=0)
    chirp_times_s = np.arange(radar.chirps_per_frame) * radar.chirp_duration_s
    scatterers = simulator._target_scatterers(chirp_times_s)
    with_skipping, _ = simulator._synthesize_range_spectra(*scatterers)
    monkeypatch.setattr(simulator_module, "NEGLIGIBLE_ENERGY", 0.0)
    exact, _ = simulator._synthesize_range_spectra(*scatterers)
    noise_std_per_bin = np.sqrt(simulator.noise_power_range_fft)
    assert np.abs(with_skipping - exact).max() < 0.05 * noise_std_per_bin     # < -26 dB


def test_range_domain_synthesis_matches_fft_of_time_signal(monkeypatch):
    """The analytic range spectrum must equal FFT(window * time-domain beat signal)."""
    monkeypatch.setattr(simulator_module, "NEGLIGIBLE_ENERGY", 0.0)    # exact, no skipping
    radar = RadarParams(samples_per_chirp=128, chirps_per_frame=16, num_rx_channels=4)
    simulator = RadarSimulator(radar, make_scenario("Airspace: drones vs birds"), seed=0)
    simulator.multipath_enabled = False          # the brute force below is free space
    chirp_times_s = np.arange(radar.chirps_per_frame) * radar.chirp_duration_s
    positions_m, rcs_m2, factors = simulator._target_scatterers(chirp_times_s)
    spectra, _ = simulator._synthesize_range_spectra(positions_m, rcs_m2, factors)

    # brute force: build every ADC sample with the same model, then FFT over fast time
    range_per_chirp = _slant_range(positions_m)
    mid = radar.chirps_per_frame // 2
    mid_range, azimuth, elevation, direction_cosine = _look_angles(positions_m[:, mid])
    amplitude = np.sqrt(radar.snr_per_sample(mid_range, rcs_m2,
                                             radar.beam_gain(azimuth, elevation)))
    amplitude = np.where(mid_range < radar.max_range_m * 0.999, amplitude, 0.0)
    amplitude = amplitude * hardware.if_filter_gain(
        mid_range / radar.range_resolution_m / radar.chirp_duration_s, radar)
    spreading = (mid_range[:, None] / range_per_chirp) ** 2          # amplitude ~ 1/R^2
    chirp_phasor = amplitude[:, None] * spreading * np.exp(
        1j * 4 * np.pi * range_per_chirp / radar.wavelength_m) * factors
    antenna_phasor = np.exp(1j * np.pi * np.outer(direction_cosine,
                                                  np.arange(radar.num_rx_channels)))
    # range migration: the beat frequency follows the range of each block of chirps
    blocks = simulator.migration_block_chirps(range_per_chirp)[:, None]           # (S, 1)
    chirps = np.arange(radar.chirps_per_frame)[None, :]
    starts = chirps // blocks * blocks
    middles = (starts + np.minimum(starts + blocks, radar.chirps_per_frame) - 1) // 2
    beat_bins = np.take_along_axis(range_per_chirp, middles, axis=1) / radar.range_resolution_m
    beat_tone = np.exp(1j * 2 * np.pi * beat_bins[:, :, None]
                       * np.arange(radar.samples_per_chirp) / radar.samples_per_chirp)
    adc_cube = np.einsum("sm,sk,smn->kmn", chirp_phasor, antenna_phasor, beat_tone)
    reference = np.fft.fft(adc_cube * simulator.range_window, axis=2)
    relative_error = np.max(np.abs(spectra - reference)) / np.max(np.abs(reference))
    assert relative_error < 2e-3


def test_altitude_gives_slant_range():
    target = Target(kind="point", motion="static", start_x_m=0.0, start_y_m=40.0,
                    altitude_m=30.0, speed_mps=0, rcs_dbsm=10)
    simulator = RadarSimulator(RadarParams(radar_height_m=0.0), [target], seed=1)
    simulator.clutter_enabled = False
    frame = simulator.step(0.0)
    range_bin = np.unravel_index(np.argmax(frame.range_doppler_db),
                                 frame.range_doppler_db.shape)[0]
    radar = simulator.params
    assert abs(radar.range_bin_centers_m()[range_bin] - 50.0) <= radar.range_resolution_m
    assert abs(frame.truth[0].elevation_deg - np.degrees(np.arctan2(30, 40))) < 0.1


def test_narrow_vertical_beam_loses_high_targets():
    target = Target(kind="point", motion="static", start_x_m=0.0, start_y_m=40.0,
                    altitude_m=30.0, speed_mps=0)
    wide = RadarSimulator(RadarParams(elevation_beamwidth_deg=90), [target]).ground_truth(0.0)[0]
    narrow = RadarSimulator(RadarParams(elevation_beamwidth_deg=10), [target]).ground_truth(0.0)[0]
    assert narrow.snr_db < wide.snr_db - 20


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("motion", MOTIONS)
def test_every_kind_and_motion_produces_valid_scatterers(kind, motion):
    target = make_preset(kind)
    target.motion = motion
    positions_m, rcs_m2 = target.scatterers(np.linspace(0, 2, 50))
    assert positions_m.ndim == 3 and positions_m.shape[1:] == (50, 3)
    assert np.all(np.isfinite(positions_m)) and np.all(rcs_m2 > 0)
    body = target.scatterer_model(np.linspace(0, 2, 50)).groups >= 0   # blades only flash
    assert np.isclose(rcs_m2[body].sum(), target.total_rcs_m2())


def test_flock_rcs_is_per_bird():
    bird = make_preset("bird")
    flock = make_preset("flock")
    flock.rcs_dbsm = bird.rcs_dbsm
    assert np.isclose(flock.total_rcs_m2(), BIRDS_PER_FLOCK * bird.total_rcs_m2())


def test_gliding_bird_wings_stop_moving():
    bird = make_preset("bird")
    bird.motion, bird.flapping_fraction = "static", 0.5
    flapping_times = np.linspace(0.2, 0.5, 100)     # first half of the 1.5 s cycle
    gliding_times = np.linspace(0.9, 1.3, 100)      # second half

    def largest_range_change(times_s):
        return np.ptp(_slant_range(bird.scatterers(times_s)[0]), axis=1).max()

    assert largest_range_change(flapping_times) > 0.1
    assert largest_range_change(gliding_times) < 1e-6


def test_spec_to_params_honours_the_datasheet():
    spec = RadarSpec(frequency_ghz=24, detection_range_m=60, reference_rcs_dbsm=0,
                     range_resolution_m=0.5, max_speed_mps=20, speed_resolution_mps=0.3,
                     horizontal_fov_deg=60, vertical_fov_deg=30, num_tx_antennas=2,
                     num_rx_antennas=4, update_rate_hz=10)
    radar, notes = spec_to_params(spec)
    assert notes == []
    assert np.isclose(radar.range_resolution_m, 0.5)
    assert np.isclose(radar.max_velocity_mps, 20)
    assert radar.velocity_resolution_mps <= 0.3
    assert radar.num_rx_channels == 8
    assert np.isclose(detection_range_m(radar, 1.0), 60.0, rtol=1e-6)
    assert radar.max_range_m >= 60


def test_cheap_radar_misses_far_targets_but_pro_radar_sees_them():
    targets = make_scenario("Airspace: drones vs birds")
    cheap_radar, _ = spec_to_params(EXAMPLE_SPECS[0])
    pro_radar, _ = spec_to_params(EXAMPLE_SPECS[-1])
    assert all(e.detected_fraction == 0 for e in evaluate(cheap_radar, targets, duration_s=10))
    assert all(e.detected_fraction > 0.95 for e in evaluate(pro_radar, targets, duration_s=10))


def test_evaluation_flags_speed_aliasing():
    fast_car = Target(kind="car", motion="linear", start_x_m=0, start_y_m=20, speed_mps=30,
                      heading_deg=0)
    evaluation = evaluate(RadarParams(), [fast_car], duration_s=2)[0]   # max speed ~24 m/s
    assert not evaluation.speed_measured_ok and evaluation.verdict != "good"


# ------------------------------------------------------------- object library
from radar_sim.targets import LIBRARY  # noqa: E402


@pytest.mark.parametrize("label", list(LIBRARY))
def test_every_library_object_runs_one_frame(label):
    target = LIBRARY[label](0)
    model = target.scatterer_model(np.linspace(0.0, 1.0, 20))
    assert np.all(np.isfinite(model.positions_m)) and np.all(model.rcs_m2 > 0)
    simulator = RadarSimulator(RadarParams(samples_per_chirp=128, chirps_per_frame=32,
                                           num_rx_channels=2), [target], seed=0)
    frame = simulator.step(0.0)
    assert np.all(np.isfinite(frame.range_doppler_db))


def test_hexacopter_has_six_rotors():
    hexacopter = LIBRARY["Large hexacopter (22\" props)"](0)
    assert hexacopter.rotor_count == 6
    segments = hexacopter.scatterer_model(np.array([0.0])).groups == -1
    assert segments.sum() == 6 * 2 * 2                     # 6 rotors x 2 blades x 2 segments


def test_cyclist_wheels_and_pedalling():
    cyclist = LIBRARY["Cyclist"](0).copy(heading_deg=0.0, start_y_m=20.0)
    times = np.arange(0.0, 3.0, 2e-3)
    positions = cyclist.scatterer_model(times).positions_m
    along_speed = np.diff(positions[..., 1], axis=1) / 2e-3          # heading 0 = +y
    v = cyclist.speed_mps
    assert along_speed.max() > 1.8 * v and along_speed.min() < 0.2 * v    # wheel rims 0..2v
    foot_height = positions[7, :, 2]          # torso, head, frame, 4 rim points, then a foot
    spectrum = np.abs(np.fft.rfft(foot_height - foot_height.mean()))
    cadence_hz = np.fft.rfftfreq(times.size, 2e-3)[np.argmax(spectrum[1:]) + 1]
    assert 0.8 < cadence_hz < 2.0                            # 50-120 rpm


def test_running_person_has_longer_strides():
    walker = make_preset("pedestrian").copy(speed_mps=1.4)
    runner = LIBRARY["Person running"](0)
    def stride_hz(person):
        times = np.arange(0.0, 6.0, 5e-3)
        feet = person.copy(motion="linear").scatterer_model(times).positions_m
        relative = feet[-1, :, :2] - person.copy(motion="linear").body_state(times)[0][:, :2]
        heading = np.radians(person.heading_deg)
        swing = relative @ np.array([np.sin(heading), np.cos(heading)])   # along the walk
        spectrum = np.abs(np.fft.rfft(swing - swing.mean()))
        return np.fft.rfftfreq(times.size, 5e-3)[np.argmax(spectrum[1:]) + 1]
    assert runner.speed_mps > 3.0
    assert 1.2 < stride_hz(runner) < 1.9                     # not speed / 1.4 (= 2.5 Hz)
    assert abs(stride_hz(walker) - 1.0) < 0.15


# ------------------------------------------- lessons from real recordings
def test_back_and_forth_turns_around_smoothly():
    walker = make_preset("pedestrian").copy(heading_deg=0.0, speed_mps=1.4,
                                            patrol_length_m=5.0)
    times = np.arange(0.0, 20.0, 1e-3)
    position, heading, speed = walker.body_state(times)
    acceleration = np.abs(np.diff(speed)) / 1e-3
    assert acceleration.max() < 1.6                              # m/s^2: no instant reversal
    turn_rate = np.abs(np.diff(np.unwrap(heading))) / 1e-3
    assert turn_rate.max() < 5.0                                 # rad/s: the body rotates
    along = position[:, 1] - position[0, 1]
    assert abs(np.ptp(along) - 5.0) < 0.05                       # still walks the full patrol
    assert speed.max() <= 1.4 + 1e-9


def test_walking_feet_stand_still_then_swing_fast():
    walker = make_preset("pedestrian").copy(motion="linear", heading_deg=0.0, speed_mps=1.2)
    times = np.arange(0.0, 7.0, 1e-3)                           # 6 gait cycles of 1.4 m
    feet = walker.scatterer_model(times).positions_m[-2:]       # left and right foot
    foot_speed = np.diff(feet[..., 1], axis=1) / 1e-3            # along the walk (+y)
    standing = np.mean(np.abs(foot_speed) < 0.1, axis=1)
    # stance ~60 % of the cycle; the foot's centre moves a little while the foot rolls
    # (toes up at heel strike, heel rising before toe-off)
    assert np.all((standing > 0.45) & (standing < 0.7))
    assert foot_speed.max() > 3.0 * 1.2                          # swing peaks > 3x body speed
    assert np.allclose(foot_speed.mean(axis=1), 1.2, rtol=0.1)   # feet keep up with the body


def test_slow_walkers_take_shorter_strides():
    # stride length grows ~ sqrt(speed) (gait studies): ~0.97 m at 0.66 m/s, 1.4 m at 1.4 m/s
    def stride_rate_hz(speed):
        walker = make_preset("pedestrian").copy(motion="linear", heading_deg=0.0,
                                                speed_mps=speed)
        times = np.arange(0.0, 12.0, 5e-3)
        foot = walker.scatterer_model(times).positions_m[-1, :, 1] - walker.body_state(times)[0][:, 1]
        spectrum = np.abs(np.fft.rfft(foot - foot.mean()))
        return np.fft.rfftfreq(times.size, 5e-3)[np.argmax(spectrum[1:]) + 1]
    assert abs(stride_rate_hz(0.66) - 0.66 / (1.4 * np.sqrt(0.66 / 1.4))) < 0.1
    assert abs(stride_rate_hz(1.4) - 1.0) < 0.1


def test_torso_speed_swings_about_ten_percent_per_step():
    for speed in (0.7, 1.4):
        walker = make_preset("pedestrian").copy(motion="linear", heading_deg=0.0,
                                                speed_mps=speed)
        times = np.arange(0.0, 6.0, 1e-3)
        torso = walker.scatterer_model(times).positions_m[0, :, 1]
        torso_speed = np.diff(torso) / 1e-3
        swing = (torso_speed.max() - torso_speed.min()) / 2
        assert 0.05 * speed < swing < 0.15 * speed


# ------------------------------------------------ replaying a measured motion
def test_recorded_motion_replays_the_track():
    track_times = np.arange(0.0, 10.0, 0.05)
    track_ranges = 5.5 + 1.2 * np.sin(2 * np.pi * track_times / 6.0)     # walks out and back
    walker = Target(name="Replay", kind="pedestrian", motion="recorded", start_x_m=0.0,
                    start_y_m=5.5, speed_mps=0.8, heading_deg=0.0,
                    track_times_s=tuple(track_times), track_ranges_m=tuple(track_ranges))
    times = np.arange(0.5, 9.5, 1e-3)
    position, heading, speed = walker.body_state(times)
    expected = 5.5 + 1.2 * np.sin(2 * np.pi * times / 6.0)
    assert np.max(np.abs(position[:, 1] - expected)) < 0.01             # follows the track
    true_speed = np.abs(1.2 * 2 * np.pi / 6.0 * np.cos(2 * np.pi * times / 6.0))
    assert np.max(np.abs(speed - true_speed)) < 0.05
    assert np.max(np.abs(np.diff(np.unwrap(heading)))) < 0.05          # turns smoothly
    walked = walker.distance_travelled(np.array([0.0, 9.0]))
    assert abs((walked[1] - walked[0]) - np.trapezoid(
        np.abs(np.gradient(track_ranges, track_times))[track_times <= 9.0],
        track_times[track_times <= 9.0])) < 0.1

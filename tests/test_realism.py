"""Tests for the realism effects: blade flashes, rotor jitter, RCS fluctuation,
frame timing and atmospheric loss."""
import time

import numpy as np

from radar_sim import RadarSimulator, Target
from radar_sim.datasheet import EXAMPLE_SPECS, spec_to_params
from radar_sim.simulator import segment_weight
from radar_sim.targets import aspect_fluctuation
from radar_sim.targets import _rotor_angle, make_preset

WAVELENGTH_77GHZ_M = 299_792_458.0 / 77e9


# ------------------------------------------------------------ blades (task 1)
def test_segment_weight_is_one_for_points_and_flashes_when_perpendicular():
    position = np.array([[[0.0, 20.0, 0.0]]])                    # (S=1, T=1, 3), on +y
    point = segment_weight(position, np.zeros_like(position), WAVELENGTH_77GHZ_M)
    assert np.allclose(point, 1.0)
    across_the_beam = np.array([[[0.06, 0.0, 0.0]]])             # 0.12 m blade along x
    assert np.allclose(segment_weight(position, across_the_beam, WAVELENGTH_77GHZ_M), 1.0)
    at_45_deg = 0.06 * np.array([[[np.sqrt(0.5), np.sqrt(0.5), 0.0]]])
    assert abs(segment_weight(position, at_45_deg, WAVELENGTH_77GHZ_M)[0, 0]) < 0.05


def test_quadcopter_preset_is_realistic():
    drone = make_preset("drone")
    assert drone.rotation_rate_hz == 100.0
    assert drone.blade_length_m == 0.12
    assert make_preset("fixed_wing").rotation_rate_hz == 120.0


def test_rotor_blades_are_segments_without_fluctuation():
    model = make_preset("helicopter").scatterer_model(np.array([0.0, 0.01]))
    is_segment = np.any(model.half_vectors_m != 0.0, axis=(1, 2))
    assert is_segment.sum() >= 2 * 22                            # main rotor: 2 blades x 22
    assert np.all(model.groups[is_segment] == -1)
    assert np.all(model.groups[~is_segment] >= 0)
    assert model.positions_m.shape == model.half_vectors_m.shape


def test_rotor_phase_is_continuous_with_jitter():
    drone = make_preset("drone")
    tip_speed = 2 * np.pi * drone.rotation_rate_hz * drone.blade_length_m
    step_s = 1e-6
    for start_s in (0.0, 3.7, 123.4):
        positions = drone.scatterer_model(np.array([start_s, start_s + step_s])).positions_m
        jump = np.linalg.norm(positions[:, 1] - positions[:, 0], axis=-1).max()
        assert jump < (tip_speed * 1.06 + drone.speed_mps) * step_s * 1.1


def test_rotors_do_not_all_spin_at_the_same_speed():
    times = np.arange(0.0, 2.0, 1e-4)
    rates = [(_rotor_angle(times, 100.0, rotor, 0.03)[-1] - _rotor_angle(times, 100.0, rotor,
                                                                          0.03)[0])
             / (2 * np.pi * times[-1]) for rotor in range(4)]
    assert np.ptp(rates) > 0.2                                   # rev/s differ between rotors
    assert all(abs(rate - 100.0) < 6.0 for rate in rates)
    speed = np.diff(_rotor_angle(times, 100.0, 0, 0.03)) / np.diff(times) / (2 * np.pi)
    assert np.ptp(speed) > 1.0                                   # and the speed wanders


def _frame_seconds(radar, targets):
    simulator = RadarSimulator(radar, targets, seed=1)
    simulator.step(0.0)                                           # warm-up (clutter cache)
    best = np.inf
    for frame in range(1, 5):
        start = time.perf_counter()
        simulator.step(frame * radar.frame_period_s)
        best = min(best, time.perf_counter() - start)
    return best


def test_helicopter_and_turbine_add_little_frame_time():
    radar, _ = spec_to_params(EXAMPLE_SPECS[2])                   # 77 GHz corner radar
    empty = _frame_seconds(radar, [])
    busy = _frame_seconds(radar, [make_preset("helicopter"), make_preset("turbine", 1)])
    assert busy - empty < 0.25


# ------------------------------------------------------- fluctuation (task 2)
def _sample_aspects(model, count=40000, seed=3):
    rng = np.random.default_rng(seed)
    azimuth = rng.uniform(-np.pi, np.pi, count)
    elevation = rng.uniform(-0.5, 0.5, count)
    return aspect_fluctuation(azimuth, elevation, WAVELENGTH_77GHZ_M, 0.4, model, seed=17)


def test_swerling1_fluctuation_has_exponential_power():
    power = np.abs(_sample_aspects("swerling1")) ** 2
    assert abs(power.mean() - 1.0) < 0.1
    assert abs(np.mean(power < 0.1) - 0.095) < 0.03


def test_swerling3_fluctuation_has_chi_square_4_power():
    power = np.abs(_sample_aspects("swerling3")) ** 2
    assert abs(power.mean() - 1.0) < 0.1
    assert abs(np.mean(power < 0.1) - 0.0175) < 0.015


def test_swerling0_does_not_fluctuate():
    assert np.allclose(_sample_aspects("swerling0"), 1.0)


def test_fluctuation_decorrelates_with_aspect_but_is_smooth():
    cell_rad = WAVELENGTH_77GHZ_M / (2 * 0.4)
    seeds = np.arange(2000)
    def field(azimuth):
        return np.array([aspect_fluctuation(np.array([azimuth]), np.array([0.0]),
                                            WAVELENGTH_77GHZ_M, 0.4, "swerling1", seed=s)[0]
                         for s in seeds])
    reference = field(0.3)
    far = field(0.3 + 5 * cell_rad)
    near = field(0.3 + 0.05 * cell_rad)
    def correlation(a, b):
        return abs(np.mean(a * np.conj(b))) / np.sqrt(np.mean(abs(a) ** 2) * np.mean(abs(b) ** 2))
    assert correlation(reference, far) < 0.1
    assert correlation(reference, near) > 0.95


def test_static_target_does_not_twinkle():
    times = np.linspace(0.0, 2.0, 200)
    turbine = make_preset("turbine")
    assert turbine.resolved_rcs_model() == "swerling3"
    factors = turbine.fluctuation(times, WAVELENGTH_77GHZ_M)
    assert np.allclose(factors, factors[:, :1])
    point = make_preset("point")
    assert point.resolved_rcs_model() == "swerling0"
    assert np.allclose(point.fluctuation(times, WAVELENGTH_77GHZ_M), 1.0)


def test_hovering_drone_wobble_makes_it_fluctuate():
    drone = make_preset("drone").copy(motion="static", speed_mps=0.0)
    factors = drone.fluctuation(np.linspace(0.0, 5.0, 500), WAVELENGTH_77GHZ_M)
    assert factors.shape == (1, 500)
    assert np.std(np.abs(factors)) > 0.2


def test_each_bird_of_a_flock_fluctuates_on_its_own():
    flock = make_preset("flock")
    factors = flock.fluctuation(np.linspace(0.0, 1.0, 50), WAVELENGTH_77GHZ_M)
    assert factors.shape[0] == 5
    assert not np.allclose(factors[0], factors[1])


def test_simulator_fluctuation_switch():
    target = make_preset("drone").copy(motion="static", speed_mps=0.0)
    simulator = RadarSimulator(None, [target], seed=0)
    simulator.clutter_enabled = simulator.noise_enabled = False
    peaks = []
    for enabled in (True, False):
        simulator.fluctuation_enabled = enabled
        peaks.append([simulator.step(t).range_doppler_db.max() for t in np.arange(0, 3, 0.25)])
    assert np.ptp(peaks[0]) > 2.0              # dB: it fluctuates with the switch on
    assert np.ptp(peaks[1]) < np.ptp(peaks[0])


# ----------------------------------------------- frame timing, atmosphere (task 4)
def _small_radar(**changes):
    from radar_sim import RadarParams
    settings = dict(samples_per_chirp=128, chirps_per_frame=64, num_rx_channels=4,
                    frame_period_s=0.05)
    settings.update(changes)
    return RadarParams(**settings)


def test_frame_gap_samples_only_inside_bursts():
    radar = _small_radar()
    simulator = RadarSimulator(radar, [], seed=0)
    times = simulator.slow_time_sample_times(0.0, 1.0)
    burst_s = radar.chirps_per_frame * radar.chirp_duration_s
    assert times.size == 20 * radar.chirps_per_frame                 # 20 complete frames
    assert np.all(np.mod(times + 1e-12, radar.frame_period_s) < burst_s)
    simulator.frame_gaps_enabled = False
    continuous = simulator.slow_time_sample_times(0.0, 1.0)
    assert continuous.size == int(round(1.0 / radar.chirp_duration_s))


def test_frame_gap_window_clamped_and_columns_spaced_per_frame():
    radar = _small_radar()
    target = Target(kind="point", motion="linear", start_y_m=20.0, altitude_m=1.0,
                    speed_mps=3.0, heading_deg=0.0, rcs_dbsm=10.0)
    simulator = RadarSimulator(radar, [target], seed=0)
    simulator.stft_window_chirps, simulator.stft_hop_chirps = 256, 128
    assert simulator.effective_stft_window == 64
    columns = [simulator.step(i * radar.frame_period_s).spectrogram_columns_db
               for i in range(10)]
    columns = np.concatenate([c for c in columns if c.size], axis=0)
    assert columns.shape[1] == 64
    assert np.isclose(simulator.spectrogram_column_spacing_s,
                      radar.frame_period_s / simulator.columns_per_frame)
    # the Doppler peak still sits at the target's speed
    peak_velocity = simulator.spectrogram_velocity_bins_mps[np.argmax(columns.mean(axis=0))]
    assert abs(peak_velocity - 3.0) < 2 * radar.max_velocity_mps / 64


def test_frame_gap_recent_signal_uses_burst_sample_rate():
    radar = _small_radar()
    simulator = RadarSimulator(radar, [make_preset("drone")], seed=0)
    for i in range(30):
        simulator.step(i * radar.frame_period_s)
    samples, _ = simulator.recent_slow_time(1.0)
    assert simulator.slow_time_sample_rate_hz == radar.chirps_per_frame / radar.frame_period_s
    assert abs(samples.size - simulator.slow_time_sample_rate_hz) <= radar.chirps_per_frame


def test_absorption_values():
    from radar_sim.config import atmospheric_attenuation_db_per_km as attenuation
    assert 10.0 < attenuation(60e9) < 20.0
    assert 0.2 < attenuation(77e9) < 0.6
    assert 0.1 < attenuation(24e9) < 0.3
    assert attenuation(10e9) < 0.03
    rain = attenuation(77e9, rain_mm_per_h=10.0) - attenuation(77e9)
    assert 4.0 < rain < 8.0


def test_absorption_lowers_snr_at_long_range():
    from radar_sim import RadarParams
    clear = RadarParams(carrier_freq_hz=60e9, atmospheric_absorption=False)
    air = RadarParams(carrier_freq_hz=60e9)
    ratio_db = 10 * np.log10(air.snr_per_sample(500.0, 1.0) / clear.snr_per_sample(500.0, 1.0))
    assert -16.0 < ratio_db < -10.0                    # 2 x 0.5 km x ~13-15 dB/km


def test_detection_range_60ghz_finite_and_monotone():
    from radar_sim import RadarParams
    from radar_sim.datasheet import detection_range_m
    radar = RadarParams(carrier_freq_hz=60e9, tx_power_dbm=30.0)
    ranges = [detection_range_m(radar, 10 ** (rcs / 10)) for rcs in (-20, -10, 0, 10, 20)]
    assert all(np.isfinite(ranges)) and np.all(np.diff(ranges) > 0)
    without = RadarParams(carrier_freq_hz=60e9, tx_power_dbm=30.0, atmospheric_absorption=False)
    assert detection_range_m(without, 10.0) > ranges[-2]


# --------------------------------------------------------- review fixes (final)
def test_segment_weight_matches_dense_line_integral_at_small_angles():
    half_length = 0.125                                          # a 0.25 m segment
    centre = np.array([0.0, 100.0, 0.0])                         # far field of the segment
    for tilt_deg in (0.1, 0.2, 0.3, 0.5):
        direction = np.array([np.cos(np.radians(tilt_deg)), np.sin(np.radians(tilt_deg)), 0.0])
        points = centre + np.linspace(-1, 1, 20001)[:, None] * half_length * direction
        ranges = np.linalg.norm(points, axis=1)
        exact = np.mean(np.exp(1j * 4 * np.pi * (ranges - np.linalg.norm(centre))
                               / WAVELENGTH_77GHZ_M))
        model = segment_weight(centre[None, None], (half_length * direction)[None, None],
                               WAVELENGTH_77GHZ_M)[0, 0]
        assert abs(abs(exact) - abs(model)) < 0.02, tilt_deg   # old (wrong) x/2: 0.2-0.4


def _mean_rotor_power(target, wavelength_m, monkeypatch, segment_m):
    import radar_sim.targets as targets_module
    monkeypatch.setattr(targets_module, "MAX_BLADE_SEGMENT_M", segment_m)
    times = np.arange(0.0, 2.0 / target.rotation_rate_hz, 1e-5 / max(target.rotation_rate_hz, 1))
    model = target.scatterer_model(times)
    blades = model.groups == -1
    weight = segment_weight(model.positions_m[blades], model.half_vectors_m[blades],
                            wavelength_m)
    ranges = np.linalg.norm(model.positions_m[blades], axis=-1)
    field = np.sum(np.sqrt(model.rcs_m2[blades])[:, None] * weight
                   * np.exp(1j * 4 * np.pi * ranges / wavelength_m), axis=0)
    return np.mean(np.abs(field) ** 2), np.max(np.abs(field) ** 2)


def test_rotor_return_does_not_depend_on_segment_count(monkeypatch):
    helicopter = make_preset("helicopter").copy(motion="static", speed_mps=0.0,
                                                rotor_speed_jitter=0.0)
    coarse = _mean_rotor_power(helicopter, WAVELENGTH_77GHZ_M, monkeypatch, 0.25)
    fine = _mean_rotor_power(helicopter, WAVELENGTH_77GHZ_M, monkeypatch, 0.0625)
    assert abs(10 * np.log10(coarse[0] / fine[0])) < 1.0     # mean power within 1 dB
    assert abs(10 * np.log10(coarse[1] / fine[1])) < 1.0     # flash peak within 1 dB


def test_parked_car_does_not_twinkle():
    car = make_preset("car").copy(motion="static", speed_mps=0.0)
    factors = car.fluctuation(np.linspace(0.0, 10.0, 400), WAVELENGTH_77GHZ_M)
    assert np.allclose(factors, factors[:, :1])


def test_two_drones_have_different_rotor_speeds():
    first, second = make_preset("drone", 0), make_preset("drone", 1)
    times = np.arange(0.0, 1.0, 1e-4)
    a = first.scatterer_model(times).positions_m[first.scatterer_model(times).groups == -1]
    b = second.scatterer_model(times).positions_m[second.scatterer_model(times).groups == -1]
    assert not np.allclose(a - a.mean(axis=1, keepdims=True), b - b.mean(axis=1, keepdims=True))


# ------------------------------------- lesson from the real recordings: no frame steps
def test_moving_target_has_no_steps_at_frame_boundaries():
    from radar_sim import RadarParams
    from radar_sim.validation import simulate_range_matrix
    radar = RadarParams(carrier_freq_hz=5.8e9, bandwidth_hz=4e8, chirp_duration_s=1e-3,
                        samples_per_chirp=128, chirps_per_frame=128, frame_period_s=0.128,
                        num_rx_channels=1, hardware_impairments=False)
    walker = Target(name="Reflector", kind="point", motion="linear", start_y_m=4.5,
                    altitude_m=1.0, speed_mps=0.8, heading_deg=0.0, rcs_dbsm=0.0)
    simulator = RadarSimulator(radar, [walker], seed=0)
    simulator.clutter_enabled = simulator.noise_enabled = False
    simulator.multipath_enabled = simulator.fluctuation_enabled = False
    matrix = simulate_range_matrix(simulator, 2.0)
    for range_bin in (11, 12, 13):
        steps = np.abs(np.diff(np.abs(matrix[:, range_bin])))
        for frame in range(1, steps.size // 128):
            boundary = steps[frame * 128 - 1]             # last chirp -> first chirp
            inside = steps[(frame - 1) * 128:frame * 128 - 1].max()
            # no worse than the normal range-migration steps inside the previous frame
            assert boundary <= 2 * inside + 1e-3

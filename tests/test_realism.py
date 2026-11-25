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
    for frame in range(1, 3):
        start = time.perf_counter()
        simulator.step(frame * radar.frame_period_s)
        best = min(best, time.perf_counter() - start)
    return best


def test_helicopter_and_turbine_add_little_frame_time():
    radar, _ = spec_to_params(EXAMPLE_SPECS[2])                   # 77 GHz corner radar
    empty = _frame_seconds(radar, [])
    busy = _frame_seconds(radar, [make_preset("helicopter"), make_preset("turbine", 1)])
    assert busy - empty < 0.2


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

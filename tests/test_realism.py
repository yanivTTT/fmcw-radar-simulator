"""Tests for the realism effects: blade flashes, rotor jitter, RCS fluctuation,
frame timing and atmospheric loss."""
import time

import numpy as np

from radar_sim import RadarSimulator, Target
from radar_sim.datasheet import EXAMPLE_SPECS, spec_to_params
from radar_sim.simulator import segment_weight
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

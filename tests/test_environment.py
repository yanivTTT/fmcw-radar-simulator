"""Ground reflection, two-ray multipath, radar height, clutter and vegetation."""
import numpy as np
import pytest

from radar_sim.environment import (GROUND_TYPES, multipath_paths, reflection_coefficient,
                                   roughness_factor)

WAVELENGTH_77GHZ_M = 299_792_458.0 / 77e9


@pytest.mark.parametrize("polarisation", ["horizontal", "vertical"])
@pytest.mark.parametrize("ground", ["asphalt", "grass", "dry_soil", "water"])
def test_reflection_tends_to_minus_one_at_grazing(ground, polarisation):
    gamma = reflection_coefficient(np.radians(0.01), GROUND_TYPES[ground].permittivity,
                                   polarisation)
    assert abs(gamma + 1.0) < 0.02


def test_vertical_polarisation_has_a_brewster_dip():
    angles = np.radians(np.linspace(0.5, 89.5, 400))
    permittivity = GROUND_TYPES["asphalt"].permittivity
    vertical = np.abs(reflection_coefficient(angles, permittivity, "vertical"))
    horizontal = np.abs(reflection_coefficient(angles, permittivity, "horizontal"))
    assert vertical.min() < 0.15 < horizontal.min()


def test_roughness_kills_reflection_at_steep_angles():
    grass = GROUND_TYPES["grass"]
    assert roughness_factor(np.radians(30.0), grass.roughness_m, WAVELENGTH_77GHZ_M) < 0.01
    assert roughness_factor(np.radians(0.05), grass.roughness_m, WAVELENGTH_77GHZ_M) > 0.9


def test_multipath_ranges_and_weights():
    position = np.array([[[0.0, 50.0, 0.0]]])        # target 1 m above ground, radar at 1 m
    paths = multipath_paths(position, 1.0, GROUND_TYPES["water"], "horizontal",
                            WAVELENGTH_77GHZ_M)
    direct, mixed, image = paths.range_m[:, 0, 0]
    assert np.isclose(direct, 50.0)
    assert np.isclose(image - direct, 2 * 1.0 * 1.0 / 50.0, rtol=0.01)   # 2 h h_t / R
    assert np.isclose(mixed, 0.5 * (direct + image))
    gamma = paths.weight[2, 0, 0] / paths.weight[1, 0, 0] * 2.0          # Γ² / (2Γ) * 2 = Γ
    assert np.isclose(paths.weight[0, 0, 0], 1.0)
    assert np.isclose(paths.weight[2, 0, 0], gamma ** 2)
    assert paths.elevation_rx_rad[2, 0, 0] < 0 < paths.elevation_rx_rad[0, 0, 0] + 1e-9


def _two_way_gain(ranges_m, ground):
    positions = np.stack([np.zeros_like(ranges_m), ranges_m, np.zeros_like(ranges_m)],
                         axis=-1)[None]                                   # (1, T, 3)
    paths = multipath_paths(positions, 1.0, GROUND_TYPES[ground], "horizontal",
                            WAVELENGTH_77GHZ_M)
    field = np.sum(paths.weight * np.exp(1j * 4 * np.pi * paths.range_m / WAVELENGTH_77GHZ_M)
                   * (paths.range_m[0] / paths.range_m) ** 2, axis=0)[0]
    return np.abs(field) ** 2                                             # vs free space


def test_two_ray_lobing_versus_range():
    ranges = np.linspace(20.0, 200.0, 20000)
    water = 10 * np.log10(_two_way_gain(ranges, "water") + 1e-12)
    assert water.min() < -15.0 and water.max() > 6.0                  # deep nulls, peaks up to +12
    assert np.allclose(_two_way_gain(ranges, "off"), 1.0)


def test_targets_below_ground_are_finite_without_reflection():
    positions = np.array([[[0.0, 30.0, -3.0]]])                     # 2 m under the ground
    paths = multipath_paths(positions, 1.0, GROUND_TYPES["asphalt"], "horizontal",
                            WAVELENGTH_77GHZ_M)
    assert np.all(np.isfinite(paths.range_m)) and np.all(np.isfinite(paths.weight))
    assert np.allclose(paths.weight[1:], 0.0)


def test_reflection_is_continuous_for_objects_resting_on_the_ground():
    on, just_above = (multipath_paths(np.array([[[0.0, 30.0, -1.0 + dz]]]), 1.0,
                                      GROUND_TYPES["asphalt"], "horizontal",
                                      WAVELENGTH_77GHZ_M).weight[:, 0, 0]
                      for dz in (0.0, 0.001))
    assert np.allclose(on, just_above, atol=0.01)


def test_multipath_uses_the_fresnel_coefficient_in_our_phase_convention():
    # the echo phase here is +4 pi R / lambda (exp(+jkR)), the opposite sign to the
    # exp(-jkR) convention Fresnel's formula is written in, so the weight is conj(Gamma)
    ground = GROUND_TYPES["water"]
    positions = np.array([[[0.0, 10.0, 0.0]]])
    paths = multipath_paths(positions, 1.0, ground, "vertical", WAVELENGTH_77GHZ_M)
    grazing = np.arctan2(2.0, 10.0)
    gamma = (reflection_coefficient(grazing, ground.permittivity, "vertical")
             * roughness_factor(grazing, ground.roughness_m, WAVELENGTH_77GHZ_M))
    assert np.isclose(paths.weight[1, 0, 0], 2 * np.conj(gamma))


def test_static_clutter_follows_settings_without_reconfigure():
    from radar_sim import RadarParams, RadarSimulator
    simulator = RadarSimulator(RadarParams(samples_per_chirp=128, chirps_per_frame=16,
                                           num_rx_channels=2), [], seed=0)
    simulator.noise_enabled = False
    first, _ = simulator.simulate_range_cube(0.0)
    for change in (dict(multipath_enabled=False),
                   dict(multipath_enabled=True, polarisation="vertical")):
        for name, value in change.items():
            setattr(simulator, name, value)
        changed, _ = simulator.simulate_range_cube(0.0)
        assert not np.allclose(changed, first)
        first = changed
    simulator.params.beam_tilt_deg = 10.0
    assert not np.allclose(simulator.simulate_range_cube(0.0)[0], first)


def test_background_depends_on_the_seed():
    from radar_sim import RadarParams, RadarSimulator
    radar = RadarParams(samples_per_chirp=128, chirps_per_frame=16, num_rx_channels=2)
    a, b, c = (RadarSimulator(radar, [], seed=seed) for seed in (1, 2, 1))
    assert not np.allclose(a.clutter_positions_m, b.clutter_positions_m)
    assert np.allclose(a.clutter_positions_m, c.clutter_positions_m)
    assert not np.allclose(a._environment()[0], b._environment()[0])



# ------------------------------------------------- simulator integration (task 1)
def _point(range_m, altitude_m):
    from radar_sim import Target
    return Target(name="Reflector", kind="point", motion="static", start_x_m=0.0,
                  start_y_m=range_m, altitude_m=altitude_m, speed_mps=0.0, rcs_dbsm=10.0)


def _peak_db(simulator):
    return float(simulator.step(0.0).range_doppler_db.max())


def test_radar_height_sets_the_elevation_seen_by_the_radar():
    from radar_sim import RadarParams, RadarSimulator
    simulator = RadarSimulator(RadarParams(radar_height_m=1.0), [_point(40.0, 1.0)], seed=0)
    truth = simulator.ground_truth(0.0)[0]
    assert abs(truth.elevation_deg) < 1e-6 and np.isclose(truth.range_m, 40.0)
    assert np.isclose(truth.z_m, 1.0)                              # altitude above the ground
    low = RadarSimulator(RadarParams(radar_height_m=3.0), [_point(40.0, 1.0)], seed=0)
    assert low.ground_truth(0.0)[0].elevation_deg < -2.0


def test_beam_tilt_points_the_beam_up():
    from radar_sim import RadarParams, RadarSimulator
    high = _point(40.0, 25.0)
    level = RadarSimulator(RadarParams(elevation_beamwidth_deg=10.0), [high], seed=0)
    tilted = RadarSimulator(RadarParams(elevation_beamwidth_deg=10.0, beam_tilt_deg=30.0),
                            [high], seed=0)
    assert tilted.ground_truth(0.0)[0].snr_db > level.ground_truth(0.0)[0].snr_db + 20


def test_ground_bounce_makes_low_targets_fade_with_range():
    from radar_sim import RadarParams, RadarSimulator
    ratios = []
    for range_m in np.linspace(30.0, 60.0, 16):
        simulator = RadarSimulator(RadarParams(), [_point(range_m, 0.5)], seed=0)
        simulator.clutter_enabled = simulator.noise_enabled = False
        simulator.fluctuation_enabled = False
        simulator.ground_type = "water"
        with_bounce = _peak_db(simulator)
        simulator.multipath_enabled = False
        ratios.append(with_bounce - _peak_db(simulator))
    assert max(ratios) > 3.0 and min(ratios) < -6.0               # constructive and destructive


def test_ground_off_equals_no_multipath():
    from radar_sim import RadarParams, RadarSimulator
    simulator = RadarSimulator(RadarParams(), [_point(45.0, 0.5)], seed=0)
    simulator.clutter_enabled = simulator.noise_enabled = False
    simulator.ground_type = "off"
    off = _peak_db(simulator)
    simulator.multipath_enabled = False
    assert np.isclose(off, _peak_db(simulator), atol=1e-6)


# ---------------------------------------------- clutter and vegetation (task 2)
def test_clutter_power_follows_constant_gamma():
    from radar_sim import RadarParams
    from radar_sim.environment import distributed_clutter
    radar = RadarParams(radar_height_m=3.0)
    ground = GROUND_TYPES["grass"]
    patches = distributed_clutter(radar, ground, seed=4)
    assert 500 < patches.rcs_m2.size <= 3000
    assert np.allclose(patches.positions_m[:, 2], 0.0)             # on the ground
    expected = 10 ** (ground.gamma_db / 10) * np.sin(patches.grazing_rad) * patches.area_m2
    ratio_db = 10 * np.log10(patches.rcs_m2.sum() / expected.sum())
    assert abs(ratio_db) < 1.5


def _doppler_spread_mps(wind_mps):
    from radar_sim import RadarParams
    from radar_sim.environment import VegetationModel
    radar = RadarParams()
    vegetation = VegetationModel.create(radar, count=60, seed=2, wind_speed_mps=wind_mps)
    times = np.arange(0, 2.0, radar.chirp_duration_s)
    factors = vegetation.moving_factors(times, radar.wavelength_m)      # (V, T)
    spectrum = np.sum(np.abs(np.fft.fftshift(np.fft.fft(factors, axis=1), axes=1)) ** 2, axis=0)
    velocity = (np.arange(times.size) - times.size // 2) / times.size \
        / radar.chirp_duration_s * radar.wavelength_m / 2
    order = np.argsort(np.abs(velocity))
    cumulative = np.cumsum(spectrum[order]) / spectrum.sum()
    return float(np.abs(velocity[order])[np.searchsorted(cumulative, 0.99)])


def test_vegetation_spectrum_is_narrow_and_widens_with_wind():
    calm, windy = _doppler_spread_mps(5.0), _doppler_spread_mps(15.0)
    assert 0.2 < calm < 1.2
    assert windy > calm


def test_vegetation_dc_and_ac_split_follows_billingsley():
    from radar_sim import RadarParams
    from radar_sim.environment import billingsley_dc_to_ac_db
    # 77 GHz, 5 m/s (11.2 mph): -15.5 log10(11.2) - 12.1 log10(77) + 63.2 = 24.1 dB
    assert np.isclose(billingsley_dc_to_ac_db(5.0, 77e9), 24.1, atol=0.3)
    assert billingsley_dc_to_ac_db(15.0, 77e9) < billingsley_dc_to_ac_db(5.0, 77e9)


def test_mti_removes_static_clutter_but_not_vegetation():
    from radar_sim import RadarParams, RadarSimulator
    radar = RadarParams(chirps_per_frame=256)
    simulator = RadarSimulator(radar, [], seed=0)
    simulator.wind_speed_mps = 15.0
    static = simulator.step(0.0).range_doppler_db
    zero = radar.chirps_per_frame // 2
    simulator.mti_enabled = True
    moving = simulator.step(0.05).range_doppler_db
    assert static[:, zero].max() - moving[:, zero].max() > 20.0
    near_zero = np.r_[zero - 4:zero - 1, zero + 2:zero + 5]
    assert moving[:, near_zero].max() > 10.0                       # leaves still visible

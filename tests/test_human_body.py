"""The full-body person: 14 ellipsoid segments moved by normal-gait joint angles."""
import numpy as np
import pytest

from radar_sim import RadarParams, RadarSimulator, Target
from radar_sim.human import (SEGMENTS, ellipsoid_rcs, gait_angles_deg)


def _person(**changes):
    settings = dict(name="Person", kind="pedestrian", motion="linear", start_x_m=0.0,
                    start_y_m=5.0, speed_mps=1.4, heading_deg=0.0, rcs_dbsm=0.0,
                    height_m=1.78)
    settings.update(changes)
    return Target(**settings)


def test_ellipsoid_rcs_formula():
    a, c = 0.05, 0.2
    side = ellipsoid_rcs(np.array([[1.0, 0.0, 0.0]]), a, a, c)[0]     # broadside to the bone
    end = ellipsoid_rcs(np.array([[0.0, 0.0, 1.0]]), a, a, c)[0]      # along the bone
    assert np.isclose(side, np.pi * c ** 2)                            # pi a^4 c^2 / a^4
    assert np.isclose(end, np.pi * a ** 4 / c ** 2)
    sphere = ellipsoid_rcs(np.array([[0.6, 0.0, 0.8]]), 0.1, 0.1, 0.1)[0]
    assert np.isclose(sphere, np.pi * 0.1 ** 2)                        # sphere: pi r^2


def test_full_body_has_fourteen_segments_with_human_proportions():
    standing = _person(motion="static", speed_mps=0.0)
    model = standing.scatterer_model(np.array([0.0]))
    assert len(SEGMENTS) == 14 and model.positions_m.shape[0] == 14
    height = {name: model.positions_m[index, 0, 2] for index, name in enumerate(SEGMENTS)}
    assert 1.55 < height["head"] < 1.75                                # ~0.93 H
    assert 1.2 < height["chest"] < 1.45
    assert 0.6 < height["left thigh"] < 0.8 and 0.2 < height["left shank"] < 0.4
    assert height["left foot"] < 0.1


def test_gait_angles_follow_normal_walking():
    phase = np.linspace(0.0, 1.0, 1001)
    hip, knee, ankle = gait_angles_deg(phase)
    assert 25 < hip.max() < 35 and -15 < hip.min() < -5               # flex / extend
    assert 55 < knee.max() < 65 and np.argmax(knee) / 1000 > 0.6      # peak in swing
    assert -20 < ankle.min() < -10                                     # push-off
    assert np.allclose([hip[0], knee[0], ankle[0]], [hip[-1], knee[-1], ankle[-1]])


def test_stance_foot_does_not_slide_much():
    walker = _person(speed_mps=1.4)
    times = np.arange(0.0, 5.0, 1e-3)
    foot = walker.scatterer_model(times).positions_m[SEGMENTS.index("left foot")]
    ground_speed = np.abs(np.diff(foot[:, 1]) / 1e-3)                  # walking along +y
    slow = ground_speed < 0.3 * 1.4
    assert slow.mean() > 0.45                                          # planted ~half the time
    assert np.isclose(np.mean(np.diff(foot[:, 1]) / 1e-3), 1.4, rtol=0.1)   # keeps up


def test_echo_strength_depends_on_viewing_angle():
    radar = RadarParams(radar_height_m=1.0)
    toward = _person(motion="static", speed_mps=0.0, heading_deg=180.0)   # faces the radar
    side_on = _person(motion="static", speed_mps=0.0, heading_deg=90.0)
    front = toward.scatterer_model(np.array([0.0]), radar.radar_height_m)
    side = side_on.scatterer_model(np.array([0.0]), radar.radar_height_m)
    front_total = np.sum(front.rcs_m2 * front.rcs_scale[:, 0])
    side_total = np.sum(side.rcs_m2 * side.rcs_scale[:, 0])
    assert np.isclose(10 * np.log10(front_total), 0.0, atol=1.0)       # rcs_dbsm = frontal level
    assert side_total < front_total                                    # narrower from the side


def test_full_body_adds_no_extra_swerling_flicker():
    assert _person().resolved_rcs_model() == "swerling0"
    assert _person(body_model="points").resolved_rcs_model() == "swerling1"


def test_points_model_is_still_available():
    model = _person(body_model="points").scatterer_model(np.array([0.0, 0.1]))
    assert model.positions_m.shape[0] == 8


@pytest.mark.parametrize("speed", [0.7, 1.4, 3.0])
def test_full_body_runs_in_the_simulator(speed):
    simulator = RadarSimulator(RadarParams(samples_per_chirp=128, chirps_per_frame=32,
                                           num_rx_channels=2), [_person(speed_mps=speed)],
                               seed=0)
    frame = simulator.step(0.0)
    assert np.all(np.isfinite(frame.range_doppler_db))

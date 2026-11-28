"""The app opens on its main question: can this radar see a drone?"""
import numpy as np

from radar_sim import RadarParams, default_scenario
from radar_sim.datasheet import evaluate
from radar_sim.simulator import TargetTruth
from radar_sim.targets import SCENARIOS


def test_the_first_scenario_is_one_drone():
    assert next(iter(SCENARIOS)).startswith("Basic")
    targets = default_scenario()
    assert len(targets) == 1 and targets[0].kind == "drone"
    assert targets[0].altitude_m > 5.0                      # flying, not on the ground


def test_the_default_radar_sees_the_default_drone():
    drone = evaluate(RadarParams(), default_scenario(), duration_s=30.0)[0]
    assert drone.detected_fraction > 0.9
    assert drone.in_fov_fraction == 1.0


def _truth(detected, snr_db=25.0, range_m=50.0, azimuth_deg=0.0, elevation_deg=10.0):
    return TargetTruth(name="Drone", x_m=0.0, y_m=range_m, z_m=20.0, range_m=range_m,
                       radial_velocity_mps=-4.0, azimuth_deg=azimuth_deg,
                       elevation_deg=elevation_deg, snr_db=snr_db, detected=detected)


def test_verdict_text_says_yes_or_no_in_plain_words():
    from radar_sim.gui import detection_verdict
    radar = RadarParams()
    yes = detection_verdict(_truth(True), radar, recent=[True] * 18 + [False] * 2,
                            threshold_db=5.6)
    assert "DETECTED" in yes and "90 %" in yes and "50 m" in yes
    weak = detection_verdict(_truth(False, snr_db=3.0), radar, recent=[False] * 20,
                             threshold_db=5.6)
    assert "NOT DETECTED" in weak and "too weak" in weak
    outside = detection_verdict(_truth(False, azimuth_deg=80.0), radar, recent=[False],
                                threshold_db=5.6)
    assert "outside" in outside

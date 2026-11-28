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


def _truth(detected, snr_db=25.0, range_m=50.0, speed=-4.0, azimuth_deg=0.0,
           elevation_deg=10.0):
    return TargetTruth(name="Drone", x_m=0.0, y_m=range_m, z_m=20.0, range_m=range_m,
                       radial_velocity_mps=speed, azimuth_deg=azimuth_deg,
                       elevation_deg=elevation_deg, snr_db=snr_db, detected=detected)


def test_miss_reason_in_a_few_words():
    from radar_sim.gui import miss_reason
    radar = RadarParams()                     # max range 192 m, max speed 24.3 m/s, FOV 120 x 60
    def why(**changes):
        return miss_reason(_truth(False, **changes), radar, threshold_db=5.6, mti_enabled=True)
    assert miss_reason(_truth(True), radar, 5.6, True) == ""
    assert "range" in why(range_m=250.0, snr_db=float("-inf"))
    assert "field of view" in why(azimuth_deg=80.0)
    assert "field of view" in why(elevation_deg=40.0)
    assert "too fast" in why(speed=30.0)
    assert "too slow" in why(speed=0.1)
    assert "too weak" in why(snr_db=3.0)                 # clearly below the 5.6 dB threshold
    borderline = why(snr_db=7.0)                         # close to the threshold: not sure
    assert borderline.startswith("unknown") and "borderline" in borderline
    assert why().startswith("unknown")                   # strong, in view, normal speed: not sure

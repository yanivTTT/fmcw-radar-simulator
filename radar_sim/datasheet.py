"""Datasheet-level radar description, conversion to simulator parameters, and a
"will this radar work for my scene?" evaluation.

A shop / datasheet lists things like frequency band, detection range, range
resolution, max speed, field of view, number of antennas and update rate. This
module turns those numbers into the FMCW parameters the simulator needs, and then
checks a radar against the targets in a scene.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .config import SPEED_OF_LIGHT, RadarParams
from .detection import probability_of_detection, snr_needed, threshold_for_pfa
from .targets import Target

# "Detection range" on a datasheet is taken to mean the usual industry definition: the
# boresight range at which the reference target is detected 90 % of the time, with a
# false-alarm rate of 1e-6 per cell, for a fluctuating (Swerling 1) target.
DETECTION_PD = 0.9
FALSE_ALARM_RATE = 1e-6
REFERENCE_RCS_MODEL = "swerling1"
CHIRPS_PER_FRAME_CHOICES = [16, 32, 64, 128, 256, 512]
SAMPLES_PER_CHIRP_CHOICES = [64, 128, 256, 512, 1024]
ASSUMED_NOISE_FIGURE_DB = 12.0
ASSUMED_SYSTEM_LOSS_DB = 3.0


@dataclass
class RadarSpec:
    """What a radar datasheet / shop page typically tells you."""
    name: str = "My radar"
    price_usd: float = 0.0
    frequency_ghz: float = 77.0
    detection_range_m: float = 150.0      # for the reference target below
    reference_rcs_dbsm: float = 10.0      # person ~0, car ~10, small drone ~-15
    range_resolution_m: float = 0.75
    max_speed_mps: float = 24.0
    speed_resolution_mps: float = 0.4
    horizontal_fov_deg: float = 120.0
    vertical_fov_deg: float = 60.0
    num_tx_antennas: int = 1
    num_rx_antennas: int = 8
    update_rate_hz: float = 20.0

    def copy(self, **changes) -> "RadarSpec":
        return replace(self, **changes)


# Typical product classes (illustrative values, not specific products).
EXAMPLE_SPECS = [
    RadarSpec("Budget 24 GHz motion sensor", 10, 24.0, 8.0, 0.0, 0.75, 5.0, 0.25,
              90.0, 90.0, 1, 2, 10.0),
    RadarSpec("Mid-range 60 GHz mmWave sensor", 40, 60.0, 15.0, 0.0, 0.05, 8.0, 0.2,
              120.0, 120.0, 3, 4, 10.0),
    RadarSpec("77 GHz automotive corner radar", 150, 77.0, 80.0, 10.0, 0.3, 30.0, 0.25,
              150.0, 20.0, 3, 4, 20.0),
    RadarSpec("77 GHz long-range automotive radar", 500, 77.0, 250.0, 10.0, 1.0, 50.0, 0.4,
              20.0, 10.0, 3, 4, 20.0),
    RadarSpec("Professional drone-detection radar", 15000, 9.5, 600.0, -15.0, 1.0, 40.0, 0.6,
              90.0, 40.0, 1, 8, 4.0),
]


def _first_at_least(value, choices):
    return next((choice for choice in choices if choice >= value), choices[-1])


def spec_to_params(spec: RadarSpec) -> tuple[RadarParams, list[str]]:
    """Datasheet -> FMCW parameters. Returns the parameters and notes on compromises."""
    notes: list[str] = []
    carrier_freq_hz = max(spec.frequency_ghz, 0.5) * 1e9
    wavelength_m = SPEED_OF_LIGHT / carrier_freq_hz
    range_resolution_m = max(spec.range_resolution_m, 0.005)
    bandwidth_hz = SPEED_OF_LIGHT / (2 * range_resolution_m)          # dR = c / 2B

    # max unambiguous speed = lambda / (4 T_chirp)
    chirp_duration_s = wavelength_m / (4 * max(spec.max_speed_mps, 0.05))
    clipped = float(np.clip(chirp_duration_s, 2e-6, 5e-3))
    if clipped != chirp_duration_s:
        notes.append(f"Max speed is outside what one chirp can do; using "
                     f"{wavelength_m / (4 * clipped):.1f} m/s.")
    chirp_duration_s = clipped

    # speed resolution = lambda / (2 M T_chirp), limited by the frame period
    frame_period_s = 1.0 / max(spec.update_rate_hz, 0.5)
    chirps_needed = wavelength_m / (2 * max(spec.speed_resolution_mps, 0.01) * chirp_duration_s)
    chirps_per_frame = _first_at_least(chirps_needed, CHIRPS_PER_FRAME_CHOICES)
    while (chirps_per_frame > CHIRPS_PER_FRAME_CHOICES[0]
           and chirps_per_frame * chirp_duration_s > 0.8 * frame_period_s):
        chirps_per_frame //= 2
    actual_speed_resolution = wavelength_m / (2 * chirps_per_frame * chirp_duration_s)
    if actual_speed_resolution > spec.speed_resolution_mps * 1.5:
        notes.append(f"Speed resolution is limited by the update rate or the max speed: "
                     f"{actual_speed_resolution:.2f} m/s instead of "
                     f"{spec.speed_resolution_mps:.2f}.")

    # max range = samples x range resolution; leave 15% margin past the detection range
    samples_per_chirp = _first_at_least(1.15 * spec.detection_range_m / range_resolution_m,
                                        SAMPLES_PER_CHIRP_CHOICES)
    if samples_per_chirp * range_resolution_m < spec.detection_range_m:
        notes.append(f"Range resolution and detection range need too many range bins; the "
                     f"simulated radar only reaches {samples_per_chirp * range_resolution_m:.0f} m.")

    horizontal_fov = float(np.clip(spec.horizontal_fov_deg, 5, 180))
    vertical_fov = float(np.clip(spec.vertical_fov_deg, 5, 180))
    # antenna gain from the beam size: G ~ 32400 / (horizontal deg x vertical deg)
    antenna_gain_dbi = 10 * np.log10(max(32400.0 / (horizontal_fov * vertical_fov), 1.0))
    num_virtual_channels = int(np.clip(spec.num_tx_antennas * spec.num_rx_antennas, 1, 32))

    radar = RadarParams(
        carrier_freq_hz=carrier_freq_hz, bandwidth_hz=bandwidth_hz,
        chirp_duration_s=chirp_duration_s, samples_per_chirp=samples_per_chirp,
        chirps_per_frame=chirps_per_frame, num_rx_channels=num_virtual_channels,
        frame_period_s=frame_period_s, tx_power_dbm=0.0, antenna_gain_dbi=float(antenna_gain_dbi),
        noise_figure_db=ASSUMED_NOISE_FIGURE_DB, system_loss_db=ASSUMED_SYSTEM_LOSS_DB,
        azimuth_beamwidth_deg=horizontal_fov, elevation_beamwidth_deg=vertical_fov)
    # Calibrate transmit power so the reference target is detected with Pd = 90 % at
    # the stated detection range (this lumps power, gain and noise into one number).
    snr_at_0dbm = radar.snr_per_sample(spec.detection_range_m,
                                       10 ** (spec.reference_rcs_dbsm / 10))
    radar.tx_power_dbm = float(10 * np.log10(detection_snr_needed(radar)
                                             / (snr_at_0dbm * radar.map_snr_gain)))
    return radar, notes


def detection_threshold(radar: RadarParams) -> float:
    """CFAR threshold (linear, over mean noise) for FALSE_ALARM_RATE on this radar."""
    return threshold_for_pfa(FALSE_ALARM_RATE, radar.num_rx_channels)


def detection_snr_needed(radar: RadarParams, rcs_model: str = REFERENCE_RCS_MODEL) -> float:
    """Range-Doppler-map SNR (linear, per channel) that gives Pd = DETECTION_PD."""
    return snr_needed(DETECTION_PD, radar.num_rx_channels, detection_threshold(radar),
                      rcs_model)


def detection_range_m(radar: RadarParams, rcs_m2: float,
                      rcs_model: str = REFERENCE_RCS_MODEL) -> float:
    """Boresight range at which a target of this RCS is detected 90 % of the time.

    Without air loss SNR falls as 1/R^4, so R = R_1m * (SNR_1m / SNR_needed)^(1/4). Air
    and rain loss make it fall faster, so the range is found by bisection, starting
    from that loss-free answer (always an upper bound).
    """
    needed = detection_snr_needed(radar, rcs_model)
    snr_at_1m = radar.snr_per_sample(1.0, rcs_m2) * radar.map_snr_gain
    upper = float((snr_at_1m / needed) ** 0.25 * radar.propagation_loss(1.0) ** -0.25)
    if radar.attenuation_db_per_km <= 0.0:
        return upper
    low, high = 0.0, upper
    for _ in range(80):
        middle = 0.5 * (low + high)
        if radar.snr_per_sample(middle, rcs_m2) * radar.map_snr_gain >= needed:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def params_to_spec(radar: RadarParams, name="Custom", price_usd=0.0,
                   reference_rcs_dbsm=10.0) -> RadarSpec:
    return RadarSpec(
        name=name, price_usd=price_usd, frequency_ghz=radar.carrier_freq_hz / 1e9,
        detection_range_m=detection_range_m(radar, 10 ** (reference_rcs_dbsm / 10)),
        reference_rcs_dbsm=reference_rcs_dbsm, range_resolution_m=radar.range_resolution_m,
        max_speed_mps=radar.max_velocity_mps, speed_resolution_mps=radar.velocity_resolution_mps,
        horizontal_fov_deg=radar.azimuth_beamwidth_deg,
        vertical_fov_deg=radar.elevation_beamwidth_deg, num_tx_antennas=1,
        num_rx_antennas=radar.num_rx_channels, update_rate_hz=1.0 / radar.frame_period_s)


# ---------------------------------------------------------------- evaluation
GOOD, MARGINAL, POOR, NA = "good", "marginal", "poor", "n/a"


@dataclass
class TargetEval:
    name: str
    kind: str
    detection_range_m: float            # for this target's RCS (Pd 90 %), on boresight
    detected_fraction: float            # expected share of frames in which it is detected
    in_fov_fraction: float              # share of the time inside the beam (angle only)
    min_range_m: float
    max_range_m: float
    max_radial_speed_mps: float
    speed_measured_ok: bool             # below the radar's max speed (no aliasing)
    fastest_part_speed_mps: float       # fastest moving part (blades, limbs, wings)
    micro_doppler_spread_mps: float     # spread of part speeds around the body speed
    micro_doppler_rating: str           # GOOD / MARGINAL / POOR / NA
    merged_fraction: float              # share of the time unresolved from another target
    verdict: str
    reasons: list[str] = field(default_factory=list)


def _range_and_angles(positions_m):
    x, y, z = positions_m[..., 0], positions_m[..., 1], positions_m[..., 2]
    ground_range = np.hypot(x, y)
    slant_range = np.maximum(np.hypot(ground_range, z), 1e-3)
    return slant_range, np.arctan2(x, y), np.arctan2(z, ground_range)


def _micro_doppler_speeds(target: Target, start_s: float):
    """Fastest part speed and spread of part speeds around the body (radial, m/s)."""
    rate_hz = max(target.rotation_rate_hz, 0.5)
    step_s = float(np.clip(1.0 / (40 * rate_hz), 2e-4, 5e-3))   # ~40 samples per rotation
    times_s = start_s + np.arange(0.0, 1.5, step_s)
    model = target.scatterer_model(times_s)
    # both ends of every blade segment (points have zero half-vectors), so blade tips count
    positions_m = np.concatenate([model.positions_m + model.half_vectors_m,
                                  model.positions_m - model.half_vectors_m])
    part_range = _range_and_angles(positions_m)[0]               # (S, T)
    part_speed = np.diff(part_range, axis=1) / step_s
    body_centre, _, _ = target.body_state(times_s)
    body_speed = np.diff(_range_and_angles(body_centre)[0]) / step_s
    fastest_part = float(np.percentile(np.abs(part_speed), 99))
    spread = float(np.percentile(np.abs(part_speed - body_speed[None, :]), 99))
    return fastest_part, spread


def evaluate(radar: RadarParams, targets: list[Target], duration_s: float = 30.0,
             step_s: float = 0.1) -> list[TargetEval]:
    """Check every target against the radar over `duration_s` seconds of its motion."""
    elapsed_s = np.arange(0.0, duration_s, step_s)
    tracks = []                                   # (range, azimuth, elevation, radial speed)
    for target in targets:
        times_s = target.motion_start_time_s + elapsed_s
        now, _, _ = target.body_state(times_s)
        a_moment_later, _, _ = target.body_state(times_s + 1e-3)
        radar_position = np.array([0.0, 0.0, radar.radar_height_m])
        range_m, azimuth, elevation = _range_and_angles(now - radar_position)
        radial_speed = (_range_and_angles(a_moment_later - radar_position)[0] - range_m) / 1e-3
        tracks.append((range_m, azimuth, elevation, radial_speed))

    evaluations = []
    for index, (target, (range_m, azimuth, elevation, radial_speed)) in enumerate(
            zip(targets, tracks)):
        rcs_m2 = target.total_rcs_m2()
        rcs_model = target.resolved_rcs_model()
        map_snr = (radar.snr_per_sample(range_m, rcs_m2, radar.beam_gain(azimuth, elevation))
                   * radar.map_snr_gain)
        in_range = range_m < radar.max_range_m * 0.999
        in_fov = ((np.abs(azimuth) <= np.radians(radar.azimuth_beamwidth_deg / 2))
                  & (np.abs(elevation) <= np.radians(radar.elevation_beamwidth_deg / 2)))
        detection_probability = np.where(
            in_range, probability_of_detection(map_snr, radar.num_rx_channels,
                                               detection_threshold(radar), rcs_model), 0.0)
        max_radial_speed = float(np.max(np.abs(radial_speed)))
        speed_ok = max_radial_speed < radar.max_velocity_mps

        # separation from other targets: unresolved if within one range cell
        # AND one angle cell at the same time
        merged = np.zeros_like(range_m, dtype=bool)
        angle_resolution = np.radians(radar.angle_resolution_deg)
        for other_index, (other_range, other_azimuth, _, _) in enumerate(tracks):
            if other_index != index:
                merged |= ((np.abs(range_m - other_range) < radar.range_resolution_m)
                           & (np.abs(azimuth - other_azimuth) < angle_resolution))

        if target.kind == "point":
            fastest_part, spread, micro_rating = max_radial_speed, 0.0, NA
        else:
            fastest_part, spread = _micro_doppler_speeds(target, target.motion_start_time_s)
            spread_in_bins = spread / radar.velocity_resolution_mps
            if spread_in_bins < 2:
                micro_rating = POOR
            elif fastest_part > radar.max_velocity_mps or spread_in_bins < 4:
                micro_rating = MARGINAL
            else:
                micro_rating = GOOD

        reasons = []
        detected_fraction = float(np.mean(detection_probability))
        if detected_fraction < 0.9:
            # why is it missed? split the missed time into its causes, largest first
            missed = 1.0 - detection_probability
            causes = [
                (np.mean(missed * ~in_range), "beyond the radar's max range"),
                (np.mean(missed * (in_range & ~in_fov)), "outside the field of view"),
                (np.mean(missed * (in_range & in_fov)),
                 "too far away for its size (signal too weak)"),
            ]
            for fraction, text in sorted(causes, key=lambda cause: -cause[0]):
                if fraction >= 0.05:
                    reasons.append(f"{text} {100 * fraction:.0f}% of the time")
        if not speed_ok:
            reasons.append(f"speed {max_radial_speed:.1f} m/s exceeds the radar's "
                           f"±{radar.max_velocity_mps:.1f} m/s (speed reads wrong)")
        if np.mean(merged) > 0.2:
            reasons.append("often merges with another target")
        if micro_rating == POOR:
            reasons.append("speed resolution too coarse to see its moving parts")
        elif micro_rating == MARGINAL and fastest_part > radar.max_velocity_mps:
            reasons.append("fast parts (blades/wings) alias in Doppler")

        if detected_fraction < 0.5:
            verdict = POOR
        elif detected_fraction < 0.9 or not speed_ok or np.mean(merged) > 0.2:
            verdict = MARGINAL
        else:
            verdict = GOOD

        evaluations.append(TargetEval(
            name=target.name, kind=target.kind,
            detection_range_m=detection_range_m(radar, rcs_m2, rcs_model),
            detected_fraction=detected_fraction, in_fov_fraction=float(np.mean(in_fov)),
            min_range_m=float(range_m.min()), max_range_m=float(range_m.max()),
            max_radial_speed_mps=max_radial_speed, speed_measured_ok=bool(speed_ok),
            fastest_part_speed_mps=fastest_part, micro_doppler_spread_mps=spread,
            micro_doppler_rating=micro_rating, merged_fraction=float(np.mean(merged)),
            verdict=verdict, reasons=reasons))
    return evaluations

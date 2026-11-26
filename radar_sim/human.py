"""A walking person made of 14 ellipsoid body segments.

This is the standard radar model of a human (Chen, "The Micro-Doppler Effect in Radar";
Van Dorp & Groen), kept simple:

* Body proportions: Winter's segment lengths as fractions of the body height H
  (Winter, "Biomechanics and Motor Control of Human Movement").
* Joint angles over one gait cycle: typical normal-walking values (Perry & Burnfield,
  "Gait Analysis"; Winter 1991), joined by a smooth periodic curve. Values are typical,
  not one person's measurement.
* Each segment echoes from its centre with the geometric-optics ellipsoid radar cross
  section, which depends on the direction the radar looks at it from.

Body frame: "along" = forward (walking direction), "across" = to the left, "up" = up,
origin on the ground below the body centre.
"""
from __future__ import annotations

import numpy as np

SEGMENTS = ["head", "chest", "abdomen", "pelvis",
            "left upper arm", "right upper arm", "left forearm", "right forearm",
            "left thigh", "right thigh", "left shank", "right shank",
            "left foot", "right foot"]
LIMBS = [name for name in SEGMENTS if name.startswith(("left", "right"))]

# Winter's segment lengths as fractions of body height
PROPORTIONS = {"hip_height": 0.530, "shoulder_height": 0.818, "head_centre": 0.935,
               "thigh": 0.245, "shank": 0.246, "upper_arm": 0.186, "forearm": 0.254,
               "foot": 0.152, "hip_width": 0.191, "shoulder_width": 0.259}
# ellipsoid semi-axes (m) for a 1.78 m person: (front-back, left-right, along the bone/up)
TRUNK_AXES = {"head": (0.095, 0.080, 0.115), "chest": (0.110, 0.170, 0.130),
              "abdomen": (0.100, 0.150, 0.100), "pelvis": (0.100, 0.170, 0.080)}
LIMB_RADIUS = {"upper arm": 0.045, "forearm": 0.035, "thigh": 0.075, "shank": 0.050,
               "foot": 0.045}

# typical sagittal joint angles (deg) at % of the gait cycle (0 = heel strike)
_HIP = [(0, 30), (10, 27), (30, 10), (50, -10), (60, -5), (75, 20), (87, 32), (100, 30)]
_KNEE = [(0, 5), (15, 18), (40, 4), (60, 38), (72, 62), (85, 30), (97, 3), (100, 5)]
_ANKLE = [(0, 0), (7, -7), (45, 10), (62, -16), (75, -2), (90, 1), (100, 0)]
# foot pitch to the ground (deg, + = toes up): heel strike, flat foot, heel rise, toe-off
_FOOT_PITCH = [(0, 20), (8, 0), (45, 0), (60, -45), (72, -15), (88, 8), (100, 20)]
SWING_LIFT = 0.14              # ankle lift in swing for a 1.78 m person (m)
_HARMONICS = 8
STANCE_FRACTION = 0.6


def _fourier(points):
    """Smooth periodic curve through the key points: low-order Fourier fit."""
    phase = np.linspace(0.0, 1.0, 1000, endpoint=False)
    xs, ys = np.array(points, dtype=float).T
    values = np.interp(phase * 100.0, xs, ys)
    spectrum = np.fft.rfft(values) / phase.size
    return spectrum[:_HARMONICS + 1]


_COEFFICIENTS = {name: _fourier(points)
                 for name, points in (("hip", _HIP), ("knee", _KNEE), ("ankle", _ANKLE),
                                      ("foot", _FOOT_PITCH))}


def _evaluate(name, phase):
    coefficients = _COEFFICIENTS[name]
    phase = np.asarray(phase, dtype=float)
    harmonics = np.arange(coefficients.size)
    terms = np.exp(2j * np.pi * np.multiply.outer(phase, harmonics))
    weights = np.where(harmonics == 0, 1.0, 2.0)
    return np.real(terms @ (coefficients * weights))


def gait_angles_deg(phase):
    """Hip flexion, knee flexion and ankle dorsiflexion (deg) at gait phase 0..1."""
    return _evaluate("hip", phase), _evaluate("knee", phase), _evaluate("ankle", phase)


def ellipsoid_rcs(directions, a, b, c):
    """Geometric-optics RCS of an ellipsoid seen along unit directions (N, 3) given in the
    ellipsoid's own axes (semi-axes a, b, c):
        sigma = pi a^2 b^2 c^2 / (a^2 u_a^2 + b^2 u_b^2 + c^2 u_c^2)^2
    """
    u = np.asarray(directions, dtype=float)
    denominator = (a * u[..., 0]) ** 2 + (b * u[..., 1]) ** 2 + (c * u[..., 2]) ** 2
    return np.pi * a ** 2 * b ** 2 * c ** 2 / np.maximum(denominator, 1e-12) ** 2


def _hip_scale(stride_m, thigh_m, shank_m):
    """Scale of the hip swing so the stance foot keeps up with the ground: during stance
    the ankle must move back (relative to the hip) by stance x stride."""
    phase = np.array([0.0, STANCE_FRACTION])
    hip, knee, _ = gait_angles_deg(phase)
    mean_hip = _evaluate("hip", np.linspace(0, 1, 200, endpoint=False)).mean()

    def ankle_travel(scale):
        h = np.radians(mean_hip + scale * (hip - mean_hip))
        k = np.radians(knee)
        along = thigh_m * np.sin(h) + shank_m * np.sin(h - k)
        return along[0] - along[1]

    low, high = 0.1, 3.0
    target = STANCE_FRACTION * stride_m
    for _ in range(50):
        middle = 0.5 * (low + high)
        if ankle_travel(middle) < target:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high), mean_hip


def body_segments(cycles, walking, height_m, stride_m):
    """Pose of the 14 segments for gait cycles (T,) and walking weight 0..1 (T,).

    Returns {name: (centre (T, 3), bone direction (T, 3), semi-axes (a, b, c))}, in the
    body frame (along, across, up). Trunk segments are axis-aligned (bone = up).
    """
    scale_h = height_m / 1.78
    length = {key: value * height_m for key, value in PROPORTIONS.items()}
    cycles = np.asarray(cycles, dtype=float)
    walking = np.asarray(walking, dtype=float)
    ones = np.ones_like(cycles)
    bob = 0.02 * walking * -np.cos(4 * np.pi * cycles)       # highest at mid-stance
    segments = {}

    def vector(along, up, across=0.0):
        return np.stack(np.broadcast_arrays(along, across, up), axis=-1)

    def add_limb(name, start, angle, bone_length, radius):
        direction = vector(np.sin(angle), -np.cos(angle))
        centre = start + 0.5 * bone_length * direction
        segments[name] = (centre, direction, (radius * scale_h, radius * scale_h,
                                              0.5 * bone_length))
        return start + bone_length * direction

    leg_length = length["thigh"] + length["shank"]
    ankle_height = length["hip_height"] - leg_length
    for side, sign, shift in (("left", 1.0, 0.0), ("right", -1.0, 0.5)):
        phase = np.mod(cycles + shift, 1.0)
        # ankle path relative to the hip: planted on the ground during stance (it moves
        # back exactly as fast as the body moves forward), then swings forward one stride
        # with a half-sine speed profile while lifting
        swing = np.clip((phase - STANCE_FRACTION) / (1.0 - STANCE_FRACTION), 0.0, 1.0)
        moved = 0.5 * (1.0 - np.cos(np.pi * swing))
        ankle_along = walking * stride_m * (moved - phase + 0.5 * STANCE_FRACTION)
        ankle_up = ankle_height + walking * SWING_LIFT * scale_h * np.sin(np.pi * swing)
        hip_joint = vector(0.0 * ones, length["hip_height"] + bob,
                           sign * 0.5 * length["hip_width"])
        # two-link inverse kinematics: the knee bends forward between hip and ankle
        reach_along = ankle_along
        reach_down = hip_joint[..., 2] - ankle_up
        distance = np.minimum(np.hypot(reach_along, reach_down), 0.999 * leg_length)
        to_ankle = np.arctan2(reach_along, reach_down)          # from straight down
        cos_bend = ((length["thigh"] ** 2 + distance ** 2 - length["shank"] ** 2)
                    / (2 * length["thigh"] * distance))
        hip_angle = to_ankle + np.arccos(np.clip(cos_bend, -1.0, 1.0))
        knee = add_limb(f"{side} thigh", hip_joint, hip_angle, length["thigh"],
                        LIMB_RADIUS["thigh"])
        ankle_point = vector(ankle_along, ankle_up, sign * 0.5 * length["hip_width"])
        shank_vector = ankle_point - knee
        shank_angle = np.arctan2(shank_vector[..., 0], -shank_vector[..., 2])
        ankle = add_limb(f"{side} shank", knee, shank_angle, length["shank"],
                         LIMB_RADIUS["shank"])
        foot_angle = np.radians(walking * _evaluate("foot", phase))   # 0 = flat
        foot_direction = vector(np.cos(foot_angle), np.sin(foot_angle))
        foot_centre = ankle + (0.5 * length["foot"] - 0.05 * scale_h) * foot_direction
        radius = LIMB_RADIUS["foot"] * scale_h
        segments[f"{side} foot"] = (foot_centre, foot_direction,
                                    (radius, radius, 0.5 * length["foot"]))

        # the arm swings opposite to the leg on the same side
        shoulder_angle = -0.6 * hip_angle
        elbow_angle = np.radians(walking * 25.0) + 0.4 * np.maximum(shoulder_angle, 0)
        shoulder = vector(0.0 * ones, length["shoulder_height"] + bob,
                          sign * 0.5 * length["shoulder_width"])
        elbow = add_limb(f"{side} upper arm", shoulder, shoulder_angle, length["upper_arm"],
                         LIMB_RADIUS["upper arm"])
        add_limb(f"{side} forearm", elbow, shoulder_angle + elbow_angle, length["forearm"],
                 LIMB_RADIUS["forearm"])

    trunk_length = length["shoulder_height"] - length["hip_height"]
    up = vector(0.0 * ones, 1.0 * ones)
    trunk_centres = {"pelvis": length["hip_height"] + 0.02 * scale_h,
                     "abdomen": length["hip_height"] + 0.30 * trunk_length,
                     "chest": length["shoulder_height"] - 0.25 * trunk_length,
                     "head": length["head_centre"]}
    for name, height in trunk_centres.items():
        axes = tuple(value * scale_h for value in TRUNK_AXES[name])
        segments[name] = (vector(0.0 * ones, height + bob), up, axes)
    return {name: segments[name] for name in SEGMENTS}


def frontal_rcs(segment_axes):
    """RCS of each segment for a person standing upright, seen from the front: the
    reference that `rcs_dbsm` describes (limbs broadside, feet end-on, trunk face-on)."""
    reference = {}
    for name, (a, b, c) in segment_axes.items():
        if name in TRUNK_AXES:
            direction = [1.0, 0.0, 0.0]                  # looking at the front (axis a)
        elif name.endswith("foot"):
            direction = [0.0, 0.0, 1.0]                  # along the foot
        else:
            direction = [1.0, 0.0, 0.0]                  # broadside to an upright limb
        reference[name] = float(ellipsoid_rcs(np.array([direction]), a, b, c)[0])
    return reference

"""Targets: motion models plus scatterer models that produce micro-Doppler.

Coordinates (3-D): radar at the origin looking along +y, x to the right, z up.
Heading: 0 deg = moving along +y (away from the radar), 90 deg = moving along +x.
Altitude is the height of the target's body centre above the radar.

Every target is a set of "scatterers": points (body, wheels, limbs, wings) and short
straight line segments (rotor blades). Each one has its own position over time; that
is what produces the micro-Doppler signature. A line segment returns a strong "flash"
only when it lies across the radar's line of sight, like a real blade.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

KINDS = ["point", "car", "pedestrian", "drone", "fixed_wing", "helicopter", "bird", "flock",
         "turbine"]
MOTIONS = ["static", "linear", "back_and_forth", "circular"]

KIND_LABELS = {
    "point": "Point reflector",
    "car": "Car (rotating wheels)",
    "pedestrian": "Pedestrian (swinging limbs)",
    "drone": "Quadcopter drone (rotor blades)",
    "fixed_wing": "Fixed-wing drone (propeller)",
    "helicopter": "Helicopter (main + tail rotor)",
    "bird": "Bird (flapping wings)",
    "flock": "Flock of birds (5)",
    "turbine": "Wind turbine (3 blades)",
}
MOTION_LABELS = {
    "static": "Static / hovering",
    "linear": "Linear (constant velocity)",
    "back_and_forth": "Back and forth (patrol)",
    "circular": "Circular (orbit)",
}
BIRDS_PER_FLOCK = 5
FLAP_GLIDE_CYCLE_S = 1.5        # one bird flap-then-glide cycle
MAX_BLADE_SEGMENT_M = 0.25      # rotor blades are split into straight segments this long
# Rotor speed wander (fraction of the nominal speed). Small drones constantly adjust
# their motors; helicopter and turbine rotors are governed tightly.
DEFAULT_ROTOR_SPEED_JITTER = {"drone": 0.03, "fixed_wing": 0.03, "helicopter": 0.005,
                              "turbine": 0.005}
ROTOR_WANDER_TONES_HZ = (0.23, 0.71)

TARGET_COLORS = [
    (255, 196, 0), (0, 200, 255), (255, 90, 160), (120, 230, 90),
    (190, 140, 255), (255, 140, 60), (80, 255, 220), (255, 255, 255),
]
UP_UNIT_VECTOR = np.array([0.0, 0.0, 1.0])


def _forward_unit_vector(heading_rad):
    """Horizontal unit vector pointing along the heading (0 = +y, 90 deg = +x)."""
    heading_rad = np.asarray(heading_rad, dtype=float)
    return np.stack([np.sin(heading_rad), np.cos(heading_rad), np.zeros_like(heading_rad)],
                    axis=-1)


def _left_unit_vector(heading_rad):
    """Horizontal unit vector 90 deg to the left of the heading."""
    heading_rad = np.asarray(heading_rad, dtype=float)
    return np.stack([-np.cos(heading_rad), np.sin(heading_rad), np.zeros_like(heading_rad)],
                    axis=-1)


def _rotor_angle(t, rev_per_s, rotor_index, jitter):
    """Rotor angle [rad] for a speed that wanders around rev_per_s.

    Each rotor gets a fixed speed offset (up to 2/3 of the jitter) plus two slow tones.
    The angle is the exact integral of that speed, so it is continuous in time.
    """
    if jitter <= 0.0:
        return 2 * np.pi * rev_per_s * t
    rng = np.random.default_rng(1000 + rotor_index)
    offset = rng.uniform(-1.0, 1.0) * (2.0 / 3.0) * jitter
    phases = rng.uniform(0.0, 2 * np.pi, len(ROTOR_WANDER_TONES_HZ))
    wander = np.zeros_like(t)
    for tone_hz, phase in zip(ROTOR_WANDER_TONES_HZ, phases):
        amplitude = 0.5 * jitter
        wander += amplitude / (2 * np.pi * tone_hz) * (np.sin(2 * np.pi * tone_hz * t + phase)
                                                       - np.sin(phase))
    return 2 * np.pi * rev_per_s * (1.0 + offset) * (t + wander)


@dataclass
class ScattererModel:
    """Scatterers of a target over time.

    positions_m:    (S, T, 3) point positions, or segment centres
    rcs_m2:         (S,) RCS of each scatterer (for a segment: when it flashes)
    half_vectors_m: (S, T, 3) half of each segment (centre to one end); zero for points
    groups:         (S,) rigid part that fluctuates together (-1 = no RCS fluctuation)
    """
    positions_m: np.ndarray
    rcs_m2: np.ndarray
    half_vectors_m: np.ndarray
    groups: np.ndarray


@dataclass
class Target:
    name: str = "Target"
    kind: str = "point"
    motion: str = "linear"
    start_x_m: float = 0.0          # where the motion starts
    start_y_m: float = 50.0
    altitude_m: float = 0.0         # height of the body centre (hub height for a turbine)
    speed_mps: float = 5.0
    heading_deg: float = 180.0      # 0 = away from radar (+y), 90 = +x
    rcs_dbsm: float = 10.0          # radar cross section (per bird for a flock)
    patrol_length_m: float = 30.0   # back_and_forth: distance before turning around
    turn_radius_m: float = 15.0     # circular: orbit radius
    rotation_rate_hz: float = 40.0  # rotor / propeller turns per second, or wing flaps per second
    blade_length_m: float = 0.12    # rotor blade length, or wing half-span
    flapping_fraction: float = 1.0  # birds: share of each cycle spent flapping (rest = gliding)
    rotor_speed_jitter: float = -1.0  # rotor speed wander (fraction); -1 = default for the kind
    color: tuple = field(default=(255, 196, 0))
    motion_start_time_s: float = 0.0  # simulation time at which the motion starts from the start point

    # ------------------------------------------------------------------ motion
    def body_state(self, times_s):
        """Body-centre position (T,3) [m], heading (T,) [rad] and speed (T,) [m/s]."""
        elapsed_s = np.atleast_1d(np.asarray(times_s, dtype=float)) - self.motion_start_time_s
        start = np.array([self.start_x_m, self.start_y_m, self.altitude_m], dtype=float)
        heading0 = np.radians(self.heading_deg)
        speed = max(float(self.speed_mps), 0.0)
        ones = np.ones_like(elapsed_s)

        if self.motion == "static" or speed == 0.0:
            return np.tile(start, (elapsed_s.size, 1)), heading0 * ones, 0.0 * ones

        if self.motion == "linear":
            position = start + np.outer(speed * elapsed_s, _forward_unit_vector(heading0))
            return position, heading0 * ones, speed * ones

        if self.motion == "back_and_forth":
            length = max(self.patrol_length_m, 0.1)
            leg = np.mod(speed * elapsed_s / length, 2.0)          # 0..1 outbound, 1..2 return
            distance = length * np.where(leg < 1.0, leg, 2.0 - leg)
            heading = np.where(leg < 1.0, heading0, heading0 + np.pi)
            position = start + np.outer(distance, _forward_unit_vector(heading0))
            return position, heading, speed * ones

        if self.motion == "circular":
            radius = max(self.turn_radius_m, 0.1)
            centre = start + radius * _left_unit_vector(heading0)    # turning left (CCW)
            angle0 = np.arctan2(start[1] - centre[1], start[0] - centre[0])
            angle = angle0 + (speed / radius) * elapsed_s
            position = centre + radius * np.stack(
                [np.cos(angle), np.sin(angle), np.zeros_like(angle)], axis=-1)
            heading = np.arctan2(-np.sin(angle), np.cos(angle))     # direction of travel
            return position, heading, speed * ones

        raise ValueError(f"unknown motion {self.motion!r}")

    # -------------------------------------------------------------- scatterers
    def resolved_rotor_speed_jitter(self) -> float:
        if self.rotor_speed_jitter >= 0.0:
            return float(self.rotor_speed_jitter)
        return DEFAULT_ROTOR_SPEED_JITTER.get(self.kind, 0.0)

    def scatterer_model(self, times_s) -> ScattererModel:
        """All scatterers of this target: points plus rotor-blade line segments."""
        body_centre, heading, speed = self.body_state(times_s)
        t = np.atleast_1d(np.asarray(times_s, dtype=float)) - self.motion_start_time_s
        forward = _forward_unit_vector(heading)     # (T,3) along-track direction
        left = _left_unit_vector(heading)           # (T,3) cross-track direction
        total_rcs_m2 = 10 ** (self.rcs_dbsm / 10.0)
        rate_hz = self.rotation_rate_hz
        blade_m = max(self.blade_length_m, 0.01)
        jitter = self.resolved_rotor_speed_jitter()

        body_offsets, body_rcs_share, body_groups = [], [], []     # offsets in the body frame
        segment_centres, segment_halves, segment_rcs_share = [], [], []   # world frame

        def add_point(along_m, across_m, up_m, rcs_share, group=0):
            """Scatterer at a body-frame offset (forward, left, up) from the centre."""
            body_offsets.append(np.broadcast_arrays(along_m, across_m, up_m, t)[:3])
            body_rcs_share.append(rcs_share)
            body_groups.append(group)

        def rotor(hub_along, hub_across, hub_up, length_m, rev_per_s, num_blades, rcs_share,
                  rotor_index, plane, start_angle=0.0, spin=1.0, root_fraction=0.1):
            """Rotor blades as straight segments from the blade root to the tip.

            plane="horizontal":    spins flat (quadcopter, helicopter main rotor)
            plane="faces_forward": disk faces the direction of travel (propeller, turbine)
            plane="side_on":       disk contains the forward axis (helicopter tail rotor)
            """
            hub = hub_along * forward + hub_across * left + hub_up * UP_UNIT_VECTOR
            num_segments = max(2, int(np.ceil(length_m / MAX_BLADE_SEGMENT_M)))
            edges = np.linspace(root_fraction * length_m, length_m, num_segments + 1)
            centres = 0.5 * (edges[1:] + edges[:-1])
            half_length = 0.5 * (edges[1] - edges[0])
            share_per_segment = rcs_share / (num_blades * num_segments)
            spin_angle = spin * _rotor_angle(t, rev_per_s, rotor_index, jitter) + start_angle
            for blade in range(num_blades):
                angle = spin_angle + blade * 2 * np.pi / num_blades
                cos_a, sin_a = np.cos(angle)[:, None], np.sin(angle)[:, None]
                if plane == "horizontal":
                    direction = np.stack([np.cos(angle), np.sin(angle), np.zeros_like(angle)],
                                         axis=-1)
                elif plane == "faces_forward":
                    direction = cos_a * left + sin_a * UP_UNIT_VECTOR
                else:
                    direction = cos_a * forward + sin_a * UP_UNIT_VECTOR
                for centre in centres:
                    segment_centres.append(hub + centre * direction)
                    segment_halves.append(half_length * direction)
                    segment_rcs_share.append(share_per_segment)

        def bird(along0, across0, up0, flaps_per_s, phase_rad, rcs_share, group):
            """Body + two flapping wings, with optional flap-and-glide cycles."""
            flapping_fraction = float(np.clip(self.flapping_fraction, 0.0, 1.0))
            if flapping_fraction >= 0.999:
                flapping = np.ones_like(t)          # 1 = flapping, 0 = gliding
            else:
                cycle_position = np.mod(t / FLAP_GLIDE_CYCLE_S + phase_rad / (2 * np.pi), 1.0)
                ramp = 0.06                          # smooth start/stop of flapping
                flapping = (np.clip(cycle_position / ramp, 0, 1)
                            * np.clip((flapping_fraction - cycle_position) / ramp, 0, 1))
            flap_phase = 2 * np.pi * flaps_per_s * t + phase_rad
            # wing angle above horizontal: ~10 deg when gliding, +/-45 deg swing when flapping
            wing_angle = np.radians(10.0) + np.radians(45.0) * flapping * np.sin(flap_phase)
            add_point(along0, across0, up0 - 0.03 * flapping * np.sin(flap_phase),
                      0.75 * rcs_share, group)       # body bobs slightly
            share_per_point = 0.25 * rcs_share / 6
            for side in (-1.0, 1.0):
                for fraction in (0.35, 0.7, 1.0):
                    radius = fraction * blade_m
                    add_point(along0 + 0.25 * radius * flapping * np.cos(flap_phase),  # sweep
                              across0 + side * radius * np.cos(wing_angle),
                              up0 + radius * np.sin(wing_angle), share_per_point, group)

        kind = self.kind
        if kind == "point":
            add_point(0.0, 0.0, 0.0, 1.0)

        elif kind == "car":
            add_point(2.0, 0.0, 0.5, 0.35)       # front bumper
            add_point(0.0, 0.0, 1.0, 0.30)       # body / cabin
            add_point(-2.0, 0.0, 0.6, 0.33)      # rear
            wheel_radius = 0.32
            wheel_angle = speed * t / wheel_radius
            for i, (along, across) in enumerate([(1.3, 0.8), (1.3, -0.8), (-1.3, 0.8),
                                                 (-1.3, -0.8)]):
                # a point on the rim: its forward speed varies between 0 and 2v
                add_point(along + wheel_radius * np.sin(wheel_angle + i * 1.3), across,
                          wheel_radius + wheel_radius * np.cos(wheel_angle + i * 1.3), 0.0025)

        elif kind == "pedestrian":
            walking = speed > 0.05
            stride_freq_hz = np.where(walking, np.clip(speed / 1.4, 0.4, 2.5), 0.0)
            stride_phase = 2 * np.pi * stride_freq_hz * t
            add_point(0.03 * np.sin(2 * stride_phase), 0.0, 1.2, 0.50)              # torso
            add_point(0.02 * np.sin(2 * stride_phase), 0.0, 1.65, 0.12)             # head
            add_point(0.25 * np.sin(stride_phase + np.pi), -0.20, 1.0, 0.06)       # left arm
            add_point(0.25 * np.sin(stride_phase), 0.20, 1.0, 0.06)                # right arm
            add_point(0.18 * np.sin(stride_phase), -0.10, 0.5, 0.05)               # left knee
            add_point(0.18 * np.sin(stride_phase + np.pi), 0.10, 0.5, 0.05)        # right knee
            add_point(0.42 * np.sin(stride_phase), -0.10, 0.1, 0.08)               # left foot
            add_point(0.42 * np.sin(stride_phase + np.pi), 0.10, 0.1, 0.08)        # right foot

        elif kind == "drone":
            add_point(0.0, 0.0, 0.0, 0.70)
            arm_m = 0.25
            for i, (along, across) in enumerate([(arm_m, arm_m), (arm_m, -arm_m),
                                                 (-arm_m, -arm_m), (-arm_m, arm_m)]):
                rotor(along, across, 0.05, blade_m, rate_hz, 2, 0.30 / 4, rotor_index=i,
                      plane="horizontal", start_angle=i * 0.7,
                      spin=1.0 if i % 2 == 0 else -1.0)

        elif kind == "fixed_wing":
            add_point(0.6, 0.0, 0.0, 0.35)       # nose / payload
            add_point(-0.6, 0.0, 0.1, 0.25)      # tail
            add_point(0.0, 1.2, 0.0, 0.12)       # wing tips
            add_point(0.0, -1.2, 0.0, 0.12)
            # pusher propeller at the back, turning in the vertical plane
            rotor(-0.8, 0.0, 0.0, blade_m, rate_hz, 2, 0.16, rotor_index=0,
                  plane="faces_forward")

        elif kind == "helicopter":
            add_point(1.5, 0.0, 0.0, 0.40)       # cockpit
            add_point(-1.0, 0.0, 0.2, 0.30)      # fuselage
            add_point(-5.0, 0.0, 0.5, 0.10)      # tail boom
            rotor(0.0, 0.0, 1.6, blade_m, rate_hz, 2, 0.15, rotor_index=0, plane="horizontal",
                  root_fraction=0.15)
            # the tail rotor is geared to the main rotor, so it shares its speed wander
            rotor(-5.8, 0.3, 0.8, 0.16 * blade_m, 5.0 * rate_hz, 2, 0.05, rotor_index=0,
                  plane="side_on", root_fraction=0.2)

        elif kind == "bird":
            bird(0.0, 0.0, 0.0, rate_hz, 0.0, 1.0, group=0)

        elif kind == "flock":
            formation = np.random.default_rng(11)       # fixed formation and rhythms
            for i in range(BIRDS_PER_FLOCK):
                if i == 0:
                    offset = np.zeros(3)
                else:
                    offset = formation.uniform([-5.0, -4.0, -2.0], [2.0, 4.0, 2.0])
                bird(offset[0], offset[1], offset[2], rate_hz * formation.uniform(0.85, 1.15),
                     formation.uniform(0, 2 * np.pi), 1.0, group=i)

        elif kind == "turbine":
            # altitude is the hub height; the tower stands on the ground below it
            add_point(0.0, 0.0, 0.0, 0.40)                          # nacelle
            add_point(0.0, 0.0, -0.5 * self.altitude_m, 0.30)       # tower
            rotor(0.0, 0.0, 0.0, max(blade_m, 0.1), rate_hz, 3, 0.30, rotor_index=0,
                  plane="faces_forward", root_fraction=0.05)
        else:
            raise ValueError(f"unknown kind {kind!r}")

        positions, halves, shares, groups = [], [], [], []
        if body_offsets:
            offsets = np.asarray(body_offsets, dtype=float)       # (S, 3, T): forward, left, up
            positions.append(offsets[:, 0, :, None] * forward + offsets[:, 1, :, None] * left
                             + offsets[:, 2, :, None] * UP_UNIT_VECTOR)
            halves.append(np.zeros_like(positions[-1]))
            shares += body_rcs_share
            groups += body_groups
        if segment_centres:
            positions.append(np.stack(segment_centres, axis=0))
            halves.append(np.stack(segment_halves, axis=0))
            shares += segment_rcs_share
            groups += [-1] * len(segment_centres)
        return ScattererModel(
            positions_m=body_centre[None, :, :] + np.concatenate(positions, axis=0),
            rcs_m2=total_rcs_m2 * np.asarray(shares, dtype=float),
            half_vectors_m=np.concatenate(halves, axis=0),
            groups=np.asarray(groups, dtype=int))

    def scatterers(self, times_s):
        """Scatterer centres (S, T, 3) [m] and the RCS of each scatterer (S,) [m^2]."""
        model = self.scatterer_model(times_s)
        return model.positions_m, model.rcs_m2

    def total_rcs_m2(self) -> float:
        return float(self.scatterers(np.array([self.motion_start_time_s]))[1].sum())

    def copy(self, **changes) -> "Target":
        return replace(self, **changes)


def make_preset(kind: str, index: int = 0) -> Target:
    color = TARGET_COLORS[index % len(TARGET_COLORS)]
    number = index + 1
    if kind == "car":
        return Target(name=f"Car {number}", kind="car", motion="back_and_forth", start_x_m=4.0,
                      start_y_m=150.0, speed_mps=12.0, heading_deg=180.0, rcs_dbsm=12.0,
                      patrol_length_m=130.0, color=color)
    if kind == "pedestrian":
        return Target(name=f"Pedestrian {number}", kind="pedestrian", motion="back_and_forth",
                      start_x_m=-8.0, start_y_m=25.0, speed_mps=1.4, heading_deg=30.0,
                      rcs_dbsm=-1.0, patrol_length_m=14.0, color=color)
    if kind == "drone":
        # quadcopter rotors hover at ~5000-9000 RPM (80-150 rev/s); 9-10" props = 0.12 m blades
        return Target(name=f"Quadcopter {number}", kind="drone", motion="circular",
                      start_x_m=10.0, start_y_m=40.0, altitude_m=15.0, speed_mps=3.0,
                      heading_deg=0.0, rcs_dbsm=-8.0, turn_radius_m=8.0, rotation_rate_hz=100.0,
                      blade_length_m=0.12, color=color)
    if kind == "fixed_wing":
        return Target(name=f"Fixed-wing {number}", kind="fixed_wing", motion="circular",
                      start_x_m=-10.0, start_y_m=95.0, altitude_m=40.0, speed_mps=18.0,
                      heading_deg=90.0, rcs_dbsm=-5.0, turn_radius_m=30.0,
                      rotation_rate_hz=120.0, blade_length_m=0.12, color=color)
    if kind == "helicopter":
        return Target(name=f"Helicopter {number}", kind="helicopter", motion="back_and_forth",
                      start_x_m=-50.0, start_y_m=120.0, altitude_m=60.0, speed_mps=15.0,
                      heading_deg=100.0, rcs_dbsm=15.0, patrol_length_m=90.0,
                      rotation_rate_hz=6.5, blade_length_m=5.5, color=color)
    if kind == "bird":
        return Target(name=f"Bird {number}", kind="bird", motion="back_and_forth",
                      start_x_m=-15.0, start_y_m=70.0, altitude_m=12.0, speed_mps=10.0,
                      heading_deg=200.0, rcs_dbsm=-20.0, patrol_length_m=50.0,
                      rotation_rate_hz=5.0, blade_length_m=0.35, flapping_fraction=0.7,
                      color=color)
    if kind == "flock":
        return Target(name=f"Flock {number}", kind="flock", motion="back_and_forth",
                      start_x_m=25.0, start_y_m=90.0, altitude_m=25.0, speed_mps=9.0,
                      heading_deg=240.0, rcs_dbsm=-22.0, patrol_length_m=60.0,
                      rotation_rate_hz=6.0, blade_length_m=0.25, flapping_fraction=0.85,
                      color=color)
    if kind == "turbine":
        return Target(name=f"Turbine {number}", kind="turbine", motion="static", start_x_m=-45.0,
                      start_y_m=110.0, altitude_m=20.0, speed_mps=0.0, heading_deg=90.0,
                      rcs_dbsm=20.0, rotation_rate_hz=0.5, blade_length_m=12.0, color=color)
    return Target(name=f"Point {number}", kind="point", motion="static", start_x_m=20.0,
                  start_y_m=70.0, speed_mps=0.0, heading_deg=180.0, rcs_dbsm=10.0, color=color)


SCENARIOS = {
    "Street: car, pedestrian, drone, turbine": ["car", "pedestrian", "drone", "turbine"],
    "Airspace: drones vs birds": ["drone", "fixed_wing", "bird", "flock", "helicopter"],
    "Bird vs quadcopter (side by side)": ["bird", "drone"],
}


def make_scenario(name: str) -> list[Target]:
    targets = [make_preset(kind, i) for i, kind in enumerate(SCENARIOS[name])]
    if name.startswith("Bird vs quadcopter"):
        # same place, same speed, so only the micro-Doppler tells them apart
        for target, x_m in zip(targets, (-6.0, 6.0)):
            target.motion, target.start_x_m, target.start_y_m = "back_and_forth", x_m, 60.0
            target.altitude_m, target.speed_mps = 15.0, 6.0
            target.heading_deg, target.patrol_length_m = 180.0, 30.0
    return targets


def default_scenario() -> list[Target]:
    return make_scenario(next(iter(SCENARIOS)))

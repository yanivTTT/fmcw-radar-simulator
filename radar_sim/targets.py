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

import zlib
from dataclasses import dataclass, field, replace

import numpy as np

from . import human

KINDS = ["point", "car", "truck", "cyclist", "pedestrian", "drone", "fixed_wing", "helicopter",
         "bird", "flock", "turbine"]
MOTIONS = ["static", "linear", "back_and_forth", "circular", "recorded"]

KIND_LABELS = {
    "point": "Point reflector",
    "car": "Car (rotating wheels)",
    "truck": "Truck / bus (12 m)",
    "cyclist": "Cyclist (wheels + pedalling)",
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
    "recorded": "Recorded path (replays a measured track)",
}
BIRDS_PER_FLOCK = 5
FLAP_GLIDE_CYCLE_S = 1.5        # one bird flap-then-glide cycle
MAX_BLADE_SEGMENT_M = 0.25      # rotor blades are split into straight segments this long
# Rotor speed wander (fraction of the nominal speed). Small drones constantly adjust
# their motors; helicopter and turbine rotors are governed tightly.
DEFAULT_ROTOR_SPEED_JITTER = {"drone": 0.03, "fixed_wing": 0.03, "helicopter": 0.005,
                              "turbine": 0.005}
ROTOR_WANDER_TONES_HZ = (0.23, 0.71)

# RCS fluctuation. Real echoes change strength as the viewing angle changes, because the
# returns of the many parts of a body add up with different phases. The pattern
# decorrelates every lambda / (2 D) radians of aspect change (D = target size).
# Swerling 0: steady (corner reflector); 1: many similar parts (aircraft, drone, bird,
# person); 3: one dominant part plus many small ones (car, wind turbine).
RCS_MODELS = ["auto", "swerling0", "swerling1", "swerling3"]
RCS_MODEL_LABELS = {"auto": "Typical for the type", "swerling0": "Steady (Swerling 0)",
                    "swerling1": "Many parts (Swerling 1)",
                    "swerling3": "One big part + many small (Swerling 3)"}
DEFAULT_RCS_MODEL = {"point": "swerling0", "car": "swerling3", "truck": "swerling3",
                     "turbine": "swerling3"}
TARGET_SIZE_M = {"point": 0.1, "car": 4.5, "truck": 12.0, "cyclist": 1.8, "pedestrian": 0.35, "drone": 0.4, "fixed_wing": 2.0,
                 "helicopter": 10.0, "bird": 0.3, "flock": 0.3, "turbine": 3.0}
# small attitude wobble of the platform (wind, gait, suspension), degrees
ASPECT_WOBBLE_DEG = {"drone": 2.0, "bird": 4.0, "flock": 4.0, "pedestrian": 2.0,
                     "fixed_wing": 1.5, "helicopter": 1.0, "car": 0.2, "truck": 0.2,
                     "cyclist": 1.0}
WOBBLE_TONES_HZ = (0.4, 1.1)
GROUND_VEHICLES = ("car", "truck")
# How hard each kind can brake / accelerate when it turns around on a patrol, m/s^2.
# Real targets cannot reverse instantly (the real recordings show ~1 s turnarounds).
GAIT_SMOOTHING_S = 0.4         # recorded tracks: speed smoothing for the step rhythm
TURN_DURATION_S = 1.0          # a walking person turns around in about a second
TURN_ACCELERATION_MPS2 = {"pedestrian": 1.0, "cyclist": 1.5, "car": 2.5, "truck": 1.5,
                          "drone": 2.0, "fixed_wing": 3.0, "helicopter": 1.5, "bird": 3.0,
                          "flock": 3.0, "point": 2.0, "turbine": 2.0}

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


def _rotor_angle(t, rev_per_s, rotor_index, jitter, seed=0):
    """Rotor angle [rad] for a speed that wanders around rev_per_s.

    Each rotor gets a fixed speed offset (up to 2/3 of the jitter) plus two slow tones.
    The angle is the exact integral of that speed, so it is continuous in time. `seed`
    makes every target's rotors different.
    """
    if jitter <= 0.0:
        return 2 * np.pi * rev_per_s * t
    rng = np.random.default_rng([seed, 1000 + rotor_index])
    offset = rng.uniform(-1.0, 1.0) * (2.0 / 3.0) * jitter
    phases = rng.uniform(0.0, 2 * np.pi, len(ROTOR_WANDER_TONES_HZ))
    wander = np.zeros_like(t)
    for tone_hz, phase in zip(ROTOR_WANDER_TONES_HZ, phases):
        amplitude = 0.5 * jitter
        wander += amplitude / (2 * np.pi * tone_hz) * (np.sin(2 * np.pi * tone_hz * t + phase)
                                                       - np.sin(phase))
    return 2 * np.pi * rev_per_s * (1.0 + offset) * (t + wander)


_HASH_MULTIPLIERS = (np.uint64(0x9E3779B97F4A7C15), np.uint64(0xC2B2AE3D27D4EB4F),
                     np.uint64(0x165667B19E3779F9))


def _splitmix64(values):
    values = values + np.uint64(0x9E3779B97F4A7C15)
    values = (values ^ (values >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    values = (values ^ (values >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return values ^ (values >> np.uint64(31))


def _knot_value(seed, i, j):
    """A fixed complex Gaussian CN(0, 1) for every integer grid point (i, j)."""
    with np.errstate(over="ignore"):
        key = (np.uint64(seed) * _HASH_MULTIPLIERS[0]
               ^ np.asarray(i).astype(np.int64).astype(np.uint64) * _HASH_MULTIPLIERS[1]
               ^ np.asarray(j).astype(np.int64).astype(np.uint64) * _HASH_MULTIPLIERS[2])
        first = _splitmix64(key)
        second = _splitmix64(first)
    to_unit = 1.0 / 2.0 ** 64
    u1 = (first.astype(np.float64) + 0.5) * to_unit
    u2 = second.astype(np.float64) * to_unit
    return np.sqrt(-np.log(u1)) * np.exp(2j * np.pi * u2)        # |.|^2 ~ Exp(1)


def _smooth_random_field(seed, azimuth_rad, elevation_rad, cell_rad):
    """CN(0, 1) field over aspect angles, decorrelating every cell_rad, wrapped in azimuth."""
    num_azimuth_cells = max(1, int(round(2 * np.pi / cell_rad)))
    azimuth_cells = np.mod(azimuth_rad, 2 * np.pi) / (2 * np.pi) * num_azimuth_cells
    elevation_cells = elevation_rad / cell_rad
    i0, j0 = np.floor(azimuth_cells), np.floor(elevation_cells)
    u, v = azimuth_cells - i0, elevation_cells - j0
    # weights with w0^2 + w1^2 = 1 per axis keep the field CN(0, 1) everywhere
    weights_i = (np.cos(0.5 * np.pi * u), np.sin(0.5 * np.pi * u))
    weights_j = (np.cos(0.5 * np.pi * v), np.sin(0.5 * np.pi * v))
    field = np.zeros(np.shape(azimuth_rad), dtype=complex)
    for di in (0, 1):
        for dj in (0, 1):
            field += (weights_i[di] * weights_j[dj]
                      * _knot_value(seed, np.mod(i0 + di, num_azimuth_cells), j0 + dj))
    return field


def aspect_fluctuation(azimuth_rad, elevation_rad, wavelength_m, size_m, model, seed):
    """Complex RCS factor (mean power 1) for a target seen from these aspect angles.

    azimuth/elevation: direction of the radar in the target's own frame.
    """
    if model == "swerling0":
        return np.ones(np.shape(azimuth_rad), dtype=complex)
    cell_rad = wavelength_m / (2.0 * max(size_m, 1e-3))
    first = _smooth_random_field(seed, azimuth_rad, elevation_rad, cell_rad)
    if model == "swerling1":
        return first
    if model == "swerling3":       # power ~ chi-square with 4 degrees of freedom
        second = _smooth_random_field(seed + 7919, azimuth_rad, elevation_rad, cell_rad)
        power = 0.5 * (np.abs(first) ** 2 + np.abs(second) ** 2)
        return np.sqrt(power) * np.exp(1j * np.angle(first))
    raise ValueError(f"unknown RCS model {model!r}")


@dataclass
class ScattererModel:
    """Scatterers of a target over time.

    positions_m:    (S, T, 3) point positions, or segment centres
    rcs_m2:         (S,) RCS of each scatterer. Segments of one blade add up coherently to
                    the blade's peak-flash RCS when it lies across the beam.
    half_vectors_m: (S, T, 3) half of each segment (centre to one end); zero for points
    groups:         (S,) rigid part that fluctuates together (-1 = no RCS fluctuation)
    rcs_scale:      (S, T) echo-strength factor that changes with the viewing angle
                    (ellipsoid body segments), or None for constant
    """
    positions_m: np.ndarray
    rcs_m2: np.ndarray
    half_vectors_m: np.ndarray
    groups: np.ndarray
    rcs_scale: np.ndarray = None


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
    rcs_model: str = "auto"         # RCS fluctuation: one of RCS_MODELS
    rotor_count: int = 4            # drones: number of rotors (4 quad, 6 hexa, 8 octo)
    limb_rcs_scale: float = 1.0     # people: echo strength of arms / legs relative to default
    body_model: str = "full"        # people: "full" (14 ellipsoid segments) or "points" (8)
    height_m: float = 1.78          # people: body height
    # motion "recorded": distance from the radar (m) at each time (s), e.g. measured from a
    # real recording; the target moves along the line from the radar through its start point
    track_times_s: tuple = ()
    track_ranges_m: tuple = ()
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

        if self.motion == "recorded" and len(self.track_times_s) > 1:
            return self._recorded_state(elapsed_s)

        if self.motion in ("static", "recorded") or speed == 0.0:   # recorded, no track: still
            return np.tile(start, (elapsed_s.size, 1)), heading0 * ones, 0.0 * ones

        if self.motion == "linear":
            position = start + np.outer(speed * elapsed_s, _forward_unit_vector(heading0))
            return position, heading0 * ones, speed * ones

        if self.motion == "back_and_forth":
            distance, heading, speed_now = self._patrol(elapsed_s, speed, heading0)
            position = start + np.outer(distance, _forward_unit_vector(heading0))
            return position, heading, speed_now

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

    def _patrol_profile(self, speed):
        """Patrol timing: (peak speed, time to reach it, duration of one leg)."""
        length = max(self.patrol_length_m, 0.1)
        acceleration = TURN_ACCELERATION_MPS2.get(self.kind, 2.0)
        peak = min(speed, np.sqrt(acceleration * length))     # short patrols never reach full speed
        ramp_s = peak / acceleration
        return peak, ramp_s, length / peak + ramp_s

    def _patrol(self, elapsed_s, speed, heading0):
        """Back-and-forth along a line with smooth stops: speed ramps down to zero at each
        end, the body turns around while slow, then ramps up again."""
        length = max(self.patrol_length_m, 0.1)
        acceleration = TURN_ACCELERATION_MPS2.get(self.kind, 2.0)
        peak, ramp_s, leg_s = self._patrol_profile(speed)
        cycle = np.mod(elapsed_s, 2 * leg_s)
        in_leg = np.mod(cycle, leg_s)
        outbound = cycle < leg_s
        covered = np.where(
            in_leg < ramp_s, 0.5 * acceleration * in_leg ** 2,
            np.where(in_leg < leg_s - ramp_s, 0.5 * peak * ramp_s + peak * (in_leg - ramp_s),
                     length - 0.5 * acceleration * (leg_s - in_leg) ** 2))
        speed_now = np.where(in_leg < ramp_s, acceleration * in_leg,
                             np.where(in_leg < leg_s - ramp_s, peak,
                                      acceleration * (leg_s - in_leg)))
        distance = np.where(outbound, covered, length - covered)

        # the body turns by pi while it is slow (2 ramp times around each end)
        def turn(centre_s):
            return np.clip((cycle - (centre_s - ramp_s)) / (2 * ramp_s), 0.0, 1.0)
        turned = turn(leg_s) + turn(2 * leg_s) + turn(0.0) - 1.0      # -0.5 .. 1.5 turns
        return distance, heading0 + np.pi * turned, speed_now

    def _track(self):
        """Recorded track as arrays: times, ranges, radial speed, cumulative path length."""
        times = np.asarray(self.track_times_s, dtype=float)
        ranges = np.asarray(self.track_ranges_m, dtype=float)
        velocity = np.gradient(ranges, times)
        # path length for the gait: from the speed smoothed over GAIT_SMOOTHING_S, so small
        # measurement jitter in a recorded track does not add fake steps
        step_s = max(float(np.median(np.diff(times))), 1e-3)
        smooth = max(int(round(GAIT_SMOOTHING_S / step_s)), 1)
        steady = np.convolve(np.pad(velocity, smooth, mode="edge"), np.ones(smooth) / smooth,
                             mode="same")[smooth:-smooth]
        walked = np.concatenate([[0.0], np.cumsum(0.5 * (np.abs(steady[1:])
                                                         + np.abs(steady[:-1]))
                                                  * np.diff(times))])
        # facing: away (0) or toward (pi) the radar, blended over TURN_DURATION_S so a person
        # turns around in about a second, always the same way round (continuous angle)
        facing = np.where(velocity >= 0.0, 0.0, np.pi)
        step_s = max(float(np.median(np.diff(times))), 1e-3)
        width = max(int(round(TURN_DURATION_S / step_s)), 1)
        padded = np.pad(facing, width, mode="edge")
        turned = np.convolve(padded, np.ones(width) / width, mode="same")[width:-width]
        return times, ranges, velocity, walked, turned

    def _recorded_state(self, elapsed_s):
        """Replay a measured track along the line from the radar through the start point.

        The body faces the way it moves; around a stop it turns smoothly (its heading
        blends between away and toward over ~0.15 m/s of speed).
        """
        times, ranges, velocity, _, turned = self._track()
        direction = np.array([self.start_x_m, self.start_y_m, 0.0])
        direction /= max(np.linalg.norm(direction), 1e-9)
        range_now = np.interp(elapsed_s, times, ranges)
        velocity_now = np.interp(elapsed_s, times, velocity)
        position = range_now[:, None] * direction + np.array([0.0, 0.0, self.altitude_m])
        away = np.arctan2(direction[0], direction[1])
        heading = away + np.interp(elapsed_s, times, turned)
        return position, heading, np.abs(velocity_now)

    def distance_travelled(self, times_s):
        """Path length covered since the motion started (m): drives the gait and wheels."""
        elapsed_s = np.atleast_1d(np.asarray(times_s, dtype=float)) - self.motion_start_time_s
        if self.motion == "recorded" and len(self.track_times_s) > 1:
            times, _, _, walked, _ = self._track()
            return np.interp(elapsed_s, times, walked)
        speed = max(float(self.speed_mps), 0.0)
        if self.motion in ("static", "recorded") or speed == 0.0:
            return np.zeros_like(elapsed_s)
        if self.motion != "back_and_forth":
            return speed * elapsed_s
        length = max(self.patrol_length_m, 0.1)
        _, _, leg_s = self._patrol_profile(speed)
        legs = np.floor(elapsed_s / leg_s)
        distance, _, _ = self._patrol(elapsed_s, speed, 0.0)
        within = np.where(np.mod(legs, 2) == 0, distance, length - distance)
        return legs * length + within

    # -------------------------------------------------------------- scatterers
    def resolved_rotor_speed_jitter(self) -> float:
        if self.rotor_speed_jitter >= 0.0:
            return float(self.rotor_speed_jitter)
        return DEFAULT_ROTOR_SPEED_JITTER.get(self.kind, 0.0)

    def scatterer_model(self, times_s, radar_height_m: float = 0.0) -> ScattererModel:
        """All scatterers of this target: points plus rotor-blade line segments."""
        body_centre, heading, speed = self.body_state(times_s)
        t = np.atleast_1d(np.asarray(times_s, dtype=float)) - self.motion_start_time_s
        forward = _forward_unit_vector(heading)     # (T,3) along-track direction
        left = _left_unit_vector(heading)           # (T,3) cross-track direction
        total_rcs_m2 = 10 ** (self.rcs_dbsm / 10.0)
        rate_hz = self.rotation_rate_hz
        blade_m = max(self.blade_length_m, 0.01)
        jitter = self.resolved_rotor_speed_jitter()
        rotor_seed = zlib.crc32(self.name.encode("utf-8"))

        body_offsets, body_rcs_share, body_groups = [], [], []     # offsets in the body frame
        ellipsoids = []          # (scatterer index, bone direction (T,3) body frame, axes, trunk)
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
            # rcs_share = peak-flash RCS of the whole rotor. Each segment's amplitude is its
            # fraction of the blade, so the segments add up to the blade's line integral
            # whatever the number of segments.
            share_per_segment = rcs_share / num_blades / num_segments ** 2
            spin_angle = (spin * _rotor_angle(t, rev_per_s, rotor_index, jitter, rotor_seed)
                          + start_angle)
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

        def rim_points(along, across, wheel_radius, rcs_share, phase=0.0):
            """A point on a rolling wheel's rim: its forward speed goes from 0 to 2v."""
            wheel_angle = speed * t / wheel_radius + phase
            add_point(along + wheel_radius * np.sin(wheel_angle), across,
                      wheel_radius + wheel_radius * np.cos(wheel_angle), rcs_share)

        kind = self.kind
        if kind == "point":
            add_point(0.0, 0.0, 0.0, 1.0)

        elif kind == "car":
            add_point(2.0, 0.0, 0.5, 0.35)       # front bumper
            add_point(0.0, 0.0, 1.0, 0.30)       # body / cabin
            add_point(-2.0, 0.0, 0.6, 0.33)      # rear
            for i, (along, across) in enumerate([(1.3, 0.8), (1.3, -0.8), (-1.3, 0.8),
                                                 (-1.3, -0.8)]):
                rim_points(along, across, 0.32, 0.0025, phase=i * 1.3)

        elif kind == "truck":
            add_point(5.8, 0.0, 1.2, 0.25)       # front / grille
            add_point(5.0, 0.0, 2.6, 0.12)       # cab
            add_point(3.5, 0.0, 3.2, 0.12)       # trailer front corner
            add_point(-6.0, 0.0, 2.0, 0.30)      # rear doors
            add_point(0.0, 0.0, 0.9, 0.15)       # chassis / side underrun
            for along in (4.5, -3.5, -4.8):
                for across in (1.1, -1.1):
                    rim_points(along, across, 0.5, 0.01, phase=along + across)

        elif kind == "cyclist":
            add_point(0.0, 0.0, 1.35, 0.35)      # rider's torso
            add_point(0.15, 0.0, 1.70, 0.08)     # head
            add_point(0.0, 0.0, 0.65, 0.25)      # frame
            for along in (0.55, -0.55):
                for phase in (0.0, np.pi):
                    rim_points(along, 0.0, 0.34, 0.025, phase=phase + along)
            cadence_hz = np.clip(speed / 4.0, 0.0, 2.0)          # ~75 rpm at 5 m/s
            crank = 2 * np.pi * cadence_hz * t
            for side, phase in ((0.12, 0.0), (-0.12, np.pi)):
                add_point(0.17 * np.cos(crank + phase), side,
                          0.30 + 0.17 * np.sin(crank + phase), 0.05)                # foot
                add_point(0.25 + 0.05 * np.cos(crank + phase), side,
                          0.75 + 0.10 * np.sin(crank + phase), 0.04)                # knee

        elif kind == "pedestrian" and self.body_model != "points":
            # 14 ellipsoid segments moved by normal-gait joint angles (see human.py)
            nominal = max(float(self.speed_mps), 0.0)
            stride_length_m = (1.4 * np.sqrt(max(min(nominal, 2.0), 0.1) / 1.4)
                               + 0.5 * max(nominal - 2.0, 0.0))
            cycles = self.distance_travelled(times_s) / stride_length_m
            walking = np.clip(speed / 0.3, 0.0, 1.0)        # stands upright when still
            segments = human.body_segments(cycles, walking, self.height_m, stride_length_m)
            reference = human.frontal_rcs({name: axes for name, (_, _, axes)
                                           in segments.items()})
            total = sum(reference.values())
            limbs = max(float(self.limb_rcs_scale), 0.0)
            surge_m = 0.0 if self.motion == "recorded" else 0.1 * stride_length_m / (4 * np.pi)
            surge = surge_m * walking * np.sin(4 * np.pi * cycles)   # body surges each step
            for name in human.SEGMENTS:
                centre, direction, axes = segments[name]
                share = reference[name] / total * (limbs if name in human.LIMBS else 1.0)
                along = centre[:, 0] + (surge if name not in human.LIMBS else 0.0)
                ellipsoids.append((len(body_offsets), direction, axes, reference[name],
                                   name not in human.LIMBS))
                add_point(along, centre[:, 1], centre[:, 2], share)

        elif kind == "pedestrian":
            # Gait: a stride (two steps) is 1.4 m when walking and grows when running. Each
            # foot stands still on the ground for the stance part of the cycle (60 % walking,
            # 40 % running), then swings forward one stride with a half-sine speed profile,
            # peaking at ~4x the body speed. The gait phase follows the distance walked, so
            # it slows down and stops with the body.
            nominal = max(float(self.speed_mps), 0.0)
            # stride length ~ sqrt(speed) when walking (shorter steps when slow: 1.4 m at
            # 1.4 m/s, ~1 m at 0.7 m/s), and keeps growing when running
            stride_length_m = (1.4 * np.sqrt(max(min(nominal, 2.0), 0.1) / 1.4)
                               + 0.5 * max(nominal - 2.0, 0.0))
            stance = 0.6 if nominal <= 2.0 else 0.4
            cycles = self.distance_travelled(times_s) / stride_length_m
            swing = stride_length_m / 1.4               # limbs swing further on longer strides

            def foot_offset(phase_shift):
                """Foot position relative to the body (along, up) for one leg."""
                cycle = np.mod(cycles + phase_shift, 1.0)
                swing_part = np.clip((cycle - stance) / (1.0 - stance), 0.0, 1.0)
                moved = 0.5 * (1.0 - np.cos(np.pi * swing_part))     # 0 -> 1 during the swing
                along = stride_length_m * (moved - cycle + 0.5 * stance)     # mean offset 0
                lift = 0.08 * np.sin(np.pi * swing_part)
                return along, lift

            stride_phase = 2 * np.pi * cycles
            limbs = max(float(self.limb_rcs_scale), 0.0)
            # the body surges once per step: forward speed swings ~+-10 % (gait studies),
            # i.e. an along-track wobble of 0.1 x stride / (4 pi)
            surge_m = 0.1 * stride_length_m / (4 * np.pi)
            if self.motion == "recorded":
                surge_m = 0.0           # a recorded track already contains the real surges
            add_point(surge_m * np.sin(2 * stride_phase), 0.0, 1.2, 0.50)           # torso
            add_point(surge_m * np.sin(2 * stride_phase), 0.0, 1.65, 0.12)          # head
            add_point(0.25 * swing * np.sin(stride_phase + np.pi), -0.20, 1.0, 0.06 * limbs)  # left arm
            add_point(0.25 * swing * np.sin(stride_phase), 0.20, 1.0, 0.06 * limbs)           # right arm
            left_along, left_lift = foot_offset(0.0)
            right_along, right_lift = foot_offset(0.5)
            add_point(0.5 * left_along, -0.10, 0.5 + 0.5 * left_lift, 0.05 * limbs)          # left knee
            add_point(0.5 * right_along, 0.10, 0.5 + 0.5 * right_lift, 0.05 * limbs)        # right knee
            add_point(left_along, -0.10, 0.1 + left_lift, 0.08 * limbs)                      # left foot
            add_point(right_along, 0.10, 0.1 + right_lift, 0.08 * limbs)                     # right foot

        elif kind == "drone":
            add_point(0.0, 0.0, 0.0, 0.70)
            count = max(int(self.rotor_count), 1)
            hub_distance = np.sqrt(2.0) * max(0.25, 2.2 * blade_m)    # props must not touch
            for i in range(count):
                angle = np.pi / 4 + 2 * np.pi * i / count
                rotor(hub_distance * np.cos(angle), hub_distance * np.sin(angle), 0.05, blade_m,
                      rate_hz, 2, 0.30 / count, rotor_index=i, plane="horizontal",
                      start_angle=i * 0.7, spin=1.0 if i % 2 == 0 else -1.0)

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
        positions_m = body_centre[None, :, :] + np.concatenate(positions, axis=0)
        rcs_scale = None
        if ellipsoids:
            # echo strength of each ellipsoid seen from the radar, relative to the frontal view
            rcs_scale = np.ones(positions_m.shape[:2])
            radar = np.array([0.0, 0.0, radar_height_m])
            for index, direction, axes, reference, trunk in ellipsoids:
                line_of_sight = positions_m[index] - radar
                line_of_sight /= np.maximum(np.linalg.norm(line_of_sight, axis=-1,
                                                           keepdims=True), 1e-9)
                if trunk:                    # axes: front-back, left-right, up
                    local = np.stack([np.einsum("ti,ti->t", line_of_sight, forward),
                                      np.einsum("ti,ti->t", line_of_sight, left),
                                      line_of_sight[:, 2]], axis=-1)
                else:                        # round limb: only the angle to the bone matters
                    bone = (direction[:, :1] * forward + direction[:, 1:2] * left
                            + direction[:, 2:3] * UP_UNIT_VECTOR)
                    along_bone = np.clip(np.einsum("ti,ti->t", line_of_sight, bone), -1, 1)
                    local = np.stack([np.sqrt(1 - along_bone ** 2), np.zeros_like(along_bone),
                                      along_bone], axis=-1)
                rcs_scale[index] = human.ellipsoid_rcs(local, *axes) / reference
        return ScattererModel(
            positions_m=positions_m,
            rcs_m2=total_rcs_m2 * np.asarray(shares, dtype=float),
            half_vectors_m=np.concatenate(halves, axis=0),
            groups=np.asarray(groups, dtype=int), rcs_scale=rcs_scale)

    def scatterers(self, times_s):
        """Scatterer centres (S, T, 3) [m] and the RCS of each scatterer (S,) [m^2]."""
        model = self.scatterer_model(times_s)
        return model.positions_m, model.rcs_m2

    # ----------------------------------------------------------- fluctuation
    def resolved_rcs_model(self) -> str:
        if self.rcs_model != "auto":
            return self.rcs_model
        if self.kind == "pedestrian" and self.body_model == "full":
            return "swerling0"          # its 14 segments already interfere like a real body
        return DEFAULT_RCS_MODEL.get(self.kind, "swerling1")

    def fluctuation(self, times_s, wavelength_m, radar_height_m: float = 0.0) -> np.ndarray:
        """Complex RCS factor (groups, T) of every rigid part, mean power 1.

        It depends on the direction the radar sees the target from, so it changes as the
        target moves, turns or wobbles, and stays constant for a still target.
        """
        model = self.resolved_rcs_model()
        num_groups = BIRDS_PER_FLOCK if self.kind == "flock" else 1
        body_centre, heading, _ = self.body_state(times_s)
        if model == "swerling0":
            return np.ones((num_groups, body_centre.shape[0]), dtype=complex)
        t = np.atleast_1d(np.asarray(times_s, dtype=float)) - self.motion_start_time_s
        body_centre = body_centre - np.array([0.0, 0.0, radar_height_m])   # radar frame
        to_radar = -body_centre / np.maximum(np.linalg.norm(body_centre, axis=-1,
                                                            keepdims=True), 1e-6)
        along = np.einsum("ti,ti->t", to_radar, _forward_unit_vector(heading))
        across = np.einsum("ti,ti->t", to_radar, _left_unit_vector(heading))
        azimuth = np.arctan2(across, along)
        elevation = np.arcsin(np.clip(to_radar[:, 2], -1.0, 1.0))
        wobble_rad = np.radians(ASPECT_WOBBLE_DEG.get(self.kind, 0.0))
        if self.kind in GROUND_VEHICLES and (self.motion == "static" or self.speed_mps <= 0.0):
            wobble_rad = 0.0                     # a parked vehicle does not rock
        size_m = TARGET_SIZE_M.get(self.kind, 1.0)
        base_seed = zlib.crc32(self.name.encode("utf-8"))
        factors = []
        for group in range(num_groups):
            phase = 2.1 * group
            wobble_az = wobble_rad * np.sin(2 * np.pi * WOBBLE_TONES_HZ[0] * t + phase)
            wobble_el = wobble_rad * np.cos(2 * np.pi * WOBBLE_TONES_HZ[1] * t + 1.7 * phase)
            factors.append(aspect_fluctuation(azimuth + wobble_az, elevation + wobble_el,
                                              wavelength_m, size_m, model,
                                              seed=base_seed + 104729 * group))
        return np.stack(factors, axis=0)

    def total_rcs_m2(self) -> float:
        """Mean RCS of the target: all its parts except rotor blades.

        Blades only flash briefly; averaged over a turn they add very little, so the
        radar equation and the detection statistics use the body.
        """
        model = self.scatterer_model(np.array([self.motion_start_time_s]))
        return float(model.rcs_m2[model.groups >= 0].sum())

    def copy(self, **changes) -> "Target":
        return replace(self, **changes)


def make_preset(kind: str, index: int = 0) -> Target:
    color = TARGET_COLORS[index % len(TARGET_COLORS)]
    number = index + 1
    if kind == "car":
        return Target(name=f"Car {number}", kind="car", motion="back_and_forth", start_x_m=4.0,
                      start_y_m=150.0, speed_mps=12.0, heading_deg=180.0, rcs_dbsm=12.0,
                      patrol_length_m=130.0, color=color)
    if kind == "truck":
        return Target(name=f"Truck {number}", kind="truck", motion="back_and_forth",
                      start_x_m=-4.0, start_y_m=160.0, speed_mps=14.0, heading_deg=180.0,
                      rcs_dbsm=25.0, patrol_length_m=140.0, color=color)
    if kind == "cyclist":
        return Target(name=f"Cyclist {number}", kind="cyclist", motion="back_and_forth",
                      start_x_m=6.0, start_y_m=20.0, speed_mps=5.0, heading_deg=10.0,
                      rcs_dbsm=0.0, patrol_length_m=60.0, color=color)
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
                  start_y_m=70.0, altitude_m=1.0, speed_mps=0.0, heading_deg=180.0,
                  rcs_dbsm=10.0, color=color)                 # e.g. on a 1 m tripod


def _variant(kind, name, **changes):
    """A library entry: the kind's preset with typical real-world values changed."""
    def build(index: int = 0) -> Target:
        return make_preset(kind, index).copy(name=f"{name} {index + 1}", **changes)
    return build


# Real-world objects with typical published sizes, speeds, rates and RCS (77 GHz class;
# objects much larger than the wavelength have nearly band-independent RCS).
LIBRARY = {
    "Car": _variant("car", "Car"),
    "Truck / bus": _variant("truck", "Truck"),
    "Cyclist": _variant("cyclist", "Cyclist"),
    "Pedestrian (walking)": _variant("pedestrian", "Pedestrian"),
    "Person running": _variant("pedestrian", "Runner", speed_mps=3.5, patrol_length_m=40.0,
                               rcs_dbsm=0.0),
    "Consumer quadcopter (Mavic class)": _variant(
        "drone", "Quadcopter", rotation_rate_hz=110.0, blade_length_m=0.12, rcs_dbsm=-12.0),
    "Large hexacopter (22\" props)": _variant(
        "drone", "Hexacopter", rotor_count=6, rotation_rate_hz=55.0, blade_length_m=0.27,
        rcs_dbsm=-3.0, speed_mps=5.0),
    "Fixed-wing drone": _variant("fixed_wing", "Fixed-wing"),
    "Helicopter": _variant("helicopter", "Helicopter"),
    "Pigeon": _variant("bird", "Pigeon", rotation_rate_hz=6.0, blade_length_m=0.33,
                       rcs_dbsm=-20.0, speed_mps=15.0, flapping_fraction=0.85),
    "Crow": _variant("bird", "Crow", rotation_rate_hz=4.0, blade_length_m=0.45,
                     rcs_dbsm=-18.0, speed_mps=12.0, flapping_fraction=0.7),
    "Seagull": _variant("bird", "Seagull", rotation_rate_hz=3.0, blade_length_m=0.65,
                        rcs_dbsm=-15.0, speed_mps=10.0, flapping_fraction=0.4),
    "Flock of starlings": _variant("flock", "Starlings", rotation_rate_hz=12.0,
                                   blade_length_m=0.19, rcs_dbsm=-27.0, speed_mps=18.0,
                                   flapping_fraction=0.9),
    "Wind turbine": _variant("turbine", "Turbine"),
    # trihedral corner reflector, 10 cm edge: sigma = 4 pi a^4 / (3 lambda^2) = 14 dBsm at 77 GHz
    "Corner reflector (10 cm)": _variant("point", "Corner reflector", rcs_dbsm=14.4,
                                         rcs_model="swerling0"),
}


SCENARIOS = {
    # the project's main question, and the scene the app opens with
    "Basic: can the radar see a drone?": ["drone"],
    "Street: car, pedestrian, drone, turbine": ["car", "pedestrian", "drone", "turbine"],
    "Airspace: drones vs birds": ["drone", "fixed_wing", "bird", "flock", "helicopter"],
    "Bird vs quadcopter (side by side)": ["bird", "drone"],
}


def make_scenario(name: str) -> list[Target]:
    if name.startswith("Basic"):
        # one consumer quadcopter (Mavic class) flying toward and away from the radar,
        # 12 m up, between 70 m and 25 m (always inside the beam): its rotors' micro-Doppler
        # is easy to see
        return [LIBRARY["Consumer quadcopter (Mavic class)"](0).copy(
            name="Drone", motion="back_and_forth", start_x_m=0.0, start_y_m=70.0,
            altitude_m=12.0, speed_mps=5.0, heading_deg=180.0, patrol_length_m=45.0)]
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

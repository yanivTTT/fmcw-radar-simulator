"""The world around the radar: flat ground, ground bounce (two-ray multipath),
distributed ground clutter and wind-blown vegetation.

Coordinates are relative to the radar: the radar is at the origin, height radar_height_m
above flat ground, so the ground is the plane z = -radar_height_m.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GroundType:
    name: str
    permittivity: complex      # relative permittivity at mm-wave (lossy: negative imaginary)
    roughness_m: float         # rms surface height
    gamma_db: float            # clutter reflectivity: sigma0 = gamma * sin(grazing angle)


# Typical values at 24-77 GHz (permittivity and roughness from the open literature on
# mm-wave ground reflection; gamma from constant-gamma clutter tables).
GROUND_TYPES = {
    "off": GroundType("No ground (free space)", 1.0 + 0.0j, 0.0, -99.0),
    "asphalt": GroundType("Asphalt / road", 4.5 - 0.2j, 0.003, -30.0),
    "grass": GroundType("Grass / field", 10.0 - 3.0j, 0.02, -15.0),
    "dry_soil": GroundType("Dry soil / gravel", 3.5 - 0.3j, 0.01, -20.0),
    "water": GroundType("Calm water", 15.0 - 20.0j, 0.001, -40.0),
}
POLARISATIONS = ["horizontal", "vertical"]


def reflection_coefficient(grazing_rad, permittivity: complex, polarisation: str):
    """Fresnel reflection coefficient of a flat surface for a grazing angle (from the ground).

    horizontal: (sin ψ - sqrt(ε - cos² ψ)) / (sin ψ + sqrt(ε - cos² ψ))
    vertical:   (ε sin ψ - sqrt(ε - cos² ψ)) / (ε sin ψ + sqrt(ε - cos² ψ))
    Both tend to -1 at grazing incidence (ψ -> 0).
    """
    sine = np.sin(grazing_rad)
    root = np.sqrt(permittivity - np.cos(grazing_rad) ** 2 + 0j)
    if polarisation == "horizontal":
        return (sine - root) / (sine + root)
    if polarisation == "vertical":
        return (permittivity * sine - root) / (permittivity * sine + root)
    raise ValueError(f"unknown polarisation {polarisation!r}")


def roughness_factor(grazing_rad, roughness_m: float, wavelength_m: float):
    """Specular reflection left by a rough surface: exp(-2 (2π σ sin ψ / λ)²)."""
    return np.exp(-2.0 * (2 * np.pi * roughness_m * np.sin(grazing_rad) / wavelength_m) ** 2)


@dataclass
class MultipathPaths:
    """Three echo paths per scatterer (index 0: direct, 1: one bounce, 2: two bounces).

    range_m:          (3, S, T) effective one-way range (half the round-trip path)
    weight:           (3, S, T) complex amplitude weight (1, 2Γ, Γ²)
    elevation_tx_rad: (3, S, T) elevation at which the wave leaves the radar
    elevation_rx_rad: (3, S, T) elevation at which it comes back
    """
    range_m: np.ndarray
    weight: np.ndarray
    elevation_tx_rad: np.ndarray
    elevation_rx_rad: np.ndarray


def multipath_paths(positions_m, radar_height_m: float, ground: GroundType,
                    polarisation: str, wavelength_m: float) -> MultipathPaths:
    """Two-ray (image) model of the echo paths over flat ground.

    The ground mirrors the scatterer to z_image = -2h - z. The wave can go direct or via
    the ground on the way out and on the way back:
        direct + direct      range R_d,              weight 1
        direct + ground (x2) range (R_d + R_i) / 2,  weight 2Γ
        ground + ground      range R_i,              weight Γ²
    Γ = Fresnel coefficient x roughness factor at the specular grazing angle.
    """
    positions_m = np.asarray(positions_m, dtype=float)
    x, y, z = positions_m[..., 0], positions_m[..., 1], positions_m[..., 2]
    ground_range = np.hypot(x, y)
    height_above_ground = z + radar_height_m
    image_z = -2.0 * radar_height_m - z
    direct_range = np.maximum(np.sqrt(ground_range ** 2 + z ** 2), 1e-3)
    image_range = np.maximum(np.sqrt(ground_range ** 2 + image_z ** 2), 1e-3)
    grazing = np.arctan2(radar_height_m + np.maximum(height_above_ground, 0.0),
                         np.maximum(ground_range, 1e-3))
    # Fresnel's formula is written for waves exp(-jkR); this simulator's echoes carry
    # exp(+jkR) (phase +4 pi R / lambda), so the reflection is the complex conjugate.
    gamma = np.conj(reflection_coefficient(grazing, ground.permittivity, polarisation)
                    * roughness_factor(grazing, ground.roughness_m, wavelength_m))
    # objects resting on the ground keep their reflection (continuous); below ground: none
    gamma = np.where((height_above_ground >= -1e-9) & (radar_height_m > 0.0), gamma, 0.0)
    direct_elevation = np.arctan2(z, np.maximum(ground_range, 1e-3))
    image_elevation = np.arctan2(image_z, np.maximum(ground_range, 1e-3))
    return MultipathPaths(
        range_m=np.stack([direct_range, 0.5 * (direct_range + image_range), image_range]),
        weight=np.stack([np.ones_like(gamma), 2.0 * gamma, gamma ** 2]),
        elevation_tx_rad=np.stack([direct_elevation, direct_elevation, image_elevation]),
        elevation_rx_rad=np.stack([direct_elevation, image_elevation, image_elevation]))


# ------------------------------------------------------------ ground clutter
MAX_CLUTTER_PATCHES = 3000


@dataclass
class ClutterPatches:
    """Distributed ground clutter: one scatterer per patch of ground (ground frame, z = 0)."""
    positions_m: np.ndarray    # (C, 3)
    rcs_m2: np.ndarray         # (C,)
    area_m2: np.ndarray        # (C,)
    grazing_rad: np.ndarray    # (C,)


def distributed_clutter(radar, ground: GroundType, seed: int = 7) -> ClutterPatches:
    """Ground clutter with the constant-gamma model: sigma0 = gamma * sin(grazing angle).

    The ground inside the beam (plus a margin) is cut into patches one range cell deep.
    Each patch's RCS is sigma0 x area x a random Exp(1) factor (Rayleigh amplitude):
    many small reflectors in one patch add up with random phases.
    """
    rng = np.random.default_rng(seed)
    height = max(radar.radar_height_m, 0.0)
    depth = radar.range_resolution_m
    near = max(2.0 * depth, 1.0)
    ranges = np.arange(near, radar.max_range_m * 0.98, depth)
    half_width = np.radians(min(0.6 * radar.azimuth_beamwidth_deg, 85.0))
    cell = np.radians(min(np.degrees(2.0 / max(radar.num_rx_channels, 1)) / 2.0, 5.0))
    while ranges.size * max(1, int(np.ceil(2 * half_width / cell))) > MAX_CLUTTER_PATCHES:
        cell *= 1.25                                           # coarser patches for big scenes
    azimuths = np.arange(-half_width + cell / 2, half_width, cell)
    grid_range, grid_azimuth = np.meshgrid(ranges, azimuths, indexing="ij")
    grid_range = grid_range.ravel() + rng.uniform(-0.5, 0.5, grid_range.size) * depth
    grid_azimuth = grid_azimuth.ravel() + rng.uniform(-0.5, 0.5, grid_azimuth.size) * cell
    area = grid_range * cell * depth
    grazing = np.arctan2(height, grid_range)
    mean_rcs = 10 ** (ground.gamma_db / 10) * np.sin(grazing) * area
    positions = np.stack([grid_range * np.sin(grid_azimuth), grid_range * np.cos(grid_azimuth),
                          np.zeros_like(grid_range)], axis=1)
    return ClutterPatches(positions, mean_rcs * rng.exponential(1.0, mean_rcs.size), area,
                          grazing)


# ---------------------------------------------------------------- vegetation
def billingsley_dc_to_ac_db(wind_speed_mps: float, carrier_freq_hz: float) -> float:
    """Billingsley (MIT Lincoln Lab) windblown-clutter dc/ac power ratio, dB:
    r = -15.5 log10(wind in mph) - 12.1 log10(f in GHz) + 63.2."""
    wind_mph = max(wind_speed_mps, 0.1) * 2.23694
    return float(-15.5 * np.log10(wind_mph) - 12.1 * np.log10(carrier_freq_hz / 1e9) + 63.2)


def billingsley_velocity_scale_mps(wind_speed_mps: float) -> float:
    """1/beta of the exponential Doppler spectrum (beta/2) exp(-beta |v|), m/s:
    1/beta = 0.1048 (log10(wind in mph) + 0.4147)."""
    wind_mph = max(wind_speed_mps, 0.1) * 2.23694
    return float(max(0.1048 * (np.log10(wind_mph) + 0.4147), 0.005))


@dataclass
class VegetationModel:
    """Bushes and trees: a steady (dc) part plus leaves and branches moving in the wind.

    The moving (ac) part of each scatterer is a sum of Doppler tones whose speeds follow
    Billingsley's exponential spectrum, so its Doppler spectrum is the measured one.
    """
    positions_m: np.ndarray     # (V, 3) ground frame
    rcs_m2: np.ndarray          # (V,) total mean RCS
    dc_fraction: float          # share of the power that does not move
    tone_speeds_mps: np.ndarray  # (V, n)
    tone_phases: np.ndarray      # (V, n)

    @classmethod
    def create(cls, radar, count=150, seed=9, wind_speed_mps=5.0, mean_rcs_dbsm=0.0,
               tones=12):
        rng = np.random.default_rng(seed)
        half_width = np.radians(min(0.6 * radar.azimuth_beamwidth_deg, 85.0))
        ranges = rng.uniform(min(8.0, 0.2 * radar.max_range_m), radar.max_range_m * 0.95, count)
        azimuths = rng.uniform(-half_width, half_width, count)
        heights = rng.uniform(0.5, 3.0, count)
        positions = np.stack([ranges * np.sin(azimuths), ranges * np.cos(azimuths), heights],
                             axis=1)
        dc_to_ac = 10 ** (billingsley_dc_to_ac_db(wind_speed_mps, radar.carrier_freq_hz) / 10)
        scale = billingsley_velocity_scale_mps(wind_speed_mps)
        speeds = rng.laplace(0.0, scale, (count, tones))
        return cls(positions, 10 ** (mean_rcs_dbsm / 10) * rng.exponential(1.0, count),
                   dc_to_ac / (1.0 + dc_to_ac), speeds, rng.uniform(0, 2 * np.pi, (count, tones)))

    def moving_factors(self, times_s, wavelength_m):
        """Complex amplitude factor (V, T) of the moving part (mean power = ac share)."""
        times_s = np.atleast_1d(np.asarray(times_s, dtype=float))
        doppler_hz = 2.0 * self.tone_speeds_mps / wavelength_m               # (V, n)
        phase = (2 * np.pi * doppler_hz[:, :, None] * times_s[None, None, :]
                 + self.tone_phases[:, :, None])
        tones = self.tone_speeds_mps.shape[1]
        return np.sqrt((1.0 - self.dc_fraction) / tones) * np.exp(1j * phase).sum(axis=1)

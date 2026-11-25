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
    gamma = (reflection_coefficient(grazing, ground.permittivity, polarisation)
             * roughness_factor(grazing, ground.roughness_m, wavelength_m))
    gamma = np.where((height_above_ground > 1e-6) & (radar_height_m > 0.0), gamma, 0.0)
    direct_elevation = np.arctan2(z, np.maximum(ground_range, 1e-3))
    image_elevation = np.arctan2(image_z, np.maximum(ground_range, 1e-3))
    return MultipathPaths(
        range_m=np.stack([direct_range, 0.5 * (direct_range + image_range), image_range]),
        weight=np.stack([np.ones_like(gamma), 2.0 * gamma, gamma ** 2]),
        elevation_tx_rad=np.stack([direct_elevation, direct_elevation, image_elevation]),
        elevation_rx_rad=np.stack([direct_elevation, image_elevation, image_elevation]))

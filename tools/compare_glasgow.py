"""Compare a real walking recording with the simulator, using identical processing.

Usage:
    .venv\\Scripts\\python.exe tools\\compare_glasgow.py data\\glasgow\\<file>.dat [more files...]

For every recording:
1. read the Ancortek .dat file (5.8 GHz, 400 MHz, 1 ms chirps, 128 samples)
2. find where the person walks (range bins with the most moving energy)
3. measure the real walk: range span and body speed
4. simulate a walker on the same radar, walking over the same span at the same speed
5. run both through the same micro-Doppler processing and compare the signatures
6. save a side-by-side spectrogram image next to the recording (<name>_compare.png)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from radar_sim import RadarSimulator, Target                       # noqa: E402
from radar_sim.validation import (compare_profiles, load_ancortek_dat,   # noqa: E402
                                  micro_doppler, radar_from_header, range_matrix,
                                  signature_metrics, simulate_range_matrix)

# Ancortek SDR-KIT 580B as described in the dataset readme: +18 dBm, Yagi antennas ~17 dBi.
RECORDING_RADAR = dict(tx_power_dbm=18.0, antenna_gain_dbi=17.0, azimuth_beamwidth_deg=30.0,
                       elevation_beamwidth_deg=30.0, noise_figure_db=10.0)


def moving_energy_by_range(matrix):
    """Power left in every range bin after removing the static part (mean over time)."""
    moving = matrix - matrix.mean(axis=0, keepdims=True)
    return np.mean(np.abs(moving) ** 2, axis=0)


def walk_geometry(matrix, radar, chirps_per_column=100):
    """Range of the person over time (strongest moving bin), as (times, ranges)."""
    resolution = radar.range_resolution_m
    usable = matrix.shape[1] // 2                      # first half of the bins: positive ranges
    columns = matrix.shape[0] // chirps_per_column
    blocks = matrix[:columns * chirps_per_column, :usable].reshape(
        columns, chirps_per_column, usable)
    moving = blocks - blocks.mean(axis=1, keepdims=True)
    power = np.mean(np.abs(moving) ** 2, axis=1)       # (columns, bins)
    power[:, :2] = 0.0                                 # skip leakage / DC bins
    ranges = np.argmax(power, axis=1) * resolution
    times = (np.arange(columns) + 0.5) * chirps_per_column * radar.chirp_duration_s
    return times, ranges


def simulated_walker(span_near_m, span_far_m, speed_mps, start_s=0.0):
    return Target(name="Walker", kind="pedestrian", motion="back_and_forth", start_x_m=0.0,
                  start_y_m=span_near_m, altitude_m=0.0, speed_mps=speed_mps, heading_deg=0.0,
                  rcs_dbsm=-1.0, patrol_length_m=max(span_far_m - span_near_m, 0.5),
                  rcs_model="auto", motion_start_time_s=start_s)


def save_side_by_side(path, real_db, simulated_db, velocities, times, title):
    """PNG with the real (left) and simulated (right) spectrograms, both 40 dB scale."""
    from PyQt6 import QtGui
    import pyqtgraph as pg

    def to_rgb(spectrogram_db):
        image = spectrogram_db.T[::-1]                         # velocity up, time right
        image = np.clip((image - (image.max() - 40.0)) / 40.0, 0.0, 1.0)
        lut = pg.colormap.get("inferno").getLookupTable(nPts=256)
        return lut[(image * 255).astype(int)]

    left, right = to_rgb(real_db), to_rgb(simulated_db)
    gap = np.full((left.shape[0], 8, 3), 255, dtype=np.uint8)
    rgb = np.ascontiguousarray(np.concatenate([left, gap, right], axis=1).astype(np.uint8))
    qimage = QtGui.QImage(rgb.data, rgb.shape[1], rgb.shape[0], 3 * rgb.shape[1],
                          QtGui.QImage.Format.Format_RGB888)
    qimage.save(str(path))
    return path


def compare(path: Path):
    header, beat = load_ancortek_dat(path)
    radar = radar_from_header(header, **RECORDING_RADAR)
    real_matrix = range_matrix(beat)
    duration_s = beat.shape[0] * radar.chirp_duration_s

    times, ranges = walk_geometry(real_matrix, radar)
    near, far = np.percentile(ranges, 10), np.percentile(ranges, 90)
    bins = (max(int(near / radar.range_resolution_m) - 3, 2),
            int(far / radar.range_resolution_m) + 4)
    real_db, velocities, columns = micro_doppler(real_matrix, radar, range_bins=bins)
    real = signature_metrics(real_db, velocities, columns)

    # simulate a walker over the same span at the measured body speed
    simulator = RadarSimulator(radar, [simulated_walker(near, far, real["torso_speed_mps"])],
                               seed=1)
    simulator.ground_type = "off"                      # indoor lab: floor bounce not modelled
    simulator.clutter_enabled = False                  # static clutter is removed by the processing
    simulated_matrix = simulate_range_matrix(simulator, duration_s)
    simulated_db, _, _ = micro_doppler(simulated_matrix, radar, range_bins=bins)
    simulated = signature_metrics(simulated_db, velocities, columns)

    image = save_side_by_side(path.with_name(path.stem + "_compare.png"), real_db, simulated_db,
                              velocities, columns, path.stem)
    return {"file": path.name, "duration_s": duration_s, "near_m": near, "far_m": far,
            "real": real, "simulated": simulated,
            "profile_correlation": compare_profiles(real, simulated), "image": image}


def main(paths):
    rows = [compare(Path(p)) for p in paths]
    keys = [("torso_speed_mps", "body speed [m/s]"), ("envelope_speed_mps", "limb speed [m/s]"),
            ("step_rate_hz", "step rate [Hz]"), ("spread_mps", "Doppler spread [m/s]")]
    for row in rows:
        print(f"\n{row['file']}  ({row['duration_s']:.1f} s, walks {row['near_m']:.1f}-"
              f"{row['far_m']:.1f} m)  -> {row['image']}")
        for key, label in keys:
            real, sim = row["real"][key], row["simulated"][key]
            print(f"  {label:22s} real {real:6.2f}   sim {sim:6.2f}   "
                  f"diff {100 * (sim - real) / max(abs(real), 1e-9):+6.1f} %")
        print(f"  Doppler-profile shape correlation: {row['profile_correlation']:.2f}")
    return rows


if __name__ == "__main__":
    main(sys.argv[1:])

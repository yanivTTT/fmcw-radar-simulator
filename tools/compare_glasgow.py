"""Compare real walking recordings with the simulator, using identical processing.

Usage:
    .venv\\Scripts\\python.exe tools\\compare_glasgow.py data\\glasgow\\<file>.dat [more files...]

For every recording (see radar_sim.validation.compare_recording):
1. read the Ancortek .dat file (5.8 GHz, 400 MHz, 1 ms chirps, 128 samples)
2. find where the person walks and how fast
3. simulate the same walk on the same radar
4. run both through the same micro-Doppler processing and compare the signatures
5. save a side-by-side spectrogram image next to the recording (<name>_compare.png)

The GUI's "Real vs simulated" tab shows the same comparison interactively.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from radar_sim.validation import ANCORTEK_RADAR, compare_recording   # noqa: E402

RECORDING_RADAR = ANCORTEK_RADAR
METRICS = [("torso_speed_mps", "body speed [m/s]"), ("envelope_speed_mps", "limb speed [m/s]"),
           ("step_rate_hz", "step rate [Hz]"), ("spread_mps", "Doppler spread [m/s]")]


def save_side_by_side(path, real_db, simulated_db, dynamic_range_db=40.0):
    """PNG with the real (left) and simulated (right) spectrograms on the same dB scale."""
    from PyQt6 import QtGui
    import pyqtgraph as pg

    def to_rgb(spectrogram_db):
        image = spectrogram_db.T[::-1]                         # velocity up, time right
        image = np.clip((image - (image.max() - dynamic_range_db)) / dynamic_range_db, 0, 1)
        lut = pg.colormap.get("inferno").getLookupTable(nPts=256)
        return lut[(image * 255).astype(int)]

    left, right = to_rgb(real_db), to_rgb(simulated_db)
    gap = np.full((left.shape[0], 8, 3), 255, dtype=np.uint8)
    rgb = np.ascontiguousarray(np.concatenate([left, gap, right], axis=1).astype(np.uint8))
    QtGui.QImage(rgb.data, rgb.shape[1], rgb.shape[0], 3 * rgb.shape[1],
                 QtGui.QImage.Format.Format_RGB888).save(str(path))
    return path


def compare(path: Path) -> dict:
    result = compare_recording(path, RECORDING_RADAR)
    image = save_side_by_side(Path(path).with_name(Path(path).stem + "_compare.png"),
                              result.real_db, result.simulated_db)
    return {"file": result.name, "duration_s": result.duration_s, "near_m": result.near_m,
            "far_m": result.far_m, "real": result.real, "simulated": result.simulated,
            "profile_correlation": result.profile_correlation, "image": image}


def main(paths):
    rows = [compare(Path(p)) for p in paths]
    for row in rows:
        print(f"\n{row['file']}  ({row['duration_s']:.1f} s, walks {row['near_m']:.1f}-"
              f"{row['far_m']:.1f} m)  -> {row['image']}")
        for key, label in METRICS:
            real, sim = row["real"][key], row["simulated"][key]
            print(f"  {label:22s} real {real:6.2f}   sim {sim:6.2f}   "
                  f"diff {100 * (sim - real) / max(abs(real), 1e-9):+6.1f} %")
        print(f"  Doppler-profile shape correlation: {row['profile_correlation']:.2f}")
    if len(rows) > 1:
        print("\nAverage over all recordings (real / simulated):")
        for key, label in METRICS:
            real = np.mean([row["real"][key] for row in rows])
            sim = np.mean([row["simulated"][key] for row in rows])
            print(f"  {label:22s} {real:6.2f} / {sim:6.2f}   diff "
                  f"{100 * (sim - real) / max(abs(real), 1e-9):+6.1f} %")
    return rows


if __name__ == "__main__":
    main(sys.argv[1:])

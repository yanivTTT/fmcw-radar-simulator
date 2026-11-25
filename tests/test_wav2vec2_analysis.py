import numpy as np
import pytest

from radar_sim import RadarParams, RadarSimulator, Target
from radar_sim import wav2vec2_analysis as w2v


@pytest.mark.parametrize("doppler_fraction", [0.2, -0.2, 0.0, 0.45, -0.45])
def test_doppler_maps_to_pitch_and_keeps_its_sign(doppler_fraction):
    """A Doppler tone f_D (as a fraction of the PRF) must land at f_D + PRF/2 in the audio."""
    num_samples = 4096
    slow_time = np.exp(1j * 2 * np.pi * doppler_fraction * np.arange(num_samples))
    audio = w2v.slow_time_to_audio(slow_time)                   # rate 2 * PRF, real
    assert audio.size == 2 * num_samples and np.isrealobj(audio)
    spectrum = np.abs(np.fft.rfft(audio))
    peak_fraction_of_audio_rate = np.argmax(spectrum) / audio.size
    expected = (doppler_fraction + 0.5) / 2.0                  # (f_D + PRF/2) / (2 PRF)
    assert abs(peak_fraction_of_audio_rate - expected) < 2.0 / audio.size


def test_static_return_removal_kills_zero_doppler_only():
    chirps = np.arange(20000)
    static = 50.0 * np.ones(chirps.size, dtype=complex)                   # clutter at 0 m/s
    moving = np.exp(1j * 2 * np.pi * 0.1 * chirps)                        # a target
    cleaned = w2v.remove_static_returns(static + moving, 256)[1000:-1000]  # ignore the edges
    reference = moving[1000:-1000]
    assert np.abs(cleaned - reference).max() < 0.05


@pytest.mark.parametrize("frame_gaps", [False, True])
def test_simulator_keeps_recent_slow_time(frame_gaps):
    target = Target(kind="point", motion="linear", start_y_m=30, speed_mps=5, heading_deg=0)
    simulator = RadarSimulator(RadarParams(), [target], seed=0)
    simulator.frame_gaps_enabled = frame_gaps
    simulator.slow_time_history_s = 1.0
    for frame in range(1, 30):                                  # 1.45 s of simulation
        simulator.step(frame * 0.05)
    rate = simulator.slow_time_sample_rate_hz
    samples, start_s = simulator.recent_slow_time(5.0)          # ask for more than kept
    assert samples.size == int(1.0 * rate)                      # capped at the history length
    radar = simulator.params
    # ends at the last frame time (ideal) or at the end of the last finished chirp burst
    expected_end_s = (29 * 0.05 if not frame_gaps
                      else 28 * 0.05 + radar.chirps_per_frame * radar.chirp_duration_s)
    assert abs(start_s + samples.size / rate - expected_end_s) < 0.01
    simulator.clear_slow_time_history()
    assert simulator.recent_slow_time(1.0)[0].size == 0


def test_views_have_sensible_shapes_and_ranges():
    random = np.random.default_rng(0)
    features = random.standard_normal((50, 768))
    similarity = w2v.self_similarity(features)
    assert similarity.shape == (50, 50)
    assert np.allclose(np.diag(similarity), 1.0)
    colors, explained = w2v.principal_component_colors(features)
    assert colors.shape == (50, 3) and colors.min() >= 0 and colors.max() <= 1
    assert 0 < explained.sum() <= 1
    assert w2v.standardized_features(features).shape == (768, 50)
    power_db, centres = w2v.slow_time_spectrogram(random.standard_normal(2000) + 0j)
    assert power_db.shape[1] == 256 and power_db.shape[0] == centres.size


def test_wav2vec2_runs_end_to_end_on_simulated_signal():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    walker = Target(kind="pedestrian", motion="linear", start_y_m=20, speed_mps=1.4,
                    heading_deg=0)
    simulator = RadarSimulator(RadarParams(), [walker], seed=0)
    for frame in range(1, 25):
        simulator.step(frame * 0.05)
    slow_time, start_s = simulator.recent_slow_time(1.0)
    prf = simulator.params.chirp_repetition_freq_hz
    result = w2v.analyse(slow_time, start_s, prf)
    layers, frames, dims = result.hidden_states.shape
    assert layers == 13 and dims == 768                         # 12 transformer layers + input
    expected_frames = int(result.audio_seconds * w2v.MODEL_SAMPLE_RATE_HZ
                          // w2v.FRAME_STRIDE_SAMPLES)
    assert abs(frames - expected_frames) <= 1
    assert np.all(np.isfinite(result.hidden_states))
    assert start_s <= result.frame_times_s[0] < result.frame_times_s[-1] <= start_s + 1.0

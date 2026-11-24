"""On-demand wav2vec2 representation of the radar's slow-time signal.

wav2vec2 is a speech model: it takes real-valued audio at 16 kHz. The radar's
slow-time signal (one complex sample per chirp, inside the spectrogram's range
gate) is turned into such "audio" like this:

1. Upsample the complex signal x2 (band-limited, via FFT) -> rate 2*PRF.
2. Shift it up by PRF/2 so every Doppler frequency becomes positive:
   Doppler f_D in [-PRF/2, PRF/2)  ->  f_D + PRF/2 in [0, PRF).
3. Take the real part. Nothing folds over, so the Doppler sign survives
   (approaching = lower pitch, receding = higher pitch, 0 m/s = middle pitch).
4. Play those samples as 16 kHz audio. The Doppler band then fills exactly the
   0-8 kHz band the model was trained on; time is stretched by 16000 / (2*PRF).

The model returns one 768-number feature vector every 320 audio samples (20 ms of
audio), from each of its 12 transformer layers (plus layer 0, the input to the
transformer). torch and transformers are imported only when an analysis runs, so
the rest of the simulator works without them.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

MODEL_NAME = "facebook/wav2vec2-base"
MODEL_SAMPLE_RATE_HZ = 16_000
FRAME_STRIDE_SAMPLES = 320                 # one feature frame per 320 input samples
MAX_AUDIO_SAMPLES = 30 * MODEL_SAMPLE_RATE_HZ   # cap the model input at 30 s of audio

_loaded_models: dict = {}                  # model name -> (feature extractor, model)


@dataclass
class Wav2Vec2Result:
    model_name: str
    hidden_states: np.ndarray      # (layers + 1, frames, 768); index 0 = input to the transformer
    frame_times_s: np.ndarray      # radar time at the centre of each feature frame
    slow_time: np.ndarray          # the complex slow-time samples that were analysed
    start_time_s: float            # radar time of the first analysed sample
    prf_hz: float
    radar_seconds: float
    audio_seconds: float
    load_seconds: float            # 0 when the model was already loaded
    inference_seconds: float


def slow_time_to_audio(slow_time: np.ndarray) -> np.ndarray:
    """Complex slow-time (rate PRF) -> real samples (rate 2*PRF) keeping the Doppler sign.

    A Doppler frequency f_D ends up at f_D + PRF/2 in the output.
    """
    num_samples = slow_time.size
    if num_samples == 0:
        return np.zeros(0)
    # 1. band-limited x2 upsampling: zero-pad the centred spectrum to twice the length
    spectrum = np.fft.fftshift(np.fft.fft(slow_time))
    pad_before = num_samples // 2
    padded = np.pad(spectrum, (pad_before, num_samples - pad_before))
    upsampled = np.fft.ifft(np.fft.ifftshift(padded)) * 2.0          # rate 2*PRF
    # 2. shift by +PRF/2 = a quarter of the new sample rate: multiply by e^{j pi n / 2}
    quarter_rate_shift = np.exp(1j * np.pi / 2 * np.arange(upsampled.size))
    # 3. real part: all content is in (0, PRF), so nothing folds over
    return np.real(upsampled * quarter_rate_shift)


def remove_static_returns(slow_time: np.ndarray, window_chirps: int = 256) -> np.ndarray:
    """Static clutter removal (MTI) for a long slow-time signal.

    Subtracts a moving average over `window_chirps` chirps, a high-pass filter that
    removes the 0 m/s line (ground, buildings), like the live spectrogram's MTI.
    """
    if slow_time.size < window_chirps:
        return slow_time - slow_time.mean()
    kernel = np.ones(window_chirps) / window_chirps
    moving_average = (np.convolve(slow_time.real, kernel, mode="same")
                      + 1j * np.convolve(slow_time.imag, kernel, mode="same"))
    return slow_time - moving_average


def load_model(model_name: str = MODEL_NAME):
    """Load (once) and return the feature extractor and model."""
    if model_name not in _loaded_models:
        from transformers import AutoFeatureExtractor, Wav2Vec2Model
        from transformers.utils import logging as transformers_logging
        transformers_logging.set_verbosity_error()     # hide "unused weights" notices
        transformers_logging.disable_progress_bar()
        extractor = AutoFeatureExtractor.from_pretrained(model_name)
        model = Wav2Vec2Model.from_pretrained(model_name)
        model.eval()
        _loaded_models[model_name] = (extractor, model)
    return _loaded_models[model_name]


def analyse(slow_time: np.ndarray, start_time_s: float, prf_hz: float,
            model_name: str = MODEL_NAME) -> Wav2Vec2Result:
    """Run wav2vec2 on a complex slow-time signal and return every layer's features."""
    import torch

    load_start = time.perf_counter()
    already_loaded = model_name in _loaded_models
    extractor, model = load_model(model_name)
    load_seconds = 0.0 if already_loaded else time.perf_counter() - load_start

    audio = slow_time_to_audio(np.asarray(slow_time, dtype=complex))
    if audio.size > MAX_AUDIO_SAMPLES:                # keep the most recent part
        dropped_audio = audio.size - MAX_AUDIO_SAMPLES
        dropped_audio -= dropped_audio % 2            # whole radar samples (2 audio per radar)
        audio = audio[dropped_audio:]
        slow_time = slow_time[dropped_audio // 2:]
        start_time_s += (dropped_audio // 2) / prf_hz

    inference_start = time.perf_counter()
    # the feature extractor normalises to zero mean / unit variance, as in training
    inputs = extractor(audio.astype(np.float32), sampling_rate=MODEL_SAMPLE_RATE_HZ,
                       return_tensors="pt")
    with torch.no_grad():
        output = model(inputs.input_values, output_hidden_states=True)
    hidden_states = np.stack([layer[0].numpy() for layer in output.hidden_states])
    inference_seconds = time.perf_counter() - inference_start

    # each frame covers FRAME_STRIDE_SAMPLES audio samples = that / (2*PRF) radar seconds
    radar_seconds_per_frame = FRAME_STRIDE_SAMPLES / (2.0 * prf_hz)
    num_frames = hidden_states.shape[1]
    frame_times_s = start_time_s + (np.arange(num_frames) + 0.5) * radar_seconds_per_frame

    return Wav2Vec2Result(
        model_name=model_name, hidden_states=hidden_states, frame_times_s=frame_times_s,
        slow_time=np.asarray(slow_time), start_time_s=start_time_s, prf_hz=prf_hz,
        radar_seconds=slow_time.size / prf_hz,
        audio_seconds=audio.size / MODEL_SAMPLE_RATE_HZ,
        load_seconds=load_seconds, inference_seconds=inference_seconds)


# ------------------------------------------------------------------ views
def self_similarity(features: np.ndarray) -> np.ndarray:
    """Cosine similarity between every pair of frames, after removing the mean frame.

    features: (frames, dims) -> (frames, frames), values in [-1, 1]. Repeating
    patterns (rotor flashes, wingbeats, footsteps) show up as stripes.
    """
    centred = features - features.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(centred, axis=1, keepdims=True)
    unit = centred / np.maximum(norms, 1e-9)
    return unit @ unit.T


def principal_component_colors(features: np.ndarray):
    """Project each frame on the 3 strongest directions of change -> an RGB colour.

    Returns (frames, 3) colours in [0, 1] and the share of variance each component explains.
    Frames with similar colours have similar representations.
    """
    centred = features - features.mean(axis=0, keepdims=True)
    _, singular_values, directions = np.linalg.svd(centred, full_matrices=False)
    components = centred @ directions[:3].T
    low = np.percentile(components, 2, axis=0)
    high = np.percentile(components, 98, axis=0)
    colors = np.clip((components - low) / np.maximum(high - low, 1e-9), 0.0, 1.0)
    variance = singular_values ** 2
    explained = variance[:3] / max(variance.sum(), 1e-12)
    return colors, explained


def standardized_features(features: np.ndarray) -> np.ndarray:
    """(dims, frames) heatmap: each feature as its deviation from its own mean, in std units."""
    deviation = features - features.mean(axis=0, keepdims=True)
    scaled = deviation / np.maximum(features.std(axis=0, keepdims=True), 1e-9)
    return np.clip(scaled, -3.0, 3.0).T


def slow_time_spectrogram(slow_time: np.ndarray, window: int = 256, hop: int = 64):
    """Spectrogram of the analysed signal (same method as the live one), in dB above noise.

    Returns (columns, window) dB values and the sample index at the centre of each column.
    """
    if slow_time.size < window:
        return np.zeros((0, window)), np.zeros(0)
    stft_window = np.hanning(window)
    num_columns = (slow_time.size - window) // hop + 1
    index = np.arange(num_columns)[:, None] * hop + np.arange(window)[None, :]
    spectrum = np.fft.fftshift(np.fft.fft(slow_time[index] * stft_window, axis=1), axes=1)
    power_db = 10 * np.log10(np.abs(spectrum) ** 2 / np.sum(stft_window ** 2) + 1e-12)
    centre_sample = np.arange(num_columns) * hop + window / 2
    return power_db, centre_sample

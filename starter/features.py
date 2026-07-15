"""Audio utilities for the EOT assignment.

These are UTILITIES, not features. Turning them into informative features
(slopes, ratios, statistics over time) is your job.

Causality reminder: for a pause at `pause_start`, you may only touch
audio[0 : pause_start]. Note that `pause_end` is FUTURE information for a
hold pause — using it (e.g., pause duration) in features is a violation.
"""
import numpy as np
import soundfile as sf

FRAME_MS = 25
HOP_MS = 10


def load_wav(path):
    x, sr = sf.read(path, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x, sr


def speech_before(x, sr, pause_start, window_s=1.5):
    """The last `window_s` seconds of audio strictly before the pause."""
    end = int(pause_start * sr)
    start = max(0, end - int(window_s * sr))
    return x[start:end]


def frames(x, sr, frame_ms=FRAME_MS, hop_ms=HOP_MS):
    fl = int(sr * frame_ms / 1000)
    hp = int(sr * hop_ms / 1000)
    if len(x) < fl:
        return np.empty((0, fl), dtype=np.float32)
    n = 1 + (len(x) - fl) // hp
    idx = np.arange(fl)[None, :] + hp * np.arange(n)[:, None]
    return x[idx]


def frame_energy_db(x, sr):
    """Short-time energy per frame, in dB."""
    fr = frames(x, sr)
    rms = np.sqrt(np.mean(fr ** 2, axis=1) + 1e-12)
    return 20 * np.log10(rms + 1e-12)


def autocorr_f0(frame, sr, fmin=60.0, fmax=400.0, voicing_thresh=0.30):
    """Fundamental frequency of one frame via autocorrelation.

    Returns 0.0 for unvoiced/silent frames.
    """
    frame = frame - np.mean(frame)
    if np.max(np.abs(frame)) < 1e-4:
        return 0.0
    ac = np.correlate(frame, frame, mode="full")[len(frame) - 1:]
    if ac[0] <= 0:
        return 0.0
    ac = ac / ac[0]
    lo = int(sr / fmax)
    hi = min(int(sr / fmin), len(ac) - 1)
    if hi <= lo:
        return 0.0
    lag = lo + int(np.argmax(ac[lo:hi]))
    if ac[lag] < voicing_thresh:
        return 0.0
    return float(sr / lag)


def f0_contour(x, sr, frame_ms=40, hop_ms=HOP_MS):
    """Per-frame F0 (Hz), 0.0 where unvoiced. Longer frames help pitch."""
    fr = frames(x, sr, frame_ms=frame_ms, hop_ms=hop_ms)
    return np.array([autocorr_f0(f, sr) for f in fr], dtype=np.float32)


# ---------------------------------------------------------------------------
# Advanced Feature Extraction (39 features)
# ---------------------------------------------------------------------------
import librosa
from scipy.stats import linregress


def _safe_slope(arr):
    """Linear regression slope; returns 0.0 if fewer than 2 points."""
    if len(arr) < 2:
        return 0.0
    slope, _, _, _, _ = linregress(np.arange(len(arr)), arr)
    return float(slope)


NUM_FEATURES = 39


def extract_features(x, sr, pause_start, pause_index):
    """Extract 39 advanced acoustic features strictly before pause_start."""
    seg = speech_before(x, sr, pause_start, window_s=1.5)

    turn_duration = float(pause_start)
    p_index = float(pause_index)

    # Graceful handling for very short segments
    if len(seg) < 2048:
        feat = np.zeros(NUM_FEATURES, dtype=np.float32)
        feat[-2] = turn_duration
        feat[-1] = p_index
        return feat

    # ---- MFCCs: 13 mean + 13 std = 26 ----
    mfcc = librosa.feature.mfcc(y=seg, sr=sr, n_mfcc=13)
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)

    # ---- Prosody: mean, range, slope = 3 ----
    f0, voiced_flag, _ = librosa.pyin(
        seg, fmin=65, fmax=300, sr=sr, frame_length=2048
    )
    if f0 is not None:
        valid_f0 = f0[~np.isnan(f0)]
    else:
        valid_f0 = np.array([])
        voiced_flag = np.array([False])

    if len(valid_f0) > 0:
        mean_pitch = float(np.mean(valid_f0))
        pitch_range = float(np.max(valid_f0) - np.min(valid_f0))
        pitch_slope = _safe_slope(valid_f0)
    else:
        mean_pitch = 0.0
        pitch_range = 0.0
        pitch_slope = 0.0

    # ---- Spectral: ZCR + centroid = 2 ----
    zcr = librosa.feature.zero_crossing_rate(seg)[0]
    mean_zcr = float(np.mean(zcr))

    spec_cent = librosa.feature.spectral_centroid(y=seg, sr=sr)[0]
    mean_spec_cent = float(np.mean(spec_cent))

    # ---- Energy: RMS mean, std, delta = 3 ----
    rms = librosa.feature.rms(y=seg)[0]
    mean_rms = float(np.mean(rms))
    std_rms = float(np.std(rms))
    if len(rms) >= 2:
        delta_rms = float(np.mean(librosa.feature.delta(rms)))
    else:
        delta_rms = 0.0

    # ---- Trailing Dynamics = 3 ----
    # 1. Energy Trailing Ratio
    tail_samples = int(0.150 * sr)
    if len(seg) > tail_samples:
        tail_seg = seg[-tail_samples:]
        tail_rms = librosa.feature.rms(y=tail_seg)[0]
        tail_mean_rms = float(np.mean(tail_rms))
    else:
        tail_mean_rms = mean_rms

    energy_trailing_ratio = tail_mean_rms / (mean_rms + 1e-9)

    # 2. Voiced Frame Percentage
    voiced_frame_perc = float(np.mean(voiced_flag)) if len(voiced_flag) > 0 else 0.0

    # 3. Energy Slope
    energy_slope = _safe_slope(rms)

    # ---- Build array (39 features) ----
    feat = np.concatenate([
        mfcc_mean,                                         # 0-12   (13)
        mfcc_std,                                          # 13-25  (13)
        np.array([mean_pitch, pitch_range, pitch_slope]),  # 26-28  (3)
        np.array([mean_zcr, mean_spec_cent]),              # 29-30  (2)
        np.array([mean_rms, std_rms, delta_rms]),          # 31-33  (3)
        np.array([energy_trailing_ratio, voiced_frame_perc, energy_slope]), # 34-36 (3)
        np.array([turn_duration, p_index]),                 # 37-38  (2)
    ]).astype(np.float32)

    return feat

"""Analytical 8-D physical statistical descriptors for multi-channel sensor windows.

Matches Appendix B of:
  "Bounded Anisotropic Replay with Shrinkage for Exemplar-Free Time-Series
   Class-Incremental Learning"
"""
from __future__ import annotations

import numpy as np

EPS = 1e-8


def _spectral_centroid(signal_1d: np.ndarray, fs: float | None = None) -> float:
    centered = signal_1d - np.mean(signal_1d)
    spectrum = np.abs(np.fft.rfft(centered)) ** 2
    n = len(centered)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs) if fs is not None else np.fft.rfftfreq(n, d=1.0)
    return float(np.sum(freqs * spectrum) / (np.sum(spectrum) + EPS))


def _dominant_periodicity(signal_1d: np.ndarray, lag_min: int = 2, lag_max: int = 50) -> float:
    centered = signal_1d - np.mean(signal_1d)
    power = np.abs(np.fft.rfft(centered)) ** 2
    acf = np.fft.irfft(power, n=len(centered))
    r0 = float(acf[0])
    hi = min(lag_max, len(acf) - 1)
    if hi < lag_min:
        return 0.0
    norm_acf = acf[lag_min : hi + 1] / (r0 + EPS)
    return float(np.max(norm_acf))


def extract_uci_har_descriptors(windows: np.ndarray, fs: float = 50.0) -> np.ndarray:
    """Extract 8-D inertial-physics descriptors for UCI-HAR (N, L, 9), fs = 50 Hz."""
    x = np.asarray(windows, dtype=np.float64)
    if x.ndim != 3 or x.shape[2] != 9:
        raise ValueError(f"Expected UCI-HAR shape (N, L, 9), got {x.shape}")
    out = np.zeros((x.shape[0], 8), dtype=np.float32)
    for i in range(x.shape[0]):
        body_acc = x[i, :, 0:3]
        gyro = x[i, :, 3:6]
        total_acc = x[i, :, 6:9]
        grav = total_acc - body_acc

        mag = np.sqrt(np.sum(body_acc ** 2, axis=1) + EPS)
        rms_m = float(np.sqrt(np.mean(mag ** 2) + EPS))
        gyro_rms = float(np.sqrt(np.mean(np.sum(gyro ** 2, axis=1)) + EPS))

        energies = np.mean(body_acc ** 2, axis=0)
        e_ratios = energies / (np.sum(energies) + EPS)

        spec_c = _spectral_centroid(mag, fs=fs)
        period = _dominant_periodicity(mag, lag_min=2, lag_max=50)

        posture_change = float(np.mean(np.abs(np.diff(grav, axis=0))))
        crest = float(np.max(mag) / (rms_m + EPS))
        d8 = float(np.log(posture_change + EPS) + np.log(crest + EPS))

        out[i, 0] = np.log(rms_m + EPS)
        out[i, 1] = np.log(gyro_rms + EPS)
        out[i, 2:5] = e_ratios
        out[i, 5] = spec_c
        out[i, 6] = period
        out[i, 7] = d8
    return out


def extract_wisdm_descriptors(windows: np.ndarray, fs: float = 20.0) -> np.ndarray:
    """Extract 8-D inertial-physics descriptors for WISDM-6 (N, L, 3), fs = 20 Hz."""
    x = np.asarray(windows, dtype=np.float64)
    if x.ndim != 3 or x.shape[2] != 3:
        raise ValueError(f"Expected WISDM-6 shape (N, L, 3), got {x.shape}")
    out = np.zeros((x.shape[0], 8), dtype=np.float32)
    for i in range(x.shape[0]):
        acc = x[i]
        mag = np.sqrt(np.sum(acc ** 2, axis=1) + EPS)
        rms_m = float(np.sqrt(np.mean(mag ** 2) + EPS))

        energies = np.mean(acc ** 2, axis=0)
        e_ratios = energies / (np.sum(energies) + EPS)

        spec_c = _spectral_centroid(mag, fs=fs)
        period = _dominant_periodicity(mag, lag_min=2, lag_max=50)
        log_jerk = float(np.log(np.mean(np.abs(np.diff(mag))) + EPS))
        crest = float(np.max(mag) / (rms_m + EPS))

        out[i, 0] = np.log(rms_m + EPS)
        out[i, 1:4] = e_ratios
        out[i, 4] = spec_c
        out[i, 5] = period
        out[i, 6] = log_jerk
        out[i, 7] = crest
    return out


def extract_uwave_descriptors(windows: np.ndarray) -> np.ndarray:
    """Extract 8-D sampling-rate-agnostic channel-averaged descriptors for (N, L, C)."""
    x = np.asarray(windows, dtype=np.float64)
    if x.ndim != 3:
        raise ValueError(f"Expected shape (N, L, C), got {x.shape}")
    n_samples, _, n_ch = x.shape
    out = np.zeros((n_samples, 8), dtype=np.float32)
    for i in range(n_samples):
        ch_feats = np.zeros((n_ch, 8), dtype=np.float64)
        for c in range(n_ch):
            s = x[i, :, c]
            mean_s = float(np.mean(s))
            centered = s - mean_s
            var_s = float(np.mean(centered ** 2))
            m4 = float(np.mean(centered ** 4))
            rms_s = float(np.sqrt(np.mean(s ** 2)))
            max_abs = float(np.max(np.abs(s)))
            crest = max_abs / (rms_s + EPS)
            kurt = m4 / (var_s ** 2 + EPS)
            diff_rms = float(np.sqrt(np.mean(np.diff(s) ** 2)))
            norm_sc = _spectral_centroid(s, fs=None)
            ch_feats[c] = [mean_s, np.sqrt(var_s), rms_s, max_abs, crest, kurt, diff_rms, norm_sc]
        out[i] = np.mean(ch_feats, axis=0)
    return out


def extract_physical_descriptors(windows: np.ndarray, dataset: str) -> np.ndarray:
    """Dispatch physical descriptor extraction by dataset family."""
    key = dataset.lower()
    if "uci" in key or "har" in key:
        return extract_uci_har_descriptors(windows, fs=50.0)
    if "wisdm" in key:
        return extract_wisdm_descriptors(windows, fs=20.0)
    return extract_uwave_descriptors(windows)

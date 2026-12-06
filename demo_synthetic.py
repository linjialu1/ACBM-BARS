"""Quick end-to-end demo on a synthetic heteroscedastic 3-task sensor stream.

Verifies ACBM-Rigid, ACBM-Direct (with BARS), and ACBM-Concept (with BARS)
with zero external dataset downloads.
"""
from __future__ import annotations

import numpy as np
import torch

from acbm_bars import ACBMModel, extract_uwave_descriptors


def make_heteroscedastic_stream(seed: int = 42, n_per_class: int = 80, length: int = 64):
    """Create 6 classes (3 tasks x 2 classes) with markedly different intra-class dispersion."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 4 * np.pi, length, dtype=np.float32)
    specs = [
        # (freq, base_amp, amp_sd, noise_sd)
        (0.5, 0.3, 0.03, 0.04),  # Class 0: low-variance posture
        (1.0, 0.6, 0.05, 0.05),  # Class 1: low-variance posture
        (2.0, 1.5, 0.35, 0.25),  # Class 2: high-variance periodic motion
        (2.8, 1.8, 0.40, 0.30),  # Class 3: high-variance periodic motion
        (0.8, 0.4, 0.04, 0.05),  # Class 4: low-variance posture
        (3.5, 2.2, 0.45, 0.35),  # Class 5: high-variance periodic motion
    ]
    xs, ys = [], []
    for cls, (freq, amp, amp_sd, noise_sd) in enumerate(specs):
        for _ in range(n_per_class):
            a = max(0.05, rng.normal(amp, amp_sd))
            phase = rng.uniform(0, 2 * np.pi)
            c0 = a * np.sin(freq * t + phase) + rng.normal(0, noise_sd, length)
            c1 = 0.7 * a * np.cos(freq * t + phase) + rng.normal(0, noise_sd, length)
            c2 = 0.2 * cls + rng.normal(0, noise_sd, length)
            xs.append(np.stack([c0, c1, c2], axis=-1))
            ys.append(cls)
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64)


def run_condition(name: str, mode: str, use_bars: bool, x_tr, d_tr, y_tr, x_te, d_te, y_te):
    torch.manual_seed(11)
    np.random.seed(11)
    model = ACBMModel(input_channels=3, hidden_dim=48, phys_dim=8, mode=mode, use_bars=use_bars)
    for task_classes in ([0, 1], [2, 3], [4, 5]):
        mask = np.isin(y_tr, task_classes)
        model.fit_task(x_tr[mask], d_tr[mask], y_tr[mask], encoder_epochs=10, proj_steps=80, cls_steps=200)
    preds = model.predict(x_te, d_te)
    recalls = [float(np.mean(preds[y_te == c] == c)) for c in range(6)]
    macro = 100.0 * float(np.mean(recalls))
    old_acc = 100.0 * float(np.mean(recalls[:4]))
    print(f"{name:14s} | Final Macro Acc: {macro:6.2f}% | Old-Class Acc: {old_acc:6.2f}%")


def main() -> None:
    x_tr, y_tr = make_heteroscedastic_stream(seed=42, n_per_class=80)
    x_te, y_te = make_heteroscedastic_stream(seed=99, n_per_class=40)
    d_tr = extract_uwave_descriptors(x_tr)
    d_te = extract_uwave_descriptors(x_te)

    run_condition("ACBM-Rigid", mode="direct", use_bars=False, x_tr=x_tr, d_tr=d_tr, y_tr=y_tr, x_te=x_te, d_te=d_te, y_te=y_te)
    run_condition("ACBM-Direct", mode="direct", use_bars=True, x_tr=x_tr, d_tr=d_tr, y_tr=y_tr, x_te=x_te, d_te=d_te, y_te=y_te)
    run_condition("ACBM-Concept", mode="concept", use_bars=True, x_tr=x_tr, d_tr=d_tr, y_tr=y_tr, x_te=x_te, d_te=d_te, y_te=y_te)


if __name__ == "__main__":
    main()

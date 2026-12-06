"""BARS: Bounded Anisotropic Replay with Shrinkage.

Implements O(D) per-class statistics, cosine nearest-source matching,
Empirical-Bayes diagonal variance shrinkage, bounded per-dimension anisotropic
scaling, and mean-normalized inverse-frequency class weighting.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Tuple

import numpy as np


@dataclass
class ClassStats:
    """Persistent O(D) per-class statistics (4*(D+1) bytes beyond centroid)."""

    centroid: np.ndarray  # shape (D,), float32
    variance: np.ndarray  # shape (D,), float32, ddof=0
    count: int            # int32


class BARSReplay:
    """Bounded Anisotropic Replay with Shrinkage (BARS) engine."""

    def __init__(
        self,
        kappa: float = 5.0,
        s_min: float = 0.5,
        s_max: float = 2.0,
        eps_v: float = 1e-3,
        use_variance_calibration: bool = True,
        use_class_balancing: bool = True,
    ) -> None:
        self.kappa = float(kappa)
        self.s_min = float(s_min)
        self.s_max = float(s_max)
        self.eps_v = float(eps_v)
        self.use_variance_calibration = bool(use_variance_calibration)
        self.use_class_balancing = bool(use_class_balancing)
        self.memory: Dict[int, ClassStats] = {}

    def record_task_stats(self, features: np.ndarray, labels: np.ndarray) -> None:
        """Persist per-class centroid, diagonal variance (ddof=0), and sample count."""
        z = np.asarray(features, dtype=np.float32)
        y = np.asarray(labels, dtype=np.int64)
        for cls in np.unique(y):
            cls_z = z[y == cls]
            mu = np.mean(cls_z, axis=0, dtype=np.float64).astype(np.float32)
            var = np.mean((cls_z - mu) ** 2, axis=0, dtype=np.float64).astype(np.float32)
            self.memory[int(cls)] = ClassStats(centroid=mu, variance=var, count=int(len(cls_z)))

    def _shrunk_stds(self) -> Dict[int, np.ndarray]:
        """Compute Empirical-Bayes shrunk per-dimension standard deviations."""
        all_vars = np.stack([st.variance for st in self.memory.values()], axis=0)
        pooled_var = np.mean(all_vars, axis=0)
        shrunk: Dict[int, np.ndarray] = {}
        for cls, st in self.memory.items():
            n_k = float(st.count)
            w = n_k / (n_k + self.kappa)
            v_hat = w * st.variance + (1.0 - w) * pooled_var
            shrunk[cls] = np.sqrt(np.maximum(v_hat, 1e-8)).astype(np.float32)
        return shrunk

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        denom = float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
        return float(np.dot(a, b) / denom)

    def match_source(self, old_class: int, new_classes: Iterable[int]) -> int:
        """Match old class to the nearest current-task class by cosine similarity."""
        mu_old = self.memory[old_class].centroid
        best_cls, best_sim = -1, -np.inf
        for k in new_classes:
            sim = self._cosine_similarity(mu_old, self.memory[int(k)].centroid)
            if sim > best_sim:
                best_sim, best_cls = sim, int(k)
        return best_cls

    def synthesize_old_classes(
        self,
        current_features: np.ndarray,
        current_labels: np.ndarray,
        old_classes: Iterable[int],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Synthesize transient calibrated pseudo-features for all previously seen classes."""
        z_cur = np.asarray(current_features, dtype=np.float32)
        y_cur = np.asarray(current_labels, dtype=np.int64)
        new_classes = sorted(int(c) for c in np.unique(y_cur))
        old_list = sorted(int(c) for c in old_classes)
        if not old_list:
            return np.empty((0, z_cur.shape[1]), dtype=np.float32), np.empty((0,), dtype=np.int64)

        shrunk_std = self._shrunk_stds() if self.use_variance_calibration else None
        pseudo_z_list, pseudo_y_list = [], []

        for c in old_list:
            src = self.match_source(c, new_classes)
            src_z = z_cur[y_cur == src]
            mu_src = self.memory[src].centroid
            mu_old = self.memory[c].centroid

            if self.use_variance_calibration and shrunk_std is not None:
                scale = np.clip(
                    shrunk_std[c] / (shrunk_std[src] + self.eps_v),
                    self.s_min,
                    self.s_max,
                ).astype(np.float32)
                synth = scale * (src_z - mu_src) + mu_old
            else:
                # ACBM-Rigid fallback: rigid centroid translation
                synth = (src_z - mu_src) + mu_old

            pseudo_z_list.append(synth.astype(np.float32))
            pseudo_y_list.append(np.full(len(synth), c, dtype=np.int64))

        return np.concatenate(pseudo_z_list, axis=0), np.concatenate(pseudo_y_list, axis=0)

    def compute_sample_weights(self, labels: np.ndarray) -> np.ndarray:
        """Compute mean-normalized inverse-frequency class weights."""
        y = np.asarray(labels, dtype=np.int64)
        if not self.use_class_balancing:
            return np.ones(len(y), dtype=np.float32)
        classes, counts = np.unique(y, return_counts=True)
        n_total = float(len(y))
        n_classes = float(len(classes))
        cls_weight = {int(c): n_total / (n_classes * float(cnt)) for c, cnt in zip(classes, counts)}
        return np.array([cls_weight[int(lbl)] for lbl in y], dtype=np.float32)

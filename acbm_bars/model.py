"""ACBM framework with frozen physical-neural joint space and built-in BARS replay.

Supports:
  - ACBM-Direct  (mode="direct",  use_bars=True)
  - ACBM-Concept (mode="concept", use_bars=True)
  - ACBM-Rigid   (mode="direct" or "concept", use_bars=False)
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .bars import BARSReplay

try:
    from ncps.torch import CfC
    HAS_NCPS = True
except ImportError:
    HAS_NCPS = False


class MeanPooledCfCEncoder(nn.Module):
    """Parameter-free uniform mean-pooled CfC temporal encoder."""

    def __init__(self, input_channels: int, hidden_dim: int = 48) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        if HAS_NCPS:
            self.rnn = CfC(input_channels, hidden_dim, batch_first=True)
        else:
            # Lightweight fallback only when ncps is unavailable
            self.rnn = nn.GRU(input_channels, hidden_dim, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq, _ = self.rnn(x)
        return seq.mean(dim=1)


def _cubic_corr_transform(v: torch.Tensor) -> torch.Tensor:
    """CI-CBM normalized cubic correlation transform (Appendix D.1)."""
    mean = v.mean(dim=0, keepdim=True)
    std = v.std(dim=0, unbiased=False, keepdim=True)
    z = torch.clamp((v - mean) / (std + 1e-5), -5.0, 5.0)
    r = z ** 3
    return r / (torch.norm(r, p=2, dim=0, keepdim=True) + 1e-6)


class ACBMModel:
    """Aligned Concept Bottleneck Model (ACBM) with built-in BARS replay."""

    def __init__(
        self,
        input_channels: int,
        hidden_dim: int = 48,
        phys_dim: int = 8,
        mode: str = "direct",
        use_bars: bool = True,
        use_class_balancing: bool = True,
        kappa: float = 5.0,
        s_min: float = 0.5,
        s_max: float = 2.0,
        beta: float = 1.0,
        l1_lambda: float = 7e-4,
        device: Optional[torch.device] = None,
    ) -> None:
        if mode not in ("direct", "concept"):
            raise ValueError(f"mode must be 'direct' or 'concept', got {mode!r}")
        self.input_channels = input_channels
        self.hidden_dim = hidden_dim
        self.phys_dim = phys_dim
        self.joint_dim = hidden_dim + phys_dim
        self.mode = mode
        self.beta = float(beta)
        self.l1_lambda = float(l1_lambda)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.encoder = MeanPooledCfCEncoder(input_channels, hidden_dim).to(self.device)
        self.bars = BARSReplay(
            kappa=kappa,
            s_min=s_min,
            s_max=s_max,
            use_variance_calibration=use_bars,
            use_class_balancing=use_bars and use_class_balancing,
        )

        # Frozen Task-1 normalization statistics
        self.in_mean: Optional[np.ndarray] = None
        self.in_std: Optional[np.ndarray] = None
        self.phys_mean: Optional[np.ndarray] = None
        self.phys_std: Optional[np.ndarray] = None

        # Incremental state
        self.seen_classes: List[int] = []
        self.class_to_idx: Dict[int, int] = {}
        self.phys_profiles: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        self.projector: Optional[nn.Linear] = None
        self.classifier: Optional[nn.Linear] = None

    def _normalize_inputs(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.in_mean) / (self.in_std + 1e-6)).astype(np.float32)

    def _normalize_phys(self, d: np.ndarray) -> np.ndarray:
        return np.clip((d - self.phys_mean) / (self.phys_std + 1e-3), -6.0, 6.0).astype(np.float32)

    @torch.no_grad()
    def extract_joint_features(self, x_raw: np.ndarray, d_raw: np.ndarray) -> np.ndarray:
        self.encoder.eval()
        x_norm = torch.from_numpy(self._normalize_inputs(x_raw)).to(self.device)
        feats = []
        for start in range(0, len(x_norm), 256):
            feats.append(self.encoder(x_norm[start : start + 256]).cpu().numpy())
        a = np.concatenate(feats, axis=0)
        d_norm = self._normalize_phys(d_raw)
        return np.concatenate([a, d_norm], axis=1).astype(np.float32)

    def _train_task1_encoder(
        self, x_raw: np.ndarray, y: np.ndarray, epochs: int = 12, lr: float = 1e-3, batch_size: int = 128
    ) -> None:
        self.in_mean = x_raw.mean(axis=(0, 1), keepdims=True).astype(np.float32)
        self.in_std = x_raw.std(axis=(0, 1), keepdims=True).astype(np.float32)

        classes = sorted(int(c) for c in np.unique(y))
        local_map = {c: idx for idx, c in enumerate(classes)}
        y_local = np.array([local_map[int(lbl)] for lbl in y], dtype=np.int64)

        x_t = torch.from_numpy(self._normalize_inputs(x_raw)).to(self.device)
        y_t = torch.from_numpy(y_local).to(self.device)
        temp_head = nn.Linear(self.hidden_dim, len(classes)).to(self.device)
        opt = torch.optim.Adam(list(self.encoder.parameters()) + list(temp_head.parameters()), lr=lr)

        self.encoder.train()
        for _ in range(epochs):
            perm = torch.randperm(len(x_t), device=self.device)
            for start in range(0, len(x_t), batch_size):
                idx = perm[start : start + batch_size]
                opt.zero_grad()
                logits = temp_head(self.encoder(x_t[idx]))
                loss = F.cross_entropy(logits, y_t[idx])
                loss.backward()
                opt.step()

        for p in self.encoder.parameters():
            p.requires_grad_(False)
        self.encoder.eval()

    def _compute_concept_targets(self, d_raw: np.ndarray) -> np.ndarray:
        blocks = []
        for cls in self.seen_classes:
            m_k, s_k = self.phys_profiles[cls]
            r = np.clip((d_raw - m_k) / (s_k + 1e-3), -8.0, 8.0)
            blocks.append(np.exp(-0.5 * (r ** 2)).astype(np.float32))
        return np.concatenate(blocks, axis=1)

    def _fit_concept_projector(self, z_real: np.ndarray, d_raw: np.ndarray, steps: int = 100, lr: float = 0.05) -> None:
        n_concepts = self.phys_dim * len(self.seen_classes)
        prev_proj = self.projector
        new_proj = nn.Linear(self.joint_dim, n_concepts, bias=False).to(self.device)

        z_t = torch.from_numpy(z_real).to(self.device)
        u_t = torch.from_numpy(self._compute_concept_targets(d_raw)).to(self.device)
        phi_u = _cubic_corr_transform(u_t)

        phi_t_old = None
        m_old = 0
        if prev_proj is not None:
            with torch.no_grad():
                t_old = torch.sigmoid(prev_proj(z_t))
                phi_t_old = _cubic_corr_transform(t_old)
                m_old = t_old.shape[1]

        opt = torch.optim.Adam(new_proj.parameters(), lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            s_t = torch.sigmoid(new_proj(z_t))
            phi_s = _cubic_corr_transform(s_t)
            loss = -torch.sum(phi_s * phi_u, dim=0).mean()
            if phi_t_old is not None and self.beta > 0.0:
                loss_kd = -torch.sum(phi_s[:, :m_old] * phi_t_old, dim=0).mean()
                loss = loss + self.beta * loss_kd
            loss.backward()
            opt.step()

        for p in new_proj.parameters():
            p.requires_grad_(False)
        new_proj.eval()
        self.projector = new_proj

    def _fit_linear_head(
        self, features: np.ndarray, labels: np.ndarray, weights: np.ndarray, steps: int = 300, lr: float = 0.05
    ) -> None:
        y_idx = np.array([self.class_to_idx[int(lbl)] for lbl in labels], dtype=np.int64)
        x_t = torch.from_numpy(features).to(self.device)
        y_t = torch.from_numpy(y_idx).to(self.device)
        w_t = torch.from_numpy(weights).to(self.device)

        head = nn.Linear(features.shape[1], len(self.seen_classes)).to(self.device)
        opt = torch.optim.Adam(head.parameters(), lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            ce = F.cross_entropy(head(x_t), y_t, reduction="none")
            loss = (w_t * ce).mean() + self.l1_lambda * torch.sum(torch.abs(head.weight))
            loss.backward()
            opt.step()

        head.eval()
        self.classifier = head

    def fit_task(
        self,
        x_raw: np.ndarray,
        d_raw: np.ndarray,
        y: np.ndarray,
        encoder_epochs: int = 12,
        proj_steps: int = 100,
        cls_steps: int = 300,
    ) -> None:
        """Incrementally learn a new disjoint task without storing raw historical windows."""
        is_first = len(self.seen_classes) == 0
        old_classes = list(self.seen_classes)
        new_classes = sorted(int(c) for c in np.unique(y))

        if is_first:
            self._train_task1_encoder(x_raw, y, epochs=encoder_epochs)
            self.phys_mean = d_raw.mean(axis=0).astype(np.float32)
            self.phys_std = d_raw.std(axis=0).astype(np.float32)

        for c in new_classes:
            if c not in self.class_to_idx:
                self.class_to_idx[c] = len(self.seen_classes)
                self.seen_classes.append(c)
            if self.mode == "concept":
                cls_d = d_raw[y == c]
                self.phys_profiles[c] = (
                    cls_d.mean(axis=0).astype(np.float32),
                    cls_d.std(axis=0).astype(np.float32),
                )

        z_real = self.extract_joint_features(x_raw, d_raw)
        self.bars.record_task_stats(z_real, y)

        if self.mode == "concept":
            self._fit_concept_projector(z_real, d_raw, steps=proj_steps)

        if old_classes:
            z_pseudo, y_pseudo = self.bars.synthesize_old_classes(z_real, y, old_classes)
            z_all = np.concatenate([z_real, z_pseudo], axis=0)
            y_all = np.concatenate([y.astype(np.int64), y_pseudo], axis=0)
        else:
            z_all, y_all = z_real, y.astype(np.int64)

        if self.mode == "concept":
            with torch.no_grad():
                cls_feats = torch.sigmoid(self.projector(torch.from_numpy(z_all).to(self.device))).cpu().numpy()
        else:
            cls_feats = z_all

        weights = self.bars.compute_sample_weights(y_all)
        self._fit_linear_head(cls_feats, y_all, weights, steps=cls_steps)

    @torch.no_grad()
    def predict(self, x_raw: np.ndarray, d_raw: np.ndarray) -> np.ndarray:
        z = self.extract_joint_features(x_raw, d_raw)
        z_t = torch.from_numpy(z).to(self.device)
        feats = torch.sigmoid(self.projector(z_t)) if self.mode == "concept" else z_t
        pred_idx = self.classifier(feats).argmax(dim=1).cpu().numpy()
        return np.array([self.seen_classes[int(i)] for i in pred_idx], dtype=np.int64)

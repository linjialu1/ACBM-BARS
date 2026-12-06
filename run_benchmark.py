"""Standalone benchmark reproduction runner for ACBM with BARS.

Evaluates ACBM-Rigid, BARS (w/o Bal.), ACBM-Direct, and ACBM-Concept on
UCI-HAR, WISDM-6, and UWaveGestureLibrary across the 8 paired streams.

Example:
    python run_benchmark.py --data-dir ./data --dataset uwave --methods ACBM-Rigid ACBM-Direct
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from acbm_bars import ACBMModel, extract_physical_descriptors
from acbm_bars.datasets import MODEL_SEEDS, ORDER_SEEDS, load_dataset, make_class_order
from acbm_bars.metrics import compute_cil_metrics

METHOD_CONFIGS = {
    "ACBM-Rigid": dict(mode="direct", use_bars=False, use_class_balancing=False),
    "BARS-noBal": dict(mode="direct", use_bars=True, use_class_balancing=False),
    "ACBM-Direct": dict(mode="direct", use_bars=True, use_class_balancing=True),
    "ACBM-Concept": dict(mode="concept", use_bars=True, use_class_balancing=True),
}


def run_single_stream(
    method_name: str,
    data: Dict[str, object],
    d_train: np.ndarray,
    d_test: np.ndarray,
    model_seed: int,
    order_seed: int,
    encoder_epochs: int = 12,
) -> Dict[str, float]:
    torch.manual_seed(model_seed)
    np.random.seed(model_seed)

    x_tr, y_tr = data["x_train"], data["y_train"]
    x_te, y_te = data["x_test"], data["y_test"]
    n_classes = len(data["classes"])
    task_splits = make_class_order(n_classes, order_seed, classes_per_task=2)

    cfg = METHOD_CONFIGS[method_name]
    model = ACBMModel(
        input_channels=int(x_tr.shape[2]),
        hidden_dim=48,
        phys_dim=8,
        **cfg,
    )

    per_task_recalls: List[Dict[int, float]] = []
    per_task_accs: List[List[float]] = []

    for t_idx, new_classes in enumerate(task_splits):
        mask = np.isin(y_tr, new_classes)
        model.fit_task(
            x_tr[mask], d_train[mask], y_tr[mask],
            encoder_epochs=encoder_epochs,
            proj_steps=100,
            cls_steps=300,
        )

        seen_classes = [c for grp in task_splits[: t_idx + 1] for c in grp]
        seen_mask = np.isin(y_te, seen_classes)
        preds = model.predict(x_te[seen_mask], d_test[seen_mask])
        y_seen = y_te[seen_mask]

        recalls = {c: float(np.mean(preds[y_seen == c] == c)) for c in seen_classes}
        per_task_recalls.append(recalls)

        task_accs = []
        for j in range(t_idx + 1):
            t_mask = np.isin(y_seen, task_splits[j])
            task_accs.append(float(np.mean(preds[t_mask] == y_seen[t_mask])))
        per_task_accs.append(task_accs)

    return compute_cil_metrics(task_splits, per_task_recalls, per_task_accs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone ACBM-BARS benchmark runner.")
    parser.add_argument("--data-dir", type=Path, default=Path("./data"), help="Directory containing datasets.")
    parser.add_argument("--dataset", type=str, default="uwave", choices=["uci_har", "wisdm", "uwave"])
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["ACBM-Rigid", "ACBM-Direct", "ACBM-Concept"],
        choices=list(METHOD_CONFIGS.keys()),
    )
    parser.add_argument("--n-streams", type=int, default=8, help="Number of paired streams (1..8).")
    parser.add_argument("--encoder-epochs", type=int, default=12)
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    data = load_dataset(args.dataset, args.data_dir)
    d_train = extract_physical_descriptors(data["x_train"], str(data["descriptor_key"]))
    d_test = extract_physical_descriptors(data["x_test"], str(data["descriptor_key"]))

    summary = {}
    for method in args.methods:
        runs = []
        for m_seed, o_seed in zip(MODEL_SEEDS[: args.n_streams], ORDER_SEEDS[: args.n_streams]):
            runs.append(run_single_stream(method, data, d_train, d_test, m_seed, o_seed, args.encoder_epochs))
        macro = [r["final_macro_acc"] for r in runs]
        old_a = [r["old_class_acc"] for r in runs]
        ft = [r["F_T"] for r in runs]
        ddof = 1 if len(runs) > 1 else 0
        summary[method] = {
            "n_streams": len(runs),
            "macro_mean": float(np.mean(macro)),
            "macro_sd": float(np.std(macro, ddof=ddof)),
            "old_mean": float(np.mean(old_a)),
            "F_T_mean": float(np.mean(ft)),
            "per_stream": runs,
        }
        print(
            f"{args.dataset:7s} | {method:13s} | "
            f"Macro: {np.mean(macro):6.2f} +/- {np.std(macro, ddof=ddof):4.2f}% | "
            f"Old: {np.mean(old_a):6.2f}% | F_T: {np.mean(ft):5.2f} pp"
        )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

"""Continual-learning evaluation metrics (macro accuracy, A_T, F_T, class forgetting)."""
from __future__ import annotations

from typing import Dict, List

import numpy as np


def compute_cil_metrics(
    task_splits: List[List[int]],
    per_task_class_recalls: List[Dict[int, float]],
    per_task_subset_accs: List[List[float]],
) -> Dict[str, float]:
    """Compute final macro accuracy, old/new accuracy, A_T, F_T, and class-average forgetting."""
    t_count = len(task_splits)
    final_recalls = per_task_class_recalls[-1]
    all_classes = [c for grp in task_splits for c in grp]
    old_classes = [c for grp in task_splits[:-1] for c in grp]
    new_classes = list(task_splits[-1])

    final_macro = 100.0 * float(np.mean([final_recalls[c] for c in all_classes]))
    old_macro = 100.0 * float(np.mean([final_recalls[c] for c in old_classes])) if old_classes else float("nan")
    new_macro = 100.0 * float(np.mean([final_recalls[c] for c in new_classes]))

    a_t = 100.0 * float(np.mean(per_task_subset_accs[-1]))

    task_fgts = []
    for j in range(t_count - 1):
        best_prev = max(per_task_subset_accs[i][j] for i in range(j, t_count - 1))
        task_fgts.append(best_prev - per_task_subset_accs[-1][j])
    f_t = 100.0 * float(np.mean(task_fgts)) if task_fgts else 0.0

    cls_fgts = []
    for t_idx, grp in enumerate(task_splits[:-1]):
        for c in grp:
            best_prev = max(per_task_class_recalls[i][c] for i in range(t_idx, t_count - 1))
            cls_fgts.append(best_prev - final_recalls[c])
    class_fgt = 100.0 * float(np.mean(cls_fgts)) if cls_fgts else 0.0

    return {
        "final_macro_acc": final_macro,
        "old_class_acc": old_macro,
        "new_class_acc": new_macro,
        "A_T": a_t,
        "F_T": f_t,
        "class_forgetting": class_fgt,
    }

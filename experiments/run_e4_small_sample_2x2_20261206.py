"""E4: Small-sample subsampling 2x2 factorial curve on UCI-HAR & WISDM-6.

Tests whether the UWave small-sample finding (L1 overfitting vs Ridge advantage
at 12 samples/class) generalizes across datasets by nested stratified subsampling
of UCI-HAR and WISDM-6 training splits to n_per_class in {12, 30, 100}, paired
with read-only Full results from acbm_mean_factorial_2x2_20261203.

Runs TWO decoupled views:
  1. Full-Pipeline: retrains Task-1 mean CfC-48 encoder on subsampled Task-1
     training rows (fixed 12 epochs for n<=30; validation early stopping for n=100)
     + 2x2 heads {FeTrIL-CfC, Joint56-Ridge, CfC48-L1, ACBM-Direct}.
  2. Readout-Only: reuses full-data frozen Task-1 mean CfC-48 encoder from
     acbm_mean_three_datasets_20261203, subsampling only readout/centroid training.

Strictly two-phase: Phase 1 seals all models without opening test data; Phase 2
evaluates official test sets once, computes unified Holm + exact Wilcoxon stats,
and generates small_sample_2x2_curve.png.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "2"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / ".local_packages"), str(ROOT), str(ROOT / "src")]
sys.dont_write_bytecode = True

import numpy as np

np.linalg.lstsq(np.eye(1), np.ones(1), rcond=None)

import copy
import csv
import hashlib
import importlib.util
import itertools
import json
import math
import time
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import rankdata, t as student_t, ttest_1samp

from src.trunk import run_acbm_mean_three_datasets_20261203 as shared
from src.trunk.acbm_model import build_classifier

BASE_FULL = ROOT / "experiments/baselines/acbm_mean_three_datasets_20261203"
BASE_FAC = ROOT / "experiments/baselines/acbm_mean_factorial_2x2_20261203"
EVAL_SCRIPT = ROOT / "experiments/baselines/tscil_eight_method_qiao_extension_v1/evaluate_eight_methods_v1.py"
OUT = ROOT / "experiments/sensitivity/small_sample_head_2x2_curve_20261204"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATASETS = ["uci_har", "wisdm_local_6class"]
DS_LABELS = {"uci_har": "UCI-HAR", "wisdm_local_6class": "WISDM-6"}
N_GRID = [12, 30, 100]
VIEWS = ["Full-Pipeline", "Readout-Only"]
CORNERS = ["FeTrIL-CfC", "Joint56-Ridge", "CfC48-L1", "ACBM-Direct"]
FAC_NAME_MAP = {
    "FeTrIL-CfC": "FeTrIL-CfC-mean",
    "Joint56-Ridge": "Joint56-Ridge-mean",
    "CfC48-L1": "CfC48-L1-mean",
    "ACBM-Direct": "ACBM-mean-no-cbm",
}


def read_json(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def write_json(p: Path, data) -> None:
    def clean(v):
        if isinstance(v, dict):
            return {str(k): clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [clean(x) for x in v]
        if isinstance(v, np.ndarray):
            return clean(v.tolist())
        if isinstance(v, np.generic):
            return clean(v.item())
        if isinstance(v, float) and not math.isfinite(v):
            return None
        return v

    shared.write_json(Path(p), clean(data))


def write_csv(p: Path, rows: list[dict]) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        p.write_text("", encoding="utf-8-sig")
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with p.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_protected() -> dict[str, str]:
    paths: list[Path] = [
        ROOT / "src/trunk/acbm_model.py",
        ROOT / "src/trunk/descriptors.py",
        ROOT / "src/trunk/run_acbm_mean_three_datasets_20261203.py",
        ROOT / "src/trunk/run_acbm_mean_factorial_2x2_20261203.py",
        EVAL_SCRIPT,
    ]
    for folder in (BASE_FULL, BASE_FAC):
        if folder.exists():
            paths.extend(p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    return {str(p.relative_to(ROOT)): sha256_file(p) for p in sorted(set(paths))}


def load_evaluator():
    spec = importlib.util.spec_from_file_location("e4_eval_v1", EVAL_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def exact_wilcoxon(diff: np.ndarray) -> float:
    d = np.asarray(diff, dtype=np.float64)
    d = d[np.abs(d) > 1e-12]
    if len(d) == 0:
        return 1.0
    ranks = rankdata(np.abs(d))
    center = ranks.sum() / 2.0
    observed = abs(ranks[d > 0].sum() - center)
    vals = [sum(r for r, s in zip(ranks, signs) if s) for signs in itertools.product((0, 1), repeat=len(d))]
    return float(np.mean(np.abs(np.asarray(vals) - center) >= observed - 1e-12))


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    out = [1.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[idx]))
        prev = max(prev, val)
        out[int(idx)] = prev
    return out


def paired_summary(a: list[float], b: list[float], scale: float = 100.0) -> dict:
    diff = (np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)) * scale
    mean = float(diff.mean())
    sd = float(diff.std(ddof=1))
    if sd == 0.0:
        ci_l, ci_h, tp = mean, mean, (1.0 if mean == 0.0 else 0.0)
    else:
        half = float(student_t.ppf(0.975, df=len(diff) - 1)) * sd / math.sqrt(len(diff))
        ci_l, ci_h = mean - half, mean + half
        tp = float(ttest_1samp(diff, 0.0).pvalue)
    return {
        "mean_diff": mean,
        "ci95_low": ci_l,
        "ci95_high": ci_h,
        "t_p_raw": tp,
        "wilcoxon_p": exact_wilcoxon(diff),
    }


def nested_subsample(train_pool: np.ndarray, y: np.ndarray, classes: list[int], run: int) -> dict[int, np.ndarray]:
    # Nested deterministic stratified subsampling: 12 subset of 30 subset of 100
    per_cls = {}
    max_n = max(N_GRID)
    for c in sorted(classes):
        opts = np.sort(train_pool[y[train_pool] == c])
        assert len(opts) >= max_n, f"Class {c} has only {len(opts)} < {max_n}"
        rng = np.random.default_rng(9000 + run * 100 + int(c))
        per_cls[int(c)] = rng.choice(opts, size=max_n, replace=False)
    return {n: np.sort(np.concatenate([per_cls[int(c)][:n] for c in sorted(classes)])) for n in N_GRID}


def fit_ridge(x: np.ndarray, y_local: np.ndarray, n_classes: int, lam: float = 0.1) -> np.ndarray:
    zz = np.concatenate([x.astype(np.float64), np.ones((len(x), 1), dtype=np.float64)], axis=1)
    targets = np.eye(n_classes, dtype=np.float64)[y_local]
    reg = np.eye(zz.shape[1], dtype=np.float64) * lam
    reg[-1, -1] = 0.0
    return np.linalg.solve(zz.T @ zz + reg, zz.T @ targets).astype(np.float32)


def ridge_logits(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    zz = np.concatenate([x.astype(np.float32), np.ones((len(x), 1), dtype=np.float32)], axis=1)
    return zz @ w


def macro_acc(logits: np.ndarray, y_true: np.ndarray, seen: list[int]) -> float:
    pred = np.asarray(seen, dtype=np.int64)[logits.argmax(axis=1)]
    recalls = [float(np.mean(pred[y_true == c] == c)) for c in seen if np.any(y_true == c)]
    return float(np.mean(recalls))


def fit_4_corners(pipe, cfg, tasks, order, task_joint, y, seed):
    results = {}
    for corner in CORNERS:
        pipe.b.set_seed(seed)
        use_56 = corner in ("Joint56-Ridge", "ACBM-Direct")
        is_ridge = corner in ("FeTrIL-CfC", "Joint56-Ridge")
        centers: dict[int, np.ndarray] = {}
        final_head = None
        for ti, new_cls in enumerate(tasks, 1):
            seen = order[: 2 * ti]
            old = seen[:-2]
            ids, joint_ti = task_joint[ti]
            feats = joint_ti if use_56 else joint_ti[:, :48]
            current = {int(c): feats[y[ids] == c].mean(0) for c in new_cls}
            parts = [feats]
            labels = [y[ids]]
            for c in old:
                src_cls = max(
                    new_cls,
                    key=lambda k: float(
                        np.dot(centers[c], current[k])
                        / (np.linalg.norm(centers[c]) * np.linalg.norm(current[k]) + 1e-8)
                    ),
                )
                src = feats[y[ids] == src_cls]
                parts.append((src - current[src_cls] + centers[c]).astype(np.float32))
                labels.append(np.full(len(src), c, dtype=np.int64))
            centers.update(current)
            all_x = np.concatenate(parts, axis=0)
            all_y = np.concatenate(labels, axis=0)
            y_loc = pipe.cbm.seen_index(all_y, seen)
            if is_ridge:
                final_head = {"ridge": fit_ridge(all_x, y_loc, len(seen), lam=0.1), "seen": seen}
            else:
                clf = pipe.cbm.fit_sparse_classifier(all_x, y_loc, cfg, DEVICE)
                final_head = {"classifier": clf.state_dict(), "seen": seen}
        results[corner] = final_head
    return results


def prepare() -> dict:
    if (OUT / "protocol_locked.json").exists():
        return read_json(OUT / "protocol_locked.json")
    parent = read_json(BASE_FAC / "protocol_locked.json")
    split_map = {"uci_har": "uci_har", "wisdm_local_6class": "wisdm"}
    split_paths = {d: str(shared.SPLIT_DIR / f"{split_map[d]}_fixed_split.npz") for d in DATASETS}
    split_sha256 = {d: sha256_file(Path(p)) for d, p in split_paths.items()}
    protocol = {
        "protocol_id": "E4-small-sample-head-2x2-curve-20261204",
        "status": "LOCKED_BEFORE_TRAINING",
        "locked_unix": time.time(),
        "parent_protocol": str(BASE_FAC / "protocol_locked.json"),
        "datasets": {d: parent["datasets"][d] for d in DATASETS},
        "class_incremental_setup": parent["class_incremental_setup"],
        "model_seeds": shared.MODEL_SEEDS,
        "order_seeds": shared.ORDER_SEEDS,
        "split_paths": split_paths,
        "split_sha256": split_sha256,
        "n_per_class_grid": N_GRID,
        "views": VIEWS,
        "corners": CORNERS,
        "subsampling_rule": "nested deterministic stratified sampling (12 subset 30 subset 100) via rng(9000 + run*100 + cls); validation and test untouched",
        "full_pipeline_epoch_policy": "fixed 12 epochs for n_per_class <= 30 (matching UWave small-sample rule); validation early stopping (max 12) for n_per_class == 100",
        "source_runner_sha256": sha256_file(Path(__file__)),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "protected_before.json", snapshot_protected())
    write_json(OUT / "protocol_locked.json", protocol)
    (OUT / "protocol_locked.json.sha256").write_text(
        f"{sha256_file(OUT / 'protocol_locked.json')}  protocol_locked.json\n", encoding="ascii"
    )
    print("[E4] Protocol locked.", flush=True)
    return protocol


def train_all(protocol: dict) -> None:
    if (OUT / "training_complete.json").exists():
        print("[E4] Phase 1 already sealed.", flush=True)
        return

    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    pipe = shared.load_pipeline()
    pipe.b.SequenceClassifier = shared.mean_model_class()
    cfg = dict(pipe.cbm.CONFIG)
    cfg["classifier_epochs"] = 300

    total_groups = 0
    for dataset in DATASETS:
        raw, y, names, adapter = shared.load_train_data(dataset)
        split = np.load(protocol["split_paths"][dataset])
        train_pool = split["train"].astype(np.int64)
        val_pool = split["validation"].astype(np.int64)
        sig_all = shared.describe(adapter, raw)[0]

        for run in range(1, 9):
            src_dir = BASE_FULL / "training" / dataset / f"run_{run:02d}"
            manifest = read_json(src_dir / "run_manifest.json")
            seed = int(manifest["model_seed"])
            order = list(manifest["class_order"])
            tasks = [list(t) for t in manifest["tasks"]]
            sub_pools = nested_subsample(train_pool, y, order, run)

            # Full-data encoder for Readout-Only view
            ck_full = torch.load(src_dir / "ACBM-CfC-full_task1.pt", map_location="cpu", weights_only=False)
            mu_full = np.asarray(manifest["input_mean_task1"], dtype=np.float64).reshape(1, 1, -1)
            sd_full = np.asarray(manifest["input_denom_task1"], dtype=np.float64).reshape(1, 1, -1)
            x_full = ((raw - mu_full) / sd_full).astype(np.float32)
            stats_full = ck_full["signal_stats"]
            enc_full = build_classifier("CfC", raw.shape[-1], 48, len(names)).to(DEVICE)
            enc_full.load_state_dict(ck_full["encoder"], strict=True)
            enc_full.eval()

            for n_pc in N_GRID:
                sub_tr = sub_pools[n_pc]

                # View 2: Readout-Only
                dest_ro = OUT / "training" / "Readout-Only" / dataset / f"n{n_pc}" / f"run_{run:02d}"
                if not (dest_ro / "sealed.json").exists():
                    dest_ro.mkdir(parents=True, exist_ok=True)
                    task_joint_ro = {}
                    for ti, new_cls in enumerate(tasks, 1):
                        ids = sub_tr[np.isin(y[sub_tr], new_cls)]
                        lat = pipe.extract_cfc_latent(enc_full, x_full, ids, DEVICE)
                        s_norm = np.clip((sig_all[ids] - stats_full[0]) / (stats_full[1] + 1e-6), -6.0, 6.0).astype(np.float32)
                        task_joint_ro[ti] = (ids, np.concatenate([lat, s_norm], axis=1).astype(np.float32))
                    heads = fit_4_corners(pipe, cfg, tasks, order, task_joint_ro, y, seed)
                    torch.save(
                        {
                            "encoder": ck_full["encoder"],
                            "input_mean": mu_full.ravel().tolist(),
                            "input_denom": sd_full.ravel().tolist(),
                            "signal_stats": stats_full,
                            "heads": heads,
                            "seed": seed,
                        },
                        dest_ro / "bundle.pt",
                    )
                    write_json(dest_ro / "sealed.json", {"status": "SEALED", "view": "Readout-Only", "n_per_class": n_pc, "test_read": False})
                total_groups += 1

                # View 1: Full-Pipeline (retrain Task-1 mean CfC-48 on subsampled Task-1)
                dest_fp = OUT / "training" / "Full-Pipeline" / dataset / f"n{n_pc}" / f"run_{run:02d}"
                if not (dest_fp / "sealed.json").exists():
                    dest_fp.mkdir(parents=True, exist_ok=True)
                    ids1 = sub_tr[np.isin(y[sub_tr], tasks[0])]
                    val1 = val_pool[np.isin(y[val_pool], tasks[0])]
                    mu_sub = raw[ids1].astype(np.float64).mean((0, 1), keepdims=True)
                    sd_sub = raw[ids1].astype(np.float64).std((0, 1), keepdims=True) + 1e-6
                    x_sub = ((raw - mu_sub) / sd_sub).astype(np.float32)
                    stats_sub = (sig_all[ids1].mean(0), sig_all[ids1].std(0) + 1e-3)

                    pipe.b.set_seed(seed)
                    pipe.EARLY_STOPPING = n_pc > 30
                    enc_sub = build_classifier("CfC", raw.shape[-1], 48, len(names)).to(DEVICE)
                    assert not any("attention" in k for k in enc_sub.state_dict())
                    opt = torch.optim.Adam(enc_sub.parameters(), lr=pipe.LR)
                    pipe.train_cfctask(enc_sub, opt, x_sub, y, ids1, val1, tasks[0], DEVICE, seed + 100_000)
                    enc_sub.eval()

                    task_joint_fp = {}
                    for ti, new_cls in enumerate(tasks, 1):
                        ids = sub_tr[np.isin(y[sub_tr], new_cls)]
                        lat = pipe.extract_cfc_latent(enc_sub, x_sub, ids, DEVICE)
                        s_norm = np.clip((sig_all[ids] - stats_sub[0]) / (stats_sub[1] + 1e-6), -6.0, 6.0).astype(np.float32)
                        task_joint_fp[ti] = (ids, np.concatenate([lat, s_norm], axis=1).astype(np.float32))
                    heads_fp = fit_4_corners(pipe, cfg, tasks, order, task_joint_fp, y, seed)
                    torch.save(
                        {
                            "encoder": {k: v.detach().cpu() for k, v in enc_sub.state_dict().items()},
                            "input_mean": mu_sub.ravel().tolist(),
                            "input_denom": sd_sub.ravel().tolist(),
                            "signal_stats": stats_sub,
                            "heads": heads_fp,
                            "seed": seed,
                        },
                        dest_fp / "bundle.pt",
                    )
                    write_json(dest_fp / "sealed.json", {"status": "SEALED", "view": "Full-Pipeline", "n_per_class": n_pc, "test_read": False})
                    del enc_sub
                total_groups += 1
            del enc_full
        print(f"[E4] Phase 1 sealed dataset={dataset} ({total_groups} groups)", flush=True)

    write_json(
        OUT / "training_complete.json",
        {"status": "SEALED", "total_groups": total_groups, "test_read": False, "completed_unix": time.time()},
    )
    print(f"[E4] Phase 1 COMPLETE: {total_groups} groups sealed, test_read=false.", flush=True)


def evaluate_all(protocol: dict) -> None:
    tc = read_json(OUT / "training_complete.json")
    assert tc["test_read"] is False
    if (OUT / "evaluation_manifest.json").exists():
        print("[E4] Phase 2 already complete.", flush=True)
        return

    e = load_evaluator()
    pipe = shared.load_pipeline()
    pipe.b.SequenceClassifier = shared.mean_model_class()

    fac_runs = read_json(BASE_FAC / "run_summaries.json")
    fac_idx = {(r["method"], r["dataset"], int(r["run_index"])): float(r["final_all_seen_class_macro_accuracy"]) for r in fac_runs}

    rows: list[dict] = []
    for dataset in DATASETS:
        raw_te, y_te = e.load_test_data(dataset)
        adapter = {"uci_har": "uci_har", "wisdm_local_6class": "wisdm"}[dataset]
        sig_te = shared.describe(adapter, raw_te)[0]
        n_classes = int(protocol["datasets"][dataset]["classes"])

        for view in VIEWS:
            for n_pc in N_GRID:
                for run in range(1, 9):
                    bundle = torch.load(
                        OUT / "training" / view / dataset / f"n{n_pc}" / f"run_{run:02d}" / "bundle.pt",
                        map_location="cpu",
                        weights_only=False,
                    )
                    mu = np.asarray(bundle["input_mean"], dtype=np.float64).reshape(1, 1, -1)
                    sd = np.asarray(bundle["input_denom"], dtype=np.float64).reshape(1, 1, -1)
                    x_te = ((raw_te - mu) / sd).astype(np.float32)
                    stats = bundle["signal_stats"]
                    s_norm = np.clip((sig_te - stats[0]) / (stats[1] + 1e-6), -6.0, 6.0).astype(np.float32)

                    enc = build_classifier("CfC", raw_te.shape[-1], 48, n_classes).to(DEVICE)
                    enc.load_state_dict(bundle["encoder"], strict=True)
                    enc.eval()
                    lat = pipe.extract_cfc_latent(enc, x_te, np.arange(len(x_te), dtype=np.int64), DEVICE)
                    joint_te = np.concatenate([lat, s_norm], axis=1).astype(np.float32)
                    del enc

                    for corner in CORNERS:
                        h = bundle["heads"][corner]
                        seen = list(h["seen"])
                        feats = joint_te if corner in ("Joint56-Ridge", "ACBM-Direct") else joint_te[:, :48]
                        if "ridge" in h:
                            logits = ridge_logits(feats, h["ridge"])
                        else:
                            clf = torch.nn.Linear(feats.shape[1], len(seen)).to(DEVICE)
                            clf.load_state_dict(h["classifier"], strict=True)
                            clf.eval()
                            with torch.no_grad():
                                logits = clf(torch.from_numpy(feats).to(DEVICE)).cpu().numpy().astype(np.float32)
                        acc = macro_acc(logits, y_te, seen)
                        rows.append(
                            {
                                "view": view,
                                "dataset": dataset,
                                "n_per_class": str(n_pc),
                                "corner": corner,
                                "run_index": run,
                                "final_macro_acc": acc,
                            }
                        )
            # Append Full read-only reference for this dataset & view
            for run in range(1, 9):
                for corner in CORNERS:
                    rows.append(
                        {
                            "view": view,
                            "dataset": dataset,
                            "n_per_class": "Full",
                            "corner": corner,
                            "run_index": run,
                            "final_macro_acc": fac_idx[(FAC_NAME_MAP[corner], dataset, run)],
                        }
                    )

    write_csv(OUT / "run_metrics.csv", rows)

    # Paired contrasts: (ACBM-Direct - Joint56-Ridge) & (CfC48-L1 - FeTrIL-CfC) per (view, dataset), k=8 Holm family
    idx = {(r["view"], r["dataset"], r["n_per_class"], r["corner"], int(r["run_index"])): float(r["final_macro_acc"]) for r in rows}
    contrasts = []
    n_labels = ["12", "30", "100", "Full"]
    for view in VIEWS:
        for ds in DATASETS:
            fam = []
            for nl in n_labels:
                for name, c1, c2 in [
                    ("L1-Ridge@56d (ACBM-Direct - Joint56-Ridge)", "ACBM-Direct", "Joint56-Ridge"),
                    ("L1-Ridge@48d (CfC48-L1 - FeTrIL-CfC)", "CfC48-L1", "FeTrIL-CfC"),
                ]:
                    a = [idx[(view, ds, nl, c1, r)] for r in range(1, 9)]
                    b = [idx[(view, ds, nl, c2, r)] for r in range(1, 9)]
                    fam.append({"view": view, "dataset": ds, "n_per_class": nl, "contrast": name, **paired_summary(a, b)})
            hps = holm_adjust([x["t_p_raw"] for x in fam])
            for x, hp in zip(fam, hps):
                x["t_p_holm"] = hp
                x["holm_family_k"] = len(fam)
                contrasts.append(x)
    write_csv(OUT / "paired_contrasts.csv", contrasts)

    # Plot small_sample_2x2_curve.png (2x2: Full-Pipeline & Readout-Only x UCI-HAR & WISDM-6)
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.2), dpi=220)
    styles = {
        "ACBM-Direct": ("#d62728", "o", "-", 2.2),
        "Joint56-Ridge": ("#1f77b4", "D", "-.", 2.0),
        "CfC48-L1": ("#ff7f0e", "^", "--", 1.7),
        "FeTrIL-CfC": ("#2ca02c", "s", ":", 1.7),
    }
    xs = np.arange(len(n_labels))
    for vi, view in enumerate(VIEWS):
        for di, ds in enumerate(DATASETS):
            ax = axes[vi, di]
            for corner in CORNERS:
                c, mk, ls, lw = styles[corner]
                means, sds = [], []
                for nl in n_labels:
                    vals = [100.0 * idx[(view, ds, nl, corner, r)] for r in range(1, 9)]
                    means.append(np.mean(vals))
                    sds.append(np.std(vals, ddof=1))
                means, sds = np.asarray(means), np.asarray(sds)
                ax.plot(xs, means, label=corner, color=c, marker=mk, ls=ls, lw=lw, ms=5.5)
                ax.fill_between(xs, means - sds, means + sds, color=c, alpha=0.12, lw=0)
            ax.set_xticks(xs)
            ax.set_xticklabels(["12/cls", "30/cls", "100/cls", "Full"], fontsize=10)
            ax.set_ylabel("Macro Accuracy (%)", fontsize=10.5)
            ax.set_title(f"{DS_LABELS[ds]} — {view}", fontsize=11.5, fontweight="bold")
            ax.grid(alpha=0.3, lw=0.6)
            if vi == 0 and di == 0:
                ax.legend(fontsize=8.8, framealpha=0.92, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "small_sample_2x2_curve.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    before = read_json(OUT / "protected_before.json")
    changed = [p for p, h in before.items() if not (ROOT / p).is_file() or sha256_file(ROOT / p) != h]
    write_json(OUT / "protected_verification.json", {"passed": not changed, "files": len(before), "changed": changed})
    assert not changed, f"Protected files modified: {changed}"

    lines = [
        "# E4 小样本下采样 2×2 曲线实验报告（UCI-HAR & WISDM-6）",
        "",
        "状态：Full-Pipeline 与 Readout-Only 双视角、n_per_class ∈ {12, 30, 100} × 8 配对运行全部封存并完成单次测试评估；Full 参照只读复用 `acbm_mean_factorial_2x2_20261203`；受保护文件校验通过。",
        "",
        "## 1. 样本量 × 2×2 四角点宏准确率（%，n=8 均值 ± 样本 SD）",
        "",
        "| 视角 | 数据集 | 每类样本数 | FeTrIL-CfC (48d+R) | Joint56-Ridge (56d+R) | CfC48-L1 (48d+L1) | ACBM-Direct (56d+L1) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for view in VIEWS:
        for ds in DATASETS:
            for nl in n_labels:
                cells = []
                for c in CORNERS:
                    vals = [100.0 * idx[(view, ds, nl, c, r)] for r in range(1, 9)]
                    cells.append(f"{np.mean(vals):.2f} ± {np.std(vals, ddof=1):.2f}")
                lines.append(f"| {view} | {DS_LABELS[ds]} | {nl} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## 2. L1 − Ridge 配对差值（个百分点，每视角×每数据集 k=8 统一 Holm 族 + 精确 Wilcoxon）",
        "",
        "| 视角 | 数据集 | 每类样本数 | 对照 | 均值差 (pp) | 95% 区间 (pp) | 原始 p | k=8 Holm p | Wilcoxon p |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for x in contrasts:
        lines.append(
            f"| {x['view']} | {DS_LABELS[x['dataset']]} | {x['n_per_class']} | {x['contrast']} | "
            f"{x['mean_diff']:+.2f} | [{x['ci95_low']:+.2f}, {x['ci95_high']:+.2f}] | "
            f"{x['t_p_raw']:.4g} | {x['t_p_holm']:.4g} | {x['wilcoxon_p']:.4g} |"
        )
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(OUT / "evaluation_manifest.json", {"status": "COMPLETE", "completed_unix": time.time()})
    print("[E4] Phase 2 COMPLETE. REPORT.md & small_sample_2x2_curve.png written.", flush=True)


if __name__ == "__main__":
    proto = prepare()
    train_all(proto)
    evaluate_all(proto)

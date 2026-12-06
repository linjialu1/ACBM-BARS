"""E6: Validation-only hyperparameter sensitivity sweep under frozen mean CfC-48.

Three 1D sensitivity sweeps across all 3 datasets x 8 paired runs, reusing frozen
Task-1 mean CfC-48 encoders read-only from acbm_mean_three_datasets_20261203:
  1. lambda sweep on ACBM-Direct & ACBM-Concept: {1e-4, 3e-4, 7e-4, 1.5e-3, 3e-3}
  2. beta sweep on ACBM-Concept: {0.0, 0.25, 0.5, 1.0, 2.0} (accuracy + Task-1 drift MAE)
  3. lambda_ridge sweep on Joint56-Ridge & FeTrIL-CfC: {0.01, 0.1, 1.0, 10.0}

Strict test isolation:
  - Phase 1 fits all sweep models AND computes all validation metrics, then seals
    val_selection_sealed.json and training_complete.json (test_read=false).
  - Phase 2 performs ONE read-only pass on the official test splits to report
    val-vs-test sensitivity curves (lambda_sensitivity.png, beta_tradeoff_sensitivity.png).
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
import json
import math
import time
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.trunk import run_acbm_mean_three_datasets_20261203 as shared
from src.trunk.acbm_model import build_classifier

BASE_FULL = ROOT / "experiments/baselines/acbm_mean_three_datasets_20261203"
EVAL_SCRIPT = ROOT / "experiments/baselines/tscil_eight_method_qiao_extension_v1/evaluate_eight_methods_v1.py"
OUT = ROOT / "experiments/sensitivity/hyperparam_val_sweep_20261204"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATASETS = ["uci_har", "wisdm_local_6class", "uwave"]
DS_LABELS = {"uci_har": "UCI-HAR", "wisdm_local_6class": "WISDM-6", "uwave": "UWave"}
LAMBDA_GRID = [1e-4, 3e-4, 7e-4, 1.5e-3, 3e-3]
BETA_GRID = [0.0, 0.25, 0.5, 1.0, 2.0]
RIDGE_GRID = [0.01, 0.1, 1.0, 10.0]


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
        EVAL_SCRIPT,
    ]
    if BASE_FULL.exists():
        paths.extend(p for p in BASE_FULL.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    return {str(p.relative_to(ROOT)): sha256_file(p) for p in sorted(set(paths))}


def load_evaluator():
    spec = importlib.util.spec_from_file_location("e6_eval_v1", EVAL_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def fit_ridge(x: np.ndarray, y_local: np.ndarray, n_classes: int, lam: float) -> np.ndarray:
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


def shift_pseudo(feats, y_cur, new_cls, old_cls, centers):
    current = {int(c): feats[y_cur == c].mean(0) for c in new_cls}
    parts = [feats]
    labels = [y_cur.copy()]
    for c in old_cls:
        src_cls = max(
            new_cls,
            key=lambda k: float(
                np.dot(centers[c], current[k])
                / (np.linalg.norm(centers[c]) * np.linalg.norm(current[k]) + 1e-8)
            ),
        )
        src = feats[y_cur == src_cls]
        parts.append((src - current[src_cls] + centers[c]).astype(np.float32))
        labels.append(np.full(len(src), c, dtype=np.int64))
    centers.update(current)
    return np.concatenate(parts, axis=0), np.concatenate(labels, axis=0)


def prepare() -> dict:
    if (OUT / "protocol_locked.json").exists():
        return read_json(OUT / "protocol_locked.json")
    parent = read_json(BASE_FULL / "protocol_locked.json")
    split_map = {"uci_har": "uci_har", "wisdm_local_6class": "wisdm", "uwave": "uwave"}
    split_paths = {d: str(shared.SPLIT_DIR / f"{split_map[d]}_fixed_split.npz") for d in DATASETS}
    split_sha256 = {d: sha256_file(Path(p)) for d, p in split_paths.items()}
    protocol = {
        "protocol_id": "E6-hyperparam-val-sweep-20261204",
        "status": "LOCKED_BEFORE_TRAINING",
        "locked_unix": time.time(),
        "parent_protocol": str(BASE_FULL / "protocol_locked.json"),
        "datasets": parent["datasets"],
        "class_incremental_setup": parent["class_incremental_setup"],
        "model_seeds": shared.MODEL_SEEDS,
        "order_seeds": shared.ORDER_SEEDS,
        "split_paths": split_paths,
        "split_sha256": split_sha256,
        "lambda_grid": LAMBDA_GRID,
        "beta_grid": BETA_GRID,
        "ridge_grid": RIDGE_GRID,
        "selection_policy": "Selection strictly on UCI-HAR & WISDM-6 validation splits; UWave validation (24 rows) is diagnostic only; test splits evaluated once read-only after sealing.",
        "source_runner_sha256": sha256_file(Path(__file__)),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "protected_before.json", snapshot_protected())
    write_json(OUT / "protocol_locked.json", protocol)
    (OUT / "protocol_locked.json.sha256").write_text(
        f"{sha256_file(OUT / 'protocol_locked.json')}  protocol_locked.json\n", encoding="ascii"
    )
    print("[E6] Protocol locked.", flush=True)
    return protocol


def train_and_val(protocol: dict) -> None:
    if (OUT / "training_complete.json").exists():
        print("[E6] Phase 1 already sealed.", flush=True)
        return

    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    pipe = shared.load_pipeline()
    pipe.b.SequenceClassifier = shared.mean_model_class()
    cfg_base = dict(pipe.cbm.CONFIG)
    cfg_base["concept_projector_epochs"] = 100
    cfg_base["classifier_epochs"] = 300

    val_rows: list[dict] = []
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

            mu = np.asarray(manifest["input_mean_task1"], dtype=np.float64).reshape(1, 1, -1)
            sd = np.asarray(manifest["input_denom_task1"], dtype=np.float64).reshape(1, 1, -1)
            x = ((raw - mu) / sd).astype(np.float32)

            ck1 = torch.load(src_dir / "ACBM-CfC-full_task1.pt", map_location="cpu", weights_only=False)
            stats = ck1["signal_stats"]
            enc = build_classifier("CfC", raw.shape[-1], 48, len(names)).to(DEVICE)
            enc.load_state_dict(ck1["encoder"], strict=True)
            enc.eval()

            # Extract task train joints + full validation joint
            task_data = {}
            profiles_all = {}
            for ti, new_cls in enumerate(tasks, 1):
                ids = train_pool[np.isin(y[train_pool], new_cls)]
                lat = pipe.extract_cfc_latent(enc, x, ids, DEVICE)
                raw_s = sig_all[ids]
                norm_s = np.clip((raw_s - stats[0]) / (stats[1] + 1e-6), -6.0, 6.0).astype(np.float32)
                task_data[ti] = (ids, np.concatenate([lat, norm_s], axis=1).astype(np.float32), raw_s)
                for c in new_cls:
                    csig = sig_all[ids[y[ids] == c]]
                    profiles_all[int(c)] = (csig.mean(0), csig.std(0) + 1e-3)

            val_lat = pipe.extract_cfc_latent(enc, x, val_pool, DEVICE)
            val_norm_s = np.clip((sig_all[val_pool] - stats[0]) / (stats[1] + 1e-6), -6.0, 6.0).astype(np.float32)
            val_joint = np.concatenate([val_lat, val_norm_s], axis=1).astype(np.float32)
            y_val = y[val_pool]
            del enc

            dest_run = OUT / "training" / dataset / f"run_{run:02d}"
            dest_run.mkdir(parents=True, exist_ok=True)
            saved_bundle = {"order": order, "lambda_models": {}, "beta_models": {}, "ridge_models": {}}

            # Precompute final-task 56-d / 48-d pseudo-augmented arrays once (independent of lambda/ridge)
            centers56: dict[int, np.ndarray] = {}
            centers48: dict[int, np.ndarray] = {}
            all_z56_final, all_y56_final = None, None
            all_z48_final, all_y48_final = None, None
            for ti, new_cls in enumerate(tasks, 1):
                seen = order[: 2 * ti]
                old = seen[:-2]
                ids, joint_ti, _ = task_data[ti]
                all_z56_final, all_y56_final = shift_pseudo(joint_ti, y[ids], new_cls, old, centers56)
                all_z48_final, all_y48_final = shift_pseudo(joint_ti[:, :48], y[ids], new_cls, old, centers48)

            y_loc56 = pipe.cbm.seen_index(all_y56_final, order)
            y_loc48 = pipe.cbm.seen_index(all_y48_final, order)

            # 1) Ridge sweep (Joint56-Ridge & FeTrIL-CfC)
            for lam_r in RIDGE_GRID:
                w56 = fit_ridge(all_z56_final, y_loc56, len(order), lam=lam_r)
                w48 = fit_ridge(all_z48_final, y_loc48, len(order), lam=lam_r)
                saved_bundle["ridge_models"][str(lam_r)] = {"Joint56-Ridge": w56, "FeTrIL-CfC": w48}
                val_rows.append({"sweep": "ridge", "param": lam_r, "method": "Joint56-Ridge", "dataset": dataset, "run_index": run,
                                 "val_macro_acc": macro_acc(ridge_logits(val_joint, w56), y_val, order), "val_drift_mae": None})
                val_rows.append({"sweep": "ridge", "param": lam_r, "method": "FeTrIL-CfC", "dataset": dataset, "run_index": run,
                                 "val_macro_acc": macro_acc(ridge_logits(val_joint[:, :48], w48), y_val, order), "val_drift_mae": None})

            # 2) Beta sweep on ACBM-Concept (trains projector across tasks for each beta, fixed lambda=7e-4)
            proj_beta1_final = None
            for beta in BETA_GRID:
                cfg = dict(cfg_base)
                cfg["concept_distillation_weight"] = beta
                cfg["sparsity_lambda"] = 7e-4
                pipe.b.set_seed(seed)
                projector = None
                proj_t1_state = None
                profiles_seen = {}
                for ti, new_cls in enumerate(tasks, 1):
                    seen = order[: 2 * ti]
                    old = seen[:-2]
                    ids, joint_ti, raw_s = task_data[ti]
                    for c in new_cls:
                        profiles_seen[int(c)] = profiles_all[int(c)]
                    targets = pipe.cbm.concept_targets(raw_s, seen, profiles_seen)
                    teacher = None
                    if projector is not None and beta > 0:
                        with torch.no_grad():
                            teacher = torch.sigmoid(projector(torch.from_numpy(joint_ti).to(DEVICE))).cpu().numpy()[:, : 8 * len(old)]
                    projector = pipe.fit_projector_cubic(
                        joint_ti, targets, teacher, 8 * len(old) if beta > 0 else 0, cfg, DEVICE, previous=None
                    )
                    projector.eval()
                    if ti == 1:
                        proj_t1_state = copy.deepcopy(projector.state_dict())

                if abs(beta - 1.0) < 1e-12:
                    proj_beta1_final = copy.deepcopy(projector).eval()

                with torch.no_grad():
                    all_q = torch.sigmoid(projector(torch.from_numpy(all_z56_final).to(DEVICE))).cpu().numpy().astype(np.float32)
                clf = pipe.cbm.fit_sparse_classifier(all_q, y_loc56, cfg, DEVICE)
                saved_bundle["beta_models"][str(beta)] = {
                    "proj_t1": proj_t1_state,
                    "proj_final": {k: v.detach().cpu() for k, v in projector.state_dict().items()},
                    "classifier": {k: v.detach().cpu() for k, v in clf.state_dict().items()},
                }

                # Validation accuracy + Task-1 concept drift MAE
                p1 = torch.nn.Linear(56, 16, bias=False).to(DEVICE)
                p1.load_state_dict(proj_t1_state, strict=True)
                p1.eval()
                with torch.no_grad():
                    vj = torch.from_numpy(val_joint).to(DEVICE)
                    q1_val = torch.sigmoid(p1(vj)).cpu().numpy()
                    qf_val = torch.sigmoid(projector(vj)).cpu().numpy()
                    logits_val = clf(torch.from_numpy(qf_val).to(DEVICE)).cpu().numpy()
                drift_mae = float(np.mean(np.abs(q1_val - qf_val[:, :16])))
                val_rows.append({"sweep": "beta", "param": beta, "method": "ACBM-Concept", "dataset": dataset, "run_index": run,
                                 "val_macro_acc": macro_acc(logits_val, y_val, order), "val_drift_mae": drift_mae})

            # 3) Lambda sweep on ACBM-Direct & ACBM-Concept (reusing beta=1 projector)
            assert proj_beta1_final is not None
            with torch.no_grad():
                all_q_b1 = torch.sigmoid(proj_beta1_final(torch.from_numpy(all_z56_final).to(DEVICE))).cpu().numpy().astype(np.float32)
                val_q_b1 = torch.sigmoid(proj_beta1_final(torch.from_numpy(val_joint).to(DEVICE))).cpu().numpy().astype(np.float32)

            for lam in LAMBDA_GRID:
                cfg = dict(cfg_base)
                cfg["sparsity_lambda"] = lam
                pipe.b.set_seed(seed)
                clf_d = pipe.cbm.fit_sparse_classifier(all_z56_final, y_loc56, cfg, DEVICE)
                pipe.b.set_seed(seed)
                clf_c = pipe.cbm.fit_sparse_classifier(all_q_b1, y_loc56, cfg, DEVICE)
                saved_bundle["lambda_models"][str(lam)] = {
                    "ACBM-Direct": {k: v.detach().cpu() for k, v in clf_d.state_dict().items()},
                    "ACBM-Concept": {k: v.detach().cpu() for k, v in clf_c.state_dict().items()},
                }
                with torch.no_grad():
                    ld = clf_d(torch.from_numpy(val_joint).to(DEVICE)).cpu().numpy()
                    lc = clf_c(torch.from_numpy(val_q_b1).to(DEVICE)).cpu().numpy()
                val_rows.append({"sweep": "lambda", "param": lam, "method": "ACBM-Direct", "dataset": dataset, "run_index": run,
                                 "val_macro_acc": macro_acc(ld, y_val, order), "val_drift_mae": None})
                val_rows.append({"sweep": "lambda", "param": lam, "method": "ACBM-Concept", "dataset": dataset, "run_index": run,
                                 "val_macro_acc": macro_acc(lc, y_val, order), "val_drift_mae": None})

            torch.save(saved_bundle, dest_run / "sweep_bundle.pt")
        print(f"[E6] Phase 1 sealed dataset={dataset}", flush=True)

    write_csv(OUT / "val_sweep_metrics.csv", val_rows)

    # Seal validation selection summary BEFORE any test access
    selection = {}
    for sweep, method, grid in [
        ("lambda", "ACBM-Direct", LAMBDA_GRID),
        ("lambda", "ACBM-Concept", LAMBDA_GRID),
        ("beta", "ACBM-Concept", BETA_GRID),
        ("ridge", "Joint56-Ridge", RIDGE_GRID),
        ("ridge", "FeTrIL-CfC", RIDGE_GRID),
    ]:
        selection[f"{sweep}:{method}"] = {}
        for ds in ("uci_har", "wisdm_local_6class"):
            means = {}
            for p in grid:
                vals = [r["val_macro_acc"] * 100.0 for r in val_rows if r["sweep"] == sweep and r["method"] == method and r["dataset"] == ds and abs(r["param"] - p) < 1e-12]
                means[str(p)] = float(np.mean(vals))
            best_p = max(means, key=lambda k: means[k])
            selection[f"{sweep}:{method}"][ds] = {"best_param_val": best_p, "val_means_pct": means}

    write_json(OUT / "val_selection_sealed.json", {"status": "SEALED_BEFORE_TEST", "selection": selection, "completed_unix": time.time()})
    write_json(OUT / "training_complete.json", {"status": "SEALED", "test_read": False, "completed_unix": time.time()})
    print("[E6] Phase 1 COMPLETE: val_selection_sealed.json written, test_read=false.", flush=True)


def evaluate_test(protocol: dict) -> None:
    tc = read_json(OUT / "training_complete.json")
    assert tc["test_read"] is False and (OUT / "val_selection_sealed.json").exists()
    if (OUT / "evaluation_manifest.json").exists():
        print("[E6] Phase 2 already complete.", flush=True)
        return

    e = load_evaluator()
    pipe = shared.load_pipeline()
    pipe.b.SequenceClassifier = shared.mean_model_class()

    val_rows = list(csv.DictReader((OUT / "val_sweep_metrics.csv").open(encoding="utf-8-sig")))
    test_rows: list[dict] = []

    for dataset in DATASETS:
        raw_te, y_te = e.load_test_data(dataset)
        adapter = {"uci_har": "uci_har", "wisdm_local_6class": "wisdm", "uwave": "uwave"}[dataset]
        sig_te = shared.describe(adapter, raw_te)[0]
        n_classes = int(protocol["datasets"][dataset]["classes"])

        for run in range(1, 9):
            src_dir = BASE_FULL / "training" / dataset / f"run_{run:02d}"
            manifest = read_json(src_dir / "run_manifest.json")
            mu = np.asarray(manifest["input_mean_task1"], dtype=np.float64).reshape(1, 1, -1)
            sd = np.asarray(manifest["input_denom_task1"], dtype=np.float64).reshape(1, 1, -1)
            x_te = ((raw_te - mu) / sd).astype(np.float32)

            ck1 = torch.load(src_dir / "ACBM-CfC-full_task1.pt", map_location="cpu", weights_only=False)
            stats = ck1["signal_stats"]
            norm_s = np.clip((sig_te - stats[0]) / (stats[1] + 1e-6), -6.0, 6.0).astype(np.float32)

            enc = build_classifier("CfC", raw_te.shape[-1], 48, n_classes).to(DEVICE)
            enc.load_state_dict(ck1["encoder"], strict=True)
            enc.eval()
            lat = pipe.extract_cfc_latent(enc, x_te, np.arange(len(x_te), dtype=np.int64), DEVICE)
            joint_te = np.concatenate([lat, norm_s], axis=1).astype(np.float32)
            del enc

            bundle = torch.load(OUT / "training" / dataset / f"run_{run:02d}" / "sweep_bundle.pt", map_location="cpu", weights_only=False)
            order = list(bundle["order"])
            jt = torch.from_numpy(joint_te).to(DEVICE)

            for lam_r in RIDGE_GRID:
                m = bundle["ridge_models"][str(lam_r)]
                test_rows.append({"sweep": "ridge", "param": lam_r, "method": "Joint56-Ridge", "dataset": dataset, "run_index": run,
                                  "test_macro_acc": macro_acc(ridge_logits(joint_te, m["Joint56-Ridge"]), y_te, order), "test_drift_mae": None})
                test_rows.append({"sweep": "ridge", "param": lam_r, "method": "FeTrIL-CfC", "dataset": dataset, "run_index": run,
                                  "test_macro_acc": macro_acc(ridge_logits(joint_te[:, :48], m["FeTrIL-CfC"]), y_te, order), "test_drift_mae": None})

            q_b1_te = None
            for beta in BETA_GRID:
                bm = bundle["beta_models"][str(beta)]
                p1 = torch.nn.Linear(56, 16, bias=False).to(DEVICE)
                p1.load_state_dict(bm["proj_t1"], strict=True)
                p1.eval()
                pf = torch.nn.Linear(56, 8 * len(order), bias=False).to(DEVICE)
                pf.load_state_dict(bm["proj_final"], strict=True)
                pf.eval()
                clf = torch.nn.Linear(8 * len(order), len(order)).to(DEVICE)
                clf.load_state_dict(bm["classifier"], strict=True)
                clf.eval()
                with torch.no_grad():
                    q1 = torch.sigmoid(p1(jt)).cpu().numpy()
                    qf = torch.sigmoid(pf(jt)).cpu().numpy()
                    logits = clf(torch.from_numpy(qf).to(DEVICE)).cpu().numpy()
                if abs(beta - 1.0) < 1e-12:
                    q_b1_te = qf
                drift_mae = float(np.mean(np.abs(q1 - qf[:, :16])))
                test_rows.append({"sweep": "beta", "param": beta, "method": "ACBM-Concept", "dataset": dataset, "run_index": run,
                                  "test_macro_acc": macro_acc(logits, y_te, order), "test_drift_mae": drift_mae})

            assert q_b1_te is not None
            for lam in LAMBDA_GRID:
                lm = bundle["lambda_models"][str(lam)]
                clf_d = torch.nn.Linear(56, len(order)).to(DEVICE)
                clf_d.load_state_dict(lm["ACBM-Direct"], strict=True)
                clf_d.eval()
                clf_c = torch.nn.Linear(8 * len(order), len(order)).to(DEVICE)
                clf_c.load_state_dict(lm["ACBM-Concept"], strict=True)
                clf_c.eval()
                with torch.no_grad():
                    ld = clf_d(jt).cpu().numpy()
                    lc = clf_c(torch.from_numpy(q_b1_te).to(DEVICE)).cpu().numpy()
                test_rows.append({"sweep": "lambda", "param": lam, "method": "ACBM-Direct", "dataset": dataset, "run_index": run,
                                  "test_macro_acc": macro_acc(ld, y_te, order), "test_drift_mae": None})
                test_rows.append({"sweep": "lambda", "param": lam, "method": "ACBM-Concept", "dataset": dataset, "run_index": run,
                                  "test_macro_acc": macro_acc(lc, y_te, order), "test_drift_mae": None})

    write_csv(OUT / "test_sweep_metrics.csv", test_rows)

    # Plot lambda_sensitivity.png and beta_tradeoff_sensitivity.png
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
    plt.rcParams["axes.unicode_minus"] = False

    # Fig 1: Lambda sensitivity (Val vs Test across 3 datasets)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), dpi=220)
    for ax, ds in zip(axes, DATASETS):
        for method, col, mk in [("ACBM-Direct", "#d62728", "o"), ("ACBM-Concept", "#1f77b4", "s")]:
            v_m = [np.mean([float(r["val_macro_acc"]) * 100.0 for r in val_rows if r["sweep"] == "lambda" and r["method"] == method and r["dataset"] == ds and abs(float(r["param"]) - p) < 1e-12]) for p in LAMBDA_GRID]
            t_m = [np.mean([float(r["test_macro_acc"]) * 100.0 for r in test_rows if r["sweep"] == "lambda" and r["method"] == method and r["dataset"] == ds and abs(float(r["param"]) - p) < 1e-12]) for p in LAMBDA_GRID]
            ax.plot(LAMBDA_GRID, v_m, color=col, marker=mk, ls="--", lw=1.5, alpha=0.8, label=f"{method} (Val)")
            ax.plot(LAMBDA_GRID, t_m, color=col, marker=mk, ls="-", lw=2.0, label=f"{method} (Test)")
        ax.axvline(7e-4, color="#444444", ls=":", lw=1.2, label="Default (7e-4)")
        ax.set_xscale("log")
        ax.set_xlabel("Sparsity Penalty λ", fontsize=10)
        ax.set_ylabel("Macro Accuracy (%)", fontsize=10)
        ax.set_title(DS_LABELS[ds], fontsize=11.5, fontweight="bold")
        ax.grid(alpha=0.3, lw=0.6)
        if ds == "uci_har":
            ax.legend(fontsize=7.6, framealpha=0.92, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "lambda_sensitivity.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Fig 2: Beta tradeoff (Accuracy vs Task-1 Drift MAE)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), dpi=220)
    for ax, ds in zip(axes, DATASETS):
        ax2 = ax.twinx()
        v_acc = [np.mean([float(r["val_macro_acc"]) * 100.0 for r in val_rows if r["sweep"] == "beta" and r["dataset"] == ds and abs(float(r["param"]) - b) < 1e-12]) for b in BETA_GRID]
        t_acc = [np.mean([float(r["test_macro_acc"]) * 100.0 for r in test_rows if r["sweep"] == "beta" and r["dataset"] == ds and abs(float(r["param"]) - b) < 1e-12]) for b in BETA_GRID]
        t_mae = [np.mean([float(r["test_drift_mae"]) for r in test_rows if r["sweep"] == "beta" and r["dataset"] == ds and abs(float(r["param"]) - b) < 1e-12]) for b in BETA_GRID]
        l1 = ax.plot(BETA_GRID, v_acc, color="#1f77b4", ls="--", marker="o", lw=1.4, label="Val Acc (%)")
        l2 = ax.plot(BETA_GRID, t_acc, color="#1f77b4", ls="-", marker="o", lw=2.0, label="Test Acc (%)")
        l3 = ax2.plot(BETA_GRID, t_mae, color="#d62728", ls="-", marker="^", lw=2.0, label="Test Drift MAE")
        ax.axvline(1.0, color="#444444", ls=":", lw=1.2)
        ax.set_xlabel("Distillation Weight β", fontsize=10)
        ax.set_ylabel("Macro Accuracy (%)", color="#1f77b4", fontsize=10)
        ax2.set_ylabel("Task-1 Drift MAE", color="#d62728", fontsize=10)
        ax.set_title(DS_LABELS[ds], fontsize=11.5, fontweight="bold")
        ax.grid(alpha=0.3, lw=0.6)
        if ds == "uci_har":
            lns = l1 + l2 + l3
            ax.legend(lns, [l.get_label() for l in lns], fontsize=8.0, framealpha=0.92, loc="center right")
    fig.tight_layout()
    fig.savefig(OUT / "beta_tradeoff_sensitivity.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    before = read_json(OUT / "protected_before.json")
    changed = [p for p, h in before.items() if not (ROOT / p).is_file() or sha256_file(ROOT / p) != h]
    write_json(OUT / "protected_verification.json", {"passed": not changed, "files": len(before), "changed": changed})
    assert not changed, f"Protected files modified: {changed}"

    # Write REPORT.md
    lines = [
        "# E6 超参数敏感度验证实验报告（严格验证集先封存）",
        "",
        "状态：λ、β、λ_ridge 三组扫描完成；先在验证集封存 `val_selection_sealed.json`（`test_read=false`），再单次只读评估测试集；受保护文件校验通过。",
        "",
        "## 1. 稀疏惩罚 λ 敏感度（Val / Test 宏准确率 %，n=8 均值）",
        "",
        "| 数据集 | 方法 | λ=1e-4 | λ=3e-4 | λ=7e-4 (默认) | λ=1.5e-3 | λ=3e-3 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for ds in DATASETS:
        for method in ("ACBM-Direct", "ACBM-Concept"):
            cells = []
            for p in LAMBDA_GRID:
                vm = np.mean([float(r["val_macro_acc"]) * 100.0 for r in val_rows if r["sweep"] == "lambda" and r["method"] == method and r["dataset"] == ds and abs(float(r["param"]) - p) < 1e-12])
                tm = np.mean([float(r["test_macro_acc"]) * 100.0 for r in test_rows if r["sweep"] == "lambda" and r["method"] == method and r["dataset"] == ds and abs(float(r["param"]) - p) < 1e-12])
                cells.append(f"{vm:.2f} / {tm:.2f}")
            lines.append(f"| {DS_LABELS[ds]} | {method} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## 2. 概念蒸馏权重 β 权衡（Val Acc / Test Acc % | Test Task-1 漂移 MAE，n=8 均值）",
        "",
        "| 数据集 | β=0.0 | β=0.25 | β=0.5 | β=1.0 (默认) | β=2.0 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for ds in DATASETS:
        cells = []
        for b in BETA_GRID:
            vm = np.mean([float(r["val_macro_acc"]) * 100.0 for r in val_rows if r["sweep"] == "beta" and r["dataset"] == ds and abs(float(r["param"]) - b) < 1e-12])
            tm = np.mean([float(r["test_macro_acc"]) * 100.0 for r in test_rows if r["sweep"] == "beta" and r["dataset"] == ds and abs(float(r["param"]) - b) < 1e-12])
            dm = np.mean([float(r["test_drift_mae"]) for r in test_rows if r["sweep"] == "beta" and r["dataset"] == ds and abs(float(r["param"]) - b) < 1e-12])
            cells.append(f"{vm:.2f}/{tm:.2f} ({dm:.3f})")
        lines.append(f"| {DS_LABELS[ds]} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## 3. Ridge 正则 λ_ridge 敏感度（Val / Test 宏准确率 %，n=8 均值）",
        "",
        "| 数据集 | 方法 | 0.01 | 0.1 (默认) | 1.0 | 10.0 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for ds in DATASETS:
        for method in ("Joint56-Ridge", "FeTrIL-CfC"):
            cells = []
            for p in RIDGE_GRID:
                vm = np.mean([float(r["val_macro_acc"]) * 100.0 for r in val_rows if r["sweep"] == "ridge" and r["method"] == method and r["dataset"] == ds and abs(float(r["param"]) - p) < 1e-12])
                tm = np.mean([float(r["test_macro_acc"]) * 100.0 for r in test_rows if r["sweep"] == "ridge" and r["method"] == method and r["dataset"] == ds and abs(float(r["param"]) - p) < 1e-12])
                cells.append(f"{vm:.2f} / {tm:.2f}")
            lines.append(f"| {DS_LABELS[ds]} | {method} | " + " | ".join(cells) + " |")

    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(OUT / "evaluation_manifest.json", {"status": "COMPLETE", "completed_unix": time.time()})
    print("[E6] Phase 2 COMPLETE. REPORT.md & sensitivity plots written.", flush=True)


if __name__ == "__main__":
    proto = prepare()
    train_and_val(proto)
    evaluate_test(proto)

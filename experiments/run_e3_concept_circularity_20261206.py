"""E3: Concept-layer circularity controls under frozen mean-pooled CfC-48.

Three control families (plus beta=1 / beta=0 variants), reusing frozen Task-1
mean CfC-48 checkpoints read-only from acbm_mean_three_datasets_20261203:
  A. Shared-Global-8 (beta=1, beta=0): M_t = 8 class-agnostic global physical
     concepts (sigmoid of Task-1 standardized descriptors), never replicated per class.
  B. Permuted-Class-Stats (beta=1, beta=0): M_t = 8*|C_t|, exact same architecture
     and hyperparameters, but each seen class c aligns to a deterministic derangement
     pi(c) != c among seen classes' stored physical stats (m_{pi(c)}, sigma_{pi(c)}).
  C. Pure-Phys-8D-Ceiling: 8-dim standardized physical descriptors alone (zero CfC
     latent dims), evaluated in both incremental centroid-shift (Ridge, L1) and
     offline full-train (Ridge, L1) settings.

Strictly two-phase: Phase 1 seals all models without opening test data; Phase 2
evaluates official test sets once and runs full interpretability audits matching
audit_acbm_mean_interpretability_20261203.py.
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
from scipy.stats import rankdata, spearmanr, t as student_t, ttest_1samp

from src.trunk import run_acbm_mean_three_datasets_20261203 as shared
from src.trunk.acbm_model import build_classifier

BASE_FULL = ROOT / "experiments/baselines/acbm_mean_three_datasets_20261203"
BASE_ABL = ROOT / "experiments/baselines/acbm_mean_ablation_and_fetril_20261203"
BASE_INTERP = ROOT / "experiments/baselines/acbm_mean_interpretability_audit_20261203"
EVAL_SCRIPT = ROOT / "experiments/baselines/tscil_eight_method_qiao_extension_v1/evaluate_eight_methods_v1.py"
OUT = ROOT / "experiments/matrix/concept_circularity_controls_20261204"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATASETS = ["uci_har", "wisdm_local_6class", "uwave"]
DS_LABELS = {"uci_har": "UCI-HAR", "wisdm_local_6class": "WISDM-6", "uwave": "UWave"}
CONDITIONS = [
    "Shared-Global-8-beta1",
    "Shared-Global-8-beta0",
    "Permuted-Class-Stats-beta1",
    "Permuted-Class-Stats-beta0",
    "Pure-Phys-8D-Inc-Ridge",
    "Pure-Phys-8D-Inc-L1",
    "Pure-Phys-8D-Offline-Ridge",
    "Pure-Phys-8D-Offline-L1",
]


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
    for folder in (BASE_FULL, BASE_ABL, BASE_INTERP):
        if folder.exists():
            paths.extend(p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    return {str(p.relative_to(ROOT)): sha256_file(p) for p in sorted(set(paths))}


def load_evaluator():
    spec = importlib.util.spec_from_file_location("e3_eval_v1", EVAL_SCRIPT)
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


def global_concept_targets(raw_sig: np.ndarray, signal_stats: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    mu, sd = signal_stats
    z = np.clip((raw_sig - mu) / (sd + 1e-6), -6.0, 6.0).astype(np.float64)
    return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


def permuted_concept_targets(
    raw_sig: np.ndarray,
    seen: list[int],
    profiles: dict[int, tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, dict[int, int]]:
    # Deterministic seen-set cyclic derangement: pi(c) != c for every seen class.
    n = len(seen)
    perm_map = {int(seen[i]): int(seen[(i + 1) % n]) for i in range(n)}
    parts = []
    for c in seen:
        src_c = perm_map[int(c)]
        mean, sd = profiles[src_c]
        z = np.clip((raw_sig - mean) / (sd + 1e-6), -8.0, 8.0)
        parts.append(np.exp(-0.5 * z ** 2).astype(np.float32))
    return np.concatenate(parts, axis=1), perm_map


def fit_ridge(x: np.ndarray, y_local: np.ndarray, n_classes: int, lam: float = 0.1) -> np.ndarray:
    zz = np.concatenate([x.astype(np.float64), np.ones((len(x), 1), dtype=np.float64)], axis=1)
    targets = np.eye(n_classes, dtype=np.float64)[y_local]
    reg = np.eye(zz.shape[1], dtype=np.float64) * lam
    reg[-1, -1] = 0.0
    return np.linalg.solve(zz.T @ zz + reg, zz.T @ targets).astype(np.float32)


def ridge_logits(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    zz = np.concatenate([x.astype(np.float32), np.ones((len(x), 1), dtype=np.float32)], axis=1)
    return zz @ w


def centroid_shift_pseudo(
    feats: np.ndarray,
    y_cur: np.ndarray,
    new_classes: list[int],
    old_classes: list[int],
    centers: dict[int, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    current = {int(c): feats[y_cur == c].mean(0) for c in new_classes}
    parts = [feats]
    labels = [y_cur.copy()]
    for c in old_classes:
        src_cls = max(
            new_classes,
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


def macro_acc(logits: np.ndarray, y_true: np.ndarray, seen: list[int]) -> float:
    pred = np.asarray(seen, dtype=np.int64)[logits.argmax(axis=1)]
    recalls = [float(np.mean(pred[y_true == c] == c)) for c in seen if np.any(y_true == c)]
    return float(np.mean(recalls))


def pearson_spearman_mean(q: np.ndarray, p: np.ndarray) -> tuple[float, float, int]:
    rs, rhos, const = [], [], 0
    for j in range(q.shape[1]):
        qj, pj = q[:, j].astype(np.float64), p[:, j].astype(np.float64)
        if qj.std() < 1e-12 or pj.std() < 1e-12:
            const += 1
            continue
        rs.append(float(np.corrcoef(qj, pj)[0, 1]))
        rhos.append(float(spearmanr(qj, pj).statistic))
    return (float(np.mean(rs)) if rs else float("nan")), (float(np.mean(rhos)) if rhos else float("nan")), const


def prepare() -> dict:
    if (OUT / "protocol_locked.json").exists():
        return read_json(OUT / "protocol_locked.json")
    parent = read_json(BASE_ABL / "protocol_locked.json")
    protocol = {
        "protocol_id": "E3-concept-circularity-controls-20261204",
        "status": "LOCKED_BEFORE_TRAINING",
        "locked_unix": time.time(),
        "parent_protocol": str(BASE_ABL / "protocol_locked.json"),
        "datasets": parent["datasets"],
        "class_incremental_setup": parent["class_incremental_setup"],
        "model_seeds": shared.MODEL_SEEDS,
        "order_seeds": shared.ORDER_SEEDS,
        "split_paths": parent["split_paths"],
        "split_sha256": parent["split_sha256"],
        "pooling": "arithmetic mean over all CfC states; zero attention parameters",
        "conditions": CONDITIONS,
        "shared_global_8_target": "sigmoid(clip((d - mu_d_task1)/(sd_d_task1 + 1e-3 + 1e-6), -6, 6))",
        "permuted_class_stats_rule": "deterministic cyclic derangement pi(seen[i]) = seen[(i+1)%len(seen)], guaranteed pi(c)!=c at every task",
        "source_runner_sha256": sha256_file(Path(__file__)),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "protected_before.json", snapshot_protected())
    write_json(OUT / "protocol_locked.json", protocol)
    (OUT / "protocol_locked.json.sha256").write_text(
        f"{sha256_file(OUT / 'protocol_locked.json')}  protocol_locked.json\n", encoding="ascii"
    )
    print("[E3] Protocol locked.", flush=True)
    return protocol


def train_all(protocol: dict) -> None:
    if (OUT / "training_complete.json").exists():
        print("[E3] Phase 1 already sealed.", flush=True)
        return

    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    pipe = shared.load_pipeline()
    pipe.b.SequenceClassifier = shared.mean_model_class()
    cfg_base = dict(pipe.cbm.CONFIG)
    cfg_base["concept_projector_epochs"] = 100
    cfg_base["classifier_epochs"] = 300
    assert abs(float(cfg_base["classifier_lr"]) - 0.05) < 1e-12
    assert abs(float(cfg_base["sparsity_lambda"]) - 0.0007) < 1e-12

    total_runs = 0
    for dataset in DATASETS:
        raw, y, names, adapter = shared.load_train_data(dataset)
        split = np.load(protocol["split_paths"][dataset])
        train_pool = split["train"].astype(np.int64)
        sig_all = shared.describe(adapter, raw)[0]

        for run in range(1, 9):
            src_dir = BASE_FULL / "training" / dataset / f"run_{run:02d}"
            manifest = read_json(src_dir / "run_manifest.json")
            seed = int(manifest["model_seed"])
            order = list(manifest["class_order"])
            tasks = [list(t) for t in manifest["tasks"]]

            ids1 = train_pool[np.isin(y[train_pool], tasks[0])]
            mu = raw[ids1].astype(np.float64).mean((0, 1), keepdims=True)
            sd = raw[ids1].astype(np.float64).std((0, 1), keepdims=True) + 1e-6
            assert np.array_equal(mu.ravel(), manifest["input_mean_task1"])
            assert np.array_equal(sd.ravel(), manifest["input_denom_task1"])
            x = ((raw - mu) / sd).astype(np.float32)

            ck1 = torch.load(src_dir / "ACBM-CfC-full_task1.pt", map_location="cpu", weights_only=False)
            stats = (sig_all[ids1].mean(0), sig_all[ids1].std(0) + 1e-3)
            assert all(np.array_equal(a, b) for a, b in zip(stats, ck1["signal_stats"]))

            enc = build_classifier("CfC", raw.shape[-1], 48, len(names)).to(DEVICE)
            enc.load_state_dict(ck1["encoder"], strict=True)
            enc.eval()
            assert not any("attention" in k for k in enc.state_dict())

            task_data = {}
            profiles_all = {}
            for ti, new_cls in enumerate(tasks, 1):
                ids = train_pool[np.isin(y[train_pool], new_cls)]
                latent = pipe.extract_cfc_latent(enc, x, ids, DEVICE)
                raw_s = sig_all[ids]
                norm_s = np.clip((raw_s - stats[0]) / (stats[1] + 1e-6), -6.0, 6.0).astype(np.float32)
                joint_ti = np.concatenate([latent, norm_s], axis=1).astype(np.float32)
                task_data[ti] = (ids, joint_ti, raw_s, norm_s)
                for c in new_cls:
                    csig = sig_all[ids[y[ids] == c]]
                    profiles_all[int(c)] = (csig.mean(0), csig.std(0) + 1e-3)
            del enc

            # Conditions A & B: concept-bottleneck controls
            for cond in CONDITIONS[:4]:
                dest = OUT / "training" / cond / dataset / f"run_{run:02d}"
                if (dest / "sealed.json").exists():
                    total_runs += 1
                    continue
                dest.mkdir(parents=True, exist_ok=True)
                is_global = cond.startswith("Shared-Global-8")
                beta = 1.0 if cond.endswith("beta1") else 0.0
                cfg = dict(cfg_base)
                cfg["concept_distillation_weight"] = beta

                pipe.b.set_seed(seed)
                centers: dict[int, np.ndarray] = {}
                profiles_seen: dict[int, tuple[np.ndarray, np.ndarray]] = {}
                projector = None

                for ti, new_cls in enumerate(tasks, 1):
                    seen = order[: 2 * ti]
                    old = seen[:-2]
                    ids, joint_ti, raw_s, _ = task_data[ti]
                    for c in new_cls:
                        profiles_seen[int(c)] = profiles_all[int(c)]

                    if is_global:
                        targets = global_concept_targets(raw_s, stats)
                        perm_map = None
                        old_count = 8 if (ti > 1 and beta > 0) else 0
                    else:
                        targets, perm_map = permuted_concept_targets(raw_s, seen, profiles_seen)
                        old_count = 8 * len(old) if (ti > 1 and beta > 0) else 0

                    teacher = None
                    if projector is not None and beta > 0:
                        with torch.no_grad():
                            jt = torch.from_numpy(joint_ti).to(DEVICE)
                            t_out = torch.sigmoid(projector(jt)).cpu().numpy()
                            teacher = t_out[:, :old_count] if not is_global else t_out

                    projector = pipe.fit_projector_cubic(
                        joint_ti, targets, teacher, old_count, cfg, DEVICE, previous=None
                    )
                    projector.eval()
                    all_z, all_y = centroid_shift_pseudo(joint_ti, y[ids], new_cls, old, centers)
                    with torch.no_grad():
                        all_q = torch.sigmoid(projector(torch.from_numpy(all_z).to(DEVICE))).cpu().numpy().astype(np.float32)

                    y_loc = pipe.cbm.seen_index(all_y, seen)
                    clf = pipe.cbm.fit_sparse_classifier(all_q, y_loc, cfg, DEVICE)

                    torch.save(
                        {
                            "encoder": ck1["encoder"],
                            "projector": projector.state_dict(),
                            "classifier": clf.state_dict(),
                            "seen": seen,
                            "class_means": copy.deepcopy(centers),
                            "profiles": copy.deepcopy(profiles_seen),
                            "perm_map": perm_map,
                            "signal_stats": stats,
                            "pooling": "mean",
                            "beta": beta,
                            "seed": seed,
                        },
                        dest / f"{cond}_task{ti}.pt",
                    )

                write_json(dest / "sealed.json", {"status": "SEALED", "condition": cond, "dataset": dataset, "run": run, "test_read": False})
                total_runs += 1

            # Conditions C1, C2: Pure-Phys-8D Incremental (Ridge & L1)
            for cond in ("Pure-Phys-8D-Inc-Ridge", "Pure-Phys-8D-Inc-L1"):
                dest = OUT / "training" / cond / dataset / f"run_{run:02d}"
                if (dest / "sealed.json").exists():
                    total_runs += 1
                    continue
                dest.mkdir(parents=True, exist_ok=True)
                pipe.b.set_seed(seed)
                centers = {}
                for ti, new_cls in enumerate(tasks, 1):
                    seen = order[: 2 * ti]
                    old = seen[:-2]
                    ids, _, _, norm_s = task_data[ti]
                    all_s, all_y = centroid_shift_pseudo(norm_s, y[ids], new_cls, old, centers)
                    y_loc = pipe.cbm.seen_index(all_y, seen)
                    if cond.endswith("Ridge"):
                        w = fit_ridge(all_s, y_loc, len(seen), lam=0.1)
                        payload = {"ridge": w, "seen": seen, "signal_stats": stats, "seed": seed}
                    else:
                        clf = pipe.cbm.fit_sparse_classifier(all_s, y_loc, cfg_base, DEVICE)
                        payload = {"classifier": clf.state_dict(), "seen": seen, "signal_stats": stats, "seed": seed}
                    torch.save(payload, dest / f"{cond}_task{ti}.pt")
                write_json(dest / "sealed.json", {"status": "SEALED", "condition": cond, "dataset": dataset, "run": run, "test_read": False})
                total_runs += 1

            # Conditions C3, C4: Pure-Phys-8D Offline Ceiling (Ridge & L1)
            all_ids = train_pool
            all_norm_s = np.clip((sig_all[all_ids] - stats[0]) / (stats[1] + 1e-6), -6.0, 6.0).astype(np.float32)
            all_y_loc = pipe.cbm.seen_index(y[all_ids], order)
            for cond in ("Pure-Phys-8D-Offline-Ridge", "Pure-Phys-8D-Offline-L1"):
                dest = OUT / "training" / cond / dataset / f"run_{run:02d}"
                if (dest / "sealed.json").exists():
                    total_runs += 1
                    continue
                dest.mkdir(parents=True, exist_ok=True)
                pipe.b.set_seed(seed)
                if cond.endswith("Ridge"):
                    w = fit_ridge(all_norm_s, all_y_loc, len(order), lam=0.1)
                    payload = {"ridge": w, "seen": order, "signal_stats": stats, "seed": seed}
                else:
                    clf = pipe.cbm.fit_sparse_classifier(all_norm_s, all_y_loc, cfg_base, DEVICE)
                    payload = {"classifier": clf.state_dict(), "seen": order, "signal_stats": stats, "seed": seed}
                torch.save(payload, dest / f"{cond}_final.pt")
                write_json(dest / "sealed.json", {"status": "SEALED", "condition": cond, "dataset": dataset, "run": run, "test_read": False})
                total_runs += 1

        print(f"[E3] Phase 1 sealed dataset={dataset} ({total_runs} runs)", flush=True)

    write_json(
        OUT / "training_complete.json",
        {"status": "SEALED", "total_runs": total_runs, "test_read": False, "completed_unix": time.time()},
    )
    print(f"[E3] Phase 1 COMPLETE: {total_runs} runs sealed, test_read=false.", flush=True)


def evaluate_all(protocol: dict) -> None:
    tc = read_json(OUT / "training_complete.json")
    assert tc["test_read"] is False
    if (OUT / "evaluation_manifest.json").exists():
        print("[E3] Phase 2 already complete.", flush=True)
        return

    e = load_evaluator()
    pipe = shared.load_pipeline()
    pipe.b.SequenceClassifier = shared.mean_model_class()

    # Load read-only reference runs (ACBM-Concept = ACBM-full (mean), ACBM-Direct = ACBM-mean-no-cbm)
    abl_runs = read_json(BASE_ABL / "run_summaries.json")
    ref_map = {(r["method"], r["dataset"], int(r["run_index"])): r for r in abl_runs}

    run_summaries: list[dict] = []
    interp_rows: list[dict] = []

    for dataset in DATASETS:
        raw_te, y_te = e.load_test_data(dataset)
        adapter = {"uci_har": "uci_har", "wisdm_local_6class": "wisdm", "uwave": "uwave"}[dataset]
        raw_sig_te = shared.describe(adapter, raw_te)[0]
        n_classes = int(protocol["datasets"][dataset]["classes"])
        n_tasks = int(protocol["datasets"][dataset]["task_count"])

        for run in range(1, 9):
            src_dir = BASE_FULL / "training" / dataset / f"run_{run:02d}"
            manifest = read_json(src_dir / "run_manifest.json")
            order = list(manifest["class_order"])
            mu = np.asarray(manifest["input_mean_task1"], dtype=np.float64).reshape(1, 1, -1)
            sd = np.asarray(manifest["input_denom_task1"], dtype=np.float64).reshape(1, 1, -1)
            x_te = ((raw_te - mu) / sd).astype(np.float32)

            ck1_ref = torch.load(src_dir / "ACBM-CfC-full_task1.pt", map_location="cpu", weights_only=False)
            stats = ck1_ref["signal_stats"]
            norm_sig_te = np.clip((raw_sig_te - stats[0]) / (stats[1] + 1e-6), -6.0, 6.0).astype(np.float32)

            enc = build_classifier("CfC", raw_te.shape[-1], 48, n_classes).to(DEVICE)
            enc.load_state_dict(ck1_ref["encoder"], strict=True)
            enc.eval()
            z_cfc_te = pipe.extract_cfc_latent(enc, x_te, np.arange(len(x_te), dtype=np.int64), DEVICE)
            joint_te = np.concatenate([z_cfc_te, norm_sig_te], axis=1).astype(np.float32)
            del enc

            # Evaluate concept conditions A & B
            q_cache = {}
            for cond in CONDITIONS[:4]:
                is_global = cond.startswith("Shared-Global-8")
                dest = OUT / "training" / cond / dataset / f"run_{run:02d}"
                ck_t1 = torch.load(dest / f"{cond}_task1.pt", map_location="cpu", weights_only=False)
                ck_fin = torch.load(dest / f"{cond}_task{n_tasks}.pt", map_location="cpu", weights_only=False)
                seen = list(ck_fin["seen"])
                dim_q = 8 if is_global else 8 * len(seen)
                dim_q1 = 8 if is_global else 16

                proj1 = torch.nn.Linear(56, dim_q1, bias=False).to(DEVICE)
                proj1.load_state_dict(ck_t1["projector"], strict=True)
                proj1.eval()
                projF = torch.nn.Linear(56, dim_q, bias=False).to(DEVICE)
                projF.load_state_dict(ck_fin["projector"], strict=True)
                projF.eval()
                clfF = torch.nn.Linear(dim_q, len(seen)).to(DEVICE)
                clfF.load_state_dict(ck_fin["classifier"], strict=True)
                clfF.eval()

                with torch.no_grad():
                    jt = torch.from_numpy(joint_te).to(DEVICE)
                    q1 = torch.sigmoid(proj1(jt)).cpu().numpy().astype(np.float32)
                    qF = torch.sigmoid(projF(jt)).cpu().numpy().astype(np.float32)
                    logits = clfF(torch.from_numpy(qF).to(DEVICE)).cpu().numpy().astype(np.float32)
                q_cache[cond] = (q1, qF)

                acc_all = macro_acc(logits, y_te, seen)
                old_cls, new_cls = seen[:-2], seen[-2:]
                pred_g = np.asarray(seen, dtype=np.int64)[logits.argmax(axis=1)]
                acc_old = float(np.mean([np.mean(pred_g[y_te == c] == c) for c in old_cls]))
                acc_new = float(np.mean([np.mean(pred_g[y_te == c] == c) for c in new_cls]))

                # Physical alignment (for Permuted, measure both to assigned permuted target and to true-class target)
                if is_global:
                    p_assigned = global_concept_targets(raw_sig_te, stats)
                    p_true = p_assigned
                else:
                    p_assigned, _ = permuted_concept_targets(raw_sig_te, seen, ck_fin["profiles"])
                    p_true = pipe.cbm.concept_targets(raw_sig_te, seen, ck_fin["profiles"])

                r_asg, rho_asg, _ = pearson_spearman_mean(qF, p_assigned)
                r_tru, rho_tru, _ = pearson_spearman_mean(qF, p_true)

                # Task-1 drift
                qt_old = qF[:, :dim_q1]
                n1 = np.linalg.norm(q1.astype(np.float64), axis=1)
                nt = np.linalg.norm(qt_old.astype(np.float64), axis=1)
                drift_cos = float(np.mean(np.sum(q1 * qt_old, axis=1) / np.maximum(n1 * nt, 1e-12)))
                drift_mae = float(np.mean(np.abs(q1.astype(np.float64) - qt_old.astype(np.float64))))

                # Sparsity / Top-k positive contribution share
                W = clfF.weight.detach().cpu().numpy().astype(np.float64)
                b_vec = clfF.bias.detach().cpu().numpy().astype(np.float64)
                pred_loc = logits.argmax(axis=1)
                k_top_share = 3 if is_global else 5
                top_shares = []
                for idx_s in range(len(qF)):
                    contrib = W[pred_loc[idx_s]] * qF[idx_s]
                    pos = np.sort(np.maximum(contrib, 0.0))[::-1]
                    tot_pos = float(pos.sum())
                    if tot_pos > 1e-12:
                        top_shares.append(float(pos[:k_top_share].sum() / tot_pos))
                top_share_pct = 100.0 * float(np.mean(top_shares))

                # Masking faithfulness (k=1,2,4, mean baseline replacement)
                q_mean = qF.mean(axis=0, keepdims=True)
                rng = np.random.default_rng(7000 + run * 10 + (1 if is_global else 2))
                mask_drops = {}
                for k_del in (1, 2, 4):
                    if k_del >= dim_q:
                        mask_drops[k_del] = float("nan")
                        continue
                    q_top = qF.copy()
                    for idx_s in range(len(qF)):
                        contrib = W[pred_loc[idx_s]] * qF[idx_s]
                        top_idx = np.argsort(contrib)[::-1][:k_del]
                        q_top[idx_s, top_idx] = q_mean[0, top_idx]
                    top_acc = macro_acc(q_top @ W.T + b_vec[None, :], y_te, seen)

                    rand_accs = []
                    for _ in range(5):
                        q_rnd = qF.copy()
                        for idx_s in range(len(qF)):
                            ridx = rng.choice(dim_q, size=k_del, replace=False)
                            q_rnd[idx_s, ridx] = q_mean[0, ridx]
                        rand_accs.append(macro_acc(q_rnd @ W.T + b_vec[None, :], y_te, seen))
                    mask_drops[k_del] = (top_acc - float(np.mean(rand_accs))) * 100.0

                # Hard replacement (q -> p_assigned)
                hard_acc = macro_acc(p_assigned @ W.T + b_vec[None, :], y_te, seen)
                hard_drop = (hard_acc - acc_all) * 100.0

                run_summaries.append(
                    {
                        "condition": cond,
                        "dataset": dataset,
                        "run_index": run,
                        "final_macro_acc": acc_all,
                        "old_macro_acc": acc_old,
                        "new_macro_acc": acc_new,
                    }
                )
                interp_rows.append(
                    {
                        "condition": cond,
                        "dataset": dataset,
                        "run_index": run,
                        "concept_dim": dim_q,
                        "final_macro_acc_pct": acc_all * 100.0,
                        "pearson_r_assigned": r_asg,
                        "spearman_rho_assigned": rho_asg,
                        "pearson_r_true": r_tru,
                        "spearman_rho_true": rho_tru,
                        "drift_cosine": drift_cos,
                        "drift_mae": drift_mae,
                        "top_k_share_k": k_top_share,
                        "top_k_pos_share_pct": top_share_pct,
                        "mask_drop_k1_pp": mask_drops[1],
                        "mask_drop_k2_pp": mask_drops[2],
                        "mask_drop_k4_pp": mask_drops[4],
                        "hard_replace_acc_pct": hard_acc * 100.0,
                        "hard_replace_delta_pp": hard_drop,
                    }
                )

            # Evaluate Pure-Phys-8D conditions C1..C4
            for cond in CONDITIONS[4:]:
                dest = OUT / "training" / cond / dataset / f"run_{run:02d}"
                is_off = "Offline" in cond
                ck = torch.load(
                    dest / (f"{cond}_final.pt" if is_off else f"{cond}_task{n_tasks}.pt"),
                    map_location="cpu",
                    weights_only=False,
                )
                seen = list(ck["seen"])
                if cond.endswith("Ridge"):
                    logits = ridge_logits(norm_sig_te, ck["ridge"])
                else:
                    clf = torch.nn.Linear(8, len(seen)).to(DEVICE)
                    clf.load_state_dict(ck["classifier"], strict=True)
                    clf.eval()
                    with torch.no_grad():
                        logits = clf(torch.from_numpy(norm_sig_te).to(DEVICE)).cpu().numpy().astype(np.float32)
                acc_all = macro_acc(logits, y_te, seen)
                old_cls, new_cls = seen[:-2], seen[-2:]
                pred_g = np.asarray(seen, dtype=np.int64)[logits.argmax(axis=1)]
                acc_old = float(np.mean([np.mean(pred_g[y_te == c] == c) for c in old_cls]))
                acc_new = float(np.mean([np.mean(pred_g[y_te == c] == c) for c in new_cls]))
                run_summaries.append(
                    {
                        "condition": cond,
                        "dataset": dataset,
                        "run_index": run,
                        "final_macro_acc": acc_all,
                        "old_macro_acc": acc_old,
                        "new_macro_acc": acc_new,
                    }
                )

    write_json(OUT / "run_summaries.json", run_summaries)
    write_csv(OUT / "interpretability_comparison.csv", interp_rows)

    # Paired contrasts vs ACBM-Concept (ACBM-full (mean)) per dataset, unified Holm family
    idx = {(r["condition"], r["dataset"], int(r["run_index"])): r for r in run_summaries}
    contrasts = []
    for ds in DATASETS:
        ds_rows = []
        ref_vals = [float(ref_map[("ACBM-full (mean)", ds, r)]["final_all_seen_class_macro_accuracy"]) for r in range(1, 9)]
        for cond in CONDITIONS:
            vals = [float(idx[(cond, ds, r)]["final_macro_acc"]) for r in range(1, 9)]
            st = paired_summary(vals, ref_vals, scale=100.0)
            ds_rows.append({"dataset": ds, "contrast": f"{cond} - ACBM-Concept", **st})
        holm_ps = holm_adjust([r["t_p_raw"] for r in ds_rows])
        for r, hp in zip(ds_rows, holm_ps):
            r["t_p_holm"] = hp
            r["holm_family_k"] = len(ds_rows)
            contrasts.append(r)
    write_csv(OUT / "paired_contrasts.csv", contrasts)

    # Verify protected files
    before = read_json(OUT / "protected_before.json")
    changed = [p for p, h in before.items() if not (ROOT / p).is_file() or sha256_file(ROOT / p) != h]
    write_json(OUT / "protected_verification.json", {"passed": not changed, "files": len(before), "changed": changed})
    assert not changed, f"Protected files modified: {changed}"

    # Write concise REPORT.md
    lines = [
        "# E3 概念层循环论证三项对照实验报告",
        "",
        "状态：全部 8 组对照 × 3 数据集 × 8 配对运行完成并封存；复用 `acbm_mean_three_datasets_20261203` 冻结首任务均值 CfC-48 编码器（零注意力参数）；受保护文件校验通过。",
        "",
        "## 1. 末任务宏准确率汇总（%，n=8 均值 ± 样本 SD）",
        "",
        "| 数据集 | 条件 | 最终宏准确率 (%) | 旧类 (%) | 新类 (%) |",
        "|---|---|---:|---:|---:|",
    ]
    for ds in DATASETS:
        for ref_name, ref_label in [("ACBM-mean-no-cbm", "ACBM-Direct (参照)"), ("ACBM-full (mean)", "ACBM-Concept (参照)")]:
            vals = [100.0 * ref_map[(ref_name, ds, r)]["final_all_seen_class_macro_accuracy"] for r in range(1, 9)]
            olds = [100.0 * ref_map[(ref_name, ds, r)]["final_old_class_macro_accuracy"] for r in range(1, 9)]
            news = [100.0 * ref_map[(ref_name, ds, r)]["final_new_class_macro_accuracy"] for r in range(1, 9)]
            lines.append(
                f"| {DS_LABELS[ds]} | {ref_label} | {np.mean(vals):.2f} ± {np.std(vals, ddof=1):.2f} | "
                f"{np.mean(olds):.2f} ± {np.std(olds, ddof=1):.2f} | {np.mean(news):.2f} ± {np.std(news, ddof=1):.2f} |"
            )
        for cond in CONDITIONS:
            vals = [100.0 * idx[(cond, ds, r)]["final_macro_acc"] for r in range(1, 9)]
            olds = [100.0 * idx[(cond, ds, r)]["old_macro_acc"] for r in range(1, 9)]
            news = [100.0 * idx[(cond, ds, r)]["new_macro_acc"] for r in range(1, 9)]
            lines.append(
                f"| {DS_LABELS[ds]} | {cond} | {np.mean(vals):.2f} ± {np.std(vals, ddof=1):.2f} | "
                f"{np.mean(olds):.2f} ± {np.std(olds, ddof=1):.2f} | {np.mean(news):.2f} ± {np.std(news, ddof=1):.2f} |"
            )

    lines += [
        "",
        "## 2. 可解释性审计对照（Shared-Global-8 vs Permuted-Class-Stats，n=8 均值）",
        "",
        "| 数据集 | 条件 | 概念维数 | 宏准确率 (%) | 对齐 r / ρ (指定目标) | 对齐 r / ρ (真类目标) | 漂移 Cos / MAE | Top-k 正向占比 (%) | 遮蔽前4−随机 (pp) | 硬替换 Δ (pp) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ds in DATASETS:
        for cond in CONDITIONS[:4]:
            sub = [r for r in interp_rows if r["dataset"] == ds and r["condition"] == cond]
            lines.append(
                f"| {DS_LABELS[ds]} | {cond} | {sub[0]['concept_dim']} | "
                f"{np.mean([r['final_macro_acc_pct'] for r in sub]):.2f} | "
                f"{np.mean([r['pearson_r_assigned'] for r in sub]):.3f} / {np.mean([r['spearman_rho_assigned'] for r in sub]):.3f} | "
                f"{np.mean([r['pearson_r_true'] for r in sub]):.3f} / {np.mean([r['spearman_rho_true'] for r in sub]):.3f} | "
                f"{np.mean([r['drift_cosine'] for r in sub]):.3f} / {np.mean([r['drift_mae'] for r in sub]):.3f} | "
                f"{np.mean([r['top_k_pos_share_pct'] for r in sub]):.2f} (k={sub[0]['top_k_share_k']}) | "
                f"{np.mean([r['mask_drop_k4_pp'] for r in sub]):+.2f} | "
                f"{np.mean([r['hard_replace_delta_pp'] for r in sub]):+.2f} |"
            )

    lines += [
        "",
        "## 3. 相对 ACBM-Concept 的配对检验（每数据集 k=8 统一 Holm 族 + 精确 Wilcoxon）",
        "",
        "| 数据集 | 对照 | 均值差 (pp) | 95% 区间 (pp) | 原始 p | k=8 Holm p | Wilcoxon p |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for c in contrasts:
        lines.append(
            f"| {DS_LABELS[c['dataset']]} | {c['contrast']} | {c['mean_diff']:+.2f} | "
            f"[{c['ci95_low']:+.2f}, {c['ci95_high']:+.2f}] | {c['t_p_raw']:.4g} | {c['t_p_holm']:.4g} | {c['wilcoxon_p']:.4g} |"
        )
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(OUT / "evaluation_manifest.json", {"status": "COMPLETE", "completed_unix": time.time()})
    print("[E3] Phase 2 COMPLETE. REPORT.md written.", flush=True)


if __name__ == "__main__":
    proto = prepare()
    train_all(proto)
    evaluate_all(proto)

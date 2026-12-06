"""Locked formal experiment for Proposal 3 (Shrinkage Variance-Calibrated & Class-Balanced Replay).

Protocol discipline:
  * Pre-locks protocol_locked.json and protected_before.json (SHA256) before any training.
  * Reuses 2026-12-03 frozen Task-1 CfC-48 mean-pooled checkpoints read-only (0 encoder retraining).
  * Phase 1 trains and seals all 72 new runs (3 conditions x 3 datasets x 8 paired streams,
    240 task checkpoints) with ZERO test-array access; writes training_complete.json.
  * Phase 2 opens official test splits ONCE to evaluate only the 72 newly sealed runs via
    the exact published metric evaluator (evaluate_eight_methods_v1.py). Read-only baseline
    summaries (ACBM-full (mean), ACBM-mean-no-cbm, FeTrIL-CfC-mean) are reused directly with
    ZERO redundant baseline test forwards.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "4"

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / ".local_packages"), str(ROOT), str(ROOT / "src")]
sys.dont_write_bytecode = True

import numpy as np

# Match accepted BLAS initialization order before importing torch.
np.linalg.lstsq(np.eye(1), np.ones(1), rcond=None)

import copy
import csv
import hashlib
import importlib.util
import inspect
import json
import math
import time
import torch
from torch import nn

from src.trunk import run_acbm_mean_three_datasets_20261203 as shared
from src.trunk.acbm_model import build_classifier

BASE_FULL = ROOT / "experiments/baselines/acbm_mean_three_datasets_20261203"
BASE_ABL = ROOT / "experiments/baselines/acbm_mean_ablation_and_fetril_20261203"
EVAL_SCRIPT = ROOT / "experiments/baselines/tscil_eight_method_qiao_extension_v1/evaluate_eight_methods_v1.py"
OUT = ROOT / "experiments/baselines/acbm_mean_p3_varcalib_20261205"

DATASETS = ["uci_har", "wisdm_local_6class", "uwave"]
NEW_METHODS = ["ACBM-Direct-P3-VarOnly", "ACBM-Direct-P3", "ACBM-Concept-P3"]
BASE_DIRECT = "ACBM-mean-no-cbm"
BASE_CONCEPT = "ACBM-full (mean)"
BASE_FETRIL = "FeTrIL-CfC-mean"
ALL_METHODS = [BASE_FETRIL, BASE_DIRECT, "ACBM-Direct-P3-VarOnly", "ACBM-Direct-P3", BASE_CONCEPT, "ACBM-Concept-P3"]

CONTRASTS = [
    ("ACBM-Direct-P3", BASE_DIRECT),
    ("ACBM-Concept-P3", BASE_CONCEPT),
    ("ACBM-Direct-P3-VarOnly", BASE_DIRECT),
    ("ACBM-Direct-P3", "ACBM-Direct-P3-VarOnly"),
    ("ACBM-Direct-P3", BASE_FETRIL),
]
METRICS = [
    "final_all_seen_class_macro_accuracy",
    "final_old_class_macro_accuracy",
    "final_new_class_macro_accuracy",
    "class_average_forgetting",
    "qiao_A_T",
    "qiao_F_T",
]

# Pre-locked hyperparameters (identical to validation screening; zero test tuning).
SHRINKAGE_KAPPA = 5.0
SCALE_CLIP_MIN = 0.5
SCALE_CLIP_MAX = 2.0
SCALE_EPS = 1e-3
PROJ_EPOCHS = 100
PROJ_LR = 0.05
KD_BETA = 1.0
L1_EPOCHS = 300
L1_LR = 0.05
L1_LAMBDA = 0.0007

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path: Path, data) -> None:
    def clean(v):
        if isinstance(v, dict):
            return {str(k): clean(x) for k, x in v.items()}
        if isinstance(v, (tuple, list)):
            return [clean(x) for x in v]
        if isinstance(v, np.ndarray):
            return clean(v.tolist())
        if isinstance(v, np.generic):
            return clean(v.item())
        if isinstance(v, float) and not math.isfinite(v):
            return None
        return v
    shared.write_json(Path(path), clean(data))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_protected() -> dict[str, str]:
    paths: list[Path] = []
    for folder in (BASE_FULL, BASE_ABL):
        if folder.exists():
            paths.extend(p for p in folder.rglob("*") if p.is_file())
    paths += [
        shared.PIPE,
        ROOT / "src/trunk/acbm_model.py",
        ROOT / "src/trunk/descriptors.py",
        ROOT / "src/trunk/run_acbm_mean_three_datasets_20261203.py",
        ROOT / "src/trunk/run_acbm_mean_ablation_and_fetril_20261203.py",
        EVAL_SCRIPT,
    ]
    return {str(p.relative_to(ROOT)): sha256_file(p) for p in sorted(set(paths))}


def load_evaluator():
    spec = importlib.util.spec_from_file_location("p3_eval_v1", EVAL_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def shrunk_std(var_c: np.ndarray, n_c: int, pool_var: np.ndarray) -> np.ndarray:
    alpha = float(n_c) / (float(n_c) + SHRINKAGE_KAPPA)
    return np.sqrt(np.maximum(alpha * var_c + (1.0 - alpha) * pool_var, 1e-8))


def fit_sparse_classifier_weighted(
    c: np.ndarray,
    y_local: np.ndarray,
    device: torch.device,
    sample_weights: np.ndarray | None = None,
) -> nn.Linear:
    nclass = int(y_local.max()) + 1
    layer = nn.Linear(c.shape[1], nclass).to(device)
    opt = torch.optim.Adam(layer.parameters(), lr=L1_LR)
    cc = torch.from_numpy(np.ascontiguousarray(c, dtype=np.float32)).to(device)
    yy = torch.from_numpy(np.ascontiguousarray(y_local, dtype=np.int64)).to(device)
    sw_t = None
    if sample_weights is not None:
        sw = sample_weights.astype(np.float32)
        sw = sw * (len(sw) / (float(sw.sum()) + 1e-12))
        sw_t = torch.from_numpy(sw).to(device)
    for _ in range(L1_EPOCHS):
        opt.zero_grad(set_to_none=True)
        logits = layer(cc)
        if sw_t is None:
            ce = nn.functional.cross_entropy(logits, yy)
        else:
            ce = (nn.functional.cross_entropy(logits, yy, reduction="none") * sw_t).mean()
        loss = ce + L1_LAMBDA * layer.weight.abs().sum()
        loss.backward()
        opt.step()
    layer.eval()
    return layer


def mean_column_pearson(pred: np.ndarray, target: np.ndarray) -> float:
    p = pred.astype(np.float64)
    t = target.astype(np.float64)
    pc = p - p.mean(axis=0, keepdims=True)
    tc = t - t.mean(axis=0, keepdims=True)
    num = (pc * tc).sum(axis=0)
    den = np.sqrt((pc * pc).sum(axis=0) * (tc * tc).sum(axis=0))
    valid = den > 1e-12
    return float(np.mean(num[valid] / den[valid])) if np.any(valid) else 0.0


def prepare() -> dict:
    if (OUT / "protocol_locked.json").exists():
        return read_json(OUT / "protocol_locked.json")
    parent = read_json(BASE_ABL / "protocol_locked.json")
    protocol = {
        "protocol_id": "ACBM-mean-p3-varcalib-20261205",
        "status": "LOCKED_BEFORE_TRAINING",
        "locked_unix": time.time(),
        "date": "2026-12-05",
        "parent_protocol": str(BASE_ABL / "protocol_locked.json"),
        "datasets": parent["datasets"],
        "class_incremental_setup": parent["class_incremental_setup"],
        "model_seeds": shared.MODEL_SEEDS,
        "order_seeds": shared.ORDER_SEEDS,
        "split_paths": parent["split_paths"],
        "split_sha256": parent["split_sha256"],
        "pooling": "arithmetic mean of ALL temporal states; attention parameters absent",
        "encoder_reuse": "Read-only Task-1 full-mean checkpoints from acbm_mean_three_datasets_20261203; 0 backbone retraining.",
        "proposal3_spec": {
            "feature_dim": 56,
            "stored_per_class": "mean (56 float32) + diagonal variance (56 float32) + sample count (1 int32); +228 bytes/class over centroid-only",
            "variance_shrinkage": f"Empirical-Bayes toward mean variance across seen classes with kappa={SHRINKAGE_KAPPA}",
            "scale_calibration": f"clip(std_old / (std_src + {SCALE_EPS}), {SCALE_CLIP_MIN}, {SCALE_CLIP_MAX})",
            "class_balance": "Inverse class-frequency mean-normalized sample weights in L1 cross-entropy",
            "hyperparameter_selection": "Fixed prior to any test access based on validation-only screening (acbm_mean_dual_mode_p1p3_val_20261205)",
        },
        "conditions": {
            "ACBM-Direct-P3-VarOnly": {"dim": 56, "cbm": False, "var_calib": True, "class_balance": False},
            "ACBM-Direct-P3": {"dim": 56, "cbm": False, "var_calib": True, "class_balance": True},
            "ACBM-Concept-P3": {"dim": 56, "cbm": True, "kd_beta": KD_BETA, "var_calib": True, "class_balance": True},
        },
        "reused_baselines_read_only": [BASE_FETRIL, BASE_DIRECT, BASE_CONCEPT],
        "contrasts": CONTRASTS,
        "metrics": METRICS + ["A_1..A_T"],
        "statistics": "n=8 paired runs; sample SD; two-sided 95% paired t intervals and p; one Holm family per dataset of 6 headline metrics x 5 contrasts = 30 tests.",
        "test_seal": "All 72 new fits (240 task checkpoints) sealed before official test arrays are loaded once.",
        "source_runner_sha256": sha256_file(Path(__file__)),
    }
    OUT.mkdir(parents=True, exist_ok=False)
    write_json(OUT / "protected_before.json", snapshot_protected())
    write_json(OUT / "protocol_locked.json", protocol)
    print(f"LOCKED protocol before training -> {OUT}", flush=True)
    return protocol


def train_phase(protocol: dict) -> None:
    if (OUT / "training_complete.json").exists():
        print("Phase 1 already sealed; skipping.", flush=True)
        return

    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    pipe = shared.load_pipeline()
    pipe.b.SequenceClassifier = shared.mean_model_class()
    cfg = dict(pipe.cbm.CONFIG)
    cfg["concept_projector_epochs"] = PROJ_EPOCHS
    cfg["concept_projector_lr"] = PROJ_LR
    cfg["concept_distillation_weight"] = KD_BETA
    cfg["classifier_epochs"] = L1_EPOCHS
    cfg["classifier_lr"] = L1_LR
    cfg["sparsity_lambda"] = L1_LAMBDA

    dev_name = torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "cpu"
    print(f"Phase 1 training started on {dev_name} (72 new groups, test arrays NOT loaded)", flush=True)

    groups_done = 0
    ckpts_done = 0
    for dataset in DATASETS:
        raw, y, names, adapter = shared.load_train_data(dataset)
        split = np.load(protocol["split_paths"][dataset])
        train = split["train"].astype(np.int64)
        signal_all = shared.describe(adapter, raw)[0]

        for run in range(1, 9):
            source_dir = BASE_FULL / "training" / dataset / f"run_{run:02d}"
            manifest = read_json(source_dir / "run_manifest.json")
            seed = int(manifest["model_seed"])
            assert seed == shared.MODEL_SEEDS[run - 1]
            order = list(manifest["class_order"])
            tasks = [list(t) for t in manifest["tasks"]]

            ids1 = train[np.isin(y[train], tasks[0])]
            mu = raw[ids1].astype(np.float64).mean((0, 1), keepdims=True)
            sd = raw[ids1].astype(np.float64).std((0, 1), keepdims=True) + 1e-6
            assert np.array_equal(mu.ravel(), manifest["input_mean_task1"])
            assert np.array_equal(sd.ravel(), manifest["input_denom_task1"])
            x = ((raw - mu) / sd).astype(np.float32)

            ck = torch.load(source_dir / "ACBM-CfC-full_task1.pt", map_location="cpu", weights_only=False)
            stats = (signal_all[ids1].mean(0), signal_all[ids1].std(0) + 1e-3)
            assert all(np.array_equal(a, b) for a, b in zip(stats, ck["signal_stats"]))

            enc_model = build_classifier("CfC", raw.shape[-1], 48, len(names)).to(DEVICE)
            enc_model.load_state_dict(ck["encoder"], strict=True)
            enc_model.eval()
            assert not any("attention" in k for k in enc_model.state_dict())

            # Extract task-specific 56-D joint features preserving exact task batch shapes.
            audit_t0 = time.perf_counter()
            task_cache = {}
            for ti, new in enumerate(tasks, 1):
                ids = train[np.isin(y[train], new)]
                latent = pipe.extract_cfc_latent(enc_model, x, ids, DEVICE)
                sig_raw = signal_all[ids]
                sig = np.clip((sig_raw - stats[0]) / (stats[1] + 1e-6), -6.0, 6.0).astype(np.float32)
                joint_ti = np.concatenate([latent, sig], axis=1).astype(np.float32)
                assert np.all(np.isfinite(joint_ti))
                if ti == 1:
                    for c in new:
                        assert np.allclose(joint_ti[y[ids] == c].mean(0), ck["class_means"][c], rtol=1e-5, atol=1e-6)
                task_cache[ti] = (ids, joint_ti, sig_raw)
            audit_seconds = time.perf_counter() - audit_t0
            del enc_model

            for method in NEW_METHODS:
                dest = OUT / "training" / method / dataset / f"run_{run:02d}"
                if (dest / "run_manifest.json").exists() and read_json(dest / "run_manifest.json").get("status") == "TRAINING_SEALED_TEST_NOT_READ":
                    groups_done += 1
                    ckpts_done += len(tasks)
                    continue
                dest.mkdir(parents=True, exist_ok=True)
                t_start = time.perf_counter()
                if DEVICE.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()

                use_cbm = method == "ACBM-Concept-P3"
                use_bal = method != "ACBM-Direct-P3-VarOnly"

                # Match exact RNG seeding convention of 2026-12-03 ablation runner.
                pipe.b.set_seed(seed)
                _dummy = build_classifier("CfC", raw.shape[-1], 48, len(names)).to(DEVICE)
                del _dummy

                centers: dict[int, np.ndarray] = {}
                variances: dict[int, np.ndarray] = {}
                counts: dict[int, int] = {}
                profiles: dict[int, tuple[np.ndarray, np.ndarray]] = {}
                projector: nn.Linear | None = None
                records = []

                for ti, new in enumerate(tasks, 1):
                    seen = order[: 2 * ti]
                    old = seen[:-2]
                    ids, z_cur, sig_cur = task_cache[ti]
                    y_cur = y[ids]

                    cur_centers, cur_vars, cur_counts = {}, {}, {}
                    for c in new:
                        m = y_cur == c
                        xc = z_cur[m]
                        cur_centers[c] = xc.mean(axis=0).astype(np.float32)
                        cur_vars[c] = xc.var(axis=0, ddof=0).astype(np.float32)
                        cur_counts[c] = int(len(xc))
                        if use_cbm:
                            sc = sig_cur[m]
                            profiles[c] = (sc.mean(axis=0), sc.std(axis=0) + 1e-3)

                    all_vars = {**variances, **cur_vars}
                    pool_var = np.mean([all_vars[c].astype(np.float64) for c in seen], axis=0)

                    if use_cbm:
                        targets = pipe.cbm.concept_targets(sig_cur, seen, profiles)
                        teacher = None
                        if projector is not None and old:
                            with torch.no_grad():
                                teacher = torch.sigmoid(
                                    projector(torch.from_numpy(z_cur).to(DEVICE))
                                ).cpu().numpy()[:, : 8 * len(old)]
                        projector = pipe.fit_projector_cubic(
                            z_cur, targets, teacher, 8 * len(old), cfg, DEVICE, previous=None
                        )
                        projector.eval()
                        if ti == 1:
                            assert all(
                                torch.equal(t.cpu(), ck["projector"][k].cpu())
                                for k, t in projector.state_dict().items()
                            ), f"Task-1 projector mismatch on {dataset} run={run}"
                        with torch.no_grad():
                            cur_feats = torch.sigmoid(
                                projector(torch.from_numpy(z_cur).to(DEVICE))
                            ).cpu().numpy().astype(np.float32)
                    else:
                        projector = None
                        cur_feats = z_cur

                    parts = [cur_feats]
                    labels = [y_cur]
                    pseudo_count = 0
                    for c in old:
                        src_cls = max(
                            new,
                            key=lambda k: float(
                                np.dot(centers[c], cur_centers[k])
                                / (np.linalg.norm(centers[c]) * np.linalg.norm(cur_centers[k]) + 1e-8)
                            ),
                        )
                        src = z_cur[y_cur == src_cls]
                        std_old = shrunk_std(variances[c].astype(np.float64), counts[c], pool_var)
                        std_src = shrunk_std(cur_vars[src_cls].astype(np.float64), cur_counts[src_cls], pool_var)
                        ratio = np.clip(std_old / (std_src + SCALE_EPS), SCALE_CLIP_MIN, SCALE_CLIP_MAX).astype(np.float32)
                        pseudo_z = (src - cur_centers[src_cls]) * ratio + centers[c]
                        if use_cbm:
                            with torch.no_grad():
                                pseudo_feat = torch.sigmoid(
                                    projector(torch.from_numpy(pseudo_z).to(DEVICE))
                                ).cpu().numpy().astype(np.float32)
                        else:
                            pseudo_feat = pseudo_z
                        parts.append(pseudo_feat)
                        labels.append(np.full(len(src), c, dtype=np.int64))
                        pseudo_count += len(src)

                    centers.update(cur_centers)
                    variances.update(cur_vars)
                    counts.update(cur_counts)

                    all_x = np.concatenate(parts, axis=0).astype(np.float32)
                    all_y = np.concatenate(labels, axis=0)
                    loc = {c: i for i, c in enumerate(seen)}
                    y_local = np.asarray([loc[int(v)] for v in all_y], dtype=np.int64)
                    assert np.all(np.isfinite(all_x))

                    if use_bal:
                        binc = np.bincount(y_local, minlength=len(seen)).astype(np.float64)
                        sw = (1.0 / np.maximum(binc, 1.0))[y_local]
                    else:
                        sw = None

                    predictor = fit_sparse_classifier_weighted(all_x, y_local, DEVICE, sample_weights=sw)

                    torch.save(
                        {
                            "encoder": ck["encoder"],
                            "projector": {k: v.detach().cpu() for k, v in projector.state_dict().items()} if projector is not None else None,
                            "classifier": {k: v.detach().cpu() for k, v in predictor.state_dict().items()},
                            "seen": seen,
                            "class_means": copy.deepcopy(centers),
                            "class_vars": copy.deepcopy(variances),
                            "class_counts": copy.deepcopy(counts),
                            "profiles": copy.deepcopy(profiles) if use_cbm else {},
                            "pooling": "mean",
                            "signal_stats": stats,
                            "seed": seed,
                        },
                        dest / f"{method}_task{ti}.pt",
                    )
                    records.append({"task": ti, "pseudo_features": pseudo_count, "encoder_epochs": 0})
                    ckpts_done += 1

                elapsed = time.perf_counter() - t_start
                peak_mem = int(torch.cuda.max_memory_allocated()) if DEVICE.type == "cuda" else 0
                write_json(dest / "training_task_records.json", records)
                write_json(
                    dest / "run_manifest.json",
                    {
                        **manifest,
                        "status": "TRAINING_SEALED_TEST_NOT_READ",
                        "method": method,
                        "protocol_id": protocol["protocol_id"],
                        "device": dev_name,
                        "elapsed_seconds": elapsed,
                        "shared_audit_cache_seconds": audit_seconds,
                        "peak_gpu_allocated_bytes_training": peak_mem,
                        "encoder_retrained": False,
                        "test_arrays_loaded": False,
                        "test_forwards": 0,
                        "completed_unix": time.time(),
                    },
                )
                groups_done += 1
            print(f"SEALED {dataset} run={run}/8 ({groups_done}/72 groups)", flush=True)

    write_json(
        OUT / "training_complete.json",
        {
            "groups": groups_done,
            "task_checkpoints": ckpts_done,
            "test_read": False,
            "completed_unix": time.time(),
        },
    )
    print(f"Phase 1 COMPLETE: {groups_done} groups, {ckpts_done} checkpoints sealed.", flush=True)


def evaluate_phase(protocol: dict) -> None:
    assert read_json(OUT / "training_complete.json")["groups"] == 72
    manifest_path = OUT / "evaluation_manifest.json"
    if manifest_path.exists():
        raise FileExistsError("Evaluation phase already opened; refusing duplicate test pass.")
    write_json(
        manifest_path,
        {"status": "EVALUATING", "started_unix": time.time(), "training_groups": 72, "all_training_complete_before_test": True},
    )

    e = load_evaluator()
    torch.set_num_threads(4)
    pipe = shared.load_pipeline()
    pipe.b.SequenceClassifier = shared.mean_model_class()

    # Read-only reuse of baseline run_summaries, task_metrics, and resource_ledger (0 baseline test forwards).
    reused_set = {BASE_FETRIL, BASE_DIRECT, BASE_CONCEPT}
    summaries = [r for r in read_json(BASE_ABL / "run_summaries.json") if r["method"] in reused_set]
    assert len(summaries) == 72, f"Expected 72 reused baseline summaries, got {len(summaries)}"
    taskrows = []
    with (BASE_ABL / "task_metrics.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["method"] in reused_set:
                taskrows.append(row)
    resources = []
    with (BASE_ABL / "resource_ledger.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["method"] in reused_set:
                resources.append(row)

    def state_for(method, dataset, channels, classes, seen, ck):
        model = build_classifier("CfC", channels, 48, classes).to(DEVICE)
        model.load_state_dict(ck["encoder"], strict=True)
        model.eval()
        projector = None
        if ck["projector"] is not None:
            projector = nn.Linear(56, 8 * len(seen), bias=False).to(DEVICE)
            projector.load_state_dict(ck["projector"], strict=True)
            projector.eval()
        dim = 8 * len(seen) if projector is not None else 56
        head = nn.Linear(dim, len(seen)).to(DEVICE)
        head.load_state_dict(ck["classifier"], strict=True)
        head.eval()
        return ("acbm", model, projector, head)

    last_concept_preds: dict[str, np.ndarray] = {}

    def logits_for(method, dataset, state, x, raw, y, seen, signal_stats=None):
        t0 = time.perf_counter()
        model = state[1]
        ids = np.arange(len(y))
        z = pipe.extract_cfc_latent(model, x, ids, DEVICE)
        adapter = {"uci_har": "uci_har", "wisdm_local_6class": "wisdm", "uwave": "uwave"}[dataset]
        sig = shared.describe(adapter, raw)[0]
        sm, ss = signal_stats
        sig = np.clip((sig - sm) / (ss + 1e-6), -6.0, 6.0).astype(np.float32)
        zz = torch.from_numpy(np.concatenate([z, sig], axis=1)).to(DEVICE)
        with torch.no_grad():
            cc = torch.sigmoid(state[2](zz)) if state[2] is not None else zz
            if method == "ACBM-Concept-P3" and state[2] is not None:
                last_concept_preds["s"] = cc.cpu().numpy()
            logits = state[3](cc).cpu().numpy()
        return logits, time.perf_counter() - t0

    source = inspect.getsource(e.evaluate_run)
    source = source.replace('if method.startswith("ACBM-"):', "if True:")
    source = source.replace(
        '([ck[k] for k in ("encoder", "projector", "classifier")] if method.startswith("ACBM-")\n                       else [ck["model"]])',
        '[ck[k] for k in ("encoder", "projector", "classifier") if ck.get(k) is not None]',
    )
    exec(compile(source, "<p3_shared_eval>", "exec"), e.__dict__)
    e.model_for_condition = state_for
    e.evaluate_logits = logits_for
    e.task_checkpoint_path = lambda method, folder, ti: folder / f"{method}_task{ti}.pt"
    for m in NEW_METHODS:
        e.METHOD_TO_ROOT[m] = OUT / "training" / m

    concept_pearson_test: dict[str, list[float]] = {d: [] for d in DATASETS}

    for dataset in DATASETS:
        raw, y = e.load_test_data(dataset)
        adapter = {"uci_har": "uci_har", "wisdm_local_6class": "wisdm", "uwave": "uwave"}[dataset]
        raw_sig_test = shared.describe(adapter, raw)[0]
        print(f"TEST_OPEN {dataset} rows={len(y)} after all 72 fits sealed", flush=True)
        for run in range(1, 9):
            for method in NEW_METHODS:
                folder = OUT / "training" / method / dataset / f"run_{run:02d}"
                summary, tasks_m, matrix, res = e.evaluate_run(protocol, dataset, method, run, raw, y)
                summaries.append(summary)
                taskrows.extend(tasks_m)

                info = read_json(folder / "run_manifest.json")
                for rr in res:
                    ti = rr["task"]
                    ck = torch.load(folder / f"{method}_task{ti}.pt", map_location="cpu", weights_only=False)
                    statsbytes = sum(np.asarray(v).nbytes for v in ck.get("class_means", {}).values())
                    statsbytes += sum(np.asarray(v).nbytes for v in ck.get("class_vars", {}).values())
                    statsbytes += 4 * len(ck.get("class_counts", {}))
                    if ck.get("signal_stats") is not None:
                        statsbytes += sum(np.asarray(v).nbytes for v in ck["signal_stats"])
                    statsbytes += sum(np.asarray(v).nbytes for pair in ck.get("profiles", {}).values() for v in pair)
                    statsbytes += 16 * raw.shape[-1]
                    rr.update(
                        raw_replay_windows=0,
                        raw_replay_window_bytes=0,
                        class_and_normalization_statistics_bytes=statsbytes,
                        peak_gpu_memory_train_bytes=info["peak_gpu_allocated_bytes_training"],
                        device=info["device"],
                        shared_audit_cache_seconds=info["shared_audit_cache_seconds"],
                        encoder_retrained=False,
                        budget_note="Incremental new head fitting only; reused frozen CfC-48 backbone.",
                    )
                resources.extend(res)
                write_json(
                    OUT / "evaluation_runs" / method / dataset / f"run_{run:02d}.json",
                    {"summary": summary, "tasks": tasks_m, "matrix": matrix, "resources": res},
                )
                print(
                    f"EVALUATED {dataset} run={run} {method} macro={100*summary[METRICS[0]]:.2f}% A_T={100*summary['qiao_A_T']:.2f}% F_T={100*summary['qiao_F_T']:.2f}",
                    flush=True,
                )

                # Record test concept-formula Pearson r using cached final-task predictions (0 extra forwards).
                if method == "ACBM-Concept-P3":
                    t_last = 4 if dataset == "uwave" else 3
                    ck_last = torch.load(folder / f"{method}_task{t_last}.pt", map_location="cpu", weights_only=False)
                    u_true = pipe.cbm.concept_targets(raw_sig_test, ck_last["seen"], ck_last["profiles"])
                    concept_pearson_test[dataset].append(mean_column_pearson(last_concept_preds["s"], u_true))
        del raw, y

    for row in summaries:
        d, m, r = row["dataset"], row["method"], int(row["run_index"])
        selected = sorted(
            [t for t in taskrows if t["dataset"] == d and t["method"] == m and int(t["run_index"]) == r],
            key=lambda t: int(t["task_index"]),
        )
        for i, t in enumerate(selected, 1):
            row[f"A_{i}"] = float(t["qiao_A_i"])
        row["model_seed"] = shared.MODEL_SEEDS[r - 1]
        row["class_order_seed"] = shared.ORDER_SEEDS[r - 1]

    write_json(OUT / "run_summaries.json", summaries)
    e.write_csv(OUT / "task_metrics.csv", taskrows)
    e.write_csv(OUT / "resource_ledger.csv", resources)

    aggregate_and_report(e, summaries, resources, concept_pearson_test)

    after = snapshot_protected()
    before = read_json(OUT / "protected_before.json")
    assert before == after, "Read-only source artifact drift detected!"
    write_json(OUT / "protected_verification.json", {"passed": True, "files": len(before), "all_sha256_unchanged": True})
    write_json(
        manifest_path,
        {
            "status": "COMPLETE",
            "new_runs": 72,
            "reused_baseline_runs": 72,
            "new_task_checkpoints": 240,
            "baseline_test_forwards": 0,
            "all_training_complete_before_test": True,
            "finished_unix": time.time(),
        },
    )


def aggregate_and_report(e, summaries, resources, concept_pearson_test: dict[str, list[float]]) -> None:
    table = []
    contrasts = []
    for d in DATASETS:
        metrics = METRICS + [f"A_{i}" for i in range(1, 5 if d == "uwave" else 4)]
        for m in ALL_METHODS:
            rows = [r for r in summaries if r["dataset"] == d and r["method"] == m]
            assert len(rows) == 8, f"{d} {m} count={len(rows)}"
            row = {"dataset": d, "method": m, "n_runs": 8}
            for k in metrics:
                vals = [r[k] for r in rows]
                row[k + "_mean"] = float(np.mean(vals))
                row[k + "_sd"] = e.sample_sd(vals)
            table.append(row)

        family = []
        for k in metrics:
            taskfamily = []
            for ci, (a, b) in enumerate(CONTRASTS, 1):
                aa = sorted([r for r in summaries if r["dataset"] == d and r["method"] == a], key=lambda r: r["run_index"])
                bb = sorted([r for r in summaries if r["dataset"] == d and r["method"] == b], key=lambda r: r["run_index"])
                assert all(x["class_order"] == z["class_order"] and x["model_seed"] == z["model_seed"] for x, z in zip(aa, bb))
                diffs = [100.0 * (x[k] - z[k]) for x, z in zip(aa, bb)]
                wins = sum(1 for v in diffs if v > 1e-12)
                losses = sum(1 for v in diffs if v < -1e-12)
                row = {
                    "dataset": d,
                    "contrast_id": ci,
                    "method_a": a,
                    "method_b": b,
                    "metric": k,
                    "wins": wins,
                    "losses": losses,
                    "per_run_difference_pp": diffs,
                    **e.paired_stats([r[k] for r in aa], [r[k] for r in bb]),
                }
                if k in METRICS:
                    row["holm_family"] = f"{d}:six_metrics_five_contrasts"
                    row["holm_family_size"] = 30
                    family.append(row)
                else:
                    row["holm_family"] = f"{d}:{k}"
                    row["holm_family_size"] = 5
                    taskfamily.append(row)
                contrasts.append(row)
            if taskfamily:
                e.holm_adjust(taskfamily)
        e.holm_adjust(family)

    e.write_csv(OUT / "method_summary.csv", table)
    e.write_csv(OUT / "paired_contrasts.csv", contrasts)

    lines = [
        "# 方案三（收缩方差校准与类别平衡伪特征平移）正式测试集评测报告",
        "",
        "- 日期：2026-12-05 | 协议：`ACBM-mean-p3-varcalib-20261205`（训练前锁定，全部 72 组新训练封存后仅开启一次测试集评估）",
        "- 骨干与基线：完全复用 2026-12-03 冻结 Task-1 CfC-48 均值池化检查点（0 骨干重训）；原版基线 `FeTrIL-CfC-mean`、`ACBM-mean-no-cbm`（Direct 原版）、`ACBM-full (mean)`（Concept 原版）只读复用原测试结果（0 重复推理）。",
        "- 配对设置：3 数据集 × 8 配对流（`seed 11..88` 配对 `order 101..808`）；双侧 95% 配对 t 区间、原始 p 值与单数据集 Holm 校正 p 值（k=30）。官方测试集存在历史接触，非盲测；所有负结果与零结果均完整保留。",
        "",
    ]

    for d in DATASETS:
        lines += [
            f"## {d}：测试集表现（均值 ± 样本 SD，n=8）",
            "",
            "| 条件 | 末任务全部类 % | 旧类 % | 新类 % | 类遗忘 pp | Qiao A_T % | Qiao F_T pp |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for row in table:
            if row["dataset"] == d:
                lines.append(
                    "|" + row["method"] + "|" + "|".join(f"{100*row[k+'_mean']:.3f} ± {100*row[k+'_sd']:.3f}" for k in METRICS) + "|"
                )
        lines += [
            "",
            "| 对比（前减后） | 指标 | 差值 pp | wins/8 | 双侧 95% CI pp | p | Holm p |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for r in contrasts:
            if r["dataset"] == d and r["metric"] in METRICS:
                lines.append(
                    f"|{r['contrast_id']}: {r['method_a']} − {r['method_b']}|{r['metric']}|{100*r['paired_mean_difference']:+.3f}|{r['wins']}/8|[{100*r['ci95_low']:+.3f}, {100*r['ci95_high']:+.3f}]|{r['p_two_sided']:.6g}|{r['p_holm']:.6g}|"
                )
        lines.append("")

    # Compact headline summary table across datasets
    lines += [
        "## 跨数据集核心增益一览（末任务全部类宏准确率 & 任务遗忘 F_T）",
        "",
        "| 核心对比 | UCI-HAR ΔAcc (wins, p) / ΔF_T | WISDM-6 ΔAcc (wins, p) / ΔF_T | UWave ΔAcc (wins, p) / ΔF_T | 三库平均 ΔAcc / ΔF_T |",
        "|---|---|---|---|---|",
    ]
    for ci, (a, b) in enumerate(CONTRASTS[:3], 1):
        cells = []
        acc_ds, ft_ds = [], []
        for d in DATASETS:
            ra = next(x for x in contrasts if x["dataset"] == d and x["contrast_id"] == ci and x["metric"] == "final_all_seen_class_macro_accuracy")
            rf = next(x for x in contrasts if x["dataset"] == d and x["contrast_id"] == ci and x["metric"] == "qiao_F_T")
            da, df = 100.0 * ra["paired_mean_difference"], 100.0 * rf["paired_mean_difference"]
            acc_ds.append(da)
            ft_ds.append(df)
            cells.append(f"{da:+.2f} pp ({ra['wins']}/8, p={ra['p_two_sided']:.4f}) / {df:+.2f}")
        lines.append(f"| {a} − {b} | " + " | ".join(cells) + f" | {np.mean(acc_ds):+.2f} / {np.mean(ft_ds):+.2f} |")

    lines += [
        "",
        "## ACBM-Concept-P3 测试集物理概念对齐相关度（末任务全已见类均值 ± SD）",
        "",
    ]
    for d in DATASETS:
        vals = concept_pearson_test[d]
        lines.append(f"- {d}: Pearson r = {np.mean(vals):.4f} ± {np.std(vals, ddof=1):.4f} (n=8)")

    lines += [
        "",
        "## 资源账本（末任务统计）",
        "",
        "| 数据集 | 条件 | 参数数 | 持久张量+统计字节（均值） | 原始回放窗口 | 新增拟合秒/运行（均值±SD） | 设备 |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for d in DATASETS:
        t_last = 4 if d == "uwave" else 3
        for m in ALL_METHODS:
            rs = [r for r in resources if r["dataset"] == d and r["method"] == m and int(r["task"]) == t_last]
            secs = [float(r["training_seconds"]) for r in rs]
            pers = [float(r["persistent_state_tensor_bytes"]) + float(r["class_and_normalization_statistics_bytes"] or 0) for r in rs]
            lines.append(
                f"|{d}|{m}|{np.mean([float(r['parameter_count']) for r in rs]):.0f}|{np.mean(pers):.0f}|0|{np.mean(secs):.3f} ± {np.std(secs, ddof=1):.3f}|{rs[0]['device']}|"
            )
    lines.append("")
    (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"REPORT written -> {OUT / 'REPORT.md'}", flush=True)


def main():
    t0 = time.perf_counter()
    protocol = prepare()
    train_phase(protocol)
    evaluate_phase(protocol)
    print(f"ALL COMPLETE in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

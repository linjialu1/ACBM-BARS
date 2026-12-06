"""2x2 factorial decoupling: Feature Space {48-d CfC, 56-d Joint} x Head {Ridge, L1 Sparse}.

Reuses frozen Task-1 CfC mean encoders from acbm_mean_three_datasets_20261203,
reuses FeTrIL-CfC-mean (48d+Ridge) and ACBM-mean-no-cbm (56d+L1) read-only from
acbm_mean_ablation_and_fetril_20261203, trains the two missing corners
(Joint56-Ridge-mean and CfC48-L1-mean) sealed before any test access, then runs
one sealed evaluation pass on the official test splits.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "4"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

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

from src.trunk import run_acbm_mean_three_datasets_20261203 as shared
from src.trunk.acbm_model import build_classifier

BASE_FULL = ROOT / "experiments/baselines/acbm_mean_three_datasets_20261203"
BASE_ABL = ROOT / "experiments/baselines/acbm_mean_ablation_and_fetril_20261203"
BASE_INTERP = ROOT / "experiments/baselines/acbm_mean_interpretability_audit_20261203"
PAPER_SYNC = ROOT / "paper_sync/2026-12-03"
EVAL_SCRIPT = ROOT / "experiments/baselines/tscil_eight_method_qiao_extension_v1/evaluate_eight_methods_v1.py"
OUT = ROOT / "experiments/baselines/acbm_mean_factorial_2x2_20261203"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATASETS = ["uci_har", "wisdm_local_6class", "uwave"]
NEW_METHODS = ["Joint56-Ridge-mean", "CfC48-L1-mean"]
REUSED_FETRIL = "FeTrIL-CfC-mean"
REUSED_DIRECT = "ACBM-mean-no-cbm"
ALL_CORNERS = [REUSED_FETRIL, "Joint56-Ridge-mean", "CfC48-L1-mean", REUSED_DIRECT]
METRICS = [
    "final_all_seen_class_macro_accuracy",
    "final_old_class_macro_accuracy",
    "final_new_class_macro_accuracy",
    "class_average_forgetting",
    "qiao_A_T",
    "qiao_F_T",
]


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
    for folder in (BASE_FULL, BASE_ABL, BASE_INTERP, PAPER_SYNC):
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
    spec = importlib.util.spec_from_file_location("factorial_eval_v1", EVAL_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load evaluator: {EVAL_SCRIPT}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def prepare() -> dict:
    if (OUT / "protocol_locked.json").exists():
        return read_json(OUT / "protocol_locked.json")
    parent = read_json(BASE_ABL / "protocol_locked.json")
    protocol = {
        "protocol_id": "ACBM-mean-factorial-2x2-20261203",
        "status": "LOCKED_BEFORE_TRAINING",
        "locked_unix": time.time(),
        "date": "2026-12-03",
        "parent_protocol": str(BASE_ABL / "protocol_locked.json"),
        "datasets": parent["datasets"],
        "class_incremental_setup": parent["class_incremental_setup"],
        "model_seeds": shared.MODEL_SEEDS,
        "order_seeds": shared.ORDER_SEEDS,
        "split_paths": parent["split_paths"],
        "split_sha256": parent["split_sha256"],
        "pooling": "arithmetic mean of ALL temporal states; attention parameters absent",
        "design": "2x2 factorial: Feature Space {48-d CfC, 56-d Joint} x Classifier Head {Ridge lambda=0.1, L1 Sparse lambda=0.0007}",
        "corners": {
            REUSED_FETRIL: {"feature_dim": 48, "descriptors": False, "head": "Ridge lambda=0.1", "source": "read_only_reused"},
            "Joint56-Ridge-mean": {"feature_dim": 56, "descriptors": True, "head": "Ridge lambda=0.1", "source": "new_trained"},
            "CfC48-L1-mean": {"feature_dim": 48, "descriptors": False, "head": "L1 sparse lambda=0.0007, lr=0.05, epochs=300", "source": "new_trained"},
            REUSED_DIRECT: {"feature_dim": 56, "descriptors": True, "head": "L1 sparse lambda=0.0007, lr=0.05, epochs=300", "source": "read_only_reused"},
        },
        "source_runner_sha256": sha256_file(Path(__file__)),
    }
    OUT.mkdir(parents=True, exist_ok=False)
    write_json(OUT / "protected_before.json", snapshot_protected())
    write_json(OUT / "protocol_locked.json", protocol)
    print("LOCKED 2x2 factorial protocol before training", flush=True)
    return protocol


def train_all(protocol: dict) -> None:
    if (OUT / "training_complete.json").exists():
        print("Training already sealed; skipping Phase 1.", flush=True)
        return

    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    pipe = shared.load_pipeline()
    pipe.b.SequenceClassifier = shared.mean_model_class()
    cfg = dict(pipe.cbm.CONFIG)
    cfg["classifier_epochs"] = 300
    assert abs(float(cfg["classifier_lr"]) - 0.05) < 1e-12
    assert abs(float(cfg["sparsity_lambda"]) - 0.0007) < 1e-12

    groups = 0
    total_ckpts = 0
    for dataset in DATASETS:
        raw, y, names, adapter = shared.load_train_data(dataset)
        split = np.load(protocol["split_paths"][dataset])
        train = split["train"].astype(np.int64)
        pipe.b.CLASSES = names
        pipe.cbm.CLASSES = [n.upper() for n in names]
        pipe.cbm.raw_concept_features = lambda arr, ad=adapter: shared.describe(ad, arr)[0]

        for run in range(1, 9):
            source_dir = BASE_FULL / "training" / dataset / f"run_{run:02d}"
            manifest = read_json(source_dir / "run_manifest.json")
            seed = int(manifest["model_seed"])
            assert seed == shared.MODEL_SEEDS[run - 1]
            order = list(manifest["class_order"])
            tasks = [list(t) for t in manifest["tasks"]]
            pipe.b.TASKS = tasks
            pipe.cbm.TASKS = tasks
            pipe.SEED = seed

            ids1 = train[np.isin(y[train], tasks[0])]
            mu = raw[ids1].astype(np.float64).mean((0, 1), keepdims=True)
            sd = raw[ids1].astype(np.float64).std((0, 1), keepdims=True) + 1e-6
            assert np.array_equal(mu.ravel(), manifest["input_mean_task1"])
            assert np.array_equal(sd.ravel(), manifest["input_denom_task1"])
            x = ((raw - mu) / sd).astype(np.float32)

            ck = torch.load(source_dir / "ACBM-CfC-full_task1.pt", map_location="cpu", weights_only=False)
            signal = shared.describe(adapter, raw)[0]
            stats = (signal[ids1].mean(0), signal[ids1].std(0) + 1e-3)
            assert all(np.array_equal(a, b) for a, b in zip(stats, ck["signal_stats"]))

            enc_model = build_classifier("CfC", raw.shape[-1], 48, len(names)).to(DEVICE)
            enc_model.load_state_dict(ck["encoder"], strict=True)
            enc_model.eval()
            assert not any("attention" in k for k in enc_model.state_dict())

            # Preserve exact task-specific batch dimensions for feature extraction.
            task_joint = {}
            for ti, new in enumerate(tasks, 1):
                ids = train[np.isin(y[train], new)]
                latent = pipe.extract_cfc_latent(enc_model, x, ids, DEVICE)
                sig_raw = shared.describe(adapter, raw[ids])[0]
                sig = np.clip((sig_raw - stats[0]) / (stats[1] + 1e-6), -6, 6).astype(np.float32)
                joint_ti = np.concatenate([latent, sig], axis=1).astype(np.float32)
                assert np.all(np.isfinite(joint_ti))
                if ti == 1:
                    for c in new:
                        assert np.allclose(joint_ti[y[ids] == c].mean(0), ck["class_means"][c], rtol=1e-5, atol=1e-6)
                task_joint[ti] = (ids, joint_ti)
            del enc_model

            for method in NEW_METHODS:
                dest = OUT / "training" / method / dataset / f"run_{run:02d}"
                if (dest / "run_manifest.json").exists() and read_json(dest / "run_manifest.json").get("status") == "TRAINING_SEALED_TEST_NOT_READ":
                    groups += 1
                    total_ckpts += len(tasks)
                    continue
                dest.mkdir(parents=True, exist_ok=True)
                start = time.perf_counter()
                torch.cuda.reset_peak_memory_stats()

                pipe.b.set_seed(seed)
                _dummy = build_classifier("CfC", raw.shape[-1], 48, len(names)).to(DEVICE)
                del _dummy

                centers = {}
                records = []
                use_56d = method == "Joint56-Ridge-mean"

                for ti, new in enumerate(tasks, 1):
                    seen = order[: 2 * ti]
                    old = seen[:-2]
                    ids, joint_ti = task_joint[ti]
                    feats = joint_ti if use_56d else joint_ti[:, :48]
                    current = {c: feats[y[ids] == c].mean(0) for c in new}
                    parts = [feats]
                    labels = [y[ids]]
                    pseudo_count = 0
                    for c in old:
                        src_cls = max(
                            new,
                            key=lambda k: float(
                                np.dot(centers[c], current[k])
                                / (np.linalg.norm(centers[c]) * np.linalg.norm(current[k]) + 1e-8)
                            ),
                        )
                        src = feats[y[ids] == src_cls]
                        parts.append(src - current[src_cls] + centers[c])
                        labels.append(np.full(len(src), c, dtype=np.int64))
                        pseudo_count += len(src)
                    centers.update(current)

                    all_x = np.concatenate(parts, axis=0)
                    all_y = np.concatenate(labels, axis=0)
                    assert np.all(np.isfinite(all_x))

                    if method == "Joint56-Ridge-mean":
                        zz = np.concatenate([all_x.astype(np.float64), np.ones((len(all_x), 1), dtype=np.float64)], axis=1)
                        loc = {c: i for i, c in enumerate(seen)}
                        targets = np.eye(len(seen), dtype=np.float64)[np.asarray([loc[int(v)] for v in all_y])]
                        reg = np.eye(zz.shape[1], dtype=np.float64) * 0.1
                        reg[-1, -1] = 0.0
                        ridge = np.linalg.solve(zz.T @ zz + reg, zz.T @ targets).astype(np.float32)
                        assert np.all(np.isfinite(ridge))
                        torch.save(
                            {
                                "encoder": ck["encoder"],
                                "ridge": ridge,
                                "seen": seen,
                                "class_means": copy.deepcopy(centers),
                                "pooling": "mean",
                                "signal_stats": stats,
                                "seed": seed,
                            },
                            dest / f"{method}_task{ti}.pt",
                        )
                    else:
                        predictor = pipe.cbm.fit_sparse_classifier(all_x, pipe.cbm.seen_index(all_y, seen), cfg, DEVICE)
                        torch.save(
                            {
                                "encoder": ck["encoder"],
                                "projector": None,
                                "classifier": predictor.state_dict(),
                                "seen": seen,
                                "class_means": copy.deepcopy(centers),
                                "pooling": "mean",
                                "signal_stats": None,
                                "seed": seed,
                            },
                            dest / f"{method}_task{ti}.pt",
                        )
                    records.append({"task": ti, "pseudo_features": pseudo_count, "feature_dim": feats.shape[1]})
                    total_ckpts += 1

                elapsed = time.perf_counter() - start
                peak_mem = int(torch.cuda.max_memory_allocated())
                write_json(dest / "training_task_records.json", records)
                write_json(
                    dest / "run_manifest.json",
                    {
                        **manifest,
                        "status": "TRAINING_SEALED_TEST_NOT_READ",
                        "method": method,
                        "protocol_id": protocol["protocol_id"],
                        "elapsed_seconds": elapsed,
                        "peak_gpu_allocated_bytes_training": peak_mem,
                        "encoder_retrained": False,
                        "test_arrays_loaded": False,
                        "test_forwards": 0,
                        "completed_unix": time.time(),
                    },
                )
                groups += 1
            print(f"SEALED {dataset} run={run}/8 ({groups}/48)", flush=True)

    write_json(
        OUT / "training_complete.json",
        {
            "groups": groups,
            "task_checkpoints": total_ckpts,
            "test_read": False,
            "completed_unix": time.time(),
        },
    )


def evaluate_all(protocol: dict) -> None:
    tc = read_json(OUT / "training_complete.json")
    assert tc["groups"] == 48 and tc["test_read"] is False
    manifest_path = OUT / "evaluation_manifest.json"
    if manifest_path.exists():
        print("Evaluation already completed; skipping Phase 2.", flush=True)
        return

    write_json(
        manifest_path,
        {"status": "EVALUATING", "started_unix": time.time(), "training_groups": 48, "all_training_complete_before_test": True},
    )

    e = load_evaluator()
    pipe = shared.load_pipeline()
    pipe.b.SequenceClassifier = shared.mean_model_class()
    torch.set_num_threads(4)

    def state_for(method, dataset, channels, classes, seen, ck):
        model = build_classifier("CfC", channels, 48, classes).to(DEVICE)
        model.load_state_dict(ck["encoder"], strict=True)
        model.eval()
        if method == "Joint56-Ridge-mean":
            return ("ridge56", model, ck["ridge"])
        head = torch.nn.Linear(48, len(seen)).to(DEVICE)
        head.load_state_dict(ck["classifier"], strict=True)
        head.eval()
        return ("l1_48", model, head)

    def logits_for(method, dataset, state, x, raw, y, seen, signal_stats=None):
        start = time.perf_counter()
        model = state[1]
        ids = np.arange(len(y), dtype=np.int64)
        z = pipe.extract_cfc_latent(model, x, ids, DEVICE)
        if state[0] == "ridge56":
            adapter = {"uci_har": "uci_har", "wisdm_local_6class": "wisdm", "uwave": "uwave"}[dataset]
            sig = shared.describe(adapter, raw)[0]
            sm, ss = signal_stats
            sig = np.clip((sig - sm) / (ss + 1e-6), -6, 6).astype(np.float32)
            joint = np.concatenate([z, sig], axis=1).astype(np.float32)
            with torch.no_grad():
                zz = torch.from_numpy(np.concatenate([joint, np.ones((len(joint), 1), np.float32)], axis=1)).to(DEVICE)
                logits = (zz @ torch.as_tensor(state[2], device=DEVICE)).cpu().numpy()
        else:
            with torch.no_grad():
                logits = state[2](torch.from_numpy(z).to(DEVICE)).cpu().numpy()
        return logits.astype(np.float32, copy=False), time.perf_counter() - start

    source = inspect.getsource(e.evaluate_run)
    source = source.replace('if method.startswith("ACBM-"):', "if True:")
    source = source.replace(
        '([ck[k] for k in ("encoder", "projector", "classifier")] if method.startswith("ACBM-")\n                       else [ck["model"]])',
        '[ck[k] for k in ("encoder", "projector", "classifier") if ck.get(k) is not None]',
    )
    exec(compile(source, "<factorial_eval>", "exec"), e.__dict__)
    e.model_for_condition = state_for
    e.evaluate_logits = logits_for
    e.task_checkpoint_path = lambda method, folder, ti: folder / f"{method}_task{ti}.pt"
    for m in NEW_METHODS:
        e.METHOD_TO_ROOT[m] = OUT / "training" / m

    # Reuse read-only summaries from acbm_mean_ablation_and_fetril_20261203
    reused_summaries = [
        row
        for row in read_json(BASE_ABL / "run_summaries.json")
        if row["method"] in (REUSED_FETRIL, REUSED_DIRECT)
    ]
    assert len(reused_summaries) == 48

    new_summaries = []
    taskrows = []
    resources = []

    with (BASE_ABL / "resource_ledger.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["method"] in (REUSED_FETRIL, REUSED_DIRECT):
                resources.append(r)

    for dataset in DATASETS:
        raw, y = e.load_test_data(dataset)
        for run in range(1, 9):
            for method in NEW_METHODS:
                folder = OUT / "training" / method / dataset / f"run_{run:02d}"
                orig_load = e.torch.load

                def load_ck(*args, **kwargs):
                    ck = orig_load(*args, **kwargs)
                    if "ridge" in ck:
                        w = torch.from_numpy(ck["ridge"][:-1].T.copy())
                        b = torch.from_numpy(ck["ridge"][-1].copy())
                        ck["classifier"] = {"weight": w, "bias": b}
                        ck["projector"] = None
                    return ck

                e.torch.load = load_ck
                try:
                    summary, tasks, matrix, res = e.evaluate_run(protocol, dataset, method, run, raw, y)
                finally:
                    e.torch.load = orig_load

                summary["model_seed"] = shared.MODEL_SEEDS[run - 1]
                summary["class_order_seed"] = shared.ORDER_SEEDS[run - 1]
                new_summaries.append(summary)
                taskrows.extend(tasks)

                info = read_json(folder / "run_manifest.json")
                for rr in res:
                    ti = rr["task"]
                    ck = orig_load(folder / f"{method}_task{ti}.pt", map_location="cpu", weights_only=False)
                    statsbytes = sum(np.asarray(v).nbytes for v in ck.get("class_means", {}).values())
                    if ck.get("signal_stats") is not None:
                        statsbytes += sum(np.asarray(v).nbytes for v in ck["signal_stats"])
                    rr.update(
                        raw_replay_windows=0,
                        raw_replay_window_bytes=0,
                        class_and_normalization_statistics_bytes=statsbytes,
                        peak_gpu_memory_train_bytes=info["peak_gpu_allocated_bytes_training"],
                        device=info["device"],
                        encoder_retrained=False,
                    )
                resources.extend(res)
                write_json(OUT / "evaluation_runs" / method / dataset / f"run_{run:02d}.json", {"summary": summary, "tasks": tasks, "matrix": matrix, "resources": res})
        del raw, y

    all_summaries = reused_summaries + new_summaries
    write_json(OUT / "run_summaries.json", all_summaries)
    e.write_csv(OUT / "task_metrics.csv", taskrows)
    e.write_csv(OUT / "resource_ledger.csv", resources)

    aggregate_and_report(e, all_summaries, resources)

    before = read_json(OUT / "protected_before.json")
    after = snapshot_protected()
    assert before == after, "Protected source artifact drift detected!"
    write_json(OUT / "protected_verification.json", {"passed": True, "files": len(before), "all_sha256_unchanged": True})
    write_json(
        manifest_path,
        {
            "status": "COMPLETE",
            "new_runs": 48,
            "reused_runs": 48,
            "new_task_checkpoints": 160,
            "reused_test_forwards": 0,
            "all_training_complete_before_test": True,
            "finished_unix": time.time(),
        },
    )


def aggregate_and_report(e, summaries: list[dict], resources: list[dict]) -> None:
    table = []
    contrasts = []

    contrast_specs = [
        (1, "Descriptor_under_Ridge", "Joint56-Ridge-mean", REUSED_FETRIL),
        (2, "Descriptor_under_L1", REUSED_DIRECT, "CfC48-L1-mean"),
        (3, "Head_L1_vs_Ridge_under_48d", "CfC48-L1-mean", REUSED_FETRIL),
        (4, "Head_L1_vs_Ridge_under_56d", REUSED_DIRECT, "Joint56-Ridge-mean"),
        (5, "Interaction_(56L1-48L1)-(56Ridge-48Ridge)", None, None),
    ]

    for d in DATASETS:
        for m in ALL_CORNERS:
            rows = [r for r in summaries if r["dataset"] == d and r["method"] == m]
            assert len(rows) == 8
            row = {"dataset": d, "method": m, "n_runs": 8}
            for k in METRICS:
                vals = [r[k] for r in rows]
                row[k + "_mean"] = float(np.mean(vals))
                row[k + "_sd"] = e.sample_sd(vals)
            table.append(row)

        family_30 = []
        for k in METRICS:
            metric_family_5 = []
            by_m = {
                m: sorted([r for r in summaries if r["dataset"] == d and r["method"] == m], key=lambda r: int(r["run_index"]))
                for m in ALL_CORNERS
            }
            for ci, cname, ma, mb in contrast_specs:
                if ci < 5:
                    xa = [r[k] for r in by_m[ma]]
                    xb = [r[k] for r in by_m[mb]]
                    label_a, label_b = ma, mb
                else:
                    # Paired interaction per run: (56L1 - 48L1) - (56Ridge - 48Ridge)
                    xa = [d56[k] - c48[k] for d56, c48 in zip(by_m[REUSED_DIRECT], by_m["CfC48-L1-mean"])]
                    xb = [j56[k] - f48[k] for j56, f48 in zip(by_m["Joint56-Ridge-mean"], by_m[REUSED_FETRIL])]
                    label_a, label_b = "(ACBM-Direct - CfC48-L1)", "(Joint56-Ridge - FeTrIL)"

                st = e.paired_stats(xa, xb)
                row_c = {
                    "dataset": d,
                    "contrast_id": ci,
                    "contrast_name": cname,
                    "method_a": label_a,
                    "method_b": label_b,
                    "metric": k,
                    "per_run_diff_pct_pts": [100.0 * (a - b) for a, b in zip(xa, xb)],
                    **st,
                }
                row_c_5 = dict(row_c)
                metric_family_5.append(row_c_5)
                family_30.append(row_c)
                contrasts.append(row_c)

            e.holm_adjust(metric_family_5)
            for row_c, r5 in zip(contrasts[-5:], metric_family_5):
                row_c["p_holm_5_per_metric"] = float(r5["p_holm"])

        e.holm_adjust(family_30)
        for row_c in family_30:
            row_c["p_holm_30_full"] = float(row_c.pop("p_holm"))

    e.write_csv(OUT / "method_summary.csv", table)
    e.write_csv(OUT / "paired_contrasts.csv", contrasts)

    # Resource summary
    res_rows = []
    for d in DATASETS:
        ti_last = 4 if d == "uwave" else 3
        for m in ALL_CORNERS:
            rs = [r for r in resources if r["dataset"] == d and r["method"] == m and int(r["task"]) == ti_last]
            secs = [float(r["training_seconds"]) for r in rs]
            res_rows.append(
                {
                    "dataset": d,
                    "method": m,
                    "parameter_count_mean": float(np.mean([float(r["parameter_count"]) for r in rs])),
                    "checkpoint_bytes_mean": float(np.mean([float(r["checkpoint_serialized_bytes"]) for r in rs])),
                    "training_seconds_mean": float(np.mean(secs)),
                    "training_seconds_sd": float(np.std(secs, ddof=1)),
                }
            )
    e.write_csv(OUT / "resource_summary.csv", res_rows)

    # Write Chinese REPORT.md (strictly NO 'pp')
    lines = [
        "# 均值池化主线 2×2 因子解耦实验报告（特征空间 × 分类器头）",
        "",
        "- 因子设计：特征空间 `{48 维 CfC, 56 维联合特征 [CfC|8 维描述符]}` × 分类器头 `{岭回归 Ridge λ=0.1, L1 稀疏头 λ=0.0007}`。",
        "- 复用只读角点：`FeTrIL-CfC-mean`（48 维 + Ridge）与 `ACBM-mean-no-cbm / ACBM-Direct`（56 维 + L1）；新增训练角点：`Joint56-Ridge-mean`（56 维 + Ridge）与 `CfC48-L1-mean`（48 维 + L1），共 48 组新训练、160 个任务检查点，全部在读取测试集前封存。",
        "- 单位规范：所有准确率采用 `%`，所有配对差值统一采用 `个百分点`。",
        "",
        "## 1. 2×2 四角点汇总表现（n=8 均值 ± SD，单位：%）",
        "",
        "| 数据集 | 条件 | 末任务全部类 (%) | 旧类 (%) | 新类 (%) | Qiao A_T (%) | Qiao F_T (个百分点) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    display_name = {
        REUSED_FETRIL: "FeTrIL-CfC (48维 + Ridge)",
        "Joint56-Ridge-mean": "Joint56-Ridge (56维 + Ridge)",
        "CfC48-L1-mean": "CfC48-L1 (48维 + L1)",
        REUSED_DIRECT: "ACBM-Direct (56维 + L1)",
    }
    for d in DATASETS:
        for m in ALL_CORNERS:
            row = next(x for x in table if x["dataset"] == d and x["method"] == m)
            lines.append(
                f"| {d} | {display_name[m]} | {100*row['final_all_seen_class_macro_accuracy_mean']:.2f} ± {100*row['final_all_seen_class_macro_accuracy_sd']:.2f} | "
                f"{100*row['final_old_class_macro_accuracy_mean']:.2f} ± {100*row['final_old_class_macro_accuracy_sd']:.2f} | "
                f"{100*row['final_new_class_macro_accuracy_mean']:.2f} ± {100*row['final_new_class_macro_accuracy_sd']:.2f} | "
                f"{100*row['qiao_A_T_mean']:.2f} ± {100*row['qiao_A_T_sd']:.2f} | "
                f"{100*row['qiao_F_T_mean']:.2f} ± {100*row['qiao_F_T_sd']:.2f} |"
            )

    lines += [
        "",
        "## 2. 主效应与交互效应配对检验（最终已见类宏准确率，单位：个百分点）",
        "",
        "| 数据集 | 解耦效应 | 均值差 (个百分点) | 95% 区间 (个百分点) | 原始 p | 单指标5项 Holm p | 全表30项 Holm p |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    cname_cn = {
        "Descriptor_under_Ridge": "① 8维描述符净效应 (Ridge 下: 56维−48维)",
        "Descriptor_under_L1": "② 8维描述符净效应 (L1 下: 56维−48维)",
        "Head_L1_vs_Ridge_under_48d": "③ 稀疏L1头 vs 岭回归净效应 (48维 CfC 下)",
        "Head_L1_vs_Ridge_under_56d": "④ 稀疏L1头 vs 岭回归净效应 (56维联合下)",
        "Interaction_(56L1-48L1)-(56Ridge-48Ridge)": "⑤ 特征×分类头交互效应",
    }
    for d in DATASETS:
        for r in contrasts:
            if r["dataset"] == d and r["metric"] == METRICS[0]:
                lines.append(
                    f"| {d} | {cname_cn[r['contrast_name']]} | {100*r['paired_mean_difference']:+.2f} | "
                    f"[{100*r['ci95_low']:+.2f}, {100*r['ci95_high']:+.2f}] | {r['p_two_sided']:.4g} | "
                    f"{r['p_holm_5_per_metric']:.4g} | {r['p_holm_30_full']:.4g} |"
                )

    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    protocol = prepare()
    train_all(protocol)
    evaluate_all(protocol)
    print(f"DONE 2x2 factorial decoupling in {time.perf_counter() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()

"""Train the locked ACBM-CfC full condition without reading test arrays."""
from __future__ import annotations

import argparse
import importlib.util
import io
import json
import math
import os
import sys
import subprocess
import copy
import time
import zipfile
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_name] = "4"

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / ".local_packages"), str(ROOT), str(ROOT / "src")]

import numpy as np

# Initialize BLAS before importing torch, matching the accepted runner setup.
np.linalg.lstsq(np.eye(1), np.ones(1), rcond=None)
import torch

from src.trunk.descriptors import describe

PARENT_DIR = ROOT / "experiments/baselines/acbm_cfc_three_datasets_protocol_v3"
PROTOCOL_DIR = ROOT / "experiments/baselines/acbm_mean_three_datasets_20261203"
PROTOCOL = PROTOCOL_DIR / "protocol_locked.json"
SPLIT_DIR = ROOT / "experiments/baselines/trunk_data_preflight"
PIPE = PARENT_DIR / "pipeline_v3.py"
from src.trunk.acbm_model import model_class as mean_model_class
TRAIN_ROOT = PROTOCOL_DIR / "training"
MODEL_SEEDS = [11, 22, 33, 44, 55, 66, 77, 88]
ORDER_SEEDS = [101, 202, 303, 404, 505, 606, 707, 808]
DATASETS = ["uci_har", "wisdm_local_6class", "uwave"]
UCI_CHANNELS = ["body_acc_x", "body_acc_y", "body_acc_z", "body_gyro_x", "body_gyro_y",
                "body_gyro_z", "total_acc_x", "total_acc_y", "total_acc_z"]
UCI_CLASSES = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]
WISDM_CLASSES = ["walking", "jogging", "stairs", "sitting", "standing", "typing"]
UWAVE_CLASSES = [f"gesture_{i}" for i in range(1, 9)]
PIPELINE = None


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    def clean(item):
        if isinstance(item, dict):
            return {str(k): clean(v) for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [clean(v) for v in item]
        if isinstance(item, np.generic):
            return clean(item.item())
        if isinstance(item, float) and not math.isfinite(item):
            return None
        return item
    path.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def parse_uci_train():
    base = ROOT / "data/UCI HAR Dataset/train"
    x = np.stack([np.loadtxt(base / "Inertial Signals" / f"{name}_train.txt", dtype=np.float32)
                  for name in UCI_CHANNELS], axis=-1)
    y = np.loadtxt(base / "y_train.txt", dtype=np.int64) - 1
    if x.shape != (7352, 128, 9) or y.shape != (7352,):
        raise RuntimeError(f"Unexpected UCI-HAR training shapes: x={x.shape}, y={y.shape}")
    return x, y, UCI_CLASSES, "uci_har"


def parse_wisdm_train():
    archive_path = ROOT / "data/wisdm.zip"
    class_index = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4, "F": 5}
    xs, ys = [], []
    with zipfile.ZipFile(archive_path) as outer:
        nested_name = next(n for n in outer.namelist() if n.lower().endswith("wisdm-dataset.zip"))
        with zipfile.ZipFile(io.BytesIO(outer.read(nested_name))) as nested:
            members = sorted(n for n in nested.namelist()
                             if "/raw/phone/accel/data_" in n and n.endswith("_accel_phone.txt"))
            subjects = sorted(int(Path(n).name.split("_")[1]) for n in members)
            test_subjects = set(subjects[::5])
            for member in members:
                subject = int(Path(member).name.split("_")[1])
                if subject in test_subjects:
                    continue
                segments, current_code, current = [], None, []
                with nested.open(member) as raw_file:
                    for raw_line in raw_file:
                        fields = raw_line.decode("utf-8", errors="ignore").strip().rstrip(";").split(",")
                        if len(fields) < 6:
                            continue
                        code = fields[1].strip()
                        if code != current_code:
                            if current_code in class_index and current:
                                segments.append((class_index[current_code], current))
                            current_code, current = code, []
                        if code in class_index:
                            try:
                                current.append([float(fields[3]), float(fields[4]), float(fields[5])])
                            except ValueError:
                                pass
                if current_code in class_index and current:
                    segments.append((class_index[current_code], current))
                for cls, segment in segments:
                    arr = np.asarray(segment, dtype=np.float32)
                    for start in range(0, len(arr) - 128 + 1, 64):
                        xs.append(arr[start:start + 128])
                        ys.append(cls)
    x = np.asarray(xs, dtype=np.float32)
    y = np.asarray(ys, dtype=np.int64)
    order = np.random.default_rng(2026).permutation(len(y))
    x, y = x[order], y[order]
    if x.shape != (18561, 128, 3) or y.shape != (18561,):
        raise RuntimeError(f"Unexpected WISDM training shapes: x={x.shape}, y={y.shape}")
    return x, y, WISDM_CLASSES, "wisdm"


def parse_uwave_train():
    path = ROOT / "data/UWaveGestureLibrary_TRAIN.ts"
    xs, ys = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith(("@", "#")):
            continue
        fields = line.split(":")
        if len(fields) != 4:
            raise RuntimeError(f"Unexpected UWave .ts row with {len(fields)} fields")
        channels = [[float(v) for v in part.strip().rstrip(",").split(",") if v]
                    for part in fields[:3]]
        lengths = {len(channel) for channel in channels}
        if lengths != {315}:
            raise RuntimeError(f"Unexpected UWave sequence lengths: {lengths}")
        xs.append(np.asarray(channels, dtype=np.float32).T)
        ys.append(int(float(fields[3])) - 1)
    x, y = np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64)
    if x.shape != (120, 315, 3) or y.shape != (120,):
        raise RuntimeError(f"Unexpected UWave training shapes: x={x.shape}, y={y.shape}")
    return x, y, UWAVE_CLASSES, "uwave"


def load_train_data(dataset: str):
    if dataset == "uci_har":
        return parse_uci_train()
    if dataset == "wisdm_local_6class":
        return parse_wisdm_train()
    if dataset == "uwave":
        return parse_uwave_train()
    raise ValueError(dataset)


def load_pipeline():
    global PIPELINE
    if PIPELINE is None:
        spec = importlib.util.spec_from_file_location("locked_acbm_pipeline", PIPE)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not load pipeline: {PIPE}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        source = PIPE.read_text(encoding="utf-8")
        start = source.index("        reference_ids = val_idx[:min(4, len(val_idx))]")
        end = source.index("        torch.save(", start)
        source = source[:start] + source[end:]
        source = source.replace("\'seen\':seen.copy(),\'seed\':SEED,", "\'seen\':seen.copy(),\'seed\':SEED,\'pooling\':\'mean\',")
        exec(compile(source, str(PIPE), "exec"), module.__dict__)
        module.torch.set_num_threads(4)
        module.torch.backends.cudnn.deterministic = True
        module.torch.backends.cudnn.benchmark = False
        PIPELINE = module
    return PIPELINE


def run_one(dataset: str, run_index: int) -> None:
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if protocol["status"] != "LOCKED_BEFORE_MEAN_TRAINING":
        raise RuntimeError("The experiment protocol is not locked")
    if run_index < 1 or run_index > 8:
        raise ValueError("run_index must be between 1 and 8")
    run_dir = TRAIN_ROOT / dataset / f"run_{run_index:02d}"
    if run_dir.exists():
        raise FileExistsError(f"Preserving existing run directory: {run_dir}")
    if not torch.cuda.is_available():
        raise RuntimeError("Locked protocol requires CUDA")

    raw, y, class_names, adapter_name = load_train_data(dataset)
    split_key = {"uci_har": "uci_har", "wisdm_local_6class": "wisdm", "uwave": "uwave"}[dataset]
    split = np.load(SPLIT_DIR / f"{split_key}_fixed_split.npz")
    train_pool = np.asarray(split["train"], dtype=np.int64)
    val_pool = np.asarray(split["validation"], dtype=np.int64)
    expected_train = int(protocol["datasets"][dataset]["train_rows"])
    expected_val = int(protocol["datasets"][dataset]["validation_rows"])
    if len(train_pool) != expected_train or len(val_pool) != expected_val:
        raise RuntimeError(f"Split counts changed for {dataset}: {len(train_pool)}/{len(val_pool)}")

    run_seed = MODEL_SEEDS[run_index - 1]
    class_order = protocol["class_incremental_setup"]["class_orders"][
        "uci_har_and_wisdm" if dataset != "uwave" else "uwave"][run_index - 1]
    tasks = [class_order[i:i + 2] for i in range(0, len(class_order), 2)]
    task1_train = train_pool[np.isin(y[train_pool], tasks[0])]
    if not len(task1_train):
        raise RuntimeError(f"Empty Task-1 train split for {dataset} run {run_index}")
    mean = raw[task1_train].astype(np.float64).mean(axis=(0, 1), keepdims=True)
    denom = raw[task1_train].astype(np.float64).std(axis=(0, 1), keepdims=True) + 1e-6
    x = ((raw - mean) / denom).astype(np.float32)

    module = load_pipeline()
    module.SEED = run_seed
    module.OUT = run_dir
    module.b.OUT_DIR = run_dir
    module.cbm.HERE = run_dir
    module.b.CLASSES = class_names
    module.b.TASKS = tasks
    module.cbm.CLASSES = [name.upper() for name in class_names]
    module.cbm.TASKS = tasks
    module.b.SequenceClassifier = mean_model_class()
    module.cbm.raw_concept_features = lambda arr: describe(adapter_name, arr)[0]
    # UWave has only three validation trials per class. Train a fixed 12 epochs
    # there and select the final epoch; validation scores remain diagnostic.
    module.EARLY_STOPPING = dataset != "uwave"

    def fixed_split(_y, _pool, new_classes, _fraction, _seed):
        is_new = np.isin(y, np.asarray(new_classes, dtype=np.int64))
        train_ids = train_pool[is_new[train_pool]]
        val_ids = val_pool[is_new[val_pool]]
        return train_ids, val_ids

    module.b.split_task_train_validation = fixed_split
    validation_log = []
    original_evaluate = module.b.evaluate_validation
    def log_validation(*args, **kwargs):
        accuracy, loss = original_evaluate(*args, **kwargs)
        validation_log.append({"epoch": len(validation_log) + 1, "validation_macro_accuracy": accuracy,
                               "validation_loss": loss})
        return accuracy, loss
    module.b.evaluate_validation = log_validation
    run_dir.mkdir(parents=True, exist_ok=False)
    run_manifest = {
        "status": "TRAINING",
        "protocol_id": protocol["protocol_id"],
        "dataset": dataset,
        "run_index": run_index,
        "model_seed": run_seed,
        "epoch_selection": "validation_best" if dataset != "uwave" else "fixed_12_epochs_final_checkpoint",
        "validation_role": "checkpoint_selection_and_early_stopping" if dataset != "uwave" else "diagnostic_only",
        "class_order": class_order,
        "tasks": tasks,
        "train_rows": len(train_pool),
        "validation_rows": len(val_pool),
        "test_arrays_loaded": False,
        "test_forwards": 0,
        "pooling": "mean",
        "implementation_source": str(PIPE.relative_to(ROOT)),
        "runtime_adaptations": ["mean readout", "omit unused recovery-reference forwards"],
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "input_mean_task1": mean.reshape(-1).tolist(),
        "input_denom_task1": denom.reshape(-1).tolist(),
        "started_unix": time.time()
    }
    write_json(run_dir / "run_manifest.json", run_manifest)
    empty_test = np.empty((0, raw.shape[1], raw.shape[2]), dtype=np.float32)
    empty_labels = np.empty((0,), dtype=np.int64)
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    print(f"START ACBM-CfC-full dataset={dataset} run={run_index}/8 seed={run_seed} tasks={tasks}", flush=True)
    rows = module.fit_cbm_condition(
        x, y, empty_test, empty_labels, raw, empty_test, train_pool,
        torch.device("cuda"), condition="ACBM-CfC-full", warmstart=False,
        joint_training=False, use_distillation=False, staged_training=False,
        use_concept_bottleneck=True, use_pseudo_features=True,
        use_concept_distillation=True, pseudo_generation="pooled_shift")
    elapsed = time.perf_counter() - start
    peak_gpu = torch.cuda.max_memory_allocated()
    write_json(run_dir / "encoder_validation_log.json", validation_log)
    if dataset == "uwave":
        final_row = validation_log[-1]
        selection_record = {"checkpoint_policy": "fixed_final_epoch_no_validation_selection",
                            "selected_epoch": final_row["epoch"],
                            "final_epoch_validation_macro_diagnostic": final_row["validation_macro_accuracy"],
                            "final_epoch_validation_loss_diagnostic": final_row["validation_loss"],
                            "validation_use": "descriptive_diagnostic_only",
                            "epochs": len(validation_log)}
    else:
        selected = max(validation_log, key=lambda row: (row["validation_macro_accuracy"], -row["validation_loss"]))
        selection_record = {"checkpoint_policy": "validation_seen_macro_then_loss",
                            "selected_epoch": selected["epoch"],
                            "selected_validation_macro": selected["validation_macro_accuracy"],
                            "selected_validation_loss": selected["validation_loss"],
                            "validation_use": "checkpoint_selection_and_early_stopping",
                            "epochs": len(validation_log)}
    write_json(run_dir / "encoder_selection.json", selection_record)
    for row in rows:
        row.pop("old_class_test_macro_accuracy", None)
        row.pop("new_class_test_macro_accuracy", None)
        row.pop("all_seen_test_macro_accuracy", None)
        row.pop("mean_old_class_forgetting_pp", None)
    write_json(run_dir / "training_task_records.json", rows)
    checkpoints = sorted(run_dir.glob("ACBM-CfC-full_task*.pt"))
    if len(checkpoints) != len(tasks):
        raise RuntimeError(f"Expected {len(tasks)} task checkpoints, found {len(checkpoints)}")
    budgets = []
    for task_index, checkpoint_path in enumerate(checkpoints, start=1):
        ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        seen = class_order[:2 * task_index]
        if ck["seen"] != seen or ck["classifier"]["weight"].shape[0] != len(seen):
            raise RuntimeError("Incorrect output-label mapping")
        tensor_bytes = sum(t.numel() * t.element_size() for key in ("encoder", "projector", "classifier") for t in ck[key].values())
        stats_bytes = sum(np.asarray(v).nbytes for v in ck["signal_stats"]) + sum(np.asarray(v).nbytes for v in ck["class_means"].values()) + sum(np.asarray(v).nbytes for pair in ck["profiles"].values() for v in pair) + mean.nbytes + denom.nbytes
        budgets.append({"task": task_index, "model_state_tensor_bytes": tensor_bytes,
                        "class_and_normalization_statistics_bytes": stats_bytes,
                        "raw_replay_windows": 0, "peak_gpu_allocated_bytes_train": peak_gpu,
                        "note": "Tensor payload and named statistics; Python overhead excluded."})
    write_json(run_dir / "memory_budget.json", budgets)
    run_manifest.update({
        "status": "TRAINING_SEALED_TEST_NOT_READ",
        "elapsed_seconds": elapsed,
        "test_arrays_loaded": False,
        "test_forwards": 0,
        "peak_gpu_allocated_bytes_training": peak_gpu,
        "recovery_check": "OMITTED_USER_MINIMAL_CHECKS; strict loading during actual evaluation",
        "completed_unix": time.time()
    })
    write_json(run_dir / "run_manifest.json", run_manifest)
    report = [
        f"# ACBM-CfC Full training — {dataset}, run {run_index}", "",
        "Status: TRAINING_SEALED_TEST_NOT_READ.",
        "Checkpoint policy: fixed final epoch after 12 epochs; validation is diagnostic only." if dataset == "uwave" else "Checkpoint policy: validation seen-class macro accuracy, then lower loss; validation controls early stopping.",
        f"Task order: {tasks}",
        f"Training time: {elapsed:.2f} s on {torch.cuda.get_device_name(0)}.",
        "No official test arrays were loaded and no test forward was run. Test evaluation starts only after all 24 new mean runs are complete.",
        ""
    ]
    (run_dir / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    write_json(run_dir / "run_artifact_seal.json", {"status": "TRAINING_COMPLETE", "pooling": "mean",
               "checkpoints": [p.name for p in checkpoints], "hashes_computed": False})
    print(f"SEALED ACBM-CfC-full dataset={dataset} run={run_index} elapsed={elapsed:.1f}s checkpoints={len(checkpoints)} test=NOT_READ", flush=True)


def prepare():
    if PROTOCOL.exists():
        return
    parent = json.loads((PARENT_DIR / "protocol_locked.json").read_text(encoding="utf-8"))
    def strip_hashes(value):
        if isinstance(value, dict):
            return {k: strip_hashes(v) for k,v in value.items() if "sha256" not in k.lower() and "hashes" not in k.lower()}
        if isinstance(value, list):
            return [strip_hashes(v) for v in value]
        return value
    protocol = strip_hashes(parent)
    protocol.update(protocol_id="ACBM-CfC-mean-three-datasets-20261203", status="LOCKED_BEFORE_MEAN_TRAINING", locked_date="2026-12-03",
        parent_protocol=str((PARENT_DIR/"protocol_locked.json").relative_to(ROOT)),
        active_method="ACBM-CfC-full (mean pooling)", pooling="mean", model_seeds=MODEL_SEEDS,
        only_method_change="All temporal hidden states use arithmetic mean; no attention parameters. Other numerical training settings follow V3.",
        checks_policy="No hashes, smoke tests or repeated recovery forwards; basic label/shape correctness and actual strict checkpoint restore retained.",
        sync_destination="paper_sync/2026-12-03",
        evaluation_policy="All 24 runs complete before official test decoding; one evaluation per checkpoint. Prior test exposure acknowledged.",
        statistical_families="New ACBM vs 7 other methods: per dataset and metric family; mean vs historical attention: 3 datasets per metric.")
    protocol["training_and_selection"]["training_test_seal"] = protocol["evaluation_policy"]
    protocol["training_and_selection"]["checkpoint_recovery"] = "Strict load during actual test evaluation; no separate recovery inference."
    protocol["lock_rule"] = "New protocol locked before training; all historical sources and results retained."
    protocol["comparison_conditions"]["implementation_note"] = "New ACBM uses mean; historical comparator methods retain original readouts and budgets. Performance comparison."
    write_json(PROTOCOL, protocol)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--run-index", type=int)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    prepare()
    if args.all:
        completed = 0
        for dataset in DATASETS:
            for run_index in range(1,9):
                manifest_path=TRAIN_ROOT/dataset/f"run_{run_index:02d}"/"run_manifest.json"
                if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")).get("status")=="TRAINING_SEALED_TEST_NOT_READ":
                    completed += 1
                    continue
                log=PROTOCOL_DIR/"logs"/f"{dataset}_run{run_index:02d}.log"
                log.parent.mkdir(parents=True,exist_ok=True)
                print(f"START group={completed+1}/24 dataset={dataset} run={run_index}",flush=True)
                with log.open("a",encoding="utf-8") as stream:
                    subprocess.run([sys.executable,__file__,"--dataset",dataset,"--run-index",str(run_index)],stdout=stream,stderr=subprocess.STDOUT,check=True,cwd=ROOT)
                completed += 1
                write_json(PROTOCOL_DIR/"progress.json",{"phase":"TRAINING","completed":completed,"total":24,"last_dataset":dataset,"last_run":run_index})
                print(f"COMPLETE group={completed}/24 dataset={dataset} run={run_index}",flush=True)
        write_json(PROTOCOL_DIR/"training_complete.json",{"status":"ALL_24_TRAINING_COMPLETE","groups":24,"task_checkpoints":80,"pooling":"mean","test_read":False})
    elif args.dataset and args.run_index:
        run_one(args.dataset,args.run_index)
    else:
        parser.error("Choose --all or --dataset and --run-index")


if __name__ == "__main__":
    main()

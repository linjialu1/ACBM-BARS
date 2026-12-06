"""Standalone dataset loaders for UCI-HAR, WISDM-6, and UWaveGestureLibrary."""
from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, List, Tuple
import zipfile

import numpy as np

UCI_CHANNELS = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
]
UCI_CLASSES = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]
WISDM_CLASSES = ["walking", "jogging", "stairs", "sitting", "standing", "typing"]
UWAVE_CLASSES = [f"gesture_{i}" for i in range(1, 9)]

MODEL_SEEDS = [11, 22, 33, 44, 55, 66, 77, 88]
ORDER_SEEDS = [101, 202, 303, 404, 505, 606, 707, 808]


def _load_uci_split(root: Path, split: str) -> Tuple[np.ndarray, np.ndarray]:
    base = root / "UCI HAR Dataset" / split
    x = np.stack(
        [np.loadtxt(base / "Inertial Signals" / f"{ch}_{split}.txt", dtype=np.float32) for ch in UCI_CHANNELS],
        axis=-1,
    )
    y = np.loadtxt(base / f"y_{split}.txt", dtype=np.int64) - 1
    return x, y


def _load_wisdm(root: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    archive_path = root / "wisdm.zip"
    class_index = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4, "F": 5}
    x_tr, y_tr, x_te, y_te = [], [], [], []
    with zipfile.ZipFile(archive_path) as outer:
        nested_name = next(n for n in outer.namelist() if n.lower().endswith("wisdm-dataset.zip"))
        with zipfile.ZipFile(io.BytesIO(outer.read(nested_name))) as nested:
            members = sorted(
                n for n in nested.namelist()
                if "/raw/phone/accel/data_" in n and n.endswith("_accel_phone.txt")
            )
            subjects = sorted(int(Path(n).name.split("_")[1]) for n in members)
            test_subjects = set(subjects[::5])
            for member in members:
                subject = int(Path(member).name.split("_")[1])
                is_test = subject in test_subjects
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
                for cls, seg in segments:
                    arr = np.asarray(seg, dtype=np.float32)
                    for start in range(0, len(arr) - 128 + 1, 64):
                        win = arr[start : start + 128]
                        if is_test:
                            x_te.append(win)
                            y_te.append(cls)
                        else:
                            x_tr.append(win)
                            y_tr.append(cls)
    x_tr_arr, y_tr_arr = np.asarray(x_tr, dtype=np.float32), np.asarray(y_tr, dtype=np.int64)
    x_te_arr, y_te_arr = np.asarray(x_te, dtype=np.float32), np.asarray(y_te, dtype=np.int64)
    perm = np.random.default_rng(2026).permutation(len(y_tr_arr))
    return x_tr_arr[perm], y_tr_arr[perm], x_te_arr, y_te_arr


def _load_uwave_ts(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith(("@", "#")):
            continue
        fields = line.split(":")
        channels = [[float(v) for v in part.strip().rstrip(",").split(",") if v] for part in fields[:3]]
        xs.append(np.asarray(channels, dtype=np.float32).T)
        ys.append(int(float(fields[3])) - 1)
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64)


def _stratified_train_val(
    x: np.ndarray, y: np.ndarray, val_ratio: float = 0.2, seed: int = 2026
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    tr_idx, va_idx = [], []
    for cls in sorted(int(c) for c in np.unique(y)):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        n_val = max(1, int(round(len(idx) * val_ratio)))
        va_idx.append(idx[:n_val])
        tr_idx.append(idx[n_val:])
    tr = np.concatenate(tr_idx)
    va = np.concatenate(va_idx)
    return x[tr], y[tr], x[va], y[va]


def load_dataset(name: str, data_dir: Path) -> Dict[str, object]:
    """Load train, val, and test splits for uci_har, wisdm, or uwave."""
    key = name.lower()
    if key in ("uci_har", "uci-har", "har"):
        x_tv, y_tv = _load_uci_split(data_dir, "train")
        x_te, y_te = _load_uci_split(data_dir, "test")
        x_tr, y_tr, x_va, y_va = _stratified_train_val(x_tv, y_tv, val_ratio=0.243, seed=2026)
        classes, desc_key = UCI_CLASSES, "uci_har"
    elif key in ("wisdm", "wisdm-6", "wisdm_local_6class"):
        x_tv, y_tv, x_te, y_te = _load_wisdm(data_dir)
        x_tr, y_tr, x_va, y_va = _stratified_train_val(x_tv, y_tv, val_ratio=0.191, seed=2026)
        classes, desc_key = WISDM_CLASSES, "wisdm"
    elif key in ("uwave", "uwavegesturelibrary"):
        x_tv, y_tv = _load_uwave_ts(data_dir / "UWaveGestureLibrary_TRAIN.ts")
        x_te, y_te = _load_uwave_ts(data_dir / "UWaveGestureLibrary_TEST.ts")
        x_tr, y_tr, x_va, y_va = _stratified_train_val(x_tv, y_tv, val_ratio=0.2, seed=2026)
        classes, desc_key = UWAVE_CLASSES, "uwave"
    else:
        raise ValueError(f"Unknown dataset: {name!r}. Choose from uci_har, wisdm, uwave.")

    return {
        "x_train": x_tr, "y_train": y_tr,
        "x_val": x_va, "y_val": y_va,
        "x_test": x_te, "y_test": y_te,
        "classes": classes,
        "descriptor_key": desc_key,
    }


def make_class_order(n_classes: int, order_seed: int, classes_per_task: int = 2) -> List[List[int]]:
    """Generate disjoint incremental class tasks for a given order seed."""
    order = np.random.default_rng(order_seed).permutation(n_classes).tolist()
    return [order[i : i + classes_per_task] for i in range(0, n_classes, classes_per_task)]

"""Build WISDM subject-device federated clients from raw sensor files.

This script is intended for the UCI WISDM Smartphone and Smartwatch Activity
and Biometrics dataset. It deliberately reads only raw files whose names follow
this pattern:

    data_<subject>_<accel|gyro>_<phone|watch>.txt

Each raw record must have the following format:

    subject, activity, timestamp, x, y, z;

Federated-learning definition:
    * one client = one (subject, device) pair;
    * one class = one WISDM activity code;
    * valid activity codes = A-S, excluding N (18 classes);
    * accelerometer and gyroscope are aligned and stored as six channels;
    * each activity of each client is split chronologically into
      train/validation/test before activities are merged;
    * windows are created independently inside each split;
    * normalization statistics are calculated only from that client's
      training split.
"""

import argparse
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


# Official WISDM activity codes: A-S, with no N value.
WISDM_ACTIVITY_CODES = tuple("ABCDEFGHIJKLMOPQRS")
EXPECTED_NUM_CLASSES = 18
EXPECTED_NUM_SUBJECTS = 51
EXPECTED_NUM_CLIENTS = EXPECTED_NUM_SUBJECTS * 2

# Only these raw files are allowed. This prevents transformed ARFF/CSV feature
# files from being parsed as if their second column were an activity label.
RAW_FILE_PATTERN = re.compile(
    r"^data_(?P<subject>\d+)_(?P<sensor>accel|gyro)_"
    r"(?P<device>phone|watch)\.txt$",
    flags=re.IGNORECASE,
)


def classify_raw_file(path):
    """Return (subject, device, sensor) for a valid raw WISDM file.

    Files that do not exactly follow the official raw-data filename format are
    ignored. In particular, transformed feature files are not accepted.
    """
    match = RAW_FILE_PATTERN.fullmatch(path.name)
    if match is None:
        return None

    return (
        match.group("subject"),
        match.group("device").lower(),
        match.group("sensor").lower(),
    )


def parse_records(raw_root):
    """Read valid WISDM raw records and group them into sensor streams."""
    raw_root = Path(raw_root)
    if not raw_root.exists():
        raise FileNotFoundError(f"Raw WISDM root does not exist: {raw_root}")

    streams = defaultdict(list)
    source_files = []
    invalid_activity_counts = Counter()
    malformed_lines = 0
    subject_mismatch_lines = 0
    valid_records = 0

    for path in sorted(raw_root.rglob("*.txt")):
        file_info = classify_raw_file(path)
        if file_info is None:
            continue

        filename_subject, device, sensor = file_info
        source_files.append(str(path))

        with path.open("r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                # A valid raw row ends with ';', but rstrip also tolerates a
                # final newline or surrounding spaces.
                fields = [
                    field.strip()
                    for field in line.strip().rstrip(";").split(",")
                ]
                if len(fields) != 6:
                    malformed_lines += 1
                    continue

                subject = fields[0]
                activity = fields[1].upper()

                # A raw data file is subject-specific. Reject rows whose first
                # field disagrees with the subject encoded in the filename.
                if subject != filename_subject:
                    subject_mismatch_lines += 1
                    continue

                # The official dataset has exactly 18 single-letter activity
                # codes: A-S except N. Reject any transformed-feature value or
                # corrupted label instead of creating a new class from it.
                if activity not in WISDM_ACTIVITY_CODES:
                    invalid_activity_counts[activity] += 1
                    continue

                try:
                    timestamp = float(fields[2])
                    x = float(fields[3])
                    y = float(fields[4])
                    z = float(fields[5])
                except ValueError:
                    malformed_lines += 1
                    continue

                if not np.isfinite([timestamp, x, y, z]).all():
                    malformed_lines += 1
                    continue

                streams[(subject, device, activity, sensor)].append(
                    (timestamp, x, y, z)
                )
                valid_records += 1

    if not source_files:
        raise FileNotFoundError(
            "No official WISDM raw files were found. Expected filenames such "
            "as 'data_1600_accel_phone.txt' under: "
            f"{raw_root}"
        )

    if valid_records == 0:
        raise RuntimeError(
            "Raw WISDM files were found, but no valid records were parsed. "
            "Check the file contents and directory selection."
        )

    detected_activities = {key[2] for key in streams}
    missing_activities = [
        code for code in WISDM_ACTIVITY_CODES if code not in detected_activities
    ]
    if missing_activities:
        raise RuntimeError(
            "The raw data does not contain all 18 WISDM activity codes. "
            f"Missing: {missing_activities}; detected: "
            f"{sorted(detected_activities)}"
        )

    detected_subjects = sorted({key[0] for key in streams})
    detected_pairs = sorted({(key[0], key[1]) for key in streams})

    print(
        f"Parsed {valid_records:,} valid raw records from "
        f"{len(source_files)} files."
    )
    print(
        f"Detected {len(detected_subjects)} subjects, "
        f"{len(detected_pairs)} subject-device pairs, and "
        f"{len(detected_activities)} activities."
    )
    if malformed_lines:
        print(f"Skipped {malformed_lines:,} malformed/non-numeric lines.")
    if subject_mismatch_lines:
        print(
            f"Skipped {subject_mismatch_lines:,} rows whose subject ID did "
            "not match the filename."
        )
    if invalid_activity_counts:
        preview = invalid_activity_counts.most_common(10)
        print(
            "Skipped rows with invalid activity codes. Most common values: "
            f"{preview}"
        )

    return streams, source_files


def align_activity(accel, gyro, sample_rate):
    """Interpolate accelerometer and gyroscope onto one common time grid."""
    accel = np.asarray(sorted(accel), dtype=np.float64)
    gyro = np.asarray(sorted(gyro), dtype=np.float64)

    if accel.ndim != 2 or gyro.ndim != 2:
        return None
    if accel.shape[0] < 2 or gyro.shape[0] < 2:
        return None

    accel = accel[np.argsort(accel[:, 0])]
    gyro = gyro[np.argsort(gyro[:, 0])]

    # Remove duplicate timestamps because np.interp expects increasing sample
    # locations. Keep the first occurrence at each timestamp.
    _, accel_unique = np.unique(accel[:, 0], return_index=True)
    _, gyro_unique = np.unique(gyro[:, 0], return_index=True)
    accel = accel[np.sort(accel_unique)]
    gyro = gyro[np.sort(gyro_unique)]

    if accel.shape[0] < 2 or gyro.shape[0] < 2:
        return None

    start = max(accel[0, 0], gyro[0, 0])
    stop = min(accel[-1, 0], gyro[-1, 0])
    if stop <= start:
        return None

    # WISDM timestamps may be represented in seconds, milliseconds,
    # microseconds, or nanoseconds. Select the scale whose median interval is
    # closest to the requested sampling period.
    deltas = np.concatenate([np.diff(accel[:, 0]), np.diff(gyro[:, 0])])
    deltas = deltas[np.isfinite(deltas) & (deltas > 0)]
    if len(deltas) == 0:
        return None

    median_delta = float(np.median(deltas))
    expected_period = 1.0 / float(sample_rate)
    scale_candidates = np.asarray([1.0, 1e3, 1e6, 1e9], dtype=np.float64)
    scaled_periods = median_delta / scale_candidates
    scale = float(
        scale_candidates[
            np.argmin(
                np.abs(
                    np.log10(np.maximum(scaled_periods, 1e-15))
                    - np.log10(expected_period)
                )
            )
        ]
    )

    grid_step = scale / float(sample_rate)
    grid = np.arange(start, stop, grid_step, dtype=np.float64)
    if len(grid) < 2:
        return None

    channels = []
    for source in (accel, gyro):
        for axis in range(1, 4):
            channels.append(np.interp(grid, source[:, 0], source[:, axis]))

    values = np.stack(channels, axis=1).astype(np.float32)
    return grid, values


def make_windows(values, label, window_size, step):
    """Create [channels, time] Conv1d windows and integer labels."""
    x_windows = []
    y_windows = []

    for start in range(0, len(values) - window_size + 1, step):
        x_windows.append(values[start : start + window_size].T)
        y_windows.append(label)

    return x_windows, y_windows


def split_activity_windows(
    values,
    label,
    window_size,
    step,
    train_ratio,
    val_ratio,
):
    """Chronologically split one activity segment and window each split.

    WISDM records different activities in separate contiguous segments. A
    single split across the concatenation of all activities therefore assigns
    whole labels to validation or test. Splitting each activity independently
    preserves temporal ordering without creating locally unseen test labels.
    """
    total_points = len(values)
    train_end = int(total_points * train_ratio)
    val_end = int(total_points * (train_ratio + val_ratio))
    boundaries = (0, train_end, val_end, total_points)
    split_names = ("train", "val", "test")
    split_xy = {}

    for split_id, split_name in enumerate(split_names):
        left = boundaries[split_id]
        right = boundaries[split_id + 1]
        x_part, y_part = make_windows(
            values[left:right],
            label,
            window_size,
            step,
        )
        split_xy[split_name] = (x_part, y_part)

    return split_xy


def build_clients(
    streams,
    sample_rate,
    window_seconds,
    overlap,
    train_ratio,
    val_ratio,
):
    """Build chronological subject-device clients with fixed 18-class labels."""
    # Never derive classes from arbitrary parsed strings. The class order is
    # fixed by the official WISDM activity-code definition.
    activity_to_label = {
        activity: label
        for label, activity in enumerate(WISDM_ACTIVITY_CODES)
    }

    client_segments = defaultdict(list)
    subject_device_pairs = sorted({(key[0], key[1]) for key in streams})

    for subject, device in subject_device_pairs:
        for activity in WISDM_ACTIVITY_CODES:
            accel = streams.get((subject, device, activity, "accel"))
            gyro = streams.get((subject, device, activity, "gyro"))
            if not accel or not gyro:
                continue

            aligned = align_activity(accel, gyro, sample_rate)
            if aligned is None:
                continue

            grid, values = aligned
            client_segments[(subject, device)].append(
                (float(grid[0]), activity_to_label[activity], values)
            )

    window_size = int(round(float(sample_rate) * float(window_seconds)))
    if window_size <= 0:
        raise ValueError("window_size must be positive.")

    window_step = max(
        1,
        int(round(window_size * (1.0 - float(overlap)))),
    )

    split_names = ("train", "val", "test")
    clients = {name: [] for name in split_names}
    metadata = []
    invalid_clients = []
    skipped_short_activities = []

    for client_key, segments in sorted(client_segments.items()):
        # Keep the activity order deterministic. Timestamps are only comparable
        # within an activity recording, so each segment is split independently.
        segments.sort(key=lambda item: item[1])
        split_xy = {name: ([], []) for name in split_names}

        for _, label, values in segments:
            activity_split = split_activity_windows(
                values,
                label,
                window_size,
                window_step,
                train_ratio,
                val_ratio,
            )
            # A short activity segment can fail to produce a window in one of
            # the chronological splits.  Exclude that activity from this
            # client instead of creating a test-only label or rejecting an
            # otherwise valid natural terminal.
            if any(
                len(activity_split[name][1]) == 0 for name in split_names
            ):
                skipped_short_activities.append({
                    "subject": client_key[0],
                    "device": client_key[1],
                    "label": int(label),
                })
                continue
            for split_name in split_names:
                x_part, y_part = activity_split[split_name]
                split_xy[split_name][0].extend(x_part)
                split_xy[split_name][1].extend(y_part)

        split_labels = {
            name: set(split_xy[name][1]) for name in split_names
        }
        if (
            any(len(split_xy[name][1]) == 0 for name in split_names)
            or not (
                split_labels["train"]
                == split_labels["val"]
                == split_labels["test"]
            )
        ):
            invalid_clients.append(
                {
                    "subject": client_key[0],
                    "device": client_key[1],
                    "labels_by_split": {
                        name: sorted(labels)
                        for name, labels in split_labels.items()
                    },
                }
            )
            continue

        train_x = np.asarray(split_xy["train"][0], dtype=np.float32)
        channel_mean = train_x.mean(axis=(0, 2), keepdims=True)
        channel_std = train_x.std(axis=(0, 2), keepdims=True)
        channel_std = np.maximum(channel_std, 1e-6)

        counts = {}
        label_counts = {}

        for split_name in split_names:
            x = np.asarray(split_xy[split_name][0], dtype=np.float32)
            y = np.asarray(split_xy[split_name][1], dtype=np.int64)
            x = (x - channel_mean) / channel_std

            clients[split_name].append({"x": x, "y": y})
            counts[split_name] = int(len(y))
            label_counts[split_name] = {
                str(label): int(count)
                for label, count in zip(*np.unique(y, return_counts=True))
            }

        metadata.append(
            {
                "subject": client_key[0],
                "device": client_key[1],
                "windows": counts,
                "label_counts": label_counts,
                "local_labels": sorted(split_labels["train"]),
            }
        )

    if invalid_clients:
        preview = invalid_clients[:10]
        raise RuntimeError(
            f"{len(invalid_clients)} subject-device clients have an empty "
            "split or inconsistent local label support after windowing. "
            f"Examples: {preview}. Reduce --window_seconds or inspect the "
            "corresponding sensor/activity records."
        )

    if not metadata:
        raise RuntimeError(
            "No subject-device pair produced non-empty train/val/test windows. "
            "Check the raw files or reduce --window_seconds."
        )

    if len(metadata) != EXPECTED_NUM_CLIENTS:
        raise RuntimeError(
            f"Expected {EXPECTED_NUM_CLIENTS} subject-device clients "
            f"({EXPECTED_NUM_SUBJECTS} subjects x 2 devices), but generated "
            f"{len(metadata)}. Check whether the raw phone/watch accel/gyro "
            "files are complete."
        )

    if skipped_short_activities:
        print(
            "Skipped short client-activity streams that could not produce a "
            f"window in every split: {len(skipped_short_activities)}"
        )

    return clients, metadata, activity_to_label


def save_clients(output_root, clients, config, overwrite=False):
    """Save split NPZ files and config.json, optionally replacing old output."""
    output_root = Path(output_root)

    if output_root.exists() and any(output_root.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"Output directory is not empty: {output_root}. "
                "Delete it first or pass --overwrite."
            )
        shutil.rmtree(output_root)

    output_root.mkdir(parents=True, exist_ok=True)

    for split_name, split_clients in clients.items():
        split_dir = output_root / split_name
        split_dir.mkdir(parents=True, exist_ok=True)

        for client_id, data in enumerate(split_clients):
            np.savez_compressed(
                split_dir / f"{client_id}.npz",
                data=np.asarray(data, dtype=object),
            )

    with (output_root / "config.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(config, handle, ensure_ascii=False, indent=2)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Generate 102 WISDM subject-device clients with 18 fixed "
            "activity classes."
        )
    )
    parser.add_argument("--raw_root", required=True)
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--sample_rate", type=float, default=20.0)
    parser.add_argument("--window_seconds", type=float, default=10.0)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete an existing non-empty output directory before saving.",
    )
    args = parser.parse_args()

    if args.sample_rate <= 0:
        parser.error("--sample_rate must be positive.")
    if args.window_seconds <= 0:
        parser.error("--window_seconds must be positive.")
    if not 0 <= args.overlap < 1:
        parser.error("--overlap must be in [0, 1).")
    if not 0 < args.train_ratio < 1:
        parser.error("--train_ratio must be in (0, 1).")
    if not 0 < args.val_ratio < 1:
        parser.error("--val_ratio must be in (0, 1).")
    if args.train_ratio + args.val_ratio >= 1:
        parser.error("train_ratio + val_ratio must be below 1.")

    return args


def main():
    args = parse_args()

    streams, source_files = parse_records(args.raw_root)
    clients, metadata, activity_to_label = build_clients(
        streams,
        sample_rate=args.sample_rate,
        window_seconds=args.window_seconds,
        overlap=args.overlap,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
    )

    if len(activity_to_label) != EXPECTED_NUM_CLASSES:
        raise AssertionError(
            f"Internal error: expected {EXPECTED_NUM_CLASSES} classes, "
            f"but got {len(activity_to_label)}."
        )

    config = {
        "dataset": "WISDM",
        "terminal_definition": "subject-device",
        "num_clients": len(metadata),
        "num_classes": len(activity_to_label),
        "activity_codes": list(WISDM_ACTIVITY_CODES),
        "activity_to_label": activity_to_label,
        "sample_rate_hz": args.sample_rate,
        "window_seconds": args.window_seconds,
        "overlap": args.overlap,
        "train_ratio": args.train_ratio,
        "val_ratio": args.val_ratio,
        "test_ratio": 1.0 - args.train_ratio - args.val_ratio,
        "split_strategy": (
            "per-subject-device-activity chronological split before windowing"
        ),
        "label_coverage": (
            "natural per-client activity subset; identical train/val/test support"
        ),
        "window_size_samples": int(round(
            float(args.sample_rate) * float(args.window_seconds)
        )),
        "window_step_samples": max(
            1,
            int(round(
                float(args.sample_rate)
                * float(args.window_seconds)
                * (1.0 - float(args.overlap))
            )),
        ),
        "window_layout": "channels-time",
        "channels": [
            "accel_x",
            "accel_y",
            "accel_z",
            "gyro_x",
            "gyro_y",
            "gyro_z",
        ],
        "normalization": "per-client train-only channel z-score",
        "clients": metadata,
        "source_files": source_files,
    }

    save_clients(
        args.output_root,
        clients,
        config,
        overwrite=args.overwrite,
    )

    print("Generation completed successfully.")
    print(f"WISDM_CLIENTS={config['num_clients']}")
    print(f"WISDM_CLASSES={config['num_classes']}")
    print(json.dumps(config, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

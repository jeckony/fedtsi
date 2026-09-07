import os
import pickle
from collections import defaultdict

import numpy as np
import torch


DEFAULT_DATA_ROOT = "/mnt/mydisk0/zhixinguangyu/jiang/federated-data/"

# Cache raw CIFAR splits so that repeated client loading does not repeatedly parse
# the original CIFAR files.
_RAW_CLIENT_CACHE = {}


def _get_int_env(name, default):
    value = os.environ.get(name, None)
    if value is None or value == "":
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {value!r}.") from exc


def _get_float_env(name, default):
    value = os.environ.get(name, None)
    if value is None or value == "":
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a float, got {value!r}.") from exc


def _load_npz_client(file_path):
    with open(file_path, "rb") as f:
        return np.load(f, allow_pickle=True)["data"].tolist()


def _load_cifar100_raw(raw_file):
    """Load the official CIFAR-100 python-format train/test file."""
    with open(raw_file, "rb") as f:
        obj = pickle.load(f, encoding="latin1")

    if "data" in obj:
        x = obj["data"]
    else:
        x = obj[b"data"]

    if "fine_labels" in obj:
        y = obj["fine_labels"]
    else:
        y = obj[b"fine_labels"]

    x = x.reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
    x = (x - 0.5) / 0.5
    y = np.asarray(y, dtype=np.int64)
    return x, y


def _build_pathological_client_classes(num_clients, num_classes, classes_per_client, seed):
    """
    Build a deterministic pathological non-IID class assignment.

    For the common CIFAR-100 setting num_clients=20 and classes_per_client=10,
    each client owns 10 classes and each class is assigned to 2 clients.
    """
    if classes_per_client <= 0:
        raise ValueError("classes_per_client must be positive.")
    if classes_per_client > num_classes:
        raise ValueError("classes_per_client cannot be larger than num_classes.")

    rng = np.random.default_rng(seed)
    client_classes = []

    # Repeat shuffled class blocks until every client obtains one block.
    while len(client_classes) < num_clients:
        perm = rng.permutation(num_classes)
        for start in range(0, num_classes, classes_per_client):
            block = perm[start:start + classes_per_client]
            if len(block) == 0:
                continue
            client_classes.append(block.tolist())
            if len(client_classes) >= num_clients:
                break

    return client_classes[:num_clients]


def _split_iid(x, y, num_clients, seed):
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(y))
    parts = np.array_split(indices, num_clients)

    clients = []
    for part in parts:
        clients.append({"x": x[part], "y": y[part]})
    return clients


def _split_pathological(x, y, num_clients, num_classes, classes_per_client, seed, client_class_seed):
    client_classes = _build_pathological_client_classes(
        num_clients=num_clients,
        num_classes=num_classes,
        classes_per_client=classes_per_client,
        seed=client_class_seed,
    )

    class_to_clients = defaultdict(list)
    for client_id, classes in enumerate(client_classes):
        for c in classes:
            class_to_clients[int(c)].append(client_id)

    rng = np.random.default_rng(seed)
    client_indices = [[] for _ in range(num_clients)]

    for c in range(num_classes):
        owners = class_to_clients.get(c, [])
        if len(owners) == 0:
            # This only happens for unusual num_clients/classes_per_client choices.
            owners = [int(c % num_clients)]

        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        parts = np.array_split(idx, len(owners))

        for client_id, part in zip(owners, parts):
            client_indices[client_id].extend(part.tolist())

    clients = []
    for client_id in range(num_clients):
        idx = np.asarray(client_indices[client_id], dtype=np.int64)
        rng.shuffle(idx)
        clients.append({"x": x[idx], "y": y[idx]})

    return clients


def _split_dirichlet(x, y, num_clients, num_classes, alpha, seed, min_samples):
    """PFLlib-style practical label skew with a deterministic retry loop."""
    if alpha <= 0:
        raise ValueError("FEDVIB_ALPHA must be positive for a Dirichlet split.")

    rng = np.random.default_rng(seed)
    average_size = len(y) / num_clients
    for _ in range(1000):
        client_indices = [[] for _ in range(num_clients)]
        for class_id in range(num_classes):
            class_indices = np.where(y == class_id)[0]
            rng.shuffle(class_indices)
            proportions = rng.dirichlet(np.full(num_clients, alpha))
            # Match PFLlib's balancing guard: clients already above the
            # average receive no more samples from this class.
            capacity = np.asarray(
                [len(indices) < average_size for indices in client_indices],
                dtype=np.float64,
            )
            proportions *= capacity
            if proportions.sum() <= 0:
                proportions = np.ones(num_clients, dtype=np.float64)
            proportions /= proportions.sum()
            split_points = (np.cumsum(proportions) * len(class_indices)).astype(int)[:-1]
            pieces = np.split(class_indices, split_points)
            for client_id, piece in enumerate(pieces):
                client_indices[client_id].extend(piece.tolist())

        if min(len(indices) for indices in client_indices) >= min_samples:
            clients = []
            for indices in client_indices:
                indices = np.asarray(indices, dtype=np.int64)
                rng.shuffle(indices)
                clients.append({"x": x[indices], "y": y[indices]})
            return clients

    raise RuntimeError(
        "Unable to produce a Dirichlet split with the requested minimum "
        "client size after 1000 retries. Reduce FEDVIB_MIN_CLIENT_SAMPLES."
    )


def _stratified_client_split(client, train_ratio, val_ratio, rng):
    test_ratio = 1.0 - train_ratio - val_ratio
    if train_ratio <= 0 or val_ratio <= 0 or test_ratio <= 0:
        raise ValueError(
            "FEDVIB_TRAIN_RATIO and FEDVIB_VAL_RATIO must define positive "
            "train/validation/test fractions."
        )

    labels = np.asarray(client["y"])
    fractions = np.asarray([train_ratio, val_ratio, test_ratio], dtype=np.float64)
    split_indices = [[], [], []]
    for label in np.unique(labels):
        indices = np.where(labels == label)[0]
        rng.shuffle(indices)
        expected = fractions * len(indices)
        counts = np.floor(expected).astype(np.int64)
        remainder = int(len(indices) - counts.sum())
        for split_id in np.argsort(-(expected - counts))[:remainder]:
            counts[split_id] += 1
        if len(indices) >= 3:
            for split_id in range(3):
                if counts[split_id] == 0:
                    donor = int(np.argmax(counts))
                    counts[donor] -= 1
                    counts[split_id] += 1

        start = 0
        for split_id, count in enumerate(counts):
            end = start + int(count)
            split_indices[split_id].extend(indices[start:end].tolist())
            start = end

    outputs = []
    for indices in split_indices:
        rng.shuffle(indices)
        indices = np.asarray(indices, dtype=np.int64)
        outputs.append({"x": client["x"][indices], "y": labels[indices]})
    return outputs


def _split_client_train_val_test(clients, train_ratio, val_ratio, seed):
    rng = np.random.default_rng(seed)
    train_clients, val_clients, test_clients = [], [], []
    for client_id, client in enumerate(clients):
        count = len(client["y"])
        if count < 3:
            raise ValueError(f"Client {client_id} has fewer than three samples.")
        train_client, val_client, test_client = _stratified_client_split(
            client, train_ratio=train_ratio, val_ratio=val_ratio, rng=rng
        )
        if min(
            len(train_client["y"]),
            len(val_client["y"]),
            len(test_client["y"]),
        ) == 0:
            raise ValueError(
                f"Client {client_id} has an empty train/val/test split."
            )
        train_clients.append(train_client)
        val_clients.append(val_client)
        test_clients.append(test_client)
    return {
        "train": train_clients,
        "val": val_clients,
        "test": test_clients,
    }


def _read_raw_cifar100_client(data_root, dataset, idx, split):
    num_clients = _get_int_env("FEDVIB_NUM_CLIENTS", 20)
    num_classes = _get_int_env("FEDVIB_NUM_CLASSES", 100)
    classes_per_client = _get_int_env("FEDVIB_CLASSES_PER_CLIENT", 10)
    seed = _get_int_env("FEDVIB_SPLIT_SEED", 0)
    min_samples = _get_int_env("FEDVIB_MIN_CLIENT_SAMPLES", 10)
    alpha = _get_float_env("FEDVIB_ALPHA", 0.1)
    train_ratio = _get_float_env("FEDVIB_TRAIN_RATIO", 0.8)
    val_ratio = _get_float_env("FEDVIB_VAL_RATIO", 0.1)
    partition = os.environ.get("FEDVIB_PARTITION", "pathological").lower()
    train_file = os.path.join(data_root, dataset, "train")
    test_file = os.path.join(data_root, dataset, "test")

    if idx < 0 or idx >= num_clients:
        raise IndexError(
            f"Client index {idx} is out of range for FEDVIB_NUM_CLIENTS={num_clients}. "
            f"Set FEDVIB_NUM_CLIENTS to the same value as main.py -nc."
        )

    cache_key = (
        "cifar100_raw",
        os.path.abspath(train_file),
        os.path.abspath(test_file),
        num_clients,
        num_classes,
        classes_per_client,
        seed,
        partition,
        alpha,
        train_ratio,
        val_ratio,
        min_samples,
    )
    if cache_key not in _RAW_CLIENT_CACHE:
        train_x, train_y = _load_cifar100_raw(train_file)
        test_x, test_y = _load_cifar100_raw(test_file)
        x = np.concatenate([train_x, test_x], axis=0)
        y = np.concatenate([train_y, test_y], axis=0)

        if partition == "iid":
            clients = _split_iid(
                x=x,
                y=y,
                num_clients=num_clients,
                seed=seed,
            )
        elif partition in {"pathological", "path", "non-iid", "noniid"}:
            clients = _split_pathological(
                x=x,
                y=y,
                num_clients=num_clients,
                num_classes=num_classes,
                classes_per_client=classes_per_client,
                seed=seed,
                client_class_seed=seed,
            )
        elif partition in {"dirichlet", "dir", "practical"}:
            clients = _split_dirichlet(
                x=x,
                y=y,
                num_clients=num_clients,
                num_classes=num_classes,
                alpha=alpha,
                seed=seed,
                min_samples=min_samples,
            )
        else:
            raise ValueError(
                f"Unsupported FEDVIB_PARTITION={partition!r}. Use "
                "'pathological', 'dirichlet', or 'iid'."
            )

        _RAW_CLIENT_CACHE[cache_key] = _split_client_train_val_test(
            clients,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            seed=seed + 2000,
        )

    return _RAW_CLIENT_CACHE[cache_key][split][idx]


def read_data(dataset, idx, is_train=True, split=None):
    """
    Compatible data reader.

    Supported layouts:
    1. PFLlib generated federated format:
       DATA_ROOT/Dataset/train/0.npz
       DATA_ROOT/Dataset/val/0.npz
       DATA_ROOT/Dataset/test/0.npz

    2. Raw CIFAR-100 python format:
       DATA_ROOT/Cifar100/train    # original CIFAR-100 train file
       DATA_ROOT/Cifar100/test     # original CIFAR-100 test file
       DATA_ROOT/Cifar100/meta

    Environment variables for raw CIFAR-100 mode:
       FEDVIB_NUM_CLIENTS=20              # must match main.py -nc
       FEDVIB_NUM_CLASSES=100
       FEDVIB_CLASSES_PER_CLIENT=10       # pathological non-IID C=10 by default
       FEDVIB_PARTITION=pathological      # pathological, dirichlet, or iid
       FEDVIB_ALPHA=0.1                   # practical Dirichlet label skew
       FEDVIB_TRAIN_RATIO=0.8             # split after merging official train/test
       FEDVIB_VAL_RATIO=0.1
       FEDVIB_SPLIT_SEED=0
    """
    data_root = os.environ.get("FEDVIB_DATA_ROOT", DEFAULT_DATA_ROOT)
    split_name = split if split is not None else ("train" if is_train else "test")
    if split_name not in {"train", "val", "test"}:
        raise ValueError(
            f"Unsupported split {split_name!r}; use 'train', 'val', or 'test'."
        )
    split_path = os.path.join(data_root, dataset, split_name)

    # Standard PFLlib format: train/test are directories containing client npz files.
    npz_file = os.path.join(split_path, str(idx) + ".npz")
    if os.path.isfile(npz_file):
        return _load_npz_client(npz_file)

    # Compatible raw CIFAR-100 format: train/test are ordinary CIFAR-100 files.
    raw_train_path = os.path.join(data_root, dataset, "train")
    if (
        dataset.lower() in {"cifar100", "cifar-100"}
        and os.path.isfile(raw_train_path)
    ):
        return _read_raw_cifar100_client(
            data_root, dataset, idx, split=split_name
        )

    if os.path.isdir(split_path):
        raise FileNotFoundError(
            f"Cannot find client file: {npz_file}. "
            f"Expected PFLlib federated data such as {split_path}/0.npz."
        )

    raise FileNotFoundError(
        f"Cannot locate dataset split: {split_path}. "
        f"Expected either a PFLlib directory containing client .npz files, "
        f"or a raw CIFAR-100 split file named '{split_name}'."
    )


def read_client_data(dataset, idx, is_train=True, few_shot=0, split=None):
    data = read_data(dataset, idx, is_train=is_train, split=split)
    if "News" in dataset:
        data_list = process_text(data)
    elif "Shakespeare" in dataset:
        data_list = process_Shakespeare(data)
    else:
        data_list = process_image(data)

    effective_train = split == "train" if split is not None else is_train
    if effective_train and few_shot > 0:
        shot_cnt_dict = defaultdict(int)
        data_list_new = []
        for data_item in data_list:
            label = data_item[1].item()
            if shot_cnt_dict[label] < few_shot:
                data_list_new.append(data_item)
                shot_cnt_dict[label] += 1
        data_list = data_list_new
    return data_list


def process_image(data):
    X = torch.Tensor(data["x"]).type(torch.float32)
    y = torch.Tensor(data["y"]).type(torch.int64)
    return [(x, y) for x, y in zip(X, y)]


def process_text(data):
    X, X_lens = list(zip(*data["x"]))
    X = torch.Tensor(X).type(torch.int64)
    X_lens = torch.Tensor(X_lens).type(torch.int64)
    y = torch.Tensor(data["y"]).type(torch.int64)
    return [((x, lens), y) for x, lens, y in zip(X, X_lens, y)]


def process_Shakespeare(data):
    X = torch.Tensor(data["x"]).type(torch.int64)
    y = torch.Tensor(data["y"]).type(torch.int64)
    return [(x, y) for x, y in zip(X, y)]

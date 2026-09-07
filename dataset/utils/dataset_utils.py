import os
try:
    import ujson as json
except ImportError:
    import json
import numpy as np
import gc
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from PIL import Image


batch_size = int(os.environ.get("PFL_BATCH_SIZE", "10"))
train_ratio = float(os.environ.get("PFL_TRAIN_RATIO", "0.8"))
val_ratio = float(os.environ.get("PFL_VAL_RATIO", "0.1"))
alpha = float(os.environ.get("PFL_ALPHA", "0.1"))
data_seed = int(os.environ.get("PFL_DATA_SEED", "0"))
dirichlet_max_retries = int(os.environ.get("PFL_DIRICHLET_MAX_RETRIES", "100"))
minimum_client_samples = int(os.environ.get(
    "PFL_MIN_CLIENT_SAMPLES",
    str(int(np.ceil(batch_size / train_ratio))),
))


def _repair_minimum_client_size(idx_batch, minimum_size):
    """Move the fewest possible samples so every client reaches the minimum.

    Extreme Dirichlet settings (notably alpha=0.05 with 100 CIFAR-10
    clients) make rejection sampling for a positive per-client minimum
    effectively non-terminating. This repair preserves the sampled partition
    whenever it is already valid. Otherwise, it only transfers samples from
    clients above the same minimum to clients below it.
    """
    if minimum_size <= 0:
        return idx_batch, 0

    sizes = np.asarray([len(indices) for indices in idx_batch], dtype=np.int64)
    total_before = int(sizes.sum())
    required = int(np.maximum(minimum_size - sizes, 0).sum())
    available = int(np.maximum(sizes - minimum_size, 0).sum())
    if available < required:
        raise ValueError(
            "Cannot enforce the minimum client size: "
            f"need {required} transferable samples but only {available} are "
            f"available above the per-client minimum {minimum_size}."
        )

    moved_samples = 0
    while int(sizes.min()) < minimum_size:
        receiver = int(np.argmin(sizes))
        needed = int(minimum_size - sizes[receiver])

        # Largest donors first minimizes the number of affected clients.
        for donor in np.argsort(-sizes):
            donor = int(donor)
            transferable = int(sizes[donor] - minimum_size)
            if donor == receiver or transferable <= 0:
                continue

            take = min(needed, transferable)
            donor_indices = np.asarray(idx_batch[donor], dtype=np.int64)
            chosen_positions = np.random.choice(
                donor_indices.size, size=take, replace=False
            )
            chosen_mask = np.zeros(donor_indices.size, dtype=bool)
            chosen_mask[chosen_positions] = True

            moved = donor_indices[chosen_mask]
            idx_batch[donor] = donor_indices[~chosen_mask].tolist()
            idx_batch[receiver].extend(moved.tolist())
            sizes[donor] -= take
            sizes[receiver] += take
            moved_samples += take
            needed -= take

            if needed == 0:
                break

        if needed != 0:
            raise RuntimeError(
                f"Failed to repair client {receiver}; {needed} samples are "
                "still required despite a sufficient global sample budget."
            )

    total_after = sum(len(indices) for indices in idx_batch)
    if total_after != total_before:
        raise RuntimeError(
            "Minimum-size repair changed the total number of samples: "
            f"{total_before} -> {total_after}."
        )

    return idx_batch, moved_samples

def check(config_path, train_path, test_path, num_clients, niid=False,
        balance=True, partition=None, val_path=None):
    # check existing dataset
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
        if config['num_clients'] == num_clients and \
            config['non_iid'] == niid and \
            config['balance'] == balance and \
            config['partition'] == partition and \
            config['alpha'] == alpha and \
            config['batch_size'] == batch_size and \
            config.get('minimum_client_samples') == minimum_client_samples and \
            config.get('dirichlet_max_retries') == dirichlet_max_retries and \
            config.get('dirichlet_minimum_repair') is True and \
            (val_path is None or (
                config.get('train_ratio') == train_ratio and
                config.get('val_ratio') == val_ratio and
                config.get('data_seed') == data_seed and
                os.path.isdir(val_path)
            )):
            print("\nDataset already generated.\n")
            return True

    dir_path = os.path.dirname(train_path)
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)
    dir_path = os.path.dirname(test_path)
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)
    if val_path is not None:
        dir_path = os.path.dirname(val_path)
        if not os.path.exists(dir_path):
            os.makedirs(dir_path)

    return False

def separate_data(data, num_clients, num_classes, niid=False, balance=False, partition=None, class_per_client=None):
    X = [[] for _ in range(num_clients)]
    y = [[] for _ in range(num_clients)]
    statistic = [[] for _ in range(num_clients)]

    dataset_content, dataset_label = data
    if minimum_client_samples < 2:
        raise ValueError(
            "PFL_MIN_CLIENT_SAMPLES must be at least 2 so that every client "
            "can have both a training and a test split."
        )

    # The training loader uses drop_last=True, so each client needs at least
    # one complete training batch after the local train/test split. The test
    # loader uses drop_last=False and therefore does not need a full batch.
    least_samples = int(min(
        minimum_client_samples,
        len(dataset_label) / num_clients / 2,
    ))

    dataidx_map = {}

    if not niid:
        partition = 'pat'
        class_per_client = num_classes

    if partition == 'pat':
        idxs = np.array(range(len(dataset_label)))
        idx_for_each_class = []
        for i in range(num_classes):
            idx_for_each_class.append(idxs[dataset_label == i])

        class_num_per_client = [class_per_client for _ in range(num_clients)]
        for i in range(num_classes):
            selected_clients = []
            for client in range(num_clients):
                if class_num_per_client[client] > 0:
                    selected_clients.append(client)
            if len(selected_clients) == 0:
                break
            selected_clients = selected_clients[:int(np.ceil((num_clients/num_classes)*class_per_client))]

            num_all_samples = len(idx_for_each_class[i])
            num_selected_clients = len(selected_clients)
            num_per = num_all_samples / num_selected_clients
            if balance:
                num_samples = [int(num_per) for _ in range(num_selected_clients-1)]
            else:
                num_samples = np.random.randint(max(num_per/10, least_samples/num_classes), num_per, num_selected_clients-1).tolist()
            num_samples.append(num_all_samples-sum(num_samples))

            idx = 0
            for client, num_sample in zip(selected_clients, num_samples):
                if client not in dataidx_map.keys():
                    dataidx_map[client] = idx_for_each_class[i][idx:idx+num_sample]
                else:
                    dataidx_map[client] = np.append(dataidx_map[client], idx_for_each_class[i][idx:idx+num_sample], axis=0)
                idx += num_sample
                class_num_per_client[client] -= 1

    elif partition == "dir":
        # https://github.com/IBM/probabilistic-federated-neural-matching/blob/master/experiment.py
        if dirichlet_max_retries < 1:
            raise ValueError(
                "PFL_DIRICHLET_MAX_RETRIES must be at least 1, got "
                f"{dirichlet_max_retries}."
            )

        K = num_classes
        N = len(dataset_label)
        min_size = 0
        for try_cnt in range(1, dirichlet_max_retries + 1):
            idx_batch = [[] for _ in range(num_clients)]
            for k in range(K):
                idx_k = np.where(dataset_label == k)[0]
                np.random.shuffle(idx_k)
                proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
                proportions = np.array([p*(len(idx_j)<N/num_clients) for p,idx_j in zip(proportions,idx_batch)])
                proportions = proportions/proportions.sum()
                proportions = (np.cumsum(proportions)*len(idx_k)).astype(int)[:-1]
                idx_batch = [idx_j + idx.tolist() for idx_j,idx in zip(idx_batch,np.split(idx_k,proportions))]
            min_size = min(len(idx_j) for idx_j in idx_batch)
            if min_size >= least_samples:
                break
            if try_cnt == 1 or try_cnt % 10 == 0:
                print(
                    "Client data size does not meet the minimum requirement "
                    f"{least_samples}. Retrying Dirichlet allocation "
                    f"({try_cnt}/{dirichlet_max_retries}); current minimum is "
                    f"{min_size}."
                )
        else:
            minimum_before_repair = min(len(idx_j) for idx_j in idx_batch)
            idx_batch, moved_samples = _repair_minimum_client_size(
                idx_batch, least_samples
            )
            min_size = min(len(idx_j) for idx_j in idx_batch)
            print(
                "Dirichlet rejection sampling did not meet the minimum after "
                f"{dirichlet_max_retries} attempts. Applied a constrained "
                f"minimum-size repair: minimum {minimum_before_repair} -> "
                f"{min_size}, moved {moved_samples}/{N} samples."
            )

        for j in range(num_clients):
            dataidx_map[j] = idx_batch[j]

    elif partition == 'exdir':
        r'''This strategy comes from https://arxiv.org/abs/2311.03154
        See details in https://github.com/TsingZ0/PFLlib/issues/139

        This version in PFLlib is slightly different from the original version 
        Some changes are as follows:
        n_nets -> num_clients, n_class -> num_classes
        '''
        C = class_per_client

        '''The first level: allocate labels to clients
        clientidx_map (dict, {label: clientidx}), e.g., C=2, num_clients=5, num_classes=10
            {0: [0, 1], 1: [1, 2], 2: [2, 3], 3: [3, 4], 4: [4, 5], 5: [5, 6], 6: [6, 7], 7: [7, 8], 8: [8, 9], 9: [9, 0]}
        '''
        min_size_per_label = 0
        # You can adjust the `min_require_size_per_label` to meet you requirements
        min_require_size_per_label = max(C * num_clients // num_classes // 2, 1)
        if min_require_size_per_label < 1:
            raise ValueError
        clientidx_map = {}
        while min_size_per_label < min_require_size_per_label:
            # initialize
            for k in range(num_classes):
                clientidx_map[k] = []
            # allocate
            for i in range(num_clients):
                labelidx = np.random.choice(range(num_classes), C, replace=False)
                for k in labelidx:
                    clientidx_map[k].append(i)
            min_size_per_label = min([len(clientidx_map[k]) for k in range(num_classes)])

        '''The second level: allocate data idx'''
        dataidx_map = {}
        y_train = dataset_label
        min_size = 0
        min_require_size = 10
        K = num_classes
        N = len(y_train)
        print("\n*****clientidx_map*****")
        print(clientidx_map)
        print("\n*****Number of clients per label*****")
        print([len(clientidx_map[i]) for i in range(len(clientidx_map))])

        # ensure per client' sampling size >= min_require_size (is set to 10 originally in [3])
        while min_size < min_require_size:
            idx_batch = [[] for _ in range(num_clients)]
            # for each class in the dataset
            for k in range(K):
                idx_k = np.where(y_train == k)[0]
                np.random.shuffle(idx_k)
                proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
                # Balance
                # Case 1 (original case in Dir): Balance the number of sample per client
                proportions = np.array([p * (len(idx_j) < N / num_clients and j in clientidx_map[k]) for j, (p, idx_j) in enumerate(zip(proportions, idx_batch))])
                # Case 2: Don't balance
                #proportions = np.array([p * (j in label_netidx_map[k]) for j, (p, idx_j) in enumerate(zip(proportions, idx_batch))])
                proportions = proportions / proportions.sum()
                proportions = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
                # process the remainder samples
                '''Note: Process the remainder data samples (yipeng, 2023-11-14).
                There are some cases that the samples of class k are not allocated completely, i.e., proportions[-1] < len(idx_k)
                In these cases, the remainder data samples are assigned to the last client in `clientidx_map[k]`.
                '''
                if proportions[-1] != len(idx_k):
                    for w in range(clientidx_map[k][-1], num_clients-1):
                        proportions[w] = len(idx_k)
                idx_batch = [idx_j + idx.tolist() for idx_j, idx in zip(idx_batch, np.split(idx_k, proportions))]
                min_size = min([len(idx_j) for idx_j in idx_batch])

        for j in range(num_clients):
            np.random.shuffle(idx_batch[j])
            dataidx_map[j] = idx_batch[j]

    else:
        raise NotImplementedError

    # assign data
    for client in range(num_clients):
        idxs = dataidx_map[client]
        X[client] = dataset_content[idxs]
        y[client] = dataset_label[idxs]

        for i in np.unique(y[client]):
            statistic[client].append((int(i), int(sum(y[client]==i))))


    del data
    # gc.collect()

    for client in range(num_clients):
        print(f"Client {client}\t Size of data: {len(X[client])}\t Labels: ", np.unique(y[client]))
        print(f"\t\t Samples of labels: ", [i for i in statistic[client]])
        print("-" * 50)

    return X, y, statistic


def split_data(X, y):
    # Split dataset
    train_data, test_data = [], []
    num_samples = {'train':[], 'test':[]}

    for i in range(len(y)):
        X_train, X_test, y_train, y_test = train_test_split(
            X[i], y[i], train_size=train_ratio, shuffle=True)

        train_data.append({'x': X_train, 'y': y_train})
        num_samples['train'].append(len(y_train))
        test_data.append({'x': X_test, 'y': y_test})
        num_samples['test'].append(len(y_test))

    print("Total number of samples:", sum(num_samples['train'] + num_samples['test']))
    print("The number of train samples:", num_samples['train'])
    print("The number of test samples:", num_samples['test'])
    print()
    del X, y
    # gc.collect()

    return train_data, test_data


def _stratified_three_way_indices(labels, train_fraction, val_fraction):
    """Split one client's indices per class to preserve its label histogram."""
    test_fraction = 1.0 - train_fraction - val_fraction
    if train_fraction <= 0 or val_fraction <= 0 or test_fraction <= 0:
        raise ValueError(
            "PFL_TRAIN_RATIO and PFL_VAL_RATIO must define positive "
            "train/validation/test fractions."
        )

    split_indices = [[], [], []]
    fractions = np.asarray(
        [train_fraction, val_fraction, test_fraction], dtype=np.float64
    )
    labels = np.asarray(labels)

    for label in np.unique(labels):
        label_indices = np.where(labels == label)[0]
        np.random.shuffle(label_indices)
        expected = fractions * len(label_indices)
        counts = np.floor(expected).astype(np.int64)
        remainder = int(len(label_indices) - counts.sum())
        order = np.argsort(-(expected - counts))
        for split_id in order[:remainder]:
            counts[split_id] += 1

        # If a class has enough samples, represent it in all three splits.
        if len(label_indices) >= 3:
            for split_id in range(3):
                if counts[split_id] == 0:
                    donor = int(np.argmax(counts))
                    counts[donor] -= 1
                    counts[split_id] += 1

        start = 0
        for split_id, count in enumerate(counts):
            end = start + int(count)
            split_indices[split_id].extend(label_indices[start:end].tolist())
            start = end

    for indices in split_indices:
        np.random.shuffle(indices)
    return tuple(np.asarray(indices, dtype=np.int64) for indices in split_indices)


def split_data_with_validation(X, y):
    """Create paper-aligned per-client 8:1:1 train/validation/test splits."""
    train_data, val_data, test_data = [], [], []
    num_samples = {'train': [], 'val': [], 'test': []}

    for client_id in range(len(y)):
        train_idx, val_idx, test_idx = _stratified_three_way_indices(
            y[client_id],
            train_fraction=train_ratio,
            val_fraction=val_ratio,
        )
        if min(len(train_idx), len(val_idx), len(test_idx)) == 0:
            raise ValueError(
                f"Client {client_id} has an empty train/val/test split. "
                "Increase its sample count or weaken the partition."
            )
        train_data.append({'x': X[client_id][train_idx], 'y': y[client_id][train_idx]})
        val_data.append({'x': X[client_id][val_idx], 'y': y[client_id][val_idx]})
        test_data.append({'x': X[client_id][test_idx], 'y': y[client_id][test_idx]})
        num_samples['train'].append(len(train_idx))
        num_samples['val'].append(len(val_idx))
        num_samples['test'].append(len(test_idx))

    print("Total number of samples:", sum(
        num_samples['train'] + num_samples['val'] + num_samples['test']
    ))
    print("The number of train samples:", num_samples['train'])
    print("The number of validation samples:", num_samples['val'])
    print("The number of test samples:", num_samples['test'])
    print()
    del X, y
    return train_data, val_data, test_data

def save_file(config_path, train_path, test_path, train_data, test_data, num_clients,
                num_classes, statistic, niid=False, balance=True, partition=None,
                val_path=None, val_data=None):
    config = {
        'num_clients': num_clients,
        'num_classes': num_classes,
        'non_iid': niid,
        'balance': balance,
        'partition': partition,
        'Size of samples for labels in clients': statistic,
        'alpha': alpha,
        'batch_size': batch_size,
        'minimum_client_samples': minimum_client_samples,
        'dirichlet_max_retries': dirichlet_max_retries,
        'dirichlet_minimum_repair': True,
        'train_ratio': train_ratio,
        'val_ratio': val_ratio if val_data is not None else 0.0,
        'test_ratio': 1.0 - train_ratio - val_ratio if val_data is not None else 1.0 - train_ratio,
        'data_seed': data_seed,
    }

    # gc.collect()
    print("Saving to disk.\n")

    for idx, train_dict in enumerate(train_data):
        with open(train_path + str(idx) + '.npz', 'wb') as f:
            np.savez_compressed(f, data=train_dict)
    for idx, test_dict in enumerate(test_data):
        with open(test_path + str(idx) + '.npz', 'wb') as f:
            np.savez_compressed(f, data=test_dict)
    if val_data is not None:
        if val_path is None:
            raise ValueError("val_path is required when val_data is provided.")
        if not os.path.exists(val_path):
            os.makedirs(val_path)
        for idx, val_dict in enumerate(val_data):
            with open(val_path + str(idx) + '.npz', 'wb') as f:
                np.savez_compressed(f, data=val_dict)
    with open(config_path, 'w') as f:
        json.dump(config, f)

    print("Finish generating dataset.\n")


class ImageDataset(Dataset):
    def __init__(self, dataframe, image_folder, transform=None):
        """
        Args:
            dataframe (pd.DataFrame): DataFrame containing file names
            image_folder (str): Path to the folder containing the images
            transform (callable, optional): Optional transform to be applied to the image
        """
        self.dataframe = dataframe
        self.image_folder = image_folder
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        # Get the file name from the DataFrame
        img_name = self.dataframe.iloc[idx]['file_name']
        img_label = self.dataframe.iloc[idx]['class']
        img_path = os.path.join(self.image_folder, img_name)
        
        # Load the image using PIL
        image = Image.open(img_path).convert('RGB')  # Ensure RGB if not grayscale
        
        if self.transform:
            image = self.transform(image)
        
        return image, img_label

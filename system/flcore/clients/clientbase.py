import copy
import torch
import torch.nn as nn
import numpy as np
import os
from torch.utils.data import DataLoader
from sklearn.preprocessing import label_binarize
from sklearn import metrics
from utils.data_utils import read_client_data


class Client(object):
    """
    Base class for clients in federated learning.
    """

    def __init__(self, args, id, train_samples, test_samples, **kwargs):
        self.model = copy.deepcopy(args.model)
        self.algorithm = args.algorithm
        self.dataset = args.dataset
        self.device = args.device
        self.id = id  # integer
        self.save_folder_name = args.save_folder_name

        self.num_classes = args.num_classes
        self.train_samples = train_samples
        self.test_samples = test_samples
        self.batch_size = args.batch_size
        self.learning_rate = args.local_learning_rate
        self.paper_protocol = getattr(args, "paper_protocol", False)
        self.baseline_sgd_momentum = getattr(
            args, "baseline_sgd_momentum", 0.0
        )
        self.baseline_weight_decay = getattr(
            args, "baseline_weight_decay", 0.0
        )
        self.baseline_head_learning_rate = getattr(
            args, "baseline_head_learning_rate", None
        )
        self.local_epochs = args.local_epochs
        self.few_shot = args.few_shot

        # check BatchNorm
        self.has_BatchNorm = False
        for layer in self.model.children():
            if isinstance(layer, nn.BatchNorm2d):
                self.has_BatchNorm = True
                break

        self.train_slow = kwargs['train_slow']
        self.send_slow = kwargs['send_slow']
        self.train_time_cost = {'num_rounds': 0, 'total_cost': 0.0}
        self.send_time_cost = {'num_rounds': 0, 'total_cost': 0.0}

        self.loss = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.SGD(
            self._optimizer_parameter_groups(),
            lr=self.learning_rate,
            momentum=self.baseline_sgd_momentum,
            weight_decay=self.baseline_weight_decay,
        )
        self.learning_rate_scheduler = torch.optim.lr_scheduler.ExponentialLR(
            optimizer=self.optimizer, 
            gamma=args.learning_rate_decay_gamma
        )
        self.learning_rate_decay = args.learning_rate_decay

    @staticmethod
    def _is_head_parameter(name):
        return (
            name.startswith("fc.")
            or name.startswith("head.")
            or name.startswith("bottleneck.")
            or ".fc." in name
            or ".head." in name
            or ".bottleneck." in name
        )

    def _optimizer_parameter_groups(self):
        head_lr = self.baseline_head_learning_rate
        if head_lr is None or np.isclose(head_lr, self.learning_rate):
            return self.model.parameters()

        backbone = []
        head = []
        for name, parameter in self.model.named_parameters():
            if self._is_head_parameter(name):
                head.append(parameter)
            else:
                backbone.append(parameter)
        groups = []
        if backbone:
            groups.append({"params": backbone, "lr": self.learning_rate})
        if head:
            groups.append({"params": head, "lr": head_lr})
        return groups


    def load_train_data(self, batch_size=None, drop_last=None, shuffle=True):
        if batch_size == None:
            batch_size = self.batch_size
        train_data = read_client_data(self.dataset, self.id, is_train=True, few_shot=self.few_shot)
        if drop_last is None:
            # Every method in the paper must consume the same samples.  Keep
            # the legacy PFLlib behavior outside the controlled protocol.
            drop_last = not self.paper_protocol
        # Natural-terminal datasets can contain clients with fewer than one
        # nominal batch. Never silently turn a local epoch into zero updates.
        if self.dataset.lower() == "wisdm" or len(train_data) < batch_size:
            drop_last = False
        return DataLoader(
            train_data,
            batch_size,
            drop_last=drop_last,
            shuffle=shuffle,
        )

    def load_test_data(self, batch_size=None):
        if batch_size == None:
            batch_size = self.batch_size
        test_data = read_client_data(self.dataset, self.id, is_train=False, few_shot=self.few_shot)
        return DataLoader(test_data, batch_size, drop_last=False, shuffle=False)

    def load_validation_data(self, batch_size=None):
        if batch_size is None:
            batch_size = self.batch_size
        validation_data = read_client_data(
            self.dataset,
            self.id,
            is_train=False,
            few_shot=self.few_shot,
            split="val",
        )
        return DataLoader(
            validation_data,
            batch_size,
            drop_last=False,
            shuffle=False,
        )

    def paper_forward(self, x):
        """Return logits for paper-protocol validation/test evaluation."""
        return self.model(x)

    def paper_metrics(self, split="test", calibration_bins=15):
        """Client-level metrics used by the unified paper protocol."""
        if split == "val":
            loader = self.load_validation_data()
        elif split == "test":
            loader = self.load_test_data()
        else:
            raise ValueError("paper_metrics split must be 'val' or 'test'.")

        self.model.eval()
        correct = 0
        count = 0
        nll_sum = 0.0
        predictions = []
        targets = []
        bin_count = np.zeros(calibration_bins, dtype=np.float64)
        bin_confidence = np.zeros(calibration_bins, dtype=np.float64)
        bin_correct = np.zeros(calibration_bins, dtype=np.float64)

        with torch.no_grad():
            for x, y in loader:
                if isinstance(x, list):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device)
                logits = self.paper_forward(x)
                probabilities = torch.softmax(logits, dim=1)
                confidence, predicted = probabilities.max(dim=1)

                correct_mask = predicted.eq(y)
                correct += int(correct_mask.sum().item())
                count += int(y.numel())
                nll_sum += float(
                    torch.nn.functional.cross_entropy(
                        logits, y, reduction="sum"
                    ).item()
                )
                predictions.append(predicted.detach().cpu().numpy())
                targets.append(y.detach().cpu().numpy())

                indices = torch.clamp(
                    (confidence * calibration_bins).long(),
                    max=calibration_bins - 1,
                )
                for bin_id in range(calibration_bins):
                    selected = indices == bin_id
                    if selected.any():
                        bin_count[bin_id] += int(selected.sum().item())
                        bin_confidence[bin_id] += float(
                            confidence[selected].sum().item()
                        )
                        bin_correct[bin_id] += int(
                            correct_mask[selected].sum().item()
                        )

        if count == 0:
            raise RuntimeError(
                f"Client {self.id} has no samples in the {split} split."
            )
        predictions = np.concatenate(predictions)
        targets = np.concatenate(targets)
        macro_f1 = metrics.f1_score(
            targets,
            predictions,
            average="macro",
            labels=np.unique(targets),
            zero_division=0,
        )
        return {
            "correct": correct,
            "count": count,
            "accuracy": correct / count,
            "macro_f1": float(macro_f1),
            "nll_sum": nll_sum,
            "bin_count": bin_count,
            "bin_confidence": bin_confidence,
            "bin_correct": bin_correct,
        }
        
    def set_parameters(self, model):
        for new_param, old_param in zip(model.parameters(), self.model.parameters()):
            old_param.data = new_param.data.clone()

    def clone_model(self, model, target):
        for param, target_param in zip(model.parameters(), target.parameters()):
            target_param.data = param.data.clone()
            # target_param.grad = param.grad.clone()

    def update_parameters(self, model, new_params):
        for param, new_param in zip(model.parameters(), new_params):
            param.data = new_param.data.clone()

    def test_metrics(self):
        testloaderfull = self.load_test_data()
        # self.model = self.load_model('model')
        # self.model.to(self.device)
        self.model.eval()

        test_acc = 0
        test_num = 0
        y_prob = []
        y_true = []
        
        with torch.no_grad():
            for x, y in testloaderfull:
                if type(x) == type([]):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device)
                output = self.model(x)

                test_acc += (torch.sum(torch.argmax(output, dim=1) == y)).item()
                test_num += y.shape[0]

                y_prob.append(output.detach().cpu().numpy())
                nc = self.num_classes
                if self.num_classes == 2:
                    nc += 1
                lb = label_binarize(y.detach().cpu().numpy(), classes=np.arange(nc))
                if self.num_classes == 2:
                    lb = lb[:, :2]
                y_true.append(lb)

        # self.model.cpu()
        # self.save_model(self.model, 'model')

        y_prob = np.concatenate(y_prob, axis=0)
        y_true = np.concatenate(y_true, axis=0)

        auc = metrics.roc_auc_score(y_true, y_prob, average='micro')
        
        return test_acc, test_num, auc

    def train_metrics(self):
        trainloader = self.load_train_data()
        # self.model = self.load_model('model')
        # self.model.to(self.device)
        self.model.eval()

        train_num = 0
        losses = 0
        with torch.no_grad():
            for x, y in trainloader:
                if type(x) == type([]):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device)
                output = self.model(x)
                loss = self.loss(output, y)
                train_num += y.shape[0]
                losses += loss.item() * y.shape[0]

        # self.model.cpu()
        # self.save_model(self.model, 'model')

        return losses, train_num

    # def get_next_train_batch(self):
    #     try:
    #         # Samples a new batch for persionalizing
    #         (x, y) = next(self.iter_trainloader)
    #     except StopIteration:
    #         # restart the generator if the previous generator is exhausted.
    #         self.iter_trainloader = iter(self.trainloader)
    #         (x, y) = next(self.iter_trainloader)

    #     if type(x) == type([]):
    #         x = x[0]
    #     x = x.to(self.device)
    #     y = y.to(self.device)

    #     return x, y


    def save_item(self, item, item_name, item_path=None):
        if item_path == None:
            item_path = self.save_folder_name
        if not os.path.exists(item_path):
            os.makedirs(item_path)
        torch.save(item, os.path.join(item_path, "client_" + str(self.id) + "_" + item_name + ".pt"))

    def load_item(self, item_name, item_path=None):
        if item_path == None:
            item_path = self.save_folder_name
        return torch.load(os.path.join(item_path, "client_" + str(self.id) + "_" + item_name + ".pt"))

    # @staticmethod
    # def model_exists():
    #     return os.path.exists(os.path.join("models", "server" + ".pt"))

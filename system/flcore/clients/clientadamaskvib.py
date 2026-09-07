import copy
import time
import torch
import numpy as np
from flcore.clients.clientbase import Client
from utils.data_utils import read_client_data
from utils.schedule_utils import linear_warmup_anneal_strength


class clientAdaMaskVIB(Client):
    def __init__(self, args, id, train_samples, test_samples, **kwargs):
        super().__init__(args, id, train_samples, test_samples, **kwargs)

        self.latent_dim = args.vib_latent_dim
        self.beta_vib = args.vib_beta
        self.gate_lambda = args.vib_gate_lambda
        self.mask_threshold = args.vib_mask_threshold
        self.benefit_momentum = args.vib_benefit_momentum
        self.eps = args.vib_eps
        self.ablation = args.vib_ablation
        self.seed = getattr(args, "current_seed", args.seed)
        self.pa_warmup_rounds = args.vib_pa_warmup_rounds
        self.pa_anneal_rounds = args.vib_pa_anneal_rounds
        self.gate_warmup_rounds = args.vib_gate_warmup_rounds
        self.gate_anneal_rounds = args.vib_gate_anneal_rounds
        self.mask_warmup_rounds = args.vib_mask_warmup_rounds
        self.mask_anneal_rounds = args.vib_mask_anneal_rounds
        self.schedule_clock = args.vib_schedule_clock
        self.gate_learning_rate = args.vib_gate_learning_rate
        self.latent_learning_rate = args.vib_latent_learning_rate
        self.logvar_learning_rate = args.vib_logvar_learning_rate
        self.sgd_momentum = args.vib_sgd_momentum
        self.weight_decay = args.vib_weight_decay
        self.gate_steps = args.vib_gate_steps
        self.benefit_estimator = args.vib_benefit_estimator
        self.budget_manifest = None
        if args.vib_budget_manifest:
            manifest_path = args.vib_budget_manifest.format(
                seed=self.seed,
                run=getattr(args, "current_run", 0),
            )
            manifest = np.load(manifest_path, allow_pickle=False)
            if "client_mask_history" not in manifest:
                raise ValueError(
                    "--vib_budget_manifest must contain client_mask_history."
                )
            self.budget_manifest = manifest["client_mask_history"]
        self.current_global_round = 0
        self.current_schedule_progress = 0.0
        self.local_round = 0
        if self.ablation in {
            "no_pa_vib",
            "stochastic_bottleneck",
            "deterministic_bottleneck",
        }:
            self.beta_vib = 0.0

        gate_init = torch.full(
            (self.latent_dim,),
            float(args.vib_gate_init),
            device=self.device,
        )
        self.gate_logit = torch.nn.Parameter(torch.logit(gate_init))
        self.benefit_ema = torch.zeros(self.latent_dim, device=self.device)
        self.signed_benefit_ema = torch.zeros(
            self.latent_dim, device=self.device
        )
        self.global_prototypes = torch.zeros(self.num_classes, self.latent_dim, device=self.device)

        if self.gate_learning_rate is None:
            self.gate_learning_rate = self.learning_rate
        named_parameters = list(self.model.named_parameters())
        self.logvar_params = [
            parameter
            for name, parameter in named_parameters
            if name.startswith("logvar_layer.")
        ]
        self.latent_head_params = [
            parameter
            for name, parameter in named_parameters
            if name.startswith("mu_layer.") or name.startswith("fc.")
        ]
        self.backbone_params = [
            parameter
            for name, parameter in named_parameters
            if not name.startswith("logvar_layer.")
            and not name.startswith("mu_layer.")
            and not name.startswith("fc.")
        ]
        self.optimizer = torch.optim.SGD(
            [
                {
                    "params": self.backbone_params,
                    "lr": self.learning_rate,
                    "name": "backbone",
                },
                {
                    "params": self.latent_head_params,
                    "lr": self.latent_learning_rate,
                    "name": "latent_mean_and_head",
                },
                {
                    "params": self.logvar_params,
                    "lr": self.logvar_learning_rate,
                    "name": "logvar",
                },
            ],
            momentum=self.sgd_momentum,
            weight_decay=self.weight_decay,
        )
        # The gate is represented by a sigmoid logit initialized close to one.
        # Adam avoids the near-zero effective SGD steps caused by the sigmoid
        # Jacobian at r=0.95 while retaining the bounded gate parameterization.
        self.gate_optimizer = torch.optim.Adam(
            [self.gate_logit],
            lr=self.gate_learning_rate,
        )
        self.learning_rate_scheduler = torch.optim.lr_scheduler.ExponentialLR(
            optimizer=self.optimizer,
            gamma=args.learning_rate_decay_gamma
        )
        self.gate_learning_rate_scheduler = (
            torch.optim.lr_scheduler.ExponentialLR(
                optimizer=self.gate_optimizer,
                gamma=args.learning_rate_decay_gamma,
            )
        )

        self.active_mask = torch.ones(self.latent_dim, device=self.device)
        self.last_mask_flip_rate = 0.0
        self.last_benefit_cv = 0.0
        self.effective_mask_threshold = 0.0
        self.normalized_benefit = torch.zeros(self.latent_dim, device=self.device)
        self.proto_mean = torch.zeros(self.num_classes, self.latent_dim, device=self.device)
        self.proto_support = torch.zeros(self.num_classes, self.latent_dim, device=self.device)
        self.proto_sum = torch.zeros(self.num_classes, self.latent_dim, device=self.device)
        self.proto_count = torch.zeros(self.num_classes, device=self.device)
        self.label_hist = torch.zeros(self.num_classes, device=self.device)
        self.last_train_diagnostics = {
            "classification_loss": float("nan"),
            "pa_vib_loss": float("nan"),
            "gate_cost": float("nan"),
            "total_loss": float("nan"),
            "gate_mean": float(args.vib_gate_init),
            "gate_std": 0.0,
            "posterior_std_mean": float(np.exp(0.5 * args.vib_logvar_init)),
            "schedule_progress": 0.0,
            "schedule_strength": 0.0,
            "gate_schedule_strength": 0.0,
            "mask_schedule_strength": 0.0,
            "effective_mask_threshold": 0.0,
            "backbone_grad_norm": float("nan"),
            "latent_grad_norm": float("nan"),
            "logvar_grad_norm": float("nan"),
            "gate_grad_norm": float("nan"),
            "mask_flip_rate": 0.0,
            "benefit_cv": 0.0,
        }
        for _, label in read_client_data(
            self.dataset,
            self.id,
            is_train=True,
            few_shot=self.few_shot,
            split="train",
        ):
            self.label_hist[int(label.item())] += 1
        self.cached_active_mask = self.active_mask.detach().clone()
        self.cached_classes = torch.nonzero(
            self.label_hist > 0, as_tuple=False
        ).flatten()
        self.initial_classifier_weight = self.model.fc.weight.detach().clone()
        self.initial_classifier_bias = self.model.fc.bias.detach().clone()
        self.initial_prototype_cache = self.global_prototypes.detach().clone()

    def reset_unrefreshed_cache(self, active_indices, class_indices):
        """Reset entries omitted by a sparse rejoin downlink for the no-cache control."""
        active_indices = active_indices.to(self.device, dtype=torch.long)
        class_indices = class_indices.to(self.device, dtype=torch.long)
        keep_dims = torch.zeros(
            self.latent_dim, dtype=torch.bool, device=self.device
        )
        keep_dims[active_indices] = True
        keep_classes = torch.zeros(
            self.num_classes, dtype=torch.bool, device=self.device
        )
        keep_classes[class_indices] = True
        with torch.no_grad():
            self.model.fc.weight[:, ~keep_dims] = (
                self.initial_classifier_weight[:, ~keep_dims]
            )
            missing_proto = ~(keep_classes.view(-1, 1) & keep_dims.view(1, -1))
            self.global_prototypes[missing_proto] = (
                self.initial_prototype_cache[missing_proto]
            )

    def set_global_state(
        self,
        classifier_weight,
        classifier_bias,
        prototypes,
        active_indices=None,
        source_active_indices=None,
        class_indices=None,
        global_round=None,
        schedule_progress=None,
    ):
        # Only the cached semantic interface is refreshed.  The backbone,
        # posterior heads and soft gate remain permanently client-local.
        if active_indices is None:
            active_indices = torch.arange(self.latent_dim, device=self.device)
        else:
            active_indices = active_indices.to(self.device, dtype=torch.long)
        if source_active_indices is None:
            source_active_indices = active_indices
        else:
            source_active_indices = source_active_indices.to(
                self.device, dtype=torch.long
            )
        if source_active_indices.numel() != active_indices.numel():
            raise ValueError(
                "source_active_indices and active_indices must have equal length."
            )
        if class_indices is None:
            class_indices = torch.arange(self.num_classes, device=self.device)
        else:
            class_indices = class_indices.to(self.device, dtype=torch.long)
        with torch.no_grad():
            self.model.fc.weight.index_copy_(
                1,
                active_indices,
                classifier_weight.to(self.device).index_select(
                    1, source_active_indices
                ),
            )
            self.model.fc.bias.copy_(classifier_bias.to(self.device))
            if active_indices.numel() and class_indices.numel():
                rows = class_indices.view(-1, 1)
                target_cols = active_indices.view(1, -1)
                source_cols = source_active_indices.view(1, -1)
                self.global_prototypes[rows, target_cols] = prototypes[
                    rows, source_cols
                ].to(self.device)
        if global_round is not None:
            self.current_global_round = int(global_round)
        if schedule_progress is not None:
            self.current_schedule_progress = float(schedule_progress)

    def _gate(self, requires_grad=False):
        if self.ablation in {
            "no_soft_gate",
            "no_gate_participation",
            "stochastic_bottleneck",
        }:
            return torch.ones(
                self.latent_dim,
                device=self.device,
                requires_grad=requires_grad,
            )
        return torch.sigmoid(self.gate_logit)

    def _pa_strength(self):
        """Strength for posterior sampling and PA-VIB."""
        if self.ablation == "stochastic_bottleneck":
            return 1.0
        if self.ablation == "deterministic_bottleneck":
            return 0.0
        return linear_warmup_anneal_strength(
            self.current_schedule_progress,
            self.pa_warmup_rounds,
            self.pa_anneal_rounds,
        )

    def _gate_strength(self):
        return linear_warmup_anneal_strength(
            self.current_schedule_progress,
            self.gate_warmup_rounds,
            self.gate_anneal_rounds,
        )

    def _mask_strength(self):
        return linear_warmup_anneal_strength(
            self.current_schedule_progress,
            self.mask_warmup_rounds,
            self.mask_anneal_rounds,
        )

    def _in_mask_warmup(self):
        return self.current_schedule_progress <= self.mask_warmup_rounds

    def _prior(self, y):
        if self.ablation == "no_conditional_prior":
            shape = (y.shape[0], self.latent_dim)
            return (
                torch.zeros(shape, device=self.device),
                torch.ones(shape, device=self.device),
            )

        prior_mean = self.global_prototypes[y]
        return prior_mean, torch.ones_like(prior_mean)

    @staticmethod
    def _gradient_norm(parameters):
        squared_norm = None
        for parameter in parameters:
            if parameter.grad is None:
                continue
            value = parameter.grad.detach().pow(2).sum()
            squared_norm = value if squared_norm is None else squared_norm + value
        if squared_norm is None:
            return 0.0
        return float(torch.sqrt(squared_norm).item())

    def _update_benefit(self, gate_grad, gate, epoch_accumulator=None):
        """Update deletion-benefit statistics without rectifying batch noise."""
        if gate_grad is None:
            return
        if self.benefit_estimator == "batch_positive":
            batch_benefit = torch.clamp(-gate_grad.detach(), min=0.0)
            self.benefit_ema = (
                self.benefit_momentum * self.benefit_ema
                + (1.0 - self.benefit_momentum) * batch_benefit
            )
            return

        # A first-order estimate of the loss increase caused by deleting a
        # dimension is -r_j dL/dr_j. Keep its sign during smoothing and take
        # the positive part only when forming the participation statistic.
        signed_signal = -gate_grad.detach() * gate.detach()
        if self.benefit_estimator == "epoch_signed":
            epoch_accumulator["sum"] += signed_signal
            epoch_accumulator["count"] += 1
            return

        self.signed_benefit_ema = (
            self.benefit_momentum * self.signed_benefit_ema
            + (1.0 - self.benefit_momentum) * signed_signal
        )
        self.benefit_ema = torch.clamp(
            self.signed_benefit_ema, min=0.0
        )

    def _finish_epoch_benefit(self, epoch_accumulator):
        if (
            self.benefit_estimator != "epoch_signed"
            or epoch_accumulator["count"] == 0
        ):
            return
        signed_signal = (
            epoch_accumulator["sum"] / epoch_accumulator["count"]
        )
        self.signed_benefit_ema = (
            self.benefit_momentum * self.signed_benefit_ema
            + (1.0 - self.benefit_momentum) * signed_signal
        )
        self.benefit_ema = torch.clamp(
            self.signed_benefit_ema, min=0.0
        )

    def _extra_gate_step(self, x, y, gate_strength):
        """Run one deterministic gate-only update on the current model."""
        gate = self._gate(requires_grad=True)
        logits, _, _ = self.model.forward_vib(
            x,
            gate=gate,
            sample=False,
            noise_scale=0.0,
        )
        gate_loss = self.loss(logits, y)
        gate_loss = gate_loss + gate_strength * self.gate_lambda * torch.mean(gate)
        gate_gradient = torch.autograd.grad(
            gate_loss,
            self.gate_logit,
            allow_unused=True,
        )[0]
        if gate_gradient is None:
            return
        self.gate_optimizer.zero_grad()
        self.gate_logit.grad = gate_gradient
        self.gate_optimizer.step()

    def train(self):
        trainloader = self.load_train_data(
            drop_last=False,
            shuffle=True,
        )
        self.model.train()
        start_time = time.time()
        pa_strength = self._pa_strength()
        gate_strength = self._gate_strength()
        deterministic_control = self.ablation == "deterministic_bottleneck"
        stochastic_control = self.ablation == "stochastic_bottleneck"
        noise_scale = (
            0.0
            if deterministic_control
            else (1.0 if stochastic_control else pa_strength)
        )
        diagnostic_sums = {
            "classification_loss": 0.0,
            "pa_vib_loss": 0.0,
            "gate_cost": 0.0,
            "total_loss": 0.0,
            "gate_mean": 0.0,
            "gate_std": 0.0,
            "posterior_std_mean": 0.0,
            "backbone_grad_norm": 0.0,
            "latent_grad_norm": 0.0,
            "logvar_grad_norm": 0.0,
            "gate_grad_norm": 0.0,
        }
        diagnostic_batches = 0

        max_local_epochs = self.local_epochs
        if self.train_slow:
            max_local_epochs = np.random.randint(1, max(2, max_local_epochs // 2 + 1))

        for epoch in range(max_local_epochs):
            epoch_benefit = {
                "sum": torch.zeros(self.latent_dim, device=self.device),
                "count": 0,
            }
            for x, y in trainloader:
                if type(x) == type([]):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device)
                if self.train_slow:
                    time.sleep(0.1 * np.abs(np.random.rand()))

                gate = self._gate(requires_grad=True)
                output, mu, logvar = self.model.forward_vib(
                    x,
                    gate=gate,
                    sample=noise_scale > 0.0,
                    noise_scale=noise_scale,
                )
                loss_cls = self.loss(output, y)

                prior_mean, prior_var = self._prior(y)
                posterior_var = torch.exp(logvar)
                kl_dim = 0.5 * (
                    torch.log(prior_var / posterior_var)
                    + (posterior_var + (mu - prior_mean).pow(2)) / prior_var
                    - 1.0
                )
                loss_pa = (gate.detach().view(1, -1) * kl_dim).sum(dim=1).mean()
                gate_is_trainable = self.ablation not in {
                    "no_soft_gate",
                    "no_gate_participation",
                    "stochastic_bottleneck",
                }
                if gate_is_trainable:
                    loss_cost = self.gate_lambda * torch.mean(gate)
                else:
                    loss_cost = torch.zeros((), device=self.device)
                loss = (
                    loss_cls
                    + pa_strength * self.beta_vib * loss_pa
                    + gate_strength * loss_cost
                )

                gate_grad = torch.autograd.grad(
                    loss_cls,
                    gate,
                    retain_graph=True,
                    allow_unused=True
                )[0]
                self._update_benefit(
                    gate_grad,
                    gate,
                    epoch_accumulator=epoch_benefit,
                )

                self.optimizer.zero_grad()
                self.gate_optimizer.zero_grad()
                loss.backward()
                diagnostic_sums["backbone_grad_norm"] += (
                    self._gradient_norm(self.backbone_params)
                )
                diagnostic_sums["latent_grad_norm"] += (
                    self._gradient_norm(self.latent_head_params)
                )
                diagnostic_sums["logvar_grad_norm"] += (
                    self._gradient_norm(self.logvar_params)
                )
                diagnostic_sums["gate_grad_norm"] += (
                    self._gradient_norm([self.gate_logit])
                )
                self.optimizer.step()
                if self.gate_logit.grad is not None:
                    self.gate_optimizer.step()
                if gate_is_trainable:
                    for _ in range(self.gate_steps - 1):
                        self._extra_gate_step(
                            x,
                            y,
                            gate_strength=gate_strength,
                        )

                diagnostic_sums["classification_loss"] += loss_cls.item()
                diagnostic_sums["pa_vib_loss"] += (
                    pa_strength * self.beta_vib * loss_pa
                ).item()
                diagnostic_sums["gate_cost"] += (
                    gate_strength * loss_cost
                ).item()
                diagnostic_sums["total_loss"] += loss.item()
                diagnostic_sums["gate_mean"] += gate.detach().mean().item()
                diagnostic_sums["gate_std"] += (
                    gate.detach().std(unbiased=False).item()
                )
                diagnostic_sums["posterior_std_mean"] += (
                    torch.exp(0.5 * logvar.detach()).mean().item()
                )
                diagnostic_batches += 1
            self._finish_epoch_benefit(epoch_benefit)

        if self.learning_rate_decay:
            self.learning_rate_scheduler.step()
            self.gate_learning_rate_scheduler.step()

        self._update_upload_statistics()
        self.local_round += 1
        if diagnostic_batches > 0:
            self.last_train_diagnostics = {
                key: value / diagnostic_batches
                for key, value in diagnostic_sums.items()
            }
            self.last_train_diagnostics[
                "schedule_progress"
            ] = self.current_schedule_progress
            self.last_train_diagnostics[
                "schedule_strength"
            ] = pa_strength
            self.last_train_diagnostics["gate_schedule_strength"] = gate_strength
            self.last_train_diagnostics["mask_schedule_strength"] = self._mask_strength()
            self.last_train_diagnostics[
                "effective_mask_threshold"
            ] = self.effective_mask_threshold
            self.last_train_diagnostics[
                "mask_flip_rate"
            ] = self.last_mask_flip_rate
            self.last_train_diagnostics[
                "benefit_cv"
            ] = self.last_benefit_cv

        self.train_time_cost['num_rounds'] += 1
        self.train_time_cost['total_cost'] += time.time() - start_time

    def _update_upload_statistics(self):
        previous_mask = self.active_mask.detach().clone()
        if self.ablation == "no_benefit_normalization":
            self.normalized_benefit = self.benefit_ema.clone()
        else:
            avg_benefit = torch.mean(self.benefit_ema)
            self.normalized_benefit = self.benefit_ema / (
                avg_benefit + self.eps
            )
        self.effective_mask_threshold = (
            self.mask_threshold * self._mask_strength()
        )
        utility_mask = (
            self.normalized_benefit > self.effective_mask_threshold
        ).float()
        if torch.sum(utility_mask) < 1:
            utility_mask[torch.argmax(self.normalized_benefit)] = 1.0

        if (
            self._in_mask_warmup()
            or self.ablation in {
                "no_participation",
                "no_gate_participation",
                "stochastic_bottleneck",
            }
        ):
            self.active_mask = torch.ones_like(utility_mask)
        elif self.ablation in {"random_mask", "random_topk"}:
            budget = self._selection_budget(utility_mask)
            generator = torch.Generator()
            generator.manual_seed(self.seed + 1009 * self.id + self.local_round)
            chosen = torch.randperm(self.latent_dim, generator=generator)[:budget]
            self.active_mask = torch.zeros_like(utility_mask)
            self.active_mask[chosen.to(self.device)] = 1.0
        elif self.ablation == "magnitude_topk":
            budget = self._selection_budget(utility_mask)
            magnitude = (
                self.model.mu_layer.weight.detach().pow(2).sum(dim=1)
                + self.model.logvar_layer.weight.detach().pow(2).sum(dim=1)
                + self.model.fc.weight.detach().pow(2).sum(dim=0)
            )
            chosen = torch.topk(magnitude, k=budget, largest=True).indices
            self.active_mask = torch.zeros_like(utility_mask)
            self.active_mask[chosen] = 1.0
        else:
            self.active_mask = utility_mask

        self.last_mask_flip_rate = float(
            (self.active_mask != previous_mask).float().mean().item()
        )
        positive_mean = self.benefit_ema.mean().abs()
        self.last_benefit_cv = float(
            (
                self.benefit_ema.std(unbiased=False)
                / (positive_mean + self.eps)
            ).item()
        )

        self._collect_proto_stats()
        self.cached_active_mask = self.active_mask.detach().clone()
        self.cached_classes = torch.nonzero(
            self.proto_count > 0, as_tuple=False
        ).flatten()

    def _selection_budget(self, utility_mask):
        if self.budget_manifest is None:
            return max(1, int(utility_mask.sum().item()))
        round_index = max(0, self.current_global_round - 1)
        if round_index >= self.budget_manifest.shape[0]:
            raise ValueError(
                "Budget manifest has fewer rounds than the current run."
            )
        return max(
            1,
            int(self.budget_manifest[round_index, self.id].sum()),
        )

    def _collect_proto_stats(self):
        trainloader = self.load_train_data(
            drop_last=False,
            shuffle=False,
        )
        self.model.eval()
        sum_mu = torch.zeros(self.num_classes, self.latent_dim, device=self.device)
        class_count = torch.zeros(self.num_classes, device=self.device)

        with torch.no_grad():
            for x, y in trainloader:
                if type(x) == type([]):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device)
                mu, _ = self.model.encode(x)
                for cls in torch.unique(y):
                    cls_id = int(cls.item())
                    idx = y == cls_id
                    class_count[cls_id] += idx.sum()
                    sum_mu[cls_id] += mu[idx].sum(dim=0)

        count = class_count.view(-1, 1)
        mean = sum_mu / (count + self.eps)
        support = count * self.active_mask.view(1, -1)

        self.proto_sum = (sum_mu * self.active_mask.view(1, -1)).detach()
        self.proto_count = class_count.detach()
        # Retain aliases used by diagnostics and old checkpoints.
        self.proto_mean = mean.detach()
        self.proto_support = support.detach()
        self.label_hist = class_count.detach()

    def build_upload_payload(self):
        """Materialize exactly the sparse semantic uplink in Eq. (uplink)."""
        active_indices = torch.nonzero(
            self.active_mask > 0, as_tuple=False
        ).flatten()
        class_indices = torch.nonzero(
            self.proto_count > 0, as_tuple=False
        ).flatten()
        rows = class_indices.view(-1, 1)
        cols = active_indices.view(1, -1)
        return {
            "active_indices": active_indices.detach().clone(),
            "classifier_columns": self.model.fc.weight.detach().index_select(
                1, active_indices
            ).clone(),
            "classifier_bias": self.model.fc.bias.detach().clone(),
            "class_indices": class_indices.detach().clone(),
            "prototype_sums": self.proto_sum.detach()[rows, cols].clone(),
            "prototype_counts": self.proto_count.detach().index_select(
                0, class_indices
            ).clone(),
        }

    def test_metrics(self):
        testloaderfull = self.load_test_data()
        self.model.eval()

        test_acc = 0
        test_num = 0
        gate = self._gate().detach()

        with torch.no_grad():
            for x, y in testloaderfull:
                if type(x) == type([]):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device)
                output, _, _ = self.model.forward_vib(x, gate=gate, sample=False)
                test_acc += (torch.sum(torch.argmax(output, dim=1) == y)).item()
                test_num += y.shape[0]

        return test_acc, test_num, 0

    def paper_forward(self, x):
        gate = self._gate().detach()
        logits, _, _ = self.model.forward_vib(
            x, gate=gate, sample=False
        )
        return logits

    def validation_metrics(self):
        validation_loader = self.load_validation_data()
        self.model.eval()
        correct = 0
        count = 0
        gate = self._gate().detach()
        with torch.no_grad():
            for x, y in validation_loader:
                if isinstance(x, list):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device)
                logits, _, _ = self.model.forward_vib(
                    x, gate=gate, sample=False
                )
                correct += torch.sum(
                    torch.argmax(logits, dim=1) == y
                ).item()
                count += y.shape[0]
        return correct, count

    def utility_proxy_audit(self, max_batches=0):
        """Compare local utility scores with exact gate-deletion losses.

        This diagnostic is intentionally opt-in because one audit performs
        ``1 + latent_dim`` deterministic validation forwards per batch.  It
        never updates model, optimizer, gate, or EMA state.
        """
        validation_loader = self.load_validation_data()
        was_training = self.model.training
        self.model.eval()
        gate = self._gate().detach()
        gradient_sum = torch.zeros_like(gate)
        deletion_loss_sum = torch.zeros_like(gate)
        base_loss_sum = 0.0
        sample_count = 0
        forward_passes = 0

        for batch_index, (x, y) in enumerate(validation_loader):
            if max_batches and batch_index >= max_batches:
                break
            if isinstance(x, list):
                x[0] = x[0].to(self.device)
            else:
                x = x.to(self.device)
            y = y.to(self.device)
            batch_size = int(y.shape[0])

            audit_gate = gate.clone().requires_grad_(True)
            logits, _, _ = self.model.forward_vib(
                x, gate=audit_gate, sample=False
            )
            base_loss = self.loss(logits, y)
            gate_gradient = torch.autograd.grad(base_loss, audit_gate)[0]
            gradient_sum += gate_gradient.detach() * batch_size
            base_loss_sum += float(base_loss.detach().item()) * batch_size
            sample_count += batch_size
            forward_passes += 1

            with torch.no_grad():
                for dim_index in range(self.latent_dim):
                    deleted_gate = gate.clone()
                    deleted_gate[dim_index] = 0.0
                    deleted_logits, _, _ = self.model.forward_vib(
                        x, gate=deleted_gate, sample=False
                    )
                    deletion_loss_sum[dim_index] += (
                        self.loss(deleted_logits, y).detach() * batch_size
                    )
                    forward_passes += 1

        if was_training:
            self.model.train()
        if sample_count == 0:
            raise RuntimeError(
                f"Client {self.id} has no validation samples for utility audit."
            )

        mean_gradient = gradient_sum / float(sample_count)
        signed_first_order = -gate * mean_gradient
        exact_deletion = (
            deletion_loss_sum / float(sample_count)
            - base_loss_sum / float(sample_count)
        )
        signed_ema = self.signed_benefit_ema.detach().clone()
        if self.benefit_estimator not in {"signed_ema", "epoch_signed"}:
            signed_ema = signed_first_order
        return {
            "exact_deletion": exact_deletion.cpu().numpy(),
            "signed_first_order_ema": signed_ema.cpu().numpy(),
            "absolute_first_order": signed_first_order.abs().cpu().numpy(),
            "gate_magnitude": gate.abs().cpu().numpy(),
            "budget": int(max(1, self.active_mask.sum().item())),
            "sample_count": sample_count,
            "forward_passes": forward_passes,
        }

    def calibration_stats(self, num_bins):
        """Return sufficient statistics for dataset-level ECE computation."""
        testloader = self.load_test_data()
        self.model.eval()
        bin_count = torch.zeros(num_bins, dtype=torch.float64)
        bin_confidence = torch.zeros(num_bins, dtype=torch.float64)
        bin_correct = torch.zeros(num_bins, dtype=torch.float64)
        gate = self._gate().detach()

        with torch.no_grad():
            for x, y in testloader:
                if type(x) == type([]):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device)
                logits, _, _ = self.model.forward_vib(x, gate=gate, sample=False)
                confidence, prediction = torch.softmax(logits, dim=1).max(dim=1)
                correct = prediction.eq(y).to(torch.float64)
                indices = torch.clamp((confidence * num_bins).long(), max=num_bins - 1)
                for bin_idx in range(num_bins):
                    in_bin = indices == bin_idx
                    if in_bin.any():
                        bin_count[bin_idx] += in_bin.sum().cpu()
                        bin_confidence[bin_idx] += confidence[in_bin].sum().cpu()
                        bin_correct[bin_idx] += correct[in_bin].sum().cpu()

        return bin_count.numpy(), bin_confidence.numpy(), bin_correct.numpy()

    def semantic_metrics(self, global_prototypes):
        """Prototype alignment and within-client class dispersion."""
        loader = self.load_test_data()
        self.model.eval()
        features = []
        labels = []
        alignment_sum = 0.0
        alignment_count = 0
        with torch.no_grad():
            for x, y in loader:
                if isinstance(x, list):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device)
                mu, _ = self.model.encode(x)
                targets = global_prototypes[y]
                alignment_sum += float(
                    (mu - targets).pow(2).sum(dim=1).sum().item()
                )
                alignment_count += int(y.numel())
                features.append(mu)
                labels.append(y)

        features = torch.cat(features, dim=0)
        labels = torch.cat(labels, dim=0)
        dispersion_sum = 0.0
        dispersion_count = 0
        for label in labels.unique():
            selected = features[labels == label]
            center = selected.mean(dim=0, keepdim=True)
            dispersion_sum += float(
                torch.linalg.vector_norm(
                    selected - center, dim=1
                ).sum().item()
            )
            dispersion_count += int(selected.shape[0])
        return {
            "alignment_error": alignment_sum / max(alignment_count, 1),
            "within_class_dispersion": (
                dispersion_sum / max(dispersion_count, 1)
            ),
        }

    def initialize_gate(self, gate):
        gate = gate.detach().to(self.device).clamp(1e-4, 1.0 - 1e-4)
        with torch.no_grad():
            self.gate_logit.copy_(torch.logit(gate))

    def initialize_gate_for_new_client(self, strategy, seed):
        if strategy == "global":
            raise ValueError(
                "The global gate must be supplied through initialize_gate()."
            )
        if strategy == "ones":
            self.initialize_gate(torch.ones(self.latent_dim, device=self.device))
            return
        if strategy == "random":
            generator = torch.Generator(device="cpu")
            generator.manual_seed(int(seed) + 7919 * self.id)
            gate = torch.rand(self.latent_dim, generator=generator)
            self.initialize_gate(gate)
            return
        raise ValueError(f"Unsupported new-client gate strategy: {strategy}")

    def export_personal_state(self):
        return {
            "model": copy.deepcopy(self.model.state_dict()),
            "prototype_cache": self.global_prototypes.detach().clone(),
            "gate_logit": self.gate_logit.detach().clone(),
            "benefit_ema": self.benefit_ema.detach().clone(),
            "signed_benefit_ema": self.signed_benefit_ema.detach().clone(),
            "active_mask": self.active_mask.detach().clone(),
            "normalized_benefit": self.normalized_benefit.detach().clone(),
            "proto_mean": self.proto_mean.detach().clone(),
            "proto_support": self.proto_support.detach().clone(),
            "proto_sum": self.proto_sum.detach().clone(),
            "proto_count": self.proto_count.detach().clone(),
            "cached_active_mask": self.cached_active_mask.detach().clone(),
            "cached_classes": self.cached_classes.detach().clone(),
            "label_hist": self.label_hist.detach().clone(),
            "local_round": int(self.local_round),
        }

    def load_personal_state(self, state):
        self.model.load_state_dict(state["model"])
        self.global_prototypes = state["prototype_cache"].detach().clone().to(
            self.device
        )
        with torch.no_grad():
            self.gate_logit.copy_(state["gate_logit"].to(self.device))
        for name in (
            "benefit_ema",
            "active_mask",
            "normalized_benefit",
            "proto_mean",
            "proto_support",
            "proto_sum",
            "proto_count",
            "cached_active_mask",
            "cached_classes",
            "label_hist",
        ):
            setattr(self, name, state[name].detach().clone().to(self.device))
        if "signed_benefit_ema" in state:
            self.signed_benefit_ema = (
                state["signed_benefit_ema"].detach().clone().to(self.device)
            )
        self.local_round = int(state["local_round"])

    def adapt_gate_only(self, epochs):
        """Adapt only the d-dimensional local gate for a held-out client."""
        if epochs <= 0 or self.ablation == "no_soft_gate":
            return
        optimizer = torch.optim.Adam(
            [self.gate_logit],
            lr=self.gate_learning_rate,
        )
        self.model.eval()
        for _ in range(epochs):
            for x, y in self.load_train_data(drop_last=False, shuffle=True):
                if type(x) == type([]):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device)
                gate = torch.sigmoid(self.gate_logit)
                logits, _, _ = self.model.forward_vib(x, gate=gate, sample=False)
                loss = self.loss(logits, y)
                loss = loss + self.gate_lambda * torch.mean(gate)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

    def train_metrics(self):
        trainloader = self.load_train_data(
            drop_last=False,
            shuffle=False,
        )
        self.model.eval()

        train_num = 0
        losses = 0
        gate = self._gate().detach()

        with torch.no_grad():
            for x, y in trainloader:
                if type(x) == type([]):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device)
                output, _, _ = self.model.forward_vib(x, gate=gate, sample=False)
                loss = self.loss(output, y)
                train_num += y.shape[0]
                losses += loss.item() * y.shape[0]

        return losses, train_num

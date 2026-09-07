"""WISDM capacity control: widen the local hidden layer, keep the 64-D interface."""
import math

import torch
from torch import nn
from flcore.trainmodel.models import PaperBottleneck1DCNN, FedAdaMaskVIB1DCNN


def trainable_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def capacity_matched_sensor(args):
    # Reference construction must not advance the actual training RNG.
    with torch.random.fork_rng(devices=[]):
        reference = FedAdaMaskVIB1DCNN(args.sensor_channels, args.num_classes,
                                      args.vib_latent_dim, args.vib_logvar_init)
        # Each FedTSI client also optimizes one gate logit per latent coordinate.
        target = trainable_count(reference) + args.vib_latent_dim
    model = PaperBottleneck1DCNN(args.sensor_channels, args.num_classes, args.vib_latent_dim)
    original = trainable_count(model)
    parameters_per_hidden_unit = 128 + 1 + args.vib_latent_dim
    ideal = 512 + (target - original) / parameters_per_hidden_unit
    width = min({max(1, math.floor(ideal)), max(1, math.ceil(ideal))},
                key=lambda n: (abs(original + (n - 512) * parameters_per_hidden_unit - target), n))
    model.fc1 = nn.Sequential(nn.Linear(128, width), nn.ReLU(inplace=True))
    model.bottleneck = nn.Linear(width, args.vib_latent_dim)
    actual = trainable_count(model)
    difference = abs(actual - target) / target
    if difference > 0.01:
        raise ValueError(f"Capacity match exceeds 1%: target={target}, actual={actual}")
    model.capacity_report = {"target_parameters_including_gate": target,
                             "reference_model_parameters": target - args.vib_latent_dim,
                             "matched_parameters": actual, "hidden_width": width,
                             "relative_difference": difference, "interface_dimension": args.vib_latent_dim}
    return model.to(args.device)

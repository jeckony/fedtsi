"""Model selection for the image and sensor experiments in the paper."""
from flcore.trainmodel import models


def build_model(args, name=None):
    name = name or args.model
    if name == "PaperCapacityMatched1DCNN":
        if args.algorithm != "FedGH" or "wisdm" not in args.dataset.lower():
            raise ValueError("The capacity control is defined for FedGH on WISDM.")
        from fedtsi.capacity import capacity_matched_sensor
        return capacity_matched_sensor(args)
    aliases = {
        "PaperCNN": "PaperBottleneckCNN", "Paper1DCNN": "PaperBottleneck1DCNN",
        "PaperResNet18": "PaperBottleneckResNet18", "PaperLightCNN": "PaperBottleneckLightCNN",
        "AdaMaskVIBCNN": "FedAdaMaskVIBCNN", "AdaMaskVIB1DCNN": "FedAdaMaskVIB1DCNN",
        "AdaMaskVIBResNet18": "FedAdaMaskVIBResNet18", "AdaMaskVIBLightCNN": "FedAdaMaskVIBLightCNN",
    }
    name = aliases.get(name, name)
    supported = set(aliases.values())
    if name not in supported:
        raise ValueError(f"Unsupported paper model {name!r}; choose from {sorted(supported)}")
    sensor = "1DCNN" in name
    dataset = args.dataset.lower()
    if sensor and "wisdm" not in dataset:
        raise ValueError("The sensor model requires a WISDM dataset.")
    if not sensor and not any(token in dataset for token in ("cifar", "mnist", "tinyimagenet", "tiny-imagenet")):
        raise ValueError("The image model requires a CIFAR, MNIST or Tiny-ImageNet dataset.")
    channels = args.sensor_channels if sensor else (1 if "mnist" in dataset else 3)
    kwargs = dict(in_features=channels, num_classes=args.num_classes, latent_dim=args.vib_latent_dim)
    if name in {"PaperBottleneckCNN", "FedAdaMaskVIBCNN"}:
        kwargs["dim"] = 1024 if "mnist" in dataset else (1600 if "cifar" in dataset else 10816)
    if name.startswith("FedAdaMaskVIB"):
        kwargs["logvar_init"] = args.vib_logvar_init
    return getattr(models, name)(**kwargs).to(args.device)

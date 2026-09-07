"""CNN, light CNN, ResNet-18 and sensor models used by the FedTSI paper.

Legacy import paths and all retained class/function bodies are preserved.
Unrelated NLP, domain adaptation and other historical models were archived.
"""
import torch
import copy
import torch.nn.functional as F
from torch import nn
from torchvision.models import resnet18 as torchvision_resnet18

class BaseHeadSplit(nn.Module):
    def __init__(self, base, head):
        super(BaseHeadSplit, self).__init__()

        self.base = base
        self.head = head
        
    def forward(self, x):
        out = self.base(x)
        out = self.head(out)

        return out


class PaperBottleneckCNN(nn.Module):
    """Paper-controlled CNN with a deterministic latent interface."""

    def __init__(
        self,
        in_features=3,
        num_classes=10,
        dim=1600,
        latent_dim=64,
    ):
        super().__init__()
        self.flattened_dim = dim
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_features, 32, kernel_size=5),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=5),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )
        self.fc1 = nn.Sequential(
            nn.Linear(dim, 512),
            nn.ReLU(inplace=True),
        )
        self.bottleneck = nn.Linear(512, latent_dim)
        self.fc = nn.Linear(latent_dim, num_classes)

    def forward(self, x):
        out = self.conv1(x)
        out = self.conv2(out)
        out = torch.flatten(out, 1)
        if out.shape[1] != self.flattened_dim:
            raise ValueError(
                f"PaperBottleneckCNN expected {self.flattened_dim} flattened "
                f"features, but received {out.shape[1]}."
            )
        out = self.fc1(out)
        out = self.bottleneck(out)
        return self.fc(out)


class PaperBottleneckResNet18(nn.Module):
    """CIFAR-style ResNet-18 followed by a deterministic bottleneck."""

    def __init__(self, in_features=3, num_classes=10, latent_dim=64):
        super().__init__()
        backbone = torchvision_resnet18(weights=None)
        backbone.conv1 = nn.Conv2d(
            in_features, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        backbone.maxpool = nn.Identity()
        feature_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.bottleneck = nn.Linear(feature_dim, latent_dim)
        self.fc = nn.Linear(latent_dim, num_classes)

    def forward(self, x):
        return self.fc(self.bottleneck(self.backbone(x)))


class PaperBottleneck1DCNN(nn.Module):
    """WISDM six-axis 1-D CNN used by deterministic baselines."""

    def __init__(self, in_features=6, num_classes=18, latent_dim=64):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(in_features, 64, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc1 = nn.Sequential(
            nn.Linear(128, 512),
            nn.ReLU(inplace=True),
        )
        self.bottleneck = nn.Linear(512, latent_dim)
        self.fc = nn.Linear(latent_dim, num_classes)

    def forward(self, x):
        out = self.conv2(self.conv1(x))
        out = self.fc1(torch.flatten(out, 1))
        return self.fc(self.bottleneck(out))


class FedAdaMaskVIBCNN(nn.Module):
    def __init__(
        self,
        in_features=1,
        num_classes=10,
        dim=1024,
        latent_dim=64,
        logvar_init=-4.0,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.flattened_dim = dim
        self.conv1 = nn.Sequential(
            nn.Conv2d(
                in_features,
                32,
                kernel_size=5,
                padding=0,
                stride=1,
                bias=True),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2))
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(
                32,
                64,
                kernel_size=5,
                padding=0,
                stride=1,
                bias=True),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2))
        )
        self.fc1 = nn.Sequential(
            nn.Linear(dim, 512),
            nn.ReLU(inplace=True)
        )
        self.mu_layer = nn.Linear(512, latent_dim)
        self.logvar_layer = nn.Linear(512, latent_dim)
        self.fc = nn.Linear(latent_dim, num_classes)
        nn.init.zeros_(self.logvar_layer.weight)
        nn.init.constant_(self.logvar_layer.bias, float(logvar_init))

    def encode(self, x):
        out = self.conv1(x)
        out = self.conv2(out)
        out = torch.flatten(out, 1)
        if out.shape[1] != self.flattened_dim:
            raise ValueError(
                f"FedAdaMaskVIBCNN expected {self.flattened_dim} flattened "
                f"features, but received {out.shape[1]}. Check the dataset "
                "image size/model selection in main.py."
            )
        out = self.fc1(out)
        mu = self.mu_layer(out)
        logvar = self.logvar_layer(out).clamp(min=-10.0, max=10.0)
        return mu, logvar

    def reparameterize(self, mu, logvar, sample=True, noise_scale=1.0):
        if self.training and sample and noise_scale > 0.0:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + float(noise_scale) * eps * std
        return mu

    def forward_vib(self, x, gate=None, sample=True, noise_scale=1.0):
        mu, logvar = self.encode(x)
        z = self.reparameterize(
            mu,
            logvar,
            sample=sample,
            noise_scale=noise_scale,
        )
        if gate is not None:
            if gate.numel() != self.latent_dim:
                raise ValueError(
                    f"Expected a {self.latent_dim}-D gate, got {gate.numel()} values."
                )
            z = z * gate.view(1, -1)
        logits = self.fc(z)
        return logits, mu, logvar

    def forward(self, x):
        logits, _, _ = self.forward_vib(x, sample=False)
        return logits


class PaperBottleneckLightCNN(nn.Module):
    """Lower-capacity CIFAR backbone with the same 64-D semantic interface."""

    def __init__(self, in_features=3, num_classes=10, latent_dim=64):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_features, 16, kernel_size=5),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=5),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )
        self.fc1 = nn.Sequential(nn.Linear(800, 256), nn.ReLU(inplace=True))
        self.bottleneck = nn.Linear(256, latent_dim)
        self.fc = nn.Linear(latent_dim, num_classes)

    def forward(self, x):
        out = self.conv2(self.conv1(x))
        out = self.fc1(torch.flatten(out, 1))
        return self.fc(self.bottleneck(out))


class FedAdaMaskVIBLightCNN(nn.Module):
    """Lower-capacity CIFAR backbone for controlled client heterogeneity."""

    def __init__(
        self,
        in_features=3,
        num_classes=10,
        latent_dim=64,
        logvar_init=-4.0,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_features, 16, kernel_size=5),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=5),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )
        self.fc1 = nn.Sequential(nn.Linear(800, 256), nn.ReLU(inplace=True))
        self.mu_layer = nn.Linear(256, latent_dim)
        self.logvar_layer = nn.Linear(256, latent_dim)
        self.fc = nn.Linear(latent_dim, num_classes)
        nn.init.zeros_(self.logvar_layer.weight)
        nn.init.constant_(self.logvar_layer.bias, float(logvar_init))

    def encode(self, x):
        out = self.conv2(self.conv1(x))
        out = self.fc1(torch.flatten(out, 1))
        return self.mu_layer(out), self.logvar_layer(out).clamp(-10.0, 10.0)

    def reparameterize(self, mu, logvar, sample=True, noise_scale=1.0):
        if self.training and sample and noise_scale > 0.0:
            return mu + float(noise_scale) * torch.randn_like(mu) * torch.exp(
                0.5 * logvar
            )
        return mu

    def forward_vib(self, x, gate=None, sample=True, noise_scale=1.0):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar, sample, noise_scale)
        if gate is not None:
            z = z * gate.view(1, -1)
        return self.fc(z), mu, logvar

    def forward(self, x):
        return self.forward_vib(x, sample=False)[0]


class FedAdaMaskVIB1DCNN(nn.Module):
    """WISDM six-axis 1-D CNN with the FedAdaMaskVIB latent interface."""

    def __init__(
        self,
        in_features=6,
        num_classes=18,
        latent_dim=64,
        logvar_init=-4.0,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.conv1 = nn.Sequential(
            nn.Conv1d(in_features, 64, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc1 = nn.Sequential(
            nn.Linear(128, 512),
            nn.ReLU(inplace=True),
        )
        self.mu_layer = nn.Linear(512, latent_dim)
        self.logvar_layer = nn.Linear(512, latent_dim)
        self.fc = nn.Linear(latent_dim, num_classes)
        nn.init.zeros_(self.logvar_layer.weight)
        nn.init.constant_(self.logvar_layer.bias, float(logvar_init))

    def encode(self, x):
        features = self.conv2(self.conv1(x))
        features = self.fc1(torch.flatten(features, 1))
        mu = self.mu_layer(features)
        logvar = self.logvar_layer(features).clamp(min=-10.0, max=10.0)
        return mu, logvar

    def reparameterize(self, mu, logvar, sample=True, noise_scale=1.0):
        if self.training and sample and noise_scale > 0.0:
            std = torch.exp(0.5 * logvar)
            return mu + float(noise_scale) * torch.randn_like(std) * std
        return mu

    def forward_vib(self, x, gate=None, sample=True, noise_scale=1.0):
        mu, logvar = self.encode(x)
        z = self.reparameterize(
            mu, logvar, sample=sample, noise_scale=noise_scale
        )
        if gate is not None:
            z = z * gate.view(1, -1)
        return self.fc(z), mu, logvar

    def forward(self, x):
        logits, _, _ = self.forward_vib(x, sample=False)
        return logits


class FedAdaMaskVIBResNet18(nn.Module):
    """CIFAR-style ResNet-18 backbone with the AdaMaskVIB latent interface."""

    def __init__(
        self,
        in_features=3,
        num_classes=10,
        latent_dim=64,
        logvar_init=-4.0,
    ):
        super().__init__()
        backbone = torchvision_resnet18(weights=None)
        backbone.conv1 = nn.Conv2d(
            in_features,
            64,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        backbone.maxpool = nn.Identity()
        feature_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()

        self.backbone = backbone
        self.latent_dim = latent_dim
        self.mu_layer = nn.Linear(feature_dim, latent_dim)
        self.logvar_layer = nn.Linear(feature_dim, latent_dim)
        self.fc = nn.Linear(latent_dim, num_classes)
        nn.init.zeros_(self.logvar_layer.weight)
        nn.init.constant_(self.logvar_layer.bias, float(logvar_init))

    def encode(self, x):
        features = self.backbone(x)
        mu = self.mu_layer(features)
        logvar = self.logvar_layer(features).clamp(min=-10.0, max=10.0)
        return mu, logvar

    def reparameterize(self, mu, logvar, sample=True, noise_scale=1.0):
        if self.training and sample and noise_scale > 0.0:
            std = torch.exp(0.5 * logvar)
            return mu + float(noise_scale) * torch.randn_like(std) * std
        return mu

    def forward_vib(self, x, gate=None, sample=True, noise_scale=1.0):
        mu, logvar = self.encode(x)
        z = self.reparameterize(
            mu,
            logvar,
            sample=sample,
            noise_scale=noise_scale,
        )
        if gate is not None:
            if gate.numel() != self.latent_dim:
                raise ValueError(
                    f"Expected a {self.latent_dim}-D gate, got "
                    f"{gate.numel()} values."
                )
            z = z * gate.view(1, -1)
        logits = self.fc(z)
        return logits, mu, logvar

    def forward(self, x):
        logits, _, _ = self.forward_vib(x, sample=False)
        return logits


def build_paper_client_model(
    architecture,
    num_classes,
    latent_dim=64,
    logvar_init=-4.0,
    probabilistic=False,
    split_head=False,
):
    """Build one CIFAR client from a fixed architecture manifest."""
    architecture = str(architecture).strip().lower().replace("_", "-")
    if probabilistic:
        builders = {
            "cnn": lambda: FedAdaMaskVIBCNN(
                in_features=3,
                num_classes=num_classes,
                dim=1600,
                latent_dim=latent_dim,
                logvar_init=logvar_init,
            ),
            "light-cnn": lambda: FedAdaMaskVIBLightCNN(
                in_features=3,
                num_classes=num_classes,
                latent_dim=latent_dim,
                logvar_init=logvar_init,
            ),
            "resnet": lambda: FedAdaMaskVIBResNet18(
                in_features=3,
                num_classes=num_classes,
                latent_dim=latent_dim,
                logvar_init=logvar_init,
            ),
            "resnet18": lambda: FedAdaMaskVIBResNet18(
                in_features=3,
                num_classes=num_classes,
                latent_dim=latent_dim,
                logvar_init=logvar_init,
            ),
        }
    else:
        builders = {
            "cnn": lambda: PaperBottleneckCNN(
                in_features=3,
                num_classes=num_classes,
                dim=1600,
                latent_dim=latent_dim,
            ),
            "light-cnn": lambda: PaperBottleneckLightCNN(
                in_features=3,
                num_classes=num_classes,
                latent_dim=latent_dim,
            ),
            "resnet": lambda: PaperBottleneckResNet18(
                in_features=3,
                num_classes=num_classes,
                latent_dim=latent_dim,
            ),
            "resnet18": lambda: PaperBottleneckResNet18(
                in_features=3,
                num_classes=num_classes,
                latent_dim=latent_dim,
            ),
        }
    if architecture not in builders:
        raise ValueError(
            f"Unsupported paper architecture {architecture!r}; use CNN, "
            "Light-CNN, or ResNet."
        )
    model = builders[architecture]()
    if split_head:
        head = copy.deepcopy(model.fc)
        model.fc = nn.Identity()
        model = BaseHeadSplit(model, head)
    return model

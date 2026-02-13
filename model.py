import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import EfficientNet_B0_Weights


class DeepFakeDetector(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()

        # ---- RGB Backbone ----
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        self.rgb_backbone = models.efficientnet_b0(weights=weights)

        in_features = self.rgb_backbone.classifier[1].in_features
        self.rgb_backbone.classifier = nn.Identity()

        # ---- FFT Branch ----
        self.fft_branch = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten()
        )

        # ---- Fusion Head ----
        self.classifier = nn.Sequential(
            nn.Linear(in_features + 64, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),

            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),

            nn.Linear(512, 1)  # logits
        )

        # Temperature for probability calibration
        self.temperature = nn.Parameter(torch.tensor(1.5))

    def forward(self, x_rgb, x_fft=None):
        rgb_feat = self.rgb_backbone(x_rgb)

        if x_fft is None:
            fft_feat = torch.zeros(
                (x_rgb.size(0), 64),
                device=x_rgb.device,
                dtype=x_rgb.dtype
            )
        else:
            fft_feat = self.fft_branch(x_fft)

        features = torch.cat([rgb_feat, fft_feat], dim=1)
        logits = self.classifier(features)
        return logits

    def predict_proba(self, logits):
        return torch.sigmoid(logits / self.temperature)
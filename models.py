"""两个经典的 EEG 解码网络，纯 PyTorch 实现。

参考：
  EEGNet          Lawhern et al., 2018, J. Neural Eng.
  ShallowConvNet  Schirrmeister et al., 2017, Human Brain Mapping

输入统一为 (batch, 1, channels, time)。参数量都很小（EEGNet 约 2.5 K），
因为 EEG 数据本身就只有几百个 trial —— 模型大了只会过拟合。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class EEGNet(nn.Module):
    """用「时间卷积 → 空间滤波 → 可分离卷积」替代手工设计的 CSP。

    第一层学的是频率滤波器，第二层（groups=F1）对每个滤波器学一个空间权重，
    相当于让网络自己学出一组 CSP。
    """

    def __init__(self, n_channels: int, n_times: int, n_classes: int = 4,
                 F1: int = 8, D: int = 2, F2: int = 16, kern_length: int = 64,
                 dropout: float = 0.25):
        super().__init__()

        self.temporal = nn.Sequential(
            nn.Conv2d(1, F1, (1, kern_length), padding="same", bias=False),
            nn.BatchNorm2d(F1),
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
        )
        self.separable = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding="same", groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, (1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout),
        )
        # 用一次前向推断展平后的维度，避免手算卷积输出尺寸
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_times)
            flat = self._features(dummy).shape[1]
        self.classifier = nn.Linear(flat, n_classes)

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.temporal(x)
        x = self.spatial(x)
        x = self.separable(x)
        return x.flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self._features(x))


class ShallowConvNet(nn.Module):
    """更贴近传统 FBCSP：时域卷积 → 空间卷积 → 平方 → 平均 → 对数。

    「平方 + 平均」相当于算功率谱，「取对数」把乘性差异变成加性，这是 EEG 的经典操作。
    """

    def __init__(self, n_channels: int, n_times: int, n_classes: int = 4,
                 n_filters: int = 40, dropout: float = 0.5):
        super().__init__()
        self.conv_time = nn.Conv2d(1, n_filters, (1, 25), bias=False)
        self.conv_spat = nn.Conv2d(n_filters, n_filters, (n_channels, 1), bias=False)
        self.bn = nn.BatchNorm2d(n_filters)
        self.pool = nn.AvgPool2d((1, 75), stride=(1, 15))
        self.drop = nn.Dropout(dropout)

        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_times)
            flat = self._features(dummy).shape[1]
        self.classifier = nn.Linear(flat, n_classes)

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_time(x)
        x = self.conv_spat(x)
        x = self.bn(x)
        x = x * x                      # 平方 = 瞬时功率
        x = self.pool(x)
        x = torch.log(torch.clamp(x, min=1e-6))
        return self.drop(x).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self._features(x))


def build(name: str, n_channels: int, n_times: int, n_classes: int, cfg: dict) -> nn.Module:
    if name == "eegnet":
        return EEGNet(n_channels, n_times, n_classes,
                      F1=cfg.get("F1", 8), D=cfg.get("D", 2), F2=cfg.get("F2", 16),
                      kern_length=cfg.get("kern_length", 64), dropout=cfg.get("dropout", 0.25))
    if name == "shallow":
        return ShallowConvNet(n_channels, n_times, n_classes,
                              n_filters=cfg.get("n_filters", 40),
                              dropout=cfg.get("dropout", 0.5))
    raise ValueError(f"unknown model: {name}")

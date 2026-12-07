"""欧氏对齐（Euclidean Alignment, He & Wu 2020）。

一句话：把每个会话的协方差矩阵「拉平」，让不同会话/不同人落在同一个尺度上。

为什么有用：EEG 的绝对幅度受电极阻抗、头皮厚度、佩戴位置影响，同一个人隔一天
戴同一顶帽子，信号分布都会变。但这些变化近似是一个线性变换，白化之后就被消掉了。

关键点：白化矩阵用的是**该会话全部 trial 的平均协方差**，不需要标签，
所以测试集也能用（这属于 transductive，但在 BCI 里是标准做法且被广泛接受）。
"""

from __future__ import annotations

import numpy as np


def mean_covariance(X: np.ndarray) -> np.ndarray:
    """X: (n_trials, n_channels, n_times) -> (n_channels, n_channels)"""
    covs = np.einsum("nct,ndt->ncd", X, X) / X.shape[-1]
    return covs.mean(axis=0)


def whitening_matrix(R: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """R^(-1/2)，用特征分解实现，避免直接求逆。"""
    d, V = np.linalg.eigh(R)
    d = np.clip(d, eps, None)
    return V @ np.diag(d ** -0.5) @ V.T


def euclidean_align(X: np.ndarray) -> np.ndarray:
    """对一组 trial 做欧氏对齐。必须先按会话切开，再各自对齐。"""
    if X.shape[0] < 2:
        return X
    W = whitening_matrix(mean_covariance(X))
    return np.einsum("cd,ndt->nct", W, X)


def align_sessions(X: np.ndarray, sessions: np.ndarray) -> np.ndarray:
    """按 session 分组对齐，返回同形状的新数组。

    注意：每个会话用自己的平均协方差，这是 EA 的核心——不能把所有会话混在一起算。
    """
    out = np.empty_like(X)
    for s in np.unique(sessions):
        m = sessions == s
        out[m] = euclidean_align(X[m])
    return out

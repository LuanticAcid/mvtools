"""语义分割 / 分类的评估指标。

流程是「先算混淆矩阵，再从混淆矩阵里读指标」：

    cm = confusion_matrix(pred, target, num_classes)
    pixel_accuracy(cm)   # 像素准确率
    mean_iou(cm)         # mIoU —— 分割最核心的指标
    per_class_iou(cm)    # 每一类的 IoU，用来定位哪一类效果差

混淆矩阵 matrix[i, j] = 真实是 i、却被预测成 j 的像素个数：
    · 对角线 matrix[i, i] = 预测正确的像素
    · 第 i 行之和 = 真实为 i 的总像素数
    · 第 j 列之和 = 被预测成 j 的总像素数

注意：像素准确率会被背景像素稀释（全预测成背景也可能有 90%+），
所以小目标分割一定要看 mIoU。

本模块不导入 torch：输入接受 torch.Tensor 或 numpy 数组，
统一转成 numpy 后再统计，这样 `import mvtools` 不会顺带加载几百 MB 的 torch。
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["confusion_matrix", "mean_iou", "per_class_iou", "pixel_accuracy"]


def _to_numpy(x: Any) -> np.ndarray:
    """把 torch.Tensor / numpy 数组统一成 numpy 数组（脱离计算图、搬到 CPU）。"""
    if hasattr(x, "detach"):  # torch.Tensor
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def confusion_matrix(
    pred: Any, target: Any, num_classes: int, ignore_index: int | None = None
) -> np.ndarray:
    """计算混淆矩阵。

    参数:
        pred: 预测的类别 id，形状 (N, H, W) 或任意形状，会被展平
        target: 真实类别 id，形状与 pred 一致
        num_classes: 类别数
        ignore_index: 需要忽略的标签值（如 VOC 标注边缘的 255），None 表示不忽略

    返回:
        (num_classes, num_classes) 的 numpy int64 数组

    示例:
        cm = confusion_matrix(pred, target, num_classes=2, ignore_index=255)
    """
    pred = _to_numpy(pred).ravel()
    target = _to_numpy(target).ravel()

    # 过滤掉需要忽略的像素（比如标注边界 255）
    if ignore_index is not None:
        valid = target != ignore_index
        pred = pred[valid]
        target = target[valid]

    # 把 (真实, 预测) 编码成 0 ~ num_classes²-1 的一维索引：
    #   索引 = 真实类别 * num_classes + 预测类别
    idx = target * num_classes + pred

    # bincount 统计每个索引出现次数，再 reshape 成方阵
    cm = np.bincount(idx, minlength=num_classes**2)
    return cm.reshape(num_classes, num_classes)


def pixel_accuracy(cm: np.ndarray) -> float:
    """像素准确率 = 预测正确的像素 / 总像素。

    参数:
        cm: confusion_matrix 的返回值

    返回:
        float，0~1；像素数为 0 时返回 0.0
    """
    total = cm.sum()
    correct = np.diag(cm).sum()
    return float(correct / total) if total > 0 else 0.0


def mean_iou(cm: np.ndarray) -> float:
    """平均 IoU（mIoU）= 各类 IoU 的平均值。

    IoU(c) = 交集 / 并集
           = cm[c,c] / (cm 第 c 行之和 + cm 第 c 列之和 - cm[c,c])

    参数:
        cm: confusion_matrix 的返回值

    返回:
        float，0~1
    """
    intersection = np.diag(cm)  # 交集：预测对的部分
    row_sum = cm.sum(axis=1)  # 真实为该类的像素数
    col_sum = cm.sum(axis=0)  # 预测为该类的像素数
    union = row_sum + col_sum - intersection  # 并集

    # 用 maximum(union, 1) 避免 0 除（某类在这张图上完全没出现时）
    iou = intersection / np.maximum(union, 1)
    return float(iou.mean())


def per_class_iou(cm: np.ndarray) -> np.ndarray:
    """返回每一类的 IoU（便于定位哪一类分割效果差）。

    参数:
        cm: confusion_matrix 的返回值

    返回:
        float 数组，长度 = num_classes，下标即类别 id
    """
    intersection = np.diag(cm)
    union = cm.sum(axis=1) + cm.sum(axis=0) - intersection
    return (intersection / np.maximum(union, 1)).astype(float)

"""噪声生成。

造噪声是为了「有的放矢」地测滤波器：
    高斯噪声 → 均值滤波 / 高斯滤波
    椒盐噪声 → 中值滤波（对它效果最好，对比最明显）
"""

from __future__ import annotations

import numpy as np

__all__ = ["add_gaussian_noise", "add_salt_pepper_noise"]


def add_gaussian_noise(
    img: np.ndarray, mean: float = 0, sigma: float = 25
) -> np.ndarray:
    """给图像添加高斯噪声（加性噪声，每个像素叠一个服从正态分布的随机数）。

    参数:
        img: 输入图像（灰度或彩色都行）
        mean: 噪声均值，一般取 0
        sigma: 噪声标准差，越大噪声越明显（常用 10~50）

    返回:
        uint8 新数组，与输入同形状、同通道数（不修改原图）
    """
    noise = np.random.normal(mean, sigma, img.shape)  # 与图像同形状的高斯噪声

    # 先转 float32 再相加：uint8 直接加会溢出回绕
    noisy = img.astype(np.float32) + noise

    # 截断到合法范围，再转回 uint8
    return np.clip(noisy, 0, 255).astype(np.uint8)


def add_salt_pepper_noise(
    img: np.ndarray, ratio: float = 0.05, salt_ratio: float = 0.5
) -> np.ndarray:
    """给图像添加椒盐噪声（随机出现的纯白点「盐」和纯黑点「椒」）。

    参数:
        img: 输入图像
        ratio: 噪声点占总像素的比例，如 0.05 = 5%
        salt_ratio: 白点（盐）占噪声点的比例，其余为黑点（椒）

    返回:
        uint8 新数组，与输入同形状、同通道数（不修改原图）

    说明:
        采样是有放回的，同一个坐标可能被抽中多次，
        所以实际被污染的比例会略低于 ratio。
    """
    noisy = img.copy()
    h, w = img.shape[:2]
    num = int(h * w * ratio)  # 需要污染的总像素数
    if num == 0:
        return noisy

    # 随机坐标
    ys = np.random.randint(0, h, num)
    xs = np.random.randint(0, w, num)

    # 前半部分设为白点 255，后半部分设为黑点 0
    n_salt = int(num * salt_ratio)
    noisy[ys[:n_salt], xs[:n_salt]] = 255
    noisy[ys[n_salt:], xs[n_salt:]] = 0

    return noisy

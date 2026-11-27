"""图片显示。

封装 cv2.imshow 的一次性用法：显示 → 等待 → 关闭所有窗口，
并提供多图拼接显示，省去每次手写 hstack / vstack 和补边对齐。
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

__all__ = ["cv_show"]

# 支持的拼接方式
_STACK_MODES = ("none", "hstack", "vstack")


def _pad_for_stack(
    imgs: Sequence[np.ndarray],
    height: int | None = None,
    width: int | None = None,
) -> list[np.ndarray]:
    """用黑边把每张图补齐到指定的高 / 宽，供 hstack / vstack 拼接使用。

    np.hstack 要求各图高度一致、np.vstack 要求各图宽度一致，
    尺寸不一时先在这里补边，比让用户自己 resize 更不容易把图拉伸变形。
    """
    out = []
    for im in imgs:
        bottom = max(0, height - im.shape[0]) if height else 0
        right = max(0, width - im.shape[1]) if width else 0
        if bottom or right:
            value = 0 if im.ndim == 2 else (0, 0, 0)  # 灰度图 / 彩色图分别处理
            im = cv2.copyMakeBorder(
                im, 0, bottom, 0, right, cv2.BORDER_CONSTANT, value=value
            )
        out.append(im)
    return out


def cv_show(
    name: str,
    img: np.ndarray | Sequence[np.ndarray],
    stack: str = "none",
    wait: int = 0,
) -> None:
    """显示图片（可选择多图拼接后再显示）。

    参数:
        name: 窗口标题（⚠️ OpenCV 窗口标题不支持中文，请用英文）
        img: 单张图片，或图片序列 (img1, img2, ...)
        stack: 拼接方式
               "none" —— 不拼接，直接显示单张（默认）
               "hstack" —— 横向拼接（各图高度不同时自动补黑边）
               "vstack" —— 纵向拼接（各图宽度不同时自动补黑边）
        wait: 等待毫秒数。0 = 按任意键关闭；填数字则到时自动关闭（1000 = 1 秒）

    异常:
        TypeError: 单张图片却要求拼接，或图片序列却用 stack="none"
        ValueError: stack 取值非法

    """
    if stack not in _STACK_MODES:
        raise ValueError(f"stack 只能是 {_STACK_MODES}，收到: {stack!r}")

    if isinstance(img, np.ndarray):
        # 单张图片不能拼接：ndarray 也能被迭代，但会变成「每一行当一张图」，
        # 拼出来的图毫无意义，所以这里直接拦住
        if stack != "none":
            raise TypeError(f"stack={stack!r} 需要传入图片序列 (img1, img2, ...)")
        res = img
    else:
        imgs = list(img)
        if stack == "hstack":
            res = np.hstack(
                _pad_for_stack(imgs, height=max(im.shape[0] for im in imgs))
            )
        elif stack == "vstack":
            res = np.vstack(_pad_for_stack(imgs, width=max(im.shape[1] for im in imgs)))
        else:
            raise TypeError('stack="none" 只能显示单张图片，收到图片序列')

    cv2.imshow(name, res)
    cv2.waitKey(wait)
    cv2.destroyAllWindows()

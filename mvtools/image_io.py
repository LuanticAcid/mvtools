"""图片读取 / 写出 / 编码参数。

OpenCV 的 imread / imwrite 会把路径交给 C++ 层按系统 ANSI(GBK) 编码解释，
而 Python 传进去的是 UTF-8，中文路径一到 C++ 层就变乱码 → 读不到、存不了。

本模块的处理思路是**绕开「用路径打开文件」这一步**：
    读：文件 --(numpy 字节流)--> cv2.imdecode --> 图像
    写：图像 --cv2.imencode--> 字节流 --(numpy tofile)--> 文件
numpy 的 IO 走 Python 的文件对象，路径编码由 Python 负责，所以中文路径没问题。
"""

from __future__ import annotations

import os

import cv2
import numpy as np

__all__ = ["imread_unicode", "imwrite_unicode", "make_encode_params"]


def imread_unicode(path: str, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    """读取图片（支持中文路径）。

    参数:
        path: 图片路径
        flags: 解码方式，取值同 cv2.imread，默认 cv2.IMREAD_COLOR
               （常用还有 cv2.IMREAD_GRAYSCALE / cv2.IMREAD_UNCHANGED）

    返回:
        图像 numpy 数组：彩色是 (高, 宽, 3)，灰度是 (高, 宽)

    异常:
        FileNotFoundError: 路径不存在
        ValueError: 文件存在但无法解码（不是有效图片）
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"图片不存在: {path}")

    buf = np.fromfile(path, dtype=np.uint8)  # 文件 → 字节流
    img = cv2.imdecode(buf, flags)  # 字节流 → 图像
    if img is None:
        raise ValueError(f"图片解码失败（可能不是有效图片）: {path}")
    return img


def imwrite_unicode(
    path: str,
    img: np.ndarray,
    params: list[int] | None = None,
    ext: str | None = None,
) -> bool:
    """写出图片（支持中文路径）。

    参数:
        path: 保存路径
        img: 要保存的图像
        params: cv2.imencode 的编码参数，如 [cv2.IMWRITE_JPEG_QUALITY, 95]；
                None 表示用 OpenCV 的默认参数
        ext: 保存格式，如 ".png"；None 表示从 path 的扩展名推断

    返回:
        True。失败不会返回 False，而是直接抛异常，
        避免调用方忘了检查返回值而以为存成功了。

    异常:
        ValueError: path 没有扩展名，或编码失败（扩展名与图像不匹配等）

    示例:
        imwrite_unicode("输出.png", img)
        imwrite_unicode("输出.jpg", img, params=[cv2.IMWRITE_JPEG_QUALITY, 90])
    """
    if ext is None:
        ext = os.path.splitext(path)[1]  # 取出扩展名，如 ".png"
        if not ext:
            raise ValueError(f"路径缺少扩展名，无法判断保存格式: {path}")

    if params is None:
        ok, buf = cv2.imencode(ext, img)  # 图像 → 字节流
    else:
        ok, buf = cv2.imencode(ext, img, params)  # 图像 → 字节流（带编码参数）
    if not ok:
        raise ValueError(f"图片编码失败: {path}")

    buf.tofile(path)  # 字节流 → 文件（numpy 写文件支持中文路径）
    return True


def make_encode_params(ext: str, quality: int = 95) -> list[int] | None:
    """根据目标格式生成 cv2.imencode 的编码参数。

    参数:
        ext: 目标扩展名，带不带点、大小写都可以（"jpg" / ".JPG" / "png" ...）
        quality: 0~100，不同格式含义不同：
                 JPEG / WebP → 有损压缩质量，越大画质越好、文件越大
                 PNG → 无损格式，这里换算成压缩级别（越大压得越狠、文件越小）

    返回:
        参数列表（list），或 None 表示该格式不需要额外参数

    示例:
        imwrite_unicode("a.jpg", img, params=make_encode_params("jpg", 90))
    """
    ext = "." + ext.lower().lstrip(".")

    if ext in (".jpg", ".jpeg"):
        return [cv2.IMWRITE_JPEG_QUALITY, int(quality)]

    if ext == ".webp":
        # WebP 的 100 表示无损
        return [cv2.IMWRITE_WEBP_QUALITY, int(quality)]

    if ext == ".png":
        # PNG 是无损格式，quality 不影响画质，这里映射成压缩级别 0~9：
        #   quality 100 → 级别 0（最快、文件最大）
        #   quality   0 → 级别 9（最慢、文件最小）
        level = round((100 - quality) / 100 * 9)
        return [cv2.IMWRITE_PNG_COMPRESSION, max(0, min(9, level))]

    # bmp / tif / tiff 等无损格式：不需要额外参数
    return None

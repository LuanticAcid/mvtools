"""数据集扫描。

从「一堆图片混在一个文件夹里」到「按用途分好类的路径列表」，
供模板匹配类任务（如信用卡数字识别）直接使用。
"""

from __future__ import annotations

import os
from collections.abc import Iterable

from .config import DEFAULT_TEMPLATE_KEYWORDS, IMAGE_EXTS

__all__ = ["is_template", "list_images", "scan_dataset"]


def list_images(folder: str, recursive: bool = False) -> list[str]:
    """列出文件夹下的所有图片路径（按文件名排序）。

    参数:
        folder: 文件夹路径
        recursive: 是否递归搜索子文件夹，默认 False

    返回:
        图片路径列表（绝对或相对，取决于传入的 folder）

    异常:
        NotADirectoryError: folder 不是有效目录
    """
    if not os.path.isdir(folder):
        raise NotADirectoryError(f"不是有效的文件夹: {folder}")

    paths = []
    if recursive:
        for root, _, files in os.walk(folder):
            for name in files:
                if os.path.splitext(name)[1].lower() in IMAGE_EXTS:
                    paths.append(os.path.join(root, name))
    else:
        for name in os.listdir(folder):
            path = os.path.join(folder, name)
            if os.path.isfile(path) and os.path.splitext(name)[1].lower() in IMAGE_EXTS:
                paths.append(path)

    return sorted(paths)


def is_template(path: str, keywords: Iterable[str] = DEFAULT_TEMPLATE_KEYWORDS) -> bool:
    """根据文件名判断是否为「模板图」。

    参数:
        path: 图片路径（只看文件名，不看内容）
        keywords: 关键字元组，文件名转小写后含任意一个即算模板图

    返回:
        bool
    """
    name = os.path.basename(path).lower()
    return any(keyword in name for keyword in keywords)


def scan_dataset(
    folder: str,
    keywords: Iterable[str] = DEFAULT_TEMPLATE_KEYWORDS,
    recursive: bool = False,
) -> tuple[list[str], list[str]]:
    """扫描文件夹并自动分类为「模板图」和「待识别图」。

    模板图   —— 文件名含 ocr / template / reference 的图片（用来建立 0-9 数字模板）
    待识别图 —— 其余图片

    参数:
        folder: 文件夹路径
        keywords: 判断模板图用的关键字
        recursive: 是否递归子文件夹

    返回:
        (templates, cards) 两个路径列表，均按文件名排序

    示例:
        templates, cards = scan_dataset("pic")
    """
    templates, cards = [], []
    for path in list_images(folder, recursive=recursive):
        (templates if is_template(path, keywords) else cards).append(path)
    return templates, cards

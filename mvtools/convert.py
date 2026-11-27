"""批量格式转换。

把整个目录的图片统一成一种格式（jpg / png / webp / bmp ...），
常用于：数据集格式统一、webp 转 jpg、压缩体积。
"""

from __future__ import annotations

import os

from .config import IMAGE_EXTS
from .image_io import imread_unicode, imwrite_unicode, make_encode_params

__all__ = ["convert_pic"]


def _list_image_names(dir_path: str) -> list[str]:
    """列出目录下的图片文件名（按名称排序，不含子目录和非图片文件）。"""
    names = []
    for name in sorted(os.listdir(dir_path)):
        if not os.path.isfile(os.path.join(dir_path, name)):
            continue
        if os.path.splitext(name)[1].lower() in IMAGE_EXTS:
            names.append(name)
    return names


def convert_pic(
    dir_path: str,
    exts: str = "jpg",
    quality: int = 95,
    keep_original: bool = False,
    rename: bool = True,
) -> tuple[int, int, int]:
    """把目录中的图片批量转换为指定格式。

    参数:
        dir_path: 要处理的目录（不递归子目录）
        exts: 目标扩展名，如 "jpg" / "jpeg" / "png" / "webp" / "bmp"，可带点
        quality: 质量 0~100（JPEG / WebP 影响画质，PNG 影响压缩率）
        keep_original: True 保留原文件；False（默认）转换成功后删除原文件
        rename: True（默认）按编号重命名成 1.jpg / 2.jpg ...；
                False 保留原文件名，只替换扩展名

    返回:
        (转换数, 跳过数, 失败数)

    说明:
        · 已经是目标格式、以及目标文件已存在的，都计入「跳过」，不会覆盖已有文件
        · 转换成功之后才删除原文件，中途失败不会丢数据

    示例:
        convert_pic(r"D:\\data", "jpg", 95)         # 全部转 JPEG
        convert_pic(r"D:\\data", "png", 100)        # 全部转 PNG（无损）
        convert_pic(r"D:\\data", "webp", 80)        # 全部转 WebP（高压缩）
        convert_pic(r"D:\\data", "jpg", 95, True)   # 转 JPEG 但保留原图
    """
    if not os.path.isdir(dir_path):
        raise NotADirectoryError(f"目录不存在: {dir_path}")

    target_ext = "." + exts.lower().lstrip(".")  # 统一成 ".jpg" 这种带点的小写形式
    params = make_encode_params(target_ext, quality)

    names = _list_image_names(dir_path)
    converted = skipped = failed = 0

    for i, name in enumerate(names, 1):
        src = os.path.join(dir_path, name)

        # 已经是目标格式：没必要再压一遍（还会白白损失画质）
        if os.path.splitext(name)[1].lower() == target_ext:
            skipped += 1
            continue

        if rename:
            dst = os.path.join(dir_path, f"{i}{target_ext}")
        else:
            dst = os.path.splitext(src)[0] + target_ext

        # 目标文件已存在就先让开，绝不覆盖（重名 + 删原文件 = 直接丢数据）
        if os.path.exists(dst):
            print(f"[跳过] {name}: 目标文件已存在 {os.path.basename(dst)}")
            skipped += 1
            continue

        try:
            img = imread_unicode(src)  # 读取（支持中文路径）
            imwrite_unicode(dst, img, params=params, ext=target_ext)
        except (OSError, ValueError) as e:
            print(f"[失败] {name}: {e}")
            failed += 1
            continue

        # 转换成功后才处理原文件（防止失败时丢数据）
        if not keep_original:
            os.remove(src)

        converted += 1
        print(f"[{i}/{len(names)}] {name} -> {os.path.basename(dst)}")

    print(f"\n完成：转换 {converted} 个，跳过 {skipped} 个，失败 {failed} 个")
    return converted, skipped, failed

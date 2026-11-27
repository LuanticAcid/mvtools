"""包级常量。

集中放在这里，其他模块统一从这里引用，
避免同一个值在多个文件里各写一份、改了一处忘了另一处。
"""

from __future__ import annotations

__all__ = ["DEFAULT_TEMPLATE_KEYWORDS", "IMAGE_EXTS"]

# 支持的图片扩展名（小写、带点）。
# 含 webp / tif：OpenCV 的 imdecode 能解码它们，实测通过。
IMAGE_EXTS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
)

# 「模板图」默认关键字：文件名（转小写后）含其中任意一个即视为模板图。
DEFAULT_TEMPLATE_KEYWORDS: tuple[str, ...] = ("ocr", "template", "reference")

"""mvtools —— 机器视觉与学习工具包（machine vision tools）。

按功能拆成若干模块，包入口再把它们聚合导出，
所以可以「只记包名」而不必关心某个函数到底在哪个文件里：

    import mvtools
    img = mvtools.imread_unicode("图片.png")
    mvtools.cv_show("win", (img, edge), "hstack")

    # 或者按需取
    from mvtools import imread_unicode, imwrite_unicode, cv_show

模块划分
--------
    config.py      包级常量（支持的图片扩展名、模板图关键字）
    image_io.py    图片读写 + 编码参数（适配中文路径）
    display.py     图片显示（含多图拼接）
    noise.py       噪声生成（高斯 / 椒盐）
    video.py       视频读写与逐帧处理
    convert.py     批量格式转换
    paths.py       路径工具（按调用方脚本目录拼绝对路径）
    dataset.py     数据集扫描（列出图片、区分模板图）
    metrics.py     分割指标（混淆矩阵 / PA / mIoU / 每类 IoU）

依赖说明
--------
只有 metrics.py 用得到 torch，而且是逐次转换、不在导入时加载，
所以 `import mvtools` 不会顺带把 torch 拉起来。
"""

from .config import DEFAULT_TEMPLATE_KEYWORDS, IMAGE_EXTS
from .convert import convert_pic
from .dataset import is_template, list_images, scan_dataset
from .display import cv_show
from .image_io import imread_unicode, imwrite_unicode, make_encode_params
from .metrics import confusion_matrix, mean_iou, per_class_iou, pixel_accuracy
from .noise import add_gaussian_noise, add_salt_pepper_noise
from .paths import get_abs_path
from .video import create_writer, open_video, process_video

__all__ = [
    "DEFAULT_TEMPLATE_KEYWORDS",
    "IMAGE_EXTS",
    "add_gaussian_noise",
    "add_salt_pepper_noise",
    "confusion_matrix",
    "convert_pic",
    "create_writer",
    "cv_show",
    "get_abs_path",
    "imread_unicode",
    "imwrite_unicode",
    "is_template",
    "list_images",
    "make_encode_params",
    "mean_iou",
    "open_video",
    "per_class_iou",
    "pixel_accuracy",
    "process_video",
    "scan_dataset",
]

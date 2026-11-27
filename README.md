# mvtools

机器视觉与学习工具包（machine vision tools）。把日常 OpenCV / 图像数据集处理里反复手写的小工具收进来，只记住包名即可：

```python
import mvtools

img = mvtools.imread_unicode("图片.png")        # 中文路径也能读
mvtools.cv_show("win", (img, edge), "hstack")   # 多图横向拼接显示
```

## 安装

从 GitHub 直接安装（无需先 clone）：

```bash
pip install "git+https://github.com/<你的用户名>/mvtools.git"
```

指定分支 / tag：

```bash
pip install "git+https://github.com/<你的用户名>/mvtools.git@v0.2.0"
```

本地开发用可编辑安装（改包内代码立刻生效，无需重装）：

```bash
git clone https://github.com/<你的用户名>/mvtools.git
cd mvtools
pip install -e .
```

> 注意：PyPI 上 `mvtools` 这个名字已被其他项目占用，所以本项目**只能**用上面的 `git+https://...` 方式安装，不要直接 `pip install mvtools`。

## 依赖

- Python >= 3.9
- `numpy`、`opencv-python`（`pip` 会自动装）
- **不依赖 torch**：`metrics` 里的函数接受 `torch.Tensor` 或 numpy 数组，内部识别到 Tensor 会先 `detach().cpu().numpy()`，因此 `import mvtools` 不会顺带把几百 MB 的 torch 拉起来

## 模块划分

| 模块 | 内容 |
| --- | --- |
| `config.py` | 包级常量（支持的图片扩展名、模板图关键字） |
| `image_io.py` | `imread_unicode` / `imwrite_unicode` / `make_encode_params`，解决 Windows 中文路径读写问题 |
| `display.py` | `cv_show`，单图显示，或图片序列按 `hstack` / `vstack` 拼接后显示 |
| `noise.py` | `add_gaussian_noise` / `add_salt_pepper_noise` |
| `video.py` | `open_video` / `create_writer` / `process_video`，逐帧处理视频 |
| `convert.py` | `convert_pic`，批量格式转换（jpg / png / webp，可保留原图） |
| `dataset.py` | `scan_dataset` / `list_images` / `is_template`，扫描数据集、区分模板图 |
| `metrics.py` | `confusion_matrix` / `pixel_accuracy` / `mean_iou` / `per_class_iou` |
| `paths.py` | `get_abs_path`，按「调用者脚本目录」拼绝对路径 |

所有公开名字都在包入口聚合导出，也可以按需导入：

```python
from mvtools import imread_unicode, imwrite_unicode, cv_show
```

## 为什么需要 `imread_unicode`

`cv2.imread` / `cv2.imwrite` 在 Windows 下遇到非 ASCII 路径会静默失败（返回 `None`）。
本包改用 `np.fromfile` + `cv2.imdecode` / `cv2.imencode` + `tofile` 绕开，因此中文、空格、特殊字符路径都能正常读写。

## 典型用法

```python
import cv2
import mvtools

# 读写（支持中文路径）
img = mvtools.imread_unicode(r"D:\数据\喜鹊.jpg")
mvtools.imwrite_unicode(r"D:\输出\结果.png", img)

# 批量转格式
mvtools.convert_pic(r"D:\数据", "jpg", quality=95)

# 扫描数据集，区分模板图与待识别图
templates, cards = mvtools.scan_dataset(r"D:\数据", keywords=("ocr", "template"))

# 分割指标（pred / target 可以是 torch.Tensor）
cm = mvtools.confusion_matrix(pred, target, num_classes=2, ignore_index=255)
print("mIoU =", mvtools.mean_iou(cm))

# 视频逐帧处理
mvtools.process_video(r"D:\数据\in.mp4", r"D:\输出\out.mp4", lambda frame: cv2.Canny(frame, 80, 160))
```

## 目录结构

```
mvtools/
├── pyproject.toml
├── README.md
└── mvtools/
    ├── __init__.py
    ├── config.py
    ├── convert.py
    ├── dataset.py
    ├── display.py
    ├── image_io.py
    ├── metrics.py
    ├── noise.py
    ├── paths.py
    └── video.py
```

## 开发

```bash
pip install -e .
python -c "import mvtools; print(mvtools.__all__)"
```

## 许可证

尚未指定。如果希望别人能合法复用，请补一个 `LICENSE` 文件（如 MIT / Apache-2.0）。

"""视频读写与逐帧处理。

视频走 FFmpeg 后端，不受中文路径影响，所以这里直接用 cv2.VideoCapture /
cv2.VideoWriter，不需要像图片那样绕字节流。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TypedDict

import cv2
import numpy as np

__all__ = ["create_writer", "open_video", "process_video"]


class VideoInfo(TypedDict):
    """open_video 读出来的基本信息。

    fps: 帧率
    width / height: 单帧的宽、高（像素）
    total: 总帧数
    """

    fps: float
    width: int
    height: int
    total: int


def open_video(path: str | int) -> tuple[cv2.VideoCapture, VideoInfo]:
    """打开视频并读出基本信息。

    参数:
        path: 视频路径；传 0 表示打开第 0 号摄像头

    返回:
        (cap, info)
        cap: cv2.VideoCapture 对象（用完记得 cap.release()）
        info: 字典 {"fps": 帧率, "width": 宽, "height": 高, "total": 总帧数}

    异常:
        RuntimeError: 打不开（路径错、编码不支持、摄像头被占用等）
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {path}")

    info: VideoInfo = {
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "total": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    return cap, info


def create_writer(
    path: str, fps: float, size: tuple[int, int], fourcc: str = "mp4v"
) -> cv2.VideoWriter:
    """创建视频写入器。

    参数:
        path: 输出路径（扩展名要和 fourcc 匹配，见下表）
        fps: 帧率，一般与源视频一致
        size: (宽, 高) —— ⚠️ 必须与要写入的帧尺寸完全一致，否则写出空文件
        fourcc: 编码格式：mp4v → .mp4；XVID / MJPG → .avi

    返回:
        cv2.VideoWriter 对象（用完记得 writer.release()）

    异常:
        RuntimeError: 创建失败（编码器不可用、目录不存在等）
    """
    fourcc_code = cv2.VideoWriter_fourcc(*fourcc)  # type: ignore[attr-defined]
    writer = cv2.VideoWriter(path, fourcc_code, fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"无法创建视频写入器: {path}")
    return writer


def process_video(
    src_path: str,
    dst_path: str,
    func: Callable[[np.ndarray], np.ndarray] | None = None,
    show: bool = False,
) -> int:
    """逐帧处理视频：读 src → 用 func 处理每一帧 → 写入 dst。

    参数:
        src_path: 输入视频路径
        dst_path: 输出视频路径
        func: 接收一帧、返回处理后的帧；None 表示原样复制。
              ⚠️ 返回值必须仍是 3 通道（灰度要先 cv2.cvtColor 回 BGR），
              否则写入失败
        show: True 时实时显示处理结果，按 q 可提前结束

    返回:
        实际处理的帧数

    示例:
        process_video("in.mp4", "out.mp4", lambda f: cv2.GaussianBlur(f, (5, 5), 0))
    """
    cap, info = open_video(src_path)
    writer = create_writer(dst_path, info["fps"], (info["width"], info["height"]))

    count = 0
    try:
        while True:
            ret, frame = cap.read()  # ret: 是否读到帧；frame: (高, 宽, 3)
            if not ret:
                break

            out = func(frame) if func else frame
            writer.write(out)

            if show:
                cv2.imshow("video", out)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            count += 1
    finally:
        # 无论正常结束还是中途出异常，都要把资源放掉
        cap.release()
        writer.release()
        if show:
            cv2.destroyAllWindows()

    return count

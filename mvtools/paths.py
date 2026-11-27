#路径工具。


from __future__ import annotations

import inspect
import os

__all__ = ["get_abs_path"]


def get_abs_path(file_name: str) -> str:
    """基于「调用者脚本所在目录」拼出绝对路径。

    参数:
        file_name: 文件名或相对路径

    返回:
        绝对路径字符串

    异常:
        RuntimeError: 取不到调用方信息（极少见）

    """
    frame = inspect.currentframe()
    try:
        caller = frame.f_back if frame is not None else None  # f_back = 上一级调用帧
        if caller is None:
            raise RuntimeError("无法获取调用方文件信息")
        caller_dir = os.path.dirname(os.path.abspath(caller.f_code.co_filename))
        return os.path.join(caller_dir, file_name)
    finally:
        # 手动断开帧引用，避免循环引用把整个栈挂住，等 GC 才回收
        del frame

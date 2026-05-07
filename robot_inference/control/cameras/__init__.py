"""
相机模块
提供统一的相机接口，支持多种相机类型
"""

from .base import BaseCamera
from .camera_manager import CameraManager
from .realsense_camera import RealSenseCamera
from .usb_camera import USBCamera


def create_camera(camera_type: str, **kwargs) -> BaseCamera:
    camera_type = camera_type.lower()
    if camera_type == "usb":
        return USBCamera(**kwargs)
    if camera_type in ("realsense", "d435i", "d435", "rs"):
        return RealSenseCamera(**kwargs)
    raise ValueError(f"未知相机类型: {camera_type}")


__all__ = [
    "BaseCamera",
    "USBCamera",
    "RealSenseCamera",
    "CameraManager",
    "create_camera",
]


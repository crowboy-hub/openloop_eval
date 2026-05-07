"""
Intel RealSense 相机实现。
"""

from typing import Any, Dict, Optional

import numpy as np

from .base import BaseCamera

try:
    import pyrealsense2 as rs

    REALSENSE_AVAILABLE = True
except ImportError:
    REALSENSE_AVAILABLE = False


class RealSenseCamera(BaseCamera):
    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        enable_depth: bool = True,
        enable_color: bool = True,
        align_depth_to_color: bool = True,
        serial_number: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(width, height, fps)
        self.enable_depth = enable_depth
        self.enable_color = enable_color
        self.align_depth_to_color = align_depth_to_color
        self.serial_number = serial_number
        self.pipeline = None
        self.config = None
        self.align = None
        self.profile = None
        self.depth_scale = 1.0

    def start(self) -> bool:
        if not REALSENSE_AVAILABLE:
            print("[RealSense] pyrealsense2 not installed")
            return False
        try:
            self.pipeline = rs.pipeline()
            self.config = rs.config()
            if self.serial_number:
                self.config.enable_device(self.serial_number)
            if self.enable_depth:
                self.config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
            if self.enable_color:
                self.config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
            self.profile = self.pipeline.start(self.config)
            if self.align_depth_to_color and self.enable_depth and self.enable_color:
                self.align = rs.align(rs.stream.color)
            if self.enable_depth:
                self.depth_scale = self.profile.get_device().first_depth_sensor().get_depth_scale()
            for _ in range(20):
                self.pipeline.wait_for_frames()
            self._is_opened = True
            return True
        except Exception as e:
            print(f"[RealSense] start failed: {e}")
            return False

    def _read_frame_impl(self) -> Dict[str, Any]:
        if self.pipeline is None:
            return {"color": None, "depth": None}
        try:
            frames = self.pipeline.wait_for_frames(timeout_ms=1000)
            if self.align is not None:
                frames = self.align.process(frames)
            out = {"color": None, "depth": None}
            if self.enable_color:
                color_frame = frames.get_color_frame()
                if color_frame:
                    out["color"] = np.asanyarray(color_frame.get_data())
            if self.enable_depth:
                depth_frame = frames.get_depth_frame()
                if depth_frame:
                    depth = np.asanyarray(depth_frame.get_data())
                    out["depth"] = depth.astype(np.float32) * self.depth_scale
            return out
        except Exception as e:
            print(f"[RealSense] read failed: {e}")
            return {"color": None, "depth": None}

    def clear_buffer(self, n_frames: int = 10):
        if self.pipeline is None:
            return
        try:
            for _ in range(n_frames * 2):
                ok, _ = self.pipeline.try_wait_for_frames(timeout_ms=1)
                if not ok:
                    break
        except Exception:
            pass

    def stop(self):
        if self.pipeline is not None:
            self.pipeline.stop()
            self.pipeline = None
        self._is_opened = False


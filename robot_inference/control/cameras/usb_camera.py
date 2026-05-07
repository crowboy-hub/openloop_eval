"""
USB 摄像头实现（OpenCV）。
"""

from typing import Any, Dict

import cv2

from .base import BaseCamera


class USBCamera(BaseCamera):
    def __init__(self, camera_index: int = 0, width: int = 640, height: int = 480, fps: int = 30, **kwargs):
        super().__init__(width, height, fps)
        self.camera_index = camera_index
        self.cap = None

    def start(self) -> bool:
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            print(f"[USBCamera] open failed index={self.camera_index}")
            return False
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.clear_buffer(10)
        self._is_opened = True
        return True

    def clear_buffer(self, n_frames: int = 10):
        if self.cap is None:
            return
        for _ in range(n_frames):
            self.cap.grab()

    def _read_frame_impl(self) -> Dict[str, Any]:
        if self.cap is None:
            return {"color": None, "depth": None}
        ret, frame = self.cap.read()
        if not ret:
            return {"color": None, "depth": None}
        return {"color": frame, "depth": None}

    def stop(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self._is_opened = False


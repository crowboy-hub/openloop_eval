"""
相机抽象基类
"""

from abc import ABC, abstractmethod
import time
from typing import Any, Dict


class BaseCamera(ABC):
    def __init__(self, width: int = 640, height: int = 480, fps: int = 30):
        self.width = width
        self.height = height
        self.fps = fps
        self._is_opened = False
        self.frames_captured = 0
        self.failed_reads = 0

    @abstractmethod
    def start(self) -> bool:
        pass

    @abstractmethod
    def _read_frame_impl(self) -> Dict[str, Any]:
        pass

    def read_frame(self) -> Dict[str, Any]:
        if not self._is_opened:
            return {"color": None, "depth": None, "timestamp": time.time()}
        try:
            out = self._read_frame_impl()
            out["timestamp"] = time.time()
            if out.get("color") is not None:
                self.frames_captured += 1
            else:
                self.failed_reads += 1
            return out
        except Exception as e:
            self.failed_reads += 1
            print(f"[Camera] read failed: {e}")
            return {"color": None, "depth": None, "timestamp": time.time()}

    @abstractmethod
    def stop(self):
        pass

    @property
    def is_opened(self) -> bool:
        return self._is_opened

    def clear_buffer(self, n_frames: int = 10):
        for _ in range(n_frames):
            self._read_frame_impl()

    def get_stats(self) -> Dict[str, Any]:
        total = self.frames_captured + self.failed_reads
        success = (self.frames_captured / total * 100.0) if total > 0 else 0.0
        return {
            "frames_captured": self.frames_captured,
            "failed_reads": self.failed_reads,
            "success_rate": success,
        }


"""
多相机管理器（独立版）。
"""

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

from .realsense_camera import RealSenseCamera
from .usb_camera import USBCamera


class CameraManager:
    def __init__(self, config_path: Optional[str] = None, cameras_config: Optional[List[Dict]] = None):
        self.cameras = {}
        self.camera_names = []

        if cameras_config is not None:
            config = cameras_config
        elif config_path is not None:
            config = self._load_config(config_path)
        else:
            raise ValueError("config_path or cameras_config is required")

        for item in config:
            name = item["name"]
            ctype = item["type"].lower()
            kwargs = {
                "width": item.get("width", 640),
                "height": item.get("height", 480),
                "fps": item.get("fps", 30),
            }
            if ctype in ("realsense", "d435i", "d435", "rs"):
                kwargs["enable_depth"] = item.get("enable_depth", True)
                kwargs["enable_color"] = item.get("enable_color", True)
                kwargs["align_depth_to_color"] = item.get("align_depth_to_color", True)
                if "serial_number" in item:
                    kwargs["serial_number"] = item["serial_number"]
                cam = RealSenseCamera(**kwargs)
            elif ctype == "usb":
                kwargs["camera_index"] = item.get("camera_index", 0)
                cam = USBCamera(**kwargs)
            else:
                raise ValueError(f"unsupported camera type: {ctype}")
            self.cameras[name] = cam
            self.camera_names.append(name)

    def _load_config(self, config_path: str) -> List[Dict]:
        p = Path(config_path)
        if not p.exists():
            raise FileNotFoundError(f"camera config not found: {config_path}")
        with open(p, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, list):
            return obj
        if isinstance(obj, dict) and "cameras" in obj:
            return obj["cameras"]
        raise ValueError("invalid camera config format")

    def start_all(self) -> Dict[str, bool]:
        out = {}
        for name, cam in self.cameras.items():
            out[name] = cam.start()
        return out

    def stop_all(self):
        for cam in self.cameras.values():
            if cam.is_opened:
                cam.stop()

    def read_all_frames(self, parallel: bool = True) -> Dict[str, Dict[str, Any]]:
        return self._read_parallel() if parallel else self._read_seq()

    def _read_seq(self):
        out = {}
        for name, cam in self.cameras.items():
            out[name] = cam.read_frame() if cam.is_opened else {"color": None, "depth": None, "timestamp": time.time()}
        return out

    def _read_parallel(self):
        out = {}
        with ThreadPoolExecutor(max_workers=max(1, len(self.cameras))) as ex:
            futs = {ex.submit(cam.read_frame): name for name, cam in self.cameras.items() if cam.is_opened}
            for fut in as_completed(futs):
                name = futs[fut]
                try:
                    out[name] = fut.result()
                except Exception:
                    out[name] = {"color": None, "depth": None, "timestamp": time.time()}
        for name, cam in self.cameras.items():
            if name not in out:
                out[name] = {"color": None, "depth": None, "timestamp": time.time()}
        return out


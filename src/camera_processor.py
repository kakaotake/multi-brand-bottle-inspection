from __future__ import annotations

import threading
import time
from copy import deepcopy
from collections import deque
import cv2

from src.image_processor import annotate


class CameraProcessor:
    """Browser WebRTC callback. It never opens a camera on the server."""
    def __init__(self, pipeline, options=None):
        self.pipeline, self.options = pipeline, dict(options or {})
        self.lock = threading.Lock()
        self.pending = deque(maxlen=300)
        self.latest = None
        self.latest_image = None
        self.latest_output = None
        self.frozen = False
        self.state_version = 0
        self.save_enabled = False
        self.frame_id, self.started = 0, time.perf_counter()
        self.last_frame = self.started
        self.dropped_saved_frames = 0

    def configure(self, options, save_enabled=False):
        with self.lock:
            self.options = dict(options)
            self.save_enabled = save_enabled

    def recv(self, frame):
        import av
        with self.lock:
            if self.frozen and self.latest_output is not None:
                return av.VideoFrame.from_ndarray(self.latest_output.copy(), format="bgr24")
            options, save = self.options.copy(), self.save_enabled
            version = self.state_version
        image = frame.to_ndarray(format="bgr24")
        start = time.perf_counter()
        result = self.pipeline.inspect(image, **options)
        end = time.perf_counter()
        with self.lock:
            # A frame already in inference must not replace the user's captured frame.
            if version != self.state_version:
                held = self.latest_output if self.latest_output is not None else image
                return av.VideoFrame.from_ndarray(held.copy(), format="bgr24")
            fps = 1 / max(end-self.last_frame, 1e-9)
            self.last_frame = end
            result["camera_processing_fps"] = 1 / max(end-start, 1e-9)
            result["camera_delivered_fps"] = fps
            result["camera_frame_id"] = self.frame_id
            result["camera_timestamp"] = start-self.started
            out = annotate(image, result)
            cv2.putText(out, f"FPS {fps:.1f}", (8, 58), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 160, 0), 2)
            self.latest = result
            self.latest_image = image.copy()
            self.latest_output = out.copy()
            if save:
                if len(self.pending) == self.pending.maxlen:
                    self.dropped_saved_frames += 1
                self.pending.append(result)
            self.frame_id += 1
        return av.VideoFrame.from_ndarray(out, format="bgr24")

    async def recv_queued(self, frames):
        # Prefer fresh frames when CPU inference is slower than the camera stream.
        return [self.recv(frames[-1])]

    def drain(self):
        with self.lock:
            batch = list(self.pending)
            self.pending.clear()
        return batch

    def snapshot(self):
        with self.lock:
            return deepcopy(self.latest) if self.latest else None

    def freeze(self):
        """Atomically capture the raw image, annotated image and matching result."""
        with self.lock:
            if self.latest is None:
                return None
            self.frozen = True
            self.state_version += 1
            # A still image should not display the FPS from before the pause.
            self.latest_output = annotate(self.latest_image, self.latest)
            return {"image": self.latest_image.copy(), "output": self.latest_output.copy(),
                    "result": deepcopy(self.latest)}

    def resume(self):
        with self.lock:
            self.frozen = False
            self.state_version += 1
            self.last_frame = time.perf_counter()

    def is_frozen(self):
        with self.lock:
            return self.frozen

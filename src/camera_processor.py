from __future__ import annotations

import threading
import time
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
        image = frame.to_ndarray(format="bgr24")
        with self.lock:
            options, save = self.options.copy(), self.save_enabled
        start = time.perf_counter()
        result = self.pipeline.inspect(image, **options)
        end = time.perf_counter()
        fps = 1 / max(end-self.last_frame, 1e-9)
        self.last_frame = end
        result["camera_processing_fps"] = 1 / max(end-start, 1e-9)
        result["camera_delivered_fps"] = fps
        result["camera_frame_id"] = self.frame_id
        result["camera_timestamp"] = start-self.started
        out = annotate(image, result)
        cv2.putText(out, f"FPS {fps:.1f}", (8, 58), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 160, 0), 2)
        with self.lock:
            self.latest = result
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
            return self.latest.copy() if self.latest else None

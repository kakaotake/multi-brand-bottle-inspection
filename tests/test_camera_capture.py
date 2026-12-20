"""Capture must pair the displayed image with its result and stop inference."""
import threading
from concurrent.futures import ThreadPoolExecutor

import av
import numpy as np

from src.camera_processor import CameraProcessor


class CapturePipeline:
    def __init__(self):
        self.calls = 0

    def inspect(self, image, **kwargs):
        self.calls += 1
        return {"inspection_id": f"capture-fixture-{self.calls}", "brand": "lavie",
                "brand_confidence": .9, "defects": [], "candidates": [], "defect_count": 0,
                "inspection_status": "REVIEW", "reasons": ["test fixture"], "inference_time_ms": 1.}


def frame(value):
    return av.VideoFrame.from_ndarray(np.full((160, 160, 3), value, dtype=np.uint8), format="bgr24")


def test_capture_stops_inference_and_resume_accepts_new_frames():
    pipeline = CapturePipeline()
    processor = CameraProcessor(pipeline)
    processor.configure({}, save_enabled=True)
    processor.recv(frame(80))
    capture = processor.freeze()
    assert processor.is_frozen()
    assert np.all(capture["image"] == 80)
    assert capture["result"]["camera_frame_id"] == 0
    for value in (120, 160, 200):
        displayed = processor.recv(frame(value)).to_ndarray(format="bgr24")
        assert np.array_equal(displayed, capture["output"])
    assert pipeline.calls == 1
    assert len(processor.drain()) == 1  # Frozen frames are not counted or saved again.
    assert processor.snapshot()["camera_frame_id"] == 0
    processor.resume()
    processor.recv(frame(200))
    assert not processor.is_frozen()
    assert pipeline.calls == 2
    assert processor.snapshot()["camera_frame_id"] == 1
    assert np.all(processor.freeze()["image"] == 200)


def test_capture_before_first_frame_and_copy_isolation():
    processor = CameraProcessor(CapturePipeline())
    assert processor.freeze() is None
    assert not processor.is_frozen()
    processor.recv(frame(80))
    capture = processor.freeze()
    capture["image"][:] = 0
    capture["output"][:] = 0
    capture["result"]["defects"].append({"name": "not-real"})
    again = processor.freeze()
    assert np.all(again["image"] == 80)
    assert again["result"]["defects"] == []
    assert np.any(again["output"] != 0)


def test_inflight_inference_cannot_overwrite_captured_frame():
    entered, release = threading.Event(), threading.Event()

    class SlowPipeline(CapturePipeline):
        def inspect(self, image, **kwargs):
            if int(image[0, 0, 0]) == 160:
                entered.set()
                assert release.wait(5)
            return super().inspect(image, **kwargs)

    processor = CameraProcessor(SlowPipeline())
    processor.configure({}, save_enabled=True)
    processor.recv(frame(80))
    with ThreadPoolExecutor(max_workers=1) as worker:
        pending = worker.submit(processor.recv, frame(160))
        try:
            assert entered.wait(5)
            capture = processor.freeze()
        finally:
            release.set()
        displayed = pending.result(timeout=5).to_ndarray(format="bgr24")
    assert np.array_equal(displayed, capture["output"])
    assert np.all(processor.freeze()["image"] == 80)
    assert processor.snapshot()["inspection_id"] == capture["result"]["inspection_id"]
    assert len(processor.drain()) == 1

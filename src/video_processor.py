from __future__ import annotations

import csv
import subprocess
import time
import uuid
from pathlib import Path

import cv2
import imageio_ffmpeg

from src.image_processor import annotate
from src.storage import FRAME_COLUMNS, flatten
from src.utils import save_json


def process_video(input_path, output_dir, pipeline, options=None, progress=None, store=None, max_frames=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(input_path))
    writer = None
    start, session = time.perf_counter(), uuid.uuid4().hex
    raw, final = output_dir / "processed_raw.mp4", output_dir / "processed.mp4"
    csv_path, count = output_dir / "frames.csv", 0
    try:
        if not cap.isOpened():
            raise ValueError("Không mở được video. Hãy kiểm tra định dạng/codec của tệp.")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not 0 < fps <= 240:
            raise ValueError("FPS video không hợp lệ; cần chuyển mã video trước.")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            csv_writer = csv.DictWriter(f, fieldnames=FRAME_COLUMNS + ["defect_boxes", "reasons"], extrasaction="ignore")
            csv_writer.writeheader()
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if max_frames is not None and count >= max_frames:
                    raise ValueError("Video vượt giới hạn số frame đã cấu hình.")
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w+w%2, h+h%2))
                    if not writer.isOpened():
                        raise RuntimeError("Không tạo được video đầu ra.")
                timestamp = float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000
                # OpenCV timestamps may be absent for some codecs; frame/fps is the fallback.
                if timestamp <= 0 and count:
                    timestamp = count / fps
                result = pipeline.inspect(frame, **(options or {}))
                annotated = annotate(frame, result)
                ah, aw = annotated.shape[:2]
                writer.write(cv2.copyMakeBorder(annotated, 0, ah%2, 0, aw%2, cv2.BORDER_CONSTANT))
                csv_writer.writerow(flatten(result, count, timestamp))
                if store is not None:
                    store.save(result, "video", session, count, timestamp)
                count += 1
                if progress:
                    progress(min(count / max(total, count), 1.0), count)
        if not count:
            raise ValueError("Video không có khung hình đọc được.")
        if total > 0 and count < total:
            raise ValueError(f"Video có thể hỏng: chỉ đọc được {count}/{total} frame.")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    # H.264 + yuv420p + faststart for Streamlit/browser playback. Audio is omitted.
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", str(raw), "-an", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(final)]
    completed = subprocess.run(command, capture_output=True, timeout=1800)
    if completed.returncode:
        raise RuntimeError("Lỗi chuyển mã H.264: " + completed.stderr.decode(errors="replace")[-1500:])
    raw.unlink(missing_ok=True)
    summary = {"session_id": session, "frames": count, "fps_source": fps,
               "wall_time_seconds": time.perf_counter()-start,
               "note": "Counts are inspected frames, not unique products; audio omitted."}
    save_json(output_dir / "summary.json", summary)
    return {"video": final, "csv": csv_path, "summary": summary}

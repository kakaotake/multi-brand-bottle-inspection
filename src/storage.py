from __future__ import annotations

import json
import sqlite3
from pathlib import Path
import pandas as pd

FRAME_COLUMNS = ["frame_id", "timestamp", "brand", "brand_confidence", "defect_count", "defect_types",
                 "defect_confidences", "inspection_status", "inference_time_ms"]


def flatten(result: dict, frame_id=None, timestamp=None):
    return {"inspection_id": result["inspection_id"], "created_at": result["created_at"],
            "frame_id": frame_id, "timestamp": timestamp,
            "brand": result["brand"], "brand_confidence": result["brand_confidence"],
            "defect_count": result["defect_count"],
            "defect_types": json.dumps([d["name"] for d in result["defects"]], ensure_ascii=False),
            "defect_confidences": json.dumps([d["confidence"] for d in result["defects"]]),
            "defect_boxes": json.dumps([d["bbox"] for d in result["defects"]]),
            "inspection_status": result["inspection_status"], "inference_time_ms": result["inference_time_ms"],
            "models_executed": result.get("models_executed", False),
            "reasons": json.dumps(result["reasons"], ensure_ascii=False),
            "camera_processing_fps": result.get("camera_processing_fps"),
            "camera_delivered_fps": result.get("camera_delivered_fps")}


class InspectionStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as con:
            con.execute("CREATE TABLE IF NOT EXISTS inspections (inspection_id TEXT PRIMARY KEY, created_at TEXT, source TEXT, session_id TEXT, payload TEXT)")

    def connect(self):
        con = sqlite3.connect(self.path, timeout=30)
        con.execute("PRAGMA journal_mode=WAL")
        return con

    def save(self, result, source="image", session_id="", frame_id=None, timestamp=None):
        row = flatten(result, frame_id, timestamp)
        row.update(source=source, session_id=session_id)
        with self.connect() as con:
            con.execute("INSERT OR IGNORE INTO inspections VALUES (?, ?, ?, ?, ?)",
                        (row["inspection_id"], row["created_at"], source, session_id, json.dumps(row, ensure_ascii=False)))
        return row

    def history(self):
        with self.connect() as con:
            rows = con.execute("SELECT payload FROM inspections ORDER BY created_at DESC").fetchall()
        return pd.DataFrame([json.loads(r[0]) for r in rows])

from __future__ import annotations

import json
from pathlib import Path
import cv2
import streamlit as st

from src.brand_classifier import BrandClassifier
from src.defect_detector import DefectDetector
from src.inspection_pipeline import InspectionPipeline
from src.storage import InspectionStore
from src.utils import load_config, resolve


@st.cache_resource(show_spinner="Đang nạp hai mô hình…")
def cached_pipeline(config_json, brand_stamp, defect_stamp, calibration_stamp, coverage_stamp):
    config = json.loads(config_json)
    return InspectionPipeline(BrandClassifier(resolve(config["brand_weights"]), config["device"], config["brand_imgsz"]),
                              DefectDetector(resolve(config["defect_weights"]), config["device"], config["defect_imgsz"]), config)


def stamp(path):
    p = resolve(path)
    return (str(p), p.stat().st_mtime_ns, p.stat().st_size) if p.is_file() else (str(p), 0, 0)


def get_pipeline():
    config = load_config()
    try:
        for key in ("brand_weights", "defect_weights"):
            if not resolve(config[key]).is_file():
                raise FileNotFoundError(f"Chưa có {config[key]}. Huấn luyện notebook 03–04 rồi chép best.pt vào đúng thư mục.")
        return cached_pipeline(json.dumps(config), *(stamp(config[k]) for k in
                                                    ("brand_weights", "defect_weights", "calibration", "coverage")))
    except (FileNotFoundError, ValueError, RuntimeError, ImportError, OSError) as exc:
        st.error(str(exc))
        st.stop()


def sidebar():
    config = load_config()
    try:
        calibration = json.loads(resolve(config["calibration"]).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        calibration = {}
    baseline = calibration if calibration.get("calibrated") else config
    with st.sidebar:
        st.markdown("### BOTTLE · INSPECT")
        st.caption("Nhận diện thương hiệu · Kiểm định chất lượng")
        bt = st.slider("Confidence thương hiệu", 0.0, 1.0, float(baseline["brand_threshold"]), .01)
        dt = st.slider("Confidence lỗi", .05, 1.0, float(baseline["defect_threshold"]), .01)
        single = st.checkbox("Tôi xác nhận đầu vào chỉ có một sản phẩm chính", value=False)
        rt = min(float(baseline.get("review_threshold", .1)), dt)
        st.caption(f"Vùng nghi lỗi được giữ để REVIEW từ confidence {rt:.2f}.")
        st.info("Đổi ngưỡng sau hiệu chỉnh sẽ chuyển kết luận sang REVIEW cho đến khi kiểm chứng lại.")
        st.caption("CPU tự động được dùng khi không có CUDA. Mô hình được lưu trong bộ nhớ đệm.")
    st.session_state["inspection_options"] = {"brand_threshold": bt, "defect_threshold": dt,
                                             "review_threshold": rt, "single_product_confirmed": single}


def options():
    return st.session_state["inspection_options"].copy()


def store():
    return InspectionStore(resolve(load_config()["database"]))


def show_result(result):
    status = result["inspection_status"]
    {"PASS": st.success, "FAIL": st.error, "REVIEW": st.warning}[status](f"{status} · " + " · ".join(result["reasons"]))
    a, b, c, d = st.columns(4)
    a.metric("Thương hiệu", result["brand"])
    b.metric("Confidence", f'{result["brand_confidence"]:.1%}')
    c.metric("Vùng lỗi tin cậy", result["defect_count"])
    d.metric("Suy luận", f'{result["inference_time_ms"]:.0f} ms')
    if result["defects"]:
        st.dataframe(result["defects"], use_container_width=True)
    if result["candidates"]:
        with st.expander("Các vùng nghi lỗi confidence thấp"):
            st.dataframe(result["candidates"], use_container_width=True)
    with st.expander("Thông tin kiểm định"):
        st.json(result)


def png_bytes(image):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise IOError("Không mã hóa được ảnh kết quả")
    return encoded.tobytes()

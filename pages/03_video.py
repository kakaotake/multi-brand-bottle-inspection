import uuid
from pathlib import Path
import pandas as pd
import streamlit as st
from src.video_processor import process_video
from src.ui import get_pipeline, options, store
from src.utils import load_config, resolve

st.title("Kiểm định bằng video")
st.caption("Mọi frame đọc được đều được kiểm định. Kết quả là thống kê frame; chưa đếm sản phẩm bằng tracking. Video xuất không có âm thanh.")
uploaded = st.file_uploader("Video MP4, AVI hoặc MOV", type=["mp4", "avi", "mov"])
if uploaded and st.button("Xử lý toàn bộ video", type="primary"):
    pipeline = get_pipeline()
    directory = resolve(load_config()["output_dir"]) / uuid.uuid4().hex
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / ("input" + Path(uploaded.name).suffix.lower())
    source.write_bytes(uploaded.getvalue())
    bar = st.progress(0.0, text="Chuẩn bị xử lý…")
    try:
        result = process_video(source, directory, pipeline, options(),
                               lambda fraction, count: bar.progress(fraction, text=f"Đã xử lý {count} frame"), store())
        st.session_state["video_output"] = result
        bar.progress(1., text="Hoàn tất")
    except Exception as exc:
        st.error(f"Không thể hoàn tất video: {exc}")
    finally:
        source.unlink(missing_ok=True)
result = st.session_state.get("video_output")
if result:
    st.video(str(result["video"]))
    st.json(result["summary"])
    frames = pd.read_csv(result["csv"])
    st.dataframe(frames, use_container_width=True)
    st.download_button("Tải video kết quả", result["video"].read_bytes(), "inspection.mp4", "video/mp4")
    st.download_button("Tải CSV từng frame", result["csv"].read_bytes(), "frames.csv", "text/csv")

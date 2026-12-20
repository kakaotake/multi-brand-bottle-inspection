import uuid
import json
import streamlit as st
from streamlit_webrtc import WebRtcMode, webrtc_streamer
from src.camera_processor import CameraProcessor
from src.ui import get_pipeline, options, png_bytes, show_result, store

st.title("Kiểm định bằng camera")
st.write("Camera được truy cập từ trình duyệt. Cho phép quyền camera và đặt một chai trong khung hình.")
st.caption("WebRTC cần HTTPS khi triển khai. Mạng chặn kết nối ngang hàng có thể cần TURN trong Streamlit secrets.")
st.session_state.setdefault("camera_running", False)
start_column, stop_column = st.columns(2)
if start_column.button("Bắt đầu kiểm định", type="primary"):
    st.session_state.camera_running = True
    if st.session_state.get("camera_processor"):
        st.session_state.camera_processor.resume()
    st.session_state.pop("camera_capture", None)
if stop_column.button("Dừng kiểm định"):
    st.session_state.camera_running = False
enabled = st.session_state.camera_running
save_enabled = st.checkbox("Lưu kết quả các frame đã xử lý", value=False)
if "camera_session_id" not in st.session_state:
    st.session_state.camera_session_id = uuid.uuid4().hex
pipeline = get_pipeline() if enabled else None
rtc = {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
try:
    if "rtc_configuration" in st.secrets:
        rtc = st.secrets["rtc_configuration"].to_dict()
except FileNotFoundError:
    pass
# Preserve the same processor across reruns and while draining after STOP.
if enabled:
    st.session_state.setdefault("camera_processor", CameraProcessor(pipeline, options()))
processor = st.session_state.get("camera_processor")
if processor:
    if pipeline is not None:
        processor.pipeline = pipeline
    processor.configure(options(), save_enabled)
    context = webrtc_streamer(key="bottle-camera", mode=WebRtcMode.SENDRECV,
                             desired_playing_state=enabled, rtc_configuration=rtc,
                             media_stream_constraints={"video": {"width": {"ideal": 640}, "height": {"ideal": 480}}, "audio": False},
                             video_processor_factory=lambda: processor, async_processing=True)

    @st.fragment(run_every=2)
    def live_results():
        batch = processor.drain()
        database = store()
        for result in batch:
            database.save(result, "camera", st.session_state.camera_session_id,
                          result["camera_frame_id"], result["camera_timestamp"])
        capture_column, resume_column = st.columns(2)
        if capture_column.button("Chụp và giữ khung hình", disabled=not enabled or processor.is_frozen()):
            capture = processor.freeze()
            if capture is None:
                st.warning("Chưa nhận được khung hình. Đợi camera hiển thị ảnh rồi chụp lại.")
            else:
                capture["png"] = png_bytes(capture["output"])
                capture["saved"] = False
                st.session_state.camera_capture = capture
        if resume_column.button("Tiếp tục camera", disabled=not enabled or not processor.is_frozen()):
            processor.resume()
            st.session_state.pop("camera_capture", None)
        capture = st.session_state.get("camera_capture")
        if capture:
            st.info("Đang giữ khung hình đã chụp; mô hình không xử lý khung mới. Chọn Tiếp tục camera để kiểm định tiếp.")
            original_column, result_column = st.columns(2)
            original_column.image(capture["image"], channels="BGR", caption="Khung hình gốc đã chụp", use_container_width=True)
            result_column.image(capture["png"], caption="Kết quả trên khung hình đã chụp", use_container_width=True)
            if st.button("Lưu kết quả khung đã chụp", disabled=capture["saved"]):
                captured_result = capture["result"]
                database.save(captured_result, "camera", st.session_state.camera_session_id,
                              captured_result["camera_frame_id"], captured_result["camera_timestamp"])
                capture["saved"] = True
                st.success("Đã lưu kết quả khung hình vào lịch sử kiểm định.")
            st.download_button("Tải ảnh khung đã chụp", capture["png"], "camera_capture.png", "image/png")
            st.download_button("Tải thông tin khung đã chụp", json.dumps(capture["result"], ensure_ascii=False, indent=2).encode("utf-8"),
                               "camera_capture.json", "application/json")
        latest = processor.snapshot()
        if latest:
            a, b = st.columns(2)
            a.metric("FPS frame đã xử lý", "Tạm dừng" if processor.is_frozen() else f'{latest["camera_delivered_fps"]:.1f}')
            b.metric("FPS suy luận", "Tạm dừng" if processor.is_frozen() else f'{latest["camera_processing_fps"]:.1f}')
            show_result(latest)
        if processor.dropped_saved_frames:
            st.warning(f"Hàng đợi lưu đã bỏ {processor.dropped_saved_frames} frame; FPS hiển thị là frame thực sự xử lý.")
        history = database.history()
        if not history.empty:
            selected = history[history.session_id == st.session_state.camera_session_id]
            if not selected.empty:
                st.download_button("Tải CSV phiên camera", selected.to_csv(index=False).encode("utf-8-sig"), "camera.csv", "text/csv")
    live_results()
else:
    st.info("Bật Bắt đầu kiểm định khi đã chuẩn bị trọng số của hai mô hình.")

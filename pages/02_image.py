import uuid
import streamlit as st
from src.image_processor import decode_image, annotate
from src.ui import get_pipeline, options, png_bytes, show_result, store
from src.utils import load_config, resolve, save_json

st.title("Kiểm định bằng ảnh")
st.write("Tải ảnh có một sản phẩm chính; giữ rõ vùng nắp, nhãn và thân chai.")
uploaded = st.file_uploader("Ảnh JPG, JPEG hoặc PNG", type=["jpg", "jpeg", "png"])
if uploaded is not None:
    try:
        image = decode_image(uploaded.getvalue())
        st.image(image, channels="BGR", caption="Ảnh gốc", use_container_width=True)
    except Exception as exc:
        st.error(f"Ảnh không hợp lệ: {exc}")
        st.stop()
    if st.button("Chạy kiểm định", type="primary"):
        pipeline = get_pipeline()
        try:
            with st.spinner("Đang kiểm định sản phẩm…"):
                result = pipeline.inspect(image, **options())
                output = annotate(image, result)
                directory = resolve(load_config()["output_dir"]) / result["inspection_id"]
                directory.mkdir(parents=True, exist_ok=True)
                encoded = png_bytes(output)
                (directory / "result.png").write_bytes(encoded)
                save_json(directory / "result.json", result)
                store().save(result)
                st.session_state["image_output"] = {"result": result, "png": encoded, "filename": uploaded.name}
        except Exception as exc:
            st.error(f"Không thể xử lý ảnh: {exc}")
    data = st.session_state.get("image_output")
    if data:
        st.caption(f'Kết quả lần gần nhất: {data["filename"]}')
        st.image(data["png"], caption="Ảnh kết quả", use_container_width=True)
        show_result(data["result"])
        st.download_button("Tải ảnh kết quả", data["png"], "inspection.png", "image/png")

import streamlit as st
from src.ui import store

st.markdown('<div class="hero"><div class="pill">Computer Vision · Đồ án Khoa học dữ liệu</div><h1>Kiểm định chai, có căn cứ.</h1><p>Nhận diện La Vie, Coca-Cola, Ron 88 và thương hiệu khác bằng hai mô hình YOLO11. Mỗi kết luận đi kèm confidence, vị trí lỗi và điều kiện kiểm định.</p></div>', unsafe_allow_html=True)
history = store().history()
a, b, c = st.columns(3)
a.metric("Thương hiệu đã học", 4)
b.metric("Loại lỗi hỗ trợ", 5)
c.metric("Lượt kiểm định đã lưu", len(history))
st.subheader("Bắt đầu kiểm định")
a, b, c = st.columns(3)
with a:
    st.page_link("pages/02_image.py", label="Tải ảnh sản phẩm", icon="🖼️")
    st.write("Kiểm tra một chai và tải ảnh có đánh dấu vùng lỗi.")
with b:
    st.page_link("pages/03_video.py", label="Phân tích video", icon="🎬")
    st.write("Xử lý từng frame, xuất video và bảng CSV.")
with c:
    st.page_link("pages/04_camera.py", label="Mở camera", icon="📷")
    st.write("Kiểm định trực tiếp qua camera của trình duyệt.")
st.subheader("Ý nghĩa kết quả")
st.success("PASS · Không phát hiện lỗi trong phạm vi đã kiểm chứng, khi ảnh, thương hiệu và hiệu chỉnh đều phù hợp.")
st.error("FAIL · Có ít nhất một vùng lỗi đáng tin cậy trên thương hiệu đã được kiểm chứng.")
st.warning("REVIEW · Thiếu bằng chứng để kết luận: thương hiệu chưa rõ, ảnh kém, vùng nghi lỗi hoặc phạm vi annotation chưa đầy đủ.")
st.caption("Một sản phẩm chính trong mỗi ảnh/frame. Số lượt kiểm định video và camera là số frame, không phải số sản phẩm riêng biệt.")

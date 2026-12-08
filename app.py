from pathlib import Path
import streamlit as st
from src.ui import sidebar

st.set_page_config(page_title="Bottle Inspect | Kiểm định chai", page_icon="🧪", layout="wide")
st.markdown(f"<style>{(Path(__file__).parent / 'assets/style.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
sidebar()
navigation = st.navigation([
    st.Page("pages/01_home.py", title="Trang chủ", icon="🏠", default=True),
    st.Page("pages/02_image.py", title="Kiểm định bằng ảnh", icon="🖼️"),
    st.Page("pages/03_video.py", title="Kiểm định bằng video", icon="🎬"),
    st.Page("pages/04_camera.py", title="Kiểm định bằng camera", icon="📷"),
    st.Page("pages/05_dashboard.py", title="Dashboard thống kê", icon="📊"),
    st.Page("pages/06_models.py", title="Thông tin mô hình", icon="🧠"),
    st.Page("pages/07_guide.py", title="Hướng dẫn sử dụng", icon="📖"),
])
navigation.run()

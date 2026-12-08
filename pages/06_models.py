import json
import streamlit as st
from src.utils import load_config, resolve, read_yaml

st.title("Thông tin mô hình")
st.write("YOLO11n-cls nhận diện 4 thương hiệu. YOLO11n phát hiện đồng thời 5 loại lỗi với Bounding Box.")
config = load_config()
for task, key in (("Thương hiệu", "brand_weights"), ("Phát hiện lỗi", "defect_weights")):
    path = resolve(config[key])
    st.write(f"**{task}** · `{config[key]}` · {'Có trọng số' if path.is_file() else 'Chưa huấn luyện / chưa tải trọng số'}")
    if path.with_suffix(".json").is_file():
        st.json(json.loads(path.with_suffix(".json").read_text(encoding="utf-8")))
st.subheader("Hiệu chỉnh ngưỡng")
st.json(json.loads(resolve(config["calibration"]).read_text(encoding="utf-8")))
st.subheader("Bằng chứng annotation theo thương hiệu")
st.json(read_yaml(resolve(config["coverage"])))
st.warning("Softmax confidence không bảo đảm phát hiện mọi thương hiệu lạ. other_brand là lớp được học; unknown là trạng thái từ chối.")
st.write("Metric và biểu đồ chỉ xuất hiện sau khi chạy notebook 05 trên trọng số thật. Hiện không điền metric giả.")
for path in sorted(resolve("results").glob("evaluation/**/metrics.json")):
    with st.expander(str(path.relative_to(resolve("results")))):
        st.json(json.loads(path.read_text(encoding="utf-8")))

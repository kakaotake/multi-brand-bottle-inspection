import json
import pandas as pd
import plotly.express as px
import streamlit as st
from src.ui import store

st.title("Dashboard thống kê")
st.caption("Một lượt = một ảnh hoặc một frame đã lưu. Không suy ra số sản phẩm riêng biệt từ số frame.")
data = store().history()
if data.empty:
    st.info("Chưa có lịch sử kiểm định. Hãy xử lý ảnh, video hoặc lưu một phiên camera.")
    st.stop()
sources = st.multiselect("Nguồn kết quả", sorted(data.source.unique()), default=sorted(data.source.unique()))
data = data[data.source.isin(sources)]
if data.empty:
    st.info("Bộ lọc hiện tại không có dữ liệu.")
    st.stop()
cols = st.columns(5)
cols[0].metric("Lượt kiểm định", len(data))
for col, status in zip(cols[1:4], ("PASS", "FAIL", "REVIEW")):
    col.metric(status, f'{(data.inspection_status == status).mean():.1%}')
cols[4].metric("Suy luận trung bình", f'{data.inference_time_ms.mean():.0f} ms')
a, b = st.columns(2)
with a:
    st.plotly_chart(px.histogram(data, x="brand", color="inspection_status", title="Thương hiệu và kết luận",
                               color_discrete_map={"PASS": "#059669", "FAIL": "#E45454", "REVIEW": "#E8A629"}), use_container_width=True)
with b:
    exploded = data.assign(defect=data.defect_types.map(json.loads)).explode("defect").dropna(subset=["defect"])
    if len(exploded):
        st.plotly_chart(px.histogram(exploded, x="defect", title="Tần suất vùng lỗi phát hiện"), use_container_width=True)
    else:
        st.info("Chưa có vùng lỗi đáng tin cậy được lưu.")
rates = data.assign(has_defect=data.defect_count > 0, failed=data.inspection_status == "FAIL", review=data.inspection_status == "REVIEW").groupby("brand").agg(
    inspections=("brand", "size"), detected_frame_rate=("has_defect", "mean"), fail_rate=("failed", "mean"), review_rate=("review", "mean")).reset_index()
st.subheader("Tỷ lệ phát hiện lỗi theo thương hiệu")
st.dataframe(rates, use_container_width=True)
st.caption("Tỷ lệ trên lịch sử sử dụng, không phải metric đánh giá trên tập test; REVIEW vẫn có thể chứa vùng nghi lỗi.")
st.subheader("Lịch sử kiểm định")
st.dataframe(data, use_container_width=True)
st.download_button("Xuất lịch sử CSV", data.to_csv(index=False).encode("utf-8-sig"), "inspection_history.csv", "text/csv")

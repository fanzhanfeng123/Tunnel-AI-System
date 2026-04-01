import streamlit as st
from ultralytics import YOLO
import PIL.Image
import numpy as np

# 页面配置
st.set_page_config(page_title="隧道超前预报智能识别系统", layout="wide")

st.title("隧道地质雷达（GPR）异常体自动识别系统")
st.write("作者：中国高校教师科研转化项目")


# 1. 加载训练好的模型
@st.cache_resource
def load_my_model():
    # 确保 best.pt 在当前目录下
    return YOLO("yolov8n.pt")


model = load_my_model()

# 2. 侧边栏设置
st.sidebar.header("参数设置")
conf_threshold = st.sidebar.slider("识别置信度阈值", 0.0, 1.0, 0.25)

# 3. 文件上传
uploaded_file = st.file_uploader("请上传雷达检测 B-Scan 图像...", type=["jpg", "jpeg", "png", "bmp"])

if uploaded_file is not None:
    # 读取图片
    image = PIL.Image.open(uploaded_file)

    col1, col2 = st.columns(2)

    with col1:
        st.image(image, caption="原始雷达图", use_container_width=True)

    # 4. 执行识别
    if st.button("开始 AI 自动检测"):
        results = model.predict(image, conf=conf_threshold)

        # 绘制结果
        res_plotted = results[0].plot()

        with col2:
            st.image(res_plotted, caption="AI 识别结果", use_container_width=True)

        # 5. 结果统计
        st.subheader("检测报告摘要")
        count = len(results[0].boxes)
        st.success(f"检测到异常体数量：{count} 个")

        if count > 0:
            for box in results[0].boxes:
                st.write(f"目标类型: {model.names[int(box.cls)]} | 置信度: {float(box.conf):.2f}")


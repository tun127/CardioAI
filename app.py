import streamlit as st
from streamlit import Page

st.set_page_config(
    page_title="CardioAI - 心血管疾病智能辅助系统",
    page_icon="❤️",
    layout="wide"
)

pages = [
    Page("module1_dashboard/streamlit_page.py", title="交互式仪表盘", url_path="dashboard"),
    Page("module2_predictor/streamlit_page.py", title="风险预测", url_path="predictor"),
    Page("module3_voice_assistant/streamlit_page.py", title="AI语音顾问", url_path="voice_assistant"),
]

pg = st.navigation(pages)
pg.run()
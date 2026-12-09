import streamlit as st
import joblib
import pandas as pd
import os

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'cardio_predictor_model.pkl')

@st.cache_resource
def load_model():
    try:
        model = joblib.load(MODEL_PATH)
        return model
    except FileNotFoundError:
        st.error("❌ 模型文件未找到，请先运行 train_and_save.py")
        return None

st.markdown("""
    <div style="text-align: center; margin-bottom: 30px;">
        <h1 style="color: #1e40af; font-size: 32px; margin-bottom: 5px;">CardioAI 心血管疾病智能预测</h1>
        <p style="color: #64748b; font-size: 14px;">基于机器学习模型的心血管疾病风险评估</p>
    </div>
""", unsafe_allow_html=True)

model = load_model()

if model is None:
    st.stop()

col1, col2 = st.columns(2)

with col1:
    age = st.number_input('年龄 (岁)', min_value=1, max_value=120, value=50)
    gender = st.selectbox('性别', options=['女性', '男性'])
    height = st.number_input('身高 (cm)', min_value=100, max_value=250, value=165)
    weight = st.number_input('体重 (kg)', min_value=30, max_value=200, value=65)
    ap_hi = st.number_input('收缩压 (高压)', min_value=60, max_value=300, value=120)

with col2:
    ap_lo = st.number_input('舒张压 (低压)', min_value=40, max_value=200, value=80)
    cholesterol = st.selectbox('胆固醇水平', options=['正常', '偏高', '高'])
    gluc = st.selectbox('血糖水平', options=['正常', '偏高', '高'])
    smoke = st.selectbox('是否吸烟', options=['否', '是'])
    alco = st.selectbox('是否饮酒', options=['否', '是'])

active = st.selectbox('是否坚持体育锻炼', options=['是', '否'])

if st.button('🚀 开始预测', type='primary', use_container_width=True):
    with st.spinner('正在分析数据...'):
        gender_val = 1 if gender == '女性' else 2
        
        cholesterol_map = {'正常': 1, '偏高': 2, '高': 3}
        cholesterol_val = cholesterol_map[cholesterol]
        
        gluc_map = {'正常': 1, '偏高': 2, '高': 3}
        gluc_val = gluc_map[gluc]
        
        smoke_val = 1 if smoke == '是' else 0
        alco_val = 1 if alco == '是' else 0
        active_val = 1 if active == '是' else 0
        
        input_data = pd.DataFrame({
            'age': [age * 365],
            'gender': [gender_val],
            'height': [height],
            'weight': [weight],
            'ap_hi': [ap_hi],
            'ap_lo': [ap_lo],
            'cholesterol': [cholesterol_val],
            'gluc': [gluc_val],
            'smoke': [smoke_val],
            'alco': [alco_val],
            'active': [active_val]
        })
        
        input_data['age_years'] = (input_data['age'] / 365).astype(int)
        input_data['bmi'] = input_data['weight'] / ((input_data['height'] / 100) ** 2)
        
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]
        
        st.markdown("---")
        
        if prediction == 0:
            bg_color = '#dcfce7'
            text_color = '#166534'
            label = '低风险'
            icon = '✅'
            advice = '模型预测心血管状况良好，请继续保持健康的生活方式！'
        else:
            bg_color = '#fee2e2'
            text_color = '#991b1b'
            label = '高风险'
            icon = '⚠️'
            advice = '模型预测存在心血管疾病风险，建议及时咨询专业医生进行检查！'
        
        st.markdown(f"""
            <div style="background-color: {bg_color}; padding: 30px; border-radius: 12px; text-align: center;">
                <span style="font-size: 32px;">{icon}</span>
                <h2 style="color: {text_color}; margin-top: 10px;">{label}</h2>
                <h1 style="color: {text_color}; font-size: 48px; margin: 20px 0;">{probability:.2%}</h1>
                <p style="color: {text_color}; font-size: 16px;">{advice}</p>
            </div>
        """, unsafe_allow_html=True)
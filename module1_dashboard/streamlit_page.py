import streamlit as st
import pandas as pd
import plotly.express as px
import os

DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', '心血管疾病.xlsx')

@st.cache_data
def load_and_clean_data():
    try:
        df = pd.read_excel(DATA_PATH, engine='openpyxl')
    except FileNotFoundError:
        st.error(f"数据文件未找到: {DATA_PATH}")
        st.info("请从 https://tianchi.aliyun.com/dataset/212054 下载数据集并放置到 data 目录下")
        return pd.DataFrame()
    
    if 'age' in df.columns:
        if df['age'].max() > 200:
            df['age_years'] = (df['age'] / 365).astype(int)
        else:
            df['age_years'] = df['age'].astype(int)
    else:
        df['age_years'] = 0
    
    df['bmi'] = df['weight'] / ((df['height'] / 100) ** 2)
    
    df = df[df['ap_lo'] < df['ap_hi']]
    df = df[(df['ap_hi'] >= 90) & (df['ap_hi'] <= 250)]
    df = df[(df['ap_lo'] >= 60) & (df['ap_lo'] <= 150)]
    
    cholesterol_map = {1: '正常', 2: '偏高', 3: '高'}
    gluc_map = {1: '正常', 2: '偏高', 3: '高'}
    df['cholesterol'] = df['cholesterol'].map(cholesterol_map)
    df['gluc'] = df['gluc'].map(gluc_map)
    
    df['bmi_category'] = pd.cut(df['bmi'], bins=[0, 18.5, 24, 28, 100], 
                                labels=['偏瘦', '正常', '超重', '肥胖'])
    
    return df

st.markdown("""
    <style>
    .nav-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 16px;
        border-radius: 10px;
        text-align: center;
        font-weight: bold;
        font-size: 16px;
        cursor: pointer;
        transition: transform 0.2s;
        border: none;
        width: 100%;
    }
    .nav-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
    }
    .nav-card-blue {
        background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%);
    }
    </style>
""", unsafe_allow_html=True)

st.markdown("""
    <div style="text-align: center; margin-bottom: 30px;">
        <h1 style="color: #1e40af; font-size: 36px; margin-bottom: 5px;">CardioAI - 心血管疾病数据看板</h1>
        <p style="color: #64748b; font-size: 14px;">交互式数据可视化与探索分析平台</p>
    </div>
""", unsafe_allow_html=True)

st.markdown("---")

df = load_and_clean_data()

if df.empty:
    st.stop()

st.sidebar.header('🔍 数据筛选')

age_min = int(df['age_years'].min())
age_max = int(df['age_years'].max())
age_range = st.sidebar.slider('年龄范围 (岁)', age_min, age_max, (age_min, age_max))

gender_options = df['gender'].unique().tolist()
gender_labels = {1: '男', 2: '女'}
selected_gender = st.sidebar.multiselect(
    '性别', gender_options, default=gender_options,
    format_func=lambda x: gender_labels.get(x, x)
)

cardio_options = df['cardio'].unique().tolist()
cardio_labels = {0: '健康', 1: '患病'}
selected_cardio = st.sidebar.multiselect(
    '是否患病', cardio_options, default=cardio_options,
    format_func=lambda x: cardio_labels.get(x, x)
)

filtered_df = df[
    (df['age_years'] >= age_range[0]) &
    (df['age_years'] <= age_range[1]) &
    (df['gender'].isin(selected_gender)) &
    (df['cardio'].isin(selected_cardio))
]

st.markdown("### 📈 核心指标")

col_metric1, col_metric2 = st.columns(2)

with col_metric1:
    st.metric('筛选后记录数', f'{len(filtered_df):,}条')

with col_metric2:
    cardio_rate = filtered_df['cardio'].mean() * 100 if len(filtered_df) > 0 else 0
    st.metric('心血管疾病风险率', f'{cardio_rate:.2f}%')

st.markdown("### 📊 数据分析")

col_chart1, col_chart2 = st.columns(2)

with col_chart1:
    st.markdown("**年龄分布 (按患病情况)**")
    fig_age = px.histogram(filtered_df, x='age_years', color='cardio', 
                          barmode='group',
                          labels={'age_years': '年龄', 'cardio': '患病情况', 'count': '数量'},
                          category_orders={'cardio': [0, 1]})
    fig_age.update_layout(bargap=0.1, height=380)
    st.plotly_chart(fig_age, use_container_width=True)

with col_chart2:
    st.markdown("**BMI分类对疾病的影响**")
    bmi_cardio = filtered_df.groupby(['bmi_category', 'cardio']).size().unstack(fill_value=0)
    bmi_cardio_pct = bmi_cardio.div(bmi_cardio.sum(axis=1), axis=0) * 100
    
    fig_bmi = px.bar(bmi_cardio_pct, barmode='stack',
                     labels={'value': '百分比', 'bmi_category': 'BMI分类', 'cardio': '患病情况'},
                     category_orders={'bmi_category': ['偏瘦', '正常', '超重', '肥胖'], 'cardio': [0, 1]})
    fig_bmi.update_layout(height=380)
    st.plotly_chart(fig_bmi, use_container_width=True)
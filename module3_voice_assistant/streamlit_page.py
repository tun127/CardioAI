import streamlit as st
from langchain_openai import ChatOpenAI
import edge_tts
import asyncio
import os
from dotenv import load_dotenv

ENV_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), '.env')
load_dotenv(ENV_PATH)

api_key = os.getenv('DASHSCOPE_API_KEY')

@st.cache_resource
def init_llm():
    return ChatOpenAI(
        model="qwen-plus",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key=api_key,
        temperature=0.7
    )

async def _generate_audio(text):
    communicate = edge_tts.Communicate(text, 'zh-CN-XiaoxiaoNeural')
    temp_file = os.path.join(os.path.dirname(__file__), 'temp_audio.mp3')
    await communicate.save(temp_file)
    with open(temp_file, 'rb') as f:
        audio_data = f.read()
    os.remove(temp_file)
    return audio_data

def generate_audio(text):
    return asyncio.run(_generate_audio(text))

st.markdown("""
    <div style="text-align: center; margin-bottom: 30px;">
        <h1 style="color: #1e40af; font-size: 32px; margin-bottom: 5px;">CardioAI 语音健康顾问</h1>
        <p style="color: #64748b; font-size: 14px;">AI驱动的健康问答与语音播报</p>
    </div>
""", unsafe_allow_html=True)

if not api_key or api_key == 'your_api_key_here':
    st.error('❌ 请在 .env 文件中配置 DASHSCOPE_API_KEY')
    st.stop()

llm = init_llm()

question = st.text_input('', placeholder='高血压患者饮食上需要注意什么？', label_visibility='collapsed')

if st.button('询问', type='primary', use_container_width=True):
    with st.spinner('正在思考...'):
        system_prompt = "你是一位专业的心血管健康顾问，擅长解答关于心血管疾病预防、治疗、日常护理等方面的问题。请用简洁、专业、易懂的语言回答。"
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question}
        ]
        
        st.markdown("---")
        
        response_box = st.empty()
        response_box.markdown("""
            <div style="background-color: #eff6ff; padding: 25px; border-radius: 12px;">
                <h3 style="color: #1e40af; margin-bottom: 15px;">👨‍⚕️ 顾问解答：</h3>
                <div style="color: #1e3a8a; font-size: 15px; line-height: 1.8;">
                    <span style="color: #64748b;">正在生成回答...</span>
                </div>
            </div>
        """, unsafe_allow_html=True)
        
        full_text = ""
        for chunk in llm.stream(messages):
            full_text += chunk.content
            response_box.markdown(f"""
                <div style="background-color: #eff6ff; padding: 25px; border-radius: 12px;">
                    <h3 style="color: #1e40af; margin-bottom: 15px;">👨‍⚕️ 顾问解答：</h3>
                    <div style="color: #1e3a8a; font-size: 15px; line-height: 1.8;">
                        {full_text.replace('\n', '<br>')}
                        <span style="animation: blink 1s infinite;">▌</span>
                    </div>
                </div>
            """, unsafe_allow_html=True)
        
        response_box.markdown(f"""
            <div style="background-color: #eff6ff; padding: 25px; border-radius: 12px;">
                <h3 style="color: #1e40af; margin-bottom: 15px;">👨‍⚕️ 顾问解答：</h3>
                <div style="color: #1e3a8a; font-size: 15px; line-height: 1.8;">
                    {full_text.replace('\n', '<br>')}
                </div>
            </div>
        """, unsafe_allow_html=True)
        
        with st.spinner('正在生成语音...'):
            audio_data = generate_audio(full_text)
            st.audio(audio_data, format='audio/mp3')
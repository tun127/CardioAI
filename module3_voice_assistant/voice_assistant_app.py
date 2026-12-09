from flask import Flask, request, jsonify, render_template
from langchain_openai import ChatOpenAI
from dashscope.audio.tts_v2 import SpeechSynthesizer, AudioFormat
import base64
import os
from dotenv import load_dotenv

app = Flask(__name__)

ENV_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), '.env')
load_dotenv(ENV_PATH)

api_key = os.getenv('DASHSCOPE_API_KEY')

if not api_key or api_key == 'your_api_key_here':
    print("警告: DASHSCOPE_API_KEY 未配置，请在 .env 文件中设置")

llm = ChatOpenAI(
    model="qwen-plus",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    api_key=api_key,
    temperature=0.7
)

@app.route('/')
def index():
    return render_template('voice_index.html')

@app.route('/ask_question', methods=['POST'])
def ask_question():
    try:
        data = request.get_json()
        question = data.get('question', '')
        
        if not question:
            return jsonify({'error': '请输入问题'}), 400
        
        print(f"收到问题: {question}")
        
        system_prompt = "你是一位专业的心血管健康顾问，擅长解答关于心血管疾病预防、治疗、日常护理等方面的问题。请用简洁、专业、易懂的语言回答。"
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question}
        ]
        
        print("调用大模型...")
        response = llm.invoke(messages)
        text_answer = response.content
        
        print(f"大模型回答: {text_answer}")
        
        print("调用 CosyVoice 语音合成...")
        synthesizer = SpeechSynthesizer(api_key=api_key)
        
        result = synthesizer.call(
            model='cosyvoice-v2',
            text=text_answer,
            voice='longxiaochun_v2',
            audio_format=AudioFormat.MP3_22050HZ_MONO_256KBPS
        )
        
        audio_base64 = base64.b64encode(result.audio).decode('utf-8')
        
        print("语音合成完成")
        
        return jsonify({
            'text_answer': text_answer,
            'audio_base64': audio_base64
        })
    
    except Exception as e:
        print(f"错误: {str(e)}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("=== VoiceDoc - AI心血管健康语音顾问 ===")
    print("服务启动中...")
    print("访问地址: http://localhost:5001")
    app.run(host='0.0.0.0', port=5001, debug=True)
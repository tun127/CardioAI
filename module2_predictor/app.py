from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import os

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'cardio_predictor_model.pkl')

try:
    model = joblib.load(MODEL_PATH)
    print(f"模型加载成功: {MODEL_PATH}")
except FileNotFoundError:
    model = None
    print(f"警告: 模型文件未找到，请先运行 train_and_save.py")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict_cardio', methods=['POST'])
def predict_cardio():
    if model is None:
        return jsonify({'error': '模型未加载，请先运行 train_and_save.py'}), 500
    
    try:
        data = request.get_json()
        
        required_features = ['age', 'gender', 'height', 'weight', 'ap_hi', 'ap_lo', 
                           'cholesterol', 'gluc', 'smoke', 'alco', 'active']
        
        for feature in required_features:
            if feature not in data:
                return jsonify({'error': f'缺少必要字段: {feature}'}), 400
        
        input_data = pd.DataFrame([data])
        
        if input_data['age'].iloc[0] > 200:
            input_data['age_years'] = (input_data['age'] / 365).astype(int)
        else:
            input_data['age_years'] = input_data['age'].astype(int)
        
        input_data['bmi'] = input_data['weight'] / ((input_data['height'] / 100) ** 2)
        
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]
        
        return jsonify({
            'probability': float(probability),
            'prediction': int(prediction),
            'message': '心血管疾病风险高' if prediction == 1 else '心血管疾病风险低'
        })
    
    except Exception as e:
        print(f"预测错误: {str(e)}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("=== CardioAI - 心血管风险预测API ===")
    print("服务启动中...")
    print("访问地址: http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=True)
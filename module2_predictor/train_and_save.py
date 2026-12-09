import pandas as pd
import numpy as np
import os
import joblib
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', '心血管疾病.xlsx')
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'cardio_predictor_model.pkl')

def load_and_clean_data():
    try:
        df = pd.read_excel(DATA_PATH, engine='openpyxl')
    except FileNotFoundError:
        print(f"错误: 数据文件未找到: {DATA_PATH}")
        print("请从 https://tianchi.aliyun.com/dataset/212054 下载数据集")
        return pd.DataFrame()
    
    if 'age' in df.columns:
        if df['age'].max() > 200:
            df['age_years'] = (df['age'] / 365).astype(int)
        else:
            df['age_years'] = df['age'].astype(int)
    
    df['bmi'] = df['weight'] / ((df['height'] / 100) ** 2)
    
    df = df[df['ap_lo'] < df['ap_hi']]
    df = df[(df['ap_hi'] >= 90) & (df['ap_hi'] <= 250)]
    df = df[(df['ap_lo'] >= 60) & (df['ap_lo'] <= 150)]
    
    df = df.drop(['id', 'age'], axis=1, errors='ignore')
    
    return df

def main():
    print("=== CardioAI - 模型训练与保存 ===")
    print("加载数据...")
    
    df = load_and_clean_data()
    
    if df.empty:
        print("数据加载失败，退出程序")
        return
    
    print(f"数据加载成功，样本数: {len(df)}")
    
    X = df.drop('cardio', axis=1)
    y = df['cardio']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f"训练集: {len(X_train)} 样本")
    print(f"测试集: {len(X_test)} 样本")
    
    numerical_features = ['age_years', 'height', 'weight', 'ap_hi', 'ap_lo', 'bmi']
    categorical_features = ['gender', 'cholesterol', 'gluc', 'smoke', 'alco', 'active']
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),
            ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_features)
        ]
    )
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42,
            use_label_encoder=False,
            eval_metric='logloss'
        ))
    ])
    
    print("开始训练模型...")
    pipeline.fit(X_train, y_train)
    
    print("模型训练完成，评估性能...")
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"准确率: {accuracy:.4f}")
    print("\n分类报告:")
    print(classification_report(y_test, y_pred))
    
    print(f"\n保存模型到: {MODEL_PATH}")
    joblib.dump(pipeline, MODEL_PATH)
    print("模型保存成功！")
    
    print("\n=== 模型训练完成 ===")

if __name__ == '__main__':
    main()
# CardioAI · 心血管疾病智能辅助系统

基于 Streamlit 的多页应用，把心血管疾病的「数据探索 → 风险评估 → 语音问诊」串成一条完整链路。

## 三个模块

| 模块 | 内容 |
| --- | --- |
| 交互式仪表盘 | 读取 Excel 数据集，按年龄、BMI、生活方式等维度做 Plotly 可视化，实时统计筛选后的记录数与风险率 |
| 风险预测 | XGBoost 分类流水线（标准化 + 独热编码 + `XGBClassifier`），训练结果用 joblib 落盘，页面直接加载推理 |
| AI 语音顾问 | LangChain `ChatOpenAI` 对接 DashScope `qwen-plus`，配合 `edge-tts` 做语音合成，支持语音形式的健康咨询 |

## 技术栈

Python、Streamlit、scikit-learn、XGBoost、pandas、Plotly、LangChain、DashScope、edge-tts

## 目录结构

```
CardioAI/
├── app.py                          # 多页导航入口（st.navigation）
├── module1_dashboard/
│   ├── cardio_dashboard.py
│   └── streamlit_page.py           # 数据筛选、指标卡、年龄/BMI 图表
├── module2_predictor/
│   ├── streamlit_page.py           # 预测表单与结果展示
│   ├── train_and_save.py           # 训练并保存模型
│   ├── cardio_predictor_model.pkl  # 已训练好的模型
│   └── templates/index.html        # Flask 备用入口页面
├── module3_voice_assistant/
│   ├── streamlit_page.py
│   ├── voice_assistant_app.py      # LLM + TTS 对话逻辑
│   └── templates/voice_index.html
├── data/心血管疾病.xlsx
└── requirements.txt
```

## 快速开始

```bash
pip install -r requirements.txt
pip install edge-tts      # requirements.txt 中未包含，语音合成模块需要
```

复制 `.env.example` 为 `.env` 并填入 `DASHSCOPE_API_KEY`，然后启动：

```bash
streamlit run app.py
```

需要重新训练模型时：

```bash
python module2_predictor/train_and_save.py
```

## 说明

- 仓库不含 `.env`；模型文件已随仓库提供，无需先训练即可体验预测模块。
- 预测模块依赖 `scikit-learn` 与 `xgboost`，版本差异较大时建议用虚拟环境。
- 语音模块依赖 DashScope 在线服务，无 Key 时该模块不可用，其余两个模块不受影响。

# basketball_ai_analyzer

`basketball_ai_analyzer` 是一个面向高校篮球教学场景的 Streamlit 网页应用。学生可以上传投篮动作视频，系统会基于 OpenCV 和 MediaPipe 提取人体关键点，生成 AI 动作分析结果、评分、阶段分析、骨骼标注回放和个性化训练建议。教师可以查看全班投篮评分排名，用于课堂测试和课后训练管理。

## 功能概览

- 学生信息录入：姓名、性别、班级、学号
- 模式切换：课堂测试模式、课后训练模式
- 视频上传：仅支持 `mp4`，默认限制 100MB
- 姿态分析：提取投篮相关关键点，计算肘角、膝角、手腕上升距离、重心变化
- 可视化结果：骨骼标注回放、角度变化折线图、出手前/中/后阶段分析
- 评分体系：肘部角度、膝关节发力、出手高度、重心稳定四项综合评分
- 数据留存：每次分析结果自动保存为 `data/analysis_records.csv`
- 教师视图：按班级查看全班学生投篮评分排名和历史记录摘要

## 项目结构

```text
basketball_ai_analyzer/
├── app.py
├── analyze_shooting.py
├── requirements.txt
├── README.md
├── .gitignore
└── models/
```

## 本地运行方法

1. 进入项目目录：

```bash
cd basketball_ai_analyzer
```

2. 安装依赖：

```bash
pip install -r requirements.txt
```

3. 启动应用：

```bash
streamlit run app.py
```

4. 打开浏览器访问本地地址，例如：

```text
http://localhost:8501
```

## Streamlit Community Cloud 部署步骤

1. 将项目推送到 GitHub 仓库。
2. 登录 [Streamlit Community Cloud](https://share.streamlit.io/)。
3. 点击 `Create app`。
4. 选择你的 GitHub 仓库。
5. `Branch` 选择 `main`。
6. `Main file path` 填写：

```text
basketball_ai_analyzer/app.py
```

7. 点击 `Deploy`，等待安装依赖和应用启动。

## 学生使用流程

1. 打开教师或学校提供的 Streamlit 网页链接。
2. 在“学生动作分析”页填写姓名、性别、班级和学号。
3. 选择模式：
   - `课堂测试模式`：适合课堂统一测试
   - `课后训练模式`：适合个人复盘与持续训练
4. 上传 `mp4` 投篮动作视频。
5. 点击“开始分析”。
6. 查看以下结果：
   - 总评分和分项得分
   - 骨骼与角度标注回放
   - 角度变化折线图
   - 出手前 / 出手中 / 出手后阶段分析
   - 个性化训练建议

## 云端运行说明

- 应用不依赖本地绝对路径，使用相对路径和 `tempfile` 处理上传视频。
- 上传视频会先写入临时目录，再由 OpenCV 逐帧分析。
- CSV 结果默认保存在 `data/analysis_records.csv`。
- 在 Streamlit Community Cloud 上，文件系统是临时性的；如果应用重启或重新部署，云端 CSV 可能被清空。正式教学环境建议后续接入数据库或云存储。

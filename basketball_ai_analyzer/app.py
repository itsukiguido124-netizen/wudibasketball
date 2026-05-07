from __future__ import annotations

import tempfile
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from analyze_shooting import (
    analyze_phases,
    generate_personalized_plan,
    metric_value_for_csv,
    score_shooting_form,
    serialize_plan,
)


POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/"
    "float16/latest/pose_landmarker_heavy.task"
)
POSE_MODEL_PATH = Path(__file__).parent / "models" / "pose_landmarker_heavy.task"
DATA_DIR = Path(__file__).parent / "data"
CSV_PATH = DATA_DIR / "analysis_records.csv"
MAX_UPLOAD_MB = 100
ALLOWED_SUFFIXES = {".mp4"}

SKELETON_CONNECTIONS = [
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (11, 23),
    (12, 24),
    (23, 24),
    (23, 25),
    (25, 27),
    (24, 26),
    (26, 28),
]


def get_side_landmarks(side: str) -> dict[str, Any]:
    """根据侧别返回肩、肘、腕、髋、膝、踝关键点索引。"""
    if side == "left":
        return {
            "shoulder": mp.tasks.vision.PoseLandmark.LEFT_SHOULDER,
            "elbow": mp.tasks.vision.PoseLandmark.LEFT_ELBOW,
            "wrist": mp.tasks.vision.PoseLandmark.LEFT_WRIST,
            "hip": mp.tasks.vision.PoseLandmark.LEFT_HIP,
            "knee": mp.tasks.vision.PoseLandmark.LEFT_KNEE,
            "ankle": mp.tasks.vision.PoseLandmark.LEFT_ANKLE,
            "other_shoulder": mp.tasks.vision.PoseLandmark.RIGHT_SHOULDER,
            "other_hip": mp.tasks.vision.PoseLandmark.RIGHT_HIP,
            "label": "左侧",
            "display": "左手",
        }
    return {
        "shoulder": mp.tasks.vision.PoseLandmark.RIGHT_SHOULDER,
        "elbow": mp.tasks.vision.PoseLandmark.RIGHT_ELBOW,
        "wrist": mp.tasks.vision.PoseLandmark.RIGHT_WRIST,
        "hip": mp.tasks.vision.PoseLandmark.RIGHT_HIP,
        "knee": mp.tasks.vision.PoseLandmark.RIGHT_KNEE,
        "ankle": mp.tasks.vision.PoseLandmark.RIGHT_ANKLE,
        "other_shoulder": mp.tasks.vision.PoseLandmark.LEFT_SHOULDER,
        "other_hip": mp.tasks.vision.PoseLandmark.LEFT_HIP,
        "label": "右侧",
        "display": "右手",
    }


def ensure_pose_model() -> Path:
    """确保本地存在 Pose Landmarker 模型，不存在时自动下载。"""
    if POSE_MODEL_PATH.exists():
        return POSE_MODEL_PATH
    POSE_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(POSE_MODEL_URL, POSE_MODEL_PATH)
    return POSE_MODEL_PATH


def ensure_data_storage() -> None:
    """确保数据目录存在。"""
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def validate_uploaded_file(uploaded_file) -> str | None:
    """校验上传视频的格式和大小。"""
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        return "当前仅支持上传 mp4 格式视频。"

    size_mb = uploaded_file.size / (1024 * 1024)
    if size_mb > MAX_UPLOAD_MB:
        return f"视频大小不能超过 {MAX_UPLOAD_MB} MB。当前文件约为 {size_mb:.1f} MB。"

    return None


def calculate_angle(point_a: np.ndarray, point_b: np.ndarray, point_c: np.ndarray) -> float:
    """计算以 point_b 为顶点的夹角，返回角度值。"""
    ba = point_a - point_b
    bc = point_c - point_b
    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
    cosine = np.clip(cosine, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def landmark_valid(landmarks: list[Any], indexes: list[int], threshold: float = 0.1) -> bool:
    """判断一组关键点是否可用。"""
    for index in indexes:
        landmark = landmarks[index]
        if not (np.isfinite(landmark.x) and np.isfinite(landmark.y)):
            return False
        if landmark.x < -0.2 or landmark.x > 1.2 or landmark.y < -0.2 or landmark.y > 1.2:
            return False
        visibility = getattr(landmark, "visibility", None)
        presence = getattr(landmark, "presence", None)
        if visibility is not None and visibility < threshold:
            return False
        if presence is not None and presence < threshold:
            return False
    return True


def get_point(landmarks: list[Any], index: int, frame_width: int, frame_height: int) -> np.ndarray:
    """将归一化关键点坐标转换为像素坐标。"""
    landmark = landmarks[index]
    return np.array([landmark.x * frame_width, landmark.y * frame_height], dtype=np.float32)


def create_pose_landmarker():
    """创建 MediaPipe Pose Landmarker（VIDEO 模式）。"""
    model_path = ensure_pose_model()
    base_options = mp.tasks.BaseOptions(model_asset_path=str(model_path))
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp.tasks.vision.PoseLandmarker.create_from_options(options)


def choose_side_auto(video_path: Path) -> str:
    """自动选择可用关键点更多的一侧。"""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return "right"

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    left_cfg = get_side_landmarks("left")
    right_cfg = get_side_landmarks("right")
    left_count = 0
    right_count = 0
    frame_count = 0

    with create_pose_landmarker() as landmarker:
        while True:
            success, frame = cap.read()
            if not success:
                break
            frame_count += 1
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = int((frame_count / fps) * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)
            if not result.pose_landmarks:
                continue
            landmarks = result.pose_landmarks[0]

            left_required = [
                left_cfg["shoulder"],
                left_cfg["elbow"],
                left_cfg["wrist"],
                left_cfg["hip"],
                left_cfg["knee"],
                left_cfg["ankle"],
            ]
            right_required = [
                right_cfg["shoulder"],
                right_cfg["elbow"],
                right_cfg["wrist"],
                right_cfg["hip"],
                right_cfg["knee"],
                right_cfg["ankle"],
            ]
            if landmark_valid(landmarks, left_required, threshold=0.1):
                left_count += 1
            if landmark_valid(landmarks, right_required, threshold=0.1):
                right_count += 1
            if frame_count >= 240:
                break

    cap.release()
    return "left" if left_count > right_count else "right"


def draw_skeleton(frame: np.ndarray, landmarks: list[Any], width: int, height: int) -> None:
    """在视频帧上绘制人体骨骼点和连线。"""
    points: dict[int, tuple[int, int]] = {}
    for index, landmark in enumerate(landmarks):
        if np.isfinite(landmark.x) and np.isfinite(landmark.y):
            x = int(landmark.x * width)
            y = int(landmark.y * height)
            points[index] = (x, y)

    for start_idx, end_idx in SKELETON_CONNECTIONS:
        if start_idx in points and end_idx in points:
            cv2.line(frame, points[start_idx], points[end_idx], (80, 200, 120), 2)

    for point in points.values():
        cv2.circle(frame, point, 4, (30, 30, 255), -1)


def draw_angle_label(frame: np.ndarray, point: np.ndarray, angle: float, label: str) -> None:
    """在关节点附近绘制实时角度。"""
    x = int(point[0]) + 10
    y = int(point[1]) - 10
    text = f"{label}: {angle:.1f}"
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 120, 255), 1, cv2.LINE_AA)


def create_output_gif_path(source_name: str) -> Path:
    """生成标注动画 GIF 输出路径。"""
    temp_dir = Path(tempfile.mkdtemp())
    output_name = f"annotated_{Path(source_name).stem}.gif"
    return temp_dir / output_name


def build_annotated_gif(frames: list[np.ndarray], fps: int, output_path: Path) -> Path | None:
    """将抽样后的标注帧保存为浏览器兼容的 GIF。"""
    if not frames:
        return None

    pil_frames = [Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)) for frame in frames]
    duration_ms = max(40, int(1000 / max(fps, 1)))
    pil_frames[0].save(
        output_path,
        save_all=True,
        append_images=pil_frames[1:],
        optimize=False,
        duration=duration_ms,
        loop=0,
    )
    return output_path


def analyze_video(video_path: Path, shooting_side: str = "right") -> dict[str, Any]:
    """逐帧分析视频，输出指标、折线图数据和骨骼标注动画。"""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("无法读取视频文件，请确认上传的是有效 mp4 视频。")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720

    side_cfg = get_side_landmarks(shooting_side)
    shoulder_idx = side_cfg["shoulder"]
    elbow_idx = side_cfg["elbow"]
    wrist_idx = side_cfg["wrist"]
    hip_idx = side_cfg["hip"]
    knee_idx = side_cfg["knee"]
    ankle_idx = side_cfg["ankle"]
    other_shoulder_idx = side_cfg["other_shoulder"]
    other_hip_idx = side_cfg["other_hip"]
    required_indexes = [shoulder_idx, elbow_idx, wrist_idx, hip_idx]

    frame_count = 0
    detected_frames = 0
    valid_frames = 0
    elbow_angles: list[float] = []
    knee_angles: list[float] = []
    knee_angles_valid: list[float] = []
    wrist_y_positions: list[float] = []
    center_y_positions: list[float] = []
    center_x_positions: list[float] = []
    lower_body_valid_frames = 0
    lower_body_structural_frames = 0
    valid_frame_indexes: list[int] = []
    gif_frames: list[np.ndarray] = []
    gif_sample_step = max(1, int(round(fps / 8)))

    with create_pose_landmarker() as landmarker:
        while True:
            success, frame = cap.read()
            if not success:
                break

            frame_count += 1
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = int((frame_count / fps) * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            annotated_frame = frame.copy()
            if not result.pose_landmarks:
                if frame_count % gif_sample_step == 0 and len(gif_frames) < 180:
                    gif_frames.append(annotated_frame)
                continue

            detected_frames += 1
            landmarks = result.pose_landmarks[0]
            draw_skeleton(annotated_frame, landmarks, frame_width, frame_height)

            if not landmark_valid(landmarks, required_indexes, threshold=0.1):
                if frame_count % gif_sample_step == 0 and len(gif_frames) < 180:
                    gif_frames.append(annotated_frame)
                continue

            side_shoulder = get_point(landmarks, shoulder_idx, frame_width, frame_height)
            side_elbow = get_point(landmarks, elbow_idx, frame_width, frame_height)
            side_wrist = get_point(landmarks, wrist_idx, frame_width, frame_height)
            side_hip = get_point(landmarks, hip_idx, frame_width, frame_height)

            elbow_angle = calculate_angle(side_shoulder, side_elbow, side_wrist)
            elbow_angles.append(elbow_angle)
            wrist_y_positions.append(float(side_wrist[1]))
            valid_frame_indexes.append(valid_frames)
            draw_angle_label(annotated_frame, side_elbow, elbow_angle, f"{side_cfg['label']}肘")

            if landmark_valid(landmarks, [hip_idx, knee_idx, ankle_idx], threshold=0.2):
                side_knee = get_point(landmarks, knee_idx, frame_width, frame_height)
                side_ankle = get_point(landmarks, ankle_idx, frame_width, frame_height)
                knee_angle = calculate_angle(side_hip, side_knee, side_ankle)
                knee_angles.append(knee_angle)
                knee_angles_valid.append(knee_angle)
                lower_body_valid_frames += 1
                angle_plausible = 35.0 <= knee_angle <= 175.0
                order_plausible = side_hip[1] < side_knee[1] < side_ankle[1]
                if angle_plausible and order_plausible:
                    lower_body_structural_frames += 1
                draw_angle_label(annotated_frame, side_knee, knee_angle, f"{side_cfg['label']}膝")
            else:
                knee_angles.append(float("nan"))

            center_points = [side_shoulder, side_hip]
            if landmark_valid(landmarks, [other_shoulder_idx, other_hip_idx], threshold=0.05):
                center_points.append(get_point(landmarks, other_shoulder_idx, frame_width, frame_height))
                center_points.append(get_point(landmarks, other_hip_idx, frame_width, frame_height))
            center_y_positions.append(float(np.mean([point[1] for point in center_points])))
            center_x_positions.append(float(np.mean([point[0] for point in center_points])))

            if frame_count % gif_sample_step == 0 and len(gif_frames) < 180:
                gif_frames.append(annotated_frame)
            valid_frames += 1

    cap.release()

    if valid_frames == 0:
        return {
            "frame_count": frame_count,
            "detected_frames": detected_frames,
            "valid_frames": 0,
            "error": "未检测到足够清晰的人体关键点，请上传正面或侧面清晰的投篮视频。",
        }

    gif_output_path = build_annotated_gif(
        frames=gif_frames,
        fps=max(4, min(12, int(round(fps / gif_sample_step)))),
        output_path=create_output_gif_path(Path(video_path).name),
    )

    metrics = {
        "shooting_side": shooting_side,
        "shooting_side_label": side_cfg["label"],
        "shooting_hand_label": side_cfg["display"],
        "frame_count": frame_count,
        "detected_frames": detected_frames,
        "valid_frames": valid_frames,
        "frame_height": float(frame_height),
        "avg_elbow_angle": float(np.mean(elbow_angles)),
        "max_elbow_angle": float(np.max(elbow_angles)),
        "min_elbow_angle": float(np.min(elbow_angles)),
        "avg_knee_angle": float(np.mean(knee_angles_valid)) if knee_angles_valid else float("nan"),
        "max_knee_angle": float(np.max(knee_angles_valid)) if knee_angles_valid else float("nan"),
        "min_knee_angle": float(np.min(knee_angles_valid)) if knee_angles_valid else float("nan"),
        "knee_range": float(np.max(knee_angles_valid) - np.min(knee_angles_valid)) if knee_angles_valid else 0.0,
        "wrist_highest_y": float(min(wrist_y_positions)),
        "wrist_rise_px": float(max(wrist_y_positions) - min(wrist_y_positions)),
        "center_change_vertical": float(max(center_y_positions) - min(center_y_positions)),
        "center_change_horizontal": float(max(center_x_positions) - min(center_x_positions)),
        "lower_body_valid_ratio": float(lower_body_valid_frames / max(valid_frames, 1)),
        "lower_body_structural_ratio": float(lower_body_structural_frames / max(valid_frames, 1)),
        "annotated_gif_path": str(gif_output_path) if gif_output_path else "",
        "frame_series": {
            "frame_index": valid_frame_indexes,
            "elbow_angles": elbow_angles,
            "knee_angles": knee_angles,
            "wrist_y": wrist_y_positions,
            "center_x": center_x_positions,
        },
    }
    metrics["score"], metrics["score_breakdown"], metrics["suggestions"] = score_shooting_form(metrics)
    metrics["phases"] = analyze_phases(metrics["frame_series"])
    return metrics


def save_uploaded_video(uploaded_file) -> Path:
    """将上传视频写入临时目录，供 OpenCV 读取。"""
    temp_dir = tempfile.mkdtemp()
    temp_path = Path(temp_dir) / uploaded_file.name
    temp_path.write_bytes(uploaded_file.getbuffer())
    return temp_path


def format_angle(value: Any) -> str:
    """将角度格式化为字符串，缺失时返回未评估。"""
    if value is None:
        return "未评估"
    if isinstance(value, float) and np.isnan(value):
        return "未评估"
    return f"{float(value):.1f}°"


def save_result_to_csv(student_info: dict[str, str], mode: str, metrics: dict[str, Any], training_plan: list[str]) -> None:
    """将本次分析结果保存为 CSV。"""
    ensure_data_storage()
    row = {
        "分析时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "模式": mode,
        "学生姓名": student_info["name"],
        "性别": student_info["gender"],
        "班级": student_info["class_name"],
        "学号": student_info["student_id"],
        "分析侧别": metrics.get("shooting_side_label", ""),
        "总评分": metrics.get("score", 0),
        "肘部角度得分": metrics["score_breakdown"].get("肘部角度得分", 0),
        "膝关节发力得分": metrics["score_breakdown"].get("膝关节发力得分", 0),
        "出手高度得分": metrics["score_breakdown"].get("出手高度得分", 0),
        "重心稳定得分": metrics["score_breakdown"].get("重心稳定得分", 0),
        "最小肘角": metric_value_for_csv(metrics.get("min_elbow_angle")),
        "膝屈伸幅度": metric_value_for_csv(metrics.get("knee_range")),
        "手腕上升距离": metric_value_for_csv(metrics.get("wrist_rise_px")),
        "身体上下重心变化": metric_value_for_csv(metrics.get("center_change_vertical")),
        "身体左右晃动": metric_value_for_csv(metrics.get("center_change_horizontal")),
        "有效识别帧": metrics.get("valid_frames", 0),
        "个性化训练建议": serialize_plan(training_plan),
    }

    row_df = pd.DataFrame([row])
    if CSV_PATH.exists():
        row_df.to_csv(CSV_PATH, mode="a", header=False, index=False, encoding="utf-8-sig")
    else:
        row_df.to_csv(CSV_PATH, index=False, encoding="utf-8-sig")


def load_records() -> pd.DataFrame:
    """读取历史分析记录。"""
    if not CSV_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(CSV_PATH, encoding="utf-8-sig")


def render_metrics(metrics: dict[str, Any], training_plan: list[str], mode: str) -> None:
    """展示分析指标、评分、图表、阶段建议和个性化训练方案。"""
    side_label = metrics.get("shooting_side_label", "右侧")

    st.subheader("分析结果")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("投篮动作评分", f"{metrics['score']} / 100")
    col2.metric("有效识别帧", f"{metrics['valid_frames']} / {metrics['frame_count']}")
    col3.metric("身体左右晃动", f"{metrics['center_change_horizontal']:.1f} px")
    col4.metric("当前模式", mode)

    st.caption(f"检测到人体的帧数：{metrics['detected_frames']}")
    st.caption(f"分析侧别：{side_label}，按 {metrics.get('shooting_hand_label', '右手')} 逻辑评分")
    st.caption(f"下肢关键点有效率：{metrics.get('lower_body_valid_ratio', 0.0) * 100:.1f}%")
    st.caption(f"下肢几何可信率：{metrics.get('lower_body_structural_ratio', 0.0) * 100:.1f}%")

    st.write("#### 评分构成")
    st.table(
        {
            "评分项": list(metrics["score_breakdown"].keys()),
            "分数": [f"{value} / 25" for value in metrics["score_breakdown"].values()],
        }
    )

    st.write("#### 关键动作指标")
    st.table(
        {
            "指标": [
                f"{side_label}肘最小角度（越接近90°越好）",
                f"{side_label}膝屈伸幅度",
                "手腕上升距离",
                "身体上下重心变化",
                "身体左右晃动",
            ],
            "数值": [
                format_angle(metrics["min_elbow_angle"]),
                format_angle(metrics["knee_range"]),
                f"{metrics['wrist_rise_px']:.1f} px",
                f"{metrics['center_change_vertical']:.1f} px",
                f"{metrics['center_change_horizontal']:.1f} px",
            ],
        }
    )

    st.write("#### 角度变化折线图")
    chart_df = pd.DataFrame(
        {
            "帧序号": metrics["frame_series"]["frame_index"],
            "肘部角度": metrics["frame_series"]["elbow_angles"],
            "膝部角度": metrics["frame_series"]["knee_angles"],
        }
    ).set_index("帧序号")
    st.line_chart(chart_df)

    st.write("#### 阶段分析")
    for stage_name in ["出手前", "出手中", "出手后"]:
        st.write(f"- {metrics['phases'][stage_name]}")

    st.write("#### 技术建议")
    for suggestion in metrics["suggestions"]:
        st.write(f"- {suggestion}")

    st.write("#### 个性化训练建议")
    for item in training_plan:
        st.write(f"- {item}")


def render_ranking_board(records: pd.DataFrame) -> None:
    """展示教师端全班投篮评分排名。"""
    st.subheader("教师班级排名")
    if records.empty:
        st.info("当前还没有历史记录，先完成一次学生分析后这里会自动生成排名。")
        return

    class_options = ["全部班级"] + sorted(records["班级"].dropna().astype(str).unique().tolist())
    selected_class = st.selectbox("查看班级", class_options, index=0)
    filtered = records.copy()
    if selected_class != "全部班级":
        filtered = filtered[filtered["班级"].astype(str) == selected_class]

    if filtered.empty:
        st.info("当前筛选条件下还没有记录。")
        return

    ranking_df = (
        filtered.groupby(["班级", "学生姓名", "学号"], as_index=False)
        .agg(
            平均评分=("总评分", "mean"),
            最高评分=("总评分", "max"),
            分析次数=("总评分", "count"),
            最近模式=("模式", "last"),
            最近建议=("个性化训练建议", "last"),
        )
        .sort_values(["平均评分", "最高评分"], ascending=[False, False])
        .reset_index(drop=True)
    )
    ranking_df.insert(0, "排名", np.arange(1, len(ranking_df) + 1))
    ranking_df["平均评分"] = ranking_df["平均评分"].round(1)
    st.dataframe(ranking_df, use_container_width=True, hide_index=True)

    top_student = ranking_df.iloc[0]
    st.caption(f"当前榜首：{top_student['学生姓名']}（{top_student['班级']}），平均评分 {top_student['平均评分']} 分。")


def main() -> None:
    st.set_page_config(page_title="高校篮球教学辅助系统", page_icon="🏀", layout="wide")
    st.title("高校篮球教学辅助系统")
    st.caption("支持课堂测试、课后训练、学生档案记录、班级排名与个性化训练建议。")

    tab_analyze, tab_ranking = st.tabs(["学生动作分析", "教师查看排名"])

    with tab_analyze:
        mode = st.radio("选择使用模式", ["课堂测试模式", "课后训练模式"], horizontal=True)
        info_col1, info_col2 = st.columns(2)
        with info_col1:
            student_name = st.text_input("学生姓名")
            gender = st.selectbox("性别", ["男", "女"])
            class_name = st.text_input("班级")
        with info_col2:
            student_id = st.text_input("学号")
            handedness = st.radio("惯用手", ["右手", "左手", "自动识别"], horizontal=True)

        uploaded_file = st.file_uploader("上传投篮视频（仅支持 mp4，最大 100MB）", type=["mp4"])
        if mode == "课堂测试模式":
            st.info("课堂测试模式：适合快速测试与班级横向比较，会突出评分与排名。")
        else:
            st.info("课后训练模式：适合个体复盘，会突出阶段分析与个性化训练建议。")

        if uploaded_file:
            file_error = validate_uploaded_file(uploaded_file)
            if file_error:
                st.error(file_error)
                return

            preview_col1, preview_col2 = st.columns(2)
            with preview_col1:
                st.write("原始视频")
                st.video(uploaded_file)

            if st.button("开始分析", type="primary"):
                if not all([student_name.strip(), class_name.strip(), student_id.strip()]):
                    st.warning("请先完整填写学生姓名、班级和学号。")
                else:
                    student_info = {
                        "name": student_name.strip(),
                        "gender": gender,
                        "class_name": class_name.strip(),
                        "student_id": student_id.strip(),
                    }
                    video_path = save_uploaded_video(uploaded_file)
                    with st.spinner("正在分析视频，请稍候..."):
                        try:
                            if handedness == "左手":
                                shooting_side = "left"
                            elif handedness == "自动识别":
                                shooting_side = choose_side_auto(video_path)
                            else:
                                shooting_side = "right"
                            metrics = analyze_video(video_path, shooting_side=shooting_side)
                        except Exception as exc:
                            st.error(f"分析失败：{exc}")
                            return

                    if metrics.get("error"):
                        st.warning(metrics["error"])
                        st.write(
                            f"总帧数：{metrics['frame_count']}，检测到人体帧：{metrics.get('detected_frames', 0)}，有效识别帧：0"
                        )
                    else:
                        training_plan = generate_personalized_plan(student_info, metrics, mode)
                        save_result_to_csv(student_info, mode, metrics, training_plan)

                        with preview_col2:
                            st.write("骨骼与角度标注回放")
                            if metrics.get("annotated_gif_path"):
                                st.image(metrics["annotated_gif_path"])
                            else:
                                st.info("标注回放生成失败。")

                        render_metrics(metrics, training_plan, mode)
                        st.success("本次分析结果已保存到 CSV，可在教师查看排名页查看全班成绩。")

    with tab_ranking:
        records = load_records()
        render_ranking_board(records)


if __name__ == "__main__":
    main()

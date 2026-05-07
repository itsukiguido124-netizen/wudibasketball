from __future__ import annotations

import math
from typing import Any

import numpy as np


def clip_score(value: float, max_score: int = 25) -> int:
    """将分数限制在 0 到 max_score 之间。"""
    return int(max(0, min(max_score, round(value))))


def score_shooting_form(metrics: dict[str, Any]) -> tuple[int, dict[str, int], list[str]]:
    """总分=肘部角度+膝关节发力+出手高度+重心稳定。每项 25 分。"""
    side_label = metrics.get("shooting_side_label", "右侧")
    frame_height = max(float(metrics.get("frame_height", 1.0)), 1.0)
    lower_body_valid_ratio = float(metrics.get("lower_body_valid_ratio", 0.0))
    lower_body_structural_ratio = float(metrics.get("lower_body_structural_ratio", 0.0))

    elbow_target = 90.0
    elbow_error = abs(float(metrics["min_elbow_angle"]) - elbow_target)
    elbow_score = clip_score(25 - elbow_error / 3.0)

    if lower_body_valid_ratio < 0.65 or lower_body_structural_ratio < 0.45:
        knee_score = 12
        knee_note = "下半身入镜不足，膝关节得分按中性分处理。"
    else:
        knee_range = float(metrics.get("knee_range", 0.0))
        knee_score = clip_score(5 + knee_range / 2.5)
        knee_note = ""

    wrist_rise_ratio = float(metrics.get("wrist_rise_px", 0.0)) / frame_height
    wrist_score = clip_score(wrist_rise_ratio * 220)

    sway_ratio = float(metrics.get("center_change_horizontal", 0.0)) / frame_height
    stability_score = clip_score(25 - sway_ratio * 220)

    total_score = int(max(0, min(100, elbow_score + knee_score + wrist_score + stability_score)))
    breakdown = {
        "肘部角度得分": elbow_score,
        "膝关节发力得分": knee_score,
        "出手高度得分": wrist_score,
        "重心稳定得分": stability_score,
    }

    suggestions: list[str] = []
    if elbow_score < 18:
        suggestions.append(f"{side_label}肘角度与 90° 偏差较大，建议优化抬肘与出手连贯性。")
    else:
        suggestions.append(f"{side_label}肘角度控制较好。")

    if knee_note:
        suggestions.append(knee_note)
    elif knee_score < 18:
        suggestions.append("膝关节屈伸不够明显，建议增加下肢蓄力与伸展。")
    else:
        suggestions.append("膝关节屈伸幅度较好，下肢发力参与度不错。")

    if wrist_score < 18:
        suggestions.append("手腕上升轨迹不够明显，建议提升出手上举幅度。")
    else:
        suggestions.append("手腕上升轨迹清晰，出手高度表现较好。")

    if stability_score < 18:
        suggestions.append("身体左右晃动偏大，建议加强核心稳定，减少横向摆动。")
    else:
        suggestions.append("身体左右晃动较小，重心稳定性较好。")

    return total_score, breakdown, suggestions


def _safe_mean(values: list[float]) -> float | None:
    if not values:
        return None
    array = np.array(values, dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return None
    return float(np.mean(array))


def _build_stage_comment(
    stage_name: str,
    elbow_mean: float | None,
    knee_mean: float | None,
    wrist_rise: float,
    horizontal_sway: float,
) -> str:
    """根据阶段内指标生成中文描述。"""
    comments: list[str] = []

    if elbow_mean is not None:
        if elbow_mean > 145:
            comments.append("手臂伸展较开")
        elif elbow_mean > 105:
            comments.append("肘部开始向出手角度收拢")
        else:
            comments.append("肘部压缩较充分")

    if knee_mean is not None:
        if knee_mean < 120:
            comments.append("下肢有明显蓄力")
        elif knee_mean < 150:
            comments.append("下肢参与度中等")
        else:
            comments.append("下肢伸展偏多")

    if wrist_rise > 0:
        if wrist_rise > 50:
            comments.append("手腕抬升明显")
        elif wrist_rise > 20:
            comments.append("手腕持续上举")
        else:
            comments.append("手腕抬升较小")

    if horizontal_sway < 20:
        comments.append("身体横向稳定")
    elif horizontal_sway < 45:
        comments.append("身体有轻微横向晃动")
    else:
        comments.append("身体横向晃动偏大")

    if not comments:
        comments.append("该阶段有效关键点较少")

    return f"{stage_name}：{'，'.join(comments)}。"


def analyze_phases(frame_series: dict[str, list[float]]) -> dict[str, str]:
    """输出出手前、出手中、出手后的阶段分析。"""
    wrist_y = frame_series.get("wrist_y", [])
    elbow_angles = frame_series.get("elbow_angles", [])
    knee_angles = frame_series.get("knee_angles", [])
    center_x = frame_series.get("center_x", [])

    if len(wrist_y) < 6:
        return {
            "出手前": "出手前：有效帧不足，暂时无法稳定分析。",
            "出手中": "出手中：有效帧不足，暂时无法稳定分析。",
            "出手后": "出手后：有效帧不足，暂时无法稳定分析。",
        }

    peak_idx = int(np.argmin(wrist_y))
    window = max(2, len(wrist_y) // 12)
    during_start = max(0, peak_idx - window)
    during_end = min(len(wrist_y), peak_idx + window + 1)
    pre_end = max(1, during_start)
    post_start = min(len(wrist_y) - 1, during_end)

    stage_ranges = {
        "出手前": (0, pre_end),
        "出手中": (during_start, during_end),
        "出手后": (post_start, len(wrist_y)),
    }

    results: dict[str, str] = {}
    for stage_name, (start, end) in stage_ranges.items():
        start = max(0, start)
        end = max(start + 1, end)
        elbow_mean = _safe_mean(elbow_angles[start:end])
        knee_mean = _safe_mean(knee_angles[start:end])
        wrist_segment = wrist_y[start:end]
        center_segment = center_x[start:end]
        wrist_rise = float(max(wrist_segment) - min(wrist_segment)) if wrist_segment else 0.0
        sway = float(max(center_segment) - min(center_segment)) if center_segment else 0.0
        results[stage_name] = _build_stage_comment(stage_name, elbow_mean, knee_mean, wrist_rise, sway)

    return results


def generate_personalized_plan(
    student_info: dict[str, Any],
    metrics: dict[str, Any],
    mode: str,
) -> list[str]:
    """根据学生信息、得分和模式生成个性化训练建议。"""
    name = student_info.get("name", "该同学")
    breakdown = metrics.get("score_breakdown", {})
    total_score = int(metrics.get("score", 0))
    plan: list[str] = []

    if total_score >= 85:
        plan.append(f"{name} 当前投篮基础较稳定，训练重点转向动作一致性和比赛强度下的重复稳定。")
    elif total_score >= 70:
        plan.append(f"{name} 已具备基础投篮动作框架，建议优先提升薄弱项，减少出手波动。")
    else:
        plan.append(f"{name} 当前动作仍在建立阶段，建议先用慢节奏定点投篮巩固技术结构。")

    if breakdown.get("肘部角度得分", 0) < 18:
        plan.append("安排 3 组单手托球对墙推射练习，每组 12 次，重点感受抬肘和出手线路。")

    if breakdown.get("膝关节发力得分", 0) < 18:
        plan.append("安排 3 组无球屈膝到伸展投篮模仿，每组 10 次，强调下肢带动出手。")

    if breakdown.get("出手高度得分", 0) < 18:
        plan.append("安排 3 组近距离高弧线投篮，每组 10 球，强化手腕上举和随球动作。")

    if breakdown.get("重心稳定得分", 0) < 18:
        plan.append("安排 2 组核心稳定训练结合定点投篮，每组 8 球，减少身体横向晃动。")

    gender = student_info.get("gender", "")
    if gender == "女":
        plan.append("训练中注意在保证动作完整的前提下，逐步提升下肢发力与出手连贯性。")

    if mode == "课堂测试模式":
        plan.append("课堂测试模式下建议控制单次讲解在 1 分钟内，优先反馈最影响得分的 1 至 2 个问题。")
    else:
        plan.append("课后训练模式下建议连续记录 3 次训练结果，观察评分曲线是否稳定上升。")

    return plan


def serialize_plan(plan: list[str]) -> str:
    """将个性化训练建议压缩为 CSV 友好的字符串。"""
    return " | ".join(plan)


def metric_value_for_csv(value: Any) -> Any:
    """将可能为 NaN 的数值转换为适合 CSV 的值。"""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return value

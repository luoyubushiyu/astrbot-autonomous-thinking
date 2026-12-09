"""思考进度评估：内循环检测、无新增信息检测、CONTINUE 上限（任务书 2.5/2.6）。

纯函数、无 IO。LLM 只给 disposition 建议，这里做程序侧后验：如果这次推进
没有产生新信息、或连续 CONTINUE 超过上限，就把 disposition 修正为 WAIT
（等待新信息），避免"为什么→可能因为→为什么"式的无意义循环。

WAIT 在这里是正常且有价值的结果，不是失败。
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from ..config import ThoughtConfig
from .lifecycle import target_status_for
from .models import Disposition
from .similarity import similarity
from .thinking_text import ThinkingState
from .validator import ThoughtOutcome


@dataclass(frozen=True, slots=True)
class ProgressAssessment:
    """一次思考推进后的价值评估结果。"""

    disposition: Disposition
    reason: str  # 为空表示未修正
    forced: bool
    repeated_insight: bool
    no_new_info: bool
    consecutive_continues: int  # 若本次继续，为继续后的计数（诊断用）

    def diagnosed(self) -> dict:
        return {
            "repeated_insight": self.repeated_insight,
            "no_new_info": self.no_new_info,
            "consecutive_continues": self.consecutive_continues,
        }


def assess_progress(
    state: ThinkingState,
    outcome: ThoughtOutcome,
    config: ThoughtConfig,
) -> ProgressAssessment:
    """程序侧后验评估，返回（可能被修正的）disposition。

    规则：
    1. 新 insight 与上轮结论高度重复 + 还想 CONTINUE → 强制 WAIT（内循环）；
    2. 连续 CONTINUE 超过 ``max_consecutive_thinks`` → 强制 WAIT（硬上限）。
    """
    insight = (outcome.insight or "").strip()
    prior = (state.current_thinking or state.insight or "").strip()

    repeated_insight = (
        bool(prior)
        and bool(insight)
        and similarity(insight, prior) >= config.repeat_insight_threshold
    )
    no_new_info = (
        repeated_insight
        and not outcome.uncertainty
        and not outcome.new_questions
        and not outcome.known
    )

    will_continue = outcome.disposition is Disposition.CONTINUE
    consecutive = state.consecutive_continues + 1 if will_continue else 0

    if repeated_insight and will_continue:
        return ProgressAssessment(
            disposition=Disposition.WAIT,
            reason="连续重复结论，暂停等待新信息",
            forced=True,
            repeated_insight=repeated_insight,
            no_new_info=no_new_info,
            consecutive_continues=consecutive,
        )

    if will_continue and consecutive > config.max_consecutive_thinks:
        return ProgressAssessment(
            disposition=Disposition.WAIT,
            reason=f"连续思考 {consecutive} 次已达上限，转为等待",
            forced=True,
            repeated_insight=repeated_insight,
            no_new_info=no_new_info,
            consecutive_continues=consecutive,
        )

    return ProgressAssessment(
        disposition=outcome.disposition,
        reason="",
        forced=False,
        repeated_insight=repeated_insight,
        no_new_info=no_new_info,
        consecutive_continues=consecutive,
    )


def apply_assessment(
    outcome: ThoughtOutcome, assessment: ProgressAssessment
) -> ThoughtOutcome:
    """把程序修正落到 outcome 上（disposition 与 target_status 一起改）。"""
    if not assessment.forced:
        return outcome
    return replace(
        outcome,
        disposition=assessment.disposition,
        target_status=target_status_for(assessment.disposition),
    )


__all__ = ["ProgressAssessment", "apply_assessment", "assess_progress"]
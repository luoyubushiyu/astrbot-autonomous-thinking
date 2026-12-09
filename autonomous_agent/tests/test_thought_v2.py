"""V2 第三阶段测试：思考价值评估 / 内循环检测 / WAIT 机制 / 连续性。

覆盖任务书 2.5（价值评估后验）、2.6（内循环终止、CONTINUE 上限、WAIT 是
正常结果）、2.7（未解决问题累积）。
"""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from autonomous_agent.config import ThoughtConfig
from autonomous_agent.contact.manager import ContactManager
from autonomous_agent.core.emotion import EmotionModel
from autonomous_agent.core.thought_engine import ThoughtEngine
from autonomous_agent.database.database import (
    Database,
    MessageRepository,
    MetricsRepository,
)
from autonomous_agent.database.migrations import initialize_database
from autonomous_agent.diary.repository import DiaryStore
from autonomous_agent.llm.adapter import MockLLMAdapter
from autonomous_agent.memory.store import MemoryStore
from autonomous_agent.memory.topics import TopicStore
from autonomous_agent.tests import helpers
from autonomous_agent.thought.forgetting import SWEEPABLE
from autonomous_agent.thought.lifecycle import target_status_for
from autonomous_agent.thought.models import Disposition, ThoughtStatus
from autonomous_agent.thought.progress import apply_assessment, assess_progress
from autonomous_agent.thought.repository import ThoughtRepository
from autonomous_agent.thought.thinking_text import ThinkingState
from autonomous_agent.thought.validator import ThoughtOutcome
from autonomous_agent.thought.workspace import ThoughtWorkspace

NOW = datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc)


def _outcome(insight: str, disposition: Disposition, **kwargs) -> ThoughtOutcome:
    return ThoughtOutcome(
        thought_id="t-1",
        insight=insight,
        known=(),
        next_step="",
        uncertainty=None,
        disposition=disposition,
        new_questions=(),
        next_check_minutes=None,
        contact_message=None,
        reasoning="",
        confidence=0.5,
        target_status=target_status_for(disposition),
        **kwargs,
    )


class ProgressAssessmentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = ThoughtConfig()

    def test_repeated_insight_forces_wait(self) -> None:
        state = ThinkingState(current_thinking="主人最近比较忙")
        outcome = _outcome("主人最近比较忙", Disposition.CONTINUE)
        result = assess_progress(state, outcome, self.config)
        self.assertTrue(result.forced)
        self.assertIs(result.disposition, Disposition.WAIT)
        self.assertTrue(result.repeated_insight)

    def test_fresh_insight_continues(self) -> None:
        state = ThinkingState(current_thinking="主人最近比较忙")
        outcome = _outcome("可能因为工作压力大", Disposition.CONTINUE)
        result = assess_progress(state, outcome, self.config)
        self.assertFalse(result.forced)
        self.assertIs(result.disposition, Disposition.CONTINUE)
        self.assertEqual(result.consecutive_continues, state.consecutive_continues + 1)

    def test_consecutive_continue_hits_cap(self) -> None:
        state = ThinkingState(consecutive_continues=4)
        outcome = _outcome("又有新进展", Disposition.CONTINUE)
        result = assess_progress(state, outcome, self.config)
        self.assertTrue(result.forced)
        self.assertIs(result.disposition, Disposition.WAIT)

    def test_non_continue_resets_counter(self) -> None:
        state = ThinkingState(consecutive_continues=3)
        outcome = _outcome("想清楚了", Disposition.RESOLVED)
        result = assess_progress(state, outcome, self.config)
        self.assertFalse(result.forced)
        self.assertEqual(result.consecutive_continues, 0)

    def test_apply_assessment_rewrites_disposition(self) -> None:
        state = ThinkingState(current_thinking="重复")
        outcome = _outcome("重复", Disposition.CONTINUE)
        result = assess_progress(state, outcome, self.config)
        applied = apply_assessment(outcome, result)
        self.assertIs(applied.disposition, Disposition.WAIT)
        self.assertIs(applied.target_status, ThoughtStatus.WAITING)


class WaitProtectionTests(unittest.TestCase):
    def test_waiting_not_in_sweepable(self) -> None:
        # 任务书 2.6：WAIT 是正常结果，不该被遗忘机制当失败扫掉。
        self.assertNotIn(ThoughtStatus.WAITING, SWEEPABLE)


class EngineLoopDetectionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.now = NOW
        self.config = helpers.make_config(self.root)
        self.config.thought.max_consecutive_thinks = 4
        self.db = Database(self.config.database.path)
        await initialize_database(self.db)
        self.workspace = ThoughtWorkspace(self.config.thought.workspace_dir)
        self.repo = ThoughtRepository(
            self.db,
            self.workspace,
            clock=lambda: self.now,
            max_thoughts=self.config.thought.max_thoughts,
        )
        self.memories = MemoryStore(
            self.db, clock=lambda: self.now, config=self.config.memory
        )
        self.topics = TopicStore(
            self.db, clock=lambda: self.now, config=self.config.topic
        )
        self.diary = DiaryStore(
            self.db,
            self.workspace.diary_dir,
            clock=lambda: self.now,
            max_entry_chars=self.config.diary.max_entry_chars,
        )
        self.contact = ContactManager(
            self.db, self.config.contact, clock=lambda: self.now
        )
        self.messages = MessageRepository(self.db)
        self.metrics = MetricsRepository(self.db)
        self.engine = ThoughtEngine(
            self.config,
            repository=self.repo,
            memories=self.memories,
            topics=self.topics,
            diary=self.diary,
            contact=self.contact,
            messages=self.messages,
            emotion_model=EmotionModel(self.config.emotion, clock=lambda: self.now),
            metrics=self.metrics,
            clock=lambda: self.now,
        )
        self.addAsyncCleanup(self._cleanup)

    async def _cleanup(self) -> None:
        await self.db.close()
        self._tmp.cleanup()

    async def test_repeated_insight_forces_wait_end_to_end(self) -> None:
        thought = await self.engine.ingest_user_message(
            conversation_id="conv-1",
            user_id="u-1",
            content="为什么主人最近不怎么聊天？",
            message_id="m-1",
            now=self.now,
        )
        assert thought is not None

        first = MockLLMAdapter(
            [helpers.think(thought.id, insight="主人可能比较忙", disposition="CONTINUE")]
        )
        await self.engine.step(first, conversation_id="conv-1", now=self.now)
        updated = await self.repo.get(thought.id)
        assert updated is not None
        self.assertIs(updated.status, ThoughtStatus.QUEUED)  # CONTINUE 后回队列

        # 前进越过 continue_think_minutes，让 Thought 可再次被选中。
        self.now = NOW + timedelta(minutes=10)
        second = MockLLMAdapter(
            [helpers.think(updated.id, insight="主人可能比较忙", disposition="CONTINUE")]
        )
        await self.engine.step(second, conversation_id="conv-1", now=self.now)

        reloaded = await self.repo.get(updated.id)
        assert reloaded is not None
        # 重复结论 + 继续 → 程序强制 WAIT（WAITING），而不是继续 QUEUED。
        self.assertIs(reloaded.status, ThoughtStatus.WAITING)


if __name__ == "__main__":
    unittest.main()

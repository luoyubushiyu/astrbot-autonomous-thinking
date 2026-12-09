"""V2 第四阶段测试：情绪合理性与主动联系升级。

覆盖任务书 3.1（情绪只影响倾向）、3.2（自然恢复/变化留痕）、4.1（联系价值
下限）、4.2（渐进降频/负面归因防护）、4.3（语义近似去重）。
"""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from autonomous_agent.config import ContactConfig, EmotionConfig
from autonomous_agent.contact.intent import ContactIntent
from autonomous_agent.contact.manager import ContactManager
from autonomous_agent.contact.semantic import SemanticDeduper, semantic_similarity
from autonomous_agent.core.emotion import EmotionModel, EmotionState
from autonomous_agent.database.database import Database
from autonomous_agent.database.migrations import initialize_database
from autonomous_agent.memory.store import MemoryStore
from autonomous_agent.memory.models import MemoryType
from autonomous_agent.memory.validator import MemoryCandidate, MemoryValidator
from autonomous_agent.thought.models import Thought, ThoughtType

NOW = datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc)


def make_thought(**kwargs) -> Thought:
    defaults = dict(type=ThoughtType.QUESTION, title="想找你聊聊")
    defaults.update(kwargs)
    return Thought.create(**defaults)


class ContactValueTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Database(Path(self._tmp.name) / "agent.db")
        await initialize_database(self.db)
        self.addAsyncCleanup(self._cleanup)

    async def _cleanup(self) -> None:
        await self.db.close()
        self._tmp.cleanup()

    def manager(self, deduper: SemanticDeduper | None = None, **overrides) -> ContactManager:
        config = ContactConfig()
        config.minimum_interval_seconds = 0
        config.cooldown_seconds = 0
        config.consecutive_no_reply_limit = 10
        config.hourly_limit = 10
        config.daily_limit = 10
        config.night_hours = []
        for key, value in overrides.items():
            setattr(config, key, value)
        return ContactManager(self.db, config, clock=lambda: NOW, deduper=deduper)

    async def test_low_urgency_denies(self) -> None:
        manager = self.manager()
        low = make_thought(importance=0.1, curiosity=0.1)
        decision = await manager.evaluate(low, "conv-1", "随便说点啥", now=NOW)
        self.assertEqual(decision.code, "LOW_URGENCY")

    async def test_clean_attempt_still_allowed(self) -> None:
        manager = self.manager()
        thought = make_thought(importance=0.6, curiosity=0.6)
        decision = await manager.evaluate(thought, "conv-1", "想问你个事", now=NOW)
        self.assertTrue(decision.allowed)

    async def test_progressive_backoff(self) -> None:
        # 基础间隔 60s，每条未回复额外 +3600s。
        manager = self.manager(minimum_interval_seconds=60, backoff_per_unanswered_seconds=3600)
        thought = make_thought(importance=0.6, curiosity=0.6)
        await manager.record(thought, "conv-1", "第一句", status="SENT", now=NOW - timedelta(seconds=100))
        # 1 条未回复，effective=60+3600=3660s，100s 前 → MIN_INTERVAL。
        decision = await manager.evaluate(thought, "conv-1", "不同的话", now=NOW)
        self.assertEqual(decision.code, "MIN_INTERVAL")

    async def test_semantic_duplicate_with_llm(self) -> None:
        async def fake_similar(a: str, b: str) -> bool:
            return (a, b) in {
                ("主人在干什么？", "主人现在忙吗？"),
                ("主人在干什么？", "主人今天在做什么？"),
            } or (b, a) in {
                ("主人在干什么？", "主人现在忙吗？"),
                ("主人在干什么？", "主人今天在做什么？"),
            }

        manager = self.manager(deduper=SemanticDeduper(is_similar=fake_similar))
        thought = make_thought(importance=0.6, curiosity=0.6)
        await manager.record(
            thought, "conv-1", "主人在干什么？", status="SENT", now=NOW - timedelta(minutes=5)
        )
        decision = await manager.evaluate(thought, "conv-1", "主人现在忙吗？", now=NOW)
        self.assertEqual(decision.code, "DUPLICATE_MESSAGE")


class SemanticTests(unittest.TestCase):
    def test_semantic_similarity_captures_rewrite(self) -> None:
        # 同义词替换（做→干）启发式无法完全捕捉，但至少比纯 bigram 更敏感。
        score = semantic_similarity("你在做什么", "你在干什么")
        self.assertGreaterEqual(score, 0.3)
        # 字面相同则满分。
        self.assertEqual(semantic_similarity("主人在干什么", "主人在干什么"), 1.0)


class EmotionTests(unittest.TestCase):
    def test_decay_moves_toward_baseline(self) -> None:
        model = EmotionModel(EmotionConfig(baseline=0.3, decay=0.5))
        state = EmotionState(loneliness=0.9, updated_at=NOW - timedelta(hours=2))
        decayed = model.decay(state, now=NOW)
        self.assertLess(decayed.loneliness, 0.9)
        self.assertAlmostEqual(decayed.loneliness, 0.3, delta=0.01)

    def test_emotion_drift_raises_priority(self) -> None:
        thought = make_thought(importance=0.5, curiosity=0.5)
        flat = ContactIntent.from_thought(
            thought, conversation_id="c", message_draft="hi", emotion_drift=0.0
        )
        eager = ContactIntent.from_thought(
            thought, conversation_id="c", message_draft="hi", emotion_drift=1.0
        )
        self.assertGreater(eager.priority, flat.priority)


class NegativeAttributionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Database(Path(self._tmp.name) / "agent.db")
        await initialize_database(self.db)
        self.store = MemoryStore(self.db, clock=lambda: NOW)
        self.validator = MemoryValidator()
        self.addAsyncCleanup(self._cleanup)

    async def _cleanup(self) -> None:
        await self.db.close()
        self._tmp.cleanup()

    async def test_inferred_negative_attribution_not_saved(self) -> None:
        candidate = MemoryCandidate(
            type=MemoryType.INFERENCE,
            content="主人可能讨厌我",
            confidence=0.7,
            importance=0.5,
        )
        proposal = await self.validator.evaluate(
            candidate, self.store, source_type="THOUGHT", source_id="t-1", now=NOW
        )
        self.assertEqual(proposal.action, "DO_NOT_SAVE")


if __name__ == "__main__":
    unittest.main()

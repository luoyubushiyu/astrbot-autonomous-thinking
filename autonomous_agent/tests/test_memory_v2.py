"""V2 第二阶段测试：记忆来源追溯 / 时间有效性 / 合并优化 / 质量评估。

覆盖任务书 2.1（来源、用户陈述 vs 推测、冲突不覆盖、用户纠正优先、历史版本）、
2.2（时间有效性分类 + 自动过期 + 重新激活）、2.3（保守合并 + 保留原始信息）、
2.4（质量体检只报不删）。
"""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from autonomous_agent.config import AppConfig
from autonomous_agent.database.database import Database
from autonomous_agent.database.migrations import initialize_database
from autonomous_agent.memory.models import (
    Memory,
    MemoryStatus,
    MemoryType,
    MemoryValidity,
)
from autonomous_agent.memory.store import MemoryStore

NOW = datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc)


async def _store(
    tmp_path: Path, clock=None, **overrides
) -> tuple[Database, MemoryStore]:
    db = Database(tmp_path / "agent.db")
    await initialize_database(db)
    config = AppConfig().memory
    for key, value in overrides.items():
        setattr(config, key, value)
    return db, MemoryStore(db, clock=clock or (lambda: NOW), config=config)


class MemoryV2Tests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.now = NOW
        self.db, self.store = await _store(self.root, clock=lambda: self.now)
        self.addAsyncCleanup(self._cleanup)

    async def _cleanup(self) -> None:
        await self.db.close()
        self._tmp.cleanup()

    def _mem(self, content: str, **kwargs) -> Memory:
        defaults = dict(
            type=MemoryType.FACT,
            content=content,
            confidence=0.8,
            importance=0.6,
            source_type="USER_MESSAGE",
            source_id="msg-1",
            now=self.now,
        )
        defaults.update(kwargs)
        return Memory.create(**defaults)

    # -- 2.2 时间有效性 --------------------------------------------------- #
    async def test_validity_default_expiry(self) -> None:
        cases = [
            (MemoryType.FACT, MemoryValidity.STABLE_FACT, None),
            (MemoryType.PREFERENCE, MemoryValidity.LONG_TERM, timedelta(days=365)),
            (MemoryType.EVENT, MemoryValidity.TEMPORARY, timedelta(days=3)),
            (MemoryType.INFERENCE, MemoryValidity.UNCONFIRMED, timedelta(days=14)),
        ]
        for mtype, validity, ttl in cases:
            saved = await self.store.add(
                self._mem(f"有效期内测 {mtype.value}", type=mtype)
            )
            self.assertIs(saved.validity, validity, mtype)
            if ttl is None:
                self.assertIsNone(saved.expires_at, mtype)
            else:
                self.assertIsNotNone(saved.expires_at, mtype)
                delta = saved.expires_at - self.now
                self.assertAlmostEqual(
                    delta.total_seconds(), ttl.total_seconds(), delta=1.0
                )

    async def test_expire_overdue_then_restore(self) -> None:
        saved = await self.store.add(
            self._mem("今天下午开会", type=MemoryType.EVENT)
        )
        self.now = NOW + timedelta(days=4)  # TEMPORARY 默认 3 天
        expired = await self.store.expire_overdue()
        self.assertEqual(len(expired), 1)
        reloaded = await self.store.get(saved.id)
        self.assertIs(reloaded.status, MemoryStatus.EXPIRED)
        restored = await self.store.restore(reloaded, now=self.now, reason="重新提及")
        self.assertIs(restored.status, MemoryStatus.ACTIVE)

    # -- 2.1d / 2.3 冲突与合并 ------------------------------------------- #
    async def test_conflict_not_merged_keeps_both(self) -> None:
        a = await self.store.add(self._mem("用户喜欢咖啡"))
        b = await self.store.add(self._mem("用户不喜欢咖啡", source_id="msg-2"))
        self.assertNotEqual(a.id, b.id)
        loaded_a = await self.store.get(a.id)
        loaded_b = await self.store.get(b.id)
        self.assertTrue(loaded_a.conflict)
        self.assertTrue(loaded_b.conflict)
        self.assertEqual(len(await self.store.open_conflicts()), 1)

    async def test_similar_different_meaning_not_merged(self) -> None:
        a = await self.store.add(self._mem("用户最近不喜欢喝咖啡"))
        b = await self.store.add(self._mem("用户已经戒掉咖啡", source_id="msg-2"))
        self.assertNotEqual(a.id, b.id)
        self.assertEqual(await self.store.count(include_all=True), 2)

    # -- 2.1c 版本历史 ---------------------------------------------------- #
    async def test_version_history_recorded(self) -> None:
        old = await self.store.add(self._mem("用户喜欢猫"))
        new = old.with_changes(content="用户喜欢猫，尤其是橘猫")
        await self.store.record_history(old, new, action="UPDATE", reason="补充细节")
        history = await self.store.history_of(old.id)
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["old_content"], "用户喜欢猫")
        self.assertEqual(history[0]["new_content"], "用户喜欢猫，尤其是橘猫")
        self.assertEqual(history[0]["action"], "UPDATE")

    # -- 2.1f 用户纠正优先 ------------------------------------------------ #
    async def test_user_correction_preferred(self) -> None:
        inferred = await self.store.add(
            self._mem(
                "用户可能喜欢猫",
                type=MemoryType.INFERENCE,
                is_user_stated=False,
            )
        )
        stated = await self.store.add(
            self._mem("用户喜欢猫", source_id="msg-2", is_user_stated=True)
        )
        await self.store.record_conflict(inferred.id, stated.id)
        await self.store.resolve_conflict(
            inferred.id,
            stated.id,
            resolved_by="user",
            resolution="用户主动纠正",
            keep_id=stated.id,
        )
        resolved_inferred = await self.store.get(inferred.id)
        resolved_stated = await self.store.get(stated.id)
        self.assertIs(resolved_inferred.status, MemoryStatus.LOW_VALUE)
        self.assertFalse(resolved_inferred.conflict)
        self.assertEqual(resolved_inferred.metadata.get("superseded_by"), stated.id)
        self.assertIs(resolved_stated.status, MemoryStatus.ACTIVE)
        self.assertEqual(await self.store.open_conflicts(), [])

    # -- 2.4 质量体检 ------------------------------------------------------ #
    async def test_assess_quality_reports(self) -> None:
        # 来源不明
        await self.store.save(
            Memory.create(
                type=MemoryType.FACT,
                content="不明来源的事实",
                source="system",
                source_type="SYSTEM_OBSERVATION",
                now=self.now,
            )
        )
        # 冲突（两条都保留且标 conflict）
        await self.store.add(self._mem("用户喜欢咖啡"))
        await self.store.add(self._mem("用户不喜欢咖啡", source_id="msg-2"))
        # 重复（绕过 add 的自动合并，直接 save 两条同内容）
        await self.store.save(
            Memory.create(
                type=MemoryType.FACT,
                content="完全相同的重复事实",
                source_type="USER_MESSAGE",
                source_id="m1",
                now=self.now,
            )
        )
        await self.store.save(
            Memory.create(
                type=MemoryType.FACT,
                content="完全相同的重复事实",
                source_type="USER_MESSAGE",
                source_id="m2",
                now=self.now,
            )
        )
        report = await self.store.assess_quality()
        self.assertGreaterEqual(len(report["conflicts"]), 2)
        self.assertGreaterEqual(len(report["unknown_source"]), 1)
        self.assertGreaterEqual(len(report["duplicates"]), 1)


if __name__ == "__main__":
    unittest.main()

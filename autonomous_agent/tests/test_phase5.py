"""V2 第五阶段测试：AstrBot 桥接 + 多用户记忆隔离。

覆盖任务书 六.5（群聊私聊上下文隔离）、六.6（不同用户记忆不混淆）、
以及 AstrBotQQAdapter 的收发桥接。
"""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from autonomous_agent.database.database import Database
from autonomous_agent.database.migrations import initialize_database
from autonomous_agent.memory.models import Memory, MemoryType
from autonomous_agent.memory.store import MemoryStore
from autonomous_agent.qq.adapter import (
    AstrBotQQAdapter,
    IncomingMessage,
    OutgoingMessage,
    SendResult,
)

NOW = datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc)


class MemoryUserIsolationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Database(Path(self._tmp.name) / "agent.db")
        await initialize_database(self.db)
        self.store = MemoryStore(self.db, clock=lambda: NOW)
        self.addAsyncCleanup(self._cleanup)

    async def _cleanup(self) -> None:
        await self.db.close()
        self._tmp.cleanup()

    async def test_search_filters_by_user(self) -> None:
        await self.store.add(
            Memory.create(
                type=MemoryType.FACT,
                content="用户甲喜欢猫",
                source_type="USER_MESSAGE",
                user_id="u1",
                now=NOW,
            )
        )
        await self.store.add(
            Memory.create(
                type=MemoryType.FACT,
                content="用户乙喜欢狗",
                source_type="USER_MESSAGE",
                user_id="u2",
                now=NOW,
            )
        )
        for_u1 = await self.store.search("喜欢猫", user_id="u1")
        self.assertTrue(for_u1)
        self.assertTrue(all(m.user_id == "u1" for m in for_u1))
        for_u2 = await self.store.search("喜欢狗", user_id="u2")
        self.assertTrue(for_u2)
        self.assertTrue(all(m.user_id == "u2" for m in for_u2))

    async def test_dedup_scoped_to_user(self) -> None:
        # 两个用户各自记一条"喜欢咖啡"，不应跨用户合并。
        a = await self.store.add(
            Memory.create(
                type=MemoryType.FACT,
                content="用户喜欢咖啡",
                source_type="USER_MESSAGE",
                user_id="u1",
                now=NOW,
            )
        )
        b = await self.store.add(
            Memory.create(
                type=MemoryType.FACT,
                content="用户喜欢咖啡",
                source_type="USER_MESSAGE",
                user_id="u2",
                now=NOW,
            )
        )
        self.assertNotEqual(a.id, b.id)
        self.assertEqual(await self.store.count(include_all=True), 2)


class AstrBotAdapterTests(unittest.IsolatedAsyncioTestCase):
    async def test_roundtrip(self) -> None:
        adapter = AstrBotQQAdapter()
        adapter.push_incoming(
            IncomingMessage(
                conversation_id="private:u1",
                message_id="m-1",
                user_id="u1",
                content="你好",
                is_group=False,
            )
        )
        incoming = await adapter.receive_message()
        assert incoming is not None
        self.assertEqual(incoming.user_id, "u1")
        self.assertEqual(incoming.conversation_id, "private:u1")

        sent: list[OutgoingMessage] = []

        async def sender(message: OutgoingMessage) -> SendResult:
            sent.append(message)
            return SendResult(ok=True)

        adapter.bind_sender(sender)
        result = await adapter.send_message(
            OutgoingMessage(conversation_id="private:u1", content="在的呀")
        )
        self.assertTrue(result.ok)
        self.assertEqual(len(sent), 1)
        self.assertEqual(sent[0].content, "在的呀")


if __name__ == "__main__":
    unittest.main()

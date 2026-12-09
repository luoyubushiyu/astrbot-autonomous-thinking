"""V2 迁移测试：旧数据库（v6）升级到 v7/v8 不丢数据、回填正确。

任务书 八.5/八.6：修改数据库必须提供迁移机制，改文件格式必须兼容旧版本数据，
不允许静默丢失用户已有记忆。
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from autonomous_agent.database.database import Database
from autonomous_agent.database.migrations import (
    MIGRATIONS,
    apply_migrations,
    current_version,
)


class MigrationV2Tests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Database(Path(self._tmp.name) / "agent.db")
        await self.db.connect()
        # 手动执行 v1..v6，模拟一个"旧版本"数据库。
        for migration in MIGRATIONS:
            if migration.version <= 6:
                for statement in migration.statements:
                    await self.db.execute(statement)
        await self.db.execute("PRAGMA user_version = 6")
        # 插入一条 v6 格式的旧记忆（v6 尚未有 v7/v8 的新列）。
        await self.db.execute(
            """
            INSERT INTO memories
                (id, type, content, confidence, source, importance,
                 created_at, updated_at, status, source_type, source_id)
            VALUES
                ('MEM_OLD', 'FACT', '用户以前留下的记忆', 0.8, 'user:u1', 0.6,
                 '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00',
                 'ACTIVE', 'USER_MESSAGE', 'msg-old')
            """
        )
        self.addAsyncCleanup(self._cleanup)

    async def _cleanup(self) -> None:
        await self.db.close()
        self._tmp.cleanup()

    async def test_migration_preserves_old_memory(self) -> None:
        applied = await apply_migrations(self.db)
        self.assertIn(7, applied)
        self.assertIn(8, applied)
        self.assertEqual(await current_version(self.db), 8)

        row = await self.db.fetch_one(
            "SELECT * FROM memories WHERE id = 'MEM_OLD'"
        )
        self.assertIsNotNone(row)
        # 内容不丢
        self.assertEqual(row["content"], "用户以前留下的记忆")
        self.assertEqual(row["type"], "FACT")
        # v7 回填：FACT → STABLE_FACT；USER_MESSAGE → is_user_stated=1
        self.assertEqual(row["validity"], "STABLE_FACT")
        self.assertEqual(row["is_user_stated"], 1)
        self.assertEqual(row["is_inference"], 0)
        self.assertEqual(row["original_text"], "")
        # v8 回填：旧数据无归属用户，user_id 为空字符串
        self.assertEqual(row["user_id"], "")

    async def test_new_tables_exist(self) -> None:
        await apply_migrations(self.db)
        tables = {
            str(r["name"])
            for r in await self.db.fetch_all(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        self.assertIn("memory_history", tables)
        self.assertIn("memory_conflicts", tables)


if __name__ == "__main__":
    unittest.main()

"""Memory 存取。

负责落库、检索、去重合并与生命阶段管理；"该不该记"由上层（Validator）判断。
所有遗忘都是状态降级，记录永远留在库里，可恢复。
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Any, Iterable, Mapping

from ..config import MemoryConfig
from ..database.database import Database
from ..thought.similarity import similarity
from .conflict import looks_conflicting
from .models import (
    Memory,
    MemoryStatus,
    MemoryType,
    MemoryValidity,
    STATUS_ORDER,
    USABLE_STATUSES,
    utcnow,
)


class MemoryLimitError(RuntimeError):
    """记忆总量超过上限。"""


class MemoryRelationError(ValueError):
    """记忆关系非法。"""


RELATION_KINDS = ("RELATED", "SUPPORTS", "CONTRADICTS", "MERGED_INTO", "REACTIVATES")


def validation_ttl_days(validity: MemoryValidity, config: MemoryConfig) -> float:
    """按时间有效性分类返回默认有效期（天）；0 表示不自动过期。"""
    mapping = {
        MemoryValidity.SHORT_TERM: config.short_term_ttl_days,
        MemoryValidity.LONG_TERM: config.long_term_ttl_days,
        MemoryValidity.STABLE_FACT: 0.0,
        MemoryValidity.TEMPORARY: config.temporary_ttl_days,
        MemoryValidity.UNCONFIRMED: config.unconfirmed_ttl_days,
    }
    return max(0.0, mapping.get(validity, 0.0))


def default_expiry(
    memory: Memory, config: MemoryConfig, now: datetime
) -> datetime | None:
    """给定一条记忆，返回其默认过期时间；STABLE_FACT 或 0 天期限返回 None。"""
    days = validation_ttl_days(memory.validity, config)
    if days <= 0:
        return None
    return now + timedelta(days=days)


class MemoryStore:
    """长期记忆仓储。"""

    def __init__(
        self,
        db: Database,
        *,
        clock: Any = utcnow,
        max_memories: int = 2000,
        duplicate_threshold: float = 0.9,
        config: MemoryConfig | None = None,
    ) -> None:
        self._db = db
        self._clock = clock
        self._max = max_memories
        self._duplicate_threshold = duplicate_threshold
        self._config = config or MemoryConfig()

    # -- 读取 -------------------------------------------------------------- #
    async def get(self, memory_id: str) -> Memory | None:
        row = await self._db.fetch_one(
            "SELECT * FROM memories WHERE id = ?", (memory_id,)
        )
        return Memory.from_row(row) if row else None

    @staticmethod
    def _status_clause(
        statuses: Iterable[MemoryStatus | str] | None,
        include_all: bool,
    ) -> tuple[str, list[Any]]:
        if statuses is not None:
            values = [MemoryStatus.parse(s).value for s in statuses]
        elif include_all:
            return "", []
        else:
            values = [status.value for status in USABLE_STATUSES]
        if not values:
            return " WHERE 1 = 0", []
        placeholders = ",".join("?" for _ in values)
        return f" WHERE status IN ({placeholders})", list(values)

    async def list(
        self,
        *,
        types: Iterable[MemoryType] | None = None,
        limit: int = 50,
        statuses: Iterable[MemoryStatus | str] | None = None,
        include_all: bool = False,
    ) -> list[Memory]:
        sql = "SELECT * FROM memories"
        params: list[Any] = []
        clause, params = self._status_clause(statuses, include_all)
        sql += clause
        if types is not None:
            values = [MemoryType.parse(t).value for t in types]
            if not values:
                return []
            placeholders = ",".join("?" for _ in values)
            sql += (" AND" if clause else " WHERE") + f" type IN ({placeholders})"
            params.extend(values)
        sql += " ORDER BY importance DESC, updated_at DESC LIMIT ?"
        params.append(max(1, int(limit)))
        rows = await self._db.fetch_all(sql, tuple(params))
        return [Memory.from_row(row) for row in rows]

    async def recent(self, *, limit: int = 20, include_all: bool = False) -> list[Memory]:
        clause, params = self._status_clause(None, include_all)
        rows = await self._db.fetch_all(
            f"SELECT * FROM memories{clause} ORDER BY updated_at DESC LIMIT ?",
            (*params, max(1, int(limit))),
        )
        return [Memory.from_row(row) for row in rows]

    async def count(
        self,
        *,
        statuses: Iterable[MemoryStatus | str] | None = None,
        include_all: bool = True,
    ) -> int:
        clause, params = self._status_clause(statuses, include_all)
        value = await self._db.scalar(f"SELECT COUNT(*) FROM memories{clause}", tuple(params))
        return int(value or 0)

    async def count_by_status(self) -> dict[str, int]:
        rows = await self._db.fetch_all(
            "SELECT status, COUNT(*) AS n FROM memories GROUP BY status"
        )
        return {str(row["status"]): int(row["n"]) for row in rows}

    async def find_similar(
        self,
        content: str,
        *,
        threshold: float | None = None,
        limit: int = 5,
        same_type: MemoryType | str | None = None,
        include_inactive: bool = False,
        user_id: str | None = None,
    ) -> list[tuple[Memory, float]]:
        clause, params = self._status_clause(None, include_inactive)
        sql = f"SELECT * FROM memories{clause}"
        values: list[Any] = list(params)
        where_seen = bool(clause)
        if same_type is not None:
            sql += (" AND" if where_seen else " WHERE") + " type = ?"
            values.append(MemoryType.parse(same_type).value)
            where_seen = True
        if user_id is not None:
            sql += (" AND" if where_seen else " WHERE") + " user_id = ?"
            values.append(user_id)
        rows = await self._db.fetch_all(sql, tuple(values))
        floor = self._duplicate_threshold if threshold is None else threshold
        scored: list[tuple[Memory, float]] = []
        for row in rows:
            try:
                memory = Memory.from_row(row)
            except (ValueError, KeyError):
                continue
            score = similarity(content, memory.content)
            if score >= floor:
                scored.append((memory, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[: max(1, int(limit))]

    async def search(
        self, text: str, *, limit: int = 5, user_id: str | None = None
    ) -> list[Memory]:
        """按相似度 + 重要度取相关记忆，只给 Context Builder 一小部分。

        ``user_id`` 非空时只检索该用户的记忆（任务书 六.6 多用户隔离）；
        为 None 时不按用户过滤（兼容单用户/旧数据）。
        """
        if user_id is None:
            rows = await self._db.fetch_all(
                "SELECT * FROM memories WHERE status IN ('ACTIVE', 'LOW_VALUE') "
                "ORDER BY updated_at DESC LIMIT 500"
            )
        else:
            rows = await self._db.fetch_all(
                "SELECT * FROM memories WHERE status IN ('ACTIVE', 'LOW_VALUE') "
                "AND user_id = ? ORDER BY updated_at DESC LIMIT 500",
                (user_id,),
            )
        now = self._clock()
        scored: list[tuple[float, Memory]] = []
        for row in rows:
            try:
                memory = Memory.from_row(row)
            except (ValueError, KeyError):
                continue
            if memory.expires_at is not None and memory.expires_at <= now:
                continue
            score = similarity(text, memory.content) + 0.2 * memory.importance
            scored.append((score, memory))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [memory for _, memory in scored[: max(1, int(limit))]]

    # -- 写入 -------------------------------------------------------------- #
    async def add(self, memory: Memory) -> Memory:
        """新增记忆。

        三条规则（任务书 2.3 / 2.1d）：
        1. 主题相近但肯定/否定相反 → 判冲突，保留两条、不覆盖；
        2. 相似度达到 ``merge_min_similarity`` 才合并，且保留原始信息；
        3. 达不到阈值宁可新建两条，不为了减数量牺牲准确性。
        """
        moment = self._clock()
        if memory.expires_at is None:
            memory = memory.with_changes(
                expires_at=default_expiry(memory, self._config, moment)
            )

        near = await self.find_similar(
            memory.content,
            threshold=0.3,
            limit=5,
            include_inactive=False,
            user_id=memory.user_id or None,
        )
        for existing, _score in near:
            if looks_conflicting(existing.content, memory.content):
                return await self._store_conflict(existing, memory)

        mergeable = [
            (match, score)
            for match, score in near
            if score >= self._config.merge_min_similarity
        ]
        if mergeable:
            existing, score = mergeable[0]
            merged = self._merge(existing, memory)
            await self.record_history(
                existing,
                merged,
                action="MERGE",
                reason=f"与相似记忆合并（相似度 {score:.2f}）",
            )
            await self.save(merged)
            return merged

        if await self.count(include_all=True) >= self._max:
            raise MemoryLimitError(f"记忆数量已达上限 {self._max}")
        await self.save(memory)
        return memory

    async def _store_conflict(self, existing: Memory, incoming: Memory) -> Memory:
        """矛盾的两条记忆都保留，互相标记冲突并建立 CONTRADICTS 关系。"""
        moment = self._clock()
        await self.save(incoming)
        loaded_existing = await self.get(existing.id)
        if loaded_existing is not None and not loaded_existing.conflict:
            await self.mark_conflict(loaded_existing)
        loaded_incoming = await self.get(incoming.id)
        if loaded_incoming is not None and not loaded_incoming.conflict:
            await self.mark_conflict(loaded_incoming)
        for left, right in ((incoming.id, existing.id), (existing.id, incoming.id)):
            try:
                await self.add_relation(left, right, "CONTRADICTS", now=moment)
            except MemoryRelationError:
                pass
        await self.record_conflict(existing.id, incoming.id, now=moment)
        return await self.get(incoming.id) or incoming

    def _merge(self, existing: Memory, incoming: Memory) -> Memory:
        moment = self._clock()
        metadata = dict(existing.metadata)
        metadata["merged_count"] = int(metadata.get("merged_count", 0)) + 1
        # 任务书 2.3：合并时保留原始信息，供后续撤销/恢复。
        merged_contents = list(metadata.get("merged_contents", []))
        if incoming.content != existing.content and incoming.content not in merged_contents:
            merged_contents.append(incoming.content)
        if merged_contents:
            metadata["merged_contents"] = merged_contents[-8:]

        merged_type = existing.type
        if existing.type is MemoryType.INFERENCE:
            merged_type = MemoryType.INFERENCE

        # 推测不拉高已确立事实的置信度（任务书 2.1b）。
        if incoming.is_inference and not existing.is_inference:
            confidence = existing.confidence
        else:
            confidence = max(existing.confidence, incoming.confidence)

        return existing.with_changes(
            type=merged_type,
            confidence=confidence,
            importance=max(existing.importance, incoming.importance),
            frequency=existing.frequency + max(1, incoming.frequency),
            keywords=tuple(dict.fromkeys(existing.keywords + incoming.keywords)),
            updated_at=moment,
            last_verified_at=moment,
            metadata=metadata,
        )

    async def save(self, memory: Memory) -> None:
        row = memory.to_row()
        existing = await self.get(memory.id)
        if (
            existing is not None
            and existing.type is MemoryType.INFERENCE
            and memory.type is MemoryType.FACT
        ):
            # INFERENCE 永远不能自动升级成 FACT：静默保持原类型。
            memory = memory.with_changes(type=MemoryType.INFERENCE)
            row = memory.to_row()
        await self._db.execute(
            """
            INSERT INTO memories
                (id, type, content, confidence, source, importance,
                 created_at, updated_at, last_verified_at, expires_at, metadata,
                 status, relevance, frequency, usage_count, future_value,
                 relationship_value, last_used_at, source_type, source_id,
                 keywords, reactivation_count, last_reactivated_at, conflict,
                 validity, original_text, is_user_stated, is_inference, user_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                type = excluded.type,
                content = excluded.content,
                confidence = excluded.confidence,
                source = excluded.source,
                importance = excluded.importance,
                updated_at = excluded.updated_at,
                last_verified_at = excluded.last_verified_at,
                expires_at = excluded.expires_at,
                metadata = excluded.metadata,
                status = excluded.status,
                relevance = excluded.relevance,
                frequency = excluded.frequency,
                usage_count = excluded.usage_count,
                future_value = excluded.future_value,
                relationship_value = excluded.relationship_value,
                last_used_at = excluded.last_used_at,
                source_type = excluded.source_type,
                source_id = excluded.source_id,
                keywords = excluded.keywords,
                reactivation_count = excluded.reactivation_count,
                last_reactivated_at = excluded.last_reactivated_at,
                conflict = excluded.conflict,
                validity = excluded.validity,
                original_text = excluded.original_text,
                is_user_stated = excluded.is_user_stated,
                is_inference = excluded.is_inference,
                user_id = excluded.user_id
            """,
            tuple(row[key] for key in (
                "id", "type", "content", "confidence", "source", "importance",
                "created_at", "updated_at", "last_verified_at", "expires_at",
                "metadata", "status", "relevance", "frequency", "usage_count",
                "future_value", "relationship_value", "last_used_at",
                "source_type", "source_id", "keywords", "reactivation_count",
                "last_reactivated_at", "conflict",
                "validity", "original_text", "is_user_stated", "is_inference",
                "user_id",
            )),
        )

    upsert = save

    async def touch(self, memory: Memory) -> Memory:
        moment = self._clock()
        updated = memory.with_changes(updated_at=moment, last_verified_at=moment)
        await self.save(updated)
        return updated

    async def mark_used(self, memory: Memory, *, now: datetime | None = None) -> Memory:
        """被检索/引用一次：使用次数 +1，最近使用时间刷新。"""
        moment = now or self._clock()
        updated = memory.with_changes(
            usage_count=memory.usage_count + 1,
            last_used_at=moment,
            frequency=memory.frequency + 1,
        )
        await self.save(updated)
        return updated

    # -- 状态阶梯 ---------------------------------------------------------- #
    async def set_status(
        self,
        memory: Memory,
        status: MemoryStatus | str,
        *,
        now: datetime | None = None,
    ) -> Memory:
        """只允许向前降一级，或恢复为 ACTIVE。"""
        target = MemoryStatus.parse(status)
        moment = now or self._clock()
        current = STATUS_ORDER.index(memory.status)
        wanted = STATUS_ORDER.index(target)
        if target is not MemoryStatus.ACTIVE and wanted != current + 1:
            raise ValueError(
                f"记忆状态只能逐级降级或恢复：{memory.status.value} -> {target.value}"
            )
        updated = memory.with_changes(status=target, updated_at=moment)
        await self.save(updated)
        return updated

    async def restore(
        self, memory: Memory, *, now: datetime | None = None, reason: str = ""
    ) -> Memory:
        """把软删除/过期的记忆拉回 ACTIVE，并记一次重新激活。"""
        moment = now or self._clock()
        metadata = dict(memory.metadata)
        if reason:
            metadata["last_reactivation_reason"] = reason
        updated = memory.with_changes(
            status=MemoryStatus.ACTIVE,
            reactivation_count=memory.reactivation_count + 1,
            last_reactivated_at=moment,
            updated_at=moment,
            metadata=metadata,
        )
        await self.save(updated)
        return updated

    # -- 关系 -------------------------------------------------------------- #
    async def add_relation(
        self,
        from_id: str,
        to_id: str,
        kind: str = "RELATED",
        *,
        now: datetime | None = None,
    ) -> None:
        if kind not in RELATION_KINDS:
            raise MemoryRelationError(f"未知的记忆关系类型: {kind}")
        if from_id == to_id:
            raise MemoryRelationError("记忆不能和自己建立关系")
        await self._db.execute(
            """
            INSERT OR IGNORE INTO memory_relations (from_id, to_id, kind, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (from_id, to_id, kind, (now or self._clock()).isoformat()),
        )

    async def relations_of(self, memory_id: str) -> list[tuple[str, str]]:
        rows = await self._db.fetch_all(
            "SELECT from_id, to_id, kind FROM memory_relations "
            "WHERE from_id = ? OR to_id = ?",
            (memory_id, memory_id),
        )
        return [(str(row["from_id"]), str(row["to_id"]), str(row["kind"])) for row in rows]

    async def find_conflicts(self) -> list[Memory]:
        rows = await self._db.fetch_all(
            "SELECT * FROM memories WHERE conflict = 1 AND status IN ('ACTIVE', 'LOW_VALUE')"
        )
        return [Memory.from_row(row) for row in rows]

    async def mark_conflict(self, memory: Memory, *, flag: bool = True) -> Memory:
        updated = memory.with_changes(conflict=flag, updated_at=self._clock())
        await self.save(updated)
        return updated

    # -- 来源追溯 / 版本历史 ------------------------------------------------ #
    async def record_history(
        self,
        old: Memory,
        new: Memory,
        *,
        action: str,
        reason: str = "",
    ) -> None:
        """给一条记忆写一次版本历史（任务书 2.1c：修改保留历史版本）。"""
        changed: list[str] = []
        if old.content != new.content:
            changed.append("content")
        if old.type is not new.type:
            changed.append("type")
        if old.confidence != new.confidence:
            changed.append("confidence")
        if old.importance != new.importance:
            changed.append("importance")
        if old.status is not new.status:
            changed.append("status")
        if not changed:
            return
        await self._db.execute(
            """
            INSERT INTO memory_history
                (memory_id, action, old_content, new_content, reason,
                 changed_fields, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                new.id,
                action,
                old.content,
                new.content,
                reason,
                json.dumps(changed, ensure_ascii=False),
                self._clock().isoformat(),
            ),
        )

    async def history_of(self, memory_id: str, limit: int = 20) -> list[dict[str, Any]]:
        """读取某条记忆的版本历史，最近优先。"""
        rows = await self._db.fetch_all(
            """
            SELECT * FROM memory_history
            WHERE memory_id = ? ORDER BY id DESC LIMIT ?
            """,
            (memory_id, max(1, int(limit))),
        )
        out: list[dict[str, Any]] = []
        for row in rows:
            try:
                changed = json.loads(row["changed_fields"] or "[]")
            except json.JSONDecodeError:
                changed = []
            out.append(
                {
                    "action": row["action"],
                    "old_content": row["old_content"],
                    "new_content": row["new_content"],
                    "reason": row["reason"],
                    "changed_fields": changed,
                    "created_at": row["created_at"],
                }
            )
        return out

    # -- 冲突记录（任务书 2.1e：保留冲突信息，可裁决） --------------------- #
    async def record_conflict(
        self, left_id: str, right_id: str, *, now: datetime | None = None
    ) -> None:
        await self._db.execute(
            """
            INSERT OR IGNORE INTO memory_conflicts (left_id, right_id, created_at)
            VALUES (?, ?, ?)
            """,
            (left_id, right_id, (now or self._clock()).isoformat()),
        )

    async def open_conflicts(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = await self._db.fetch_all(
            "SELECT * FROM memory_conflicts WHERE status = 'OPEN' ORDER BY id DESC LIMIT ?",
            (max(1, int(limit)),),
        )
        return [
            {
                "left_id": row["left_id"],
                "right_id": row["right_id"],
                "status": row["status"],
                "created_at": row["created_at"],
                "resolved_by": row["resolved_by"],
                "resolution": row["resolution"],
            }
            for row in rows
        ]

    async def resolve_conflict(
        self,
        left_id: str,
        right_id: str,
        *,
        resolved_by: str = "",
        resolution: str = "",
        keep_id: str | None = None,
        now: datetime | None = None,
    ) -> None:
        """裁决一对冲突：可指定保留哪一方，另一方标记为 SUPERSEDED（可恢复）。

        任务书 2.1f：用户主动纠正的一方优先。裁决不改动记忆内容本身，
        只关闭冲突记录并（可选）降级被替代的一方，原信息仍保留在库里。
        """
        moment = now or self._clock()
        await self._db.execute(
            """
            UPDATE memory_conflicts
            SET status = 'RESOLVED', resolved_by = ?, resolved_at = ?, resolution = ?
            WHERE (left_id = ? AND right_id = ?) OR (left_id = ? AND right_id = ?)
            """,
            (
                resolved_by,
                moment.isoformat(),
                resolution,
                left_id,
                right_id,
                right_id,
                left_id,
            ),
        )
        if keep_id:
            other = right_id if keep_id == left_id else left_id
            other_memory = await self.get(other)
            if other_memory is not None and other_memory.status is MemoryStatus.ACTIVE:
                metadata = dict(other_memory.metadata)
                metadata["superseded_by"] = keep_id
                await self.save(
                    other_memory.with_changes(
                        status=MemoryStatus.LOW_VALUE,
                        conflict=False,
                        metadata=metadata,
                        updated_at=moment,
                    )
                )

    async def _step_to(
        self, memory: Memory, target: MemoryStatus, moment: datetime
    ) -> Memory:
        current = memory
        while STATUS_ORDER.index(current.status) < STATUS_ORDER.index(target):
            next_status = STATUS_ORDER[STATUS_ORDER.index(current.status) + 1]
            current = await self.set_status(current, next_status, now=moment)
        return current

    # -- 衰减与整理 -------------------------------------------------------- #
    async def sweep(self, *, now: datetime | None = None, limit: int = 200) -> list[Memory]:
        """按价值把记忆逐级降档（ACTIVE→LOW_VALUE→SOFT_DELETED→EXPIRED）。"""
        from .scoring import value_of

        moment = now or self._clock()
        changed: list[Memory] = []
        for memory in await self.list(limit=limit):
            value = value_of(memory, moment, self._config)
            target: MemoryStatus | None = None
            if value < self._config.expire_threshold:
                target = MemoryStatus.EXPIRED
            elif value < self._config.soft_delete_threshold:
                target = MemoryStatus.SOFT_DELETED
            elif value < self._config.low_value_threshold:
                target = MemoryStatus.LOW_VALUE
            if target is None or target is memory.status:
                continue
            changed.append(await self._step_to(memory, target, moment))
        return changed

    async def consolidate(
        self, *, now: datetime | None = None, limit: int = 200
    ) -> list[Memory]:
        """保守整理：同类型且几乎相同的记忆合并，旧条目归档，不删。

        合并前记录版本历史、保留原始信息（merged_contents），保证可恢复。
        """
        moment = now or self._clock()
        memories = await self.list(limit=limit)
        consumed: set[str] = set()
        archived: list[Memory] = []
        for index, older in enumerate(memories):
            if older.id in consumed:
                continue
            for newer in memories[index + 1 :]:
                if newer.id in consumed:
                    continue
                if older.type is not newer.type:
                    continue
                if older.conflict or newer.conflict:
                    continue
                if (
                    similarity(older.content, newer.content)
                    < self._config.consolidate_threshold
                ):
                    continue
                merged_contents = list(older.metadata.get("merged_contents", []))
                if newer.content != older.content and newer.content not in merged_contents:
                    merged_contents.append(newer.content)
                merged = older.with_changes(
                    confidence=max(older.confidence, newer.confidence),
                    importance=max(older.importance, newer.importance),
                    frequency=older.frequency + newer.frequency,
                    keywords=tuple(
                        dict.fromkeys([*older.keywords, *newer.keywords])
                    )[:12],
                    updated_at=moment,
                    last_verified_at=moment,
                    metadata={
                        **dict(older.metadata),
                        "merged_contents": merged_contents[-8:],
                        "consolidated": int(older.metadata.get("consolidated", 0)) + 1,
                    },
                )
                await self.record_history(
                    older, merged, action="CONSOLIDATE",
                    reason=f"与相似记忆 {newer.id} 合并",
                )
                await self.save(merged)
                await self.add_relation(merged.id, newer.id, "MERGED_INTO", now=moment)
                archived.append(
                    await self._step_to(newer, MemoryStatus.ARCHIVED, moment)
                )
                consumed.add(newer.id)
        return archived

    # -- 时间过期与质量体检（任务书 2.2 / 2.4） --------------------------- #
    async def expire_overdue(
        self, *, now: datetime | None = None, limit: int = 1000
    ) -> list[Memory]:
        """把到了 expires_at 的记忆逐级降档到 EXPIRED（可恢复，不删除）。"""
        moment = now or self._clock()
        rows = await self._db.fetch_all(
            """
            SELECT id FROM memories
            WHERE status IN ('ACTIVE', 'LOW_VALUE')
              AND expires_at IS NOT NULL AND expires_at <= ?
            LIMIT ?
            """,
            (moment.isoformat(), max(1, int(limit))),
        )
        changed: list[Memory] = []
        for row in rows:
            memory = await self.get(str(row["id"]))
            if memory is None:
                continue
            changed.append(await self._step_to(memory, MemoryStatus.EXPIRED, moment))
        return changed

    async def assess_quality(
        self, *, now: datetime | None = None, limit: int = 300
    ) -> dict[str, Any]:
        """记忆质量体检：只报告、不删除（任务书 2.4）。

        返回各类问题的记忆 id 清单：
        duplicates（近似重复）、conflicts（矛盾）、expired（已过期）、
        unknown_source（来源不明）、stale（长期无价值但仍在 ACTIVE）。
        """
        from .scoring import value_of

        moment = now or self._clock()
        usable = await self.list(statuses=USABLE_STATUSES, limit=limit)
        report: dict[str, Any] = {
            "duplicates": [],
            "conflicts": [],
            "expired": [],
            "unknown_source": [],
            "stale": [],
            "count": len(usable),
        }
        pair_keys: set[frozenset[str]] = set()
        for index, memory in enumerate(usable):
            if memory.conflict:
                report["conflicts"].append(memory.id)
            if memory.expires_at is not None and memory.expires_at <= moment:
                report["expired"].append(memory.id)
            if memory.source_type in ("SYSTEM_OBSERVATION",) and (
                not memory.source or memory.source == "system"
            ):
                report["unknown_source"].append(memory.id)
            if value_of(memory, moment, self._config) < self._config.low_value_threshold:
                report["stale"].append(memory.id)
            for other in usable[index + 1 :]:
                if memory.type is not other.type:
                    continue
                key = frozenset((memory.id, other.id))
                if key in pair_keys:
                    continue
                if looks_conflicting(memory.content, other.content):
                    continue
                if (
                    similarity(memory.content, other.content)
                    >= self._config.duplicate_threshold
                ):
                    if len(report["duplicates"]) < 50:
                        report["duplicates"].append([memory.id, other.id])
                    pair_keys.add(key)
        return report


__all__ = [
    "MemoryLimitError",
    "MemoryRelationError",
    "MemoryStore",
    "RELATION_KINDS",
    "default_expiry",
]
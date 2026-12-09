"""AstrBot 插件入口：把 AstrBot 消息事件桥接进 autonomous_agent 自主思考系统。

真实 AstrBot 4.x 插件 API（已在本机 AstrBot 4.29.3 核对）：
- ``astrbot.api.event.filter.event_message_type`` 注册事件监听；
- ``AstrMessageEvent`` 提供 ``message_str`` / ``get_sender_id()`` /
  ``get_group_id()`` / ``session_id`` / ``unified_msg_origin`` /
  ``is_private_chat()``；
- 主动发送用 ``context.send_message(unified_msg_origin, MessageChain)``。

本插件只做"桥接"，不做任何业务判断：把 AstrBot 事件转成
``IncomingMessage`` 推进 ``AstrBotQQAdapter`` 的收件箱，由 Agent 的
poll loop 取出后走完整的状态机 / 校验 / 护栏流程。
"""

from __future__ import annotations

import asyncio
import os
import uuid
from datetime import datetime, timezone

from astrbot.api import star
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.message_components import Plain
from astrbot.core.message.message_event_result import MessageChain

from autonomous_agent.config import load_config
from autonomous_agent.core.agent import Agent
from autonomous_agent.qq.adapter import (
    AstrBotQQAdapter,
    IncomingMessage,
    OutgoingMessage,
    SendResult,
)


def _conversation_id(event: AstrMessageEvent) -> str:
    """群聊与私聊的上下文隔离（任务书 六.5）。

    私聊记为 ``private:{user_id}``，群聊记为 ``group:{group_id}``，两边互不串线，
    也避免把不同用户的记忆混在一起。
    """
    if not event.is_private_chat():
        gid = event.get_group_id()
        if gid:
            return f"group:{gid}"
    uid = event.get_sender_id() or event.session_id
    return f"private:{uid}"


class AutonomousThinking(star.Star):
    def __init__(self, context: star.Context) -> None:
        super().__init__(context)
        self._adapter: AstrBotQQAdapter | None = None
        self._agent: Agent | None = None
        # conversation_id -> unified_msg_origin，供主动联系时按会话发送。
        self._session_map: dict[str, str] = {}
        self._lock = asyncio.Lock()

    async def _ensure_agent(self) -> None:
        """懒加载 + 单例：避免 AstrBot 热重载时重复起 Agent / Scheduler。"""
        if self._agent is not None:
            return
        async with self._lock:
            if self._agent is not None:
                return
            config = load_config(os.environ.get("AGENT_CONFIG"))
            config.qq.enabled = True
            config.qq.adapter = "astrbot"
            adapter = AstrBotQQAdapter()
            adapter.bind_sender(self._send)
            agent = Agent(config, qq=adapter)
            await agent.start(background=True)
            self._adapter = adapter
            self._agent = agent

    async def _send(self, message: OutgoingMessage) -> SendResult:
        """把 Agent 要发的消息通过 AstrBot platform 真正发出去。"""
        session = self._session_map.get(message.conversation_id)
        if not session:
            return SendResult(ok=False, error=f"未知会话: {message.conversation_id}")
        try:
            await self.context.send_message(
                session, MessageChain([Plain(message.content)])
            )
            return SendResult(ok=True)
        except Exception as exc:  # noqa: BLE001 - 发送失败回传给 Agent 记日志
            return SendResult(ok=False, error=str(exc))

    @filter.event_message_type(filter.EventMessageType.ALL)
    async def on_message(self, event: AstrMessageEvent) -> None:
        await self._ensure_agent()
        cid = _conversation_id(event)
        # 记录会话映射，供主动联系（SPEAK）按 conversation_id 找回 unified_msg_origin。
        self._session_map[cid] = event.unified_msg_origin
        assert self._adapter is not None
        self._adapter.push_incoming(
            IncomingMessage(
                conversation_id=cid,
                # 真实 AstrBot 不重复投递事件，用 uuid 生成唯一 message_id。
                message_id=f"astrbot-{uuid.uuid4().hex}",
                user_id=event.get_sender_id() or event.session_id,
                content=event.message_str,
                received_at=datetime.now(timezone.utc),
                is_group=not event.is_private_chat(),
                group_id=event.get_group_id() or None,
                raw={"unified_msg_origin": event.unified_msg_origin},
            )
        )

    async def terminate(self) -> None:
        """插件卸载时停掉 Agent（cancel worker/tick/poll，关闭数据库）。"""
        if self._agent is not None:
            await self._agent.stop()
            self._agent = None
            self._adapter = None

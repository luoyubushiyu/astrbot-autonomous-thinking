# 自主思考系统 V2.0 升级 —— 进度存档

> 本文件是跨模型续作的进度存档。接手的模型请先通读本文件，再按"下一步"继续。
> 任务书原文：`D:\Documents\autonomous_thinking_v2_dsh_prompt.md`
> 项目根目录：`D:\dsh-1\github-upload\astrbot-autonomous-thinking`
> 所有改动都未提交 git（working tree 里改了 6 个文件 + 新增 1 个）。

---

## 一、任务是什么

把本地 AstrBot 自主思考系统按任务书做 V2.0 升级，六阶段：
1. 源码审查
2. 记忆系统可靠性升级（P0）
3. 自主思考质量升级（P0）
4. 情绪 + 主动联系升级（P1）
5. 真实 AstrBot 接入
6. 测试与验收 + 交付文档

硬约束：不推倒重写、不删现有功能、不无脑加模块、改库要迁移、改格式要兼容旧数据、不静默丢用户记忆、不让 LLM 绕过程序护栏。

---

## 二、当前进度总览

| 阶段 | 状态 |
|---|---|
| 一 源码审查 | ✅ 完成（4 个 subagent 分线审查 + 本人通读核心代码） |
| 二 记忆系统升级 | 🔶 进行中（见下，约 60%） |
| 三 自主思考升级 | ⬜ 未开始（方案已定） |
| 四 情绪 + 联系升级 | ⬜ 未开始（方案已定） |
| 五 AstrBot 接入 | ⬜ 未开始（已摸清现状） |
| 六 测试与交付 | ⬜ 未开始 |

基线：`py -3 -m unittest discover -s autonomous_agent\tests -t . -p 'test_*.py'` → **293 tests OK**（Python 3.13.3，用 `py -3`，裸 `python` 命令不可用）。注意 unittest 输出走 stderr，PowerShell 会显示 exit 1，但正文 "OK" 即通过。

---

## 三、第一阶段审查结论（关键发现，务必记住）

架构已经相当完整：Thought/Memory/Topic/Curiosity/Emotion/Diary/Contact/Scheduler/StateMachine/BehaviorGuard 全都在，状态机、迁移框架（PRAGMA user_version，现到 v6，本次已加到 v7）、三重护栏（Validator→Guard→ContactManager）都扎实。

### 记忆线（P0）核心问题
1. **来源语义被硬编码破坏**：`thought_engine.py` 的 `_save_memory_candidates` 里 `source_type` 恒为 `"THOUGHT"`，导致"用户明说的 FACT"被 validator 降级成 INFERENCE，用户陈述与 AI 推测混同（任务书 2.1a/f 的第一刀）。
2. `source_id` 在用户消息场景存的是 `user_id` 不是消息 ID（`ingest_user_message`）。
3. 无版本历史（save 原地 upsert 覆盖）、无 `is_user_stated`/`is_inference` 显式字段。
4. `expires_at` 字段空转（全项目从未赋值）= 记忆默认永久有效。
5. 合并只靠 bigram 文本相似度，无语义判断，且 `store.add()` 绕过 `looks_conflicting`（矛盾记忆会被合并）。
6. 冲突只打单边标志，无 memory_conflicts 表、无裁决、无"用户纠正更高优先级"。

### 思考线（P0）关键结论
- 状态机/连续性骨架完整（TXT+JSON 双写、追加式 history、Disposition 有 CONTINUE/WAIT/RESOLVED/DRAWER/DIARY/SPEAK）。
- 缺：① CONTINUE 无硬上限会无限循环；② 连续重复结论/无新增信息检测缺失；③ 六项价值评估（2.5）程序侧后验校验缺失；④ WAIT 的 WAITING 状态会被遗忘机制 stale 惩罚提前 EXPIRED（等待价值未被保护）；⑤ `new_questions` 每轮整体覆盖丢历史未解决问题。

### 情绪/联系线（P1）关键结论
- 情绪→行为倾向通道是断的：`EmotionState.drift()`/`emotion_drift` 死代码，`agent._send_contact` 不传；`decay()` 只在启动恢复时调用，运行期不自然恢复；无情绪变化历史；`on_ignored`/`on_new_finding` 死代码。
- 语义去重（4.3）未真实现：`contact/manager.py` 用 bigram，任务书三例句命中不了。
- 降频是硬切断（`consecutive_no_reply_limit`==`silent_after_consecutive`==3），无渐进退避；缺"用户可能在忙/更合适选择/负面归因防护"。

### QQ/可观测性线关键结论
- **真实 AstrBot 适配 = 未实现**：`qq/adapter.py` 只有抽象接口 + Mock，全仓无 `import astrbot`，`create_qq_adapter` 只认 `mock`，config 校验只放行 `mock`。
- **配置入口 P0 bug**：`config.py` 的 `default_config_path()` 返回 `autonomous_agent/config.json`（包内，不存在），而唯一 `config.json` 在项目根，启动脚本又不传 `--config`，导致根 config.json 被静默忽略。
- 多用户记忆混淆（memories 表无 user_id 维度）；`messages.message_id` 全局 UNIQUE（应 (conversation_id,message_id) 复合）。
- 5.1 结构化日志字段（logger.py `_EXTRA_FIELDS`）定义了但基本没接线；5.2 管理员调试接口未实现（只有 `Agent.stats()` 摘要）。

---

## 四、第二阶段（记忆升级）已完成与待办

### 已改文件（未提交）

1. **`autonomous_agent/database/migrations.py`** — 新增 **migration v7** `memory_provenance_validity_history`：
   - `memories` 加列：`validity`、`original_text`、`is_user_stated`、`is_inference`。
   - 回填旧数据（按 type/source_type 推 is_inference/is_user_stated/validity）。
   - 新建表 `memory_history`（版本历史）、`memory_conflicts`（冲突记录，status OPEN/RESOLVED/SUPERSEDED）。
2. **`autonomous_agent/memory/models.py`** — 新增 `MemoryValidity` 枚举（SHORT_TERM/LONG_TERM/STABLE_FACT/TEMPORARY/UNCONFIRMED）、`default_validity()`、`_parse_validity()`；`Memory` dataclass 加 `validity/original_text/is_user_stated/is_inference`；`create()`/`to_row()`/`from_row()` 已适配并自动推断 is_inference/validity。
3. **`autonomous_agent/memory/conflict.py`**（新增）— 把 `looks_conflicting` 抽成共享纯函数（避免 store↔validator 循环 import）。
4. **`autonomous_agent/memory/validator.py`** — `looks_conflicting` 改为从 conflict.py 导入（删本地重复实现）。
5. **`autonomous_agent/memory/store.py`** — 大幅增强：
   - `save()` SQL 已加 4 个新列。
   - `add()` 重写：先 `looks_conflicting` 判冲突（`_store_conflict` 保留两条+互标+CONTRADICTS 关系+写 memory_conflicts），相似度 ≥ `merge_min_similarity` 才合并，否则保守新建。
   - `_merge()` 保留 `merged_contents` 原始信息 + 推测不拉高事实置信度。
   - 新增 `record_history()` / `history_of()`（版本历史）、`_record_conflict()` / `open_conflicts()` / `resolve_conflict()`（冲突裁决，用户纠正优先）。
   - 新增 `expire_overdue()`（时间过期降档 EXPIRED）、`assess_quality()`（质量体检：重复/矛盾/过期/来源不明/长期无价值，只报不删）。
   - `consolidate()` 记录版本历史 + 保留 merged_contents。
6. **`autonomous_agent/config.py`** — `MemoryConfig` 加：`merge_min_similarity=0.95`、`short_term_ttl_days=7`、`long_term_ttl_days=365`、`temporary_ttl_days=3`、`unconfirmed_ttl_days=14`、`quality_every_ticks=60`，并加校验。
7. **`autonomous_agent/core/thought_engine.py`** — 只改了一半：`ingest_user_message` 已加 `message_id` 参数 + EVENT 记忆带 `original_text/is_user_stated=True/source_id=message_id or user_id`。

### 第二阶段还没做（接手先做这个）

1. **接线来源语义（最关键，还没做）**：`thought_engine.py` 的 `_save_memory_candidates` + `_create_memory` 还没改。要让它：
   - 判断 `thought.source == "USER_MESSAGE"`（或 `thought.metadata.get("origin_message_id")`）→ 用户来源。
   - 用户来源且候选内容与 `thought.content`（用户原话）相似度 ≥ 0.7 → `source_type="USER_MESSAGE"`、`is_user_stated=True`、`source_id=origin_message_id`、`original_text=用户原话`；否则 `source_type="THOUGHT"`、`is_inference=True`。
   - 在 `ingest_user_message` 创建 Thought 时把 `metadata["origin_message_id"]=message_id`、`metadata["origin_text"]=content` 塞进 Thought（`Thought.create` 不接受 metadata 参数，用 `.with_changes(metadata=...)` 补）。
2. **`agent.py` 的 `_on_user_message`** 要把 `message_id=incoming.message_id` 传进 `ingest_user_message`（当前没传）。
3. 把 `expire_overdue()` + `assess_quality()` 接入 `_maintain_memories`（按 `quality_every_ticks` 节拍跑，记 metric + 日志）。
4. 用户纠正高优先级：validator/conflict 路径里，用户明确陈述（is_user_stated）与已有 INFERENCE 冲突时，优先保留用户版本、把旧 INFERENCE 降级（`resolve_conflict(keep_id=用户版本)`）。
5. 写第二阶段测试（新文件，如 `tests/test_memory_v2.py`）：同义不同义不合并、矛盾不合并、用户纠正优先、过期重激活、合并后历史可查/可恢复、validity→expires 赋值、质量体检报告。

---

## 五、后续阶段方案（已想清楚，可直接执行）

### 第三阶段 自主思考
- config `thought` 加 `max_consecutive_thinks`（建议 3~5）。
- 新增 `thought/progress.py`（或直接在 thought_engine）实现：每次推进后把新 `insight` 与 ThinkingState 历史/上轮 current_thinking 做 `similarity`，重复/无新增信息 → 程序强制 WAIT 或 RESOLVED；连续 CONTINUE 计数超上限 → 强制 WAIT。
- 六项价值评估（2.5）：程序侧后验（有新信息？解决原问题？新问题？重复？信息够？值得继续？）→ 产出 refined disposition，写进 thought metadata 供 5.1 日志。
- WAIT 保护：WAITING 状态豁免遗忘 stale 惩罚（forgetting.py 的 SWEEPABLE 排除 WAITING）。
- `new_questions` 改追加式累积（merge 而非覆盖）。
- RESOLVED → 自动归档；`_pick` 低分兜底改成单条也生效。

### 第四阶段 情绪+联系
- 接 `emotion_drift`：`agent._send_contact` 传 drift；运行期 tick 里调用 decay 做自然恢复。
- 情绪变化记录（新表或复用 metrics，加 reason 字段）。
- 语义去重：`contact/manager.py` 去重升级（LLM embedding 或同义归一化，保留 bigram 预筛）；补三例句测试。
- 递进降频：`consecutive_no_reply_limit < silent_after_consecutive`，per-conversation 降频。
- 负面归因防护（THINK prompt/validator 拦"用户讨厌我"类 INFERENCE）。
- 主动联系补 `_check_send` 或 known_conversation_ids 校验。

### 第五阶段 AstrBot 接入
- 新增 `AstrBotQQAdapter(QQAdapter)`：内部 asyncio.Queue，事件回调 push IncomingMessage；conversation_id 规范 `private:{user_id}` / `group:{group_id}`；send_message 按前缀路由。
- 新增 AstrBot 插件入口（`metadata.yaml` + Star `on_event` 装饰器，模块级 Agent 单例 + 先停后启防重复）。
- 修配置入口 bug（`default_config_path` 指向项目根 config.json）。
- 多用户隔离：memories 加 user_id 维度 + 全链路过滤；`messages` 唯一约束改复合（新增迁移版本 v8）。
- AstrBot 侧接口名（sender.user_id / is_group_message() / 原始消息 id）待接入时核验。

### 第六阶段 测试+交付
- 跑全量 unittest；写 7.1/7.2/7.3/7.4 新用例；旧数据兼容测试；长时模拟（模拟时间）。
- 产出交付文档：架构分析、修改清单、迁移说明、测试报告、未实现项、AstrBot 部署方法。

---

## 六、接手第一件事（checklist）

1. 读 `V2_UPGRADE_PROGRESS.md`（本文件）。
2. 跑一次基线测试确认没被我改坏：`cd D:\dsh-1\github-upload\astrbot-autonomous-thinking; py -3 -m unittest discover -s autonomous_agent\tests -t . -p 'test_*.py'`。
3. 完成"第四节 第二阶段还没做"的 1~5 条。
4. 再按第五节顺序推进第三、四、五、六阶段。

> 备注：记忆 upgrade 目前可能处于"改了 schema+模型+store，但接线没接完"的中间态；跑测试前先补完接线，否则部分记忆写入测试可能失败。

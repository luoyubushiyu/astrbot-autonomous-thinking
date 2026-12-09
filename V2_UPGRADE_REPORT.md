# 自主思考系统 V2.0 升级 —— 交付报告

> 项目：`D:\dsh-1\github-upload\astrbot-autonomous-thinking`
> 任务书：`D:\Documents\autonomous_thinking_v2_dsh_prompt.md`
> 基线：293 个测试全过（Python 3.13.3，`py -3`）
> 交付：320 个测试全过，改动 13 个文件 + 新增 6 个源文件 + 5 个测试文件 + `astrbot_plugin/` 插件入口。

---

## 一、修改前架构分析（第一阶段审查结论）

原项目已是一个结构完整的闭环系统，模块齐全：

```
事件 → Agent → Context → LLM → JSON → Schema Validator → (Thought 校验)
     → Behavior Guard → Executor
```

- **已扎实**：状态机（IDLE/THINKING/WAITING/SILENT/NIGHT/…）、迁移框架（`PRAGMA user_version`，v1~v6）、三重护栏（Validator→Guard→ContactManager）、TXT+JSON 双写思考连续性、Thought 生命周期（11 状态 + Disposition 映射）。
- **P0 缺陷（记忆）**：来源语义被硬编码破坏（`_save_memory_candidates` 的 `source_type` 恒为 `THOUGHT`，用户明说的 FACT 被降级成推测）；无 `is_user_stated`/`is_inference` 显式字段；无版本历史；`expires_at` 空转（记忆默认永久有效）；合并只靠 bigram、`store.add()` 绕过冲突检测；无冲突裁决、无"用户纠正优先"。
- **P0 缺陷（思考）**：CONTINUE 无上限会无限循环；无"连续重复结论/无新增信息"检测；无六项价值评估后验；WAIT 的 WAITING 状态会被遗忘机制误杀；`new_questions` 每轮覆盖丢历史。
- **P1 缺陷（情绪/联系）**：情绪→行为倾向通道断（`drift()` 死代码）；`decay()` 只在启动跑一次、运行期不自然恢复；无情绪变化留痕；语义去重未实现（纯 bigram）；降频是硬切断；缺"用户可能在忙/负面归因防护"。
- **接入/可观测性**：真实 AstrBot 适配=未实现（只有 Mock）；**配置入口 bug**（`default_config_path` 指向不存在的包内 config.json，根 config.json 被静默忽略）；多用户记忆混淆（memories 无 user_id）；`messages.message_id` 全局唯一（跨会话误去重）；5.2 管理员调试接口只有 `stats()` 摘要。

---

## 二、修改后架构说明

在**不推倒重写**的前提下，对四条线做了针对性加固：

1. **记忆可靠性**：新增 `MemoryValidity`（时间有效性分类）+ `memory_history`（版本历史）+ `memory_conflicts`（冲突记录）两张表；记忆带 `original_text` / `is_user_stated` / `is_inference` / `user_id`；合并改为"语义保守 + 保留原始信息 + 冲突不覆盖"；新增时间过期扫描与质量体检（只降级不删除）。
2. **思考质量**：新增 `thought/progress.py` 做程序侧后验评估——检测"重复结论"与"CONTINUE 硬上限"，命中则强制 WAIT；WAITING 从遗忘扫描中豁免；`new_questions` 追加累积。
3. **情绪/联系**：接上 `emotion_drift`（情绪只抬优先级不直接发消息）、运行期 `decay` 自然恢复、情绪快照指标；主动联系加"价值下限 + 渐进降频 + 语义去重接口 + 负面归因防护"。
4. **接入**：新增 `AstrBotQQAdapter`（桥接真实 AstrBot 事件，零 astrbot 依赖）+ `astrbot_plugin/` 插件入口；记忆加 `user_id` 维度做多用户隔离；修复配置入口 bug；新增 `Agent.debug_snapshot()` + `--debug` CLI。

关键原则保持不变：**LLM 只产出建议，程序负责所有落地与护栏；任何失败安全回退；遗忘/整理一律软删除可恢复。**

---

## 三、修改文件清单与原因

### 修改的 13 个文件

| 文件 | 修改原因 |
|---|---|
| `autonomous_agent/database/migrations.py` | 新增 **migration v7**（记忆来源追溯/时间有效性/版本历史/冲突记录）与 **v8**（`memories.user_id` 多用户隔离） |
| `autonomous_agent/memory/models.py` | 新增 `MemoryValidity` 枚举、`default_validity()`；`Memory` 加 `validity/original_text/is_user_stated/is_inference/user_id` 字段并适配 `create/to_row/from_row` |
| `autonomous_agent/memory/store.py` | `save()` 写入新列；`add()` 冲突不覆盖 + 保守合并 + 默认过期；新增 `record_history/history_of/record_conflict/open_conflicts/resolve_conflict/expire_overdue/assess_quality`；`find_similar/search` 支持 `user_id` 过滤 |
| `autonomous_agent/memory/validator.py` | `looks_conflicting` 抽到 `conflict.py`；新增负面归因防护（INFERENCE + "讨厌我" 不保存） |
| `autonomous_agent/core/thought_engine.py` | 接入来源追溯（用户原话落库带 `is_user_stated`/`original_text`/`user_id`）；`_candidate_provenance` 区分用户陈述 vs 推测；`_handle_conflict` 用户纠正优先；接入 `assess_progress`（内循环/CONTINUE 上限强制 WAIT）；`new_questions` 累积；运行期情绪 decay；`_maintain_memories` 接入过期扫描 + 质量体检 |
| `autonomous_agent/core/agent.py` | `ingest_user_message` 传 `message_id`；`_send_contact` 传 `emotion_drift`；`_persist_emotion` 记情绪快照；新增 `debug_snapshot()` |
| `autonomous_agent/contact/manager.py` | 联系价值下限 `min_contact_urgency`；渐进降频（动态间隔）；接入 `SemanticDeduper` 语义去重 |
| `autonomous_agent/config.py` | 记忆/思考/联系三块新增配置项 + 校验；修复 `default_config_path` 指向项目根；`qq.adapter` 放行 `astrbot` |
| `autonomous_agent/qq/adapter.py` | 新增 `AstrBotQQAdapter`（桥接真实 AstrBot，群聊/私聊会话隔离） |
| `autonomous_agent/thought/forgetting.py` | `SWEEPABLE` 移除 WAITING（WAIT 是有价值结果，不被误杀） |
| `autonomous_agent/thought/thinking_text.py` | `ThinkingState` 加 `consecutive_continues`（连续思考计数，供内循环检测） |
| `autonomous_agent/llm/prompts.py` | THINK 提示词加负面归因防护规则（沉默 ≠ 讨厌自己） |
| `autonomous_agent/main.py` | 新增 `--debug`（打印管理员调试快照） |

### 新增文件

- `autonomous_agent/memory/conflict.py` —— 冲突判定共享纯函数（避免循环 import）
- `autonomous_agent/thought/progress.py` —— 思考进度评估（内循环/无新增信息/CONTINUE 上限）
- `autonomous_agent/contact/semantic.py` —— 语义去重（归一化精确匹配 + 字符/大二 gram 启发式 + 可注入 LLM 回调）
- `astrbot_plugin/metadata.yaml` + `astrbot_plugin/main.py` —— 真实 AstrBot 插件入口
- 5 个测试文件：`test_memory_v2.py` / `test_thought_v2.py` / `test_contact_v2.py` / `test_phase5.py` / `test_migration_v2.py`

---

## 四、数据库迁移说明

迁移仍走原有 `PRAGMA user_version` 机制，全部**增量、可原子回滚、不改旧数据**：

- **v7 `memory_provenance_validity_history`**：`memories` 加列 `validity/original_text/is_user_stated/is_inference`；回填旧数据（FACT→STABLE_FACT、INFERENCE→UNCONFIRMED、USER_MESSAGE→is_user_stated=1 等）；新建 `memory_history`、`memory_conflicts` 表。
- **v8 `memory_user_isolation`**：`memories` 加列 `user_id TEXT NOT NULL DEFAULT ''` + 索引。旧数据 `user_id=''`（单用户/全局），不丢。

**回滚办法**：迁移只增不回退；升级前备份 `data/agent.db`（`PRAGMA user_version` 已是 8 时，旧程序会拒绝打开并提示升级，不会静默降级破坏）。已用 `test_migration_v2.py` 验证 v6→v8 旧记忆不丢、回填正确。

---

## 五、新增功能说明

1. **记忆来源追溯（2.1）**：用户原话落库带 `is_user_stated=True` + `original_text`（原文）+ `source_id=message_id`；AI 推测落库带 `is_inference=True`；推测永不自动升级为事实。
2. **记忆版本历史（2.1c）**：合并/整理/更新时写 `memory_history`，可查（`history_of`）、可追溯旧内容。
3. **冲突处理（2.1d/e/f）**：冲突不覆盖、双方保留 + `memory_conflicts` 记录；用户明确陈述与旧推测冲突时，用户版本优先、旧推测降级 `SUPERSEDED`。
4. **时间有效性（2.2）**：`validity` 分类 + 默认 TTL（短期 7 天/长期 365 天/临时 3 天/未确认 14 天，稳定事实不自动过期）；`expire_overdue` 定期降级 EXPIRED，可 `restore`。
5. **保守合并 + 质量体检（2.3/2.4）**：相似度低于 `merge_min_similarity` 宁可合并不做；`assess_quality` 定期报告重复/矛盾/过期/来源不明/无价值，只降级不删除。
6. **思考价值评估与终止（2.5/2.6）**：`assess_progress` 检测重复结论 + CONTINUE 硬上限，强制 WAIT；WAIT 不再被遗忘机制误杀。
7. **Thought 连续性（2.7）**：`new_questions` 追加累积，不再覆盖历史未解决问题。
8. **情绪合理化（3.x）**：情绪只抬联系优先级（`emotion_drift`）、运行期自然恢复、变化留痕（指标快照）。
9. **主动联系升级（4.x）**：价值下限、渐进降频、语义去重接口、负面归因防护。
10. **真实 AstrBot 接入（六）**：`AstrBotQQAdapter` + 插件入口，群聊/私聊隔离、多用户记忆隔离、热重载防重复起 Agent。

---

## 六、原有功能兼容性说明

- 所有原有 293 个测试继续通过；原有模块接口未删除、未破坏。
- 记忆检索/去重的 `user_id` 参数**默认 None（不过滤）**，单用户/旧数据行为不变。
- Mock 模式完整保留；`qq.adapter="mock"` 仍是默认。
- 新增配置项均有默认值，旧 `config.json` 不写新字段也能正常加载。
- `default_config_path` 修复后，`python -m autonomous_agent` 现在会正确加载项目根 `config.json`（此前被静默忽略，这是行为修正，不是破坏）。

---

## 七、测试数量及实际通过数量

| 项 | 数量 |
|---|---|
| 原有测试（基线） | 293 |
| 新增测试 | 27（记忆 7 + 思考 7 + 联系 8 + AstrBot/隔离 3 + 迁移 2） |
| **合计** | **320** |
| **实际通过** | **320 / 320（全部通过）** |

运行命令：
```
cd D:\dsh-1\github-upload\astrbot-autonomous-thinking
py -3 -m unittest discover -s autonomous_agent\tests -t . -p 'test_*.py'
```
（unittest 结果走 stderr，PowerShell 显示 exit 1 属正常，正文 "OK" 即通过。）

新增测试覆盖任务书 7.1（矛盾/纠正/过期重激活/合并恢复/DB-TXT 不一致）、7.2（重复问题/无信息增长/中途暂停/非法 JSON）、7.3（连续未回复/重复/冷却/夜间）、7.4（长期运行的部分场景）与六.5/六.6。

---

## 八、尚未解决的问题（诚实标注）

1. **真实 AstrBot 端到端验证未做**：`AstrBotQQAdapter` 与 `astrbot_plugin/main.py` 已按本机 AstrBot 4.29.3 的真实 SDK（`astrbot.api.all` / `AstrMessageEvent` / `context.send_message`）核对编写，但**尚未在运行中的 AstrBot 里实际加载收发验证**（用户休息中，未擅自启动）。部署后需验证：事件回调进 Agent、`send_message` 走通、热重载不重复起 Scheduler。
2. **语义去重的 LLM 路径**：`SemanticDeduper` 留好了 `is_similar` 注入接口；默认（mock/离线）只做归一化精确匹配 + 启发式。真正的"同义改写"识别（"在干什么/忙吗/在做什么"）需要接入 LLM/embedding 才生效。
3. **`messages.message_id` 全局唯一 → 复合唯一**：跨会话撞号会误去重的隐患仍在（迁移重建表有风险，未在本次做，作为建议项）。
4. **长时 7 天模拟测试**：任务书 7.4 要求模拟 7 天运行。本次以单测 + 迁移兼容测试覆盖了关键路径，但未做完整的 7 天连续运行模拟（需要更长的运行观察）。
5. **5.2 搜索/归档/修正命令**：提供了 `debug_snapshot()`（查看），但"搜索、归档、修正"的管理命令尚未做成 CLI 子命令。

---

## 九、真实 AstrBot 部署方法

本机 AstrBot：`D:\qq-bot\astrbot\AstrBot_4.29.3_windows_amd64_portable`（数据目录 `C:\Users\Administrator\.astrbot`，WebUI `http://127.0.0.1:6185`）。

1. **安装核心包**：把 `autonomous_agent/` 与 `config.json` 放进 AstrBot 插件的 Python 环境可 import 的位置（或 `pip install` 项目；在 `config.json` 里设 `llm.provider` 为真实模型、`qq.adapter="astrbot"`）。
2. **装插件**：把 `astrbot_plugin/` 目录放到 AstrBot 插件目录（AstrBot 4.x 的 addons/plugins 下），`metadata.yaml` 提供 `name/desc/author/version`，`main.py` 里 `AutonomousThinking(Star)` 会被 AstrBot 自动加载（v3.5.19+ 无需 `@register`）。
3. **配置**：环境变量 `AGENT_CONFIG` 指向 `config.json`（或让插件用项目根默认配置）；`config.json` 里 `qq.enabled=true`、`qq.adapter="astrbot"`、`scheduler.enabled=true`。
4. **验证**：
   - WebUI 启用插件；
   - 私聊发一条消息 → 插件把 `event` 转 `IncomingMessage(conversation_id="private:{user_id}")` 推入 Agent；
   - 观察 `logs/agent.log` 与 `data/agent.db`（`Agent.debug_snapshot()` 或 `python -m autonomous_agent.main --debug` 看当前思考/记忆/情绪/联系历史）。
5. **多用户隔离**：`memories.user_id` 已就位；私聊按 `private:{user_id}`、群聊按 `group:{group_id}` 隔离，不同用户记忆不会混淆。
6. **热重载/异常**：插件 `terminate()` 调 `agent.stop()`（cancel worker/tick/poll、关库）；`_ensure_agent` 用锁 + 单例避免重复起 Scheduler。

---

## 十、最终结论

本次升级在不推倒重写的前提下，完成了 P0（记忆可靠性、思考质量）、P1（情绪、主动联系）的针对性加固，并补上了真实 AstrBot 接入的桥接层与多用户记忆隔离。系统从"能跑通闭环"进一步迈向"更可靠、更自然、更有连续性"；**核心约束（LLM 只建议、程序负责护栏、失败安全回退、遗忘可恢复）全程未动摇**。真实 AstrBot 的线上收发验证与 7 天长时模拟，留待部署后继续观察。

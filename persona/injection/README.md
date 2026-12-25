# V14 注入块地图

U（preunderstanding.py）先理解文本/图片，结果交给检索及人格回复。U 自己的提示词在运行时代码；这里是主回复的模板和人格资料，不是 24 段固定提示词。U 默认开启；PREUNDERSTANDING=0 时走旧 probe 路径。若 U 接管但失败，空理解继续，不另跑旧理解。项目当前运行配置使用 V3；关闭 INJECTION_V3 仍可使用旧模板。

## 正常主回复（V3 + U；条件不满足则省略，表中亦标出旧链位置）

| 顺序 | 目录 / 来源 | 实际注入 |
|---|---|---|
| 1 | 00_identity + 01_scene | 骨架；语感提示词（`core/voice_style_prompt.txt`）紧随其后，独立一条 system；群聊场景拼在骨架同一 system 后 |
| 2 | 02_schedule | 周表 |
| 3 | 03_0_state / 03_1_profile | 私聊稳定用户卡；有独立档案时紧随 |
| 4 | 04_preferences / 05_core_stories | 偏好、核心记忆 |
| 5 | 06_understanding | 私聊 U 理解卡（query_hint/understanding），不是回复草稿；群聊移到历史前 |
| 6 | 07_terms | 术语、关联；旧链按需百科 |
| 7 | 10_behaviors / 11_corpus | 行为素材、过去直播经历 |
| 8 | 13_events | 未合入稳定卡的关系事件 |
| 9 | 06_group / 06_understanding | 群聊现场、对话线、点名、批次和理解卡，紧邻群聊历史与当前状态 |
| 10 | 14_history | 默认私聊原生 user/assistant 轮次；群聊转述进动态状态 |
| 11 | 15_now + 03_0_state | 动态状态：日期、直播、按需天气、会话/上一场、行动回执、情绪、旧历史、连续索要 |
| 12 | 16_reminders + 03_1_profile | 约定、仪式、习惯、称呼预算、昵称、定时提醒 |
| 13 | 17_actions | 可用动作与本轮点歌；主动发言不注 |
| 14 | 运行时代码 | 预取 → 回查证据 → 视频资料 → 私聊称呼方向 |
| 15 | 18_selfref | 自称弱约束、本轮长度提醒 |
| 16 | web_lookup / 用户原话 | 旧链获准联网时插入资料，随后是原始 user 消息 |

实际顺序以 src/plugins/chatbot/core.py 的 build_message_list 和 handle_chat 为准。order 是目录展示顺序，不驱动 messages；稳定卡和动态段共用一份模板，不能按目录数字全量拼接。周表、偏好、核心记忆、词库、行为、语料的数据路径保留原样，避免破坏工具与运行中的 bot。

## 合并与兼容片段

- 03_0_state 内 session、prev_session、same_request、mood 供动态状态复用或旧模式独立渲染；daily 是非 V3 独立模板，V3 日常走预取。
- 06_understanding/batch 是旧多条归纳，U 接管后不注；主模板同时保留旧 short/pragmatic/emoji 变体，旧链在原生历史前使用。
- 非 V3：会话/上次在术语后；约定与旧历史在 corpus 后、事件前；连续索要、批次和旧语境随后；感知和情绪、昵称、日常、习惯在尾部按条件出现。
- block.json 的 id/strings 为稳定接口，目录整理本身不改变模板接口和数据路径；语感提示词和群聊块的位置由当前主回复代码决定。不要为运行时已经生成的信息再造同义模板。

素材维护：她发生过的事 → 11_corpus；稳定偏好 → 04_preferences；情境反应 → 10_behaviors；词义 → 07_terms；直播日程 → 02_schedule。

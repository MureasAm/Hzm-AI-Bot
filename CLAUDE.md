# CLAUDE.md — 灰泽满 QQ bot（常驻速查）

> 给每个新会话打地基的短文件。**只放"说错会踩坑的稳定真理"**；细节别写这，看下面的文档指针。

## 这是什么
NoneBot2 + OneBot v11(NapCat) 的"灰泽满"人格聊天机器人。核心是**角色一致性工程**：
真人素材→人格数据→多路检索按需注入→分层提示→记忆→感知→评测。目标不是"会聊天"，是"像她"。

#整个项目解决问题时最重要的一条
不要为了解决问题而只解决表面问题，要先弄清楚这个问题是如何通过整条链路触发，要触类旁通解决一个类型的所有问题而不是仅仅只是盯着一个表面现象解决。

## 黄金律（违反=返工）
1. **样本 > 规则；素材层解决，别用提示词打补丁**。台词/例句放数据层（behaviors/legendary/terms），不写进 system_prompt。
   - **但"样本"要本土化，不是照搬原话**：素材来自**直播弹幕**语境，这里是**私聊**——语境变了，同义改写是适配不是失真，**别把改写当"素材掺假"回退掉**（详见 `docs/历史/待办清单.md` 的「本土化」条）。
   - 判据：样本携带的情境**越具体越危险**——"某一回发生的事"（明天要搬家/现在感冒）会被模型当**现在**复用；应改写成"她一贯如何"。详见下条。
   - ⚠️ **样本必须挂在"情景"上，不能只按话题索引**（2026-10-04 实测）：按话题检索必然捞到"同话题的完整回答"→ 把事实灌进对话 → 自相矛盾/编事实/逐字搬。**所以 voice_samples 整条通道已删，该留的原句并进了 behaviors。**
2. **行为 > 标签**：写"什么情境怎么反应"，别贴性格标签。
3. **确定性后处理只兜底**（clean_reply/防复读/换行归一），能数据解决就别加代码规则。**别让它伤到人设**——曾有个"防措辞固化"因为 75% 的触发都在拦她自己的自称"灰泽满"而被删掉。
4. **单一真值**：同一件事只在一个文件维护（历史上 terms/behaviors/提示词三处打架）。
5. **改素材后更新对应的派生索引**。核心故事用 `precompute core-stories`，直播经历用 `generate-vectors -i persona/injection/11_corpus/statement_final.json`。修改偏好的类别、关键词或原事实后用 `precompute preferences`。偏好保留词面和实体直达，语义候选使用已有问句向量，过期的卡只跳过向量补位。行为走分类，个人记忆由运行时写入。
   - **voice_samples / phrases / traits / styles 四个文件已于 2026-10-04 拆掉**（内容分别并进 behaviors 与 `core/system_prompt.txt`，原因见 `docs/操作手册.md` 与 `docs/历史/已删机制登记.md`）。

## 怎么跑 / 怎么测
- 启动：先开 QQ 适配器，再双击 `启动.cmd`（兼容 `启动.bat`，依次启动 bot、RSSHub、GPT-SoVITS V5 Turbo，已运行的服务跳过）。**改代码/数据后要重启 bot**（有进程内缓存）。
- 用 `.venv\Scripts\python.exe -m pytest -q` 跑全量测试，**全绿才算完**。
  ⚠️ **数字的权威在 `docs/地图.md` §10**——改了用例数去那里改一次，然后跑
  `.venv/Scripts/python.exe scripts/check_docs.py` 看还有哪几处没跟上（别只改本文件）。
- 改**检索/判据/素材**后必跑这两个（unit test 测不出"检索该不该命中"）：
  `scripts/run_tool.py retrieval-eval`（共享资料选择、融合与预算后的各路期望；降级不算通过）、
  `scripts/run_tool.py regression --check`（真实翻车固化成的确定性判据）。
  看到答得不对 → `run_tool.py problems --query "那句话"` 先看检索实况，再决定改哪个文件。
- 新增直播素材：`run_tool.py persona-pipeline <corpus|behaviors>`
  先产候选，人工看 review，确认后加 `--apply`；corpus 会自动重建向量。
  corpus 默认补 `corpus_keywords` 钩子并审计自指代词；存量语料用
  `--sanitize-existing --from-index N` 定向清理。
  （`voice-samples` / `phrases` 两个子命令**已于 2026-10-04 下线**——见下方「文件地图」里的人格数据条。）
- 推送：代理常抽风。先试 `git push origin main`（直连有时通），不行再用 `-c http.proxy=http://127.0.0.1:7897/7898`。

## 别碰 / 危险
- `generate-persona` 会覆盖人工人格产物，**还会重建已删除的 `core/traits.json` / `core/styles.json`** → 已加 `--danger`，别乱跑。
- `generate-vectors` 别省略 `-i`（缺省指向 statement_final；内置 RAW_CORPUS 是过期副本会覆盖线上414条）。
- `outputs/`、`data/`、`.env.prod` 不入库；`data/weibo_cookies.json` 是敏感会话。
- 语音参考音频必须"无尾静音"（否则合成退化成"几个字+长空尾"）。

## 文件地图（详见 docs/地图.md）
- **一条消息的链路**（改之前先认路，跳过这步最容易改错地方）：
  `__init__._handle_chat` → `chat_window.enqueue` → 读秒窗口 → `_flush`(图片转 data URI，不再读图/私聊归纳) → `core.handle_chat` → **理解前置 U**（文字+图片一起理解、写会话状态、按需查百科/联网；`preunderstanding.py`，`PREUNDERSTANDING=0` 回退旧 probe/看图链）→ `build_message_list`(按条件注入，含【供灰泽满回复的对话理解】) → `generate_reply` → `clean_reply` → `split_reply` → `_send`
  （语音优先：`clean_reply` 后先 `should_voice`→`send_voice`，成功就不走文字分段；每轮 U 的结构化结果落 `data/understanding_trace.jsonl`）
- 运行时核心：`src/plugins/chatbot/`（core 主循环 / chat_window 读秒窗口 / **preunderstanding 理解前置 U（GLM→deepseek→辅助链第二层池，文字+图片）** / retrieval 两路 RRF+两路直达 / reply_style 纯函数 / routing 梗库+行为分类 / persona 加载 / **memory_v2 长期记忆（2026-10-10 转正）** + memory|session_memory|group_memory / voice 语音 / bili_bridge|weibo_bridge 联动 / context_probe 感知 / vision 旧看图（聊天已并入 U） / rag 向量 / config 客户端 / constants 常量★）
- 人格数据：`persona/`（**injection/ 按 V14 主回复首次出现位置排列**，稳定数据目录保留；状态与理解的子目录存复用/兼容片段。实际注入顺序见 persona/injection/README.md 与 core.build_message_list；
  core=骨架；world/legendary.json 不进提示词；media=表情包。`behavior/` `speech/` `core/traits|styles` 已分别于 2026-10-16 / 10-04 删除）
- 长期记忆：`memory_v2.py`（**类型化条目，2026-10-10 起正位**：真实聊天重建 + 运行时写入/注入；
  临时关掉设 `MEMORY_V2_SHADOW=0` / `MEMORY_V2_INJECT=0`）。**v1 已于 2026-10-12 整个删除**
  ——根 `memory_manager.py` 和 `user_memory/long_term*` 都没了，名字/城市/事实全从 V2 取。
- 离线工具：`scripts/run_tool.py <工具>`；**78 个脚本各干什么见 `docs/操作手册.md`**

## 文档指针（按需懒读，别开头全灌）
**`docs/` = 正文与历史存档区**。

- **`docs/地图.md`** —— ★ **认路先看这份**：每个文件干什么 + 要改某处该去哪（原 `FILE_MAP.md` 的替代）
- `docs/架构.md` —— **判别 → 检索 → 注入**这套核心机制怎么转（合成一条连续过程）+ 一层记忆
- `docs/操作手册.md` —— 要动手时怎么做：跑/测、加直播素材、写 behaviors、问题驱动、抽查、脚本总表
- `docs/评测与实验.md` —— 量过什么、结论是什么、哪些结论已作废
- `docs/数据迭代.md` —— **用聊天记录做数据迭代**：注入块→文件映射、日志、每个文件的评测指标、每周流程、候选格式与验收
- `docs/历史/两段式-理解层设计.md` —— **历史草案**：第一段"理解层"该输出什么（字段表 + 每个字段的消费者 + 形态约束 + 分期闸门）。
  **它不写现状**；落地后的验证结论记在 `评测与实验.md`。
- `docs/历史/` —— **存档，别按它改回去**：
  - `docs/历史/已删机制登记.md` —— ★★ 每个被删机制**为什么删、实测数据是什么**
  - `docs/历史/待办清单.md` —— 还挂着的问题 + "已判定不是问题、别再改回去"的登记
  - `docs/历史/历史修改.md` / `docs/历史/版本史.md` / `docs/历史/包装语审计.md` / `docs/历史/调研-角色对话AI架构.md` / `docs/历史/ROADMAP.md`
  - ⚠️ 这一区是**历史快照**：里面写的路径与数字都是当时的（`docs/README.md`、`docs/注入设计原理.md` 这些后来被合并/删除了），**链接打不开是正常的，别去"修"它**。
- `video/` —— Remotion 说明视频（**本地独立工程，不在本仓库**）。

## 本文件维护范围
- 本文件只放**说错会踩坑的稳定真理**：黄金律、怎么跑测、危险清单、文档在哪。

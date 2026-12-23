#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""离线工具箱统一入口。

把所有离线脚本统一成一个命令行入口：
    python scripts/run_tool.py <工具> [参数]
    python scripts/run_tool.py --help
    python scripts/run_tool.py <工具> --help

实际 26 个子命令，分六组：流水线(persona-pipeline)
/ 蒸馏(transcribe/clean-transcript/convert-to-chat/analyze-pace)
/ 生成(generate-statements/generate-vectors/generate-persona)
/ 向量(precompute core-stories / preferences)
/ 评测(regression/persona-eval/retrieval-eval/problems)
/ 工具(bili-check/bili-login/vision-test/mine-theme/extract-persona/memory-audit/memory-replay
       /memory-rebuild/memory-migrate-moments/memory-dedupe/llm-cost/proactive-ab/model-ab)。
generate-statements 作为 persona-pipeline corpus 的内部步骤保留；generate-persona 会覆盖人格需 --danger。
旧脚本仍可直接运行（向后兼容），本入口为推荐用法。
"""
import argparse
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

import _common  # noqa: E402


def _flatten_inputs(args_input):
    """把 -i 解析结果拉平，兼容 `-i a b` 与 `-i a -i b` 两种写法。

    子命令的 -i 是 nargs="+" + action="append"，多次出现会得到嵌套列表
    如 [["a"], ["b"]]，此处拍平成 ["a", "b"]。
    """
    flat = []
    for group in args_input:
        if isinstance(group, list):
            flat.extend(group)
        else:
            flat.append(group)
    return flat


# ==================== 子命令：transcribe ====================

def _add_transcribe(sub):
    p = sub.add_parser("transcribe", help="faster-whisper 语音转写（音频/文件夹 → 转写 JSON）")
    p.add_argument("input", nargs="?", default=None,
                   help="音频文件或文件夹；缺省扫描 assets/audio/")
    p.add_argument("-o", "--out-dir", default=None,
                   help="输出目录（默认 outputs/transcribe/）")
    p.add_argument("--language", default="zh", help="转写语言，默认 zh")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--model", default="medium")
    p.set_defaults(func=_run_transcribe)


def _run_transcribe(args):
    import importlib.util
    import os
    import subprocess

    # 自愈：当前解释器没有 faster-whisper 时，尝试用 whisper 环境重跑
    if importlib.util.find_spec("faster_whisper") is None:
        whisper_py = os.environ.get("WHISPER_PYTHON")
        if whisper_py:
            print("↳ 检测到 faster-whisper 缺失，改用 WHISPER_PYTHON 重跑…")
            sys.exit(subprocess.run([whisper_py, sys.argv[0], *sys.argv[1:]]).returncode)
        print("❌ 当前解释器未安装 faster-whisper。")
        print("   请用 whisper 虚拟环境运行，例如：")
        print("   D:\\whisper_env\\Scripts\\python.exe scripts/run_tool.py transcribe …")
        print("   或设置环境变量 WHISPER_PYTHON=D:\\whisper_env\\Scripts\\python.exe 后重试。")
        sys.exit(1)

    import transcribe_whisper
    src = Path(args.input) if args.input else _common.AUDIO_DIR
    out_dir = Path(args.out_dir) if args.out_dir else _common.OUT_TRANSCRIBE
    out_dir.mkdir(parents=True, exist_ok=True)
    transcribe_whisper.run(str(src), out_dir=str(out_dir),
                           language=args.language, device=args.device, model=args.model)


# ==================== 子命令：clean-transcript ====================

def _add_clean_transcript(sub):
    p = sub.add_parser("clean-transcript", help="转写清洗（合并碎片/修错字/加标点）")
    p.add_argument("-i", "--input", nargs="+", required=True, action="append",
                   help="原始转写 JSON，可传多个（-i a b 或 -i a -i b 均可）")
    p.add_argument("-o", "--output", default=None,
                   help="输出路径（默认 outputs/clean/cleaned.json）")
    p.add_argument("--turn-gap", type=float, default=2.0,
                   help="话轮聚合间隔阈值（秒），默认 2.0")
    p.set_defaults(func=_run_clean_transcript)


def _run_clean_transcript(args):
    import asyncio
    import clean_transcript
    out = Path(args.output) if args.output else _common.OUT_CLEAN / "cleaned.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    asyncio.run(clean_transcript.run(_flatten_inputs(args.input), out, turn_gap=args.turn_gap))
    _common.report_saved(out)


# ==================== 子命令：convert-to-chat ====================

def _add_convert_to_chat(sub):
    p = sub.add_parser("convert-to-chat", help="直播原文 → QQ 聊天回复转化")
    p.add_argument("-i", "--input", nargs="+", required=True, action="append",
                   help="原文 JSON（可传多个，-i a b 或 -i a -i b 均可）")
    p.add_argument("-o", "--output", default=None,
                   help="输出路径（默认 outputs/convert/converted_chat.json）")
    p.set_defaults(func=_run_convert_to_chat)


def _run_convert_to_chat(args):
    import asyncio
    import convert_to_chat
    out = Path(args.output) if args.output else _common.OUT_CONVERT / "converted_chat.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    asyncio.run(convert_to_chat.run(_flatten_inputs(args.input), out))
    _common.report_saved(out)


# ==================== 子命令：persona-pipeline ====================

def _add_persona_pipeline(sub):
    p = sub.add_parser(
        "persona-pipeline",
        help="两条安全流水线：清洗素材 → corpus/behaviors 候选 → 审批写回",
    )
    p.add_argument("target", choices=["corpus", "behaviors"])
    p.add_argument("-i", "--input", nargs="+", action="append",
                   help="清洗后的 JSON；可传多个（-i a b 或 -i a -i b）")
    p.add_argument("--audio", help="原始音频；内部依次执行 transcribe + clean")
    p.add_argument("--session", default=None, help="本次素材标签，用于输出目录和新 id")
    p.add_argument("--apply", action="store_true",
                   help="审批后写回 persona；缺省只生成候选")
    p.add_argument("--refresh", action="store_true",
                   help="配合 --apply：不用已有候选，重新生成")
    p.add_argument("--no-vectorize", action="store_true",
                   help="corpus/voice 写回后不重建向量")
    p.add_argument("--no-hooks", action="store_true",
                   help="corpus 写回后不自动补 corpus_keywords 钩子")
    p.add_argument("--sanitize-existing", action="store_true",
                   help="corpus：审计并改写已有 statement_final 的自指代词")
    p.add_argument("--from-index", type=int, default=0,
                   help="配合 --sanitize-existing：只处理该索引及之后的条目")
    p.add_argument("--batch-size", type=int, default=0)
    p.add_argument("--turn-gap", type=float, default=2.0)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--whisper-model", default="medium")
    p.add_argument("--whisper-python", default=None,
                   help="faster-whisper 所在解释器；例如 D:\\whisper_env\\Scripts\\python.exe")
    p.set_defaults(func=_run_persona_pipeline)


def _run_persona_pipeline(args):
    import asyncio
    import persona_pipeline
    if args.input:
        args.input = _flatten_inputs(args.input)
    asyncio.run(persona_pipeline.run(args))


# ==================== 子命令：analyze-pace ====================

def _add_analyze_pace(sub):
    p = sub.add_parser("analyze-pace", help="直播节奏地图（支持多场合并、增量累积）")
    p.add_argument("-i", "--input", nargs="+", required=True, action="append",
                   help="转写 JSON，可传多个（每场一个，-i a b 或 -i a -i b 均可）")
    p.add_argument("-o", "--out-prefix", default=None,
                   help="输出前缀（默认 outputs/pace/pace_map，生成 .json + .md）")
    p.add_argument("--session", action="append", default=None,
                   help="每场标签，如 --session 第一场；个数与 --input 对齐")
    p.add_argument("--merge", action="store_true",
                   help="并入既有 pace_map 增量累积；不加则覆盖为单场结果")
    p.add_argument("--focus", default=None,
                   help="只精标这几个场景（逗号分隔，如 --focus 被调戏,被夸），其余话轮归'其他'；不传则全场景")
    p.add_argument("--turn-gap", type=float, default=2.0,
                   help="话轮聚合间隔阈值（秒），默认 2.0")
    p.set_defaults(func=_run_analyze_pace)


def _run_analyze_pace(args):
    import asyncio
    import analyze_pace
    out_prefix = Path(args.out_prefix) if args.out_prefix else _common.OUT_PACE / "pace_map"
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    focus = [s.strip() for s in args.focus.split(",")] if args.focus else None
    asyncio.run(analyze_pace.run(
        input_paths=_flatten_inputs(args.input),
        out_prefix=out_prefix,
        sessions=args.session,
        merge=args.merge,
        turn_gap=args.turn_gap,
        focus=focus,
    ))


# ==================== 子命令：generate-vectors ====================

def _add_generate_vectors(sub):
    p = sub.add_parser("generate-vectors", help="场景化陈述 → 语料向量库")
    p.add_argument("-i", "--input", default="persona/injection/11_corpus/statement_final.json",
                   help="场景化陈述 JSON（缺省 persona/injection/11_corpus/statement_final.json；不要依赖内置 RAW_CORPUS，那是过期副本）")
    p.add_argument("-o", "--output", default=None,
                   help="输出路径（默认 persona/injection/11_corpus/corpus_vectors.json，机器人读取）")
    p.add_argument("--only-index", default="",
                   help="只重算这些 statement 索引，如 --only-index 335,410,420")
    p.set_defaults(func=_run_generate_vectors)


def _run_generate_vectors(args):
    import asyncio
    import generate_vectors
    out = Path(args.output) if args.output else _common.VECTOR_FILE
    before = out.stat().st_mtime if out.exists() else None
    only_indices = [
        int(x.strip()) for x in args.only_index.split(",") if x.strip()
    ] if args.only_index else None
    asyncio.run(generate_vectors.run(
        input_path=args.input, output_file=str(out), only_indices=only_indices,
    ))
    # ⚠️ 别无条件报"已保存"：generate_vectors 失败（如 embedding 余额不足）时**直接 return 不写文件**，
    # 旧版本这里照样打印"✅ 输出已保存"，会让人以为跑成功了。用 mtime 判到底写没写。
    after = out.stat().st_mtime if out.exists() else None
    if after is None or after == before:
        print(f"\n❌ 没有写出文件（很可能上游失败，见上面的报错）——{out} 保持原样，线上未受影响")
        return
    _common.report_saved(out)
    if not args.output:
        _common.warn_fixed_path(out)


# ==================== 子命令：generate-persona ====================

def _add_generate_persona(sub):
    p = sub.add_parser("generate-persona",
                       help="⚠️危险：场景化陈述 → 覆盖人格三件套（traits/styles/behaviors）。会覆盖人工审批产物，需 --danger")
    p.add_argument("-i", "--input", default="persona/injection/11_corpus/statement_final.json",
                   help="场景化陈述 JSON（缺省 statement_final.json）")
    p.add_argument("-o", "--out-dir", default=None,
                   help="输出目录（默认 persona/，机器人读取）")
    p.add_argument("--danger", action="store_true", help="确认：覆盖人格三件套（默认拒绝，防误跑毁掉人工库）")
    p.set_defaults(func=_run_generate_persona)


def _run_generate_persona(args):
    import asyncio
    import generate_persona
    if not args.danger:
        print("🚫 已拒绝：generate-persona 会覆盖 persona/core/* 与 behavior/behaviors.json（含 samples）。")
        print("   确认要重建人格请加 --danger。平时请用 extract-persona + 人工审批维护 behaviors。")
        return
    out_dir = Path(args.out_dir) if args.out_dir else _common.PERSONA_DIR
    asyncio.run(generate_persona.run(input_path=args.input, out_dir=str(out_dir)))
    _common.report_saved(out_dir / "core/traits.json", out_dir / "core/styles.json",
                         out_dir / "behavior/behaviors.json")
    if not args.out_dir:
        _common.warn_fixed_path(out_dir)


# ==================== 子命令：precompute ====================

# 类型 → (模块名, 默认输入, 默认输出)
_PRECOMPUTE_TARGETS = {
    "core-stories":  ("precompute_core_stories", _common.CORE_STORIES_FILE, _common.CORE_STORY_VECTOR_FILE),
    "preferences": ("precompute_preferences", _common.PREFERENCES_FILE, _common.PREFERENCE_VECTOR_FILE),
}


def _add_precompute(sub):
    p = sub.add_parser("precompute", help="预计算核心记忆或偏好卡向量")
    p.add_argument("target", nargs="?", choices=list(_PRECOMPUTE_TARGETS.keys()),
                   help="要预计算的类型")
    p.add_argument("--all", action="store_true", help="按各自的默认文件预计算所有类型")
    p.add_argument("-i", "--input", default=None,
                   help="源 JSON（缺省 persona/ 下默认文件）")
    p.add_argument("-o", "--output", default=None,
                   help="输出路径（默认 persona/ 下固定缓存，机器人读取，勿改）")
    p.set_defaults(func=_run_precompute)


def _run_precompute(args):
    import asyncio
    import importlib
    targets = list(_PRECOMPUTE_TARGETS.keys()) if args.all else ([args.target] if args.target else [])
    if not targets:
        print("❌ 请指定 target 或 --all，例如：run_tool precompute --all")
        return
    if args.all and (args.input or args.output):
        raise SystemExit("指定输入或输出路径时，请选择单个 precompute 类型。")
    saved = []
    for key in targets:
        mod_name, default_in, default_out = _PRECOMPUTE_TARGETS[key]
        mod = importlib.import_module(mod_name)
        src = Path(args.input) if args.input else default_in
        dst = Path(args.output) if args.output else default_out
        asyncio.run(mod.run(input_file=str(src), output_file=str(dst)))
        saved.append(dst)
    _common.report_saved(*saved)
    if not args.output:
        print("   ⚠️ 这些是机器人启动要读的固定位置")


# ==================== 子命令：generate-statements ====================

def _add_generate_statements(sub):
    p = sub.add_parser("generate-statements", help="从清洗素材生成场景化陈述（50-120字，供 corpus RAG）")
    p.add_argument("-i", "--input", nargs="+", required=True, action="append",
                   help="清洗后的素材 JSON，可传多个")
    p.add_argument("-o", "--output", default=None,
                   help="输出路径（默认 outputs/statements/generated_statements.json）")
    p.add_argument("--batch-size", type=int, default=50,
                   help="每批话轮数，默认 50")
    p.set_defaults(func=_run_generate_statements)


def _run_generate_statements(args):
    import asyncio
    import generate_statements
    out = Path(args.output) if args.output else _common.OUT_STATEMENTS / "generated_statements.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    asyncio.run(generate_statements.run(_flatten_inputs(args.input), out, batch_size=args.batch_size))
    _common.report_saved(out)


# ==================== 子命令：regression ====================

def _add_regression(sub):
    p = sub.add_parser("regression",
                       help="回复回归：--check 跑真实翻车判据；缺省打印回复供人工看")
    p.add_argument("--ab", action="store_true",
                   help="A/B：V0(无声音样本) vs 当前(有样本) 对比")
    p.add_argument("--check", action="store_true",
                   help="★判据回归：跑 scripts/regression_cases.json，失败则退出码非 0")
    p.add_argument("--case", default=None,
                   help="配合 --check：只跑某一条（case id）")
    p.add_argument("--cases", default=None,
                   help="配合 --check：自定义判据文件（缺省 scripts/regression_cases.json）")
    p.add_argument("-i", "--danmaku", default=None,
                   help="自定义弹幕 JSON/文本（缺省用内置虚构弹幕）")
    p.add_argument("-o", "--out-dir", default=None,
                   help="输出目录（默认 outputs/eval/regression/）")
    p.set_defaults(func=_run_regression)


def _run_regression(args):
    import regression_test
    out_dir = Path(args.out_dir) if args.out_dir else _common.OUT_REGRESSION
    out_dir.mkdir(parents=True, exist_ok=True)
    if getattr(args, "check", False):
        rc = regression_test.check(case_id=args.case, cases_file=args.cases,
                                   out_dir=str(out_dir))
        sys.exit(1 if rc else 0)
    regression_test.run(ab_mode=args.ab, danmaku_file=args.danmaku,
                        out_dir=str(out_dir))


# ==================== 子命令：bili-check ====================

def _add_bili_check(sub):
    p = sub.add_parser("bili-check", help="验证 B站 UID 直播状态 + 最新动态（不依赖 bot 运行）")
    p.add_argument("--uid", default=None,
                   help="B站 UID（缺省读 .env.prod 的 BILI_UID）")
    p.set_defaults(func=_run_bili_check)


def _run_bili_check(args):
    import sys
    import subprocess
    cmd = [sys.executable, str(SCRIPTS_DIR / "bili_check.py")]
    if args.uid:
        cmd += ["--uid", args.uid]
    return subprocess.call(cmd)


# ==================== 子命令：bili-login ====================

def _add_bili_login(sub):
    p = sub.add_parser("bili-login", help="B站扫码登录：生成二维码 → 扫码 → 自动写新 SESSDATA 到 .env.prod")
    p.set_defaults(func=_run_bili_login)


def _run_bili_login(args):
    import sys
    import subprocess
    return subprocess.call([sys.executable, str(SCRIPTS_DIR / "bili_login.py")])


# ==================== 子命令：vision-test ====================

def _add_vision_test(sub):
    p = sub.add_parser("vision-test", help="验证视觉模型描述（默认 gemini，可 --model glm-4.6v）")
    p.add_argument("-u", "--image", required=True, help="本地图片路径或 http(s) 图链")
    p.add_argument("--model", default=None, help="视觉模型（默认读 .env / VISION_MODEL）")
    p.set_defaults(func=_run_vision_test)


def _run_vision_test(args):
    import sys
    import subprocess
    cmd = [sys.executable, str(SCRIPTS_DIR / "vision_test.py"), "-u", args.image]
    if args.model:
        cmd += ["--model", args.model]
    return subprocess.call(cmd)


# ==================== 子命令：mine-theme ====================

def _add_mine_theme(sub):
    p = sub.add_parser("mine-theme", help="主题素材挖掘（模型语义找素材，如立Flag秒打脸）")
    p.add_argument("-i", "--input", required=True, help="转写或清洗后的 JSON")
    p.add_argument("--theme", required=True, choices=["立Flag秒打脸", "失约被催", "被表白", "泛闲聊回应", "身份问答"], help="要挖的主题")
    p.add_argument("-o", "--output", default=None, help="输出路径")
    p.set_defaults(func=_run_mine_theme)


def _run_mine_theme(args):
    import asyncio
    import mine_theme
    asyncio.run(mine_theme.run(args.input, args.theme, args.output))


# ==================== 子命令：extract-persona ====================

def _add_extract_persona(sub):
    p = sub.add_parser("extract-persona", help="从 convert-to-chat 产物提取触发-响应行为（validation 铁律）")
    p.add_argument("-i", "--input", nargs="+", required=True, action="append",
                   help="convert-to-chat 产物 JSON（可传多个）")
    p.add_argument("-o", "--output", default=None, help="输出路径")
    p.set_defaults(func=_run_extract_persona)


def _run_extract_persona(args):
    import asyncio
    import extract_persona
    asyncio.run(extract_persona.run(_flatten_inputs(args.input), out_file=args.output))


# ==================== 子命令：persona-eval ====================

def _add_persona_eval(sub):
    p = sub.add_parser("persona-eval", help="人格一致性评测（大五人格开放题 + 匿名化）")
    p.add_argument("--anonymous", action="store_true", help="匿名版（替换自称防名字作弊）")
    p.add_argument("--traits", default=None, help="只测指定特质（逗号分隔，如 嘴硬,自嘲）")
    p.add_argument("--full", action="store_true", help="输出每题的完整回答")
    p.set_defaults(func=_run_persona_eval)


def _run_persona_eval(args):
    import asyncio
    import persona_eval
    traits = [t.strip() for t in args.traits.split(",")] if args.traits else None
    asyncio.run(persona_eval.run(anonymous=args.anonymous, traits_filter=traits, full=args.full))


# ==================== 子命令：retrieval-eval ====================

def _add_retrieval_eval(sub):
    p = sub.add_parser("retrieval-eval", help="检索命中率评测（各 source 的 hit rate）")
    p.add_argument("--case", default=None, help="只看某个 case id 前缀")
    p.add_argument("--verbose", action="store_true", help="失败 case 打印实际命中项")
    p.add_argument("--output", default=None, help="将本次报告保存到指定 JSON 文件")
    p.set_defaults(func=_run_retrieval_eval)


def _run_retrieval_eval(args):
    import asyncio
    import retrieval_eval
    cases = retrieval_eval.load_cases()
    raise SystemExit(asyncio.run(retrieval_eval.run(
        cases, verbose=args.verbose, only_id=args.case, output=args.output)))


# ==================== 子命令：problems ====================

def _add_problems(sub):
    p = sub.add_parser("problems", help="★问题驱动：看到的问题 → 回归用例（先摆出检索实况，再让你判）")
    p.add_argument("--query", default="", help="只看这一条的检索实况（不写任何文件）")
    p.add_argument("--from-spot", action="store_true", help="读 outputs/spot_check.md 里勾了「有」的条目")
    p.add_argument("--from-note", action="store_true", help="读根目录 问题记录.md")
    p.add_argument("--write", action="store_true", help="确认草案没问题后，正式写进用例文件")
    p.add_argument("--audit", action="store_true",
                   help="★复核已有用例（老用例是人手定的，可能有错）")
    p.set_defaults(func=_run_problems)


def _run_problems(args):
    import asyncio
    import problem_cases
    # 把本层的参数转成 argv 传进去 —— 让 `run_tool.py problems` 和直接跑脚本走同一份逻辑
    argv = []
    if args.query:
        argv += ["--query", args.query]
    if args.from_spot:
        argv.append("--from-spot")
    if args.from_note:
        argv.append("--from-note")
    if args.write:
        argv.append("--write")
    if args.audit:
        argv.append("--audit")
    sys.exit(asyncio.run(problem_cases.main(argv)))


# ==================== 子命令：Memory V2 影子审计 / 回放 ====================

def _add_memory_audit(sub):
    p = sub.add_parser("memory-audit", help="Memory V2 影子数据审计（默认仅聚合）")
    p.add_argument(
        "--state",
        default=str(_common.PROJECT_ROOT / "user_memory" / "memory_v2_shadow.json"),
        help="影子状态文件",
    )
    p.add_argument("--user", default=None, help="显式查看某个用户分区")
    p.add_argument(
        "--show-source",
        action="store_true",
        help="配合 --user 显示来源原文；缺省隐藏",
    )
    p.set_defaults(func=_run_memory_audit)


def _run_memory_audit(args):
    import memory_v2_tool
    memory_v2_tool.run_audit(args)


def _add_memory_replay(sub):
    import memory_v2_tool

    p = sub.add_parser("memory-replay", help="有界回放历史私聊到隔离的 Memory V2 影子文件")
    p.add_argument(
        "-i", "--input", nargs="*", default=None,
        help="chat JSONL；缺省读取 data/chat_log/*.jsonl（按会话分文件，2026-10-09 起）",
    )
    p.add_argument(
        "--limit", type=memory_v2_tool.positive_limit, required=True,
        help="最多回放多少条有效私聊（1~5000，必须显式指定）",
    )
    p.add_argument(
        "--out-dir", default=str(_common.OUTPUTS_DIR / "memory_v2"),
        help="输出目录，必须位于 outputs/ 下",
    )
    p.set_defaults(func=_run_memory_replay)


def _run_memory_replay(args):
    import memory_v2_tool
    memory_v2_tool.run_replay(args)


def _add_memory_rebuild(sub):
    p = sub.add_parser("memory-rebuild",
                       help="用真实聊天记录**重建** v2 记忆库（写真实 user_memory/，先备份旧库）")
    p.add_argument("-i", "--input", nargs="*", default=None,
                   help="chat JSONL；缺省读取 data/chat_log/*.jsonl")
    p.add_argument("--limit", type=int, default=None,
                   help="最多处理多少轮（缺省=全部过门控的轮次）")
    p.add_argument("--no-gate", action="store_true", help="不过密度门控（太短/纯表情也提取）")
    p.set_defaults(func=_run_memory_rebuild)


def _run_memory_rebuild(args):
    import memory_v2_tool
    memory_v2_tool.run_rebuild(args)


def _add_memory_update(sub):
    p = sub.add_parser("memory-update",
                       help="按用户增量更新 V2/事件库（不清库、不覆盖；可只跑最近 N 天）")
    p.add_argument("--user", nargs="+", required=True, help="要更新的 QQ 号（一个或多个）")
    p.add_argument("-i", "--input", nargs="*", default=None,
                   help="chat JSONL；缺省读取 data/chat_log/*.jsonl")
    p.add_argument("--days", type=int, default=None,
                   help="只处理最近 N 天的聊天；缺省=全量历史")
    p.add_argument("--limit", type=int, default=None, help="最多处理多少轮")
    p.add_argument("--no-gate", action="store_true", help="不过 worth_extracting 门控")
    p.set_defaults(func=_run_memory_update)


def _run_memory_update(args):
    import memory_v2_tool
    memory_v2_tool.run_update(args)


def _add_memory_reflect(sub):
    p = sub.add_parser("memory-reflect",
                       help="批量反思：扫多天聊天记录，找固定仪式/习惯/偏好（默认只出候选）")
    p.add_argument("--user", required=True, help="QQ 号")
    p.add_argument("--days", type=int, default=30, help="回看多少天（默认 30）")
    p.add_argument("--apply", action="store_true",
                   help="把候选写进真实 Memory V2（默认只写 outputs/reflection）")
    p.add_argument("--from-file", default=None,
                   help="应用人工 review 过的候选文件（只写 mapped；隐含 --apply）")
    p.add_argument("--refresh", action="store_true", help="忽略 digest 缓存，重跑所有天")
    p.add_argument("--out", default=str(_common.OUTPUTS_DIR / "reflection"),
                   help="候选输出目录")
    p.set_defaults(func=_run_memory_reflect)


def _run_memory_reflect(args):
    import json
    import memory_reflect
    print(json.dumps(memory_reflect.run(args), ensure_ascii=False, indent=2))


def _add_memory_migrate_moments(sub):
    p = sub.add_parser("memory-migrate-moments",
                       help="把 v1 卡的 significant_moments 并进 v2 库（只搬这一类）")
    p.add_argument("--v1-dir", default=str(_common.PROJECT_ROOT / "user_memory" / "long_term"))
    p.add_argument("--dry-run", action="store_true", help="只数条数，不写库")
    p.set_defaults(func=_run_memory_migrate_moments)


def _run_memory_migrate_moments(args):
    import memory_v2_tool
    memory_v2_tool.run_migrate_moments(args)


# ==================== 子命令：llm-cost ====================

def _add_llm_cost(sub):
    p = sub.add_parser("llm-cost", help="LLM 用量分账（私/群/主动各花了多少 token）")
    # ⚠️ 这些开关**必须在这里逐个声明**，不能用 `nargs=REMAINDER` 透传：
    # REMAINDER 只在"第一个 token 不是选项"时才收得住，而这里第一个 token 恒是 `--days`
    # 这种选项 → argparse 直接报 unrecognized arguments（2026-10-14 踩到）。
    p.add_argument("--file", default=None, help="账本路径（默认 data/llm_usage.jsonl）")
    p.add_argument("--days", type=float, default=None, help="只看最近 N 天（如 1 / 0.5）")
    p.add_argument("--date", default=None, help="只看某一天，如 2026-10-13")
    p.add_argument("--by-day", action="store_true", help="按天分开看")
    p.add_argument("--routes", action="store_true", help="只看通道汇总（不列 tag 明细）")
    p.add_argument("--top", type=int, default=25, help="tag 明细最多列几行（默认 25）")
    p.add_argument("--json", action="store_true", help="输出 JSON")
    p.add_argument("--price-hit", type=float, default=None, help="缓存命中单价 元/百万")
    p.add_argument("--price-miss", type=float, default=None, help="缓存未命中单价 元/百万")
    p.add_argument("--price-out", type=float, default=None, help="输出单价 元/百万")
    p.set_defaults(func=_run_llm_cost)


def _run_llm_cost(args):
    import llm_cost
    argv = []
    # 只把「用户真传了」的开关转给 llm_cost（None = 没传，让它用自己的默认值）
    for flag in ("file", "date", "days", "top", "price_hit", "price_miss", "price_out"):
        val = getattr(args, flag)
        if val is not None:
            argv += ["--" + flag.replace("_", "-"), str(val)]
    for flag in ("by_day", "routes", "json"):
        if getattr(args, flag):
            argv.append("--" + flag.replace("_", "-"))
    sys.exit(llm_cost.main(argv))


# ==================== 子命令：proactive-ab ====================

def _add_proactive_ab(sub):
    p = sub.add_parser("proactive-ab", help="主动发言 A/B（拿真实动态跑，看提示词改动的产出）")
    p.add_argument("--n", type=int, default=1, help="每条生成几次（默认 1）")
    p.add_argument("--case", action="append", default=None, help="只跑这一条动态（可重复传）")
    p.add_argument("--prompt-file", default=None, help="用这个文件当 PROACTIVE_PROMPT")
    p.set_defaults(func=_run_proactive_ab)


def _run_proactive_ab(args):
    import proactive_ab
    sys.exit(proactive_ab.main([
        "--n", str(args.n),
        *(["--prompt-file", args.prompt_file] if args.prompt_file else []),
        *[x for c in (args.case or []) for x in ("--case", c)],
    ]))


# ==================== 子命令：model-ab ====================

def _add_model_ab(sub):
    p = sub.add_parser("model-ab", help="换模型 A/B（真实对话，同一份提示词两个模型各生成一遍）")
    p.add_argument("--n", type=int, default=12, help="取几条真实轮次（默认 12）")
    p.add_argument("--route", default="私", choices=["私", "群", ""], help="私聊/群聊")
    p.add_argument("--model-b", default=None, help="B 侧模型（缺省读 .env.prod 的 JUDGE_MODEL）")
    p.add_argument("--judge", action="store_true", help="跑判据 A/B（行为分类一致率）")
    p.add_argument("--replay", action="store_true", help="持续上下文回放（cold vs warm 并排）")
    p.add_argument("--sessions", type=int, default=2, help="回放几段真实会话")
    p.add_argument("--turns", type=int, default=8, help="每段回放几轮")
    p.set_defaults(func=_run_model_ab)


def _run_model_ab(args):
    import model_ab
    sys.exit(model_ab.main([
        "--n", str(args.n), "--route", args.route,
    ] + (["--judge"] if args.judge else []) + (["--replay"] if args.replay else [])
      + (["--sessions", str(args.sessions), "--turns", str(args.turns)] if args.replay else []) + (["--model-b", args.model_b] if args.model_b else [])))


# ==================== 子命令：skeleton-ab ====================

def _add_skeleton_ab(sub):
    p = sub.add_parser("skeleton-ab", help="骨架 A/B（同一套链路只换 system_prompt，两版并排）")
    p.add_argument("--n", type=int, default=10, help="抽几条真实私聊消息（默认 10）")
    p.add_argument("--runs", type=int, default=1, help="每条跑几轮（默认 1）")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--b", default=None, help="B 版骨架文件（缺省 outputs/_sp_v3.txt）")
    p.add_argument("--check", action="store_true",
                   help="自称方式体检：B 版超阈值就退出码 1")
    p.set_defaults(func=_run_skeleton_ab)


def _run_skeleton_ab(args):
    import asyncio
    import skeleton_ab
    argv = ["--n", str(args.n), "--runs", str(args.runs), "--seed", str(args.seed)]
    if args.b:
        argv += ["--b", args.b]
    if args.check:
        argv.append("--check")
    sys.exit(asyncio.run(skeleton_ab.main(argv)))


# ==================== 子命令：sticker-stats ====================

def _add_sticker_stats(sub):
    p = sub.add_parser("sticker-stats",
                       help="表情包使用情况（哪些被发得多、哪些从没用过、多少轮被冷却吃掉）")
    p.add_argument("--since", type=float, default=0, help="只看最近 N 天（默认全部）")
    p.add_argument("--json", action="store_true", help="输出聚合结果 JSON")
    p.set_defaults(func=_run_sticker_stats)


def _run_sticker_stats(args):
    import sticker_stats
    sys.exit(sticker_stats.main(["--since", str(args.since)] + (["--json"] if args.json else [])))


# ==================== 子命令：memory-dedupe ====================

def _add_memory_dedupe(sub):
    p = sub.add_parser("memory-dedupe",
                       help="合并库里同一个单值 key 攒了多份的（如 3 份 preferred_name）")
    p.add_argument("--dry-run", action="store_true", help="只数条数，不写库")
    p.set_defaults(func=_run_memory_dedupe)


def _run_memory_dedupe(args):
    import memory_v2_tool
    memory_v2_tool.run_dedupe_single_valued(args)


# ==================== 子命令：memory-hygiene ====================

def _add_memory_hygiene(sub):
    p = sub.add_parser("memory-hygiene",
                       help="记忆库卫生：同 key 去重、裸 habit 补 key、修一次性状态占习惯槽")
    p.add_argument("--write", action="store_true", help="落盘（默认只看）")
    p.add_argument("--state", default=None, help="指定状态文件（默认真实库）")
    p.set_defaults(func=_run_memory_hygiene)


def _run_memory_hygiene(args):
    import memory_hygiene
    argv = ["--write"] if args.write else []
    if args.state:
        argv += ["--state", args.state]
    sys.exit(memory_hygiene.main(argv))


# ==================== 子命令：history-channel-ab ====================

def _add_history_channel_ab(sub):
    p = sub.add_parser("history-channel-ab",
                       help="历史注入 A/B：assistant 原句 vs 转述 system vs 混合")
    p.add_argument("--users", default="900000001,900000002")
    p.add_argument("--turns", type=int, default=10)
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--arms", default="ABC", help="要跑哪几组，如 ABC / AB / B")
    p.add_argument("--concurrency", type=int, default=3)
    p.add_argument("--dry", action="store_true")
    p.set_defaults(func=_run_history_channel_ab)


def _run_history_channel_ab(args):
    import history_channel_ab
    argv = ["--users", args.users, "--turns", str(args.turns),
            "--samples", str(args.samples), "--arms", args.arms,
            "--concurrency", str(args.concurrency)]
    if args.dry:
        argv.append("--dry")
    sys.exit(history_channel_ab.main(argv))


def _add_weekly_review(sub):
    p = sub.add_parser("weekly-review",
                       help="只读周报：最近 N 天聊天 + 注入轨迹 → 确定性指标 + 问题轮次 + 候选")
    p.add_argument("--days", type=float, default=7, help="窗口天数（默认 7）")
    p.add_argument("--session", default=None, help="只看某个会话（QQ 号/群号）")
    p.add_argument("--out-dir", default=None, help="输出目录（默认 outputs/review/）")
    p.add_argument("--date", default=None, help="文件名日期（默认今天）")
    p.set_defaults(func=_run_weekly_review)


def _run_weekly_review(args):
    import weekly_review
    result = weekly_review.run(
        days=args.days, session=args.session,
        out_dir=args.out_dir, date=args.date,
    )
    if not result["turns"]:
        print("窗口内没有聊天记录（data/chat_log/）。先让 bot 跑一阵再来。")
        return
    m = result["metrics"]
    print(f"窗口 {args.days:g} 天：{m['window_turns']} 轮 / {m['sessions']} 个会话"
          f"（轨迹覆盖 {m['trace_coverage']:.0%}）")
    print(f"  听不懂信号 {m['confused_reply_count']}｜用户纠正 {m['correction_count']}"
          f"｜opener 连续 {m['repeated_opener_count']}｜检索空 {m['empty_retrieval_turns']}")
    print(f"候选 {len(result['candidates'])} 条 → {result['md']}")
    print(f"                                    {result['json']}")
    print("⚠️ 含真实用户发言，只留本机。")


# ==================== 主入口 ====================

def _add_injection_audit(sub):
    p = sub.add_parser("injection-audit", help="注入审计：按用户/消息看真正进入了哪些关系块与提醒")
    p.add_argument("--user", required=True)
    p.add_argument("--msg", required=True)
    p.add_argument("--old", action="store_true", help="审计旧链路")
    p.set_defaults(func=_run_injection_audit)


def _run_injection_audit(args):
    import asyncio
    import injection_audit
    asyncio.run(injection_audit.run(args.user, args.msg, v3=not args.old))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_tool",
        description="灰泽满离线工具箱：统一所有离线脚本的入口。\n"
                    "子命令按流水线阶段分组：\n"
                    "  【流水线】persona-pipeline（corpus / behaviors）\n"
                    "  【蒸馏】transcribe · clean-transcript · convert-to-chat · analyze-pace\n"
                    "  【生成】generate-statements · generate-vectors · generate-persona · extract-persona\n"
                    "  【向量】precompute\n"
                    "  【评测】regression · persona-eval · retrieval-eval · problems\n"
                    "  【工具】bili-check · bili-login · vision-test · mine-theme · llm-cost · proactive-ab\n"
                    "          memory-audit · memory-replay · memory-rebuild · memory-reflect · memory-migrate-moments · memory-dedupe\n"
                    "          weekly-review（只读周报：确定性指标 + 问题轮次 + 候选）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True, title="可用工具")
    _add_transcribe(sub)
    _add_clean_transcript(sub)
    _add_persona_pipeline(sub)
    _add_convert_to_chat(sub)
    _add_analyze_pace(sub)
    _add_generate_vectors(sub)
    _add_generate_persona(sub)
    _add_precompute(sub)
    _add_regression(sub)
    _add_generate_statements(sub)
    _add_bili_check(sub)
    _add_bili_login(sub)
    _add_vision_test(sub)
    _add_mine_theme(sub)
    _add_extract_persona(sub)
    _add_persona_eval(sub)
    _add_retrieval_eval(sub)
    _add_problems(sub)
    _add_memory_audit(sub)
    _add_memory_replay(sub)
    _add_memory_rebuild(sub)
    _add_memory_update(sub)
    _add_memory_reflect(sub)
    _add_memory_migrate_moments(sub)
    _add_skeleton_ab(sub)
    _add_sticker_stats(sub)
    _add_memory_dedupe(sub)
    _add_memory_hygiene(sub)
    _add_history_channel_ab(sub)
    _add_llm_cost(sub)
    _add_proactive_ab(sub)
    _add_model_ab(sub)
    _add_weekly_review(sub)
    _add_injection_audit(sub)
    return parser


def main():
    _common.ensure_utf8_stdout()
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

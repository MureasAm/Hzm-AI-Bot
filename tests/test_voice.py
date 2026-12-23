"""语音模块单元测试：should_voice 触发规则 / 文本清洗 / 情绪选参考 / 开关解析 /
音频清理与质量判定 / 合成重试与预算 / 发送路径。"""
import array
import asyncio
import hashlib
import io
import math
import wave
from pathlib import Path

import pytest

from src.plugins.chatbot import config as cfg
from src.plugins.chatbot import voice as v
from src.plugins.chatbot.voice import _tts_text, should_voice, voice_requested


class TestToQqVoiceUrl:
    """wav → `file:///` URL：**必须是正斜杠**。

    踩坑：`Path.resolve()` 在 Windows 上给反斜杠，直接拼出 `file:///D:\\a\\b.wav`
    ——那不是合法 file URL。NapCat（Node）会把反斜杠当路径里的普通字符，找不到文件，
    语音就发不出去（而接入方案「三.4」当初试通的是正斜杠版）。
    """

    def test_uses_forward_slashes(self, tmp_path):
        wav = tmp_path / "a.wav"
        wav.write_bytes(b"x")
        url = v._to_qq_voice(str(wav))
        assert url.startswith("file:///")
        assert "\\" not in url, f"反斜杠的 file URL 会让 NapCat 找不到文件：{url}"
        assert url.endswith("/a.wav")

    def test_absolute_path(self):
        url = v._to_qq_voice(str(Path("data/voice_cache/x.wav")))
        # 必须是绝对路径（相对路径 NapCat 无从解析）
        assert ":" in url.split("file:///", 1)[1][:3], f"路径该是绝对的：{url}"

    def test_empty_path_returns_none(self):
        assert v._to_qq_voice("") is None

    def test_real_cache_file_shape(self, tmp_path, monkeypatch):
        # 贴近真实形态：项目里的 data/voice_cache/*.wav
        monkeypatch.chdir(tmp_path)
        d = tmp_path / "data" / "voice_cache"
        d.mkdir(parents=True)
        wav = d / "voice_abc.wav"
        wav.write_bytes(b"x")
        url = v._to_qq_voice(str(wav))
        assert url.count("/") >= 4 and "\\" not in url
        assert url.endswith("data/voice_cache/voice_abc.wav")


class TestShouldVoice:
    """成句(≥30字)才朗读语音；短敷衍词/含内心戏括号/链接/超长 → 打字。"""

    def test_empty_no(self):
        assert v.should_voice("") is False

    def test_short_ack_below_min_no(self):
        assert v.should_voice("在呢") is False            # 2 字敷衍词 → 打字
        assert v.should_voice("今天好开心呀") is False     # 7 字短句 < 20 → 打字

    def test_min_boundary(self):
        assert v.should_voice("今" * 29) is False              # 29 字 < 30
        assert v.should_voice("今" * 29, min_len=15) is True    # 若下调到 15 档则会语音
        assert v.should_voice("今" * 30) is True               # 正好 30 字成句 → 语音

    def test_in_range_sentence_yes(self):
        assert v.should_voice("灰泽满今天直播聊得特别开心，下次有空我们再一起好好玩呀，明天也要来哦") is True

    def test_inner_voice_paren_no(self):
        assert v.should_voice("今天直播聊得特别开心（小声）下次有空再一起玩") is False
        assert v.should_voice("（捂脸）今天真的不知道说什么好了完全") is False

    def test_super_long_no(self):
        assert v.should_voice("今天直播聊得特别开心" * 13) is False  # 130 字 > 120 → 文字分段

    def test_max_boundary(self):
        assert v.should_voice("长" * 120) is True
        assert v.should_voice("长" * 121) is False

    def test_digits_url_no(self):
        assert v.should_voice("我们约在10点半的咖啡店见面聊那个新企划吧") is False
        assert v.should_voice("链接 http://x.com 的这个企划你帮我看看行吗") is False

    def test_short_greeting_yes(self):
        assert v.should_voice("晚安") is True            # 2 字但寒暄命中 → 语音
        assert v.should_voice("晚安呀～") is True
        assert v.should_voice("早上好呀！") is True
        assert v.should_voice("太晚了先睡吧 晚安") is True   # 短句里带晚安也读

    def test_plain_ack_still_text(self):
        assert v.should_voice("在呢") is False          # 非寒暄的短敷衍词仍打字
        assert v.should_voice("好哒") is False
        assert v.should_voice("哈哈哈") is False

    def test_greeting_word_in_long_sentence_not_voice(self):
        # 28 字陈述句顺带提到"还没睡"，不是寒暄 → 不突破下限(回归: 曾误语音)
        s = "灰泽满确实还没睡……明天没课，就放纵了一下。你咋也没睡？"
        assert v.should_voice(s) is False
        assert v.should_voice("还没睡呀") is True    # 真·短应酬仍语音

    def test_greeting_cap_keeps_short_greetings(self):
        assert v.should_voice("晚安") is True
        assert v.should_voice("太晚了先睡吧 晚安") is True   # 9字仍算寒暄

    def test_greeting_inner_paren_still_text(self):
        assert v.should_voice("晚安（心虚）") is False   # 寒暄也打不过内心戏括号铁则

    def test_paren_tail_not_counted_toward_length(self):
        # 长度看的是"实际会读出来的文本"，不是原文——否则带长括号尾巴的短句会被误判成语音。
        # 括号内容要够长，才能让"按原文判长度"真的会误判（否则原文本身就 <30，测不出东西）
        reply = "要啊，灰泽满明天还得早起呢。（不然上学要迟到了，昨天就已经迟到十分钟了）"
        assert len(reply) >= 30                 # 原文 ≥30：按原文判长度就会误触发
        assert len(v._tts_text(reply)) < 30     # 剥掉括号后其实只有 14 字
        assert v.should_voice(reply) is False   # 所以仍该走文字


class TestTtsText:
    def test_laugh_paren_converted(self):
        assert v._tts_text("（笑）你今天真棒") == "哈哈哈你今天真棒"

    def test_inner_paren_stripped(self):
        assert v._tts_text("（揉眼睛）我好困") == "我好困"

    def test_whitespace_removed(self):
        assert v._tts_text(" 好了  就这样 ") == "好了就这样"

    def test_english_word_boundaries_kept(self):
        assert v._tts_text(" 这个 API   key 我先留着 ") == "这个API key我先留着"

    def test_dash_becomes_pause(self):
        """破折号 → 逗号。

        2026-10-12 用户报：TTS 把破折号**整个丢掉**（不停顿），前后字粘在一起
        （"你别——算了"念成"你别算了"）。换成逗号给个自然停顿。
        """
        assert v._tts_text("你别——算了") == "你别，算了"
        assert v._tts_text("真的—走了") == "真的，走了"

    def test_digit_range_keeps_meaning(self):
        # "3-5个人"去掉横杠变成"35个人"= 改意思了 → 转成"到"
        assert v._tts_text("3-5个人就够了") == "3到5个人就够了"

    def test_quote_brackets_keep_content(self):
        """书名号/引号**只脱壳留内容**（他看了《小王子》→ 他看了小王子）。"""
        assert v._tts_text("他看了《小王子》就睡着了") == "他看了小王子就睡着了"
        assert v._tts_text("他喊「喂」一声") == "他喊喂一声"
        assert v._tts_text('他说"你好啊"') == "他说你好啊"

    def test_speech_breaking_symbols_dropped(self):
        """会**吐空音频**的符号一律丢（实测 `《》「」【】”‘` 与 ASCII `( * # | ^ % $ @ < > · ; ±`
        会让 GPT-SoVITS 偶发只剩零点几秒静音；whisper 转写"未检测到语音内容"）。

        同一次实测里它们**不稳定**（换个采样又正常），所以不逐个甄别、直接只留该念的。
        """
        assert v._tts_text("a*b#c|d^e%f$g@h<i>j·k;l±m") == "abcdefghijklm"
        assert v._tts_text("今天好累啊😅明天再说吧") == "今天好累啊明天再说吧"
        assert v._tts_text("【重要】记得来") == "记得来"      # 括号连内容剥（内心戏那类）

    def test_safe_punctuation_kept(self):
        # 标准句读 + 波浪号都留（实测它们稳定不出问题）
        assert v._tts_text("苹果、香蕉、橘子都吃完了") == "苹果、香蕉、橘子都吃完了"
        assert v._tts_text("今天超开心的~明天见啦") == "今天超开心的~明天见啦"
        assert v._tts_text("嗯……好吧") == "嗯……好吧"



class TestRefResolution:
    """参考音频：情绪档选择 + 缺档回落默认/任一 .wav + 同名 .txt 转写读取。"""

    def test_pick_tier(self):
        assert v._pick_tier("哈哈好好笑") == "ref_happy"
        assert v._pick_tier("好困啊……") == "ref_lazy"
        assert v._pick_tier("我们聊聊这个") == "ref_serious"

    def test_prefers_tier_file(self, monkeypatch, tmp_path):
        (tmp_path / "ref_happy.wav").write_bytes(b"x")
        (tmp_path / "ref_voice.wav").write_bytes(b"x")
        monkeypatch.setattr(v, "SOVITS_REF_DIR", tmp_path)
        assert v._resolve_ref("哈哈好好笑").name == "ref_happy.wav"

    def test_falls_back_to_default(self, monkeypatch, tmp_path):
        # 只放一个 ref_voice.wav 就能跑：任何情绪都回落它
        (tmp_path / "ref_voice.wav").write_bytes(b"x")
        monkeypatch.setattr(v, "SOVITS_REF_DIR", tmp_path)
        assert v._resolve_ref("哈哈好好笑").name == "ref_voice.wav"
        assert v._resolve_ref("我们聊聊这个").name == "ref_voice.wav"

    def test_falls_back_to_any_wav(self, monkeypatch, tmp_path):
        (tmp_path / "mysample.wav").write_bytes(b"x")
        monkeypatch.setattr(v, "SOVITS_REF_DIR", tmp_path)
        assert v._resolve_ref("我们聊聊这个").name == "mysample.wav"

    def test_no_ref_returns_none(self, monkeypatch, tmp_path):
        monkeypatch.setattr(v, "SOVITS_REF_DIR", tmp_path)
        assert v._resolve_ref("我们聊聊这个") is None

    def test_read_prompt_text_from_sibling_txt(self, tmp_path):
        (tmp_path / "ref_voice.txt").write_text("晚安呀", encoding="utf-8")
        assert v._read_prompt_text(tmp_path / "ref_voice.wav") == "晚安呀"
        assert v._read_prompt_text(tmp_path / "nope.wav") == ""  # 无 .txt → 空转写


class TestGetVoiceEnabled:
    def test_default_off(self, monkeypatch):
        monkeypatch.setattr(cfg, "get_config", lambda *a, **k: "")
        assert cfg.get_voice_enabled() is False

    def test_zero_off(self, monkeypatch):
        # NoneBot 把 "0" 当字符串读入，bool("0") 会误判 True —— 必须显式按字符串解析
        monkeypatch.setattr(cfg, "get_config", lambda *a, **k: "0")
        assert cfg.get_voice_enabled() is False

    def test_one_on(self, monkeypatch):
        monkeypatch.setattr(cfg, "get_config", lambda *a, **k: "1")
        assert cfg.get_voice_enabled() is True

    def test_true_on(self, monkeypatch):
        monkeypatch.setattr(cfg, "get_config", lambda *a, **k: "true")
        assert cfg.get_voice_enabled() is True


def _wav_segments(segs, rate=16000):
    """拼一段单声道 16bit 音频。segs: [(类型, 秒数)]。

    tone=方波(±8000，≈正常语音窗 RMS 数千)；noise=低幅交替(±400，≈线上 32kHz 的底噪
    RMS 300~500——**恰好骑在旧阈值 300 上**，旧代码裁静音对它完全空转)；
    quiet=低于活跃阈值的语音尾段，silence=全 0。
    """
    a = array.array("h")
    for kind, sec in segs:
        n = int(rate * sec)
        for i in range(n):
            if kind == "silence":
                a.append(0)
            elif kind == "tone":
                a.append(8000 if (i // 20) % 2 else -8000)
            elif kind == "quiet":
                a.append(650 if (i // 20) % 2 else -650)
            else:
                a.append(400 if (i // 20) % 2 else -400)
    return a, rate


def _write_wav(path, segs, rate=16000):
    a, rate = _wav_segments(segs, rate)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(a.tobytes())
    return len(a) / rate


def _wav_bytes(segs, rate=16000):
    a, rate = _wav_segments(segs, rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(a.tobytes())
    return buf.getvalue()


def _dur(path):
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


class TestCleanWav:
    """裁首尾静音、保护轻尾音、压长空洞，并返回有效语音和判定时长。"""

    def test_trims_leading_and_trailing_silence(self, tmp_path):
        p = tmp_path / "x.wav"
        orig = _write_wav(p, [("silence", 0.3), ("tone", 0.5), ("silence", 0.4)])
        v._clean_wav(p)
        # 原 1.2s → 裁后只剩 音段(0.5s) + 两侧边距(~0.1s)，远小于原长、也大于纯音段
        assert _dur(p) < orig - 0.5
        assert _dur(p) >= 0.5

    def test_keeps_quiet_syllable_and_trims_long_noise_tail(self, tmp_path):
        p = tmp_path / "quiet-ending.wav"
        _write_wav(p, [("tone", 0.5), ("quiet", 0.2), ("noise", 4.0)], rate=32000)

        speech, _ = v._clean_wav(p)

        samples, rate = v._read_mono_wav(p)
        expected_tail, _ = _wav_segments([("quiet", 0.2)], rate)
        assert samples[rate // 2:rate // 2 + len(expected_tail)] == expected_tail
        assert _dur(p) < 1.0
        assert speech == pytest.approx(0.5)

    def test_trims_noise_tail_above_old_threshold(self, tmp_path):
        """回归（2026-10-11）：底噪 400 骑在旧阈值 300 上 → 旧代码一个字都裁不掉。

        线上真实形态：前 2 秒人声 + 后面几十秒底噪，条子 50 秒但只有 2 秒人声。
        """
        p = tmp_path / "hollow.wav"
        _write_wav(p, [("tone", 0.5), ("noise", 4.0)])
        sec, total = v._clean_wav(p)
        assert _dur(p) < 1.0, "底噪尾巴没裁掉（旧阈值 300 的坑）"
        assert 0.4 <= sec <= 0.7
        assert total < 1.0

    def test_collapses_long_internal_gap(self, tmp_path):
        """句中"空"几十秒是合成故障（首尾裁剪治不了）→ 压到 0.6 秒。"""
        p = tmp_path / "gap.wav"
        _write_wav(p, [("tone", 0.5), ("silence", 6.0), ("tone", 0.5)])
        sec, total = v._clean_wav(p)
        assert total < 2.5, f"句中空洞没压掉：{total:.1f}s"
        assert total > 1.2 and sec >= 1.0
        assert 1.4 <= total <= 2.0

    def test_keeps_short_pause(self, tmp_path):
        """正常停顿（省略号那种，1 秒上下）不许动。"""
        p = tmp_path / "pause.wav"
        _write_wav(p, [("tone", 0.5), ("silence", 1.0), ("tone", 0.5)])
        v._clean_wav(p)
        assert _dur(p) >= 1.9

    def test_shortens_only_a_long_gap_after_opening_interjection(self, tmp_path):
        p = tmp_path / "opening.wav"
        _write_wav(p, [("tone", 0.3), ("silence", 1.2), ("tone", 0.7),
                       ("silence", 1.0), ("tone", 0.5)])

        speech, total = v._clean_wav(p, check_opening_interjection=True)

        assert speech == pytest.approx(1.5)
        assert total == pytest.approx(2.8, abs=0.05)
        assert v._clean_wav(p, check_opening_interjection=True) == (speech, total)

    def test_all_silence_untouched(self, tmp_path):
        p = tmp_path / "x.wav"
        dur = _write_wav(p, [("silence", 1.0)])
        sec, total = v._clean_wav(p)
        assert _dur(p) == dur           # 全静音：不裁，防裁空
        assert sec == 0.0 and total == dur

    def test_all_noise_untouched(self, tmp_path):
        """整条都是底噪（没人声）：也不许裁——裁空了她会发一条 0 秒语音。"""
        p = tmp_path / "noise.wav"
        dur = _write_wav(p, [("noise", 2.0)])
        sec, total = v._clean_wav(p)
        assert _dur(p) == dur
        assert sec == 0.0

    def test_short_wav_ok(self, tmp_path):
        p = tmp_path / "short.wav"
        _write_wav(p, [("tone", 0.08)])  # 全语音、几乎无空白
        v._clean_wav(p)  # 不应抛异常
        assert _dur(p) > 0

    def test_bad_file_survives(self, tmp_path):
        p = tmp_path / "junk.wav"
        p.write_bytes(b"not a wav")
        assert v._clean_wav(p) == (0.0, 0.0)
        assert p.read_bytes() == b"not a wav"   # 读不动就原样发，绝不抛



class TestSpeechSeconds:
    """_speech_seconds：量有效语音时长（校验截断用）。"""

    def _mk(self, path, rate=16000, tone_s=0.5):
        n = int(rate * tone_s)
        a = array.array("h", [0]) * n
        for i in range(n):
            a[i] = 8000 if (i // 20) % 2 else -8000
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
            w.writeframes(a.tobytes())

    def test_measures_tone_length(self, tmp_path):
        p = tmp_path / "t.wav"
        self._mk(p, tone_s=0.5)
        sec = v._speech_seconds(p)
        assert 0.4 <= sec <= 0.7   # ~0.5s 的纯音

    def test_silence_counts_zero(self, tmp_path):
        p = tmp_path / "s.wav"
        a = array.array("h", [0]) * (16000)   # 1s 纯静音
        with wave.open(str(p), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
            w.writeframes(a.tobytes())
        assert v._speech_seconds(p) == 0.0


class TestTtsSelfReference:
    """TTS 念不了 "hzm" 这三个字母 → 合成前换成"灰泽满"（用户 2026-10-05）。"""

    def test_hzm_becomes_name(self):
        assert _tts_text("hzm可没这体力") == "灰泽满可没这体力"

    def test_uppercase_also_replaced(self):
        assert _tts_text("HZM不知道") == "灰泽满不知道"

    def test_length_unchanged(self):
        # 换得等长（都是三个字），所以 should_voice 的长度判断不受影响
        assert len(_tts_text("hzm在这")) == len("hzm在这")

    def test_other_text_untouched(self):
        assert _tts_text("灰泽满今天很困") == "灰泽满今天很困"


class TestVoiceRequested:
    """用户直接要语音（"能发语音吗"）→ 下一句回复直接朗读。"""

    @pytest.mark.parametrize("msg", [
        "能发语音吗", "来条语音听听", "语音", "你发个录音呗", "发个声音听听",
    ])
    def test_detected(self, msg):
        assert voice_requested(msg) is True

    @pytest.mark.parametrize("msg", ["在吗", "今天播不播", "晚安", ""])
    def test_not_detected(self, msg):
        assert voice_requested(msg) is False

    def test_none_is_safe(self):
        assert voice_requested(None) is False


class TestForceVoice:
    """点名要语音 → 放宽**长度**闸门；内容铁则（链接/数字/内心戏括号）仍最高优先。"""

    def test_short_reply_voiced_when_forced(self):
        assert should_voice("行啊", force=True) is True          # 平时 <30 字不打

    def test_short_reply_not_voiced_by_default(self):
        assert should_voice("行啊") is False

    def test_force_still_refuses_link(self):
        # 语音没法回看链接，读出来等于丢信息
        assert should_voice("行啊，链接给你 https://b23.tv/x", force=True) is False

    def test_force_still_refuses_digits(self):
        assert should_voice("八点见，房间号 123456", force=True) is False

    def test_force_still_refuses_inner_paren(self):
        assert should_voice("行啊（心虚）", force=True) is False

    def test_force_still_respects_max_len(self):
        assert should_voice("啊" * 200, force=True) is False     # 超长仍走文字


# ————————————————— 期望时长 / 质量判定 —————————————————

_LONG = "灰泽满今天直播聊得特别开心，下次有空我们再一起好好玩呀，明天也要来哦，记得早点睡"


def _cache_path(text):
    h = hashlib.md5(v._tts_text(text).encode("utf-8")).hexdigest()
    return v.VOICE_CACHE_DIR / "v5-turbo" / "s1v3-e10" / v._CACHE_LAYOUT / f"voice_{h}.wav"


class TestExpectSeconds:
    """期望时长口径：中文 **4.0 字/秒**、拉丁 10.5 字符/秒。

    ⚠️ 2026-10-30 重新标定：原来的 5.9 字/秒是照直播语速写的，合成出来实际只有 ~4 字/秒
    （实测 54 字 → 14.0s、32 字 → 7.0~8.9s）。估太快 → 期望偏短 → 正常音频被判"撑爆"反复重试，
    而真截断的反而过得了 0.6 门槛（用户报的"丢尾音"就是这么漏出去的）。
    """

    def test_chinese_rate(self):
        assert v._expect_seconds("中" * 59) == pytest.approx(59 / 4.0, abs=0.3)

    def test_latin_in_chinese_is_slow(self):
        # 夹在中文里的拉丁串多是被逐字母念的：按 10.5 字符/秒
        assert v._expect_seconds("中" + "a" * 21) == pytest.approx(1 / 4.0 + 2.0, abs=0.1)

    def test_pure_english_is_fast(self):
        # 整句英文连读（实测 16~19 字符/秒）——按中文字速估会把期望撑到 3 倍
        assert v._expect_seconds("a" * 32) == pytest.approx(2.0, abs=0.1)

    def test_punctuation_ignored(self):
        assert v._expect_seconds("中" * 10 + "，。！？" * 3) == pytest.approx(10 / 4.0, abs=0.1)

    def test_mixed_adds_up(self):
        e = v._expect_seconds("中文" * 10 + "hello")
        assert e == pytest.approx(20 / 4.0 + 5 / 10.5, abs=0.05)

    def test_empty(self):
        assert v._expect_seconds("") == 0.0


class TestPeakAmplitude:
    """峰值检测：识别"有长度但没声音"的合成结果（2026-10-30）。"""

    @staticmethod
    def _write(tmp_path, samples):
        import wave as _w
        p = tmp_path / "t.wav"
        with _w.open(str(p), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
            w.writeframes(b"".join(int(s).to_bytes(2, "little", signed=True) for s in samples))
        return p

    def test_silence_is_near_zero(self, tmp_path):
        p = self._write(tmp_path, [0] * 16000)
        assert v._peak_amplitude(p) < v._SILENT_PEAK

    def test_quiet_but_audible_fails_too(self, tmp_path):
        # 实测坏样本峰值 300~650：有长度、可听不见
        p = self._write(tmp_path, [400, -500] * 8000)
        assert v._peak_amplitude(p) < v._SILENT_PEAK

    def test_normal_is_above_threshold(self, tmp_path):
        p = self._write(tmp_path, [12000, -20000] * 8000)
        assert v._peak_amplitude(p) >= v._SILENT_PEAK

    def test_unreadable_returns_minus_one(self, tmp_path):
        """读失败不能当静音判死，否则一次 IO 抖动就变哑巴。"""
        p = tmp_path / "bad.wav"; p.write_bytes(b"not a wav")
        assert v._peak_amplitude(p) == -1


class TestTooShort:
    """只念了半句的合成（真实案例 2026-10-30：「快递到了，可爱捏。」1.05s vs 期望1.75s）。

    whisper 转写只剩"快点"两个字——有声音、峰值正常，但**听不懂**。这种宁可改发文字。
    """

    def test_real_case_is_too_short(self):
        assert v._too_short(1.05, 1.75) is True

    def test_normal_sentence_not_flagged(self):
        assert v._too_short(4.40, 4.50) is False

    def test_boundary(self):
        assert v._too_short(1.75 * 0.69, 1.75) is True
        assert v._too_short(1.75 * 0.71, 1.75) is False

    def test_zero_expect_never_flagged(self):
        # 期望算不出（全标点/空串）时别乱判
        assert v._too_short(0.1, 0.0) is False


class TestAcceptance:
    """合格 = 没被空洞撑爆 + 没被砍掉半句。"""

    def test_normal_ok(self):
        assert v._is_acceptable(5.0, 5.2, 5.9, 35) is True

    def test_truncated_no(self):
        # 35 字该读 5.9s，只读出 1.5s → 截断
        assert v._is_acceptable(1.5, 1.8, 5.9, 35) is False

    def test_hollow_no_even_if_speech_enough(self):
        # ⚠️ 回归（2026-10-11 的 bug）：旧代码的提前 break 只看了 sec 这半边，
        # "有效语音够、总长被空洞撑爆"的结果会被当合格收工 —— 重试从没真正发生过。
        assert v._is_acceptable(4.0, 30.0, 5.9, 35) is False

    def test_short_reply_only_checks_bloat(self):
        # 短句（"晚安"）不查"读完整"，但**照样查空洞**：5 秒以上的条子一定有问题
        assert v._is_acceptable(0.4, 0.9, 0.34, 2) is True
        assert v._is_acceptable(0.4, 30.0, 0.34, 2) is False

    def test_empty_audio_no(self):
        assert v._is_acceptable(0.0, 0.0, 5.9, 35) is False

    def test_score_prefers_less_bloat(self):
        # 都不达标时：5 秒人声散在 60 秒里 < 4.9 秒人声的干净条子
        hollow = v._quality_score(5.0, 60.0, 5.9)
        clean = v._quality_score(4.9, 5.0, 5.9)
        assert clean > hollow


class TestEnglishVoiceFallback:

    @pytest.mark.parametrize("text,allowed", [
        ("灰泽满今天很困", True),
        ("灰泽满今天很困，just kidding", False),
        ("Hello everyone, this is a test", False),
        ("晚安（ＡＩ）", False),
        ("hzm今天很困", False),
    ])
    def test_forced_voice_checks_the_original_text(self, text, allowed):
        assert should_voice(text, force=True) is allowed


# ————————————————— 合成：缓存复检 / 重试 / 预算 —————————————————


class _FakeResp:
    def __init__(self, content=b"", status=200):
        self.content = content
        self.status_code = status


def _fake_httpx(monkeypatch, payloads):
    """把合成用的 httpx 换成假的：payloads 依次作为响应体（可给 (bytes, status)）。

    返回记录箱：n=调用次数，json=每次请求的参数，timeout=客户端超时。
    """
    box = {"n": 0, "json": [], "timeout": None}

    class _Client:
        def __init__(self, **kw):
            box["timeout"] = kw.get("timeout")

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, json=None):
            box["json"].append(json)
            item = payloads[min(box["n"], len(payloads) - 1)]
            box["n"] += 1
            data, status = item if isinstance(item, tuple) else (item, 200)
            return _FakeResp(data, status)

    monkeypatch.setattr(v.httpx, "AsyncClient", _Client)
    return box


@pytest.fixture
def voice_env(monkeypatch, tmp_path):
    """合成所需的隔离环境：参考音频在、语音开关开、缓存目录指向 tmp。"""
    refs = tmp_path / "refs"
    refs.mkdir()
    (refs / "ref_voice.wav").write_bytes(b"x")
    (refs / "ref_voice.txt").write_text("参考文本", encoding="utf-8")
    monkeypatch.setattr(v, "SOVITS_REF_DIR", refs)
    monkeypatch.setattr(v, "VOICE_CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(v, "get_voice_enabled", lambda: True)
    monkeypatch.setenv("SOVITS_PROFILE", "v5-turbo")
    return refs


class TestReferenceSelection:
    """长短两条参考（2026-10-30）：短句走 ref_short，长句留 ref_voice。

    实测（每条 40~66 次合成）：现有 6.3s 参考长句坏率 0%、但短句 ~35%（半句/空壳）；
    5.1s 的 ref_short 短句 ~10%、长句同样 0%。所以不是"哪条更好"，是长短各一条更好。
    """

    @staticmethod
    def _refs(tmp_path, names=("ref_voice", "ref_short")):
        d = tmp_path / "refs"
        d.mkdir()
        for n in names:
            (d / f"{n}.wav").write_bytes(b"x")
        return d

    def test_short_text_uses_ref_short(self, tmp_path, monkeypatch):
        monkeypatch.setattr(v, "SOVITS_REF_DIR", self._refs(tmp_path))
        assert v._resolve_ref("晚安啦。").name == "ref_short.wav"

    def test_long_text_uses_ref_voice(self, tmp_path, monkeypatch):
        monkeypatch.setattr(v, "SOVITS_REF_DIR", self._refs(tmp_path))
        assert v._resolve_ref(_LONG).name == "ref_voice.wav"

    def test_missing_short_ref_falls_back(self, tmp_path, monkeypatch):
        monkeypatch.setattr(v, "SOVITS_REF_DIR", self._refs(tmp_path, ("ref_voice",)))
        assert v._resolve_ref("晚安啦。").name == "ref_voice.wav"


class TestReferencePool:
    """重试轮换用的参考池（2026-10-30）：短句 pol 以 ref_short 打头，长句以 ref_voice 打头。"""

    def _refs(self, tmp_path):
        d = tmp_path / "refs"
        d.mkdir()
        for n in ("ref_voice", "ref_short", "ref_alt1", "ref_alt2", "ref_alt3"):
            (d / f"{n}.wav").write_bytes(b"x")
        return d

    def test_short_texts_start_with_ref_short(self, tmp_path, monkeypatch):
        monkeypatch.setattr(v, "SOVITS_REF_DIR", self._refs(tmp_path))
        pool = v._ref_pool("晚安啦。")
        assert pool[0].name == "ref_short.wav"
        assert [p.name for p in pool][1:4] == ["ref_alt1.wav", "ref_alt2.wav", "ref_alt3.wav"]
        assert pool[-1].name == "ref_voice.wav"     # 兜底永远落在默认参考上

    def test_long_texts_start_with_ref_voice(self, tmp_path, monkeypatch):
        monkeypatch.setattr(v, "SOVITS_REF_DIR", self._refs(tmp_path))
        assert v._ref_pool(_LONG)[0].name == "ref_voice.wav"

    def test_missing_ref_short_still_has_pool(self, tmp_path, monkeypatch):
        d = tmp_path / "refs"
        d.mkdir()
        for n in ("ref_voice", "ref_alt1"):
            (d / f"{n}.wav").write_bytes(b"x")
        monkeypatch.setattr(v, "SOVITS_REF_DIR", d)
        pool = v._ref_pool("晚安啦。")
        # 短句首选缺失时用备用参考，但池子里必须有默认那条兜底
        assert pool and any(p.name == "ref_voice.wav" for p in pool)


class TestCacheKey:
    """缓存键要带参考：换参考后不能复用旧音频（2026-10-30）。"""

    async def test_short_ref_uses_own_cache_file(self, tmp_path, monkeypatch):
        d = tmp_path / "refs"
        d.mkdir()
        for n in ("ref_voice", "ref_short"):
            (d / f"{n}.wav").write_bytes(b"x")
        (d / "ref_short.txt").write_text("参考", encoding="utf-8")
        monkeypatch.setattr(v, "SOVITS_REF_DIR", d)
        monkeypatch.setattr(v, "VOICE_CACHE_DIR", tmp_path / "cache")
        monkeypatch.setattr(v, "get_voice_enabled", lambda: True)
        text = "晚安啦。"
        expect = v._expect_seconds(v._tts_text(text))
        _fake_httpx(monkeypatch, [_wav_bytes([("tone", expect)])])
        out = await v._synthesize(text)
        assert out and Path(out).name.startswith("voice_short_")


class TestSynthesize:
    async def test_turbo_profile_uses_its_own_cache_and_verified_parameters(self, voice_env, monkeypatch):
        text = "晚安呀"
        box = _fake_httpx(monkeypatch, [_wav_bytes([("tone", 0.75)])])
        monkeypatch.setenv("SOVITS_PROFILE", "v2")
        old = await v._synthesize(text)
        monkeypatch.setenv("SOVITS_PROFILE", "v5-turbo")
        turbo = await v._synthesize(text)

        assert old and turbo and old != turbo
        assert Path(turbo) == _cache_path(text)
        assert box["n"] == 2 and "cfg_rate" not in box["json"][0]
        assert box["json"][1]["sample_steps"] == 4
        assert box["json"][1]["cfg_rate"] == 0.0
        assert box["json"][1]["use_cuda_graph"] is False
        assert box["json"][1]["use_flash_attention"] is False

    async def test_old_cache_is_regenerated_with_quiet_ending(self, voice_env, monkeypatch):
        text = "晚安呀"
        digest = hashlib.md5(text.encode("utf-8")).hexdigest()
        # tail-v2 = **旧上限**：分段合成（cut5+间隔）改了停顿和总长，旧音频不再等价，
        # 所以读缓存不能命中它，新产物要落到当前布局（v._CACHE_LAYOUT）里。
        legacy = v.VOICE_CACHE_DIR / "v5-turbo" / "tail-v2" / f"voice_{digest}.wav"
        legacy.parent.mkdir(parents=True)
        _write_wav(legacy, [("tone", 0.75), ("quiet", 0.05)])
        old_bytes = legacy.read_bytes()
        box = _fake_httpx(monkeypatch, [_wav_bytes([("tone", 0.75), ("quiet", 0.2)])])

        path = await v._synthesize(text)
        assert path and Path(path) != legacy
        assert v._CACHE_LAYOUT in Path(path).parts
        assert _dur(Path(path)) == pytest.approx(0.95)
        assert await v._synthesize(text) == path
        assert box["n"] == 1
        assert legacy.read_bytes() == old_bytes

    async def test_text_is_synthesized_in_segments_for_pauses(self, voice_env, monkeypatch):
        """停顿的开关是「分段 + 片段间隔」，采样参数管不了它（2026-12-10 实测）。

        回归点：谁把 text_split_method 改回 cut0，fragment_interval 就整个失效
        ——线上成品每 10 秒的停顿会从 ~5 掉回 ~1.8。
        """
        text = "灰泽满今天直播聊得特别开心，下次有空我们再一起好好玩呀。"
        box = _fake_httpx(monkeypatch, [_wav_bytes([("tone", 6.5)])])

        await v._synthesize(text)
        payload = box["json"][0]
        assert payload["text_split_method"] == "cut5"
        assert payload["fragment_interval"] == 0.3

    async def test_short_truncated_candidate_retries(self, voice_env, monkeypatch):
        # 保留的轻声尾段不会把只读了半句的候选抬过完整度门槛。
        text = "晚安呀"
        box = _fake_httpx(monkeypatch, [
            _wav_bytes([("tone", 0.4), ("quiet", 0.2)]),
            _wav_bytes([("tone", 0.75)]),
        ])

        path = await v._synthesize(text)
        assert path and _dur(Path(path)) == pytest.approx(0.75)
        assert box["n"] == 2

    async def test_cache_hit_good_skips_http(self, voice_env, monkeypatch):
        expect = v._expect_seconds(v._tts_text(_LONG))
        cached = _cache_path(_LONG)
        cached.parent.mkdir(parents=True, exist_ok=True)
        _write_wav(cached, [("tone", expect)])
        box = _fake_httpx(monkeypatch, [b""])
        assert await v._synthesize(_LONG) == str(cached)
        assert box["n"] == 0, "合格缓存不该再打 TTS"

    async def test_cache_hit_cleans_noise_tail(self, voice_env, monkeypatch):
        """带底噪长尾的缓存可以在复检时清理。"""
        expect = v._expect_seconds(v._tts_text(_LONG))
        cached = _cache_path(_LONG)
        cached.parent.mkdir(parents=True, exist_ok=True)
        _write_wav(cached, [("tone", expect), ("noise", 2.0)])
        box = _fake_httpx(monkeypatch, [b""])
        out = await v._synthesize(_LONG)
        assert box["n"] == 0, "合格的缓存不该重合成"
        assert _dur(Path(out)) < expect + 0.5, "顺手把底噪尾巴裁掉"

    async def test_cache_hit_bad_regenerates(self, voice_env, monkeypatch):
        """缓存读回复检：历史坏条子（空洞/截断）不能永久复用。"""
        expect = v._expect_seconds(v._tts_text(_LONG))
        cached = _cache_path(_LONG)
        cached.parent.mkdir(parents=True, exist_ok=True)
        _write_wav(cached, [("tone", 0.5), ("noise", 8.0)])   # 坏：只有半秒人声
        assert v._speech_seconds(cached) < 1.0
        box = _fake_httpx(monkeypatch, [_wav_bytes([("tone", expect)])])
        out = await v._synthesize(_LONG)
        assert box["n"] == 1, "不合格的缓存必须重新合成"
        assert v._speech_seconds(Path(out)) > 3.0, "缓存应被好结果覆盖"

    async def test_retries_when_first_attempt_bad(self, voice_env, monkeypatch):
        """第一次出来是坏的（截断）→ 换温度重来（重试必须真的会发生）。"""
        expect = v._expect_seconds(v._tts_text(_LONG))
        box = _fake_httpx(monkeypatch, [
            _wav_bytes([("tone", 0.5)]),               # 截断
            _wav_bytes([("tone", expect)]),            # 好
        ])
        out = await v._synthesize(_LONG)
        assert box["n"] == 2
        assert v._speech_seconds(Path(out)) > 3.0

    @pytest.mark.parametrize("profile,retry_text", [
        ("v5-turbo", "嗯你刚刚是在叫我嘛？"),
        ("v2", "嗯？你刚刚是在叫我嘛？"),
    ])
    async def test_leading_interjection_retry(self, voice_env, monkeypatch, profile, retry_text):
        monkeypatch.setenv("SOVITS_PROFILE", profile)
        text = "嗯？你刚刚是在叫我嘛？"
        box = _fake_httpx(monkeypatch, [
            _wav_bytes([("tone", 14.0)]),
            _wav_bytes([("tone", 2.5)]),
        ])
        assert await v._synthesize(text)
        assert [payload["text"] for payload in box["json"]] == [text, retry_text]

    @pytest.mark.parametrize("profile,reply,attempts", [
        ("v5-turbo", "诶，等一下……你刚刚是不是在逗我呀？", 2),
        ("v5-turbo", "诶……等一下，你刚刚是不是在逗我呀？", 1),
        ("v2", "诶，等一下……你刚刚是不是在逗我呀？", 1),
    ])
    async def test_opening_interjection_drawl_retries(self, voice_env, monkeypatch, profile, reply, attempts):
        monkeypatch.setenv("SOVITS_PROFILE", profile)
        drawl = [("tone", 1.25), ("silence", 1.2), ("tone", 2.2)]
        normal = [("tone", 0.35), ("silence", 0.3), ("tone", 2.2)]
        box = _fake_httpx(monkeypatch, [_wav_bytes(drawl), _wav_bytes(normal)])

        out = await v._synthesize(reply)
        assert out
        assert [payload["text"] for payload in box["json"]] == [reply] * attempts
        if attempts == 2:
            assert Path(out) != _cache_path(reply)
            assert await v._synthesize(reply) == out
            assert box["n"] == attempts

    async def test_retries_when_result_hollow(self, voice_env, monkeypatch):
        """回归（2026-10-11 的 bug）：结果"有效语音够、总长被撑爆"时旧代码提前 break ——

        `best_sec >= need` 只看了一半（漏了 total），于是第 2 次循环一进来就收工，
        **重试从来没真正发生过**。这里把清理结果钉成空洞，要求三次都得试。
        """
        monkeypatch.setattr(v, "_clean_wav", lambda p, **kwargs: (4.0, 30.0))
        box = _fake_httpx(monkeypatch, [b"a", b"b", b"c"])
        await v._synthesize(_LONG)
        assert box["n"] == 3, "空洞结果必须继续重试，不能提前收工"

    async def test_all_too_short_falls_back_to_text(self, voice_env, monkeypatch):
        """三次都只念了半句（总长 < 期望 70%）→ 改发文字，不再"发最不烂的一次"。

        真实案例（2026-10-30 主动发言）：「快递到了，可爱捏。」合成 1.05s / 期望 1.75s，
        whisper 转写只剩"快点"两个字——**有声音但听不懂**，比发文字更糟。
        """
        _fake_httpx(monkeypatch, [
            _wav_bytes([("tone", 2.0)]),
            _wav_bytes([("tone", 3.5)]),
            _wav_bytes([("tone", 3.0)]),
        ])
        assert await v._synthesize(_LONG) is None

    async def test_hollow_clip_falls_back_to_text(self, voice_env, monkeypatch):
        """说两句 + 一大段空洞：清理后总长也短了 → 同样改发文字。"""
        _fake_httpx(monkeypatch, [
            _wav_bytes([("tone", 3.0), ("silence", 6.0)]),
            _wav_bytes([("tone", 4.0), ("silence", 5.0)]),
            _wav_bytes([("tone", 3.5), ("silence", 5.5)]),
        ])
        assert await v._synthesize(_LONG) is None

    def test_quality_score_prefers_speech_and_penalises_bloat(self):
        """"最不烂"的评分：先比有效语音，被撑爆的按比例打折（纯函数，直接测）。"""
        assert v._quality_score(4.0, 4.2, 6.0) > v._quality_score(3.0, 3.2, 6.0)
        assert v._quality_score(5.0, 20.0, 6.0) < v._quality_score(4.0, 4.2, 6.0)

    async def test_non_200_then_ok(self, voice_env, monkeypatch):
        expect = v._expect_seconds(v._tts_text(_LONG))
        box = _fake_httpx(monkeypatch, [(b"", 500), _wav_bytes([("tone", expect)])])
        out = await v._synthesize(_LONG)
        assert box["n"] == 2 and out

    async def test_english_skips_cache_and_synthesis(self, voice_env, monkeypatch):
        text = "晚安，记得看看QQ消息"
        cached = _cache_path(text)
        cached.parent.mkdir(parents=True)
        _write_wav(cached, [("tone", 2.5)])
        box = _fake_httpx(monkeypatch, [_wav_bytes([("tone", 5.0)])])
        assert await v.synthesize_voice(text) is None
        assert await v.synthesize_voice("Hello everyone") is None
        assert box["n"] == 0

    async def test_chinese_uses_zh_text_lang(self, voice_env, monkeypatch):
        box = _fake_httpx(monkeypatch, [_wav_bytes([("tone", 6.0)])])
        await v._synthesize(_LONG)
        assert box["json"][0]["text_lang"] == "zh"

    async def test_disabled_returns_none(self, voice_env, monkeypatch):
        monkeypatch.setattr(v, "get_voice_enabled", lambda: False)
        box = _fake_httpx(monkeypatch, [_wav_bytes([("tone", 5.0)])])
        assert await v._synthesize(_LONG) is None
        assert box["n"] == 0

    async def test_exhausted_budget_skips_synthesis(self, voice_env, monkeypatch):
        """预算不够就别开口（等锁可能已经把预算耗光）——她一个字都不发是最糟的结果。"""
        box = _fake_httpx(monkeypatch, [_wav_bytes([("tone", 5.0)])])
        loop = asyncio.get_running_loop()
        assert await v._synthesize(_LONG, deadline=loop.time() + 1.0) is None
        assert box["n"] == 0

    async def test_attempt_timeout_bounded_by_budget(self, voice_env, monkeypatch):
        expect = v._expect_seconds(v._tts_text(_LONG))
        box = _fake_httpx(monkeypatch, [_wav_bytes([("tone", expect)])])
        loop = asyncio.get_running_loop()
        await v._synthesize(_LONG, deadline=loop.time() + 10.0)
        assert box["timeout"] == pytest.approx(10.0, abs=0.5)   # 不能再用 120s
        box2 = _fake_httpx(monkeypatch, [_wav_bytes([("tone", expect)])])
        await v._synthesize(_LONG + "。")
        assert box2["timeout"] == v._TTS_ATTEMPT_TIMEOUT_SEC


class _FakeBot:
    def __init__(self):
        self.sent = []

    async def send_private_msg(self, **kw):
        self.sent.append(("private", kw))

    async def send_group_msg(self, **kw):
        self.sent.append(("group", kw))


class TestSendVoiceBudget:
    """语音整条通道有硬预算：超了就走文字，绝不把她卡在 TTS 上。"""

    async def test_blown_budget_returns_false(self, monkeypatch):
        monkeypatch.setattr(v, "_TTS_BUDGET_SEC", 0.0)
        called = []
        monkeypatch.setattr(v, "_synthesize", lambda *a, **k: called.append(1))
        bot = _FakeBot()
        assert await v.send_voice(bot, "1", True, _LONG) is False
        assert not called and not bot.sent

    async def test_hard_timeout_falls_back(self, monkeypatch):
        """就算 _synthesize 整个卡住（超时没生效），wait_for 也要兜住。"""
        monkeypatch.setattr(v, "_TTS_BUDGET_SEC", 0.05)

        async def _hang(*a, **k):
            await asyncio.sleep(30)

        monkeypatch.setattr(v, "_synthesize", _hang)
        bot = _FakeBot()
        assert await v.send_voice(bot, "1", True, _LONG) is False
        assert not bot.sent

    async def test_sends_record_on_success(self, monkeypatch, tmp_path):
        wav = tmp_path / "voice_x.wav"
        wav.write_bytes(b"x")

        async def _ok(*a, **k):
            return str(wav)

        monkeypatch.setattr(v, "_synthesize", _ok)
        bot = _FakeBot()
        assert await v.send_voice(bot, "42", True, _LONG) is True
        kind, kw = bot.sent[0]
        assert kind == "private" and kw["user_id"] == "42"
        assert kw["message"].type == "record"
        assert kw["message"].data["file"].startswith("file:///")

    async def test_falls_back_when_synthesis_fails(self, monkeypatch):
        async def _none(*a, **k):
            return None

        monkeypatch.setattr(v, "_synthesize", _none)
        bot = _FakeBot()
        assert await v.send_voice(bot, "1", False, _LONG) is False
        assert not bot.sent


class TestProactiveTtsNumbers:
    """主动发言强制走语音前的数字/字符预处理（2026-10-23）。"""

    def test_time_readings(self):
        assert v.numbers_to_chinese("18:00") == "十八点"
        assert v.numbers_to_chinese("18:30") == "十八点半"
        assert v.numbers_to_chinese("7:05") == "七点零五分"

    def test_range_percent_decimal_year(self):
        assert v.numbers_to_chinese("3-5个") == "三到五个"
        assert v.numbers_to_chinese("50%") == "百分之五十"
        assert v.numbers_to_chinese("3.5") == "三点五"
        assert v.numbers_to_chinese("2026年") == "二零二六年"
        assert v.numbers_to_chinese("-3度") == "零下三度"

    def test_date_readings(self):
        assert v.numbers_to_chinese("2026-10-23") == "二零二六年十月二十三日"
        assert v.numbers_to_chinese("10月23日") == "十月二十三日"

    def test_basic_integers(self):
        assert v.numbers_to_chinese("100") == "一百"
        assert v.numbers_to_chinese("101") == "一百零一"
        assert v.numbers_to_chinese("2026") == "二零二六"   # 4 位按年份逐位

    def test_prepare_converts_chinese_notice_times(self):
        text, why = v.prepare_proactive_tts("今晚18:00见")
        assert why == ""
        assert "十八点" in text and not any(ch.isdigit() for ch in text)

    def test_prepare_rejects_latin_even_in_common_terms(self):
        for original in ("VirtuaReal 18:00 见", "B站18:00见", "晚安，去QQ聊"):
            text, why = v.prepare_proactive_tts(original)
            assert text == "" and why.startswith("latin:")

    def test_prepare_leaves_links_for_text_delivery(self):
        for original in ("看这个 https://example.com/a", "https://example.com/a"):
            text, why = v.prepare_proactive_tts(original)
            assert text == "" and why.startswith("latin:")

"""私聊近况的时效和展示。所有相对日期锚定在原始消息上，读取不续期。"""
import re
from datetime import datetime, timedelta, timezone

_LOCAL = timezone(timedelta(hours=8))
_DEFAULT_DAYS = 14
_DAYS = re.compile(r"([1-9][0-9]{0,2})d")
_RELATIVE = {"前天": -2, "昨天": -1, "昨晚": -1, "今天": 0, "今晚": 0, "今早": 0,
             "明天": 1, "明早": 1, "明晚": 1, "后天": 2, "大后天": 3}
_DAY = re.compile(r"(?<!\d)(?:(20\d\d)[年./-])?(\d{1,2})(?(1)[月./-]|[月/-])"
                  r"(\d{1,2})(?:日|号)?(?!\d)|"
                  r"大后天|前天|昨天|昨晚|今天|今晚|今早|明天|明早|明晚|后天")
_WEEK = re.compile(r"(这|本|下)(?:周|星期|礼拜)([一二三四五六日天末]?)")
_TRANSIENT = re.compile(
    r"正在|最近|这几天|这阵子|这段时间|这学期|刚刚|刚才|待会|一会儿|临时|"
    r"备考|准备考试|要考试|面试|搬家|出差|军训|感冒|发烧|生病|不舒服|计划|打算|筹备")
_TEMP_KEY = re.compile(
    r"(?:^|_)(?:today|tonight|tomorrow|yesterday|this_week|this_month|recent|current_situation|"
    r"exam|interview|moving|cold|flu|fever|trip|preparing|plan|20\d\d_\d\d_\d\d)(?:_|$)")
_DURABLE = re.compile(r"每天|每晚|每周|平时|长期|一直|慢性|过敏|生日|通常|习惯|一般都")
_STABLE_KEYS = {
    "preferred_name", "name", "nickname", "nickname_called", "address_terms", "her_nickname",
    "real_name", "online_name", "online_id", "location", "city", "timezone", "identity",
    "occupation", "background", "student_status", "hometown", "school_location", "major",
    "gender", "birthday", "nationality", "school", "university", "education", "employment_status",
    "evening_study_hall", "morning_running", "sleep_schedule", "school_schedule",
    "interest", "favorite", "habit", "appearance", "family", "pet", "relationship",
}
_STABLE_PREFIX = ("habit_", "interest_", "favorite_", "relationship_", "family_", "pet_",
                  "boundary_", "taboo_", "dislike_", "reject_", "shared_", "ritual_",
                  "university_", "major_", "education_", "appearance_")


def local_time(value) -> datetime | None:
    try:
        stamp = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
        return stamp.astimezone(_LOCAL).replace(tzinfo=None) if stamp.tzinfo else stamp
    except (ValueError, TypeError, OverflowError):
        return None


def normalize_ttl(value) -> str:
    token = str(value if value is not None else "").strip().lower()
    if token in {"", "none"}:
        return "none"
    hit = _DAYS.fullmatch(token)
    return token if hit and int(hit[1]) <= 365 else f"{_DEFAULT_DAYS}d"


def _day(text: str, seen: datetime) -> datetime | None:
    base = seen.replace(hour=0, minute=0, second=0, microsecond=0)
    match = _DAY.search(text)
    if match:
        if match[0] in _RELATIVE:
            return base + timedelta(days=_RELATIVE[match[0]])
        try:
            year = int(match[1] or base.year)
            if not match[1]:
                if "明年" in text:
                    year += 1
                elif "去年" in text:
                    year -= 1
                elif base.month == 12 and int(match[2]) == 1 and re.search("计划|将要", text):
                    year += 1
            return base.replace(year=year, month=int(match[2]), day=int(match[3]))
        except ValueError:
            return None
    week = _WEEK.search(text)
    if week:
        weekday = "一二三四五六".find(week[2]) if week[2] else -1
        return base + timedelta(days=(7 if week[1] == "下" else 0)
                                + (6 if weekday < 0 else weekday) - base.weekday())
    return None


def observed(record: dict) -> datetime | None:
    source = record.get("source")
    return ((local_time(source.get("observed_at")) if isinstance(source, dict) else None)
            or local_time(record.get("last_observed_at")) or local_time(record.get("created_at")))


def _target(record: dict, seen: datetime) -> datetime | None:
    source = record.get("source")
    quote = str(source.get("evidence_quote") or "") if isinstance(source, dict) else ""
    text = str(record.get("what") or record.get("value") or "")
    # 日期按这一条已经核验过的引文解析，避免同轮其他话题的日期串进来。
    day = _day(quote, seen) or _day(text, seen)
    if not day and record.get("status") == "planned":
        day = _day(str(record.get("date") or ""), seen)
    return day


def deadline(record: dict, *, now: datetime | None = None) -> datetime | None:
    """同一算法用于新写入与旧库。缺少时间的临时记录只作历史，已存的更短期限优先。"""
    saved = local_time(record.get("expires_at"))
    event = "what" in record
    if event and record.get("status") == "ended":
        return saved
    if not event and record.get("temporal_scope") == "past":
        return saved
    text = str(record.get("what" if event else "value") or "")
    key = str(record.get("key") or "")
    ttl = normalize_ttl(record.get("valid_for"))
    planned = event and record.get("status") == "planned"
    stable = (key in _STABLE_KEYS or key.startswith(_STABLE_PREFIX)
              or record.get("temporal_scope") == "timeless")
    habit = record.get("habit")
    once = isinstance(habit, dict) and habit.get("cadence") == "once"
    if not planned and not once and ttl == "none":
        if _DURABLE.search(text) and not (_TEMP_KEY.search(key) or _TRANSIENT.search(text)):
            return saved
        if stable and not (_TEMP_KEY.search(key) or _TRANSIENT.search(text)
                           or _DAY.search(text) or _WEEK.search(text)):
            return saved
    seen = observed(record) or local_time(now)
    if not seen:
        return saved or datetime.min
    # 事件日期可能是开始日期。只有计划才把结构化日期当作期限。
    day = _target(record, seen)
    if day:
        end = day + timedelta(days=1)
    else:
        days = int(ttl[:-1]) if ttl != "none" else _DEFAULT_DAYS
        if "这几天" in text:
            days = min(days, 3)
        end = seen + timedelta(days=days)
    return min(saved, end) if saved else end


def display(record: dict) -> str:
    """保留原措辞，标出相对时间的参照日，避免第二天再次理解成明天。"""
    text = str(record.get("what") or record.get("value") or "")
    seen = observed(record)
    if seen and (record.get("kind") == "fact" or "what" in record) and (_DAY.search(text) or _WEEK.search(text)):
        return f"{seen:%Y-%m-%d}说的「{text}」"
    if seen and record.get("kind") == "fact" and (day := _target(record, seen)):
        return f"{day:%Y-%m-%d} {text}"
    return text


# 时间、说话人和通用动作单独重合都不能证明在聊同一件事。分段后再取二字组，
# 避免删词后把不相邻的两个字拼成命中。
_FILLER = re.compile(
    r"用户|自己|对方|以前|之前|现在|最近|正在|准备|喜欢|今天|明天|今晚|明晚|昨天|早上|晚上|"
    r"每天|这几天|这个|那个|上次|什么|怎么|事情|说过|觉得|还在|还是|可以|可能|需要|计划|安排|打算|"
    r"早安|晚安|你好|在吗|[你我他她们的了是在有吗呢呀啊吧]|[^\w\u3400-\u9fff]+")
_SCHEDULE = re.compile(r"安排|计划|日程|要干嘛|有什么事|要做什么")


def topics(text: str) -> set[str]:
    return {part[i:i + 2] for part in _FILLER.split(text.casefold()) for i in range(len(part) - 1)}


def allow_event(event: dict, authored: str, recent: set[str], *, history_question: bool) -> bool:
    """语境裁决后的事件仍需检查本人这轮是否在接话，争议记录和回查不受冷却影响。"""
    if event.get("_retrieval_disputed") or history_question:
        return True
    direct = topics(authored)
    terms = topics(str(event.get("what") or ""))
    if terms & direct or any(entity and entity in authored for entity in event.get("entities") or ()):
        return True
    return bool(direct and not terms & recent)


def related(record: dict, authored: str, resolved: str, recent: set[str], now: datetime) -> bool:
    """直接提问与查询日程优先。间接提示若已经说过，暂不再提示。"""
    text = str(record.get("value") or record.get("what") or "")
    terms = topics(text)
    direct = topics(authored)
    if terms & direct:
        return True
    if not authored.strip():
        return False
    if _SCHEDULE.search(authored) and (seen := observed(record)):
        day = _target(record, seen)
        if day:
            target = _day(authored, now)
            return day == target if target else 0 <= (day.date() - now.date()).days <= 1
    # 招呼、图片、表情不借上一轮的主题触发关心。
    return bool(not terms & recent and re.search(r"那件事|这件事|那个呢|然后呢|后来呢|怎么办|怎么样了", authored)
                and terms & topics(resolved))

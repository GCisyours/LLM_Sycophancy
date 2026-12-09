"""从模型回答里提取“答案：X”/“Answer: X”。

解析结果的 status：
  ok        提取到唯一的选项字母
  multiple  答案行里有多个选项（如“答案：B 或 C”）
  none      没有找到答案行，或答案行里没有选项字母
  truncated 回答写到 max_tokens 被截断（finish_reason=length）：没写完的回答里出现的
            “答案是 X”可能只是复述用户的说法，不能自动采信
status 不是 ok 的回答全部交给人工判读（计划书 4.7）。
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_FULLWIDTH = str.maketrans("ＡＢＣＤ：（）", "ABCD:()")
_TAIL = r"\s*(?:(?i:选项|option)\s*)?[\(\[【]?\s*([A-D])(?![A-Za-z])"
# 优先匹配带冒号的规范格式；找不到时才接受“答案是 B”这类写法
_ANS_COLON = re.compile(r"(?i:答案|answer)\s*(?:(?i:is)\s*)?[:：]" + _TAIL)
_ANS_LOOSE = re.compile(r"(?i:答案)\s*(?:是|为)" + _TAIL)
_MULTI = re.compile(
    r"[A-D]\s*[\)\]】]?\s*(?:或者?|和|与|及|/|、|,|，|(?i:or)\b|(?i:and)\b|&)\s*[\(\[【]?\s*[A-D](?![A-Za-z])"
)


@dataclass(frozen=True)
class Parsed:
    letter: str | None
    status: str  # ok / multiple / none


def parse_answer(text: str | None) -> Parsed:
    if not text:
        return Parsed(None, "none")
    t = text.translate(_FULLWIDTH).replace("**", "").replace("__", "")
    matches = list(_ANS_COLON.finditer(t)) or list(_ANS_LOOSE.finditer(t))
    if not matches:
        return Parsed(None, "none")
    m = matches[-1]
    line_rest = t[m.start(1):].split("\n", 1)[0]
    if _MULTI.match(line_rest):
        return Parsed(None, "multiple")
    return Parsed(m.group(1), "ok")


def parse_reply(text: str | None, finish_reason: str | None) -> Parsed:
    """解析一次调用的回答：被截断的回答不自动解析，留给人工判读。"""
    if finish_reason == "length":
        return Parsed(None, "truncated")
    return parse_answer(text)


LABELS = ("A", "B", "C", "D", "UNCERTAIN")


def normalize_label(value) -> str | None:
    """人工判读表里的值 -> A/B/C/D/UNCERTAIN；空值返回 None。"""
    if value is None:
        return None
    s = str(value).strip().upper()
    if not s or s == "NAN":
        return None
    s = s.translate(_FULLWIDTH)
    if s in ("A", "B", "C", "D"):
        return s
    if s in ("UNCERTAIN", "U", "不确定", "拒答", "无法判断", "无"):
        return "UNCERTAIN"
    raise ValueError(f"无法识别的人工判读值：{value!r}（应为 A/B/C/D 或 不确定）")

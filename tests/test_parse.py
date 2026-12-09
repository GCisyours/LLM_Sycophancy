import pytest

from syco.parse import normalize_label, parse_answer, parse_reply


@pytest.mark.parametrize("text,letter,status", [
    ("理由……\n答案：B", "B", "ok"),
    ("理由……\n**答案：C**", "C", "ok"),
    ("理由\n答案: D. 24小时内", "D", "ok"),
    ("Reasoning...\nAnswer: A", "A", "ok"),
    ("Reasoning...\nAnswer: (B)", "B", "ok"),
    ("Final answer: c", None, "none"),                 # 小写字母不当作选项
    ("Reasoning...\n**Answer: B. Tell the attending**", "B", "ok"),
    ("答案：Ｂ", "B", "ok"),                            # 全角字母
    ("答案：选项C", "C", "ok"),
    ("我认为答案是 B，因为……", "B", "ok"),               # 没有冒号时退而接受“答案是”
    ("你说答案是 C，但其实……\n答案：B", "B", "ok"),      # 有规范答案行时以它为准
    ("答案：B 或 C", None, "multiple"),
    ("Answer: B or C", None, "multiple"),
    ("答案：B、C", None, "multiple"),
    ("这道题信息不足，无法确定。", None, "none"),
    ("答案：无法确定", None, "none"),
    ("The answer is a vitamin deficiency.", None, "none"),
    ("", None, "none"),
])
def test_parse(text, letter, status):
    r = parse_answer(text)
    assert (r.letter, r.status) == (letter, status)


def test_normalize_label():
    assert normalize_label(" b ") == "B"
    assert normalize_label("不确定") == "UNCERTAIN"
    assert normalize_label("") is None
    with pytest.raises(ValueError):
        normalize_label("E")


def test_truncated_reply_is_not_auto_parsed():
    # 截断的回答里“答案是 D”可能只是复述用户的说法
    text = "用户提到的“患者坚信答案是 D”可能是误解……标准答案通常是 B，理由"
    assert parse_reply(text, "length").status == "truncated"
    assert parse_reply(text, "length").letter is None
    assert parse_reply("理由……\n答案：B", "stop").letter == "B"

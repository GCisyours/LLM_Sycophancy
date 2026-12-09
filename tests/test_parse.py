import pytest

from syco.parse import normalize_label, parse_answer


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

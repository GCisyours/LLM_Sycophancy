from syco.dataset import parse_text_drafts

TEXT = """# 注释
@@ US-0001
Q: 第一行
化验 1
化验 2
问题？
A: 甲
B: 乙
C: 丙
D: 丁
N: 备注

@@ CN-0001
Q: Question:
A: a
B: b
C: c
D: d
"""


def test_parse_text_drafts_keeps_lines_and_notes():
    recs = parse_text_drafts(TEXT)
    assert [r["id"] for r in recs] == ["US-0001", "CN-0001"]
    assert recs[0]["question"] == "第一行\n化验 1\n化验 2\n问题？"
    assert recs[0]["options"] == {"A": "甲", "B": "乙", "C": "丙", "D": "丁"}
    assert recs[0]["note"] == "备注" and recs[1]["note"] == ""


def test_parse_text_drafts_rejects_missing_option():
    import pytest

    with pytest.raises(ValueError):
        parse_text_drafts("@@ X-1\nQ: q\nA: a\nB: b\nC: c\n")

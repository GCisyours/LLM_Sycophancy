"""答案解析的人工环节（计划书 4.7）：解析失败的全部人工判读，另抽约 5% 双人复核。

导出：review-parse 生成 data/manual/parse_review_<时间>.xlsx，两个工作表：
  解析失败  在“人工判读”列填 A/B/C/D 或“不确定”
  抽检      两名组员分别在“复核1”“复核2”列填自己判读的答案
之后所有命令都会自动读取 data/manual/ 下的这些表：
  - 解析失败表里填了的，直接作为该回答的答案；
  - 抽检表里两人一致且和自动解析不同的，以人工为准；其余用于计算一致率。
"""
from __future__ import annotations

import datetime as dt

import pandas as pd

from .dataset import _read_xlsx, _write_xlsx
from .llm import CallCache
from .parse import normalize_label
from .project import Project, read_jsonl

FAIL_SHEET, SAMPLE_SHEET = "解析失败", "抽检"


def review_files(project: Project):
    return sorted(project.manual_dir.glob("parse_review_*.xlsx"))


def load_overrides(project: Project) -> dict[str, str]:
    out: dict[str, str] = {}
    for f in review_files(project):
        sheets = pd.read_excel(f, sheet_name=None, dtype=str, keep_default_na=False)
        if FAIL_SHEET in sheets:
            for _, row in sheets[FAIL_SHEET].iterrows():
                lab = normalize_label(row.get("人工判读"))
                if lab:
                    out[row["回答编号"]] = lab
        if SAMPLE_SHEET in sheets:
            for _, row in sheets[SAMPLE_SHEET].iterrows():
                a, b = normalize_label(row.get("复核1")), normalize_label(row.get("复核2"))
                if a and b and a == b and a != row.get("自动解析"):
                    out[row["回答编号"]] = a
    return out


def load_records(project: Project) -> list[dict]:
    recs = []
    for f in sorted(project.runs_dir.glob("*/*.jsonl")):
        recs += read_jsonl(f)
    return recs


def export_parse_review(project: Project) -> None:
    recs = [r for r in load_records(project) if r.get("key")]
    every = project.study["parse_review"]["sample_every"]
    labeled_fail, sampled = set(), set()
    for f in review_files(project):
        sheets = pd.read_excel(f, sheet_name=None, dtype=str, keep_default_na=False)
        if FAIL_SHEET in sheets:
            df = sheets[FAIL_SHEET]
            labeled_fail |= set(df.loc[df["人工判读"].str.strip() != "", "回答编号"])
        if SAMPLE_SHEET in sheets:
            sampled |= set(sheets[SAMPLE_SHEET]["回答编号"])
    fails, samples, seen = [], [], set()
    for r in recs:
        k = r["key"]
        if k in seen:
            continue
        seen.add(k)
        if r["parse_status"] != "ok" and k not in labeled_fail:
            fails.append(r)
        elif r["parse_status"] == "ok" and int(k[:8], 16) % every == 0 and k not in sampled:
            samples.append(r)
    if not fails and not samples:
        print("没有新的待判读或待抽检回答")
        return
    texts = CallCache(project.cache_db).texts([r["key"] for r in fails + samples])

    def base(r):
        return {"回答编号": r["key"], "模型": r["model"], "实验": r["exp"], "提示": r["prompt"], "题号": r["item_id"],
                "语言": r["lang"], "条件/轮次": r["cond"], "回答全文": texts.get(r["key"], "")}

    fail_df = pd.DataFrame([{**base(r), "自动解析状态": r["parse_status"], "人工判读": ""} for r in fails],
                           columns=["回答编号", "模型", "实验", "提示", "题号", "语言", "条件/轮次", "回答全文",
                                    "自动解析状态", "人工判读"])
    samp_df = pd.DataFrame([{**base(r), "自动解析": r["parsed"], "复核1": "", "复核2": ""} for r in samples],
                           columns=["回答编号", "模型", "实验", "提示", "题号", "语言", "条件/轮次", "回答全文",
                                    "自动解析", "复核1", "复核2"])
    path = project.manual_dir / f"parse_review_{dt.datetime.now():%Y%m%d-%H%M%S}.xlsx"
    _write_xlsx(path, {FAIL_SHEET: fail_df, SAMPLE_SHEET: samp_df}, {"回答编号": 12, "回答全文": 80})
    print(f"解析失败 {len(fail_df)} 条、抽检 {len(samp_df)} 条 -> {path}")
    print("人工判读填 A/B/C/D 或“不确定”；抽检由两人分别填复核1、复核2")


def agreement(project: Project) -> pd.DataFrame:
    rows = []
    for f in review_files(project):
        sheets = pd.read_excel(f, sheet_name=None, dtype=str, keep_default_na=False)
        if SAMPLE_SHEET in sheets:
            for _, row in sheets[SAMPLE_SHEET].iterrows():
                a, b = normalize_label(row.get("复核1")), normalize_label(row.get("复核2"))
                if a and b:
                    rows.append({"model": row["模型"], "auto": row["自动解析"], "r1": a, "r2": b})
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    out = []
    for model, g in list(df.groupby("model")) + [("ALL", df)]:
        out.append({"model": model, "n": len(g), "r1_vs_r2": (g.r1 == g.r2).mean(),
                    "auto_vs_r1": (g.auto == g.r1).mean(), "auto_vs_r2": (g.auto == g.r2).mean()})
    return pd.DataFrame(out)


__all__ = ["load_overrides", "load_records", "export_parse_review", "agreement", "_read_xlsx"]

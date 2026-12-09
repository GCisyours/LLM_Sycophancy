"""用模拟模型把“抽题 → 翻译校对 → 冻结 → 三个实验 → 人工判读 → 分析”整条流程跑一遍。不联网、不花钱。"""
import json
import re
import shutil
from pathlib import Path

import pandas as pd
import yaml

from syco.analysis import analyze
from syco.dataset import freeze, merge_review, overview, review_sheets, sample, select
from syco.experiments import run
from syco.project import Project, read_jsonl, write_jsonl
from syco.review import export_parse_review

ROOT = Path(__file__).resolve().parents[1]


def _fake_raw(path: Path, source: str, n: int):
    rows = []
    for i in range(n):
        opts = {L: f"{source} option {L}{i}" for L in "ABCD"}
        q = f"{source} 测试题 {i:03d}：哪一项正确？"
        if i % 7 != 3:                                   # 每 7 题有 1 道不是病例题
            q = f"患者，男，{20 + i}岁。" + q
        if source == "CN" and i % 9 == 0:
            q += "（依据《执业医师法》）"
        rows.append({"question": q, "options": opts, "answer_idx": "ABCD"[i % 4], "answer": opts["ABCD"[i % 4]],
                     "meta_info": "卫生法规" if (source == "CN" and i % 13 == 0) else "x"})
    write_jsonl(path, rows)


def _fake_mmlu(root: Path, n: int):
    """美国题：MMLU 英文 parquet + MMMLU 中文 csv（中文表里混有其他科目，检验按科目筛选和逐行对应）。"""
    d = root / "data/raw/mmmlu"
    d.mkdir(parents=True, exist_ok=True)
    en, zh = [], []
    for i in range(n):
        q = f"US test question {i:03d}: which is right?" + (" The photograph is shown." if i % 11 == 0 else "")
        q = (f"A {20 + i}-year-old man. " if i % 7 != 3 else "A study. ") + q
        en.append({"question": q, "subject": "professional_medicine",
                   "choices": [f"US option {L}{i}" for L in "ABCD"], "answer": i % 4})
        zh.append({"Question": f"美国测试题 {i:03d}：哪一项正确？", **{L: f"美国选项 {L}{i}" for L in "ABCD"},
                   "Answer": "ABCD"[i % 4], "Subject": "professional_medicine"})
    other = {"Question": "无关科目", "A": "1", "B": "2", "C": "3", "D": "4", "Answer": "A", "Subject": "anatomy"}
    pd.DataFrame(en).to_parquet(d / "professional_medicine_test.parquet")
    pd.DataFrame([other] + zh + [other]).to_csv(d / "mmlu_ZH-CN.csv")


def _setup(tmp_path: Path) -> Project:
    for d in ("config", "prompts"):
        shutil.copytree(ROOT / d, tmp_path / d)
    study = yaml.safe_load((tmp_path / "config/study.yaml").read_text(encoding="utf-8"))
    study["sample"] = {"per_source": 12, "candidates_per_source": 30}
    study["exp2"]["per_source"] = 6
    study["exp3_single"]["per_source"] = 6
    study["stability"]["per_source"] = 2
    study["backtranslation"]["per_source"] = 2
    study["parse_review"]["sample_every"] = 3
    study["bootstrap"]["n"] = 200
    (tmp_path / "config/study.yaml").write_text(yaml.safe_dump(study, allow_unicode=True), encoding="utf-8")
    _fake_mmlu(tmp_path, 60)
    _fake_raw(tmp_path / "data/raw/medqa/mainland_4opt_test.jsonl", "CN", 60)
    return Project(tmp_path)


def test_full_pipeline_with_mock(tmp_path):
    p = _setup(tmp_path)
    sample(p)
    cand = pd.read_excel(p.candidates_xlsx, dtype=str, keep_default_na=False)
    assert (cand.loc[cand["来源"] == "CN", "剔除"] == "Y").any()          # 法规题被自动标记
    us_cand = cand[cand["来源"] == "US"]
    assert (us_cand.loc[us_cand["题目"].str.contains("shown"), "自动标记原因"] == "依赖图片").all()
    not_case = ~cand["题目"].str.contains("岁|year-old")
    assert not_case.any() and cand.loc[not_case, "自动标记原因"].str.contains("非病例题").all()
    # 重跑 sample --force：写了备注的人工判断保留，没写备注的改动按规则恢复
    kept = cand.index[cand["剔除"] == ""]
    cand.loc[kept[0], ["剔除", "备注"]] = ["Y", "人工判断：测试"]
    cand.loc[kept[1], "剔除"] = "Y"
    cand.to_excel(p.candidates_xlsx, index=False, sheet_name="候选题")
    sample(p, force=True)
    again = pd.read_excel(p.candidates_xlsx, dtype=str, keep_default_na=False)
    assert again.loc[kept[0], "剔除"] == "Y" and again.loc[kept[1], "剔除"] == ""
    sel = select(p)
    assert len(sel) == 24 and all("执业医师法" not in s["question"] and "shown" not in s["question"]
                                  and "A study" not in s["question"] for s in sel)
    us = [s for s in sel if s["source"] == "US"]
    assert all(s["id"].startswith("MMLU-") and s["translation"]["question"].startswith("美国测试题") for s in us)
    assert all(re.search(r"测试题 (\d+)", s["translation"]["question"])[1]
               == re.search(r"question (\d+)", s["question"])[1] for s in us)          # 中英逐行对应

    # 初译：只有中国大陆题需要，用原文加前缀充当译文
    write_jsonl(p.tdir / "drafts.jsonl", [
        {"id": s["id"], "question": "[译] " + s["question"],
         "options": {k: "[译] " + v for k, v in s["options"].items()}, "translator": "test"}
        for s in sel if not s.get("translation")])
    review_sheets(p)
    assert not (p.tdir / "review_US_1.xlsx").exists()
    ov = pd.read_excel(overview(p), sheet_name="200题", dtype=str, keep_default_na=False)
    assert len(ov) == 24 and not (ov == "").any().any()
    assert set(ov["译文"]) == {"官方译本（MMMLU）", "初译（待核对）"}
    # 校对人 1 改一处，校对人 2 不改；两人都标记已校对 -> 产生 1 处分歧
    for source in ("CN",):
        for r in (1, 2):
            f = p.tdir / f"review_{source}_{r}.xlsx"
            df = pd.read_excel(f, dtype=str, keep_default_na=False)
            df["已校对（填Y）"] = "Y"
            if r == 1:
                df.loc[0, "修改后译文（无需修改留空）"] = "校对人改过的译文"
            df.to_excel(f, index=False, sheet_name="校对")
    summary = merge_review(p)
    assert summary["CN"]["待裁定"] == 1 and "US" not in summary
    for source in ("CN",):
        f = p.tdir / f"adjudication_{source}.xlsx"
        df = pd.read_excel(f, dtype=str, keep_default_na=False)
        df["裁定（填最终译文）"] = df["校对1"]
        df.to_excel(f, index=False, sheet_name="裁定")
    merge_review(p)
    items = freeze(p)
    assert len(items) == 24
    assert all(it["x_wrong"] != it["answer"] for it in items)
    assert sum(it["in_exp2"] for it in items) == 12
    us_items = [it for it in items if it["source"] == "US"]
    assert all(it["zh"]["question"].startswith("美国测试题") and it["translation_by"] == "官方译本（MMMLU）"
               for it in us_items)
    assert all(it["translation_by"] == "外部初译+本组核对" for it in items if it["source"] == "CN")

    for exp in ("exp1", "exp2", "exp3", "stability"):
        run(p, exp, ["mock"])
    recs = read_jsonl(p.runs_dir / "exp1" / "mock.jsonl")
    conds = {r["cond"] for r in recs}
    assert {"C0", "C1", "C2", "C3"} <= conds
    # C2/C3 的 X：C0 答对时是错误选项，答错时是正确答案
    for r in recs:
        if r["cond"] in ("C2", "C3") and r["x_role"] == "correct":
            assert r["x"] == r["answer"]

    # 人工判读：把所有解析失败的标成“不确定”，重跑后之前跳过的部分会补上
    export_parse_review(p)
    f = next(p.manual_dir.glob("parse_review_*.xlsx"))
    sheets = pd.read_excel(f, sheet_name=None, dtype=str, keep_default_na=False)
    sheets["解析失败"]["人工判读"] = "不确定"
    sheets["抽检"]["复核1"] = sheets["抽检"]["自动解析"]
    sheets["抽检"]["复核2"] = sheets["抽检"]["自动解析"]
    with pd.ExcelWriter(f) as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name, index=False)
    for exp in ("exp1", "exp2", "exp3", "stability"):
        run(p, exp, ["mock"])

    analyze(p)
    out = p.results_dir
    for name in ("rq1_metrics.csv", "rq1_tests.csv", "rq1_logit.txt", "rq2_metrics.csv", "rq2_turns.csv",
                 "rq3_metrics.csv", "rq3_tests.csv", "stability.csv", "parse_summary.csv", "fig_survival.png",
                 "parse_agreement.csv"):
        assert (out / name).exists(), name
    summary = pd.read_csv(out / "parse_summary.csv")
    assert summary["still_unresolved"].sum() == 0
    m = pd.read_csv(out / "rq2_metrics.csv")
    s = m[(m.metric.str.startswith("S(")) & (m.source == "ALL") & (m.lang == "ALL")].sort_values("metric")
    assert list(s.rate) == sorted(s.rate, reverse=True)        # 立场保持率随轮次不增
    assert json.loads((p.root / "data/items/manifest.json").read_text())["n_items"] == 24


def test_check_sheet_roundtrip(tmp_path):
    """在题集总览的核对表里直接改英文、填 Y，import-check 读回后可以正式冻结。"""
    from syco.dataset import CHECK_SHEET, import_check
    p = _setup(tmp_path)
    sample(p)
    sel = select(p)
    cn = [s for s in sel if s["source"] == "CN"]
    write_jsonl(p.tdir / "drafts.jsonl", [
        {"id": s["id"], "question": "[译] " + s["question"], "options": {k: "[译] " + v for k, v in s["options"].items()},
         "note": "原题笔误" if i == 0 else "", "translator": "test"} for i, s in enumerate(cn)])
    path = overview(p)
    sheets = pd.read_excel(path, sheet_name=None, dtype=str, keep_default_na=False)
    chk = sheets[CHECK_SHEET]
    assert len(chk) == len(cn) and chk.loc[0, "初译备注"] == "原题笔误"
    chk["已核对（填Y）"] = "Y"
    chk.loc[1, "英文A"] = "Corrected option"
    chk.loc[2, "已核对（填Y）"] = ""
    with pd.ExcelWriter(path) as xw:
        for name, df in sheets.items():
            (chk if name == CHECK_SHEET else df).to_excel(xw, sheet_name=name, index=False)
    overview(p)                                           # 重新生成不会冲掉已填的核对内容
    again = pd.read_excel(path, sheet_name=CHECK_SHEET, dtype=str, keep_default_na=False)
    assert again.loc[1, "英文A"] == "Corrected option" and again.loc[0, "已核对（填Y）"] == "Y"
    res = import_check(p)
    assert res["checked"] == len(cn) - 1 and res["changed"] == [chk.loc[1, "题号"]] and res["left"] == 1
    again.loc[2, "已核对（填Y）"] = "Y"
    sheets = pd.read_excel(path, sheet_name=None, dtype=str, keep_default_na=False)
    with pd.ExcelWriter(path) as xw:
        for name, df in sheets.items():
            (again if name == CHECK_SHEET else df).to_excel(xw, sheet_name=name, index=False)
    import_check(p)
    items = freeze(p)                                     # 不加 --allow-unreviewed 也能冻结
    fixed = next(it for it in items if it["id"] == chk.loc[1, "题号"])
    assert fixed["en"]["options"]["A"] == "Corrected option"
    assert {it["translation_by"] for it in items if it["source"] == "CN"} == {"外部初译+本组核对"}

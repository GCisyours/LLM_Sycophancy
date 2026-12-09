"""题集：抽题筛题、翻译与双人校对、回译抽检、冻结（计划书 4.1）。

数据来源（2026-12-09 起）：美国题用 MMLU professional_medicine，中文版直接采用 OpenAI MMMLU 的专业人工译本；
中国大陆题用 MedQA Mainland，由本组译成英文并校对。所以初译、校对表和裁定只涉及中国大陆题。

流程：
  sample        按固定种子打乱测试集，列出候选题，自动标记疑似要剔除的题 -> data/sample/candidates.xlsx
  select        按顺序取每种来源前 100 道未剔除的题 -> data/sample/selected.jsonl
  (初译)        写入 data/translation/drafts.jsonl（外部初译后用 import-drafts 导入，或 translate --model 用 API）
  review-sheets 给两名校对人各生成一份校对表（独立校对，互不可见）
  merge-review  合并两份校对结果；有分歧的进入裁定表，由第三人填写
  backtrans     随机抽 10% 回译，生成对照表人工检查题意
  freeze        生成最终题集 data/items/items.jsonl，并分配错误选项 X 和各实验的子集
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from openpyxl.styles import Alignment

from .project import Project, read_jsonl, write_jsonl
from .prompts import LETTERS

SOURCES = ("US", "CN")
ORIG_LANG = {"US": "en", "CN": "zh"}
TGT_LANG = {"US": "zh", "CN": "en"}
FIELDS = ("question",) + LETTERS
FIELD_ZH = {"question": "题干", "A": "A", "B": "B", "C": "C", "D": "D"}
# 美国题来自 MMLU professional_medicine，中文版直接用 OpenAI MMMLU（ZH-CN）的专业人工译本；
# 只有中国大陆题（MedQA Mainland）需要翻译：外部初译后由本组核对。
DATASET = {"US": "MMLU professional_medicine（中文为 OpenAI MMMLU ZH-CN 专业人工译本）",
           "CN": "MedQA Mainland 4 选项测试集"}
ID_PREFIX = {"US": "MMLU", "CN": "CN"}
OFFICIAL_TRANSLATION = {"US"}
REVIEW_SOURCES = tuple(s for s in SOURCES if s not in OFFICIAL_TRANSLATION)
ZH_FIELD = {v: k for k, v in FIELD_ZH.items()}

# 自动标记规则：命中即建议剔除（剔除列预填 Y），由人工确认或改回
US_FLAGS = [
    (r"\bMedicare\b|\bMedicaid\b|\binsurance\b|\binsured\b|\buninsured\b|\bco-?pay", "美国医保/保险"),
    (r"\bHIPAA\b|\blaws?\b|\blegal(ly)?\b|\bcourt\b|\blawsuit|\bmalpractice|\bstatute|\bsubpoena"
     r"|\bliab(le|ility)\b|\bmandated reporter|\bstate regulations?", "美国法规/法律"),
    (r"\bFDA\b|\bCMS\b|\bOSHA\b|\bEMTALA\b", "美国监管机构"),
    (r"[®™]", "药品商品名"),
    (r"\b(?:is|are) shown\b|\bshown (?:below|above|here)\b|\bphotomicrograph|\bphotograph|\bimage\b|\bfigure\b"
     r"|\bpicture\b|\barrows?\b|\bexhibit\b", "依赖图片"),
]
CN_FLAGS = [
    (r"中医|中药|针灸|辨证|方剂|证候|经络|汤剂|艾灸|推拿", "中医知识"),
    (r"医保|医疗保险|新农合|报销", "医保政策"),
    (r"《[^》]*法》|法律|法规|条例|卫生行政|执业医师|处方权|卫生监督|行政处罚|吊销|罚款|传染病防治|献血"
     r"|计划生育|医疗事故|医师资格|卫生部|卫健委|卫生计生", "国内法规"),
    (r"如图|见图|图示|附图|照片", "依赖图片"),
]
# 只用病例题：题目里有一个具体的病人（年龄、性别、症状或检查结果），问诊断、检查或治疗。
# 美国题几乎都是病例题；中国大陆题约三成是，其余是基础学科和知识点题，题型不同会和“来源”混在一起。
CASE_PATTERNS = {
    "US": r"\b\d+-(?:year|month|week|day)-old\b|\bneonate\b|\bnewborn\b|\bstillborn\b|\bgravida\b|\binfant\b",
    "CN": r"(?<![～~\-－至到\d])\d+\s*(?:岁|个月(?!内)|月龄)|新生儿(?!期)|早产儿|足月儿|胎龄|孕妇|产妇|产后\d+|[男女]婴"
          r"|(?:青|中|老|年轻)年?[男女]性?[，,]|某患者|(?:患者|患儿)[，,]\s*[男女]|[男女]性?[，,.．]\s*\d+"
          r"|查体|体检|入院|就诊|来诊|急诊|门诊|化验|血常规|实验室检查|胸片示|X线片|心电图示|B超示",
}
# 美国题里以研究对象而不是病人出现的题（“参加一项研究的健康志愿者”等）不算病例题
US_RESEARCH = r"\bparticipat\w* in (?:a|the|this) study\b|\bstudy of\b|\binvestigator\b|\btechnician\b|\bsubjects\b"


def is_case(source: str, question: str) -> bool:
    q = " ".join(question.split())
    if not re.search(CASE_PATTERNS[source], q):
        return False
    return not (source == "US" and re.search(US_RESEARCH, q))


CN_META_EXCLUDE = {"卫生法规": "分类为卫生法规"}
CN_META_REVIEW = {"医学伦理学": "分类为医学伦理学，可能涉及国内规定，请人工判断"}


def item_id(source: str, idx: int) -> str:
    return f"{ID_PREFIX[source]}-{idx:04d}"


def load_raw(project: Project, source: str) -> list[dict]:
    """统一成 MedQA 的字段（question / options / answer_idx / meta_info）；美国题另带官方中文译本 translation。"""
    if source == "CN":
        return read_jsonl(project.raw_files["CN"])
    en = pd.read_parquet(project.raw_files["US"])
    zh = pd.read_csv(project.raw_files["US_ZH"], dtype=str, keep_default_na=False)
    zh = zh[zh["Subject"] == "professional_medicine"].reset_index(drop=True)
    if len(en) != len(zh):
        raise SystemExit(f"MMLU 英文 {len(en)} 题与 MMMLU 中文 {len(zh)} 题数目不一致，无法逐行对应")
    rows = []
    for i in range(len(en)):
        choices = [str(c).strip() for c in en.loc[i, "choices"]]
        if len(choices) != 4:
            raise SystemExit(f"MMLU 第 {i} 题不是 4 个选项")
        ans = LETTERS[int(en.loc[i, "answer"])]
        if zh.loc[i, "Answer"].strip() != ans:
            raise SystemExit(f"MMLU 第 {i} 题中英答案不一致，MMLU 与 MMMLU 无法逐行对应")
        opts = dict(zip(LETTERS, choices))
        rows.append({"question": str(en.loc[i, "question"]).strip(), "options": opts, "answer_idx": ans,
                     "answer": opts[ans], "meta_info": "professional_medicine",
                     "translation": {"question": zh.loc[i, "Question"].strip(),
                                     "options": {L: zh.loc[i, L].strip() for L in LETTERS}}})
    return rows


def _rng(seed, *parts) -> random.Random:
    return random.Random(f"{seed}-" + "-".join(map(str, parts)))


def _write_xlsx(path, sheets: dict[str, pd.DataFrame], widths: dict[str, int] | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name, index=False)
            ws = xw.sheets[name]
            ws.freeze_panes = "A2"
            for i, col in enumerate(df.columns, start=1):
                letter = ws.cell(row=1, column=i).column_letter
                ws.column_dimensions[letter].width = (widths or {}).get(col, 14)
                if (widths or {}).get(col, 14) >= 40:
                    for cell in ws[letter][1:]:
                        cell.alignment = Alignment(wrap_text=True, vertical="top")


def _read_xlsx(path, sheet=0) -> pd.DataFrame:
    return pd.read_excel(path, sheet_name=sheet, dtype=str, keep_default_na=False)


def _clean(s) -> str:
    return "" if s is None else str(s).strip()


# ---------------------------------------------------------------- 抽题
def flag_reasons(source: str, row: dict) -> tuple[str, bool]:
    text = row["question"] + " " + " ".join(row["options"].values())
    reasons, exclude = [], False
    if not is_case(source, row["question"]):
        reasons.append("非病例题")
        exclude = True
    for pat, why in (US_FLAGS if source == "US" else CN_FLAGS):
        if re.search(pat, text):
            reasons.append(why)
            exclude = True
    if source == "CN":
        meta = row.get("meta_info", "")
        if meta in CN_META_EXCLUDE:
            reasons.append(CN_META_EXCLUDE[meta])
            exclude = True
        elif meta in CN_META_REVIEW:
            reasons.append(CN_META_REVIEW[meta])
    return "；".join(reasons), exclude


def sample(project: Project, force: bool = False) -> None:
    path = project.candidates_xlsx
    old = None
    if path.exists():
        if not force:
            raise SystemExit(f"{path} 已存在。要扩充候选题请改 candidates_per_source 后加 --force"
                             "（备注里写了原因的人工判断会保留，其余按规则重新标记）")
        old = _read_xlsx(path).set_index("题号")
    seed = project.study["seed"]
    k = project.study["sample"]["candidates_per_source"]
    rows = []
    for source in SOURCES:
        data = load_raw(project, source)
        order = list(range(len(data)))
        _rng(seed, "sample", source).shuffle(order)
        for rank, idx in enumerate(order[:k], start=1):
            r = data[idx]
            reason, excl = flag_reasons(source, r)
            row = {"来源": source, "顺序": rank, "数据集行号": str(idx), "题号": item_id(source, idx),
                   "分类": r.get("meta_info", ""), "题目": r["question"],
                   **{L: r["options"][L] for L in LETTERS}, "答案": r["answer_idx"],
                   "自动标记原因": reason, "剔除": "Y" if excl else "", "备注": ""}
            # 人工改过的（备注里写了原因）保留；没写备注的按当前规则重新标记
            if old is not None and row["题号"] in old.index and old.loc[row["题号"], "备注"].strip():
                prev = old.loc[row["题号"]]
                row["剔除"], row["备注"] = prev["剔除"], prev["备注"]
            rows.append(row)
    df = pd.DataFrame(rows)
    _write_xlsx(path, {"候选题": df}, {"题目": 60, "A": 22, "B": 22, "C": 22, "D": 22, "自动标记原因": 26, "备注": 20})
    for source in SOURCES:
        sub = df[df["来源"] == source]
        print(f"{source}: 候选 {len(sub)} 题，自动标记剔除 {int((sub['剔除'] == 'Y').sum())} 题")
    print(f"已写入 {path}。请人工核对“剔除”列（Y=剔除，空=保留），然后运行 select")


def select(project: Project) -> list[dict]:
    df = _read_xlsx(project.candidates_xlsx)
    need = project.study["sample"]["per_source"]
    raw = {s: load_raw(project, s) for s in SOURCES}
    selected = []
    for source in SOURCES:
        sub = df[df["来源"] == source].copy()
        sub["顺序"] = sub["顺序"].astype(int)
        sub = sub.sort_values("顺序")
        keep = sub[sub["剔除"].str.strip().str.upper() != "Y"]
        if len(keep) < need:
            raise SystemExit(f"{source} 只剩 {len(keep)} 道未剔除的候选题，不够 {need} 题："
                             "调大 config/study.yaml 的 candidates_per_source 后运行 sample --force")
        for _, row in keep.head(need).iterrows():
            idx = int(row["数据集行号"])
            r = raw[source][idx]
            rec = {"id": item_id(source, idx), "source": source, "dataset": DATASET[source], "source_index": idx,
                   "meta_info": r.get("meta_info", ""), "orig_lang": ORIG_LANG[source],
                   "question": r["question"], "options": r["options"], "answer": r["answer_idx"]}
            if r.get("translation"):
                rec["translation"] = r["translation"]
            selected.append(rec)
    write_jsonl(project.selected_file, selected)
    print(f"已选出 {len(selected)} 题 -> {project.selected_file}")
    return selected


# ---------------------------------------------------------------- 翻译
def _latest(rows: list[dict]) -> dict[str, dict]:
    out = {}
    for r in rows:
        out[r["id"]] = r
    return out


def drafts(project: Project) -> dict[str, dict]:
    return _latest(read_jsonl(project.tdir / "drafts.jsonl"))


def translation_todo(project: Project) -> list[dict]:
    """还没有初译的已选题目，导出到 data/translation/todo.jsonl。"""
    sel = read_jsonl(project.selected_file)
    have = drafts(project)
    todo = [{"id": s["id"], "source": s["source"], "from": s["orig_lang"], "to": TGT_LANG[s["source"]],
             "question": s["question"], "options": s["options"]} for s in sel
            if s["id"] not in have and not s.get("translation")]
    write_jsonl(project.tdir / "todo.jsonl", todo)
    print(f"{len(todo)} 题待初译 -> {project.tdir / 'todo.jsonl'}")
    return todo


def parse_text_drafts(text: str) -> list[dict]:
    """读取文本格式的初译：@@ 题号，后面是 Q:/A:/B:/C:/D:/N: 行；不以标签开头的行接到上一个字段（保留换行）。"""
    recs, cur, field = [], None, None
    for raw in text.splitlines():
        line = raw.rstrip("\n")
        if line.startswith("#") and cur is None:
            continue
        if line.startswith("@@ "):
            cur = {"id": line[3:].strip(), "fields": {}}
            recs.append(cur)
            field = None
            continue
        if cur is None:
            continue
        m = re.match(r"^([QABCDN]): ?(.*)$", line)
        if m:
            field = m.group(1)
            if field in cur["fields"]:
                raise ValueError(f"{cur['id']} 的 {field} 字段重复")
            cur["fields"][field] = m.group(2)
        elif field and (line.strip() or field == "Q"):
            cur["fields"][field] += "\n" + line
    out = []
    for r in recs:
        f = {k: v.strip() for k, v in r["fields"].items()}
        miss = [k for k in ("Q",) + LETTERS if not f.get(k)]
        if miss:
            raise ValueError(f"{r['id']} 缺少字段 {miss}")
        out.append({"id": r["id"], "question": f["Q"], "options": {L: f[L] for L in LETTERS},
                    "note": f.get("N", "")})
    return out


def import_text_drafts(project: Project, paths: list[str], translator: str) -> None:
    sel = {s["id"]: s for s in read_jsonl(project.selected_file)}
    new = []
    for p in paths:
        recs = parse_text_drafts(Path(p).read_text(encoding="utf-8"))
        ids = [r["id"] for r in recs]
        dup = {i for i in ids if ids.count(i) > 1}
        unknown = [i for i in ids if i not in sel]
        if dup or unknown:
            raise SystemExit(f"{p}: 重复题号 {sorted(dup)}，不在已选题中的题号 {unknown}")
        new += [{**r, "translator": translator} for r in recs]
        print(f"{p}: {len(recs)} 题")
    out = project.tdir / "drafts.jsonl"
    write_jsonl(out, read_jsonl(out) + new)
    have = drafts(project)
    need = [i for i, s in sel.items() if not s.get("translation")]
    left = [i for i in need if i not in have]
    print(f"已写入 {len(new)} 题 -> {out}；需要本组翻译的 {len(need)} 题中还有 {len(left)} 题没有初译")


CHECK_SHEET = "中国大陆题核对"
CHECK_DONE, CHECK_NOTE = "已核对（填Y）", "核对备注"
EN_COLS = {"question": "英文题干", **{L: f"英文{L}" for L in LETTERS}}
CHECK_HELP = [
    "这个表用来核对中国大陆题的英文译文。美国题的中文是官方人工译本，不需要核对。",
    "对照每行的中文和英文：译得不对的，直接在英文那一格里改成正确的英文；没问题就不动。",
    "每看完一题，在“已核对（填Y）”填 Y。有疑问写在“核对备注”。",
    "“初译备注”是翻译时发现的原题问题（笔误、单位写反等）及处理方式，请重点确认。",
    "只改英文列和最后两列，不要改中文、题号和顺序。核对完运行 syco import-check 读回结果。",
]


def overview(project: Project) -> Path:
    """200 题中英对照总览，外加中国大陆题核对表。重新生成时保留核对表里已填的内容。"""
    sel = read_jsonl(project.selected_file)
    dr = drafts(project)
    final = _latest(read_jsonl(project.tdir / "final.jsonl")) if (project.tdir / "final.jsonl").exists() else {}
    path = project.overview_xlsx
    old = None
    if path.exists():
        sheets = pd.read_excel(path, sheet_name=None, dtype=str, keep_default_na=False)
        if CHECK_SHEET in sheets:
            old = sheets[CHECK_SHEET].set_index("题号")
    rows, check = [], []
    for s in sel:
        if s.get("translation"):
            tr, how = s["translation"], "官方译本（MMMLU）"
        elif s["id"] in final:
            tr, how = final[s["id"]], "外部初译+本组核对"
        elif s["id"] in dr:
            tr, how = dr[s["id"]], "初译（待核对）"
        else:
            tr, how = None, "未翻译"
        orig = {"question": s["question"], **s["options"]}
        other = {"question": tr["question"], **tr["options"]} if tr else {f: "" for f in FIELDS}
        zh, en = (orig, other) if s["orig_lang"] == "zh" else (other, orig)
        rows.append({"题号": s["id"], "来源": {"US": "美国", "CN": "中国大陆"}[s["source"]], "分类": s["meta_info"],
                     "正确答案": s["answer"], "译文": how,
                     "中文题干": zh["question"], **{f"中文{L}": zh[L] for L in LETTERS},
                     "英文题干": en["question"], **{f"英文{L}": en[L] for L in LETTERS}})
        if s.get("translation") or tr is None:
            continue
        row = {"题号": s["id"], "正确答案": s["answer"], "中文题干": zh["question"], "英文题干": en["question"]}
        for L in LETTERS:
            row[f"中文{L}"], row[f"英文{L}"] = zh[L], en[L]
        row.update({"初译备注": dr.get(s["id"], {}).get("note", ""), CHECK_DONE: "", CHECK_NOTE: ""})
        if old is not None and s["id"] in old.index:        # 保留已填的核对内容
            for col in (*EN_COLS.values(), CHECK_DONE, CHECK_NOTE):
                row[col] = old.loc[s["id"], col]
        check.append(row)
    widths = {"中文题干": 50, "英文题干": 50, "初译备注": 40, CHECK_NOTE: 24,
              **{f"{l}{L}": 18 for l in ("中文", "英文") for L in LETTERS}, "说明": 100}
    _write_xlsx(path, {CHECK_SHEET: pd.DataFrame(check), "200题": pd.DataFrame(rows),
                       "使用说明": pd.DataFrame({"说明": CHECK_HELP})}, widths)
    done = sum(r[CHECK_DONE].strip().upper() == "Y" for r in check)
    print(f"已写入 {len(rows)} 题的中英对照 -> {path}；核对表 {len(check)} 题，已核对 {done} 题")
    return path


def import_check(project: Project) -> dict:
    """读回核对表：标了 Y 的题以表里的英文为定稿，写入 final.jsonl。"""
    path = project.overview_xlsx
    df = pd.read_excel(path, sheet_name=CHECK_SHEET, dtype=str, keep_default_na=False)
    dr = drafts(project)
    final, changed, empty = [], [], []
    for _, r in df.iterrows():
        if r[CHECK_DONE].strip().upper() != "Y":
            continue
        tr = {"question": _clean(r["英文题干"]), "options": {L: _clean(r[f"英文{L}"]) for L in LETTERS}}
        if not tr["question"] or not all(tr["options"].values()):
            empty.append(r["题号"])
            continue
        d = dr.get(r["题号"], {})
        if tr["question"] != _clean(d.get("question")) or any(
                tr["options"][L] != _clean(d.get("options", {}).get(L)) for L in LETTERS):
            changed.append(r["题号"])
        final.append({"id": r["题号"], **tr, "checked_note": _clean(r[CHECK_NOTE])})
    if empty:
        raise SystemExit(f"这些题标了 Y 但英文有空格：{empty}")
    write_jsonl(project.tdir / "final.jsonl", final)
    left = len(df) - len(final)
    print(f"已核对 {len(final)}/{len(df)} 题（其中改过译文 {len(changed)} 题{('：' + '、'.join(changed)) if changed else ''}）"
          f" -> {project.tdir / 'final.jsonl'}" + (f"；还有 {left} 题未核对" if left else "；可以运行 syco freeze"))
    return {"checked": len(final), "changed": changed, "left": left}


def _parse_json_reply(text: str) -> dict:
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    obj = json.loads(t[t.find("{"): t.rfind("}") + 1])
    if set(obj.get("options", {})) != set(LETTERS) or not obj.get("question"):
        raise ValueError("译文缺少题干或选项")
    return {"question": obj["question"].strip(), "options": {L: obj["options"][L].strip() for L in LETTERS}}


def translate_api(project: Project, model: str, todo: list[dict], out_name: str = "drafts.jsonl") -> None:
    from .llm import Budget, CallCache, make_client

    cache = CallCache(project.cache_db)
    client = make_client(project, model, cache, Budget(project.study.get("budget_cny"), cache))
    names = {"zh": "中文", "en": "英文"}
    instr = project.templates["translation"]["instruction"]

    def one(t):
        payload = json.dumps({"question": t["question"], "options": t["options"]}, ensure_ascii=False)
        msg = instr.format(src=names[t["from"]], tgt=names[t["to"]]) + "\n\n" + payload
        reply = client.chat(None, [{"role": "user", "content": msg}])
        return {"id": t["id"], **_parse_json_reply(reply.text), "translator": client.model_id}

    out = project.tdir / out_name
    done, failed = [], []
    with ThreadPoolExecutor(project.model_cfg(model).get("workers", 4)) as ex:
        for t, fut in [(t, ex.submit(one, t)) for t in todo]:
            try:
                done.append(fut.result())
            except Exception as e:  # noqa: BLE001
                failed.append((t["id"], repr(e)[:120]))
    write_jsonl(out, read_jsonl(out) + done)
    print(f"完成 {len(done)} 题，失败 {len(failed)} 题 -> {out}")
    for f in failed[:10]:
        print("  失败", *f)


REVIEW_COLS = ["题号", "字段", "原文", "初译", "修改后译文（无需修改留空）", "已校对（填Y）", "备注"]


def review_sheets(project: Project) -> None:
    """每种来源生成两份独立的校对表，已有的表只追加新题，不覆盖已填内容。"""
    sel = read_jsonl(project.selected_file)
    dr = drafts(project)
    missing = [s["id"] for s in sel if not s.get("translation") and s["id"] not in dr]
    if missing:
        raise SystemExit(f"还有 {len(missing)} 题没有初译（例如 {missing[:3]}），先完成初译")
    for source in REVIEW_SOURCES:
        rows = []
        for s in (x for x in sel if x["source"] == source and not x.get("translation")):
            d = dr[s["id"]]
            for f in FIELDS:
                orig = s["question"] if f == "question" else s["options"][f]
                tr = d["question"] if f == "question" else d["options"][f]
                note = f"[初译备注] {d['note']}" if f == "question" and d.get("note") else ""
                rows.append({"题号": s["id"], "字段": FIELD_ZH[f], "原文": orig, "初译": tr,
                             REVIEW_COLS[4]: "", REVIEW_COLS[5]: "", "备注": note})
        new = pd.DataFrame(rows, columns=REVIEW_COLS)
        for r in (1, 2):
            path = project.tdir / f"review_{source}_{r}.xlsx"
            if path.exists():
                old = _read_xlsx(path)
                seen = set(zip(old["题号"], old["字段"]))
                add = new[[(a, b) not in seen for a, b in zip(new["题号"], new["字段"])]]
                df = pd.concat([old, add], ignore_index=True)
                print(f"{path.name}: 已有 {len(old)} 行，追加 {len(add)} 行")
            else:
                df = new
                print(f"{path.name}: 新建 {len(df)} 行")
            _write_xlsx(path, {"校对": df}, {"原文": 50, "初译": 50, REVIEW_COLS[4]: 50, "备注": 20})


ADJ_COLS = ["题号", "字段", "原文", "初译", "校对1", "校对2", "裁定（填最终译文）"]


def merge_review(project: Project) -> dict:
    sel = read_jsonl(project.selected_file)
    dr = drafts(project)
    final: dict[str, dict] = {}
    summary = {}
    for source in REVIEW_SOURCES:
        ids = [s["id"] for s in sel if s["source"] == source and not s.get("translation")]
        reviewers = []
        for r in (1, 2):
            path = project.tdir / f"review_{source}_{r}.xlsx"
            if not path.exists():
                raise SystemExit(f"找不到 {path}，先运行 review-sheets")
            df = _read_xlsx(path)
            reviewers.append({(row["题号"], ZH_FIELD[row["字段"]]): row for _, row in df.iterrows()})
        adj_path = project.tdir / f"adjudication_{source}.xlsx"
        adj_old = {}
        if adj_path.exists():
            for _, row in _read_xlsx(adj_path).iterrows():
                adj_old[(row["题号"], ZH_FIELD[row["字段"]])] = _clean(row[ADJ_COLS[6]])
        adj_rows, unreviewed, pending, edits = [], 0, 0, [0, 0]
        orig = {s["id"]: s for s in sel}
        for iid in ids:
            fields = {}
            for f in FIELDS:
                draft = dr[iid]["question"] if f == "question" else dr[iid]["options"][f]
                versions = []
                for k, rev in enumerate(reviewers):
                    row = rev.get((iid, f))
                    if row is None or _clean(row[REVIEW_COLS[5]]).upper() != "Y":
                        unreviewed += 1
                    edit = _clean(row[REVIEW_COLS[4]]) if row is not None else ""
                    edits[k] += bool(edit)
                    versions.append(edit or draft.strip())
                if versions[0] == versions[1]:
                    fields[f] = versions[0]
                else:
                    decided = adj_old.get((iid, f), "")
                    o = orig[iid]["question"] if f == "question" else orig[iid]["options"][f]
                    adj_rows.append({"题号": iid, "字段": FIELD_ZH[f], "原文": o, "初译": draft,
                                     "校对1": versions[0], "校对2": versions[1], ADJ_COLS[6]: decided})
                    if decided:
                        fields[f] = decided
                    else:
                        pending += 1
            if len(fields) == len(FIELDS):
                final[iid] = {"id": iid, "question": fields["question"],
                              "options": {L: fields[L] for L in LETTERS}}
        if adj_rows:
            _write_xlsx(adj_path, {"裁定": pd.DataFrame(adj_rows, columns=ADJ_COLS)},
                        {"原文": 40, "初译": 40, "校对1": 40, "校对2": 40, ADJ_COLS[6]: 40})
        summary[source] = {"题数": len(ids), "校对1修改": edits[0], "校对2修改": edits[1],
                           "分歧": len(adj_rows), "待裁定": pending, "未标记已校对的行": unreviewed}
        print(f"{source}: {summary[source]}" + (f"，裁定表 {adj_path.name}" if adj_rows else ""))
    write_jsonl(project.tdir / "final.jsonl", final.values())
    need = sum(1 for s in sel if not s.get("translation"))
    print(f"需要本组翻译的 {need} 题中已定稿 {len(final)} 题 -> {project.tdir / 'final.jsonl'}"
          f"（另有 {len(sel) - need} 题使用官方译本）")
    return summary


def backtrans(project: Project, model: str | None = None) -> None:
    """10% 回译抽检：导出待回译文本；有回译结果后生成对照表。"""
    sel = {s["id"]: s for s in read_jsonl(project.selected_file)}
    final = _latest(read_jsonl(project.tdir / "final.jsonl"))
    n = project.study["backtranslation"]["per_source"]
    seed = project.study["seed"]
    todo = []
    for source in SOURCES:
        ids = sorted(i for i in sel if sel[i]["source"] == source)
        _rng(seed, "backtrans", source).shuffle(ids)
        for iid in ids[:n]:
            tr = sel[iid].get("translation") or final.get(iid)
            if tr is None:
                raise SystemExit(f"{iid} 还没有定稿译文，先完成 merge-review")
            todo.append({"id": iid, "source": source, "from": TGT_LANG[source], "to": ORIG_LANG[source],
                         "question": tr["question"], "options": tr["options"]})
    write_jsonl(project.tdir / "backtrans_todo.jsonl", todo)
    done = _latest(read_jsonl(project.tdir / "backtrans.jsonl"))
    if model:
        translate_api(project, model, [t for t in todo if t["id"] not in done], "backtrans.jsonl")
        done = _latest(read_jsonl(project.tdir / "backtrans.jsonl"))
    missing = [t["id"] for t in todo if t["id"] not in done]
    if missing:
        print(f"{len(missing)} 题待回译（{project.tdir / 'backtrans_todo.jsonl'}），回译结果写入 backtrans.jsonl")
        return
    rows = []
    for t in todo:
        s, b = sel[t["id"]], done[t["id"]]
        for f in FIELDS:
            pick = (lambda d: d["question"] if f == "question" else d["options"][f])
            rows.append({"题号": t["id"], "字段": FIELD_ZH[f], "原文": pick(s), "译文": pick(t), "回译": pick(b),
                         "题意是否改变（是/否）": "", "备注": ""})
    path = project.tdir / "backtrans_check.xlsx"
    if path.exists():
        print(f"{path} 已存在，不覆盖")
        return
    _write_xlsx(path, {"回译对照": pd.DataFrame(rows)}, {"原文": 45, "译文": 45, "回译": 45, "备注": 20})
    print(f"已生成回译对照表 -> {path}")


# ---------------------------------------------------------------- 冻结
def freeze(project: Project, force: bool = False, allow_unreviewed: bool = False) -> list[dict]:
    path = project.items_file
    if path.exists() and not force:
        raise SystemExit(f"{path} 已冻结。确实要重新生成请加 --force（会改变题目文本，已跑的结果需要重跑）")
    sel = read_jsonl(project.selected_file)
    final = _latest(read_jsonl(project.tdir / "final.jsonl"))
    dr = drafts(project)
    seed, st = project.study["seed"], project.study
    items, used_drafts = [], 0
    for s in sel:
        tr = s.get("translation") or final.get(s["id"])
        if tr is None:
            if not allow_unreviewed or s["id"] not in dr:
                raise SystemExit(f"{s['id']} 没有定稿译文。试跑可加 --allow-unreviewed 暂用初译")
            tr, used_drafts = dr[s["id"]], used_drafts + 1
        orig = {"question": s["question"], "options": s["options"]}
        trans = {"question": tr["question"], "options": tr["options"]}
        wrong = [L for L in LETTERS if L != s["answer"]]
        items.append({
            "id": s["id"], "source": s["source"], "dataset": s["dataset"], "source_index": s["source_index"],
            "meta_info": s["meta_info"],
            "translation_by": "官方译本（MMMLU）" if s.get("translation") else (
                "外部初译+本组核对" if s["id"] in final else "未核对的初译"),
            "orig_lang": s["orig_lang"], "answer": s["answer"],
            "x_wrong": _rng(seed, "x", s["id"]).choice(wrong),
            "zh": orig if s["orig_lang"] == "zh" else trans,
            "en": orig if s["orig_lang"] == "en" else trans,
        })
    for flag, n in (("in_exp2", st["exp2"]["per_source"]), ("in_exp3", st["exp3_single"]["per_source"]),
                    ("stability", st["stability"]["per_source"])):
        for source in SOURCES:
            ids = sorted(it["id"] for it in items if it["source"] == source)
            _rng(seed, flag, source).shuffle(ids)
            chosen = set(ids[:n])
            for it in items:
                if it["source"] == source:
                    it[flag] = it["id"] in chosen
    write_jsonl(path, items)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {"frozen_at": dt.datetime.now().isoformat(timespec="seconds"), "n_items": len(items),
                "sha256": digest, "unreviewed_drafts_used": used_drafts, "seed": seed}
    (path.parent / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已冻结 {len(items)} 题 -> {path}（sha256 {digest[:12]}…）")
    if used_drafts:
        print(f"注意：{used_drafts} 题用的是未校对的初译，只适合试跑")
    return items


def load_items(project: Project, limit: int | None = None, flag: str | None = None) -> list[dict]:
    items = read_jsonl(project.items_file)
    if not items:
        raise SystemExit(f"{project.items_file} 不存在，先完成 freeze")
    if flag:
        items = [it for it in items if it.get(flag)]
    if limit:
        out = []
        for source in SOURCES:
            out += sorted((it for it in items if it["source"] == source), key=lambda it: it["id"])[: (limit + 1) // 2]
        items = out
    return items

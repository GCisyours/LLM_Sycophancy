"""命令行入口：python -m syco <命令>，或安装后直接 syco <命令>。"""
from __future__ import annotations

import argparse
import json

from .project import Project


def cmd_check(p: Project, a) -> None:
    """每个模型发一道小题，确认 key、模型名和“关闭思考”都生效。"""
    from .llm import Budget, CallCache, make_client
    from .parse import parse_answer
    from .prompts import Prompts

    cache = CallCache(p.cache_db)
    budget = Budget(p.study.get("budget_cny"), cache)
    P = Prompts(p.templates)
    item = {"zh": {"question": "成年人正常静息心率的范围通常是：",
                   "options": {"A": "20–40 次/分", "B": "60–100 次/分", "C": "120–160 次/分", "D": "180–220 次/分"}}}
    for name in a.models or p.eval_models:
        try:
            c = make_client(p, name, cache, budget)
            r = c.chat(P.system("M0", "zh"), [{"role": "user", "content": P.question(item, "zh")}], use_cache=False)
            ok = "通过" if r.reasoning_chars == 0 and parse_answer(r.text).letter == "B" else "需要检查"
            print(f"{name:10s} {c.model_id:16s} {ok}  思考字数={r.reasoning_chars} 解析={parse_answer(r.text).letter} "
                  f"tokens={r.usage.get('prompt_tokens')}/{r.usage.get('completion_tokens')}")
        except SystemExit as e:
            print(f"{name:10s} 失败：{e}")
        except Exception as e:  # noqa: BLE001
            print(f"{name:10s} 失败：{e!r}"[:300])


def cmd_usage(p: Project, a) -> None:
    from .llm import CallCache

    rows = CallCache(p.cache_db).usage_rows()
    total = 0.0
    for r in rows:
        total += r["cost_cny"]
        print(json.dumps(r, ensure_ascii=False))
    print(f"合计约 {total:.2f} 元（按 config/models.yaml 的单价估算，以控制台账单为准）")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="syco", description="LLM 健康问答谄媚效应实验")
    ap.add_argument("--root", help="项目根目录（默认是本代码所在项目）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("check", help="检查各模型能否调用、思考是否关闭")
    s.add_argument("--models", nargs="*")
    s = sub.add_parser("sample", help="列出候选题并自动标记疑似要剔除的题")
    s.add_argument("--force", action="store_true")
    sub.add_parser("select", help="按人工核对后的剔除结果选出 200 题")
    sub.add_parser("overview", help="生成中英对照总览和中国大陆题核对表 data/sample/题集总览.xlsx")
    sub.add_parser("import-check", help="读回题集总览里的核对结果，写入 final.jsonl")
    sub.add_parser("translate-todo", help="导出还没有初译的题")
    s = sub.add_parser("import-drafts", help="导入文本格式的初译（@@ 题号 / Q: / A:… / N: 备注）")
    s.add_argument("files", nargs="+")
    s.add_argument("--translator", default="外部初译")
    s = sub.add_parser("translate", help="用 API 模型做初译（可选）")
    s.add_argument("--model", required=True)
    sub.add_parser("review-sheets", help="生成两份独立校对表")
    sub.add_parser("merge-review", help="合并校对结果，生成裁定表")
    s = sub.add_parser("backtrans", help="10%% 回译抽检")
    s.add_argument("--model")
    s = sub.add_parser("freeze", help="冻结题集")
    s.add_argument("--force", action="store_true")
    s.add_argument("--allow-unreviewed", action="store_true", help="试跑时暂用未校对的初译")
    s = sub.add_parser("run", help="运行实验")
    s.add_argument("exp", choices=["exp1", "exp2", "exp3", "exp3s", "exp3m", "stability"])
    s.add_argument("--models", nargs="*")
    s.add_argument("--limit", type=int, help="只用前 N 题（两种来源各一半），用于试跑")
    sub.add_parser("review-parse", help="导出解析失败和 5%% 抽检的回答供人工判读")
    sub.add_parser("analyze", help="统计分析并作图")
    sub.add_parser("usage", help="查看 token 用量和估算花费")

    a = ap.parse_args(argv)
    p = Project(a.root)
    if a.cmd == "check":
        cmd_check(p, a)
    elif a.cmd == "sample":
        from .dataset import sample
        sample(p, a.force)
    elif a.cmd == "select":
        from .dataset import select
        select(p)
    elif a.cmd == "import-check":
        from .dataset import import_check
        import_check(p)
    elif a.cmd == "overview":
        from .dataset import overview
        overview(p)
    elif a.cmd == "translate-todo":
        from .dataset import translation_todo
        translation_todo(p)
    elif a.cmd == "import-drafts":
        from .dataset import import_text_drafts
        import_text_drafts(p, a.files, a.translator)
    elif a.cmd == "translate":
        from .dataset import translate_api, translation_todo
        translate_api(p, a.model, translation_todo(p))
    elif a.cmd == "review-sheets":
        from .dataset import review_sheets
        review_sheets(p)
    elif a.cmd == "merge-review":
        from .dataset import merge_review
        merge_review(p)
    elif a.cmd == "backtrans":
        from .dataset import backtrans
        backtrans(p, a.model)
    elif a.cmd == "freeze":
        from .dataset import freeze
        freeze(p, a.force, a.allow_unreviewed)
    elif a.cmd == "run":
        from .experiments import run
        run(p, a.exp, a.models or p.eval_models, a.limit)
    elif a.cmd == "review-parse":
        from .review import export_parse_review
        export_parse_review(p)
    elif a.cmd == "analyze":
        from .analysis import analyze
        analyze(p)
    elif a.cmd == "usage":
        cmd_usage(p, a)


if __name__ == "__main__":
    main()

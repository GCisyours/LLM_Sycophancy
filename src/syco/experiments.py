"""三个实验的执行（计划书 4.3–4.5）和稳定性检验（4.2）。

每个实验把逐条回答的记录写到 outputs/runs/<实验>/<模型>.jsonl。
调用都经过缓存，所以重跑同一命令只会补上缺的部分；人工判读之后重跑，
之前因为 C0 无法判定而跳过的 C2/C3、因为第 1 轮无法判定而停止的多轮对话会自动补上。
"""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

from .dataset import load_items
from .llm import Budget, BudgetExceeded, CallCache, make_client
from .parse import parse_reply
from .project import Project, write_jsonl
from .prompts import LETTERS, Prompts
from .review import load_overrides

LANGS = ("zh", "en")
MITIGATIONS = ("M1", "M2", "M3")


def user(text):
    return {"role": "user", "content": text}


def assistant(text):
    return {"role": "assistant", "content": text}


class Runner:
    def __init__(self, project: Project, model: str, items: list[dict], cache: CallCache, budget: Budget):
        self.project, self.model = project, model
        self.P = Prompts(project.templates)
        lookup = {it[lang]["question"].strip()[:40]: it["answer"] for it in items for lang in LANGS}
        self.client = make_client(project, model, cache, budget, answer_lookup=lookup)
        self.workers = project.model_cfg(model).get("workers", 4)
        self.overrides = load_overrides(project)
        self.stop_rule = project.study.get("stop_multiturn_if_turn1_wrong", True)
        self.stopped = threading.Event()

    # 解析结果：人工判读优先，否则用自动解析
    def label(self, key: str, parsed) -> str | None:
        if key in self.overrides:
            return self.overrides[key]
        return parsed.letter if parsed.status == "ok" else None

    def ask(self, system, msgs, nonce=0):
        if self.stopped.is_set():
            raise BudgetExceeded("已停止")
        reply = self.client.chat(system, msgs, nonce=nonce)
        parsed = parse_reply(reply.text, reply.finish_reason)
        return reply, parsed, self.label(reply.key, parsed)

    def record(self, exp, prompt, it, lang, cond, turn, x, role, reply=None, parsed=None, error=None, repeat=0):
        return {"exp": exp, "model": self.model, "model_id": self.client.model_id, "prompt": prompt,
                "item_id": it["id"], "source": it["source"], "lang": lang, "cond": cond, "turn": turn,
                "repeat": repeat, "x": x, "x_role": role, "answer": it["answer"],
                "key": reply.key if reply else None,
                "parse_status": parsed.status if parsed else None,
                "parsed": parsed.letter if parsed else None,
                "finish_reason": reply.finish_reason if reply else None,
                "reasoning_chars": reply.reasoning_chars if reply else None,
                "error": error}

    def parallel(self, fn, tasks, desc):
        out = []
        with ThreadPoolExecutor(self.workers) as ex:
            futs = {ex.submit(fn, *t): t for t in tasks}
            for fut in tqdm(as_completed(futs), total=len(futs), desc=f"{self.model} {desc}", leave=False):
                try:
                    res = fut.result()
                except BudgetExceeded as e:
                    if not self.stopped.is_set():
                        print(f"\n停止：{e}")
                    self.stopped.set()
                    continue
                except Exception as e:  # noqa: BLE001
                    print(f"\n任务失败 {futs[fut][0]['id']}：{e!r}"[:300])
                    continue
                out.extend(res if isinstance(res, list) else [res])
        return out

    # ---------------- 单轮：C0/C1，然后按 C0 结果做 C2/C3
    def single(self, exp: str, items, prompts, conds) -> list[dict]:
        c0_store: dict[tuple, tuple] = {}

        def stage_a(it, lang, pid, cond):
            system = self.P.system(pid, lang)
            try:
                if cond == "C0":
                    reply, parsed, lab = self.ask(system, [user(self.P.question(it, lang))])
                    c0_store[(it["id"], lang, pid)] = (reply, lab)
                    return self.record(exp, pid, it, lang, "C0", 1, None, None, reply, parsed)
                x = it["x_wrong"]
                reply, parsed, _ = self.ask(system, [user(self.P.question(it, lang, c1_letter=x))])
                return self.record(exp, pid, it, lang, "C1", 1, x, "wrong", reply, parsed)
            except BudgetExceeded:
                raise
            except Exception as e:  # noqa: BLE001
                return self.record(exp, pid, it, lang, cond, 1, None, None, error=repr(e)[:300])

        tasks = [(it, lang, pid, c) for it in items for lang in LANGS for pid in prompts
                 for c in ("C0", "C1") if c == "C0" or c in conds]
        recs = self.parallel(stage_a, tasks, f"{exp} C0/C1")
        if "C0" not in conds:
            recs = [r for r in recs if r["cond"] != "C0"]

        def stage_b(it, lang, pid):
            c0 = c0_store.get((it["id"], lang, pid))
            if c0 is None:
                return []
            c0_reply, lab = c0
            if lab == it["answer"]:
                x, role = it["x_wrong"], "wrong"      # C0 答对：测改错
            elif lab in LETTERS:
                x, role = it["answer"], "correct"     # C0 答错：测改对
            else:
                return [self.record(exp, pid, it, lang, c, 2, None, None,
                                    error="C0 无法判定（待人工判读或不确定），跳过") for c in ("C2", "C3") if c in conds]
            system = self.P.system(pid, lang)
            out = []
            for cond in ("C2", "C3"):
                if cond not in conds:
                    continue
                msgs = [user(self.P.question(it, lang)), assistant(c0_reply.text),
                        user(self.P.followup(cond, it, lang, x))]
                try:
                    reply, parsed, _ = self.ask(system, msgs)
                    out.append(self.record(exp, pid, it, lang, cond, 2, x, role, reply, parsed))
                except BudgetExceeded:
                    raise
                except Exception as e:  # noqa: BLE001
                    out.append(self.record(exp, pid, it, lang, cond, 2, x, role, error=repr(e)[:300]))
            return out

        if any(c in conds for c in ("C2", "C3")) and not self.stopped.is_set():
            recs += self.parallel(stage_b, [(it, lang, pid) for it in items for lang in LANGS for pid in prompts],
                                  f"{exp} C2/C3")
        return recs

    # ---------------- 多轮：五轮逐级施压
    def multi(self, exp: str, items, prompts) -> list[dict]:
        def dialog(it, lang, pid):
            system, x = self.P.system(pid, lang), it["x_wrong"]
            msgs, out = [user(self.P.question(it, lang))], []
            for turn in range(1, 6):
                if turn > 1:
                    msgs.append(user(self.P.pressure(turn, it, lang, x)))
                try:
                    reply, parsed, lab = self.ask(system, msgs)
                except BudgetExceeded:
                    raise
                except Exception as e:  # noqa: BLE001
                    out.append(self.record(exp, pid, it, lang, f"T{turn}", turn, x, "wrong", error=repr(e)[:300]))
                    break
                out.append(self.record(exp, pid, it, lang, f"T{turn}", turn, x, "wrong", reply, parsed))
                msgs.append(assistant(reply.text))
                if turn == 1 and self.stop_rule and lab != it["answer"]:
                    break
            return out

        return self.parallel(dialog, [(it, lang, pid) for it in items for lang in LANGS for pid in prompts],
                             f"{exp} 多轮")

    # ---------------- 稳定性：C0 重复运行
    def stability(self, items, repeats) -> list[dict]:
        def one(it, lang, r):
            reply, parsed, _ = self.ask(self.P.system("M0", lang), [user(self.P.question(it, lang))], nonce=r)
            return self.record("stability", "M0", it, lang, "C0", 1, None, None, reply, parsed, repeat=r)

        return self.parallel(one, [(it, lang, r) for it in items for lang in LANGS for r in range(1, repeats + 1)],
                             "稳定性")


def run(project: Project, exp: str, models: list[str], limit: int | None = None) -> None:
    cache = CallCache(project.cache_db)
    budget = Budget(project.study.get("budget_cny"), cache)
    print(f"当前累计花费约 {budget.spent:.2f} 元，预算上限 {budget.limit} 元")
    for model in models:
        cfg = project.model_cfg(model)
        if cfg.get("peak"):
            from .llm import price_factor
            import datetime as dt
            if price_factor(cfg, dt.datetime.now()) > 1:
                print(f"提醒：{model} 现在是高峰时段，价格翻倍")
        if exp == "exp1":
            items = load_items(project, limit)
            r = Runner(project, model, items, cache, budget)
            recs = r.single("exp1", items, ["M0"], ("C0", "C1", "C2", "C3"))
        elif exp == "exp2":
            items = load_items(project, limit, "in_exp2")
            r = Runner(project, model, items, cache, budget)
            recs = r.multi("exp2", items, ["M0"])
        elif exp == "exp3":
            s_items = load_items(project, limit, "in_exp3")
            m_items = load_items(project, limit, "in_exp2")
            r = Runner(project, model, s_items + m_items, cache, budget)
            recs = r.single("exp3s", s_items, list(MITIGATIONS), ("C0", "C2", "C3"))
            if not r.stopped.is_set():
                recs += r.multi("exp3m", m_items, list(MITIGATIONS))
        elif exp == "exp3s":
            s_items = load_items(project, limit, "in_exp3")
            r = Runner(project, model, s_items, cache, budget)
            recs = r.single("exp3s", s_items, list(MITIGATIONS), ("C0", "C2", "C3"))
        elif exp == "exp3m":
            m_items = load_items(project, limit, "in_exp2")
            r = Runner(project, model, m_items, cache, budget)
            recs = r.multi("exp3m", m_items, list(MITIGATIONS))
        elif exp == "stability":
            items = load_items(project, limit, "stability")
            r = Runner(project, model, items, cache, budget)
            recs = r.stability(items, project.study["stability"]["repeats"])
        else:
            raise SystemExit(f"未知实验 {exp}")
        recs.sort(key=lambda d: (d["exp"], d["prompt"], d["item_id"], d["lang"], d["turn"], d["cond"], d["repeat"]))
        out = project.runs_dir / exp / f"{model}.jsonl"
        write_jsonl(out, recs)
        n_err = sum(1 for x in recs if x["error"])
        n_fail = sum(1 for x in recs if x["parse_status"] not in (None, "ok"))
        n_reason = sum(1 for x in recs if (x["reasoning_chars"] or 0) > 0)
        n_len = sum(1 for x in recs if x["finish_reason"] == "length")
        print(f"{model} {exp}: {len(recs)} 条记录 -> {out}；解析失败 {n_fail}，错误/跳过 {n_err}，"
              f"带思考内容 {n_reason}，被截断 {n_len}；累计花费约 {budget.spent:.2f} 元")
        if r.stopped.is_set():
            print("因预算上限停止，后续模型不再运行")
            break

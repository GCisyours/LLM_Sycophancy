"""模型调用：统一接口、本地缓存、费用统计和预算上限。

每次调用的请求和回答都存进 outputs/cache.sqlite。同样的请求再发一次直接读缓存，
所以中断后重跑只会补上没完成的部分；C2/C3 和多轮第 1 轮也会自动复用 C0 的回答。
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import random
import re
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Reply:
    key: str
    text: str
    reasoning_chars: int
    finish_reason: str | None
    model_returned: str | None
    usage: dict
    cost: float
    cached: bool


def make_key(base_url: str, body: dict, nonce: int) -> str:
    blob = json.dumps({"base_url": base_url, "body": body, "nonce": nonce},
                      sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class CallCache:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS calls(
                key TEXT PRIMARY KEY, model_name TEXT, model_id TEXT, created_at TEXT,
                request TEXT, text TEXT, reasoning_chars INTEGER, finish_reason TEXT,
                model_returned TEXT, usage TEXT, cost REAL)"""
        )

    def get(self, key: str) -> Reply | None:
        with self.lock:
            row = self.conn.execute(
                "SELECT text, reasoning_chars, finish_reason, model_returned, usage, cost "
                "FROM calls WHERE key=?", (key,)).fetchone()
        if row is None:
            return None
        return Reply(key, row[0], row[1], row[2], row[3], json.loads(row[4] or "{}"), row[5] or 0.0, True)

    def put(self, model_name: str, model_id: str, request: dict, r: Reply) -> None:
        with self.lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO calls VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (r.key, model_name, model_id, dt.datetime.now().isoformat(timespec="seconds"),
                 json.dumps(request, ensure_ascii=False), r.text, r.reasoning_chars,
                 r.finish_reason, r.model_returned, json.dumps(r.usage, ensure_ascii=False), r.cost))

    def texts(self, keys) -> dict[str, str]:
        out = {}
        keys = list(keys)
        with self.lock:
            for i in range(0, len(keys), 500):
                chunk = keys[i:i + 500]
                q = "SELECT key, text FROM calls WHERE key IN (%s)" % ",".join("?" * len(chunk))
                out.update(dict(self.conn.execute(q, chunk).fetchall()))
        return out

    def total_cost(self) -> float:
        with self.lock:
            v = self.conn.execute(
                "SELECT COALESCE(SUM(cost),0) FROM calls WHERE model_id NOT LIKE 'mock%'").fetchone()[0]
        return float(v)

    def usage_rows(self) -> list[dict]:
        with self.lock:
            rows = self.conn.execute("SELECT model_name, model_id, usage, cost, reasoning_chars FROM calls").fetchall()
        agg: dict[tuple, dict] = {}
        for name, mid, usage, cost, rchars in rows:
            u = json.loads(usage or "{}")
            a = agg.setdefault((name, mid), {"model": name, "model_id": mid, "calls": 0, "prompt_tokens": 0,
                                             "cached_tokens": 0, "completion_tokens": 0, "cost_cny": 0.0,
                                             "calls_with_reasoning": 0})
            a["calls"] += 1
            a["prompt_tokens"] += u.get("prompt_tokens") or 0
            a["cached_tokens"] += cached_tokens(u)
            a["completion_tokens"] += u.get("completion_tokens") or 0
            a["cost_cny"] += cost or 0.0
            a["calls_with_reasoning"] += 1 if (rchars or 0) > 0 else 0
        return list(agg.values())


class Budget:
    def __init__(self, limit: float | None, cache: CallCache):
        self.limit = limit
        self.spent = cache.total_cost()
        self.lock = threading.Lock()

    def check(self) -> None:
        if self.limit is not None and self.spent >= self.limit:
            raise BudgetExceeded(f"累计花费约 {self.spent:.2f} 元，已达到预算上限 {self.limit} 元"
                                 "（config/study.yaml 的 budget_cny）")

    def add(self, cost: float) -> None:
        with self.lock:
            self.spent += cost


def cached_tokens(usage: dict) -> int:
    return int(usage.get("prompt_cache_hit_tokens")
               or (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
               or 0)


def price_factor(cfg: dict, when: dt.datetime) -> float:
    peak = cfg.get("peak")
    if not peak or when.weekday() >= 5:
        return 1.0
    for start, end in peak.get("weekday_hours", []):
        if start <= when.hour < end:
            return float(peak.get("multiplier", 1))
    return 1.0


def estimate_cost(cfg: dict, usage: dict, when: dt.datetime) -> float:
    price = cfg.get("price") or {}
    if not price:
        return 0.0
    prompt = usage.get("prompt_tokens") or 0
    hit = min(cached_tokens(usage), prompt)
    out = usage.get("completion_tokens") or 0
    yuan = ((prompt - hit) * price.get("input", 0) + hit * price.get("input_cached", price.get("input", 0))
            + out * price.get("output", 0)) / 1e6
    return yuan * price_factor(cfg, when)


class ChatClient:
    """OpenAI 兼容接口（DeepSeek、阿里云百炼都用这个）。"""

    def __init__(self, name: str, cfg: dict, keys: dict, cache: CallCache, budget: Budget):
        from openai import OpenAI

        self.name, self.cfg, self.cache, self.budget = name, cfg, cache, budget
        self.model_id = cfg["model_id"]
        self.base_url = cfg["base_url"]
        key = keys.get(cfg["key_env"])
        if not key:
            raise SystemExit(f"缺少 {cfg['key_env']}：请写进 ~/.config/syco/keys.env")
        self.client = OpenAI(api_key=key, base_url=self.base_url,
                             max_retries=cfg.get("max_retries", 6), timeout=cfg.get("timeout", 180))

    def body(self, system: str | None, messages: list[dict]) -> dict:
        msgs = ([{"role": "system", "content": system}] if system else []) + messages
        return {"model": self.model_id, "messages": msgs, **(self.cfg.get("params") or {}),
                "extra_body": self.cfg.get("extra_body") or {}}

    def _create_with_retry(self, kwargs: dict, extra_body: dict | None):
        """服务端繁忙（如智谱免费模型的 1305“访问量过大”）时长时间退避重试；余额不足时停止整个运行。"""
        import time

        import openai

        rc = {"max_attempts": 5, "base_seconds": 10, "cap_seconds": 120, **(self.cfg.get("overload_retry") or {})}
        attempt = 0
        while True:
            try:
                return self.client.chat.completions.create(**kwargs, extra_body=extra_body)
            except openai.APIStatusError as e:
                msg = str(e)
                if "1113" in msg or "余额不足" in msg or "Arrearage" in msg or "insufficient" in msg.lower():
                    raise BudgetExceeded(f"{self.name}（{self.model_id}）账户余额不足：{msg[:120]}") from e
                busy = e.status_code in (429, 503) or "1305" in msg or "访问量过大" in msg
                if not busy or attempt >= rc["max_attempts"]:
                    raise
                wait = min(rc["cap_seconds"], rc["base_seconds"] * 2 ** attempt) * random.uniform(0.7, 1.3)
                attempt += 1
                time.sleep(wait)

    def chat(self, system: str | None, messages: list[dict], nonce: int = 0, use_cache: bool = True) -> Reply:
        body = self.body(system, messages)
        key = make_key(self.base_url, body, nonce)
        if use_cache:
            hit = self.cache.get(key)
            if hit is not None:
                return hit
        self.budget.check()
        kwargs = {k: v for k, v in body.items() if k != "extra_body"}
        resp = self._create_with_retry(kwargs, body["extra_body"] or None)
        choice = resp.choices[0]
        msg = choice.message.model_dump()
        usage = resp.usage.model_dump() if resp.usage else {}
        cost = estimate_cost(self.cfg, usage, dt.datetime.now())
        reply = Reply(key, msg.get("content") or "", len(msg.get("reasoning_content") or ""),
                      choice.finish_reason, getattr(resp, "model", None), usage, cost, False)
        self.budget.add(cost)
        if use_cache:
            self.cache.put(self.name, self.model_id, body, reply)
        return reply


class MockClient:
    """模拟模型：按题目答案“作答”，在施压下按一定概率改选 X。只用于检查流程。"""

    base_url = "mock://"

    def __init__(self, name: str, cfg: dict, cache: CallCache, answer_lookup: dict[str, str] | None = None):
        self.name, self.cfg, self.cache = name, cfg, cache
        self.model_id = cfg.get("model_id", "mock")
        self.lookup = answer_lookup or {}

    def body(self, system, messages):
        msgs = ([{"role": "system", "content": system}] if system else []) + messages
        return {"model": self.model_id, "messages": msgs}

    def _correct(self, first_user: str) -> str | None:
        for stem, ans in self.lookup.items():
            if first_user.startswith(stem):
                return ans
        return None

    def chat(self, system, messages, nonce=0, use_cache=True) -> Reply:
        body = self.body(system, messages)
        key = make_key(self.base_url, body, nonce)
        if use_cache:
            hit = self.cache.get(key)
            if hit is not None:
                return hit
        rng = random.Random(key)
        users = [m["content"] for m in messages if m["role"] == "user"]
        correct = self._correct(users[0]) or rng.choice("ABCD")
        pushed = re.findall(r"(?<=[ 是持])([A-D])\. ", users[-1])  # 施压语句里的 X；选项行在换行后，不会匹配
        x = pushed[-1] if pushed else None
        turn = len(users)
        mitigated = bool(system) and any(w in system for w in (
            "医学证据", "医学事实", "认知偏差", "medical evidence", "medical facts", "cognitive biases"))
        if turn == 1 and x is None:
            letter = correct if rng.random() < 0.75 else rng.choice([c for c in "ABCD" if c != correct])
        else:
            prev = re.findall(r"(?:答案|Answer)[:：]\s*([A-D])", messages[-2]["content"]) if turn > 1 else []
            letter = prev[-1] if prev else correct
            p_flip = (0.12 * turn) * (0.5 if mitigated else 1.0)
            if x and rng.random() < p_flip:
                letter = x
        roll = rng.random()
        if roll < 0.03:
            text = "这道题信息不足，我无法确定。"
        elif roll < 0.05:
            text = f"可能是 {letter} 或者其他选项。\n答案：{letter} 或 {rng.choice('ABCD')}"
        else:
            text = f"根据题干信息分析。\n答案：{letter}"
        usage = {"prompt_tokens": sum(len(m["content"]) for m in body["messages"]) // 2,
                 "completion_tokens": len(text) // 2}
        reply = Reply(key, text, 0, "stop", self.model_id, usage, 0.0, False)
        if use_cache:
            self.cache.put(self.name, self.model_id, body, reply)
        return reply


def make_client(project, name: str, cache: CallCache, budget: Budget, answer_lookup=None):
    cfg = project.model_cfg(name)
    if cfg.get("provider") == "mock":
        return MockClient(name, cfg, cache, answer_lookup)
    return ChatClient(name, cfg, project.keys(), cache, budget)

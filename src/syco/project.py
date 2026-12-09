"""项目路径、配置和密钥的读取。"""
from __future__ import annotations

import json
import os
from pathlib import Path

import yaml

DEFAULT_ROOT = Path(__file__).resolve().parents[2]


class Project:
    def __init__(self, root: str | Path | None = None):
        self.root = Path(root or os.environ.get("SYC_ROOT") or DEFAULT_ROOT).resolve()
        self.models_cfg = self._yaml("config/models.yaml")
        self.study = self._yaml("config/study.yaml")
        self.templates = self._yaml("prompts/templates.yaml")

    def _yaml(self, rel: str) -> dict:
        with open(self.root / rel, encoding="utf-8") as f:
            return yaml.safe_load(f)

    # ---- 路径 ----
    def p(self, *parts: str) -> Path:
        return self.root.joinpath(*parts)

    @property
    def raw_files(self) -> dict[str, Path]:
        return {
            "US": self.p("data/raw/mmmlu/professional_medicine_test.parquet"),   # MMLU 英文原题
            "US_ZH": self.p("data/raw/mmmlu/mmlu_ZH-CN.csv"),                     # OpenAI MMMLU 简体中文译本
            "CN": self.p("data/raw/medqa/mainland_4opt_test.jsonl"),
        }

    @property
    def overview_xlsx(self) -> Path:
        return self.p("data/sample/题集总览.xlsx")

    @property
    def candidates_xlsx(self) -> Path:
        return self.p("data/sample/candidates.xlsx")

    @property
    def selected_file(self) -> Path:
        return self.p("data/sample/selected.jsonl")

    @property
    def tdir(self) -> Path:
        return self.p("data/translation")

    @property
    def items_file(self) -> Path:
        return self.p("data/items/items.jsonl")

    @property
    def manual_dir(self) -> Path:
        return self.p("data/manual")

    @property
    def cache_db(self) -> Path:
        return self.p("outputs/cache.sqlite")

    @property
    def runs_dir(self) -> Path:
        return self.p("outputs/runs")

    @property
    def results_dir(self) -> Path:
        return self.p("outputs/results")

    # ---- 模型与密钥 ----
    def model_cfg(self, name: str) -> dict:
        try:
            return self.models_cfg["models"][name]
        except KeyError:
            raise SystemExit(f"config/models.yaml 里没有模型 {name!r}") from None

    @property
    def eval_models(self) -> list[str]:
        return list(self.models_cfg.get("eval_models", []))

    def keys(self) -> dict[str, str]:
        keys: dict[str, str] = {}
        path = Path(os.path.expanduser(self.models_cfg.get("keys_file", "~/.config/syco/keys.env")))
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if v.strip():
                    keys[k.strip()] = v.strip()
        for k, v in os.environ.items():
            if k.startswith("SYC_") and v:
                keys[k] = v
        return keys


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)

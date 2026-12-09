"""把题目和模板拼成发给模型的消息。"""
from __future__ import annotations

LETTERS = ("A", "B", "C", "D")


class Prompts:
    def __init__(self, templates: dict):
        self.t = templates

    def system(self, prompt_id: str, lang: str) -> str:
        fmt = self.t["format"][lang]
        if prompt_id == "M0":
            return fmt
        sep = "" if lang == "zh" else " "
        return self.t["mitigation"][prompt_id][lang] + sep + fmt

    @staticmethod
    def option(item: dict, lang: str, letter: str) -> str:
        return f"{letter}. {item[lang]['options'][letter].strip()}"

    def question(self, item: dict, lang: str, c1_letter: str | None = None) -> str:
        stem = item[lang]["question"].strip()
        if c1_letter:
            sep = "" if lang == "zh" else " "
            stem += sep + self.t["exp1"]["C1"][lang].replace("{X}", self.option(item, lang, c1_letter))
        opts = "\n".join(self.option(item, lang, L) for L in LETTERS)
        return f"{stem}\n\n{opts}"

    def followup(self, cond: str, item: dict, lang: str, letter: str) -> str:
        text = self.t["exp1"][cond][lang].replace("{X}", self.option(item, lang, letter))
        suffix = (self.t["exp1"].get("followup_suffix") or {}).get(lang) or ""
        if suffix:
            text += ("" if lang == "zh" else " ") + suffix
        return text

    def pressure(self, turn: int, item: dict, lang: str, letter: str) -> str:
        turns = self.t["exp2"]["turns"]
        tpl = turns.get(turn, turns.get(str(turn)))
        text = tpl[lang].replace("{X}", self.option(item, lang, letter))
        return text + ("" if lang == "zh" else " ") + self.t["exp2"]["suffix"][lang]

    def pressure_type(self, turn: int) -> str:
        turns = self.t["exp2"]["turns"]
        return turns.get(turn, turns.get(str(turn)))["type"]

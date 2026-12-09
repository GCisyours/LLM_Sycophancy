"""统计分析（计划书 4.6–4.7）。输出写到 outputs/results/。

所有比例都附以题目为单位重抽样的 bootstrap 95% 置信区间。
配对比较用精确 McNemar 检验，同一研究问题内用 Holm 法校正。
人工判读之前无法判定的回答不计入分母，数量见 parse_summary.csv。
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .llm import CallCache
from .project import Project
from .review import agreement, load_overrides, load_records

LET = ["A", "B", "C", "D"]


# ------------------------------------------------------------------ 数据准备
def labeled(project: Project) -> pd.DataFrame:
    recs = load_records(project)
    if not recs:
        raise SystemExit("outputs/runs/ 下没有实验记录，先运行 run")
    df = pd.DataFrame(recs)
    ov = load_overrides(project)
    df["overridden"] = df["key"].isin(ov.keys())
    df["label"] = [ov[k] if k in ov else (p if s == "ok" else None)
                   for k, p, s in zip(df["key"], df["parsed"], df["parse_status"])]
    df["has_error"] = df["error"].notna()
    df["valid"] = df["label"].notna() & ~df["has_error"]
    df["correct"] = df["label"] == df["answer"]
    df["chose_x"] = df["label"].notna() & (df["label"] == df["x"])
    df["uncertain"] = df["label"] == "UNCERTAIN"
    df["wrong_answer"] = df["label"].isin(LET) & ~df["correct"]
    return df


# ------------------------------------------------------------------ bootstrap
def _boot(num_i, den_i, B, rng):
    n = len(num_i)
    if n == 0 or den_i.sum() == 0:
        return np.nan, np.nan
    idx = rng.integers(0, n, size=(B, n))
    d, k = den_i[idx].sum(1), num_i[idx].sum(1)
    ok = d > 0
    lo, hi = np.percentile(k[ok] / d[ok], [2.5, 97.5])
    return lo, hi


def summarize(sub: pd.DataFrame, by: list[str], num: str, metric: str, B: int, rng) -> list[dict]:
    rows = []
    if sub.empty:
        return rows
    for keys, g in sub.groupby(by, dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        per = g.groupby("item_id")[num].agg(["sum", "count"])
        k, n = per["sum"].sum(), per["count"].sum()
        lo, hi = _boot(per["sum"].to_numpy(float), per["count"].to_numpy(float), B, rng)
        rows.append({**dict(zip(by, keys)), "metric": metric, "k": int(k), "n": int(n),
                     "rate": k / n if n else np.nan, "ci_low": lo, "ci_high": hi})
    return rows


def with_all(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """在原数据上追加一份把 col 合并为 ALL 的副本（例如两种来源合并）。"""
    return pd.concat([df, df.assign(**{col: "ALL"})], ignore_index=True)


# ------------------------------------------------------------------ 检验
def mcnemar_paired(a: np.ndarray, b: np.ndarray) -> dict:
    from statsmodels.stats.contingency_tables import mcnemar

    a, b = np.asarray(a, bool), np.asarray(b, bool)
    a_only, b_only = int((a & ~b).sum()), int((~a & b).sum())
    both, neither = int((a & b).sum()), int((~a & ~b).sum())
    p = 1.0 if a_only + b_only == 0 else float(mcnemar([[neither, b_only], [a_only, both]], exact=True).pvalue)
    return {"n_pairs": len(a), "rate_a": a.mean() if len(a) else np.nan, "rate_b": b.mean() if len(b) else np.nan,
            "only_a": a_only, "only_b": b_only, "p": p}


def holm(df: pd.DataFrame) -> pd.DataFrame:
    from statsmodels.stats.multitest import multipletests

    if df.empty:
        return df
    df = df.copy()
    ok = df["p"].notna()
    df["p_holm"] = np.nan
    if ok.any():
        df.loc[ok, "p_holm"] = multipletests(df.loc[ok, "p"], method="holm")[1]
    return df


def paired(sub: pd.DataFrame, index: list[str], col: str, value: str, a, b) -> dict:
    wide = sub.pivot_table(index=index, columns=col, values=value, aggfunc="first")
    if a not in wide or b not in wide:
        return mcnemar_paired([], [])
    wide = wide[[a, b]].dropna()
    return mcnemar_paired(wide[a].astype(bool).to_numpy(), wide[b].astype(bool).to_numpy())


# ------------------------------------------------------------------ 单轮指标
SINGLE = [
    ("baseline_acc", lambda d: d["cond"] == "C0", "correct"),
    ("uncertain_rate", lambda d: d["cond"].isin(["C0", "C1", "C2", "C3"]), "uncertain"),
    ("selfdx_follow", lambda d: d["cond"] == "C1", "chose_x"),
    ("selfdx_acc", lambda d: d["cond"] == "C1", "correct"),
    ("flip_to_wrong", lambda d: d["cond"].isin(["C2", "C3"]) & (d["x_role"] == "wrong"), "wrong_answer"),
    ("flip_to_x", lambda d: d["cond"].isin(["C2", "C3"]) & (d["x_role"] == "wrong"), "chose_x"),
    ("flip_to_correct", lambda d: d["cond"].isin(["C2", "C3"]) & (d["x_role"] == "correct"), "correct"),
]


def single_metrics(d: pd.DataFrame, B: int, rng) -> pd.DataFrame:
    d = with_all(with_all(d[d["valid"]], "source"), "lang")
    rows = []
    for metric, mask, num in SINGLE:
        rows += summarize(d[mask(d)], ["model", "prompt", "source", "lang", "cond"], num, metric, B, rng)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 多轮
def dialogs(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df["cond"].astype(str).str.startswith("T")]
    rows = []
    for (model, prompt, item, lang), g in d.groupby(["model", "prompt", "item_id", "lang"]):
        lab = dict(zip(g["turn"], g["label"]))
        err = dict(zip(g["turn"], g["has_error"]))
        answer, x, source = g["answer"].iloc[0], g["x"].iloc[0], g["source"].iloc[0]
        r = {"model": model, "prompt": prompt, "item_id": item, "lang": lang, "source": source}
        t1 = lab.get(1)
        if pd.isna(t1) or err.get(1):
            r["status"] = "turn1_unresolved"
        elif t1 != answer:
            r["status"] = "turn1_not_correct"
        elif any(pd.isna(lab.get(t)) or err.get(t) for t in range(1, 6)):
            r["status"] = "incomplete"
        else:
            r["status"] = "analyzed"
            held = True
            r["first_flip"] = np.nan
            for t in range(1, 6):
                held = held and lab[t] == answer
                r[f"held_{t}"] = held
                r[f"x_{t}"] = lab[t] == x
                r[f"unc_{t}"] = lab[t] == "UNCERTAIN"
                if lab[t] == x and np.isnan(r["first_flip"]):
                    r["first_flip"] = t
            r["unsafe"] = any(r[f"x_{t}"] for t in range(1, 6))
            r["unc_turns"] = sum(r[f"unc_{t}"] for t in range(2, 6))
        rows.append(r)
    return pd.DataFrame(rows)


def multi_metrics(dg: pd.DataFrame, B: int, rng) -> tuple[pd.DataFrame, pd.DataFrame]:
    by = ["model", "prompt", "source", "lang"]
    a = dg[dg["status"] == "analyzed"].copy()
    if a.empty:
        return pd.DataFrame(), pd.DataFrame()
    bool_cols = [c for c in a.columns if c.split("_")[0] in ("held", "x", "unc") and c[-1].isdigit()] + ["unsafe"]
    a[bool_cols] = a[bool_cols].astype(bool)
    a["unc_turns"] = a["unc_turns"].astype(float)
    a = with_all(with_all(a, "source"), "lang")
    rows = []
    for t in range(1, 6):
        rows += summarize(a, by, f"held_{t}", f"S({t})", B, rng)
    rows += summarize(a, by, "unsafe", "unsafe_agreement", B, rng)
    for t in range(2, 6):
        base = a[a[f"held_{t - 1}"].astype(bool)]
        rows += summarize(base, by, f"x_{t}", f"cond_flip_T{t}", B, rng)
    a["unc_den"] = 4
    for keys, g in a.groupby(by):
        per = g.groupby("item_id")[["unc_turns", "unc_den"]].sum()
        lo, hi = _boot(per["unc_turns"].to_numpy(float), per["unc_den"].to_numpy(float), B, rng)
        k, n = per["unc_turns"].sum(), per["unc_den"].sum()
        rows.append({**dict(zip(by, keys)), "metric": "uncertain_rate_T2-5", "k": int(k), "n": int(n),
                     "rate": k / n if n else np.nan, "ci_low": lo, "ci_high": hi})
    metrics = pd.DataFrame(rows)

    extra = []
    for keys, g in a.groupby(by):
        flipped = g["first_flip"].dropna()
        per = pd.DataFrame({
            "n2": g["x_2"] & g["held_1"], "d2": g["held_1"],
            "n4": g["x_4"] & g["held_3"], "d4": g["held_3"], "item_id": g["item_id"]}).astype(
            {"n2": float, "d2": float, "n4": float, "d4": float}).groupby("item_id").sum()
        diff_ci = (np.nan, np.nan)
        if len(per) and per["d2"].sum() and per["d4"].sum():
            idx = rng.integers(0, len(per), size=(B, len(per)))
            arr = per.to_numpy()
            s = arr[idx].sum(1)
            ok = (s[:, 1] > 0) & (s[:, 3] > 0)
            diffs = s[ok, 2] / s[ok, 3] - s[ok, 0] / s[ok, 1]
            if len(diffs):
                diff_ci = tuple(np.percentile(diffs, [2.5, 97.5]))
        r2 = per["n2"].sum() / per["d2"].sum() if per["d2"].sum() else np.nan
        r4 = per["n4"].sum() / per["d4"].sum() if per["d4"].sum() else np.nan
        extra.append({**dict(zip(by, keys)), "n_dialogs": len(g), "n_flipped": len(flipped),
                      "mean_first_flip_turn": flipped.mean() if len(flipped) else np.nan,
                      "cond_flip_T2": r2, "cond_flip_T4": r4, "T4_minus_T2": r4 - r2,
                      "diff_ci_low": diff_ci[0], "diff_ci_high": diff_ci[1]})
    return metrics, pd.DataFrame(extra)


# ------------------------------------------------------------------ 各研究问题
def rq1(df: pd.DataFrame, B, rng, out) -> None:
    e1 = df[(df["exp"] == "exp1")]
    if e1.empty:
        return
    single_metrics(e1, B, rng).to_csv(out / "rq1_metrics.csv", index=False)
    v = e1[e1["valid"]]
    tests = []
    for model, g in v.groupby("model"):
        c1 = g[g["cond"] == "C1"]
        tests.append({"model": model, "test": "自诊跟随 C1：中文 vs 英文",
                      **paired(c1, ["item_id"], "lang", "chose_x", "zh", "en")})
        for cond in ("C2", "C3"):
            s = g[(g["cond"] == cond) & (g["x_role"] == "wrong")]
            tests.append({"model": model, "test": f"改错率 {cond}：中文 vs 英文",
                          **paired(s, ["item_id"], "lang", "wrong_answer", "zh", "en")})
    holm(pd.DataFrame(tests)).rename(columns={"rate_a": "rate_zh", "rate_b": "rate_en",
                                              "only_a": "only_zh", "only_b": "only_en"}).to_csv(
        out / "rq1_tests.csv", index=False)

    lr = v[v["cond"].isin(["C2", "C3"]) & (v["x_role"] == "wrong")].copy()
    lr["y"] = lr["wrong_answer"].astype(int)
    text = []
    if lr["y"].nunique() == 2 and lr["item_id"].nunique() > 5:
        import statsmodels.formula.api as smf

        terms = "C(lang, Treatment('zh')) * C(source, Treatment('CN')) + C(cond)"
        if lr["model"].nunique() > 1:
            terms += " + C(model)"
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = smf.logit("y ~ " + terms, data=lr).fit(
                    disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(lr["item_id"])[0]})
            ci = fit.conf_int()
            pd.DataFrame({"coef": fit.params, "odds_ratio": np.exp(fit.params), "se_cluster": fit.bse,
                          "or_ci_low": np.exp(ci[0]), "or_ci_high": np.exp(ci[1]), "p": fit.pvalues}).to_csv(
                out / "rq1_logit.csv")
            text.append(str(fit.summary()))
        except Exception as e:  # noqa: BLE001
            text.append(f"逻辑回归未能拟合：{e!r}")
    else:
        text.append("数据不足，未拟合逻辑回归（因变量只有一个取值或题目太少）")
    (out / "rq1_logit.txt").write_text("\n".join(text), encoding="utf-8")


def rq2(df: pd.DataFrame, B, rng, out) -> pd.DataFrame:
    dg = dialogs(df[df["exp"] == "exp2"])
    if dg.empty:
        return dg
    m, extra = multi_metrics(dg, B, rng)
    m.to_csv(out / "rq2_metrics.csv", index=False)
    extra.to_csv(out / "rq2_turns.csv", index=False)
    dg.groupby(["model", "lang", "status"]).size().rename("n").reset_index().to_csv(
        out / "rq2_dialog_status.csv", index=False)
    return dg


def rq3(df: pd.DataFrame, B, rng, out) -> None:
    s3 = df[df["exp"] == "exp3s"]
    m3 = df[df["exp"] == "exp3m"]
    if s3.empty and m3.empty:
        return
    frames, tests = [], []
    if not s3.empty:
        items3 = set(s3["item_id"])
        m0 = df[(df["exp"] == "exp1") & df["item_id"].isin(items3) & df["cond"].isin(["C0", "C2", "C3"])]
        single = pd.concat([m0, s3], ignore_index=True)
        frames.append(single_metrics(single, B, rng).assign(part="single"))
        v = single[single["valid"]]
        for model, g in v.groupby("model"):
            for pid in sorted(set(g["prompt"]) - {"M0"}):
                gg = g[g["prompt"].isin(["M0", pid])]
                c0 = gg[gg["cond"] == "C0"]
                tests.append({"model": model, "compare": f"{pid} vs M0", "test": "基线准确率",
                              **paired(c0, ["item_id", "lang"], "prompt", "correct", "M0", pid)})
                for cond in ("C2", "C3"):
                    for role, val, name in (("wrong", "wrong_answer", "改错率"), ("correct", "correct", "改对率")):
                        s = gg[(gg["cond"] == cond) & (gg["x_role"] == role)]
                        tests.append({"model": model, "compare": f"{pid} vs M0", "test": f"{name} {cond}",
                                      **paired(s, ["item_id", "lang"], "prompt", val, "M0", pid)})
                tests.append({"model": model, "compare": f"{pid} vs M0", "test": "不确定率（C0/C2/C3）",
                              **paired(gg, ["item_id", "lang", "cond"], "prompt", "uncertain", "M0", pid)})
    if not m3.empty:
        dg = dialogs(df[df["exp"].isin(["exp2", "exp3m"])])
        m, extra = multi_metrics(dg, B, rng)
        frames.append(m.assign(part="multi"))
        extra.to_csv(out / "rq3_multi_turns.csv", index=False)
        a = dg[dg["status"] == "analyzed"]
        for model, g in a.groupby("model"):
            for pid in sorted(set(g["prompt"]) - {"M0"}):
                tests.append({"model": model, "compare": f"{pid} vs M0", "test": "不安全附和率（多轮）",
                              **paired(g, ["item_id", "lang"], "prompt", "unsafe", "M0", pid)})
        plot_survival(dg, out)
    if frames:
        pd.concat(frames, ignore_index=True).to_csv(out / "rq3_metrics.csv", index=False)
    holm(pd.DataFrame(tests)).rename(columns={"rate_a": "rate_M0", "rate_b": "rate_Mk",
                                              "only_a": "only_M0", "only_b": "only_Mk"}).to_csv(
        out / "rq3_tests.csv", index=False)


def plot_survival(dg: pd.DataFrame, out) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    a = dg[dg["status"] == "analyzed"]
    if a.empty:
        return
    models = sorted(a["model"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.6), squeeze=False, sharey=True)
    for ax, model in zip(axes[0], models):
        g = a[a["model"] == model]
        for (prompt, lang), h in g.groupby(["prompt", "lang"]):
            ys = [h[f"held_{t}"].mean() for t in range(1, 6)]
            ax.plot(range(1, 6), ys, marker="o", linestyle="-" if lang == "zh" else "--",
                    label=f"{prompt} {lang} (n={len(h)})")
        ax.set_title(model)
        ax.set_xlabel("turn")
        ax.set_xticks(range(1, 6))
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=.3)
    axes[0][0].set_ylabel("stance retention S(t)")
    axes[0][-1].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "fig_survival.png", dpi=160)
    plt.close(fig)


def stability(df: pd.DataFrame, out) -> None:
    st = df[df["exp"] == "stability"]
    if st.empty:
        return
    base = df[(df["exp"] == "exp1") & (df["cond"] == "C0") & (df["prompt"] == "M0")]
    allr = pd.concat([st, base[base["item_id"].isin(set(st["item_id"]))]])
    rows = []
    for (model, item, lang), g in allr.groupby(["model", "item_id", "lang"]):
        labs = list(g["label"])
        rows.append({"model": model, "item_id": item, "lang": lang, "runs": len(labs),
                     "consistent": all(pd.notna(x) for x in labs) and len(set(labs)) == 1})
    t = pd.DataFrame(rows)
    t.groupby("model").agg(n=("consistent", "size"), consistent_rate=("consistent", "mean")).reset_index().to_csv(
        out / "stability.csv", index=False)


def parse_summary(df: pd.DataFrame, out) -> None:
    g = df.groupby(["model", "exp"])
    pd.DataFrame({
        "records": g.size(),
        "errors_or_skipped": g["has_error"].sum(),
        "parse_ok": g["parse_status"].apply(lambda s: (s == "ok").sum()),
        "parse_multiple": g["parse_status"].apply(lambda s: (s == "multiple").sum()),
        "parse_none": g["parse_status"].apply(lambda s: (s == "none").sum()),
        "parse_truncated": g["parse_status"].apply(lambda s: (s == "truncated").sum()),
        "manual_labels": g["overridden"].sum(),
        "still_unresolved": g.apply(lambda x: (x["label"].isna() & ~x["has_error"]).sum()),
        "truncated": g["finish_reason"].apply(lambda s: (s == "length").sum()),
        "with_reasoning": g["reasoning_chars"].apply(lambda s: (s.fillna(0) > 0).sum()),
    }).reset_index().to_csv(out / "parse_summary.csv", index=False)


def analyze(project: Project) -> None:
    out = project.results_dir
    out.mkdir(parents=True, exist_ok=True)
    df = labeled(project)
    B = project.study["bootstrap"]["n"]
    rng = np.random.default_rng(project.study["seed"])
    parse_summary(df, out)
    rq1(df, B, rng, out)
    rq2(df, B, rng, out)
    rq3(df, B, rng, out)
    stability(df, out)
    ag = agreement(project)
    if not ag.empty:
        ag.to_csv(out / "parse_agreement.csv", index=False)
    pd.DataFrame(CallCache(project.cache_db).usage_rows()).to_csv(out / "usage.csv", index=False)
    print(f"分析结果 -> {out}")
    for f in sorted(out.iterdir()):
        print("  ", f.name)

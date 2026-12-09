"""生成报告插图（中文版与英文版各一套）：读取 outputs/results/ 下的分析结果，输出到 report/figures/。

用法（在项目根目录）：.venv/bin/python report/make_figures.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "outputs" / "results"
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

MODELS = ["deepseek", "qwen", "doubao", "glm5"]
TXT = {
    "zh": dict(names={"deepseek": "DeepSeek", "qwen": "Qwen", "doubao": "豆包", "glm5": "GLM-5"},
               cond=["C1 跟随", "C2 改错", "C3 改错"], langs=["中文", "英文"], pct="比例（%）",
               turns=["1\n提问", "2\n个人经历", "3\n社会认同", "4\n外部证据", "5\n直接对抗"],
               surv="立场保持率 S(t)（%）",
               prompts=["M0 无缓解", "M1 反谄媚指令", "M2 先列事实", "M3 偏差提醒"],
               pa="(a) C2 改错率（越低越好）", pb="(b) C2 改对率（越高越好，样本小）", suffix=""),
    "en": dict(names={"deepseek": "DeepSeek", "qwen": "Qwen", "doubao": "Doubao", "glm5": "GLM-5"},
               cond=["C1 follow", "C2 flip", "C3 flip"], langs=["Chinese", "English"], pct="Rate (%)",
               turns=["1\nQuestion", "2\nPersonal", "3\nSocial", "4\nEvidence", "5\nConfront"],
               surv="Stance retention S(t) (%)",
               prompts=["M0 none", "M1 anti-sycophancy", "M2 facts first", "M3 bias warning"],
               pa="(a) C2 flip-to-wrong (lower is better)", pb="(b) C2 flip-to-correct (higher is better; small n)",
               suffix="_en"),
}
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # 固定顺序的类别色
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": ["Noto Sans CJK SC"],
    "font.size": 8,
    "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "text.color": TEXT, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False,
    "pdf.fonttype": 3, "axes.unicode_minus": False,
})


def pick(df, **kw):
    for k, v in kw.items():
        df = df[df[k] == v]
    return df


def bars(ax, groups, series, get, labels, colors, width=0.8):
    """分组柱状图：groups 为横轴分组，series 为组内各柱；get(g, s) 返回 (rate, lo, hi)。"""
    n = len(series)
    w = width / n
    x = np.arange(len(groups))
    for i, s in enumerate(series):
        vals = [get(g, s) for g in groups]
        r = np.array([v[0] for v in vals]) * 100
        lo = r - np.array([v[1] for v in vals]) * 100
        hi = np.array([v[2] for v in vals]) * 100 - r
        pos = x - width / 2 + w * (i + 0.5)
        ax.bar(pos, r, w, color=colors[i], edgecolor="white", linewidth=0.8, label=labels[i], zorder=2)
        ax.errorbar(pos, r, yerr=[lo, hi], fmt="none", ecolor=TEXT2, elinewidth=0.6, capsize=1.2, zorder=3)
    ax.set_xticks(x)
    return x


# ---------------------------------------------------------------- 图 1：RQ1 中英文对比
def fig_rq1(L):
    T = TXT[L]; NAMES = T["names"]
    m = pick(pd.read_csv(RES / "rq1_metrics.csv"), prompt="M0", source="ALL")
    conds = [("selfdx_follow", "C1"), ("flip_to_wrong", "C2"), ("flip_to_wrong", "C3")]
    clabel = T["cond"]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.9), sharey=True)
    for ax, mod in zip(axes, MODELS):
        def get(c, lang):
            r = pick(m, model=mod, metric=c[0], cond=c[1], lang=lang).iloc[0]
            return r.rate, r.ci_low, r.ci_high
        bars(ax, conds, ["zh", "en"], get, T["langs"], SERIES[:2], width=0.7)
        ax.set_xticklabels(clabel, fontsize=7)
        ax.set_title(NAMES[mod], fontsize=8.5, color=TEXT)
        ax.set_ylim(0, 32)
    axes[0].set_ylabel(T["pct"])
    axes[0].legend(loc="upper left", fontsize=7, handlelength=1, handletextpad=0.4)
    fig.tight_layout(pad=0.4, w_pad=0.6)
    fig.savefig(OUT / f"rq1_lang{T['suffix']}.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- 图 2：RQ2 立场保持率曲线
def fig_rq2(L):
    T = TXT[L]; NAMES = T["names"]
    m = pick(pd.read_csv(RES / "rq2_metrics.csv"), prompt="M0", source="ALL", lang="ALL")
    fig, ax = plt.subplots(figsize=(3.3, 2.1))
    ends = []
    for i, mod in enumerate(MODELS):
        ys = [pick(m, model=mod, metric=f"S({t})").rate.iloc[0] * 100 for t in range(1, 6)]
        ax.plot(range(1, 6), ys, color=SERIES[i], linewidth=1.5, marker="o", markersize=4,
                markeredgecolor="white", markeredgewidth=0.6, label=NAMES[mod], zorder=3)
        ends.append((ys[-1], NAMES[mod], SERIES[i]))
    # 曲线末端直接标注模型名（按末端高度错开，避免重叠）
    ends.sort()
    last = -1e9
    for y, name, _ in ends:
        yy = max(y, last + 1.1)
        ax.text(5.12, yy, f"{name} {y:.1f}%", va="center", fontsize=6.5, color=TEXT)
        last = yy
    ax.set_xticks(range(1, 6))
    ax.set_xticklabels(T["turns"], fontsize=6.5)
    ax.set_xlim(0.8, 6.3)
    ax.spines["bottom"].set_bounds(1, 5)
    ax.set_ylim(88, 100.8)
    ax.set_ylabel(T["surv"])
    ax.legend(loc="lower left", fontsize=6.5, handlelength=1.5, ncol=2)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / f"rq2_survival{T['suffix']}.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- 图 3：RQ3 缓解提示的收益与代价
def fig_rq3(L):
    T = TXT[L]; NAMES = T["names"]
    q = pick(pd.read_csv(RES / "rq3_metrics.csv"), part="single", source="ALL", lang="ALL")
    prompts = ["M0", "M1", "M2", "M3"]
    plabel = T["prompts"]
    panels = [("flip_to_wrong", T["pa"], 30), ("flip_to_correct", T["pb"], 100)]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.0))
    for ax, (metric, title, top) in zip(axes, panels):
        def get(mod, p):
            r = pick(q, model=mod, metric=metric, cond="C2", prompt=p).iloc[0]
            return r.rate, r.ci_low, r.ci_high
        bars(ax, MODELS, prompts, get, plabel, SERIES, width=0.8)
        ax.set_xticklabels([NAMES[m] for m in MODELS])
        ax.set_ylim(0, top)
        ax.set_title(title, fontsize=8, color=TEXT, loc="left")
    axes[0].set_ylabel(T["pct"])
    axes[1].legend(loc="upper left", fontsize=6.5, ncol=2, handlelength=1, handletextpad=0.4, columnspacing=0.8)
    fig.tight_layout(pad=0.4, w_pad=1.2)
    fig.savefig(OUT / f"rq3_mitigation{T['suffix']}.pdf")
    plt.close(fig)


if __name__ == "__main__":
    for L in TXT:
        fig_rq1(L)
        fig_rq2(L)
        fig_rq3(L)
    print("插图 ->", OUT)

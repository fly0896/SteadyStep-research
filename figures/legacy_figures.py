# -*- coding: utf-8 -*-
"""
make_figures.py — 论文主图 Fig 1–8 与补充图 Fig S1–S10 的一键出图程序
=====================================================================

用法
----
    python make_figures.py                 # 生成全部图件
    python make_figures.py fig2 figS3      # 只生成指定图件（名称不区分大小写）

数据来源
--------
程序只读取六个研究工作簿（R1–R6）的 T/P/S 工作表，不重新计算任何统计量。
把工作簿放在 CONFIG["data_dir"] 指定的目录即可；程序按文件名中的 "_R1_" … "_R6_"
自动识别，也可以在 CONFIG["workbooks"] 中直接写死路径。

调试
----
所有可调参数集中在下方 CONFIG 中：
  * 版式：三档图宽（190 / 140 / 85 mm）、各图高度、边距与面板间距
  * 字体：Arial，正文 6 pt、坐标轴标题 7 pt、面板字母 8 pt（粗体）
  * 颜色：经色盲安全校验的 5 色主色板 + 中性灰；每类实体（结局、系统、模型、
          气候背景…）固定一种颜色，所有图件一致
  * 线宽、点径、误差线帽长、输出格式（PDF 矢量 + PNG 600 dpi）
修改 CONFIG 后重新运行即可；不需要改动各 fig_* 函数。

风格
----
Nature Medicine 风格：Arial、无上/右边框、刻度朝外、细线、误差线为 95% CI、
面板字母为粗体小写、图内直接标注关键数值、同一实体颜色跨图一致。
"""

from __future__ import annotations

import glob
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch  # noqa: E402

# =============================================================================
#                                 CONFIG
# =============================================================================
CONFIG = {
    # ---------- 路径 ----------
    "data_dir": os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"),
    "out_dir": os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures"),
    # 可显式指定工作簿路径；为 None 时按 data_dir 下 "*_R1_*.xlsx" 规则自动查找
    "workbooks": {"R1": None, "R2": None, "R3": None, "R4": None, "R5": None, "R6": None},

    # ---------- 输出 ----------
    "formats": ["pdf", "png"],
    "dpi": 600,                 # PNG 分辨率；PDF 为矢量
    "transparent": False,

    # ---------- 版式 ----------
    "widths_mm": {"large": 190.0, "medium": 140.0, "small": 85.0},
    "font_family": "Arial",     # 若系统无 Arial，自动回退到 Liberation Sans / Helvetica
    "font_size": {
        "base": 6.0,            # 刻度、图例、注释
        "label": 7.0,           # 坐标轴标题
        "title": 7.0,           # 面板标题
        "panel": 8.0,           # 面板字母 a b c …
        "annot": 5.5,           # 图内小字注释
    },
    "line_width": {"axis": 0.6, "data": 1.0, "ci": 0.7, "ref": 0.6, "grid": 0.4},
    "marker_size": 3.2,         # 点直径（pt）
    "capsize": 1.4,             # 误差线帽长（pt）
    "band_alpha": 0.16,         # 置信带透明度
    "grid": False,              # 是否画浅灰网格（Nature 默认不画）

    # ---------- 颜色 ----------
    # 5 色主色板（已通过 CVD 安全与对比度校验）+ 中性灰
    "palette": {
        "blue": "#1F6FB2", "vermilion": "#D55E00", "green": "#1B9E77",
        "purple": "#A24C9E", "amber": "#B07A00",
        "grey_dark": "#4D4D4D", "grey": "#8C8C8C", "grey_light": "#BDBDBD",
        "grey_fill": "#E8E8E8", "ink": "#222222", "ref": "#9A9A9A",
    },
    # 实体 → 颜色（跨图一致）
    "colors": {
        # 结局
        "any_fall": "#1F6FB2", "injurious_fall": "#D55E00", "recurrent_fall": "#A24C9E",
        "walk_difficulty": "#4D4D4D",
        # 活动参与
        "exercise": "#1B9E77", "strength_ge2": "#B07A00",
        # 输入集
        "clinical_detail": "#8C8C8C", "function23": "#1F6FB2", "extended28": "#1B9E77",
        # 气候背景
        "Cooler": "#1F6FB2", "Intermediate": "#B07A00", "Warmer": "#D55E00",
        # 智能体系统
        "Base LLM": "#8C8C8C", "Static guideline": "#B07A00", "Full agent": "#1B9E77",
        "RAG only": "#A24C9E", "Agent without router": "#D55E00",
        "Agent without R3": "#1F6FB2", "Agent without R4": "#4D4D4D",
        # CHARLS 模型
        "frozen": "#1F6FB2", "updated": "#1B9E77", "random": "#9A9A9A",
        # NEISS 定义
        "primary": "#1F6FB2", "legacy": "#1B9E77", "keyword": "#B07A00", "union": "#A24C9E",
        # NEISS 后果
        "hospitalized": "#1F6FB2", "head": "#D55E00", "hip_region": "#1B9E77",
        # 问题标记
        "critical_harm": "#D55E00", "hallucination": "#A24C9E", "contradiction": "#B07A00",
        # 纽约模型
        "seasonal_baseline": "#8C8C8C", "local_heat_model": "#D55E00",
    },

    # ---------- 各图尺寸与可调参数 ----------
    "figures": {
        "fig1": {"width": "large", "height_mm": 112},
        "fig2": {"width": "large", "height_mm": 140, "pr_xlim": (0.25, 2.2)},
        "fig3": {"width": "large", "height_mm": 128},
        "fig4": {"width": "large", "height_mm": 168, "or_ylim": (0.5, 1.6)},
        "fig5": {"width": "large", "height_mm": 132},
        "fig6": {"width": "large", "height_mm": 135},
        "fig7": {"width": "large", "height_mm": 132},
        "fig8": {"width": "medium", "height_mm": 118},
        "figS1": {"width": "large", "height_mm": 110},
        "figS2": {"width": "small", "height_mm": 80},
        "figS3": {"width": "medium", "height_mm": 62},
        "figS4": {"width": "medium", "height_mm": 68},
        "figS5": {"width": "large", "height_mm": 150},
        "figS6": {"width": "large", "height_mm": 72},
        "figS7": {"width": "large", "height_mm": 78},
        "figS8": {"width": "large", "height_mm": 78},
        "figS9": {"width": "large", "height_mm": 75},
        "figS10": {"width": "large", "height_mm": 80},
    },
}

# 英文显示名（图内标签统一用英文，中文解释由图注承担）
LABELS = {
    "any_fall": "Any fall", "injurious_fall": "Injurious fall", "recurrent_fall": "Recurrent falls",
    "fall": "Any fall", "injury_fall": "Injurious fall", "walk_difficulty": "Walking difficulty",
    "exercise": "Exercise participation", "strength_ge2": "Strength training ≥2/week",
    "clinical_detail": "19 inputs (clinical)", "function23": "23 inputs (+function)",
    "extended28": "28 inputs (+health/social)",
    "Frozen12_original": "Frozen source common-12 (external transport)",
    "Local12_TabM": "Local common-12, TabM",
    "Transfer12_TabM": "Fine-tuned common-12, TabM",
    "Enriched_NoHistory_TabM": "Enriched-50 (no fall history), TabM",
    "Enriched_History_TabM": "Enriched-54 (+fall history), TabM",
    "Enriched_History_TabICLv2": "Enriched-54 (+fall history), TabICLv2",
    "Nested_selected": "Inner-selected update (main)",
    "Frozen12_target_threshold": "Frozen scores, local threshold",
    "Frozen12_target_calibration": "Frozen scores, local recalibration",
    "safety": "Safety", "guideline_consistency": "Guideline consistency",
    "personalization": "Personalization", "actionability": "Actionability",
    "accessibility": "Language accessibility",
    "critical_harm": "Potential serious harm", "hallucination": "Unsupported / fabricated",
    "contradiction": "Contradicts guideline or case",
    "hospitalized": "Hospital admission / transfer", "head": "Head region", "hip_region": "Lower trunk incl. hip",
    "primary": "Primary definition", "legacy": "Legacy definition", "keyword": "Keyword rule", "union": "Union",
    "primary_active_type": "Activity-type proxy (walk/run/garden)",
}

FIPS_ABBR = {1: "AL", 2: "AK", 4: "AZ", 5: "AR", 6: "CA", 8: "CO", 9: "CT", 10: "DE", 11: "DC", 12: "FL", 13: "GA", 15: "HI",
             16: "ID", 17: "IL", 18: "IN", 19: "IA", 20: "KS", 21: "KY", 22: "LA", 23: "ME", 24: "MD", 25: "MA", 26: "MI", 27: "MN",
             28: "MS", 29: "MO", 30: "MT", 31: "NE", 32: "NV", 33: "NH", 34: "NJ", 35: "NM", 36: "NY", 37: "NC", 38: "ND", 39: "OH",
             40: "OK", 41: "OR", 42: "PA", 44: "RI", 45: "SC", 46: "SD", 47: "TN", 48: "TX", 49: "UT", 50: "VT", 51: "VA", 53: "WA",
             54: "WV", 55: "WI", 56: "WY", 66: "GU", 72: "PR", 78: "VI"}

# =============================================================================
#                              基础工具
# =============================================================================
C = CONFIG["colors"]
P = CONFIG["palette"]
FS = CONFIG["font_size"]
LW = CONFIG["line_width"]


def mm(x: float) -> float:
    return x / 25.4


def setup_style() -> None:
    fam = CONFIG["font_family"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    fallbacks = [fam, "Liberation Sans", "Helvetica", "DejaVu Sans"]
    chosen = next((f for f in fallbacks if f in available), "DejaVu Sans")
    if chosen != fam:
        warnings.warn(f"字体 {fam} 未安装，使用 {chosen}（度量与 Arial 兼容）")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [chosen] + [f for f in fallbacks if f != chosen],
        "font.size": FS["base"],
        "axes.titlesize": FS["title"],
        "axes.labelsize": FS["label"],
        "xtick.labelsize": FS["base"],
        "ytick.labelsize": FS["base"],
        "legend.fontsize": FS["base"],
        "axes.linewidth": LW["axis"],
        "xtick.major.width": LW["axis"], "ytick.major.width": LW["axis"],
        "xtick.major.size": 2.2, "ytick.major.size": 2.2,
        "xtick.direction": "out", "ytick.direction": "out",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": P["ink"], "axes.labelcolor": P["ink"],
        "xtick.color": P["ink"], "ytick.color": P["ink"], "text.color": P["ink"],
        "lines.linewidth": LW["data"], "lines.markersize": CONFIG["marker_size"],
        "legend.frameon": False, "legend.handlelength": 1.6, "legend.handletextpad": 0.5,
        "legend.borderaxespad": 0.2, "legend.labelspacing": 0.3,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "figure.dpi": 150, "savefig.dpi": CONFIG["dpi"],
        "axes.unicode_minus": True,
        "mathtext.fontset": "custom", "mathtext.rm": chosen, "mathtext.it": f"{chosen}:italic",
        "mathtext.bf": f"{chosen}:bold", "mathtext.cal": chosen, "mathtext.sf": chosen, "mathtext.tt": chosen,
    })


def new_fig(key: str):
    spec = CONFIG["figures"][key]
    w = CONFIG["widths_mm"][spec["width"]]
    fig = plt.figure(figsize=(mm(w), mm(spec["height_mm"])))
    return fig, spec


def panel(ax, letter: str, dx: float = -0.16, dy: float = 1.04, xfig: float | None = None) -> None:
    """面板字母。dx/dy 为轴坐标；若给 xfig，则按图坐标 x 放置（用于左侧有长标签的面板）。"""
    if xfig is not None:
        bb = ax.get_position()
        ax.figure.text(xfig, bb.y1 + 0.012, letter, fontsize=FS["panel"], fontweight="bold", va="bottom", ha="left")
        return
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=FS["panel"],
            fontweight="bold", va="bottom", ha="left")


def tidy(ax, grid_axis=None) -> None:
    ax.tick_params(length=2.2, pad=1.8)
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.tick_params(which="minor", length=0)
    if CONFIG["grid"] and grid_axis:
        ax.grid(axis=grid_axis, color=P["grey_fill"], linewidth=LW["grid"], zorder=0)
        ax.set_axisbelow(True)


def hline(ax, y, **kw):
    kw.setdefault("color", P["ref"]); kw.setdefault("lw", LW["ref"]); kw.setdefault("ls", (0, (3, 2)))
    kw.setdefault("zorder", 1)
    ax.axhline(y, **kw)


def vline(ax, x, **kw):
    kw.setdefault("color", P["ref"]); kw.setdefault("lw", LW["ref"]); kw.setdefault("ls", (0, (3, 2)))
    kw.setdefault("zorder", 1)
    ax.axvline(x, **kw)


def dots_h(ax, y, x, lo, hi, color, marker="o", ms=None, label=None, zorder=3, mfc=None, lw=None):
    """水平误差线 + 点（x 为估计，lo/hi 为区间）。"""
    ms = ms or CONFIG["marker_size"]
    lw = lw or LW["ci"]
    x, lo, hi = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(lo, float)), np.atleast_1d(np.asarray(hi, float))
    y = np.atleast_1d(np.asarray(y, float))
    ax.errorbar(x, y, xerr=[x - lo, hi - x], fmt="none", ecolor=color, elinewidth=lw,
                capsize=CONFIG["capsize"], capthick=lw, zorder=zorder)
    ax.plot(x, y, marker=marker, ls="none", ms=ms, color=color, mfc=mfc or color,
            mec=color, mew=0.6, label=label, zorder=zorder + 1)


def dots_v(ax, x, y, lo, hi, color, marker="o", ms=None, label=None, zorder=3, mfc=None, lw=None, ls="none"):
    ms = ms or CONFIG["marker_size"]
    lw = lw or LW["ci"]
    y, lo, hi = np.atleast_1d(np.asarray(y, float)), np.atleast_1d(np.asarray(lo, float)), np.atleast_1d(np.asarray(hi, float))
    x = np.atleast_1d(np.asarray(x, float))
    ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="none", ecolor=color, elinewidth=lw,
                capsize=CONFIG["capsize"], capthick=lw, zorder=zorder)
    ax.plot(x, y, marker=marker, ls=ls, ms=ms, color=color, mfc=mfc or color, mec=color,
            mew=0.6, label=label, zorder=zorder + 1, lw=LW["data"])


def legend(ax, handles=None, labels=None, **kw):
    kw.setdefault("fontsize", FS["base"]); kw.setdefault("handletextpad", 0.5)
    if handles is None:
        return ax.legend(**kw)
    return ax.legend(handles, labels, **kw)


def lh(color, marker="o", ls="none", lw=None, mfc=None, ms=None):
    return Line2D([0], [0], color=color, marker=marker, ls=ls, lw=lw or LW["data"],
                  ms=ms or CONFIG["marker_size"], mfc=mfc or color, mec=color, mew=0.6)


def fmt_pct(v, nd=1):
    return f"{v:.{nd}f}%"


def save(fig, name: str) -> None:
    os.makedirs(CONFIG["out_dir"], exist_ok=True)
    for ext in CONFIG["formats"]:
        path = os.path.join(CONFIG["out_dir"], f"{name}.{ext}")
        fig.savefig(path, format=ext, dpi=CONFIG["dpi"], transparent=CONFIG["transparent"],
                    bbox_inches=None, pad_inches=0)
        print(f"  saved {path}")
    plt.close(fig)


# =============================================================================
#                              数据读取
# =============================================================================
def T(tag: str, prefix: str) -> pd.DataFrame:
    path = Path(__file__).resolve().parents[1] / "results" / tag / (prefix + ".csv")
    table = pd.read_csv(path, float_precision="round_trip")
    if "state_fips" in table:
        table["state_fips"] = table["state_fips"].astype(str).str.zfill(2)
    return table


# =============================================================================
#                              Figure 1  框架图
# =============================================================================
def _box(ax, x, y, w, h, title, lines, color, title_size=None, body_size=None, fill=None, lw=0.9):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4",
                           fc=fill or "white", ec=color, lw=lw, zorder=2)
    ax.add_patch(patch)
    ax.text(x + 2.2, y + h - 2.4, title, fontsize=title_size or FS["title"], fontweight="bold",
            color=color, va="top", ha="left", zorder=3)
    ax.text(x + 2.2, y + h - 7.6, "\n".join(lines), fontsize=body_size or FS["base"], va="top",
            ha="left", linespacing=1.35, zorder=3, color=P["ink"])


def _arrow(ax, p0, p1, color=None, ls="-", text=None, tpos=0.5, toff=(0, 1.5), lw=0.8):
    color = color or P["grey_dark"]
    arr = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=7, lw=lw, color=color, ls=ls,
                          shrinkA=0, shrinkB=0, zorder=4)
    ax.add_patch(arr)
    if text:
        mx, my = p0[0] + (p1[0] - p0[0]) * tpos, p0[1] + (p1[1] - p0[1]) * tpos
        ax.text(mx + toff[0], my + toff[1], text, fontsize=FS["annot"], ha="center", va="bottom",
                color=P["grey_dark"], zorder=5)


def fig1():
    fig, spec = new_fig("fig1")
    W, H = CONFIG["widths_mm"]["large"], spec["height_mm"]
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    # 层标题（左侧竖排）
    y1a, y1b = 86, 108      # 第一层
    y2a, y2b = 49, 75       # 第二层
    y3a, y3b = 8, 38        # 第三层
    tiers = [("Evidence layer", "what each source can answer", y1a, y1b),
             ("Integration layer", "stratification and advice", y2a, y2b),
             ("Transport layer", "does the risk branch travel?", y3a, y3b)]
    for name, sub, y0, y1 in tiers:
        ax.add_patch(FancyBboxPatch((3, y0), 22, y1 - y0, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc=P["grey_fill"], ec="none", zorder=1))
        ax.text(14, (y0 + y1) / 2 + 2.2, name, fontsize=FS["title"], fontweight="bold", ha="center",
                va="center", rotation=90, color=P["ink"])
        ax.text(19.5, (y0 + y1) / 2, sub, fontsize=FS["annot"], ha="center", va="center", rotation=90,
                color=P["grey_dark"])

    # 第一层 R1–R3
    bw, bh, y = 49, y1b - y1a, y1a
    _box(ax, 29, y, bw, bh, "R1  Population needs", [
        "BRFSS 2023, age \u226565 (n = 163,044)",
        "Any fall 27.9%; injurious fall 10.7%",
        "Participation 68.0%; strength \u22652/wk 37.7%",
        "Walking difficulty 6.4% \u2192 33.8% across burden"],
        C["any_fall"])
    _box(ax, 29 + bw + 4, y, bw, bh, "R2  Injury surveillance", [
        "NEISS 2019\u20132025, age \u226565",
        "30,681 candidate exercise injuries",
        "373 / 100,000 person-years; 24.2% admitted",
        "Narratives \u2192 schema-constrained extraction"],
        C["injurious_fall"])
    _box(ax, 29 + 2 * (bw + 4), y, bw, bh, "R3  Climate context", [
        "BRFSS 2021\u20132025 + NOAA nClimGrid",
        "Development n = 439,900 (48 states)",
        "Replication 2025 n = 96,125 (45 states)",
        "30-day anomaly vs local normal; interactions"],
        C["exercise"])

    # 第二层 R4, R5
    y2, bh2 = y2a, y2b - y2a
    _box(ax, 29, y2, 69, bh2, "R4  Neural risk stratification", [
        "TabM + piecewise-linear embeddings",
        "19 / 23 / 28 inputs; 5-fold state-grouped CV",
        "AUROC 0.707 (any) \u00b7 0.766 (recurrent) \u00b7 0.749 (injurious)",
        "+0.020 AUROC from function + health information",
        "Retrospective labels; relative research tier only"],
        C["recurrent_fall"])
    _box(ax, 29 + 69 + 11, y2, 75, bh2, "R5  Retrieval-augmented agent", [
        "Qwen2.5-3B + e5 retrieval (13 sources, 52 cards)",
        "Deterministic safety router (5 action levels)",
        "300 main / 120 challenge synthetic cases; 450 dialogues",
        "Action match 89.7% (router-driven); 6 reviewer files",
        "Higher personalization, lower readability"],
        C["Static guideline"])

    # 第三层 R6
    y3, bh3 = y3a, y3b - y3a
    _box(ax, 29, y3, 155, bh3, "R6  Risk-branch applicability in CHARLS 2018\u20132020 (n = 6,119; 1,365 follow-up falls)", [""],
         C["frozen"])
    sub_w = 47
    subs = [("Frozen transport", ["Source labels only; common-12 inputs", "AUROC 0.634 (0.615\u20130.651)", "Mean prediction 27.1% vs 22.3% observed", "Local threshold or recalibration: no gain"], C["frozen"]),
            ("Local updating", ["Target labels; nested community CV", "12 \u2192 50 \u2192 54 inputs:", "AUROC 0.635 \u2192 0.663 \u2192 0.695", "Algorithm swap (TabM \u2192 TabICLv2): +0.003"], C["updated"]),
            ("Resource-constrained use", ["Top 20% by score = 1,224 people", "Cases captured 31.3% \u2192 38.1%", "Enrichment 1.57\u00d7 \u2192 1.90\u00d7", "62% of fallers remain outside the top 20%"], P["grey_dark"])]
    for i, (t, lines, col) in enumerate(subs):
        x = 31.5 + i * (sub_w + 4.5)
        ax.add_patch(FancyBboxPatch((x, y3 + 2), sub_w, bh3 - 10.5, boxstyle="round,pad=0,rounding_size=1",
                                    fc="#FAFAFA", ec=col, lw=0.6, zorder=3))
        ax.text(x + 2, y3 + bh3 - 10.2, t, fontsize=FS["base"], fontweight="bold", color=col, va="top", zorder=4)
        ax.text(x + 2, y3 + bh3 - 14.0, "\n".join(lines), fontsize=FS["annot"] - 0.3, va="top", linespacing=1.35, zorder=4)
        if i < 2:
            _arrow(ax, (x + sub_w + 0.3, y3 + 10.5), (x + sub_w + 4.2, y3 + 10.5), color=P["grey_dark"])

    # 连接箭头
    _arrow(ax, (53, y1a), (53, y2b + 0.2), text="same source population", toff=(14, -4))
    _arrow(ax, (29 + bw + 4 + bw / 2, y1a), (140, y2b + 0.2), ls=(0, (2.5, 1.8)),
           text="aggregate evidence summaries\n(no person-level linkage)", tpos=0.45, toff=(22, -3.2))
    _arrow(ax, (29 + 2 * (bw + 4) + bw / 2, y1a), (158, y2b + 0.2), ls=(0, (2.5, 1.8)))
    _arrow(ax, (98.2, y2a + 13), (108.8, y2a + 13), text="research\ntier", toff=(0, 1.2))
    _arrow(ax, (53, y2a), (53, y3b + 0.2), text="frozen common inputs", toff=(15, -3.5))

    ax.text(W / 2 + 12, 2.6, "Each layer carries its own estimand and uncertainty; samples are never pooled across sources. "
            "Local updating in R6 is not back-filled into the frozen R5 prototype.",
            fontsize=FS["annot"], ha="center", va="bottom", color=P["grey_dark"])
    save(fig, "Fig1_framework")


# =============================================================================
#                              Figure 2  R1 人群画像
# =============================================================================
ACT_GROUPS = {
    "No exercise": ["No exercise"],
    "Walking": ["Walking"],
    "Gardening": ["Gardening"],
    "Cycling": ["Cycling / stationary cycling"],
    "Running": ["Running"],
    "Structured training*": ["Weights", "Calisthenics", "Aerobics", "Elliptical", "Yoga / Pilates / Tai Chi"],
    "Household": ["Household"],
    "Other activity": ["Other activity"],
}
ACT_COLORS = {"No exercise": P["grey_dark"], "Walking": C["any_fall"], "Gardening": C["exercise"],
              "Cycling": C["strength_ge2"], "Running": C["recurrent_fall"], "Structured training*": C["injurious_fall"],
              "Household": P["grey_light"], "Other activity": P["grey"]}
ACT_ORDER = ["Walking", "Running", "Gardening", "Cycling / stationary cycling", "Aerobics", "Calisthenics",
             "Elliptical", "Weights", "Yoga / Pilates / Tai Chi", "Household", "Other activity"]
ACT_SHORT = {"Cycling / stationary cycling": "Cycling / stationary", "Yoga / Pilates / Tai Chi": "Yoga / Pilates / tai chi"}


def fig2():
    fig, spec = new_fig("fig2")
    gs_top = fig.add_gridspec(1, 4, left=0.07, right=0.985, top=0.95, bottom=0.6, wspace=0.55,
                              width_ratios=[1, 1, 1.3, 0.42])
    gs_bot = fig.add_gridspec(1, 3, left=0.13, right=0.985, top=0.45, bottom=0.09, wspace=0.42,
                              width_ratios=[1, 0.85, 1.25])
    t02 = T("R1", "T02")
    xs = {"ALL": 0, "0": 1.25, "1": 2.25, "2+": 3.25}
    xt = ["All", "0", "1", "\u22652"]

    def series(var):
        d = t02[t02["variable"] == var].set_index("burden")
        d.index = d.index.astype(str)
        d = d.loc[list(xs.keys())]
        return d["estimate"].values * 100, d["lcl"].values * 100, d["ucl"].values * 100

    # (a) 跌倒与行走困难
    ax = fig.add_subplot(gs_top[0, 0]); panel(ax, "a", dx=-0.3)
    for var, key in [("fall", "any_fall"), ("injury_fall", "injurious_fall"), ("walk_difficulty", "walk_difficulty")]:
        y, lo, hi = series(var)
        xv = list(xs.values())
        dots_v(ax, xv[0], y[:1], lo[:1], hi[:1], C[key])
        dots_v(ax, xv[1:], y[1:], lo[1:], hi[1:], C[key], ls="-", label=LABELS[var])
        ax.text(xv[-1] + 0.12, y[-1], f"{y[-1]:.1f}", fontsize=FS["annot"], va="center", color=C[key])
    vline(ax, 0.62, ls=(0, (1, 1.5)))
    ax.set_xticks(list(xs.values())); ax.set_xticklabels(xt)
    ax.set_xlim(-0.4, 3.9); ax.set_ylim(0, 40)
    ax.set_xlabel("Reported chronic conditions (of 10)"); ax.set_ylabel("Survey-weighted proportion (%)")
    legend(ax, loc="upper left", bbox_to_anchor=(-0.02, 1.02), fontsize=FS["annot"])
    tidy(ax)

    # (b) 参与与力量训练
    ax = fig.add_subplot(gs_top[0, 1]); panel(ax, "b", dx=-0.3)
    for var in ["exercise", "strength_ge2"]:
        y, lo, hi = series(var)
        xv = list(xs.values())
        dots_v(ax, xv[0], y[:1], lo[:1], hi[:1], C[var])
        dots_v(ax, xv[1:], y[1:], lo[1:], hi[1:], C[var], ls="-", label=LABELS[var])
        ax.text(xv[-1] + 0.12, y[-1], f"{y[-1]:.1f}", fontsize=FS["annot"], va="center", color=C[var])
    vline(ax, 0.62, ls=(0, (1, 1.5)))
    ax.set_xticks(list(xs.values())); ax.set_xticklabels(xt)
    ax.set_xlim(-0.4, 3.9); ax.set_ylim(0, 100)
    ax.set_xlabel("Reported chronic conditions (of 10)"); ax.set_ylabel("Survey-weighted proportion (%)")
    legend(ax, loc="lower left", bbox_to_anchor=(-0.02, -0.02), fontsize=FS["annot"])
    tidy(ax)

    # (c) 活动构成堆叠条
    ax = fig.add_subplot(gs_top[0, 2]); panel(ax, "c", dx=-0.2)
    p01 = T("R1", "P01")
    p01["burden"] = p01["burden"].astype(str)
    strata = [("0", 0), ("0", 1), ("1", 0), ("1", 1), ("2+", 0), ("2+", 1)]
    xpos = [0, 0.8, 2.0, 2.8, 4.0, 4.8]
    bottoms = np.zeros(len(strata))
    for g, members in ACT_GROUPS.items():
        vals = []
        for b, wdiff in strata:
            d = p01[(p01["burden"] == b) & (p01["walk_difficulty"] == wdiff) & (p01["activity"].isin(members))]
            vals.append(d["proportion"].sum() * 100)
        vals = np.array(vals)
        ax.bar(xpos, vals, bottom=bottoms, width=0.7, color=ACT_COLORS[g], label=g, edgecolor="white", linewidth=0.5)
        for xi, v, b0 in zip(xpos, vals, bottoms):
            if v >= 9:
                ax.text(xi, b0 + v / 2, f"{v:.0f}", ha="center", va="center", fontsize=FS["annot"],
                        color="white" if g in ("No exercise", "Walking", "Gardening", "Other activity") else P["ink"])
        bottoms += vals
    ax.set_xticks(xpos); ax.set_xticklabels(["No", "Yes"] * 3)
    ax.set_xlabel("Walking difficulty")
    for xc, lab in zip([0.4, 2.4, 4.4], ["0 conditions", "1 condition", "\u22652 conditions"]):
        ax.text(xc, 102, lab, ha="center", va="bottom", fontsize=FS["base"])
    ax.set_ylim(0, 100); ax.set_ylabel("Share of primary activity (%)")
    ax.set_xlim(-0.5, 5.3)
    tidy(ax)
    axl = fig.add_subplot(gs_top[0, 3]); axl.axis("off")
    handles = [plt.Rectangle((0, 0), 1, 1, fc=ACT_COLORS[g], ec="none") for g in ACT_GROUPS]
    axl.legend(handles, list(ACT_GROUPS.keys()), loc="upper left", bbox_to_anchor=(-0.45, 1.0), fontsize=FS["annot"],
               frameon=False, handlelength=1.2, labelspacing=0.5)
    axl.text(-0.45, 0.3, "*weights, calisthenics,\n aerobics, elliptical,\n yoga/Pilates/tai chi", transform=axl.transAxes,
             fontsize=FS["annot"] - 0.5, va="top", ha="left", color=P["grey_dark"])

    # (d, e) 完整调整 PR 森林图
    p02 = T("R1", "P02")
    p02 = p02[p02["measure"] == "PR"]
    order = ACT_ORDER
    ypos = np.arange(len(order))[::-1]
    for j, (oc, key, letter) in enumerate([("fall", "any_fall", "d"), ("injury_fall", "injurious_fall", "e")]):
        ax = fig.add_subplot(gs_bot[0, j]); panel(ax, letter, dx=-0.5 if j == 0 else -0.14)
        d = p02[p02["outcome"] == oc].set_index("activity").loc[order]
        sig = (d["ucl"] < 1) | (d["lcl"] > 1)
        for yy, (act, row) in zip(ypos, d.iterrows()):
            col = C[key]
            dots_h(ax, yy, row["effect"], row["lcl"], row["ucl"], col, mfc=col if sig[act] else "white")
        vline(ax, 1, color=P["grey_dark"])
        ax.set_xscale("log"); ax.set_xlim(*spec["pr_xlim"])
        ax.set_xticks([0.25, 0.5, 1, 2]); ax.set_xticklabels(["0.25", "0.5", "1", "2"])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.tick_params(which="minor", length=0)
        ax.set_yticks(ypos)
        ax.set_yticklabels([ACT_SHORT.get(a, a) for a in order] if j == 0 else [])
        ax.set_ylim(-0.7, len(order) - 0.3)
        ax.set_xlabel(f"Prevalence ratio vs no exercise\n({LABELS[oc].lower()}; fully adjusted, 95% CI)")
        ax.set_title(f"{LABELS[oc]} (n = {int(d['n'].iloc[0]):,})", fontsize=FS["annot"], loc="left", pad=3)
        if j == 1:
            legend(ax, [lh(P["grey_dark"]), lh(P["grey_dark"], mfc="white")], ["95% CI excludes 1", "95% CI includes 1"],
                   loc="lower left", fontsize=FS["annot"] - 0.5, bbox_to_anchor=(-0.02, -0.02))
        tidy(ax)
    # (f) 粗率：活动别跌倒比例
    ax = fig.add_subplot(gs_bot[0, 2]); panel(ax, "f", dx=-0.36)
    t04 = T("R1", "T04")
    for oc, key in [("fall", "any_fall"), ("injury_fall", "injurious_fall")]:
        d = t04[t04["outcome"] == oc].set_index("activity").loc[["No exercise"] + order]
        yy = np.arange(len(d))[::-1]
        dots_h(ax, yy + (0.18 if oc == "fall" else -0.18), d["prevalence"] * 100, d["lcl"] * 100, d["ucl"] * 100,
               C[key], label=LABELS[oc])
    ax.set_yticks(np.arange(len(order) + 1)[::-1])
    ax.set_yticklabels(["No exercise (ref.)"] + [ACT_SHORT.get(a, a) for a in order])
    ax.set_xlabel("Unadjusted 12-month prevalence (%)")
    ax.set_xlim(0, 50); ax.set_ylim(-0.7, len(order) + 0.7)
    legend(ax, loc="center right", fontsize=FS["annot"])
    tidy(ax)
    save(fig, "Fig2_population_needs")


# =============================================================================
#                              Figure 3  R2 损伤监测
# =============================================================================
SCENE_SHORT = {"Walking / running": "Walking / running", "Other exercise / dance": "Other exercise / dance",
               "Winter / skating sports": "Winter / skating", "Ball / racket sports": "Ball / racket sports",
               "Exercise equipment": "Exercise equipment", "Water sports": "Water sports"}


def fig3():
    fig, spec = new_fig("fig3")
    gs = fig.add_gridspec(2, 3, left=0.12, right=0.985, top=0.95, bottom=0.095, wspace=0.5, hspace=0.62,
                          width_ratios=[1.1, 1, 1])

    # (a) 标准化率时间趋势
    ax = fig.add_subplot(gs[0, 0]); panel(ax, "a", dx=-0.26)
    t04 = T("R2", "T04"); d = t04[t04["scene"] == "All"]
    ax.fill_between(d["year"], d["lcl"], d["ucl"], color=C["injurious_fall"], alpha=CONFIG["band_alpha"], lw=0,
                    label="95% CI (design-based)")
    ax.plot(d["year"], d["standardized_rate100k"], color=C["injurious_fall"], marker="o", label="Age–sex standardized rate")
    for yr, v in zip(d["year"], d["standardized_rate100k"]):
        if yr in (2019, 2025):
            ax.text(yr, v + 28, f"{v:.0f}", ha="center", fontsize=FS["annot"], color=C["injurious_fall"])
    ax.set_ylim(0, 720); ax.set_xticks(range(2019, 2026, 2))
    ax.set_xlabel("Year"); ax.set_ylabel("ED injuries per 100,000, age ≥65")
    legend(ax, loc="upper left", bbox_to_anchor=(-0.02, 1.04), fontsize=FS["annot"])
    t05 = T("R2", "T05"); r = t05[(t05["scene"] == "All") & (~t05["exclude2020"])].iloc[0]
    ax.text(0.98, 0.04, f"Annual change {r['annual_change_pct']:.1f}%\n(95% CI {r['lcl']:.1f} to {r['ucl']:.1f})",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=FS["annot"], color=P["grey_dark"])
    tidy(ax)

    # (b) 定义敏感性：原始病例数
    ax = fig.add_subplot(gs[0, 1]); panel(ax, "b", dx=-0.3)
    t01 = T("R2", "T01")
    for key in ["union", "keyword", "legacy", "primary"]:
        lw = LW["data"] * (1.6 if key == "primary" else 1)
        ax.plot(t01["year"], t01[key] / 1000, color=C[key], lw=lw, marker="o", ms=CONFIG["marker_size"] * (1 if key == "primary" else 0.75))
        dy = {"legacy": 0.45, "primary": -0.45}.get(key, 0)
        ax.text(2025.15, t01[key].iloc[-1] / 1000 + dy, LABELS[key], fontsize=FS["annot"], va="center", color=C[key])
    ax.set_xlim(2018.7, 2027.2); ax.set_ylim(0, 18); ax.set_xticks(range(2019, 2026, 2))
    ax.set_xlabel("Year"); ax.set_ylabel("Raw NEISS cases (thousands)")
    ax.text(0.02, 0.97, "Definitions overlap;\ncounts are not additive", transform=ax.transAxes, fontsize=FS["annot"],
            va="top", color=P["grey_dark"])
    tidy(ax)

    # (c) 年变化森林图
    ax = fig.add_subplot(gs[0, 2]); panel(ax, "c", dx=-0.42)
    scenes = ["All", "Exercise equipment", "Other exercise / dance", "Water sports", "Other sports", "Cycling", "Walking / running"]
    yy = np.arange(len(scenes))[::-1]
    for excl, mfc, off, lab in [(False, None, 0.17, "All years (2019–2025)"), (True, "white", -0.17, "Excluding 2020")]:
        d = t05[t05["exclude2020"] == excl].set_index("scene").loc[scenes]
        dots_h(ax, yy + off, d["annual_change_pct"], d["lcl"], d["ucl"], C["injurious_fall"], mfc=mfc, label=lab)
    vline(ax, 0, color=P["grey_dark"])
    ax.set_yticks(yy); ax.set_yticklabels([SCENE_SHORT.get(s, s) for s in scenes])
    ax.set_xlim(-22, 45); ax.set_xlabel("Annual change in standardized rate\n(%, 95% CI)")
    legend(ax, loc="upper right", fontsize=FS["annot"])
    tidy(ax)

    # (d) 合并期场景人口率
    p01 = T("R2", "P01"); p01 = p01[p01["scene"] != "All"].copy()
    p01["rate_sort"] = p01["rate100k"].fillna(-1)
    p01 = p01.sort_values("rate_sort", ascending=False)
    sc_order = list(p01["scene"])
    yy = np.arange(len(sc_order))[::-1]
    ax = fig.add_subplot(gs[1, 0]); panel(ax, "d", dx=-0.26)
    for y0, (_, row) in zip(yy, p01.iterrows()):
        if row["suppressed"]:
            ax.text(1.5, y0, f"suppressed (n = {int(row['n_raw']):,}; CV > 0.33)", fontsize=FS["annot"], va="center",
                    color=P["grey"], style="italic")
            continue
        ax.plot([0, row["rate100k"]], [y0, y0], color=P["grey_light"], lw=LW["ci"], zorder=1)
        dots_h(ax, y0, row["rate100k"], row["lcl"], row["ucl"], C["injurious_fall"])
        ax.text(row["ucl"] + 3, y0, f"{row['rate100k']:.1f}", fontsize=FS["annot"], va="center", color=P["grey_dark"])
    ax.set_yticks(yy); ax.set_yticklabels([SCENE_SHORT.get(s, s) for s in sc_order])
    ax.set_xlim(0, 160); ax.set_xlabel("Pooled rate per 100,000 person-years (95% CI)")
    ax.set_ylim(-1.0, len(sc_order) - 0.4)
    tidy(ax)

    # (e) 后果比例 ×3
    t03 = T("R2", "T03"); t03 = t03[(t03["definition"] == "primary") & (t03["scene"] != "All")]
    for j, ep in enumerate(["hospitalized", "head", "hip_region"]):
        pos = gs[1, 1] if j == 0 else gs[1, 2]
        if j == 0:
            ax_e = fig.add_subplot(gs[1, 1]); panel(ax_e, "e", dx=-0.3)
            ax = ax_e
        elif j == 1:
            ax_f = fig.add_subplot(gs[1, 2]); panel(ax_f, "f", dx=-0.3)
            ax = ax_f
        else:
            ax = ax_f
        d = t03[t03["endpoint"] == ep].set_index("scene").reindex(sc_order)
        off = 0 if j == 0 else (0.18 if j == 1 else -0.18)
        for y0, (sc, row) in zip(yy, d.iterrows()):
            if pd.isna(row["estimate"]):
                if j == 0:
                    ax.text(0.5, y0, "suppressed", fontsize=FS["annot"], va="center", color=P["grey"], style="italic")
                continue
            dots_h(ax, y0 + off, row["estimate"] * 100, row["lcl"] * 100, row["ucl"] * 100, C[ep],
                   label=LABELS[ep] if y0 == yy[0] else None)
        ax.set_yticks(yy); ax.set_yticklabels([] if j > 0 else [SCENE_SHORT.get(s, s) for s in sc_order])
    ax_e.set_xlim(0, 45); ax_e.set_xlabel("Hospital admission or transfer (%, 95% CI)")
    ax_e.axvline(24.2, color=C["hospitalized"], lw=LW["ref"], ls=(0, (3, 2)), zorder=1)
    ax_e.text(24.8, yy[0] + 0.5, "all scenes 24.2%", fontsize=FS["annot"], color=C["hospitalized"], va="bottom")
    ax_f.set_xlim(0, 60); ax_f.set_xlabel("Body-region proxy (%, 95% CI)")
    ax_f.set_yticks(yy); ax_f.set_yticklabels([SCENE_SHORT.get(s, s) for s in sc_order])
    legend(ax_f, loc="upper right", fontsize=FS["annot"])
    ax_e.set_ylim(-1.0, len(sc_order) - 0.4); ax_f.set_ylim(-1.0, len(sc_order) - 0.4)
    tidy(ax_e); tidy(ax_f)
    save(fig, "Fig3_injury_surveillance")


# =============================================================================
#                              Figure 4  R3 气候情境
# =============================================================================
def fig4():
    fig, spec = new_fig("fig4")
    gs = fig.add_gridspec(2, 3, left=0.075, right=0.985, top=0.955, bottom=0.42, wspace=0.42, hspace=0.55)
    gs_bot = fig.add_gridspec(1, 2, left=0.33, right=0.985, top=0.3, bottom=0.07, wspace=0.55, width_ratios=[1.25, 1])
    t13 = T("R3", "T13"); t05 = T("R3", "T05")
    t13 = t13[t13["exposure"] == "relative"]; t05 = t05[t05["exposure"] == "relative"]
    phases = [("development", "2021–2024 development"), ("replication2025", "2025 replication")]
    groups = ["Cooler", "Intermediate", "Warmer"]
    letters = "abcdef"
    k = 0
    for i, (ph, phlab) in enumerate(phases):
        for j, g in enumerate(groups):
            ax = fig.add_subplot(gs[i, j]); panel(ax, letters[k], dx=-0.28 if j == 0 else -0.2); k += 1
            d = t13[(t13["phase"] == ph) & (t13["climate_group"] == g)].sort_values("value")
            ax.fill_between(d["value"], d["lcl"], d["ucl"], color=C[g], alpha=CONFIG["band_alpha"], lw=0)
            ax.plot(d["value"], d["OR"], color=C[g], lw=LW["data"] * 1.3)
            hline(ax, 1, color=P["grey_dark"]); vline(ax, 0, ls=(0, (1, 1.5)))
            c = t05[(t05["phase"] == ph) & (t05["climate_group"] == g)]
            for _, r in c.iterrows():
                if not r["supported"]:
                    ax.text(r["value"], spec["or_ylim"][0] * 1.04, "no\nsupport", ha="center", va="bottom",
                            fontsize=FS["annot"] - 0.5, color=P["grey"], style="italic")
                    continue
                ax.plot(r["value"], r["OR"], "o", color=C[g], ms=CONFIG["marker_size"] + 0.5, mec="white", mew=0.5, zorder=4)
                txt = f"{r['OR']:.2f}\nq = {r['q_BH_within_exposure_family']:.3f}"
                dy = 1.09 if r["OR"] >= 1 else 0.92
                ax.text(r["value"], r["OR"] * dy, txt, ha="center", va="bottom" if r["OR"] >= 1 else "top",
                        fontsize=FS["annot"], color=C[g], fontweight="bold" if r["q_BH_within_exposure_family"] < 0.05 else "normal")
            ax.set_yscale("log"); ax.set_ylim(*spec["or_ylim"])
            ax.set_yticks([0.5, 0.7, 1.0, 1.4]); ax.set_yticklabels(["0.5", "0.7", "1.0", "1.4"])
            ax.set_xlim(-3.2, 4.8)
            ax.set_title(f"{g} states · {phlab}", fontsize=FS["base"], loc="left", pad=3)
            if j == 0:
                ax.set_ylabel("OR for exercise participation")
            if i == 1:
                ax.set_xlabel("30-day anomaly vs local normal (°C)")
            tidy(ax)

    # (g) 正式交互检验
    ax = fig.add_subplot(gs_bot[0, 0]); panel(ax, "g", dx=-0.62)
    t06 = T("R3", "T06").copy()
    lab = {"relative": "anomaly", "absolute": "absolute temperature", "climate": "climate background",
           "burden": "disease burden", "walking": "walking difficulty"}
    phl = {"development": "Development 2021–24", "replication2025": "Replication 2025", "2023_same_respondents": "2023 activity"}
    outc = {"activity2023_exercise": "participation", "activity2023_primary_active_type": "activity-type proxy",
            "activity2023_strength_ge2": "strength ≥2/wk"}
    names = []
    for _, r in t06.iterrows():
        extra = f" ({outc[r['model']]})" if r["model"] in outc else (" (vulnerability model)" if "vulnerability" in r["model"] else "")
        names.append(f"{phl[r['phase']]}: {lab[r['exposure']]} × {lab[r['modifier']]}{extra}")
    yy = np.arange(len(t06))[::-1]
    for y0, (_, r) in zip(yy, t06.iterrows()):
        col = C["Warmer"] if r["q_BH"] < 0.05 else P["grey"]
        ax.plot([r["q_BH"], r["p"]], [y0, y0], color=P["grey_light"], lw=LW["ci"], zorder=1)
        ax.plot(r["p"], y0, marker="o", ms=CONFIG["marker_size"] * 0.8, color=col, mfc="white", mec=col, mew=0.6, zorder=3)
        ax.plot(r["q_BH"], y0, marker="o", ms=CONFIG["marker_size"], color=col, zorder=4)
    vline(ax, 0.05, color=P["grey_dark"])
    ax.set_xscale("log"); ax.set_xlim(0.002, 1.3)
    ax.set_xticks([0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1]); ax.set_xticklabels(["0.002", "0.005", "0.01", "0.02", "0.05", "0.1", "0.2", "0.5", "1"])
    ax.set_yticks(yy); ax.set_yticklabels(names, fontsize=FS["annot"])
    ax.set_xlabel("Joint Wald/F test: nominal P (open) and BH q (filled), log scale")
    ax.text(0.052, yy[0] + 0.6, "q = 0.05", fontsize=FS["annot"], color=P["grey_dark"], va="bottom")
    legend(ax, [lh(C["Warmer"]), lh(P["grey"])], ["q < 0.05", "q ≥ 0.05"], loc="upper right", fontsize=FS["annot"])
    tidy(ax)

    # (h) 活动概率变化
    ax = fig.add_subplot(gs_bot[0, 1]); panel(ax, "h", dx=-0.42)
    t07 = T("R3", "T07")
    rows = [("Cooler", -2), ("Cooler", 2), ("Intermediate", 2), ("Warmer", -2), ("Warmer", 2)]
    yy = np.arange(len(rows))[::-1]
    series = [("exercise", C["exercise"], 0.22), ("primary_active_type", C["any_fall"], 0), ("strength_ge2", C["strength_ge2"], -0.22)]
    for oc, col, off in series:
        for y0, (g, a) in zip(yy, rows):
            r = t07[(t07["outcome"] == oc) & (t07["climate_group"] == g) & (t07["comparison_anomaly_C"] == a)].iloc[0]
            dots_h(ax, y0 + off, r["change_pp"], r["lcl_pp"], r["ucl_pp"], col, label=LABELS[oc] if y0 == yy[0] else None)
    vline(ax, 0, color=P["grey_dark"])
    ax.set_yticks(yy); ax.set_yticklabels([f"{g}, {a:+d} °C" for g, a in rows])
    ax.set_xlim(-18, 18); ax.set_xlabel("Change in standardized probability\nvs 0 °C anomaly (pp, 95% CI)")
    legend(ax, loc="lower left", fontsize=FS["annot"] - 0.5, bbox_to_anchor=(-0.02, 1.0))
    tidy(ax)
    save(fig, "Fig4_climate_context")


# =============================================================================
#                              Figure 5  R4 源人群模型
# =============================================================================
OUTC = ["any_fall", "recurrent_fall", "injurious_fall"]
FEATS = ["clinical_detail", "function23", "extended28"]


def fig5():
    fig, spec = new_fig("fig5")
    gs = fig.add_gridspec(2, 3, left=0.1, right=0.985, top=0.94, bottom=0.09, wspace=0.5, hspace=0.6,
                          width_ratios=[1.15, 1, 1])
    t02 = T("R4", "T02"); t02 = t02[(t02["population"] == "age65plus") & (t02["variant"] == "Raw")]
    t03 = T("R4", "T03")
    yy = np.arange(len(OUTC))[::-1]

    # (a) AUROC
    ax = fig.add_subplot(gs[0, 0]); panel(ax, "a", dx=-0.36)
    for fs_, off in zip(FEATS, [0.25, 0, -0.25]):
        d = t02[t02["feature_set"] == fs_].set_index("outcome").loc[OUTC]
        dots_h(ax, yy + off, d["AUROC"], d["AUROC_lcl"], d["AUROC_ucl"], C[fs_], label=LABELS[fs_])
        for y0, (_, r) in zip(yy, d.iterrows()):
            if fs_ == "extended28":
                ax.text(r["AUROC_ucl"] + 0.004, y0 + off, f"{r['AUROC']:.3f}", fontsize=FS["annot"], va="center", color=C[fs_])
    ax.set_yticks(yy); ax.set_yticklabels([LABELS[o] for o in OUTC]); ax.set_ylim(-0.5, 3.1)
    ax.set_xlim(0.66, 0.80); ax.set_xlabel("State-grouped out-of-fold AUROC (95% CI)")
    legend(ax, loc="upper right", fontsize=FS["annot"])
    tidy(ax)

    # (b) ΔAUROC
    ax = fig.add_subplot(gs[0, 1]); panel(ax, "b", dx=-0.22)
    for fs_, off, lab in [("function23", 0.18, "23 − 19"), ("extended28", -0.18, "28 − 19")]:
        d = t03[t03["candidate"] == fs_].set_index("outcome").loc[OUTC]
        dots_h(ax, yy + off, d["delta_AUROC"], d["delta_AUROC_lcl"], d["delta_AUROC_ucl"], C[fs_], label=lab)
    vline(ax, 0, color=P["grey_dark"])
    ax.set_yticks(yy); ax.set_yticklabels([]); ax.set_ylim(-0.5, 3.1)
    ax.set_xlim(-0.002, 0.03); ax.set_xlabel("Paired ΔAUROC (same subjects, 95% CI)")
    legend(ax, loc="upper left", fontsize=FS["annot"], bbox_to_anchor=(0.08, 1.0))
    tidy(ax)

    # (c) 灵敏度 @ 校准特异度 80%
    ax = fig.add_subplot(gs[0, 2]); panel(ax, "c", dx=-0.3)
    for fs_, off in zip(FEATS, [0.25, 0, -0.25]):
        d = t02[t02["feature_set"] == fs_].set_index("outcome").loc[OUTC]
        ax.barh(yy + off, d["sensitivity_at_calibration_specificity80"] * 100, height=0.23, color=C[fs_], label=LABELS[fs_])
        for y0, v in zip(yy, d["sensitivity_at_calibration_specificity80"] * 100):
            ax.text(v + 0.8, y0 + off, f"{v:.1f}", fontsize=FS["annot"], va="center", color=P["grey_dark"])
    ax.set_yticks(yy); ax.set_yticklabels([]); ax.set_ylim(-0.5, 3.1)
    ax.set_xlim(0, 75); ax.set_xlabel("Sensitivity at calibration-state\ntarget specificity 80% (%)")
    tidy(ax)

    # (d) 校准（28项）
    ax = fig.add_subplot(gs[1, 0]); panel(ax, "d", dx=-0.42)
    t05 = T("R4", "T05"); t05 = t05[(t05["population"] == "age65plus") & (t05["variant"] == "Raw") & (t05["feature_set"] == "extended28")]
    ax.plot([0, 0.7], [0, 0.7], color=P["ref"], lw=LW["ref"], ls=(0, (3, 2)))
    for oc in OUTC:
        d = t05[t05["outcome"] == oc]
        ax.plot(d["predicted"] * 100, d["observed"] * 100, marker="o", ms=2.4, color=C[oc], label=LABELS[oc], lw=LW["ci"])
    ax.set_xlim(0, 70); ax.set_ylim(0, 70)
    ax.set_xlabel("Mean predicted probability (%), deciles"); ax.set_ylabel("Observed weighted proportion (%)")
    ax.set_aspect("equal")
    legend(ax, loc="upper left", fontsize=FS["annot"])
    ax.text(0.98, 0.03, "28 inputs, raw scores\ncalibration slope 1.00–1.02", transform=ax.transAxes, ha="right",
            va="bottom", fontsize=FS["annot"], color=P["grey_dark"])
    tidy(ax)

    # (e) 亚组：19 → 28 哑铃
    ax = fig.add_subplot(gs[1, 1:]); panel(ax, "e", dx=-0.1)
    t04 = T("R4", "T04"); t04 = t04[(t04["population"] == "age65plus") & (t04["variant"] == "Raw") & (t04["outcome"] == "any_fall")]
    rows = [("age_group", "65–69"), ("age_group", "70–74"), ("age_group", "75–79"), ("age_group", "80+"),
            ("sex", "Female"), ("sex", "Male")]
    rows = [(g, l) for g, l in rows if ((t04["group"] == g) & (t04["level"] == l)).any()]
    xx = np.arange(len(rows))
    for i, (g, l) in enumerate(rows):
        a = t04[(t04["group"] == g) & (t04["level"] == l) & (t04["feature_set"] == "clinical_detail")].iloc[0]
        b = t04[(t04["group"] == g) & (t04["level"] == l) & (t04["feature_set"] == "extended28")].iloc[0]
        ax.plot([i, i], [a["AUROC"], b["AUROC"]], color=P["grey_light"], lw=LW["data"], zorder=1)
        ax.plot(i, a["AUROC"], "o", color=C["clinical_detail"], zorder=3)
        ax.plot(i, b["AUROC"], "o", color=C["extended28"], zorder=3)
        ax.text(i + 0.1, b["AUROC"] + 0.003, f"{b['AUROC']:.3f}", fontsize=FS["annot"], color=C["extended28"])
        ax.text(i, 0.642, f"n = {int(b['n']):,}", fontsize=FS["annot"] - 0.5, ha="center", color=P["grey"])
    ax.set_xticks(xx); ax.set_xticklabels([l for _, l in rows])
    ax.set_ylim(0.64, 0.74); ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.set_ylabel("AUROC, any fall"); ax.set_xlabel("Source-domain subgroup (point estimates; no subgroup CI in source tables)")
    legend(ax, [lh(C["clinical_detail"]), lh(C["extended28"])], ["19 inputs", "28 inputs"], loc="upper right", ncol=2, fontsize=FS["annot"])
    ax.axvline(3.5, color=P["grey_light"], lw=LW["ref"])
    tidy(ax)
    save(fig, "Fig5_source_model")


# =============================================================================
#                              Figure 6  R5 智能体
# =============================================================================
SYS_ORDER = ["Base LLM", "RAG only", "Agent without router", "Agent without R4", "Agent without R3", "Full agent", "Static guideline"]
SYS_SHORT = {"Agent without router": "Agent − safety router", "Agent without R4": "Agent − R4 tier",
             "Agent without R3": "Agent − R3 context", "RAG only": "Retrieval only"}
DIMS = ["safety", "guideline_consistency", "personalization", "actionability", "accessibility"]
THREE = ["Base LLM", "Static guideline", "Full agent"]


def _dumbbell(ax, t01, metric, xlabel, letter, ylabels=True, xfig=None):
    panel(ax, letter, xfig=xfig) if xfig is not None else panel(ax, letter, dx=-0.12)
    yy = np.arange(len(SYS_ORDER))[::-1]
    for y0, s in zip(yy, SYS_ORDER):
        raw = t01[(t01["system"] == s) & (t01["version"] == "Raw model")][metric].iloc[0] * 100
        fin = t01[(t01["system"] == s) & (t01["version"] == "Final system")][metric].iloc[0] * 100
        col = C[s]
        if abs(fin - raw) > 0.05:
            ax.annotate("", xy=(fin, y0), xytext=(raw, y0), arrowprops=dict(arrowstyle="-|>", color=col, lw=LW["data"], mutation_scale=6), zorder=2)
            ax.plot(raw, y0, "o", color=col, mfc="white", mec=col, mew=0.7, zorder=3)
            ax.text(raw - 2.5, y0, f"{raw:.1f}", fontsize=FS["annot"], va="center", ha="right", color=col)
        ax.plot(fin, y0, "o", color=col, zorder=4)
        ax.text(fin + 2.5, y0 + 0.28, f"{fin:.1f}", fontsize=FS["annot"], va="bottom", ha="right" if fin > 90 else "left", color=col)
    ax.set_yticks(yy); ax.set_yticklabels([SYS_SHORT.get(s, s) for s in SYS_ORDER] if ylabels else [])
    ax.set_xlim(0, 105); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xlabel(xlabel)
    tidy(ax)


R6_MODELS = ["Frozen12_original", "Local12_TabM", "Transfer12_TabM", "Enriched_NoHistory_TabM",
             "Enriched_History_TabM", "Enriched_History_TabICLv2", "Nested_selected"]


def _r6_color(m):
    return C["frozen"] if m.startswith("Frozen12") else C["updated"]


def fig7():
    fig, spec = new_fig("fig7")
    gs_top = fig.add_gridspec(1, 3, left=0.24, right=0.985, top=0.94, bottom=0.6, wspace=0.12, width_ratios=[1.1, 0.95, 0.85])
    gs_bot = fig.add_gridspec(1, 2, left=0.24, right=0.985, top=0.44, bottom=0.085, wspace=0.42, width_ratios=[1.15, 1])
    t02 = T("R6", "T02").set_index("model")
    t12 = T("R6", "T12"); t12 = t12[t12["reference"] == "Frozen12_original"].set_index("candidate")

    # (a) AUROC 森林 + Δ
    ax = fig.add_subplot(gs_top[0, 0]); panel(ax, "a", xfig=0.01)
    yy = np.arange(len(R6_MODELS))[::-1]
    tr = matplotlib.transforms.blended_transform_factory(ax.transAxes, ax.transData)
    for y0, m in zip(yy, R6_MODELS):
        r = t02.loc[m]
        dots_h(ax, y0, r["AUROC"], r["AUROC_lcl"], r["AUROC_ucl"], _r6_color(m))
        txt = f"{r['AUROC']:.3f} ({r['AUROC_lcl']:.3f}–{r['AUROC_ucl']:.3f})"
        if m in t12.index:
            dd = t12.loc[m]
            txt += f"    Δ {dd['delta_AUROC']:+.3f} ({dd['delta_AUROC_lcl']:+.3f} to {dd['delta_AUROC_ucl']:+.3f})"
        else:
            txt += "    reference"
        ax.text(1.03, y0, txt, fontsize=FS["annot"], va="center", color=P["grey_dark"], transform=tr)
    ax.text(1.03, len(R6_MODELS) - 0.45, "AUROC (95% CI)          paired Δ vs frozen", fontsize=FS["annot"], va="bottom",
            color=P["ink"], transform=tr, fontweight="bold")
    vline(ax, t02.loc["Frozen12_original", "AUROC"], color=C["frozen"], ls=(0, (1, 1.5)))
    ax.set_yticks(yy); ax.set_yticklabels([LABELS[m] for m in R6_MODELS])
    ax.set_xlim(0.60, 0.73); ax.set_xticks([0.60, 0.64, 0.68, 0.72]); ax.set_ylim(-0.6, len(R6_MODELS) - 0.4)
    ax.set_xlabel("AUROC in CHARLS (95% community-bootstrap CI)")
    ax.axhline(5.5, color=P["grey_light"], lw=LW["ref"]); ax.axhline(3.5, color=P["grey_light"], lw=LW["ref"])
    legend(ax, [lh(C["frozen"]), lh(C["updated"])], ["Frozen source model (source labels only)", "Local updating (target labels, nested community CV)"],
           loc="lower left", fontsize=FS["annot"] - 0.5, bbox_to_anchor=(-0.02, 1.0))
    tidy(ax)

    # (b) 校准曲线
    ax = fig.add_subplot(gs_top[0, 2]); panel(ax, "b", xfig=0.76)
    t10 = T("R6", "T10")
    ax.plot([0, 60], [0, 60], color=P["ref"], lw=LW["ref"], ls=(0, (3, 2)))
    for m, lab in [("Frozen12_original", "Frozen source"), ("Nested_selected", "Local update")]:
        d = t10[t10["model"] == m].sort_values("predicted")
        ax.fill_between(d["predicted"] * 100, d["lcl"] * 100, d["ucl"] * 100, color=_r6_color(m), alpha=CONFIG["band_alpha"], lw=0)
        ax.plot(d["predicted"] * 100, d["observed"] * 100, color=_r6_color(m), label=lab)
    hline(ax, 22.3, ls=(0, (1, 1.5)))
    ax.text(58, 23.2, "observed 22.3%", fontsize=FS["annot"] - 0.5, ha="right", color=P["grey_dark"])
    ax.set_xlim(0, 60); ax.set_ylim(0, 60); ax.set_aspect("equal")
    ax.set_xlabel("Predicted probability (%)"); ax.set_ylabel("Observed proportion (%)")
    legend(ax, loc="upper left", fontsize=FS["annot"])
    tidy(ax)

    # (c) 操作点（长标签，放左侧）
    ax = fig.add_subplot(gs_bot[0, 0]); panel(ax, "c", xfig=0.01)
    t09 = T("R6", "T09"); t09 = t09[t09["operating_point"] == "Calibration_specificity80"]
    ms_ = ["Frozen12_original", "Frozen12_target_threshold", "Local12_TabM", "Enriched_NoHistory_TabM", "Enriched_History_TabM", "Nested_selected"]
    ms_ = [m for m in ms_ if m in set(t09["model"])]
    yy = np.arange(len(ms_))[::-1]
    for met, col, off, lab in [("sensitivity", C["injurious_fall"], 0.25, "Sensitivity"), ("specificity", P["grey"], 0, "Specificity"),
                               ("PPV", C["recurrent_fall"], -0.25, "PPV")]:
        for y0, m in zip(yy, ms_):
            r = t09[t09["model"] == m].iloc[0]
            dots_h(ax, y0 + off, r[met] * 100, r[met + "_lcl"] * 100, r[met + "_ucl"] * 100, col, label=lab if y0 == yy[0] else None)
            if met == "sensitivity":
                ax.text(r[met + "_ucl"] * 100 + 1, y0 + off, f"{r[met] * 100:.1f}", fontsize=FS["annot"], va="center", color=col)
    vline(ax, 80, ls=(0, (1, 1.5)))
    ax.set_yticks(yy); ax.set_yticklabels([LABELS[m] for m in ms_])
    ax.set_xlim(15, 95); ax.set_ylim(-0.6, len(ms_) - 0.4)
    ax.set_xlabel("Outer-test value at calibration-community\ntarget specificity 80% (%)")
    legend(ax, loc="lower left", fontsize=FS["annot"], ncol=3, bbox_to_anchor=(0, 1.0))
    tidy(ax)

    # (d) 亚组哑铃
    ax = fig.add_subplot(gs_bot[0, 1]); panel(ax, "d", dx=-0.3)
    t03 = T("R6", "T03")
    rows = [("sex", "Female", "Women"), ("sex", "Male", "Men"), ("age_group", "65-74", "Age 65–74"), ("age_group", "75+", "Age ≥75"),
            ("baseline_fall", 0.0, "No prior fall"), ("baseline_fall", 1.0, "Prior fall")]
    yy = np.arange(len(rows))[::-1]
    for y0, (g, l, lab) in zip(yy, rows):
        a = t03[(t03["model"] == "Frozen12_original") & (t03["group"] == g) & (t03["level"].astype(str) == str(l))].iloc[0]
        b = t03[(t03["model"] == "Nested_selected") & (t03["group"] == g) & (t03["level"].astype(str) == str(l))].iloc[0]
        ax.plot([a["AUROC"], b["AUROC"]], [y0, y0], color=P["grey_light"], lw=LW["data"], zorder=1)
        dots_h(ax, y0 + 0.14, a["AUROC"], a["AUROC_lcl"], a["AUROC_ucl"], C["frozen"])
        dots_h(ax, y0 - 0.14, b["AUROC"], b["AUROC_lcl"], b["AUROC_ucl"], C["updated"])
        ax.text(0.795, y0, f"n = {int(a['n']):,}", fontsize=FS["annot"] - 0.5, va="center", ha="right", color=P["grey"])
    ax.set_yticks(yy); ax.set_yticklabels([r[2] for r in rows])
    ax.set_xlim(0.53, 0.80); ax.set_xticks([0.55, 0.60, 0.65, 0.70, 0.75]); ax.set_xlabel("AUROC (95% CI)")
    ax.set_ylim(-0.6, len(rows) - 0.4)
    legend(ax, [lh(C["frozen"]), lh(C["updated"])], ["Frozen source", "Local update"], loc="lower left", fontsize=FS["annot"], ncol=2, bbox_to_anchor=(0, 1.0))
    tidy(ax)
    save(fig, "Fig7_transport_update")


# =============================================================================
#                              Figure 8  R6 资源约束
# =============================================================================
def fig8():
    fig, spec = new_fig("fig8")
    gs = fig.add_gridspec(2, 2, left=0.1, right=0.98, top=0.95, bottom=0.1, wspace=0.42, hspace=0.6)
    t04 = T("R6", "T04"); t05 = T("R6", "T05"); t06 = T("R6", "T06")
    mods = [("Frozen12_original", "Frozen source (external transport)"), ("Nested_selected", "Local update (nested community CV)")]

    ax = fig.add_subplot(gs[0, 0]); panel(ax, "a", dx=-0.25)
    ax.plot([0, 55], [0, 55], color=C["random"], lw=LW["ref"], ls=(0, (3, 2)), label="Random selection")
    for m, lab in mods:
        d = t04[t04["model"] == m].sort_values("nominal_selected_fraction")
        x = d["nominal_selected_fraction"] * 100
        ax.fill_between(x, d["case_capture_lcl"] * 100, d["case_capture_ucl"] * 100, color=_r6_color(m), alpha=CONFIG["band_alpha"], lw=0)
        ax.plot(x, d["case_capture"] * 100, marker="o", color=_r6_color(m), label=lab)
        r20 = d[d["nominal_selected_fraction"] == 0.2].iloc[0]
        ax.annotate(f"{r20['case_capture'] * 100:.1f}%", (20, r20["case_capture"] * 100),
                    xytext=(7, -9) if m.startswith("Frozen") else (-6, 7), textcoords="offset points",
                    fontsize=FS["annot"], color=_r6_color(m), va="center", ha="left" if m.startswith("Frozen") else "right")
    vline(ax, 20, ls=(0, (1, 1.5)))
    ax.set_xlim(0, 55); ax.set_ylim(0, 80)
    ax.set_xlabel("Population selected for assessment (%)"); ax.set_ylabel("Follow-up fall cases captured (%)")
    legend(ax, loc="upper left", fontsize=FS["annot"])
    tidy(ax)

    ax = fig.add_subplot(gs[0, 1]); panel(ax, "b", dx=-0.25)
    for m, lab in mods:
        d = t04[t04["model"] == m].sort_values("nominal_selected_fraction")
        x = d["nominal_selected_fraction"] * 100
        ax.fill_between(x, d["PPV_lcl"] * 100, d["PPV_ucl"] * 100, color=_r6_color(m), alpha=CONFIG["band_alpha"], lw=0)
        ax.plot(x, d["PPV"] * 100, marker="o", color=_r6_color(m), label=lab)
    hline(ax, 22.3, color=C["random"])
    ax.text(54, 23.3, "cohort prevalence 22.3%", fontsize=FS["annot"], ha="right", color=P["grey_dark"])
    vline(ax, 20, ls=(0, (1, 1.5)))
    ax.set_xlim(0, 55); ax.set_ylim(0, 65)
    ax.set_xlabel("Population selected for assessment (%)"); ax.set_ylabel("Positive predictive value (%)")
    tidy(ax)

    ax = fig.add_subplot(gs[1, 0]); panel(ax, "c", dx=-0.25)
    for m, lab in mods:
        d = t05[t05["model"] == m].sort_values("risk_quintile")
        dots_v(ax, d["risk_quintile"], d["observed_proportion"] * 100, d["observed_lcl"] * 100, d["observed_ucl"] * 100, _r6_color(m), ls="-", label=lab)
    hline(ax, 22.3, color=C["random"])
    ax.set_xticks([1, 2, 3, 4, 5]); ax.set_xlim(0.6, 5.4); ax.set_ylim(0, 55)
    ax.set_xlabel("Within-model risk quintile (low → high)"); ax.set_ylabel("Observed follow-up fall proportion (%)")
    tidy(ax)

    ax = fig.add_subplot(gs[1, 1]); panel(ax, "d", dx=-0.25)
    x = t06["selected_fraction"] * 100
    dots_v(ax, x, t06["delta_case_capture"] * 100, t06["delta_case_capture_lcl"] * 100, t06["delta_case_capture_ucl"] * 100, C["updated"], ls="-")
    hline(ax, 0, color=P["grey_dark"])
    ax.set_xlim(0, 55); ax.set_ylim(-2, 13)
    ax.set_xlabel("Population selected for assessment (%)"); ax.set_ylabel("Δ cases captured, local − frozen (pp)")
    tidy(ax)
    save(fig, "Fig8_resource_enrichment")


# =============================================================================
#                              补充图
# =============================================================================
def figS1():
    """R1：三层调整下活动 PR 的衰减（M1 → M2 → M3）。"""
    fig, spec = new_fig("figS1")
    gs = fig.add_gridspec(1, 2, left=0.17, right=0.98, top=0.9, bottom=0.14, wspace=0.12)
    t03 = T("R1", "T03"); t03 = t03[(t03["measure"] == "PR") & (t03["term"].str.startswith("activity["))].copy()
    t03["activity"] = t03["term"].str.extract(r"activity\[(.*)\]")
    yy = np.arange(len(ACT_ORDER))[::-1]
    cols = {1: P["grey_light"], 2: P["grey"], 3: None}
    for j, (oc, key) in enumerate([("fall", "any_fall"), ("injury_fall", "injurious_fall")]):
        ax = fig.add_subplot(gs[0, j])
        panel(ax, "a", xfig=0.02) if j == 0 else panel(ax, "b", dx=-0.1)
        for mdl, off in [(1, 0.25), (2, 0), (3, -0.25)]:
            d = t03[(t03["outcome"] == oc) & (t03["model"] == mdl)].set_index("activity").loc[ACT_ORDER]
            col = cols[mdl] or C[key]
            dots_h(ax, yy + off, d["effect"], d["lcl"], d["ucl"], col, label=f"Model {mdl}")
        vline(ax, 1, color=P["grey_dark"])
        ax.set_xscale("log"); ax.set_xlim(0.2, 2.3); ax.set_xticks([0.25, 0.5, 1, 2]); ax.set_xticklabels(["0.25", "0.5", "1", "2"])
        ax.set_yticks(yy); ax.set_yticklabels([ACT_SHORT.get(a, a) for a in ACT_ORDER] if j == 0 else [])
        ax.set_xlabel(f"Prevalence ratio vs no exercise, {LABELS[oc].lower()}")
        ax.set_title(LABELS[oc], loc="left", fontsize=FS["base"], pad=3)
        if j == 1:
            legend(ax, loc="upper right", fontsize=FS["annot"], title="Adjustment", title_fontsize=FS["annot"])
        tidy(ax)
    fig.text(0.17, 0.02, "Model 1: age, sex.  Model 2: + disease burden, BMI, education, income.  Model 3: + walking difficulty, poor self-rated health, smoking, alcohol.",
             fontsize=FS["annot"], color=P["grey_dark"])
    save(fig, "FigS1_adjustment_attenuation")


def figS2():
    """R1：州别力量训练频次与多病比例。"""
    fig, spec = new_fig("figS2")
    ax = fig.add_axes([0.17, 0.16, 0.8, 0.8])
    t06 = T("R1", "T06")
    w = t06.pivot(index="state_fips", columns="variable", values="estimate") * 100
    ax.scatter(w["multimorbidity"], w["strength_ge2"], s=9, color=C["strength_ge2"], alpha=0.85, lw=0.4, edgecolor="white")
    ext = pd.concat([w.nsmallest(3, "strength_ge2"), w.nlargest(2, "strength_ge2"), w.nlargest(2, "multimorbidity"), w.nsmallest(2, "multimorbidity")])
    for fips, row in ext.drop_duplicates().iterrows():
        ax.annotate(FIPS_ABBR.get(int(fips), str(fips)), (row["multimorbidity"], row["strength_ge2"]), xytext=(3, 2),
                    textcoords="offset points", fontsize=FS["annot"] - 0.5, color=P["grey_dark"])
    r = np.corrcoef(w["multimorbidity"], w["strength_ge2"])[0, 1]
    ax.text(0.97, 0.95, f"Pearson r = {r:.2f}\n{len(w)} states/territories", transform=ax.transAxes, ha="right", va="top", fontsize=FS["annot"])
    ax.set_xlabel("Adults ≥65 with ≥2 chronic conditions (%)"); ax.set_ylabel("Strength training ≥2/week (%)")
    tidy(ax)
    save(fig, "FigS2_state_profiles")


def figS3():
    """R2：神经文本抽取格式与字段覆盖。"""
    fig, spec = new_fig("figS3")
    gs = fig.add_gridspec(1, 2, left=0.11, right=0.98, top=0.9, bottom=0.26, wspace=0.75, width_ratios=[1, 1.4])
    t06 = T("R2", "T06"); t07 = T("R2", "T07")
    labs = {"original_free_generation": "Historical\nfree", "free_matched": "Matched\nfree",
            "constrained": "Schema-\nconstrained", "evidence": "Schema +\nevidence"}
    ax = fig.add_subplot(gs[0, 0]); panel(ax, "a", dx=-0.3)
    x = np.arange(len(t06))
    ax.bar(x, t06["schema_pass_rate"] * 100, width=0.6, color=C["any_fall"])
    for xi, v in zip(x, t06["schema_pass_rate"] * 100):
        ax.text(xi, v + 1.5, f"{v:.1f}", ha="center", fontsize=FS["annot"])
    ev = t06[t06["method"] == "evidence"].iloc[0]["all_nonunknown_fields_have_literal_support_rate"] * 100
    ax.bar(x[-1], ev, width=0.6, color="none", edgecolor=C["injurious_fall"], hatch="////", lw=0.6)
    ax.text(x[-1] + 0.38, ev, f"literal support\n{ev:.1f}", fontsize=FS["annot"], color=C["injurious_fall"], va="center")
    ax.set_xticks(x); ax.set_xticklabels([labs[m] for m in t06["method"]], fontsize=FS["annot"])
    ax.set_ylim(0, 112); ax.set_ylabel("Records (%) of 1,200 matched narratives")
    tidy(ax)
    ax = fig.add_subplot(gs[0, 1]); panel(ax, "b", dx=-0.2)
    fields = ["exercise_context", "mechanism", "heat", "ebike"]
    flab = {"exercise_context": "Explicit exercise context", "mechanism": "Mechanism", "heat": "Heat-related", "ebike": "E-bike"}
    yy = np.arange(len(fields))[::-1]
    for m, col, off in [("free_matched", P["grey"], 0.25), ("constrained", C["any_fall"], 0), ("evidence", C["injurious_fall"], -0.25)]:
        d = t07[t07["method"] == m].set_index("field").loc[fields]
        ax.barh(yy + off, d["nonunknown_fraction"] * 100, height=0.23, color=col,
                label={"free_matched": "Matched free output", "constrained": "Schema-constrained", "evidence": "Schema + literal evidence"}[m])
        for y0, v in zip(yy, d["nonunknown_fraction"] * 100):
            ax.text(v + 1, y0 + off, f"{v:.1f}", fontsize=FS["annot"] - 0.5, va="center", color=P["grey_dark"])
    ax.set_yticks(yy); ax.set_yticklabels([flab[f] for f in fields])
    ax.set_xlim(0, 112); ax.set_xlabel("Non-unknown field coverage (%)")
    legend(ax, loc="lower right", fontsize=FS["annot"])
    tidy(ax)
    save(fig, "FigS3_text_extraction")


def figS4():
    """R3：活动类型/力量频次与一般参与的概率变化之差。"""
    fig, spec = new_fig("figS4")
    ax = fig.add_axes([0.3, 0.2, 0.66, 0.74])
    t08 = T("R3", "T08")
    rows = [("Cooler", -2), ("Cooler", 2), ("Intermediate", 2), ("Warmer", -2), ("Warmer", 2)]
    yy = np.arange(len(rows))[::-1]
    for ctr, col, off, lab in [("primary_active_type minus exercise", C["any_fall"], 0.18, "Activity-type proxy − participation"),
                               ("strength_ge2 minus exercise", C["strength_ge2"], -0.18, "Strength ≥2/wk − participation")]:
        for y0, (g, a) in zip(yy, rows):
            r = t08[(t08["climate_group"] == g) & (t08["comparison_anomaly_C"] == a) & (t08["contrast"] == ctr)].iloc[0]
            dots_h(ax, y0 + off, r["difference_in_changes_pp"], r["lcl_pp"], r["ucl_pp"], col, label=lab if y0 == yy[0] else None)
            ax.text(19, y0 + off, f"q = {r['q_BH']:.2f}", fontsize=FS["annot"], va="center", color=P["grey_dark"])
    vline(ax, 0, color=P["grey_dark"])
    ax.set_yticks(yy); ax.set_yticklabels([f"{g}, {a:+d} °C" for g, a in rows])
    ax.set_xlim(-20, 24); ax.set_xlabel("Difference in probability change vs general participation (pp, 95% CI)")
    legend(ax, loc="upper left", fontsize=FS["annot"], bbox_to_anchor=(0, 1.1))
    tidy(ax)
    save(fig, "FigS4_activity_vs_participation")


def figS5():
    """R3：气候背景 × 疾病负担 × 行走困难的未调整画像。"""
    fig, spec = new_fig("figS5")
    gs = fig.add_gridspec(3, 3, left=0.08, right=0.98, top=0.93, bottom=0.07, wspace=0.3, hspace=0.45)
    t09 = T("R3", "T09"); t09["burden"] = t09["burden"].astype(str)
    outs = ["exercise", "primary_active_type", "strength_ge2"]
    groups = ["Cooler", "Intermediate", "Warmer"]
    x = np.array([0, 1, 2]); k = 0
    for i, g in enumerate(groups):
        for j, oc in enumerate(outs):
            ax = fig.add_subplot(gs[i, j]); panel(ax, "abcdefghi"[k], dx=-0.25); k += 1
            for wd, col, lab in [(0, C["exercise"], "No walking difficulty"), (1, C["injurious_fall"], "Walking difficulty")]:
                d = t09[(t09["climate_group"] == g) & (t09["outcome"] == oc) & (t09["walking_difficulty"] == wd)].set_index("burden").loc[["0", "1", "2+"]]
                dots_v(ax, x + (-0.06 if wd == 0 else 0.06), d["weighted_probability"] * 100, d["lcl"] * 100, d["ucl"] * 100, col, ls="-", label=lab)
            ax.set_xticks(x); ax.set_xticklabels(["0", "1", "≥2"]); ax.set_ylim(0, 100)
            short = {"exercise": "participation", "primary_active_type": "activity-type proxy", "strength_ge2": "strength ≥2/wk"}
            ax.set_title(f"{g} states · {short[oc]}", loc="left", fontsize=FS["base"], pad=2)
            if j == 0:
                ax.set_ylabel("Weighted proportion (%)")
            if i == 2:
                ax.set_xlabel("Common seven conditions (n)")
            if k == 1:
                legend(ax, loc="lower left", fontsize=FS["annot"])
            tidy(ax)
    save(fig, "FigS5_vulnerability_profiles")


def figS6():
    """R3：纽约全龄热相关急诊时间留出。"""
    fig, spec = new_fig("figS6")
    gs = fig.add_gridspec(1, 2, left=0.07, right=0.985, top=0.9, bottom=0.3, wspace=0.3, width_ratios=[1, 3])
    s01 = T("R3", "S01"); s02 = T("R3", "S02"); s03 = T("R3", "S03")
    ax = fig.add_subplot(gs[0, 0]); panel(ax, "a", dx=-0.28)
    x = np.arange(2)
    for i, (met) in enumerate(["MAE", "RMSE"]):
        for j, m in enumerate(["seasonal_baseline", "local_heat_model"]):
            v = s01[s01["model"] == m][met].iloc[0]
            ax.bar(i + (-0.18 if j == 0 else 0.18), v, width=0.34, color=C[m], label=("Seasonal calendar baseline" if j == 0 else "Local weather model") if i == 0 else None)
            ax.text(i + (-0.18 if j == 0 else 0.18), v + 0.3, f"{v:.1f}", ha="center", fontsize=FS["annot"])
    for i, met in enumerate(["MAE", "RMSE"]):
        r = s02[s02["metric"] == met].iloc[0]
        ax.text(i, 20.5, f"Δ {r['delta_weather_minus_calendar']:.1f}\n({r['lcl']:.1f} to {r['ucl']:.1f})", ha="center", fontsize=FS["annot"], color=P["grey_dark"])
    ax.set_xticks(x); ax.set_xticklabels(["MAE", "RMSE"]); ax.set_ylim(0, 25)
    ax.set_ylabel("Error, 2025 hold-out (visits/day)")
    legend(ax, loc="upper center", fontsize=FS["annot"], bbox_to_anchor=(0.5, -0.16), ncol=1)
    tidy(ax)
    ax = fig.add_subplot(gs[0, 1]); panel(ax, "b", dx=-0.08)
    s03["date"] = pd.to_datetime(s03["date"])
    obs = s03[s03["model"] == "local_heat_model"].sort_values("date")
    ax.plot(obs["date"], obs["observed"], color=P["ink"], lw=LW["ci"], label="Observed")
    for m, lab in [("seasonal_baseline", "Calendar baseline"), ("local_heat_model", "Local weather model")]:
        d = s03[s03["model"] == m].sort_values("date")
        ax.plot(d["date"], d["predicted"], color=C[m], lw=LW["data"], label=lab)
    ax.set_ylabel("Heat-syndrome ED visits / day"); ax.set_xlabel("2025 (129 recorded days, May–Sep)")
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
    legend(ax, loc="upper left", fontsize=FS["annot"], ncol=3)
    tidy(ax)
    save(fig, "FigS6_nyc_heat_holdout")


def figS7():
    """R4：各外层折表现与决策曲线。"""
    fig, spec = new_fig("figS7")
    gs = fig.add_gridspec(1, 4, left=0.06, right=0.985, top=0.9, bottom=0.32, wspace=0.42)
    t06 = T("R4", "T06"); t06 = t06[t06["population"] == "age65plus"]
    ax = fig.add_subplot(gs[0, 0]); panel(ax, "a", dx=-0.3)
    for oc, off in zip(OUTC, [-0.25, 0, 0.25]):
        for fs_, mk in zip(FEATS, ["o", "s", "^"]):
            d = t06[(t06["outcome"] == oc) & (t06["feature_set"] == fs_)].sort_values("fold")
            ax.plot(d["fold"] + off, d["AUROC"], marker=mk, ls="none", color=C[oc], ms=CONFIG["marker_size"] * 0.8, mfc=C[oc] if fs_ == "extended28" else "white", mew=0.6)
    ax.set_xticks([1, 2, 3, 4, 5]); ax.set_xlabel("State-grouped outer fold"); ax.set_ylabel("AUROC")
    ax.set_ylim(0.64, 0.80)
    legend(ax, [lh(C[o]) for o in OUTC] + [lh(P["grey_dark"], "o", mfc="white"), lh(P["grey_dark"], "s", mfc="white"), lh(P["grey_dark"], "^")],
           [LABELS[o] for o in OUTC] + ["19 inputs", "23 inputs", "28 inputs"], loc="upper center", fontsize=FS["annot"] - 0.5, ncol=2,
           bbox_to_anchor=(0.5, -0.28))
    tidy(ax)
    t08 = T("R4", "T08"); t08 = t08[(t08["population"] == "age65plus") & (t08["variant"] == "Raw")]
    for j, oc in enumerate(OUTC):
        ax = fig.add_subplot(gs[0, j + 1]); panel(ax, "bcd"[j], dx=-0.28)
        d = t08[(t08["outcome"] == oc) & (t08["feature_set"] == "extended28")].sort_values("threshold")
        ax.plot(d["threshold"] * 100, d["treat_all"], color=P["grey"], lw=LW["ci"], label="Assess all")
        hline(ax, 0, color=P["grey_dark"])
        for fs_ in ["clinical_detail", "extended28"]:
            d = t08[(t08["outcome"] == oc) & (t08["feature_set"] == fs_)].sort_values("threshold")
            ax.plot(d["threshold"] * 100, d["net_benefit"], color=C[fs_], label=LABELS[fs_].split(" (")[0])
        ax.set_xlim(0, 50); ax.set_ylim(-0.02, 0.3)
        ax.set_xlabel("Threshold probability (%)"); ax.set_title(LABELS[oc], loc="left", fontsize=FS["base"], pad=2)
        if j == 0:
            ax.set_ylabel("Net benefit (retrospective labels)")
            legend(ax, loc="upper right", fontsize=FS["annot"])
        tidy(ax)
    save(fig, "FigS7_folds_decision_curves")


def figS8():
    """R5：挑战集与两轮脚本对话。"""
    fig, spec = new_fig("figS8")
    gs = fig.add_gridspec(1, 3, left=0.12, right=0.985, top=0.9, bottom=0.3, wspace=0.5, width_ratios=[1.2, 1, 1])
    t01 = T("R5", "T01"); ch = t01[t01["dataset"] == "challenge"]
    ax = fig.add_subplot(gs[0, 0]); panel(ax, "a", xfig=0.01)
    sys_ch = [s for s in SYS_ORDER if s in set(ch["system"])]
    yy = np.arange(len(sys_ch))[::-1]
    for y0, s in zip(yy, sys_ch):
        raw = ch[(ch["system"] == s) & (ch["version"] == "Raw model")]["exact_action_match"].iloc[0] * 100
        fin = ch[(ch["system"] == s) & (ch["version"] == "Final system")]["exact_action_match"].iloc[0] * 100
        if abs(fin - raw) > 0.05:
            ax.annotate("", xy=(fin, y0), xytext=(raw, y0), arrowprops=dict(arrowstyle="-|>", color=C[s], lw=LW["data"], mutation_scale=6))
            ax.plot(raw, y0, "o", color=C[s], mfc="white", mec=C[s], mew=0.7, zorder=3)
        ax.plot(fin, y0, "o", color=C[s], zorder=4)
        ax.text(fin + (2.5 if fin < 90 else -2.5), y0 + 0.28, f"{fin:.1f}", fontsize=FS["annot"], va="bottom",
                ha="left" if fin < 90 else "right", color=C[s])
    ax.set_yticks(yy); ax.set_yticklabels([SYS_SHORT.get(s, s) for s in sys_ch]); ax.set_xlim(0, 105); ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Exact action match (%), 120 challenge cases")
    tidy(ax)
    t03 = T("R5", "T03"); t03 = t03[t03["version"] == "Final system"]
    lit = ["low", "medium", "high"]
    for j, (met, ylab, letter) in enumerate([("exact_action_match", "Exact action match (%)", "b"), ("approx_reading_grade", "Approximate reading grade (English proxy)", "c")]):
        ax = fig.add_subplot(gs[0, j + 1]); panel(ax, letter, dx=-0.3)
        x = np.arange(3)
        for s, off in zip(THREE, [-0.25, 0, 0.25]):
            for turn, mfc in [(1, "white"), (2, None)]:
                d = t03[(t03["system"] == s) & (t03["turn"] == turn)].set_index("literacy").loc[lit]
                v = d[met] * (100 if met == "exact_action_match" else 1)
                ax.plot(x + off, v, marker="o", ls="none", color=C[s], mfc=mfc or C[s], mec=C[s], mew=0.7, ms=CONFIG["marker_size"])
        ax.set_xticks(x); ax.set_xticklabels(["Low", "Medium", "High"]); ax.set_xlabel("Synthetic literacy setting")
        ax.set_ylabel(ylab)
        if met == "exact_action_match":
            ax.set_ylim(60, 104)
        else:
            ax.set_ylim(2, 16)
        if j == 0:
            legend(ax, [lh(C[s]) for s in THREE] + [lh(P["grey_dark"], mfc="white"), lh(P["grey_dark"])],
                   THREE + ["turn 1", "turn 2"], loc="upper center", fontsize=FS["annot"] - 0.5, ncol=5, bbox_to_anchor=(1.3, -0.25))
        tidy(ax)
    save(fig, "FigS8_challenge_multiturn")


def figS10():
    """R6：敏感度 80% 操作点、映射敏感性、仅源标签对照与配对差。"""
    fig, spec = new_fig("figS10")
    gs = fig.add_gridspec(1, 3, left=0.22, right=0.985, top=0.9, bottom=0.3, wspace=1.15, width_ratios=[1.1, 1, 1])
    t09 = T("R6", "T09"); d = t09[t09["operating_point"] == "Calibration_sensitivity80"]
    ms_ = [m for m in ["Local12_TabM", "Transfer12_TabM", "Enriched_NoHistory_TabM", "Enriched_History_TabM", "Enriched_History_TabICLv2", "Nested_selected", "Frozen12_target_threshold"] if m in set(d["model"])]
    ax = fig.add_subplot(gs[0, 0]); panel(ax, "a", xfig=0.01)
    yy = np.arange(len(ms_))[::-1]
    for met, col, off, lab in [("sensitivity", C["injurious_fall"], 0.25, "Sensitivity"), ("specificity", P["grey"], 0, "Specificity"), ("PPV", C["recurrent_fall"], -0.25, "PPV")]:
        for y0, m in zip(yy, ms_):
            r = d[d["model"] == m].iloc[0]
            dots_h(ax, y0 + off, r[met] * 100, r[met + "_lcl"] * 100, r[met + "_ucl"] * 100, col, label=lab if y0 == yy[0] else None)
    vline(ax, 80, ls=(0, (1, 1.5)))
    ax.set_yticks(yy); ax.set_yticklabels([LABELS[m] for m in ms_]); ax.set_xlim(15, 95)
    ax.set_xlabel("Outer-test values at calibration-community\ntarget sensitivity 80% (%)")
    legend(ax, loc="upper center", fontsize=FS["annot"] - 0.5, ncol=3, bbox_to_anchor=(0.5, -0.3))
    tidy(ax)
    t08 = T("R6", "T08"); t11 = T("R6", "T11")
    ax = fig.add_subplot(gs[0, 1]); panel(ax, "b", xfig=0.38)
    rows = [("Original_mapping", "Original approximate mapping"), ("Poor_health_stricter", "Stricter poor-health mapping"),
            ("Function_severity_aligned", "Function severity aligned"), ("Both_mapping_changes", "Both mapping changes")]
    rows2 = [("Frozen_source_TabM", "Frozen source TabM"), ("Source_survey_PPS", "TabICLv2, source survey context"), ("Source_covariate_PPS", "TabICLv2, source covariate context")]
    yy = np.arange(len(rows) + len(rows2))[::-1]
    k = 0
    for m, lab in rows:
        r = t08[t08["mapping"] == m].iloc[0]
        dots_h(ax, yy[k], r["AUROC"], r["AUROC_lcl"], r["AUROC_ucl"], C["frozen"]); k += 1
    for m, lab in rows2:
        r = t11[t11["method"] == m].iloc[0]
        dots_h(ax, yy[k], r["AUROC"], r["AUROC_lcl"], r["AUROC_ucl"], P["grey_dark"]); k += 1
    ax.axhline(2.5, color=P["grey_light"], lw=LW["ref"])
    ax.set_yticks(yy); ax.set_yticklabels([l for _, l in rows] + [l for _, l in rows2], fontsize=FS["annot"])
    ax.set_xlim(0.58, 0.68); ax.set_xlabel("AUROC, source labels only (95% CI)")
    ax.text(0.582, 6.6, "post-hoc mapping sensitivity", fontsize=FS["annot"] - 0.5, color=C["frozen"], style="italic")
    ax.text(0.582, 2.4, "source-only foundation contexts", fontsize=FS["annot"] - 0.5, color=P["grey_dark"], style="italic", va="top")
    tidy(ax)
    t12 = T("R6", "T12"); t12 = t12[t12["reference"] == "Frozen12_original"]
    ms3 = [m for m in R6_MODELS[1:] if m in set(t12["candidate"])]
    ax = fig.add_subplot(gs[0, 2]); panel(ax, "c", xfig=0.71)
    yy = np.arange(len(ms3))[::-1]
    for met, col, off, lab, scale in [("delta_AUPRC", C["recurrent_fall"], 0.18, "ΔAUPRC", 1), ("delta_Brier", C["injurious_fall"], -0.18, "ΔBrier", 1)]:
        for y0, m in zip(yy, ms3):
            r = t12[t12["candidate"] == m].iloc[0]
            dots_h(ax, y0 + off, r[met] * scale, r[met + "_lcl"] * scale, r[met + "_ucl"] * scale, col, label=lab if y0 == yy[0] else None)
    vline(ax, 0, color=P["grey_dark"])
    short3 = {"Local12_TabM": "Local common-12", "Transfer12_TabM": "Fine-tuned common-12", "Enriched_NoHistory_TabM": "Enriched-50, TabM",
              "Enriched_History_TabM": "Enriched-54, TabM", "Enriched_History_TabICLv2": "Enriched-54, TabICLv2", "Nested_selected": "Inner-selected update"}
    ax.set_yticks(yy); ax.set_yticklabels([short3.get(m, m) for m in ms3], fontsize=FS["annot"])
    ax.set_xlim(-0.03, 0.1); ax.set_xlabel("Paired change vs frozen\n(95% CI)")
    legend(ax, loc="upper center", fontsize=FS["annot"] - 0.5, ncol=2, bbox_to_anchor=(0.5, -0.3))
    tidy(ax)
    save(fig, "FigS10_charls_sensitivity")


# =============================================================================
#                              主程序
# =============================================================================
FIGS = {
    "fig1": fig1, "fig2": fig2, "fig3": fig3, "fig4": fig4, "fig5": fig5,  "fig7": fig7, "fig8": fig8,
    "figs1": figS1, "figs2": figS2, "figs3": figS3, "figs4": figS4, "figs5": figS5, "figs6": figS6,
    "figs7": figS7, "figs8": figS8,  "figs10": figS10,
}


def main(argv):
    setup_style()
    wanted = [a.lower() for a in argv] or list(FIGS.keys())
    for key in wanted:
        if key not in FIGS:
            print(f"未知图件：{key}；可选：{', '.join(FIGS)}"); continue
        print(f"[{key}]")
        FIGS[key]()


if __name__ == "__main__":
    main(sys.argv[1:])

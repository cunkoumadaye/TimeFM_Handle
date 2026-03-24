"""
sim_forecast.ui.charts — 通用动态图表生成器

所有函数接受 SimDataset / SimForecastResult，动态生成图表：
  - 变量/实体数量完全由数据驱动，不硬编码
  - 每种图表最多显示 MAX_ENTITIES 个实体（防止图太密集）
  - 使用 tab10 调色板循环分配实体颜色

公共函数:
  chart_data_preview(dataset, n_show)         原始数据概览
  chart_covariate_preview(dataset, entity_idx) 协变量概览
  chart_variable_forecast(var, results, gt)    单变量×所有实体预测
  chart_quantile_fan(var, entity_idx, results) 分位数扇形（单变量+单实体）
  chart_batch_entity(entity_idx, results, gt)  单实体×所有变量批量预测
  chart_anomaly_heatmap(results)              变量×实体异常热力图
  empty_fig(msg)                              占位图
"""

from __future__ import annotations
from typing import Dict, List, Optional, Any

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.cm as cm
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec

# ── 全局样式 ─────────────────────────────────────────────────────────

PANEL  = "#FFFFFF"
HEADER = "#0D47A1"
ACCENT = "#1565C0"
ERR    = "#C62828"

# 最多展示 8 个实体（实体过多时截断）
MAX_ENTITIES = 8

# tab10 调色板（10 色循环）
_PALETTE = [cm.tab10(i) for i in range(10)]


def _entity_color(idx: int):
    return _PALETTE[idx % len(_PALETTE)]


def _entity_label(eid: Any) -> str:
    return str(eid)


# 设置中文字体（Windows）
for _fn in ["Microsoft YaHei", "SimHei", "SimSun"]:
    try:
        plt.rcParams["font.family"] = _fn
        plt.rcParams["axes.unicode_minus"] = False
        break
    except Exception:
        pass


# ─────────────────────────────────────────────────────────────────────
# 占位图
# ─────────────────────────────────────────────────────────────────────

def empty_fig(msg: str = "暂无数据 — 请先加载数据并运行预测") -> Figure:
    fig = Figure(figsize=(8, 4), facecolor=PANEL)
    ax  = fig.add_subplot(111)
    ax.text(0.5, 0.5, msg, ha="center", va="center",
            fontsize=13, color="#9E9E9E", transform=ax.transAxes)
    ax.set_axis_off()
    return fig


# ─────────────────────────────────────────────────────────────────────
# 原始数据概览
# ─────────────────────────────────────────────────────────────────────

def chart_data_preview(dataset, n_show: int = 200) -> Figure:
    """
    展示所有目标变量的原始时序（每图最多 MAX_ENTITIES 条线）。
    行数 = 目标变量数，每行 = 一个变量的多实体对比。
    """
    from core.schema import SimDataset
    if dataset is None:
        return empty_fig("请先加载数据")

    var_names = list(dataset.targets.keys())
    n_vars    = len(var_names)
    n_ent     = min(dataset.n_entities, MAX_ENTITIES)
    n_show    = min(n_show, dataset.n_timesteps)
    t         = np.arange(n_show)
    tu        = dataset.schema.time_unit

    fig_h = max(2.2 * n_vars, 3.5)
    fig, axes = plt.subplots(n_vars, 1, figsize=(11, fig_h),
                             facecolor=PANEL, squeeze=False, sharex=True)
    fig.subplots_adjust(hspace=0.38, left=0.09, right=0.97, top=0.93, bottom=0.07)
    fig.suptitle(
        f"仿真数据概览  |  {dataset.n_entities} 实体 × {n_vars} 变量"
        f"  |  前 {n_show} {tu}",
        fontsize=12, fontweight="bold", color=HEADER,
    )

    for row, vname in enumerate(var_names):
        ax   = axes[row, 0]
        data = dataset.targets[vname]   # (n_entities, T)
        for ei in range(n_ent):
            ax.plot(t, data[ei, :n_show],
                    color=_entity_color(ei), lw=1.2, alpha=0.85,
                    label=_entity_label(dataset.entity_ids[ei]) if row == 0 else "")
        ax.set_ylabel(vname, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.22)
        ax.set_facecolor("#F8FAFD")

    axes[-1, 0].set_xlabel(f"时间（{tu}）", fontsize=8)

    handles = [
        mpatches.Patch(color=_entity_color(i),
                       label=_entity_label(dataset.entity_ids[i]))
        for i in range(n_ent)
    ]
    if n_ent <= 8:
        fig.legend(handles=handles, loc="upper right", ncol=min(n_ent, 5),
                   fontsize=8, bbox_to_anchor=(0.97, 0.99))
    return fig


# ─────────────────────────────────────────────────────────────────────
# 协变量概览
# ─────────────────────────────────────────────────────────────────────

def chart_covariate_preview(dataset, entity_idx: int = 0, n_show: int = 200) -> Figure:
    """展示单实体的所有动态协变量。"""
    if dataset is None or not dataset.has_covariates:
        return empty_fig("暂无协变量数据")

    dyn_cols = (list(dataset.dynamic_numerical.keys())
                + list(dataset.dynamic_categorical.keys()))
    if not dyn_cols:
        return empty_fig("暂无动态协变量")

    n_show = min(n_show, dataset.n_timesteps)
    t      = np.arange(n_show)
    tu     = dataset.schema.time_unit
    eid    = dataset.entity_ids[entity_idx] if entity_idx < dataset.n_entities else 0

    n_rows  = len(dyn_cols)
    fig_h   = max(2.0 * n_rows, 3.5)
    fig, axes = plt.subplots(n_rows, 1, figsize=(11, fig_h),
                             facecolor=PANEL, squeeze=False, sharex=True)
    fig.subplots_adjust(hspace=0.38, left=0.10, right=0.97, top=0.92, bottom=0.07)
    fig.suptitle(f"协变量概览  |  实体: {eid}  |  前 {n_show} {tu}",
                 fontsize=12, fontweight="bold", color=HEADER)

    for row, col in enumerate(dyn_cols):
        ax = axes[row, 0]
        if col in dataset.dynamic_numerical:
            vals = dataset.dynamic_numerical[col][entity_idx, :n_show]
            ax.plot(t, vals, color=_entity_color(row), lw=1.4)
        else:
            vals = dataset.dynamic_categorical[col][entity_idx, :n_show]
            ax.step(t, vals, color=_entity_color(row), lw=1.4, where="post")
        ax.set_ylabel(col, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.22)
        ax.set_facecolor("#F8FAFD")

    axes[-1, 0].set_xlabel(f"时间（{tu}）", fontsize=8)
    return fig


# ─────────────────────────────────────────────────────────────────────
# 单变量 × 所有实体 — 预测图
# ─────────────────────────────────────────────────────────────────────

def chart_variable_forecast(
    var_name: str,
    results: Optional[Dict],
    gt: Optional[Dict],
    n_ctx: int = 96,
) -> Figure:
    """
    为指定变量绘制所有实体的预测结果（纵向子图，每实体一行）。

    gt: {var: (n_entities, ≤horizon)} 真实值（可为 None）
    """
    if results is None or var_name not in results:
        return empty_fig(f"请先运行预测  ({var_name})")

    result  = results[var_name]
    n_ent   = min(result.n_entities, MAX_ENTITIES)
    tu      = result.time_unit
    ctx_show = min(n_ctx, result.context_len)
    ctx_x    = np.arange(-ctx_show, 0)
    fct_x    = np.arange(result.horizon)

    fig_h = max(3.0 * n_ent, 4.0)
    fig, axes = plt.subplots(n_ent, 1, figsize=(11, fig_h),
                             facecolor=PANEL, squeeze=False)
    fig.subplots_adjust(hspace=0.48, left=0.09, right=0.97, top=0.92, bottom=0.06)
    fig.suptitle(
        f"变量预测: {var_name}  [模式: {result.mode}]  "
        f"预测步长={result.horizon}{tu}",
        fontsize=12, fontweight="bold", color=HEADER,
    )

    for ei in range(n_ent):
        ax    = axes[ei, 0]
        c     = _entity_color(ei)
        eid   = result.entity_ids[ei]
        flag  = bool(result.anomaly_flags[ei]) if result.anomaly_flags is not None else False
        score = float(result.anomaly_scores[ei]) if result.anomaly_scores is not None else 0.0

        if flag:
            ax.set_facecolor("#FFF8E1")
        else:
            ax.set_facecolor("#F8FAFD")

        # 历史上下文
        ax.plot(ctx_x, result.context_data[ei, -ctx_show:],
                color="#9E9E9E", lw=1.2, alpha=0.8, label="历史")
        # 80% 置信区间
        ax.fill_between(fct_x, result.lower_80[ei], result.upper_80[ei],
                        color=c, alpha=0.14, label="80% 区间")
        # 60% 置信区间
        ax.fill_between(fct_x, result.lower_60[ei], result.upper_60[ei],
                        color=c, alpha=0.22)
        # 中位数
        ax.plot(fct_x, result.median_forecast[ei],
                color=c, lw=1.0, ls="--", alpha=0.85, label="中位数")
        # 点预测
        ax.plot(fct_x, result.point_forecast[ei],
                color=c, lw=2.2, label="点预测")
        # 真实值
        if gt and var_name in gt:
            gt_vals = gt[var_name][ei]
            ax.plot(np.arange(len(gt_vals)), gt_vals,
                    color="#333", lw=1.5, ls=":", alpha=0.9, label="真实值")

        ax.axvline(x=0, color="#666", ls="--", lw=0.8, alpha=0.4)

        title = f"实体: {eid}"
        if flag:
            title += f"  [!] 异常 (z={score:.2f})"
        ax.set_title(title, fontsize=9,
                     color=ERR if flag else "#333",
                     fontweight="bold" if flag else "normal")
        ax.set_ylabel(var_name, fontsize=8)
        ax.legend(loc="upper left", fontsize=7, ncol=5, framealpha=0.8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.22)

    axes[-1, 0].set_xlabel(f"预测步长（{tu}）", fontsize=8)
    return fig


# ─────────────────────────────────────────────────────────────────────
# 分位数扇形图（单变量 + 单实体）
# ─────────────────────────────────────────────────────────────────────

def chart_quantile_fan(
    var_name: str,
    entity_idx: int,
    results: Optional[Dict],
) -> Figure:
    """分位数扇形图：展示指定变量在指定实体上的不确定性结构。"""
    if results is None or var_name not in results:
        return empty_fig("请先运行预测")

    result = results[var_name]
    if entity_idx >= result.n_entities:
        entity_idx = 0

    c     = _entity_color(entity_idx)
    eid   = result.entity_ids[entity_idx]
    qf    = result.quantile_forecast[entity_idx]   # (horizon, 10)
    fct_x = np.arange(result.horizon)
    tu    = result.time_unit

    fig, ax = plt.subplots(1, 1, figsize=(11, 4.5), facecolor=PANEL)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.88, bottom=0.10)
    fig.suptitle(
        f"分位数扇形  |  {var_name}  |  实体: {eid}",
        fontsize=12, fontweight="bold", color=HEADER,
    )

    pairs  = [(1, 9), (2, 8), (3, 7), (4, 6)]
    alphas = [0.10,   0.16,   0.25,   0.36]
    labels = ["q10–q90", "q20–q80", "q30–q70", "q40–q60"]

    for (lo, hi), alpha, lbl in zip(pairs, alphas, labels):
        ax.fill_between(fct_x, qf[:, lo], qf[:, hi],
                        color=c, alpha=alpha, label=lbl)
    ax.plot(fct_x, qf[:, 5], color=c, lw=2.5, label="中位数 (q50)")
    ax.plot(fct_x, result.point_forecast[entity_idx],
            color="black", lw=1.5, ls="--", alpha=0.7, label="点预测 (均值)")

    ax.set_xlabel(f"预测步长（{tu}）", fontsize=9)
    ax.set_ylabel(var_name, fontsize=9)
    ax.legend(loc="upper right", fontsize=8, ncol=3)
    ax.grid(alpha=0.22)
    ax.set_facecolor("#F8FAFD")
    return fig


# ─────────────────────────────────────────────────────────────────────
# 单实体 × 所有变量 — 批量预测
# ─────────────────────────────────────────────────────────────────────

def chart_batch_entity(
    entity_idx: int,
    results: Optional[Dict],
    gt: Optional[Dict] = None,
) -> Figure:
    """
    为指定实体绘制所有目标变量的预测结果（纵向子图，每变量一行）。
    """
    if results is None:
        return empty_fig("请先运行预测")

    var_names = list(results.keys())
    n_vars    = len(var_names)
    first     = results[var_names[0]]
    eid       = first.entity_ids[entity_idx] if entity_idx < first.n_entities else first.entity_ids[0]
    c         = _entity_color(entity_idx)
    ctx_show  = 72
    tu        = first.time_unit

    fig_h = max(2.5 * n_vars, 4.0)
    fig, axes = plt.subplots(n_vars, 1, figsize=(11, fig_h),
                             facecolor=PANEL, squeeze=False)
    fig.subplots_adjust(hspace=0.42, left=0.10, right=0.97, top=0.94, bottom=0.05)
    fig.suptitle(f"批量预测  |  实体: {eid}  |  全变量概览",
                 fontsize=12, fontweight="bold", color=HEADER)

    for row, vname in enumerate(var_names):
        ax     = axes[row, 0]
        result = results[vname]
        ei     = min(entity_idx, result.n_entities - 1)

        ctx_real = min(ctx_show, result.context_len)
        ctx_x    = np.arange(-ctx_real, 0)
        fct_x    = np.arange(result.horizon)

        ax.plot(ctx_x, result.context_data[ei, -ctx_real:],
                color="#9E9E9E", lw=1.0, alpha=0.7)
        ax.fill_between(fct_x, result.lower_80[ei], result.upper_80[ei],
                        color=c, alpha=0.15)
        ax.plot(fct_x, result.point_forecast[ei], color=c, lw=1.8, label="点预测")
        if gt and vname in gt:
            gt_vals = gt[vname][ei]
            ax.plot(np.arange(len(gt_vals)), gt_vals,
                    color="#333", lw=1.2, ls=":", alpha=0.85)
        ax.axvline(x=0, color="#777", ls="--", lw=0.7, alpha=0.4)

        flag = bool(result.anomaly_flags[ei]) if result.anomaly_flags is not None else False
        ax.set_facecolor("#FFF8E1" if flag else "#F8FAFD")
        ax.set_ylabel(vname, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.2)

    axes[-1, 0].set_xlabel(f"预测步长（{tu}）", fontsize=8)
    return fig


# ─────────────────────────────────────────────────────────────────────
# 异常检测热力图
# ─────────────────────────────────────────────────────────────────────

def chart_anomaly_heatmap(results: Optional[Dict]) -> Figure:
    """变量 × 实体 异常分数热力图。"""
    if results is None:
        return empty_fig("请先运行预测")

    var_names   = list(results.keys())
    first       = results[var_names[0]]
    entity_ids  = first.entity_ids
    n_vars, n_e = len(var_names), len(entity_ids)
    n_e_show    = min(n_e, 12)   # 最多展示 12 实体

    scores = np.zeros((n_vars, n_e_show))
    flags  = np.zeros((n_vars, n_e_show), dtype=bool)

    for vi, vname in enumerate(var_names):
        r = results[vname]
        if r.anomaly_scores is not None:
            scores[vi, :n_e_show] = r.anomaly_scores[:n_e_show]
        if r.anomaly_flags is not None:
            flags[vi,  :n_e_show] = r.anomaly_flags[:n_e_show]

    fig_w = max(6, 1.0 * n_e_show)
    fig_h = max(3.5, 0.7 * n_vars)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), facecolor=PANEL)
    fig.subplots_adjust(left=max(0.18, 0.1 + 0.01 * max(len(v) for v in var_names)),
                        right=0.95, top=0.88, bottom=0.14)
    fig.suptitle(f"异常检测热力图  (z-score > 2.0 = [!] 异常)",
                 fontsize=12, fontweight="bold", color=HEADER)

    im = ax.imshow(scores, cmap="RdYlGn_r", aspect="auto", vmin=-2, vmax=4)
    fig.colorbar(im, ax=ax, label="异常分数 (z-score)", pad=0.02)

    ax.set_xticks(range(n_e_show))
    ax.set_xticklabels([str(entity_ids[i]) for i in range(n_e_show)],
                       fontsize=8, rotation=30, ha="right")
    ax.set_yticks(range(n_vars))
    ax.set_yticklabels(var_names, fontsize=8)
    ax.set_xlabel("实体", fontsize=9)
    ax.set_ylabel("变量", fontsize=9)

    for vi in range(n_vars):
        for ei in range(n_e_show):
            txt   = f"{scores[vi, ei]:.2f}"
            txt  += " [!]" if flags[vi, ei] else ""
            color = "white" if abs(scores[vi, ei]) > 2 else "black"
            ax.text(ei, vi, txt, ha="center", va="center",
                    fontsize=7, fontweight="bold", color=color)
    return fig

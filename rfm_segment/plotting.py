"""可视化模块:选 K 诊断图、聚类散点图、分群画像雷达图。

所有函数返回 matplotlib Figure,便于展示或 ``fig.savefig(...)`` 保存。
"""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

# 无界面环境也能正常出图
matplotlib.use("Agg")


def _setup_chinese_font() -> None:
    """自动启用中文字体,避免图表中文显示为方框。

    按优先级探测常见中文字体,找不到时保持默认(用户可自行配置)。
    """
    installed = {f.name for f in font_manager.fontManager.ttflist}
    candidates = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC", "PingFang SC", "WenQuanYi Micro Hei"]
    for name in candidates:
        if name in installed:
            matplotlib.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            matplotlib.rcParams["axes.unicode_minus"] = False  # 正常显示负号
            return


_setup_chinese_font()


def plot_k_diagnostics(scores: pd.DataFrame, figsize: tuple = (12, 4)) -> plt.Figure:
    """绘制选 K 诊断图:轮廓系数、肘部(inertia)、CH 指数三合一。"""
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    specs = [
        ("silhouette", "轮廓系数(越大越好)", "o-", "#2ca02c"),
        ("inertia", "簇内平方和(肘部法)", "o-", "#1f77b4"),
        ("calinski_harabasz", "CH 指数(越大越好)", "o-", "#ff7f0e"),
    ]
    for ax, (col, title, style, color) in zip(axes, specs):
        ax.plot(scores.index, scores[col], style, color=color, linewidth=2)
        ax.set_title(title)
        ax.set_xlabel("K")
        ax.set_ylabel(col)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_clusters(
    rfm: pd.DataFrame,
    labels: pd.Series | list[int],
    profile: pd.DataFrame,
    figsize: tuple = (8, 6),
) -> plt.Figure:
    """RFM 三维散点图,按分群着色,点大小映射消费金额。"""
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection="3d")
    scatter = ax.scatter(
        rfm["recency"],
        rfm["frequency"],
        rfm["monetary"],
        c=np.asarray(labels),
        cmap="tab10",
        s=20,
        alpha=0.7,
    )
    ax.set_xlabel("Recency(天)")
    ax.set_ylabel("Frequency(次)")
    ax.set_zlabel("Monetary(元)")
    ax.set_title("客户 RFM 分群分布")
    cbar = fig.colorbar(scatter, ax=ax, shrink=0.6)
    cbar.set_label("簇编号")
    fig.tight_layout()
    return fig


def plot_radar(profile: pd.DataFrame, figsize: tuple = (7, 6)) -> plt.Figure:
    """各分群 RFM 指数雷达图,直观对比不同人群特征。"""
    labels = profile["label"].tolist()
    features = ["r_index", "f_index", "m_index"]
    feature_cn = ["R 活跃度", "F 频次", "M 金额"]
    n = len(features)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=figsize, subplot_kw={"polar": True})
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(profile), 1)))
    for i, (_, row) in enumerate(profile.iterrows()):
        values = [row[f] for f in features]
        values += values[:1]
        ax.plot(angles, values, "o-", linewidth=2, color=colors[i], label=labels[i])
        ax.fill(angles, values, alpha=0.1, color=colors[i])
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(feature_cn)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=8)
    ax.set_title("各分群 RFM 特征对比(1.0 = 整体均值)")
    fig.tight_layout()
    return fig

"""核心入口:RFMSegmenter —— 三行代码跑完整个 RFM 分群工作流。"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from . import evaluation, labeling, metrics, optimizer, plotting
from .utils import check_frame


class RFMSegmenter:
    """RFM 用户分群器.

    把"计算 RFM → 选 K → 聚类 → 命名 → 评估 → 报告"整条流程封装起来,
    业务专家无需重复写这些样板代码。

    参数
    ----
    df : 订单明细 DataFrame。
    user_col / date_col / amount_col / order_col : 对应的列名。
    reference_date : Recency 参照日期,None 表示自动取最大日期+1天。
    log_transform / scale : 是否做 log1p 与标准化预处理。

    示例
    ----
    >>> seg = RFMSegmenter(orders, "user_id", "order_date", "amount")
    >>> seg.fit()                       # 自动选最佳 K 并聚类
    >>> customers = seg.get_customers() # 带分群标签的客户明细
    >>> print(seg.report())             # 一键 Markdown 报告
    """

    def __init__(
        self,
        df: pd.DataFrame,
        user_col: str = "user_id",
        date_col: str = "order_date",
        amount_col: str = "amount",
        order_col: str | None = None,
        reference_date: str | pd.Timestamp | None = None,
        log_transform: bool = True,
        scale: bool = True,
        random_state: int = 42,
    ) -> None:
        check_frame(df)
        self.df = df
        self.user_col = user_col
        self.date_col = date_col
        self.amount_col = amount_col
        self.order_col = order_col
        self.reference_date = reference_date
        self.log_transform = log_transform
        self.scale = scale
        self.random_state = random_state

        # 运行后填充的属性
        self.rfm: pd.DataFrame | None = None
        self.X: pd.DataFrame | None = None
        self.k_scores: pd.DataFrame | None = None
        self.best_k: int | None = None
        self.elbow_k: int | None = None
        self.labels: np.ndarray | None = None
        self.kmeans: KMeans | None = None
        self.profile: pd.DataFrame | None = None
        self.customers: pd.DataFrame | None = None
        self.quality: dict | None = None

    # ---------- 流水线各步骤 ----------
    def compute_rfm(self) -> "RFMSegmenter":
        """计算 RFM 指标与预处理矩阵。"""
        self.rfm = metrics.compute_rfm(
            self.df,
            user_col=self.user_col,
            date_col=self.date_col,
            amount_col=self.amount_col,
            order_col=self.order_col,
            reference_date=self.reference_date,
        )
        self.X, _ = metrics.preprocess_rfm(
            self.rfm, log_transform=self.log_transform, scale=self.scale
        )
        return self

    def select_k(self, k_range: range = range(2, 9), metric: str = "silhouette") -> "RFMSegmenter":
        """扫描 K 值并记录评分(轮廓系数为准,同时记录肘部建议)。"""
        if self.X is None:
            self.compute_rfm()
        self.k_scores = optimizer.scan_k(self.X, k_range=k_range, random_state=self.random_state)
        self.best_k = optimizer.best_k(self.k_scores, metric=metric)
        self.elbow_k = optimizer.elbow_k(self.k_scores)
        return self

    def fit(self, n_clusters: int | None = None, auto_select: bool = True) -> "RFMSegmenter":
        """执行 KMeans 聚类,并生成画像、标签与质量评估.

        n_clusters : 指定簇数。None 时按 ``auto_select`` 决定。
        auto_select : True 时自动扫描并选最佳 K(默认),否则用 k_range 中部值。
        """
        if self.X is None:
            self.compute_rfm()
        if n_clusters is not None:
            self.best_k = int(n_clusters)
            if self.k_scores is None and auto_select:
                self.select_k()  # 保留诊断图所需评分
                self.best_k = int(n_clusters)
        elif auto_select:
            self.select_k()
        else:
            self.best_k = 4

        self.kmeans = KMeans(n_clusters=self.best_k, random_state=self.random_state, n_init=10)
        self.labels = self.kmeans.fit_predict(self.X)

        # 画像与智能命名
        self.profile = labeling.cluster_profile(self.rfm, self.labels)
        self.profile = labeling.label_clusters(self.profile)
        self.customers = labeling.assign_labels(self.rfm, self.labels, self.profile)
        self.quality = evaluation.evaluate(self.X, self.labels)
        return self

    # ---------- 结果获取 ----------
    def get_customers(self) -> pd.DataFrame:
        """返回带 cluster / label / value_tier / action 的客户明细表。"""
        self._require_fit()
        return self.customers.copy()

    def get_profile(self) -> pd.DataFrame:
        """返回分群画像表(含标签、规模、占比、建议动作)。"""
        self._require_fit()
        return self.profile.copy()

    def get_quality(self) -> dict:
        """返回聚类质量评估结果。"""
        self._require_fit()
        return dict(self.quality)

    def top_customers(self, label: str, n: int = 10) -> pd.DataFrame:
        """查看某个分群中消费金额最高的 n 个客户。"""
        customers = self.get_customers()
        subset = customers[customers["label"] == label]
        if subset.empty:
            raise ValueError(f"找不到标签为 {label!r} 的分群。可用标签: {customers['label'].unique().tolist()}")
        return subset.nlargest(n, "monetary")

    # ---------- 可视化 ----------
    def plot_k_diagnostics(self):
        """绘制选 K 诊断图;需先调用 select_k() 或 fit()。"""
        if self.k_scores is None:
            self.select_k()
        return plotting.plot_k_diagnostics(self.k_scores)

    def plot_clusters(self):
        """绘制 RFM 三维分群散点图。"""
        self._require_fit()
        return plotting.plot_clusters(self.rfm, self.labels, self.profile)

    def plot_radar(self):
        """绘制分群特征雷达图。"""
        self._require_fit()
        return plotting.plot_radar(self.profile)

    # ---------- 一键报告 ----------
    def report(self) -> str:
        """生成 Markdown 格式的分析报告,可直接贴进周报/文档。"""
        self._require_fit()
        q = self.quality
        quality_text = evaluation.interpret_quality(q["silhouette"])

        lines = [
            "# 用户分群 RFM 聚类分析报告",
            "",
            "## 一、分析概览",
            "",
            f"- 客户总数:**{q['n_samples']}**",
            f"- 聚类数:**{q['n_clusters']}**" + (f"(自动选择,轮廓系数最优)" if self.k_scores is not None else ""),
            f"- 轮廓系数:**{q['silhouette']:.4f}** —— {quality_text}",
            f"- CH 指数:{q['calinski_harabasz']},DB 指数:{q['davies_bouldin']}",
        ]
        if self.k_scores is not None and self.elbow_k is not None and self.elbow_k != self.best_k:
            lines.append(
                f"- 肘部法建议 K=**{self.elbow_k}**,与轮廓系数结果不同时,建议结合业务含义选择。"
            )
        lines += [
            "",
            "## 二、分群画像",
            "",
            "| 分群标签 | 客户数 | 占比 | R(天) | F(次) | M(元) | 价值层级 | 建议动作 |",
            "|---|---:|---:|---:|---:|---:|:---:|---|",
        ]
        for _, row in self.profile.iterrows():
            lines.append(
                f"| {row['label']} | {row['customers']} | {row['share_pct']}% | "
                f"{row['recency_mean']} | {row['frequency_mean']} | {row['monetary_mean']} | "
                f"{row['value_tier']} | {row['action']} |"
            )
        lines += [
            "",
            "## 三、经营建议",
            "",
        ]
        high = self.profile[self.profile["value_tier"] == "高"]
        if not high.empty:
            lines.append(
                f"- **重点维护 {len(high)} 个高价值分群**(共 {int(high['customers'].sum())} 人),"
                "贡献了主要营收,应优先配置 VIP 服务与留存资源。"
            )
        low = self.profile[self.profile["value_tier"] == "低"]
        if not low.empty:
            lines.append(
                f"- **{len(low)} 个低价值分群**(共 {int(low['customers'].sum())} 人)建议低成本触达,"
                "避免过度营销投入。"
            )
        sleepers = self.profile[self.profile["r_index"] >= 1.5]
        if not sleepers.empty:
            lines.append(
                f"- 发现 **{len(sleepers)} 个沉睡倾向分群**,建议启动唤回活动并分析流失原因。"
            )
        lines += [
            "",
            "---",
            "*本报告由 rfm-segment 自动生成。*",
        ]
        return "\n".join(lines)

    # ---------- 内部 ----------
    def _require_fit(self) -> None:
        if self.customers is None:
            raise RuntimeError("请先调用 fit() 完成聚类,再获取结果。")

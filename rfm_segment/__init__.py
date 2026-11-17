"""rfm-segment - 实用的用户分群 RFM 聚类工具箱.

一条龙完成:RFM 指标计算 → 自动选 K(轮廓系数/肘部法) → KMeans 聚类
→ 智能业务命名 → 质量评估 → 客户画像 → 一键报告。

核心入口是 :class:`rfm_segment.RFMSegmenter`,三行代码即可跑完整个工作流::

    seg = RFMSegmenter(orders, user_col="user_id", date_col="order_date", amount_col="amount")
    seg.fit()
    print(seg.report())

设计原则:
    - 不修改原始 DataFrame
    - 参数校验清晰,报错友好
    - 结果可解释:每个分群自动打上业务可读的标签
"""

__version__ = "0.1.0"
__author__ = "alston-peng"

from .core import RFMSegmenter
from . import metrics, optimizer, labeling, evaluation, plotting, utils

__all__ = [
    "RFMSegmenter",
    "metrics",
    "optimizer",
    "labeling",
    "evaluation",
    "plotting",
    "utils",
    "__version__",
]

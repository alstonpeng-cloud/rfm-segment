"""聚类质量评估模块。"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)


def evaluate(X: pd.DataFrame | np.ndarray, labels: pd.Series | list[int]) -> dict:
    """计算聚类质量指标,返回字典.

    - silhouette       : 轮廓系数,[-1, 1],越大越好,>0.5 通常认为结构清晰
    - calinski_harabasz: CH 指数,越大越好
    - davies_bouldin   : DB 指数,越小越好
    - n_clusters / n_samples / sizes : 基础统计
    """
    labels = np.asarray(labels)
    n_clusters = len(np.unique(labels))
    result = {
        "n_clusters": n_clusters,
        "n_samples": len(labels),
        "silhouette": round(float(silhouette_score(X, labels)), 4),
        "calinski_harabasz": round(float(calinski_harabasz_score(X, labels)), 2),
        "davies_bouldin": round(float(davies_bouldin_score(X, labels)), 4),
    }
    sizes = pd.Series(labels).value_counts().sort_index()
    result["cluster_sizes"] = sizes.to_dict()
    result["min_cluster_size"] = int(sizes.min())
    return result


def interpret_quality(silhouette: float) -> str:
    """把轮廓系数转成人类可读的质量描述。"""
    if silhouette >= 0.5:
        return "结构清晰,分群可靠"
    if silhouette >= 0.3:
        return "结构中等,分群有一定参考价值"
    if silhouette >= 0.15:
        return "结构较弱,建议结合业务判断"
    return "分群不明显,建议检查数据或调整特征"

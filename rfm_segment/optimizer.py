"""自动选择最佳聚类数 K.

提供轮廓系数、肘部法(inertia)、Calinski-Harabasz、Davies-Bouldin 四种指标,
默认以轮廓系数为准,并给出肘部法的备选建议。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)


def scan_k(
    X: pd.DataFrame | np.ndarray,
    k_range: range = range(2, 9),
    random_state: int = 42,
    n_init: int = 10,
) -> pd.DataFrame:
    """扫描一系列 K 值,计算各评估指标.

    返回 DataFrame,索引为 k,列为:
        silhouette(越大越好)、inertia(越小越好)、
        calinski_harabasz(越大越好)、davies_bouldin(越小越好)。
    """
    records = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=n_init)
        labels = km.fit_predict(X)
        records.append(
            {
                "k": k,
                "silhouette": silhouette_score(X, labels),
                "inertia": km.inertia_,
                "calinski_harabasz": calinski_harabasz_score(X, labels),
                "davies_bouldin": davies_bouldin_score(X, labels),
            }
        )
    return pd.DataFrame(records).set_index("k")


def best_k(
    scores: pd.DataFrame,
    metric: str = "silhouette",
) -> int:
    """根据指定指标从扫描结果中选出最佳 K.

    metric : {'silhouette', 'calinski_harabasz'} 取最大值;
             {'inertia', 'davies_bouldin'} 取最小值。
    """
    if metric not in scores.columns:
        raise ValueError(f"指标 {metric!r} 不在扫描结果中,可选: {list(scores.columns)}")
    maximize = metric in {"silhouette", "calinski_harabasz"}
    return int(scores[metric].idxmax() if maximize else scores[metric].idxmin())


def elbow_k(scores: pd.DataFrame) -> int:
    """用"最大距离法"从 inertia 曲线自动识别肘部 K.

    连接 inertia 曲线首末两点成直线,找垂距最大的点作为肘部,
    无需额外依赖。适用于 inertia 单调下降的 KMeans 场景。
    """
    ks = scores.index.to_numpy(dtype=float)
    inertia = scores["inertia"].to_numpy(dtype=float)
    if len(ks) < 3:
        return int(ks[np.argmin(inertia)])
    p1 = np.array([ks[0], inertia[0]])
    p2 = np.array([ks[-1], inertia[-1]])
    line = p2 - p1
    line_norm = np.linalg.norm(line)
    if line_norm == 0:
        return int(ks[0])
    # 各点到直线的垂直距离(二维叉积手动计算,兼容 numpy 2.x)
    points = np.column_stack([ks, inertia])
    diff = points - p1
    cross_2d = line[0] * diff[:, 1] - line[1] * diff[:, 0]
    distances = np.abs(cross_2d / line_norm)
    return int(ks[np.argmax(distances)])

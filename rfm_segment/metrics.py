"""RFM 指标计算与预处理模块.

RFM 三个维度:
    - Recency  : 最近一次消费距参考日的天数(越小越好)
    - Frequency: 消费次数(越大越好)
    - Monetary : 消费总金额(越大越好)

KMeans 基于距离度量,对尺度敏感,且 RFM 数据通常右偏,
因此提供 log1p + 标准化预处理,显著提升聚类质量。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .utils import check_frame, resolve_columns


def compute_rfm(
    df: pd.DataFrame,
    user_col: str = "user_id",
    date_col: str = "order_date",
    amount_col: str = "amount",
    order_col: str | None = None,
    reference_date: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """从订单明细计算每个用户的 RFM 指标.

    参数
    ----
    df : DataFrame
        订单明细表,每行一笔订单。
    user_col : 用户标识列。
    date_col : 订单日期列。
    amount_col : 订单金额列。
    order_col : 订单编号列。提供时 frequency 用 nunique(更准确),否则用计数。
    reference_date : 计算 Recency 的参照日期。None 时取数据最大日期 + 1 天,
        这样"最近一天消费"的 R 值为 1。

    返回
    ----
    DataFrame
        索引为 user_id,列为 recency / frequency / monetary。
    """
    check_frame(df)
    cols = [user_col, date_col, amount_col] + ([order_col] if order_col else [])
    resolve_columns(df, cols)

    data = df.copy()
    data[date_col] = pd.to_datetime(data[date_col], errors="coerce")
    data = data.dropna(subset=[user_col, date_col])
    data[amount_col] = pd.to_numeric(data[amount_col], errors="coerce").fillna(0)

    if reference_date is None:
        ref = data[date_col].max() + pd.Timedelta(days=1)
    else:
        ref = pd.Timestamp(reference_date)

    if order_col:
        freq = data.groupby(user_col)[order_col].nunique()
    else:
        freq = data.groupby(user_col).size()

    rfm = data.groupby(user_col).agg(
        recency=(date_col, lambda s: (ref - s.max()).days),
        monetary=(amount_col, "sum"),
    )
    rfm["frequency"] = freq
    rfm = rfm[["recency", "frequency", "monetary"]]
    rfm.index.name = user_col
    return rfm.sort_values("monetary", ascending=False)


def preprocess_rfm(
    rfm: pd.DataFrame,
    log_transform: bool = True,
    scale: bool = True,
) -> tuple[pd.DataFrame, StandardScaler | None]:
    """对 RFM 做 log1p + 标准化,返回 (处理后数据, scaler).

    log1p 缓解右偏分布,StandardScaler 消除量纲差异,二者都能提升 KMeans 效果。
    scaler 保留下来便于后续把聚类中心反变换回原始业务量纲做解释。
    """
    check_frame(rfm)
    X = rfm[["recency", "frequency", "monetary"]].astype(float).copy()
    if log_transform:
        X = np.log1p(X)
    scaler = None
    if scale:
        scaler = StandardScaler()
        X = pd.DataFrame(scaler.fit_transform(X), index=X.index, columns=X.columns)
    return X, scaler


def rfm_scores(rfm: pd.DataFrame) -> pd.DataFrame:
    """为每个用户计算 R/F/M 的 1-5 分位得分(越大越好)及总分.

    Recency 越小越好,故得分反向;Frequency/Monetary 越大越好。
    返回列:R_score, F_score, M_score, total_score。
    """
    check_frame(rfm)
    scores = pd.DataFrame(index=rfm.index)
    # qcut 可能对重复值失败,降级为 rank 后再分箱
    scores["R_score"] = pd.qcut(rfm["recency"].rank(method="first"), 5, labels=[5, 4, 3, 2, 1])
    scores["F_score"] = pd.qcut(rfm["frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
    scores["M_score"] = pd.qcut(rfm["monetary"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
    scores = scores.astype(int)
    scores["total_score"] = scores.sum(axis=1)
    return scores

"""内部通用工具函数。"""

from __future__ import annotations

import numpy as np
import pandas as pd


def check_frame(df: object) -> None:
    """校验输入是否为 DataFrame。"""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"需要一个 pandas.DataFrame,收到 {type(df).__name__}")


def resolve_columns(df: pd.DataFrame, columns: list[str]) -> list[str]:
    """校验列是否存在。"""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"列不存在: {missing}。可用列: {list(df.columns)}")
    return columns


def generate_transactions(
    n_customers: int = 500,
    seed: int = 42,
    reference_date: str = "2025-01-01",
) -> pd.DataFrame:
    """生成带明显分群结构的模拟订单数据,便于演示与测试.

    模拟出 4 类真实客户行为(高价值/高频新客/沉睡大额/低频普通),
    以便 KMeans 能发现清晰的分群。

    返回列:user_id, order_date, amount, order_id
    """
    rng = np.random.default_rng(seed)
    ref = pd.Timestamp(reference_date)
    rows = []
    uid = 0

    # 每类客户: (占比, 订单数范围, 单次金额均值, 最近消费距今范围)
    segments = [
        (0.15, (12, 30), 800, (0, 25)),      # 高价值核心客户
        (0.25, (8, 20), 300, (0, 30)),       # 活跃高频客户
        (0.20, (2, 5), 900, (120, 300)),     # 沉睡大额客户
        (0.40, (1, 4), 120, (10, 180)),      # 低频普通客户
    ]

    for share, freq_range, amt_mean, recency_range in segments:
        count = int(n_customers * share)
        for _ in range(count):
            uid += 1
            user_id = f"U{uid:04d}"
            n_orders = int(rng.integers(freq_range[0], freq_range[1] + 1))
            recency = int(rng.integers(recency_range[0], recency_range[1] + 1))
            # 在 [recency, recency+span] 区间内散布订单日期
            span = max(30, n_orders * 20)
            for j in range(n_orders):
                days_ago = recency + int(rng.integers(0, span))
                order_date = ref - pd.Timedelta(days=days_ago)
                amount = round(max(1.0, rng.normal(amt_mean, amt_mean * 0.25)), 2)
                rows.append(
                    {
                        "user_id": user_id,
                        "order_date": order_date,
                        "amount": amount,
                        "order_id": f"O{uid:04d}-{j:02d}",
                    }
                )
    df = pd.DataFrame(rows)
    # 打乱行顺序,模拟真实流水
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)

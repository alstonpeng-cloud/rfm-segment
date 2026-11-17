"""聚类结果评估与智能业务命名.

将数字化的聚类结果转化为业务专家能直接使用的分群标签,
这是本工具节约时间的核心:省去人工逐个簇看均值、命名、写画像的重复劳动。
"""

from __future__ import annotations

import pandas as pd

from .utils import check_frame


def cluster_profile(
    rfm: pd.DataFrame,
    labels: pd.Series | list[int],
) -> pd.DataFrame:
    """生成每个簇的 RFM 画像:均值、中位数、客户数、占比及相对整体均值的倍数.

    返回 DataFrame,索引为簇编号(按 monetary 均值降序)。
    """
    check_frame(rfm)
    labels = pd.Series(labels, index=rfm.index, name="cluster")
    overall = rfm[["recency", "frequency", "monetary"]].mean()

    rows = []
    for cid, group in rfm.groupby(labels):
        rows.append(
            {
                "cluster": int(cid),
                "customers": len(group),
                "share_pct": round(len(group) / len(rfm) * 100, 2),
                "recency_mean": round(group["recency"].mean(), 1),
                "frequency_mean": round(group["frequency"].mean(), 2),
                "monetary_mean": round(group["monetary"].mean(), 2),
                "r_index": round(group["recency"].mean() / overall["recency"], 2),
                "f_index": round(group["frequency"].mean() / overall["frequency"], 2),
                "m_index": round(group["monetary"].mean() / overall["monetary"], 2),
            }
        )
    profile = pd.DataFrame(rows).sort_values("monetary_mean", ascending=False).reset_index(drop=True)
    return profile


def label_clusters(
    profile: pd.DataFrame,
    threshold: float = 1.0,
) -> pd.DataFrame:
    """基于经典 RFM 8 分法为每个簇生成中文业务标签.

    用 ``r_index`` / ``f_index`` / ``m_index``(相对整体均值的倍数)判断高低:
        - R < threshold → 近期活跃(高),反之沉睡(低)
        - F / M >= threshold 为高,反之为低
    组合出 8 类经典标签,如"重要价值客户""重要挽留客户""一般发展客户"等。

    同时附加 ``value_tier``(高/中/低价值)和 ``action``(建议动作),
    方便专家直接落地运营策略。
    """
    required = {"cluster", "r_index", "f_index", "m_index"}
    if not required.issubset(profile.columns):
        raise ValueError(f"画像表缺少列: {required - set(profile.columns)}")

    out = profile.copy()
    labels, tiers, actions = [], [], []
    for _, row in out.iterrows():
        r_high = row["r_index"] < threshold  # R 越小越好
        f_high = row["f_index"] >= threshold
        m_high = row["m_index"] >= threshold
        label, tier, action = _classify(r_high, f_high, m_high)
        labels.append(label)
        tiers.append(tier)
        actions.append(action)
    out["label"] = labels
    out["value_tier"] = tiers
    out["action"] = actions
    return out


def _classify(r_high: bool, f_high: bool, m_high: bool) -> tuple[str, str, str]:
    """RFM 高低组合 → (标签, 价值层级, 建议动作)。"""
    table = {
        (True, True, True): ("重要价值客户", "高", "VIP 权益维护,防止流失"),
        (False, True, True): ("重要保持客户", "高", "主动唤回,了解流失原因"),
        (True, False, True): ("重要发展客户", "高", "提升频次,交叉销售"),
        (False, False, True): ("重要挽留客户", "中", "重点挽留,大额专属优惠"),
        (True, True, False): ("一般价值客户", "中", "维持关怀,引导提升客单"),
        (False, True, False): ("一般保持客户", "中", "低频唤回,优惠券激活"),
        (True, False, False): ("一般发展客户", "低", "培育习惯,新手引导"),
        (False, False, False): ("一般挽留客户", "低", "低成本触达或放弃"),
    }
    return table[(r_high, f_high, m_high)]


def assign_labels(
    rfm: pd.DataFrame,
    labels: pd.Series | list[int],
    profile: pd.DataFrame,
) -> pd.DataFrame:
    """把簇标签映射回每个客户,返回带 cluster / label / value_tier 的客户表."""
    check_frame(rfm)
    labels = pd.Series(labels, index=rfm.index, name="cluster")
    label_map = profile.set_index("cluster")[["label", "value_tier", "action"]]
    out = rfm.copy()
    out["cluster"] = labels
    out = out.join(label_map, on="cluster")
    return out

"""rfm-segment 单元测试."""

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from rfm_segment import RFMSegmenter, evaluation, labeling, metrics, optimizer, plotting, utils


@pytest.fixture(scope="module")
def transactions():
    return utils.generate_transactions(n_customers=300, seed=0)


@pytest.fixture(scope="module")
def fitted(transactions):
    seg = RFMSegmenter(transactions, "user_id", "order_date", "amount", "order_id")
    seg.fit()
    return seg


# ---------------- metrics ----------------
def test_compute_rfm_shape(transactions):
    rfm = metrics.compute_rfm(transactions, "user_id", "order_date", "amount", "order_id")
    assert rfm.index.name == "user_id"
    assert list(rfm.columns) == ["recency", "frequency", "monetary"]
    assert len(rfm) == transactions["user_id"].nunique()
    assert (rfm["recency"] >= 0).all()


def test_compute_rfm_reference_date(transactions):
    rfm = metrics.compute_rfm(transactions, "user_id", "order_date", "amount", reference_date="2025-01-01")
    assert (rfm["recency"] >= 1).all()
    assert rfm["recency"].min() >= 1


def test_compute_rfm_bad_column(transactions):
    with pytest.raises(KeyError):
        metrics.compute_rfm(transactions, "nope", "order_date", "amount")


def test_preprocess_rfm():
    rfm = pd.DataFrame({"recency": [1, 10, 100], "frequency": [1, 2, 3], "monetary": [10, 100, 1000]})
    X, scaler = metrics.preprocess_rfm(rfm)
    assert scaler is not None
    assert np.allclose(X.mean().values, 0, atol=1e-6)
    # StandardScaler 用总体标准差(ddof=0),pandas 默认 ddof=1
    assert np.allclose(X.std(ddof=0).values, 1, atol=1e-6)


def test_preprocess_no_scale():
    rfm = pd.DataFrame({"recency": [1, 10], "frequency": [1, 2], "monetary": [10, 100]})
    X, scaler = metrics.preprocess_rfm(rfm, scale=False)
    assert scaler is None
    assert X["recency"].iloc[0] == np.log1p(1)


def test_rfm_scores():
    rfm = pd.DataFrame({
        "recency": range(1, 21),
        "frequency": [1, 2] * 10,
        "monetary": list(range(10, 210, 10)),
    })
    scores = metrics.rfm_scores(rfm)
    assert "total_score" in scores.columns
    assert scores["R_score"].between(1, 5).all()


# ---------------- optimizer ----------------
def test_scan_k(fitted):
    scores = fitted.k_scores
    assert isinstance(scores, pd.DataFrame)
    assert set(scores.columns) == {"silhouette", "inertia", "calinski_harabasz", "davies_bouldin"}
    assert len(scores) == 7


def test_best_k(fitted):
    assert fitted.best_k in fitted.k_scores.index
    assert optimizer.best_k(fitted.k_scores, "inertia") in fitted.k_scores.index


def test_elbow_k(fitted):
    assert fitted.elbow_k in fitted.k_scores.index


def test_best_k_invalid_metric(fitted):
    with pytest.raises(ValueError):
        optimizer.best_k(fitted.k_scores, "unknown")


# ---------------- labeling ----------------
def test_cluster_profile(fitted):
    p = fitted.profile
    assert "label" in p.columns
    assert p["customers"].sum() == len(fitted.rfm)
    assert np.isclose(p["share_pct"].sum(), 100, atol=0.1)


def test_all_labels_valid(fitted):
    valid = {
        "重要价值客户", "重要保持客户", "重要发展客户", "重要挽留客户",
        "一般价值客户", "一般保持客户", "一般发展客户", "一般挽留客户",
    }
    assert set(fitted.profile["label"]).issubset(valid)


def test_assign_labels(fitted):
    c = fitted.customers
    assert {"cluster", "label", "value_tier", "action"}.issubset(c.columns)
    assert len(c) == len(fitted.rfm)


def test_classify_table():
    assert labeling._classify(True, True, True)[0] == "重要价值客户"
    assert labeling._classify(False, False, False)[0] == "一般挽留客户"


# ---------------- evaluation ----------------
def test_evaluate(fitted):
    q = fitted.quality
    assert -1 <= q["silhouette"] <= 1
    assert q["n_samples"] == len(fitted.rfm)
    assert sum(q["cluster_sizes"].values()) == q["n_samples"]


def test_interpret_quality():
    assert "清晰" in evaluation.interpret_quality(0.7)
    assert "不明显" in evaluation.interpret_quality(0.05)


# ---------------- core ----------------
def test_report(fitted):
    report = fitted.report()
    assert "# 用户分群 RFM 聚类分析报告" in report
    assert "轮廓系数" in report
    assert "经营建议" in report


def test_top_customers(fitted):
    label = fitted.profile["label"].iloc[0]
    top = fitted.top_customers(label, n=3)
    assert len(top) <= 3
    assert (top["label"] == label).all()


def test_get_customers_no_fit(transactions):
    seg = RFMSegmenter(transactions)
    with pytest.raises(RuntimeError):
        seg.get_customers()


def test_fixed_n_clusters(transactions):
    seg = RFMSegmenter(transactions).fit(n_clusters=5)
    assert seg.best_k == 5
    assert seg.quality["n_clusters"] == 5


def test_original_df_unchanged(transactions):
    before = transactions.copy()
    RFMSegmenter(transactions).fit()
    pd.testing.assert_frame_equal(transactions, before)


# ---------------- plotting ----------------
def test_plots(fitted, tmp_path):
    assert plotting.plot_k_diagnostics(fitted.k_scores) is not None
    assert plotting.plot_clusters(fitted.rfm, fitted.labels, fitted.profile) is not None
    fig = plotting.plot_radar(fitted.profile)
    fig.savefig(tmp_path / "radar.png")
    assert (tmp_path / "radar.png").exists()

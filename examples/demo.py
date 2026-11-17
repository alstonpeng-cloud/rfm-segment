"""rfm-segment 使用示例.

运行: python examples/demo.py
"""

from pathlib import Path

from rfm_segment import RFMSegmenter, utils

OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)


def main() -> None:
    # 1. 生成一份带清晰分群结构的模拟订单数据(实际使用换成自己的订单表)
    orders = utils.generate_transactions(n_customers=600, seed=42)
    print(f"订单数: {len(orders)}, 客户数: {orders['user_id'].nunique()}")

    # 2. 三行搞定全流程:计算 RFM → 自动选 K → KMeans 聚类 → 智能命名 → 评估
    seg = RFMSegmenter(
        orders,
        user_col="user_id",
        date_col="order_date",
        amount_col="amount",
        order_col="order_id",
    )
    seg.fit()

    # 3. 查看自动选出的最佳 K 与质量
    print(f"\n最佳 K: {seg.best_k}, 肘部建议: {seg.elbow_k}")
    print(f"轮廓系数: {seg.quality['silhouette']}")
    print("\n选 K 评分:")
    print(seg.k_scores.round(3))

    # 4. 查看带业务标签的分群画像
    print("\n分群画像:")
    print(seg.get_profile()[["label", "customers", "share_pct", "recency_mean", "frequency_mean", "monetary_mean", "value_tier"]].to_string(index=False))

    # 5. 一键生成 Markdown 报告
    report = seg.report()
    (OUT / "rfm_report.md").write_text(report, encoding="utf-8")
    print(f"\n报告已保存: {OUT / 'rfm_report.md'}")
    print("\n" + "=" * 60)
    print(report)
    print("=" * 60)

    # 6. 客户明细导出
    seg.get_customers().to_csv(OUT / "customers.csv", index=False, encoding="utf-8-sig")
    print(f"客户明细已保存: {OUT / 'customers.csv'}")

    # 7. 可视化(保存为图片)
    seg.plot_k_diagnostics().savefig(OUT / "k_diagnostics.png", dpi=120, bbox_inches="tight")
    seg.plot_radar().savefig(OUT / "radar.png", dpi=120, bbox_inches="tight")
    seg.plot_clusters().savefig(OUT / "clusters.png", dpi=120, bbox_inches="tight")
    print(f"图表已保存到 {OUT}/")


if __name__ == "__main__":
    main()

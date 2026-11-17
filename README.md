# rfm-segment

> 实用的用户分群 RFM 聚类工具箱 —— 从订单流水到可直接落地的分群运营策略

把 RFM 客户分群的完整工作流压缩到三行代码。针对实际业务场景设计,目的只有一个:**让领域专家把时间花在制定策略上,而不是重复写数据预处理和聚类样板代码。**

> 数据科学项目打卡清单 · 第二阶段 ML「用户分群 RFM 聚类」打卡作品。

## 为什么能节约时间

传统做一次 RFM 分群,专家要手动:清洗订单 → 算 R/F/M → 处理偏态和量纲 → 试多个 K → 跑 KMeans → 逐簇看均值并命名 → 写画像和报告 → 画图。本工具把这条链路全部自动化:

| 痛点 | 本工具的解决方式 |
|---|---|
| 每次重复写 RFM 计算 | `compute_rfm()` 一行搞定,支持自定义列名与参照日期 |
| 不知道 K 取几 | 轮廓系数 + 肘部法 + CH + DB 四指标自动扫描推荐 |
| RFM 右偏、量纲不一导致聚类差 | 内置 log1p + 标准化预处理 |
| 聚类结果是数字,看不懂 | 自动套用经典 8 分法打上「重要价值客户」等业务标签,并给出建议动作 |
| 还要手写分析报告 | `report()` 一键生成含画像表与经营建议的 Markdown |
| 还要自己画图 | 三个可视化函数直接出选 K 图、3D 散点、雷达图 |

## 安装

```bash
pip install -e .          # 可编辑安装
pip install -e ".[dev]"   # 含 pytest
```

依赖:`pandas>=2.0`、`numpy>=1.24`、`scikit-learn>=1.3`、`scipy`、`matplotlib`。

## 三行上手

```python
from rfm_segment import RFMSegmenter

seg = RFMSegmenter(orders, user_col="user_id", date_col="order_date", amount_col="amount")
seg.fit()                       # 自动选 K + 聚类 + 命名 + 评估
print(seg.report())             # 一键 Markdown 报告
```

`orders` 是订单明细表,每行一笔订单,至少含用户 ID、订单日期、金额三列。

## 完整用法

```python
from rfm_segment import RFMSegmenter, utils

orders = utils.generate_transactions(n_customers=600)  # 演示数据;实际换成自己的

seg = RFMSegmenter(
    orders,
    user_col="user_id",
    date_col="order_date",
    amount_col="amount",
    order_col="order_id",       # 可选,提供后 Frequency 用订单号去重更准确
    reference_date="2025-01-01",# 可选,默认取最大日期+1天
)
seg.fit()

seg.best_k                 # 轮廓系数最优的 K
seg.elbow_k                # 肘部法建议的 K
seg.k_scores               # 各 K 的评估指标表

seg.get_profile()          # 分群画像:标签、人数、占比、RFM 均值、建议动作
seg.get_customers()        # 客户明细:每个用户带上分群标签
seg.get_quality()          # 轮廓系数、CH、DB 等质量指标

seg.top_customers("重要价值客户", n=10)   # 查看某分群的高价值客户

seg.plot_k_diagnostics()   # 选 K 诊断图
seg.plot_clusters()        # RFM 3D 散点图
seg.plot_radar()           # 分群特征雷达图

seg.report()               # Markdown 报告
```

也可指定簇数跳过自动选择:`seg.fit(n_clusters=5)`。

完整示例见 [`examples/demo.py`](examples/demo.py),运行后会在 `examples/output/` 生成报告、客户明细 CSV 和三张图表。

## 智能业务标签规则

基于各簇 RFM 均值相对整体均值的倍数(`r_index / f_index / m_index`)套用经典 8 分法:

| R(活跃度) | F(频次) | M(金额) | 标签 | 建议动作 |
|:---:|:---:|:---:|---|---|
| 高 | 高 | 高 | 重要价值客户 | VIP 权益维护,防止流失 |
| 低 | 高 | 高 | 重要保持客户 | 主动唤回,了解流失原因 |
| 高 | 低 | 高 | 重要发展客户 | 提升频次,交叉销售 |
| 低 | 低 | 高 | 重要挽留客户 | 重点挽留,大额专属优惠 |
| 高 | 高 | 低 | 一般价值客户 | 维持关怀,引导提升客单 |
| 低 | 高 | 低 | 一般保持客户 | 低频唤回,优惠券激活 |
| 高 | 低 | 低 | 一般发展客户 | 培育习惯,新手引导 |
| 低 | 低 | 低 | 一般挽留客户 | 低成本触达或放弃 |

注:R 越小越好,故 `r_index < 1` 判为"高活跃"。

## 模块结构

```
rfm-segment/
├── rfm_segment/
│   ├── core.py         # RFMSegmenter 主类(核心入口)
│   ├── metrics.py      # RFM 计算、log/标准化、RFM 评分
│   ├── optimizer.py    # 自动选 K(轮廓/肘部/CH/DB)
│   ├── labeling.py     # 聚类画像、8 分法智能命名、标签映射
│   ├── evaluation.py   # 聚类质量评估
│   ├── plotting.py     # 可视化
│   └── utils.py        # 演示数据生成、校验
├── examples/demo.py
├── tests/
├── pyproject.toml
└── README.md
```

## 测试

```bash
pytest tests/ -q
```

22 个单元测试覆盖四大核心流程与边界情况,基于真实模拟数据验证。

## License

闭源项目,保留所有权利。未经许可不得复制、修改或分发。

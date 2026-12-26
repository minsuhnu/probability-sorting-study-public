<div align="center">

# Probability & Statistical Reliability of Robotic Sorting

### 不完整视觉特征下机器人分拣识别可靠性的概率统计分析

**Hunan University · Robotics Engineering · Probability and Mathematical Statistics C**

王永晨 · 宁国　|　机器人工程<br>
2026–2027 学年第一学期　·　课程研究报告 V4　·　2026-12-26

[**阅读全文（GitHub）**](REPORT.md) · [**公开报告 PDF**](report.pdf) · [**完整复现包**](reproducibility.zip) · [**复现审核**](REVIEW.md)

</div>

<p align="center"><img src="figures/main_figure.svg" alt="从真实豆粒形态特征、联合概率建模到固定测试集缺失风险评价的研究流程" width="100%"></p>
<p align="center"><sub>图 1　真实数据、联合概率模型与固定测试集的缺失风险。概念示意由原生 SVG 重绘，条形数值来自实际实验。</sub></p>

---

## Abstract · 摘要

自动化分拣中的观测不完整问题不仅涉及缺失信息的数量，也涉及被删除信息的判别价值。本研究在 UCI Dry Bean 公开数据集中选取 DERMASON 与 SIRA 两类 6,182 条记录，构建三特征、四分箱的联合频数贝叶斯分类器，采用边缘化处理缺失观测。在同一 1,855 条留出测试记录上比较等量、不同内容的人工缺失，并进一步通过全概率公式及独立伯努利试验解释随机删除条件下的误判风险。

**主要发现：缺面积时误判率由 11.16% 增至 34.61%，配对差 +23.45 个百分点（近似 95% CI：21.00–25.90 pp）。** 缺长宽比和缺凸实度的总体差异均未达到显著水平，但类别风险可能重新分配。随机删除的理论期望为 19.10%，与 20 次随机删除的平均值 19.07% 接近。

> 研究范围是公开视觉形态数据的离线分类实验，不代表真实机器人抓取、运动或分拣执行性能。

## Experiment · 实验概览

| 6,182 | 4,327 | 1,855 | 11,130 |
|:---:|:---:|:---:|:---:|
| 清洗后记录 | 训练记录 | 固定留出记录 | 逐条独立复算的预测 |

1. 对原始 13,611 条、16 特征、7 类公开数据去重并核查；选定两类、三个形态特征。
2. 训练集分层划分、四分位分箱、联合频数平滑；缺失时沿缺失维求和，不填零、不重新优化模型。
3. 固定同一测试集比较六个条件，报告误判率、类别风险、配对差、Wilson 区间、McNemar 精确检验及 Holm 校正。
4. 以全概率公式计算等概率随机删除风险，用分组二项分布卷积与逐条独立伯努利递推交叉验证。

[实验预先固定的分析协议](methods/protocol.md)　·　[查看完整方法与数学推导](REPORT.md#3-联合概率模型与缺失处理)

## Results · 主要结果

<p align="center"><img src="figures/error_intervals.svg" alt="误判率及名义95% Wilson置信区间" width="78%"></p>

| 观测条件 | 错误数 / 1,855 | 误判率 | 准确率 | 相对完整的差值 |
|:--|--:|--:|--:|--:|
| 完整特征 | 207 | 11.16% | 88.84% | — |
| **缺面积** | **642** | **34.61%** | 65.39% | **+23.45 pp** |
| 缺长宽比 | 203 | 10.94% | 89.06% | −0.22 pp |
| 缺凸实度 | 218 | 11.75% | 88.25% | +0.59 pp |
| 随机缺一项 | 374 | 20.16% | 79.84% | +9.00 pp |
| 仅类先验 | 791 | 42.64% | 57.36% | +31.48 pp |

<p align="center"><img src="figures/random_mask_exact_distribution.svg" alt="固定测试集随机删除误判数的精确条件分布" width="78%"></p>

- **全概率核验：** 随机删除理论期望 354.33 次，单次实验 374 次，位于精确条件预测区间 [329, 380] 内；此区间不是总体置信区间。
- **稳健性核查：** 3/4/5 分箱及五次追加分层划分的结果保持一致方向；并非外部独立验证。
- **课程统计与可复现性：** 19 份重新生成的结果文件与冻结版字节一致，另外 3 份历史日志原样保留。全部六组精确 p 值与校正独立核验通过。

[原始统计指标](results/metrics.csv) · [配对比较](results/paired_comparisons.csv) · [条件分布统计](results/total_probability_extension.json) · [划分敏感性](results/posthoc_split_sensitivity.csv)

## Paper · 在线阅读与附件

| 资源 | 内容 |
|:--|:--|
| [REPORT.md](REPORT.md) | GitHub 可阅读的完整正文、公式、表格、图与文献（含章节导航） |
| [公开报告 PDF（9 页）](report.pdf) | 正式论文式 A4 排版；公开科研版；不含学号 |
| [完整实验复现包 ZIP](reproducibility.zip) | 代码、公开数据、实验协议、全部结果、矢量图、PDF 编排源文件与第四轮日志 |
| [figures/](figures/) | 六幅 SVG 矢量图；图 1 同时提供[可编辑源图](figures/main_figure_editable.svg) |
| [REVIEW.md](REVIEW.md) | 重新运行与数学审计说明 |
| [文献与资料导读](相关文献与资料导读.md) | 延伸阅读与数据来源 |

## Reproducibility · 复现

下载 ZIP 并解压，进入 `probability_sorting_study/`，在 Python 3.12 环境安装 `requirements.txt` 后执行：

```bash
sha256sum -c protocol.sha256
python experiment.py
python verify.py
python audit_review.py
python probability_extension.py
python verify_extension.py
python report_v4/independent_final_audit.py
```

数据来自 [UCI Dry Bean Dataset](https://doi.org/10.24432/C50S4B)（CC BY 4.0）；全部实验可在普通 CPU 上离线执行。统计结果具有明确的模型与数据边界，研究仍是课程学习报告，不声称已发表或完成实体机器人验证。

---

<sub>Public research mirror · V4 · 公开版，已移除学号与行政班级；课程原件另行私有保存。</sub>

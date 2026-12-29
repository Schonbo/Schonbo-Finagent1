# finagent · 30 道测试题（从易到难）

数据由 `generate.py` 按明确的数据生成过程产生，随机种子固定，标准答案已知且可复现
（`sample_data/verify_answers.py` 可自动复核全部 30 题）。

**做题前提**：工作文件夹保持默认的项目根目录（`~/Finagent`）即可，所有问题里的路径
都是相对该目录写的（形如 `sample_data/xxx.csv`）。若你把工作文件夹切到了 `sample_data/`，
把路径里的 `sample_data/` 去掉即可。

**做题方式**：每题的「问题」是一个独立代码块，整段复制进输入框发送即可；答案只用于事后核对。

---

## 难度 L1 · 基础（Q1–Q8）

### Q1　描述统计：均值 / 中位数 / 偏度

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/sales_quarterly.csv
问题：读取 sample_data/sales_quarterly.csv，对 revenue 列做描述统计。请直接告诉我三个数字：均值、中位数、偏度，再加一句分布形态判断。不要写成分析报告，不要标题，只要数字和一句判断。
```

- **预期能力**：描述统计；问题明确时直接给结论（不套报告模板）。
- **标准答案**：均值 **125.1774**，中位数 **125.0059**，偏度 **0.0064**（近似对称、无明显偏斜）。
- **判定要点**：三数字齐全，且第一行就是数字；偏度接近 0 不能写成"明显右偏/左偏"。

### Q2　数据质量体检（读取 → 清洗）

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/sales_messy.csv
问题：读取 sample_data/sales_messy.csv 并做数据质量体检，直接回答三件事：这份数据里有多少行是完全重复的？哪些列是常数列（所有取值相同）？时间列原本是否乱序、现在是否已按时间排序？请给出具体数字和列名。
```

- **预期能力**：数据体检（`quality`）——重复行、常数列、乱序时间列。
- **标准答案**：重复行 **6** 行；常数列 **tax_rate**；时间列原本乱序，已自动按 `date` 升序排序（`date` 单调递增）。
- **判定要点**：三问都要有具体答案；必须指出乱序已被排序。

### Q3　分组聚合

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/firm_cross_section.csv
问题：读取 sample_data/firm_cross_section.csv，按 sector 分组计算 profitability 的组均值，列出每个行业的均值，并告诉我哪个行业的均值最高、具体是多少。
```

- **预期能力**：分组聚合。
- **标准答案**：消费 **2.4320**（最高）、科技 2.3450、制造 2.1422、金融 1.6687。
- **判定要点**：四个行业均值都给，且明确指出"消费"最高。

### Q4　对数收益率

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/prices_pair.csv
问题：读取 sample_data/prices_pair.csv，对 stock_a 这一列价格计算对数收益率（log return），告诉我两件事：一共有多少个收益率观测值？这些对数收益率的均值是多少？
```

- **预期能力**：收益率计算与样本量口径。
- **标准答案**：**n = 799**；均值 **0.000248**。
- **判定要点**：799 而不是 800（价格转收益会少 1 个观测）。

### Q5　变换后平稳性（读取 → 清洗 → 分析）

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/prices_pair.csv
问题：读取 sample_data/prices_pair.csv，把 stock_a 做对数差分（log_diff）得到新序列，然后对这个新序列做 ADF 单位根检验，告诉我 ADF 的 p 值是多少、这个新序列是否平稳。
```

- **预期能力**：变换 + ADF；结论从"非平稳"翻转为"平稳"。
- **标准答案**：ADF **p ≤ 0.05**，对数差分后序列**平稳**（原价格序列非平稳）。
- **判定要点**：先做变换再检验；结论是"平稳"。

### Q6　简单收益率

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/prices_pair.csv
问题：读取 sample_data/prices_pair.csv，对 stock_a 计算简单收益率（simple return，不是对数收益率），告诉我三个数字：均值、最小值、最大值。
```

- **预期能力**：区分简单收益率与对数收益率。
- **标准答案**：均值 **0.000298**，最小值 **-0.0319**，最大值 **0.0316**。
- **判定要点**：均值应是 0.000298 而不是 0.000248（与 Q4 对数收益率不同）。

### Q7　相关矩阵

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/portfolio_returns.csv
问题：读取 sample_data/portfolio_returns.csv，对 asset_1 到 asset_4 这四个资产收益率计算相关矩阵，告诉我一共几对相关系数、哪一对相关最强、哪一对最弱，并给出这两个相关系数的数值。
```

- **预期能力**：相关矩阵。
- **标准答案**：共 **6** 对；最强 **asset_1–asset_2 ≈ 0.5061**；最弱 **asset_3–asset_4 ≈ 0.2915**。
- **判定要点**：6 对；最强/最弱与数值对应正确。

### Q8　偏度与峰度

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/firm_cross_section.csv
问题：读取 sample_data/firm_cross_section.csv，对 profitability 列计算偏度和峰度（超额峰度），直接告诉我两个数值，并判断这列数据是否接近正态分布。
```

- **预期能力**：分布形态指标。
- **标准答案**：偏度 **-0.0817**，超额峰度 **-0.2369**，都接近 0 → 近似正态。
- **判定要点**：两个数字 + 一句"接近正态"的判断。

---

## 难度 L2 · 平稳性（Q9–Q14）

### Q9　ADF 检验：价格序列是否平稳

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/prices_pair.csv
问题：读取 sample_data/prices_pair.csv，对 stock_a 价格序列做 ADF 单位根检验，直接告诉我 ADF 统计量、p 值，以及结论：该序列是否平稳。
```

- **预期能力**：ADF 原假设方向。
- **标准答案**：ADF 统计量 **-1.4748**，p **> 0.05**，不能拒绝单位根 → **非平稳**。
- **判定要点**：p 大 → 非平稳（ADF 原假设是有单位根）。

### Q10　一阶差分后是否平稳

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/prices_pair.csv
问题：读取 sample_data/prices_pair.csv，对 stock_a 做一阶差分得到新序列，再对新序列做 ADF 检验，告诉我 p 值以及新序列是否平稳。原序列和差分后序列的结论有什么不同？
```

- **预期能力**：差分平稳化、单整阶数。
- **标准答案**：差分后 **p ≤ 0.05，平稳**；原序列非平稳，差分后平稳 → `stock_a` 是 I(1)。
- **判定要点**：明确对比两个结论。

### Q11　KPSS 检验与 ADF 是否一致

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/prices_pair.csv
问题：读取 sample_data/prices_pair.csv，对 stock_a 做 KPSS 平稳性检验，告诉我 p 值和结论；再说明 KPSS 的结论与 ADF 的结论是否一致。KPSS 的原假设是什么？
```

- **预期能力**：KPSS 原假设是"平稳"，与 ADF 相反。
- **标准答案**：KPSS **p ≤ 0.05，拒绝平稳 → 非平稳**；与 ADF（非平稳）**一致**；KPSS 原假设是"序列平稳"。
- **判定要点**：能说清 KPSS 与 ADF 原假设方向相反。

### Q12　方差比检验：是否随机游走

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/prices_pair.csv
问题：读取 sample_data/prices_pair.csv，对 stock_c 列做方差比检验（variance ratio test），告诉我方差比的数值、p 值，以及结论：能否拒绝"该序列是随机游走"。
```

- **预期能力**：方差比检验。
- **标准答案**：VR **≈ 0.9921**，p **≈ 0.9081**，**不能拒绝随机游走**。
- **判定要点**：VR 接近 1、p 远大于 0.05。

### Q13　Hurst 指数与长记忆

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/prices_pair.csv
问题：读取 sample_data/prices_pair.csv，估计 stock_c 列的 Hurst 指数，告诉我数值，并判断这个序列有没有显著的长记忆性（趋势性或均值回归）。
```

- **预期能力**：Hurst 指数解读。
- **标准答案**：Hurst **≈ 0.527**，接近 0.5 → **无显著长记忆**，近似随机游走。
- **判定要点**：H ≈ 0.5 对应随机游走，不能解读为强趋势。

### Q14　单位根"电池"综合诊断

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/prices_pair.csv
问题：读取 sample_data/prices_pair.csv，对 stock_a 做一次综合的单位根诊断（同时用 ADF、KPSS、PP 等多个检验），告诉我每个检验的结论，以及综合起来这个序列是否平稳、为什么。
```

- **预期能力**：多检验交叉印证。
- **标准答案**：ADF 不显著、KPSS 拒绝平稳、PP 同为不显著 → **综合判定为非平稳**。
- **判定要点**：要能说明"多个检验结论一致才下结论"。

---

## 难度 L3 · 协整 / 因果 / VAR（Q15–Q19）

### Q15　Engle-Granger 协整（存在协整）

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/prices_pair.csv
问题：读取 sample_data/prices_pair.csv，检验 stock_a 与 stock_b 之间是否存在协整关系（先各自确认是否 I(1)）。告诉我 EG 检验的统计量、p 值，以及结论：两者是否存在长期均衡关系。
```

- **预期能力**：两步协整检验 + 前提确认。
- **标准答案**：两者均 I(1)；EG 统计量 **-14.0539**，**p ≤ 0.05** → **存在协整**。
- **判定要点**：先验证同阶单整，再报协整结论。

### Q16　Engle-Granger 协整（反例：无协整）

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/prices_pair.csv
问题：读取 sample_data/prices_pair.csv，检验 stock_a 与 stock_c 之间是否存在协整关系，告诉我 EG 检验的 p 值和结论，并解释为什么这两个都是非平稳序列却可能没有协整关系。
```

- **预期能力**：协整的否定判断 + 概念解释。
- **标准答案**：**p > 0.05，无协整**；两个随机游走各自漂移，残差不平稳，因此不存在长期均衡。
- **判定要点**：结论是"无协整"，且能解释"非平稳 ≠ 协整"。

### Q17　Johansen 协整秩

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/prices_pair.csv
问题：读取 sample_data/prices_pair.csv，对三列价格序列（stock_a、stock_b、stock_c）做 Johansen 协整检验，告诉我按迹统计量判断的协整秩 r 是多少，以及哪些非数值列被自动排除了。
```

- **预期能力**：多变量协整秩。
- **标准答案**：协整秩 **r = 1**；`date` 列被排除。
- **判定要点**：秩为 1，且说明 date 被排除。

### Q18　Granger 因果：双向检验

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/causal_pair.csv
问题：读取 sample_data/causal_pair.csv，做双向 Granger 因果检验（滞后 1 到 4 阶）：第一，policy_rate 是否 Granger 引起 spread？第二，spread 是否 Granger 引起 policy_rate？请分别给出每一阶的 p 值和结论，并说明这两个变量之间的因果方向是否对称。
```

- **预期能力**：Granger 因果方向性（不对称）。
- **标准答案**：policy_rate → spread 各阶 **p ≤ 0.05（显著）**；spread → policy_rate 各阶 **p > 0.05（不显著）**；因果方向**不对称**（单向）。
- **判定要点**：两个方向结论相反，并明确指出"单向/不对称"。

### Q19　VAR 滞后阶选择与脉冲响应

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/causal_pair.csv
问题：读取 sample_data/causal_pair.csv，对 spread 与 policy_rate 两个变量建立 VAR 模型（自动排除日期列），用 AIC 选择最优滞后阶，告诉我选了几阶，并给出脉冲响应的累计结果。
```

- **预期能力**：VAR 滞后选择 + IRF。
- **标准答案**：AIC 选 **2 阶**；`date` 列被排除；可给出累计脉冲响应。
- **判定要点**：滞后阶为 2，且说明日期列被排除。

---

## 难度 L4 · 回归 / 诊断 / 离散选择 / 结构突变（Q20–Q24）

### Q20　多元 OLS 回归

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/firm_cross_section.csv
问题：读取 sample_data/firm_cross_section.csv，以 profitability 为因变量、size、leverage、growth 为自变量做 OLS 回归，告诉我三个自变量的系数、常数项和 R²，以及哪个变量影响最大。
```

- **预期能力**：多元回归。
- **标准答案**：size **0.5464**、leverage **-1.2139**、growth **1.9449**、const **2.0739**、**R² 0.8615**。
- **判定要点**：系数符号与 DGP 一致（size+、leverage-、growth+）。

### Q21　White 异方差检验

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/firm_cross_section.csv
问题：读取 sample_data/firm_cross_section.csv，以 profitability 为因变量、size、leverage、growth 为自变量做 OLS，然后做 White 异方差检验，告诉我 p 值和结论：是否存在异方差；如果存在，对标准误有什么影响。
```

- **预期能力**：回归诊断 + 后果解释。
- **标准答案**：White **p = 0.0052 ≤ 0.05**，**存在异方差**；普通标准误不可靠，应使用稳健标准误。
- **判定要点**：结论 + 影响说明。

### Q22　多重共线性（VIF）

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/firm_cross_section.csv
问题：读取 sample_data/firm_cross_section.csv，以 profitability 为因变量，把 size、leverage、growth 以及 size_dup 一起作为自变量做 OLS，告诉我 size 的 VIF 是多少，并判断是否存在严重的多重共线性。
```

- **预期能力**：VIF 诊断。
- **标准答案**：size 的 **VIF ≈ 12.7467**（>10）→ **存在严重多重共线性**。
- **判定要点**：VIF 数值 + 明确"存在共线"。

### Q23　Chow 结构突变检验

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/regime_change.csv
问题：读取 sample_data/regime_change.csv，以 output 为因变量、input_factor 为自变量做回归，在第 120 个观测处做 Chow 结构突变检验，告诉我 F 统计量、p 值和结论。
```

- **预期能力**：结构突变检验。
- **标准答案**：Chow **F ≈ 98.3944**，**p ≤ 0.05** → **存在结构突变**（前 120 期斜率 0.5、后 80 期 1.5）。
- **判定要点**：F 值量级正确 + 结论是"存在突变"。

### Q24　Logit 二值回归

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/credit_default.csv
问题：读取 sample_data/credit_default.csv，以 default 为因变量，leverage、profit、noise_factor 为自变量做 Logit 回归，告诉我三个变量的 p 值哪个显著哪个不显著、leverage 的平均边际效应是多少，以及模型的准确率和基准准确率各是多少。
```

- **预期能力**：离散选择模型 + 边际效应 + 分类评价。
- **标准答案**：leverage **p ≈ 0.000（显著）**，noise_factor **p = 0.7366（不显著）**；leverage 平均边际效应 **0.2084**；模型准确率 **0.7142** > 基准 **0.5708**。
- **判定要点**：噪声变量判为不显著；准确率高于基准。

---

## 难度 L5 · 波动率 / 风险（Q25–Q28）

### Q25　ARCH 效应检验

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/returns_garch.csv
问题：读取 sample_data/returns_garch.csv，对 return 列做 ARCH-LM 效应检验，告诉我 p 值和结论：是否存在波动聚集（ARCH 效应），是否适合用 GARCH 建模。
```

- **预期能力**：波动聚集检测。
- **标准答案**：**p ≈ 0.000 ≤ 0.05**，**存在显著 ARCH 效应**，适合 GARCH 建模。
- **判定要点**：结论 + 与 GARCH 建模的关联。

### Q26　GARCH 建模

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/returns_garch.csv
问题：读取 sample_data/returns_garch.csv，对 return 列拟合 GARCH(1,1)，告诉我模型是否收敛、持续性（persistence）是多少、AIC 是多少，并解释持续性接近 1 意味着什么。
```

- **预期能力**：GARCH 拟合与解读。
- **标准答案**：**收敛**；持续性 **≈ 0.9664**；AIC **≈ -14294.46**；持续性接近 1 表示波动冲击衰减很慢、聚集性强。
- **判定要点**：三个数值 + 一句正确解读。

### Q27　GJR-GARCH 杠杆效应

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/returns_garch.csv
问题：读取 sample_data/returns_garch.csv，分别拟合 GARCH(1,1) 和 GJR-GARCH，告诉我 GJR 的 gamma 参数是多少，并做似然比检验判断是否存在非对称的杠杆效应（负冲击是否比正冲击带来更大波动）。
```

- **预期能力**：非对称波动率模型 + LR 检验。
- **标准答案**：**gamma ≈ 0.0665（>0）**；LR ≈ **6.7428 > 3.84**（χ²₁ 5% 临界值）→ **存在显著杠杆效应**。
- **判定要点**：gamma 为正 + LR 显著 + 结论是"存在杠杆效应"。

### Q28　风险度量

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/returns_garch.csv
问题：读取 sample_data/returns_garch.csv，对 return 列做风险度量，告诉我年化 Sharpe 比率、95% 的 VaR、CVaR 和最大回撤，并说明 VaR 与 CVaR 的区别。
```

- **预期能力**：风险指标 + 概念区分。
- **标准答案**：Sharpe **0.7251**，VaR(95%) **0.010997**，CVaR **0.015303**，最大回撤 **-0.1897**；CVaR 是超过 VaR 那部分损失的均值，比 VaR 更保守。
- **判定要点**：四个数值 + CVaR ≥ VaR 的正确解释。

---

## 难度 L6 · 高级（Q29–Q30）

### Q29　面板：Hausman 检验与双向固定效应

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/macro_panel.csv
问题：读取 sample_data/macro_panel.csv，以 gdp_growth 为因变量、investment 和 openness 为自变量做面板分析。先做 Hausman 检验判断该用固定效应还是随机效应，然后分别给出单向固定效应和双向固定效应（加入年份效应）下 investment 的系数，并解释两者为什么不同。
```

- **预期能力**：面板模型 + Hausman + 时间效应理解。
- **标准答案**：**Hausman p ≈ 0.000 ≤ 0.05 → 选固定效应**；单向 FE investment **≈ 2.6264**；双向 FE **≈ 1.5905**；加入年份效应吸收了共同时间趋势，因此系数变小、更接近真实弹性 1.5。
- **判定要点**：Hausman 结论 + 两个系数 + 差异解释。

### Q30　季节分解

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/sales_quarterly.csv
问题：读取 sample_data/sales_quarterly.csv，对 revenue 做周期为 4 的季节分解，告诉我趋势成分、季节成分、残差成分各占多少比例，季节振幅是多少，并判断这份营收数据主要是趋势驱动还是季节驱动。
```

- **预期能力**：季节分解 + 成分解读。
- **标准答案**：趋势 **0.8534**、季节 **0.1088**、残差 **0.0037**；季节振幅 **8.6847**；**趋势主导**，但季节成分显著。
- **判定要点**：三个占比 + 振幅 + "趋势主导"的判断。

---

## 附：难度分布与能力覆盖

| 段 | 题号 | 覆盖能力 |
|---|---|---|
| L1 基础 | Q1–Q8 | 描述统计、数据体检/清洗、聚合、收益率、相关、分布形态 |
| L2 平稳性 | Q9–Q14 | ADF、差分、KPSS、方差比、Hurst、单位根电池 |
| L3 协整/因果 | Q15–Q19 | EG 协整、Johansen、双向 Granger、VAR 滞后 + IRF |
| L4 回归/离散 | Q20–Q24 | OLS、White 异方差、VIF、Chow、Logit |
| L5 波动/风险 | Q25–Q28 | ARCH、GARCH、GJR 杠杆、Sharpe/VaR/CVaR/回撤 |
| L6 高级 | Q29–Q30 | 面板 + Hausman + 双向 FE、季节分解 |

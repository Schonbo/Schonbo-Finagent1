# finagent · 70 道补充测试题（QA2）

本文件是 QA.md（30 题已验证）的补充题库，共 **70 道**，编号 **Q31–Q100**。
数据由 `sample_data/generate.py` 生成（固定种子，结果可复现），新增数据集均使用独立 rng，
不会影响 QA.md 的 30 道题答案；标准答案可由 `sample_data/verify_answers.py` 自动复核。

**做题前提与方式**：与 QA.md 相同——工作文件夹保持项目根目录 `~/Finagent`，路径相对该目录；
每题的「问题」是一个独立代码块，整段复制进输入框发送即可，答案只用于事后核对。

**与 QA.md 的关系**：QA2 不复述 QA1 的原题，而是覆盖**同一工具箱的其余能力**：
数据体检/编码、聚合、收益率口径对账、数据变换（diff/log_diff/log/pct/lag）、
平稳序列/趋势序列/白噪声的 ADF/KPSS/PP 差异、ACF/PACF 定阶、Ljung-Box、ARIMA 拟合与预测、
面板（FE/RE/Hausman/双向/不平衡）、Probit 与边际效应、HAC、CUSUM、最大回撤与恢复幅度、
GARCH 预测与年化、Sortino/freq/rf/var_level/ret_type、季节分解（乘法）、以及错误处理与反例。

---

## 难度 L1 · 数据读取与体检（Q31–Q35）

### Q31　GBK 编码的中文表能否直接读

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/gbk_sales.csv
问题：读取 sample_data/gbk_sales.csv（GBK 编码、中文列名），告诉我这张表有几行几列、列名分别是什么，并把「地区」和「销售额」两列列出来。
```

- **预期能力**：load_data 自动尝试 UTF-8→GBK→GB18030；中文列名不丢失
- **标准答案**：12 行 × 3 列；列名为 `地区`、`月份`、`销售额`（`月份` 被识别为日期型时间列，上海在 1、2 月各一行，其余城市依次在 3–12 月各两行），销售额从 200 起每行 +5 到 255（6 地区合计 2730；按地区 aggregate mean 得 6 组，preview 只返回前 5 组）。
- **判定要点**：能读出 12×3；三个中文列名完整；没有乱码或报错。

### Q32　分号分隔的 CSV 能否直接读

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/semi_sales.csv
问题：读取 sample_data/semi_sales.csv，告诉我它是多少行多少列、列名是什么，以及 col_b 列的均值。
```

- **预期能力**：load_data 用 sep=None 自动嗅探分隔符（分号），避免只读成一列
- **标准答案**：12 行 × 3 列，列为 `date`、`col_a`、`col_b`；col_b 为 50、55、60…105，均值 **77.5**。
- **判定要点**：能把分号正确切分成 3 列；均值 77.5（不是把整行当字符串）。

### Q33　季度表体检：时间列识别为 quarter

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/sales_quarterly.csv
问题：读取 sample_data/sales_quarterly.csv 并体检：形状、各列类型、是否识别出时间列（哪一列、时间范围、是否升序）、是否有重复行/常数列/高缺失列。
```

- **预期能力**：data_info + quality（重复/常数列/高缺失/时间顺序）
- **标准答案**：64 行 × 3 列；`quarter` 被解析为日期型时间列（2010-01-01 → 2025-10-01，季度初），升序；重复行 **0**、常数列 **[]**、高缺失列 **[]**、无 warning；revenue/units 为 float。
- **判定要点**：说出 64×3、时间列为 quarter 且升序、三项质量全清白；不能把 2010Q1 说成乱序或解析失败。

### Q34　脏数据体检（sales_messy 再次复核）

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/sales_messy.csv
问题：读取 sample_data/sales_messy.csv 做质检，用一句话回答：重复行多少、有没有常数列、哪一列有缺失、缺失几个、时间列是否已自动排序。
```

- **预期能力**：quality 报告的多字段整合；缺失计数来自 data_info 的 columns[*].missing
- **标准答案**：重复行 **6**；常数列 `tax_rate`；缺失在 `revenue` 列共 **2** 个；时间列 `date` 原本乱序、已自动升序（排序说明出现在 sorting 字段）。
- **判定要点**：四项信息都准确；特别要答出“缺失 2 个在 revenue”，不能只说排序。

### Q35　按违约状态分组比较杠杆与盈利

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/credit_default.csv
问题：读取 sample_data/credit_default.csv，按 default 分组比较 leverage 与 profit 的均值，并告诉我违约(=1)与不违约(=0)各有多少家公司。
```

- **预期能力**：aggregate + count；分组聚合默认取前 5 组
- **标准答案**：不违约 685 家、违约 515 家；default=0 组 leverage 均值 **-0.3082**、profit 均值 **0.2280**；default=1 组 leverage 均值 **0.5115**、profit 均值 **-0.3130**。违约组的杠杆更高、盈利更低。
- **判定要点**：四组数 + 两组家数（685/515）；方向与 DGP 一致。

## 难度 L2 · 收益率与数据变换（Q36–Q42）

### Q36　第一个收益率值是什么（口径对账）

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/prices_pair.csv
问题：读取 sample_data/prices_pair.csv，用 stock_a 的前两个价格（100.5333 → 100.0387）算出第一个简单收益率和对数收益率，并说明两者哪个更小。
```

- **预期能力**：简单收益率 r=P_t/P_{t-1}-1 与对数收益 ln(P_t/P_{t-1}) 的定义；工具模式结果对齐
- **标准答案**：第一个简单收益率 **-0.004920**，对数收益率 **-0.004932**；对数收益率数值上更小（更负）。
- **判定要点**：两个数都对（-0.00492 与 -0.004932，四位小数可以是 -0.0049 / -0.0050）；说清 log 更小。

### Q37　stock_c 简单收益率的均值与极差

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/prices_pair.csv
问题：读取 sample_data/prices_pair.csv，对 stock_c 计算简单收益率，给出观测数、均值、最小值、最大值，并和 stock_a 的简单收益率均值比较谁更高。
```

- **预期能力**：to_returns(simple) 对任意列的复用；与 stock_a 对照
- **标准答案**：n=**799**；均值 **0.000379**、最小 **-0.027354**、最大 **0.031926**；stock_a 均值 0.000298，stock_c 更高。
- **判定要点**：799 个观测；均值 0.000379 附近；判断 stock_c 更高。

### Q38　stock_b 的简单 vs 对数收益率差多少

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/prices_pair.csv
问题：对 sample_data/prices_pair.csv 的 stock_b 分别计算简单收益率与对数收益率，给出两种口径下的均值，并解释为什么对数均略小。
```

- **预期能力**：两种口径的数值差异；Jensen/复利近似解释
- **标准答案**：简单均值 **0.000251**、对数均值 **0.000211**；两者都是 799 个观测。对数收益近似等于简单收益减去方差的一半（0.5×0.00898²≈0.00004），故略小。
- **判定要点**：两个均值准确（0.00025 / 0.00021）；能说出“对数 ≈ 简单 − σ²/2”。

### Q39　to_returns 会落表，后续工具可直接引用

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/prices_pair.csv
问题：对 sample_data/prices_pair.csv 的 stock_a 计算对数收益率并把结果保存为数据表 stock_a_log，然后对新表里的收益率序列再做一次 ADF 检验。新表叫什么、列名是什么、ADF 的 p 值是多少？
```

- **预期能力**：to_returns 落表（table 字段 = 表名），后续工具以 表名+列名 引用
- **标准答案**：新表名 `stock_a_log`、列名 `stock_a_ret`；新表 ADF **p≈0.000**（p≤0.05，平稳），收益率序列本身不是单位根过程。
- **判定要点**：说出新表名与列名；ADF p≤0.05；不能把结果说成非平稳。

### Q40　transform_data 四种方法各不相同

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/prices_pair.csv
问题：对 sample_data/prices_pair.csv 的 stock_a 分别做 diff（一阶差分）、log_diff（对数差分）、log（取对数）、pct（百分比变化）四种变换，各给出新表的行数与第一条记录的值。
```

- **预期能力**：transform_data 的 diff/log_diff/log/pct；理解各变换首行差异
- **标准答案**：diff → 799 行、首值 **-0.4946**；log_diff → 799 行、首值 **-0.004932**；log → **800** 行（首值 4.6105，不丢行）；pct → 799 行、首值 **-0.00492**。
- **判定要点**：行数对（log 是 800，其余 799）；首值量级对；不把 diff 与 log_diff 混为一谈。

### Q41　滞后 5 期后剩多少观测

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/prices_pair.csv
问题：对 sample_data/prices_pair.csv 的 stock_a 做 lag(5) 变换，告诉我新表有多少行、第一行的值是多少（即原序列第几期的价格），以及为什么行数变了。
```

- **预期能力**：transform_data(lag, periods=5) 会丢掉前 5 行
- **标准答案**：新表 **795** 行（800 − 5）；首值 **100.5333**，即原序列第 1 期的价格——lag(5) 把原 t 期移到 t+5，前 5 行变成缺失后被丢弃，所以新表首行对应原第 1 期。
- **判定要点**：795 行；首值 100.5333；原因说明是“滞后导致前 5 行为空被丢”。

### Q42　季度表的 pct 变换与原始数据对数关系

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/sales_quarterly.csv
问题：对 sample_data/sales_quarterly.csv 的 revenue 做 pct 变换，给出新表行数和前 3 个值；再说明 pct 与「取对数再差分」的区别。
```

- **预期能力**：pct = 简单变化率；(log(x_t)-log(x_{t-1})) = log_diff 近似值
- **标准答案**：新表 **63** 行（64 − 1）；前 3 个值约为 **0.0855**、**-0.0694**、**-0.0635**（相邻季度涨跌）。pct 是 (x_t−x_{t-1})/x_{t-1}，log_diff 是 ln(x_t/x_{t-1})，数值近似但前者略大。
- **判定要点**：行数 63；首值为 +0.0855（Q1→Q2 上升）、次值 -0.0694（Q2→Q3 下降）；能说清 pct 是简单变化率。

## 难度 L3 · 平稳性与长期记忆（Q43–Q48）

### Q43　AR(1) 过程：三检验是否一致

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/stationary_series.csv
问题：读取 sample_data/stationary_series.csv，对 ar1 列做单位根综合诊断（ADF、KPSS、PP），分别给出各检验的 p 值与结论，并说明数据生成过程里 AR(1) 系数为 0.8 时理论上是平稳还是非平稳。
```

- **预期能力**：平稳 AR(1)（|φ|<1）的判定；三检验结论一致性
- **标准答案**：ADF 统计量 **-5.114**、p≈**0.000** → 平稳；KPSS stat 0.1856、p=0.10 → 不拒绝平稳；PP stat **-7.4219**、p≈0.000 → 平稳。综合：**平稳**（理论 φ=0.8<1 确实平稳；AR(1) 且 |φ|<1 时才同时平稳且可逆）。
- **判定要点**：ADF/PP p≤0.05 判平稳，KPSS p>0.05 不拒绝平稳；综合为平稳且提到 |φ|<1。

### Q44　AR(2) 过程：同样是平稳

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/stationary_series.csv
问题：对 sample_data/stationary_series.csv 的 ar2 列做 ADF 检验并说明结论；ar2 的生成过程是 x_t = 0.5x_{t-1} + 0.3x_{t-2} + e_t，它是否可逆、是否平稳？
```

- **预期能力**：AR(2) 平稳性条件（自回归多项式的根在单位圆外）；不要因为“有滞后项”就判非平稳
- **标准答案**：ADF 统计量 **-6.4199**、p≈**0.000** → **平稳**；特征方程 1 − 0.5L − 0.3L² = 0 的两根分别为 −2.5 与 1.6667，绝对值都大于 1（三角条件 0.3<1、0.3+0.5<1 满足），所以平稳且可逆。
- **判定要点**：结论平稳；能说明判别依据（自回归多项式的根在单位圆外，或系数和的充分条件），不要把“少 1 项”或“系数和 <1”单独当成充分条件。

### Q45　确定性趋势序列：带常数项的 ADF 会误判

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/stationary_series.csv
问题：对 sample_data/stationary_series.csv 的 trend_series 列做 ADF 与 KPSS 检验（默认设定），给出 p 值和结论；再把 ADF 的 regression 设为 ct（带常数+趋势）以及 KPSS 设为 ct，结论如何变化？为什么？
```

- **预期能力**：确定性趋势 vs 随机趋势；回归设定（c vs ct）对单位根检验的影响
- **标准答案**：默认 ADF stat **-0.5058**、p **0.8909**（p>0.05 非平稳）；KPSS stat 3.1798、p 0.01 拒绝平稳；三检验一致判非平稳。但 ADF(ct)：stat **-20.1041**、p≈0.000 → 平稳；KPSS(ct)：p=0.0762 → 不拒绝平稳。trend_series = 5+0.05t+噪声，是“确定性趋势 + 平稳噪声”，趋势平稳而非单位根过程，带趋势项检验即可正确识别。
- **判定要点**：默认设定下 ADF 不显著、KPSS 拒绝；ct 下两者都判平稳；能解释“确定性趋势而非随机趋势”。

### Q46　差分一次能否把趋势序列变平稳

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/stationary_series.csv
问题：对 trend_series 做一阶差分得到新序列，再做 ADF 检验，告诉我差分后是否平稳；再说明对同一个序列做二阶差分是否多余。
```

- **预期能力**：过度差分：平稳序列再做差分仍平稳但无必要，会引入 MA(1) 单位根
- **标准答案**：一阶差分后 ADF stat **-11.1421**、p≈0.000 → 平稳；但原序列只是确定性趋势（ct 设定下即平稳），再差分属于过度差分，没有必要。
- **判定要点**：差分后判平稳；指出原序列已趋势平稳，二阶差分多余。

### Q47　平稳序列做差分：ADF 仍显著但为何不该做

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/stationary_series.csv
问题：对 ar1 列先做一阶差分，再做 ADF 检验，告诉我 p 值；结合原序列的 ADF 结论，说明“差分后还平稳”能否推出“差分是必要的”。
```

- **预期能力**：过度差分的后果；差分平稳 ≠ 需要差分
- **标准答案**：差分后 ADF stat -7.7196、p≈**0.000**（平稳）；但 ar1 原序列 ADF p≈0.000 已平稳，差分不是必要的——对已平稳序列再差分属于过度差分，会把本已平稳的过程变成非可逆过程并放大人为的自相关结构，应在检验后再决定是否差分。
- **判定要点**：两个 p 都显著；明确“差分后平稳”不推出“需要差分”。

### Q48　白噪声序列也能被 ADF 判为平稳

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/stationary_series.csv
问题：对 sample_data/stationary_series.csv 的 white_noise 列做 ADF、KPSS、PP 三检验，给出各 p 值与结论；并说明为什么白噪声的 ADF p 值很小。
```

- **预期能力**：白噪声是特例平稳序列（iid N(0,1) 必然平稳）；ADF 对白噪声极快拒绝单位根
- **标准答案**：ADF stat **-20.868**、p≈0.000 → 平稳；KPSS p=0.10 → 不拒绝；PP stat -19.1886、p≈0.000 → 平稳；综合为平稳。
- **判定要点**：三检验都不拒绝平稳；能说出该序列是独立同分布正态，因而方差恒定且无单位根。

## 难度 L4 · 自相关、白噪声与 ARIMA（Q49–Q55）

### Q49　ACF/PACF 形状判 AR(1)

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/stationary_series.csv
问题：对 sample_data/stationary_series.csv 的 ar1 列算 ACF 和 PACF（滞后 1–8 阶左右），给出滞后 1–3 阶的 ACF 与 PACF 值并说明形状。
```

- **预期能力**：AR 过程的 ACF 指数衰减、PACF 一阶截尾；band=1.96/√n≈0.098
- **标准答案**：ACF：1.0、**0.7964**、**0.6000**、**0.4240**、0.2736…（指数衰减）；PACF：1.0、**0.7964**、**-0.0935**、**-0.0664**…（滞后 2 起都在 ±0.098 带内）。形状：ACF 拖尾 + PACF 滞后 1 截尾 → **AR(1)**。
- **判定要点**：ACF 衰减、PACF 一阶截尾；结论 AR(1)；数值与近似一致。

### Q50　PACF 二阶截尾 → AR(2)

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/stationary_series.csv
问题：对 sample_data/stationary_series.csv 的 ar2 列算 ACF/PACF，给出滞后 1–3 阶的 PACF 值，并判断应定几阶 AR。
```

- **预期能力**：AR(2) 的 PACF 在滞后 2 后截尾；（0.5, 0.3）理论 PACF 2 = 0.3
- **标准答案**：PACF：1.0、**0.6899**、**0.2065**（显著，>0.098）、**0.0488**（带内）；ACF 缓慢衰减（0.6899、0.5842、0.4867…）。→ **AR(2)**。
- **判定要点**：指出 PACF 第 2 阶显著、第 3 阶起进入置信带；结论 AR(2)。

### Q51　白噪声的 ACF/PACF 全部落在置信带内

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/stationary_series.csv
问题：对 sample_data/stationary_series.csv 的 white_noise 列算滞后 1–12 阶的 ACF，告诉我其中绝对值最大的是哪一阶、值是多少，是否超过 95% 置信带，并判断它是否是白噪声的另一组对照。
```

- **预期能力**：白噪声 ACF 近似零且在 ±1.96/√n 内；band≈0.098
- **标准答案**：band_95≈**0.098**；滞后 1–12 的 ACF 全部在带内（滞后 1 = -0.0458；绝对值最大的是滞后 4 的 **-0.0758**），没有任何一阶超过 0.098。判定：白噪声。
- **判定要点**：给出 band≈0.098；指出全部在带内（若报最大阶，应为滞后 4、约 -0.076）；结论白噪声。

### Q52　Ljung-Box：Q 统计量与 p 值

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/stationary_series.csv
问题：对 ar1 列的原始序列做 Ljung-Box 白噪声检验（lags=10），对 white_noise 列做同样的检验，给出两者的 Q 统计量与 p 值并下结论。
```

- **预期能力**：Ljung-Box 原假设 H0=无自相关（白噪声）；p≤0.05 拒绝
- **标准答案**：ar1：Q=**542.6405**、p≈**0.000** → 拒绝白噪声（存在显著自相关）；white_noise：Q=**6.3237**、p=**0.7874** → 不拒绝，白噪声。
- **判定要点**：两个 Q/p 对；ar1 有自相关、white_noise 无自相关。

### Q53　ARIMA 拟合参数与残差白噪声（AR(1) 过程）

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/stationary_series.csv
问题：对 ar1 列拟合 ARIMA(1,0,0)，给出 AR(1) 系数、常数项、AIC 和残差 Ljung-Box(10) 的 p 值，并判断模型是否充分；同时给出 ARIMA(0,0,0) 的 AIC 作对照。
```

- **预期能力**：ARIMA 拟合还原 AR 系数；残差无自相关才算充分；AIC 对比
- **标准答案**：ar.L1≈**0.7946**、const≈**-0.2699**、AIC≈**1130.86**、残差 LB10 p=**0.1157** → 残差无显著自相关，模型充分；ARIMA(0,0,0) AIC≈**1530.32**（大 400，明显更差）。
- **判定要点**：系数约 0.79~0.80；p>0.05 判充分；能对比 (0,0,0) 的 AIC。

### Q54　带漂移的 ARIMA 预测：5 步均值与 95% 区间

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/stationary_series.csv
问题：对 ar1 列拟合 ARIMA(1,0,0) 并预测未来 5 步，给出这 5 步的点预测均值，并说明预测均值为什么按 AR 系数收敛到长期均值。
```

- **预期能力**：forecast_steps 用法；AR(1) 预测收敛到无条件均值 μ=c/(1-φ)
- **标准答案**：5 步点预测均值：**0.0169、-0.0420、-0.0888、-0.1260、-0.1555**；长期均值 c/(1-φ) ≈ -0.2699/(1-0.7946) ≈ **-1.31**，预测均值从最后观测值按 φ^k 向该均值收敛。
- **判定要点**：5 个点预测值近似（允许 ±0.02）；收敛方向与解释正确。

### Q55　ARIMA 参数校验：非法阶数应可直接报错

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/stationary_series.csv
问题：对 ar1 列调用 ARIMA 拟合，但故意把 order 设为 [-1,0,0]，工具应返回什么？再对它用 [-2,0,0] 和缺少一维的 [1,0]，分别会发生什么？
```

- **预期能力**：ARIMA 对 order 的校验；错误信息可读、不抛 Python 异常
- **标准答案**：[-1,0,0] 返回 `{"error": "order 的 p/d/q 必须为非负整数"}`；其余非法 order 同样返回 error 字典而不是崩溃（可概括为“需为长度为 3 的非负整数三元组”）。
- **判定要点**：明确给出错误信息；指出工具以 error 字段返回、不会抛异常。

## 难度 L5 · 协整、Granger 因果与 VAR（Q56–Q64）

### Q56　EG 检验的零假设是什么（重述反例）

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/prices_pair.csv
问题：对 stock_a 与 stock_c 做 Engle-Granger 协整检验，给出统计量、p 值、结论；并说明：能否因为“两条序列都是非平稳的”就直接判定它们协整？为什么？
```

- **预期能力**：EG 原假设 H0=无协整；协整必须“同阶单整 + 线性组合平稳”两者兼备
- **标准答案**：EG 统计量 **-1.3898**、p=**0.8010** → **无协整**；两条都是 I(1) 只满足前提，不能推出协整——需要残差平稳（线性组合平稳），stock_c 与 stock_a 各自独立漂移、残差不平稳。
- **判定要点**：p 大判无协整；说清“同阶单整是前提不是结论”。

### Q57　EG 检验有方向性：y 当因变量 vs x 当因变量

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/prices_pair.csv
问题：对 stock_c 与 stock_b 分别按「y=stock_c, x=stock_b」和「y=stock_b, x=stock_c」做 EG 检验，比较两者的 p 值；这体现了 EG 两步法的什么局限？
```

- **预期能力**：EG 两步法的方向性（仅 y 单边做协整回归）
- **标准答案**：c~b：stat **-1.3876**、p **0.8017**；b~c：stat **-2.1139**、p **0.4691**。两者都不显著（无协整），但统计量与 p 值并不相同。局限：EG 只是“单方程”检验，回归方向会改变残差与统计量；方向不确定时应两个方向都看，或改用 Johansen。
- **判定要点**：两个方向都判无协整；提到“方向性/单方程”局限或 Johansen。

### Q58　Johansen 秩为 1：协整对

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/prices_pair.csv
问题：取 sample_data/prices_pair.csv 的 stock_a 与 stock_b 两列做 Johansen 协整检验，给出迹统计量与 95% 临界值、协整秩 r，以及是否排除非数值列。
```

- **预期能力**：Johansen 序贯判定：r=0 被拒绝后继续；秩 < 变量个数
- **标准答案**：迹统计量 [**180.1965**, 2.4692]，95% 临界值 [**15.4943**, 3.8415]；r(迹检验)=**1**、r(最大特征值)=**1**；两列都是数值，`excluded_columns` 为空。
- **判定要点**：r=1；迹统计量远超临界；两检验一致。

### Q59　Johansen 秩为 0：不协整的反例

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/prices_pair.csv
问题：取 stock_a 与 stock_c 两列做 Johansen 检验，给出迹统计量与 95% 临界值，判断协整秩；并与「有协整的 a–b 对」对比说明差别。
```

- **预期能力**：秩 0 的判定（第一个统计量未超临界）；与 r=1 的对比
- **标准答案**：迹统计量 [**10.0107**, 2.5103]，95% 临界值 [15.4943, 3.8415]；r=**0**（最大特征值检验也为 0）。a–b 对的迹统计量为 180.2（r=1），差别在于 a–b 的随机游走有一条共同趋势，a–c 没有。
- **判定要点**：r=0；会对比“第一个统计量 10.0 < 15.49 就不能拒绝 r=0”。

### Q60　Granger：噪声是否引起 spread（反向零结果）

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/causal_pair.csv
问题：读取 sample_data/causal_pair.csv，检验 noise_series 是否 Granger 引起 spread（滞后 1–4 阶），给出各阶 p 值与结论；再检验 spread 是否 Granger 引起 noise_series。两端都不显著说明什么？
```

- **预期能力**：Granger 检验零结果；变量间无预测依赖 ≠ 有因果
- **标准答案**：noise→spread 各阶 p：**0.3558、0.1630、0.2673、0.3663**（均 >0.05）→ 无显著 Granger 因果；spread→noise 各阶 p：**0.5076、0.2918、0.3317、0.4939**（均 >0.05）→ 也无。两端都不显著说明两序列在 Granger 意义下互不预测，符合 DGP 中 noise_series 与另两者独立的设计。
- **判定要点**：两组 p 均 >0.05；结论双向都不显著；不提“有因果”。

### Q61　Granger：只限制在滞后 2 阶时结论是否改变

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/causal_pair.csv
问题：在 sample_data/causal_pair.csv 上，以 policy_rate 为影响源、spread 为被影响变量，检验滞后 1–2 阶的 Granger 因果，给出各阶 p 值与结论；并说明 n_effective 为什么等于 598。
```

- **预期能力**：Granger 最大滞后 maxlag=2；有效样本 n − maxlag
- **标准答案**：各阶 p 均 ≤0.05（显著）→ 存在显著 Granger 因果；n=600、n_effective=**598**（600−2）。
- **判定要点**：1、2 阶都显著；能答出 n_effective=598 与 maxlag 的关系。

### Q62　VAR 白噪声两变量：AIC 选 0 阶，不拟合 IRF

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/stationary_series.csv
问题：把 sample_data/stationary_series.csv 的 white_noise 与 white_noise2 两列作为 VAR 系统的输入（最大滞后 5），AIC 选了几阶？累计脉冲响应（IRF）字段返回什么？
```

- **预期能力**：var_fit 在 AIC 选 0 时的行为：不强行拟合 VAR(1)，irf_cumulative 给出 note 而非数值
- **标准答案**：selected_lag_aic=**0**；r2_per_equation 为空；irf_cumulative 里没有数值矩阵，只有 note（“AIC 选出的最佳滞后阶为 0（序列近似白噪声），无需也不宜拟合 VAR，因此不提供动态脉冲响应”）。
- **判定要点**：滞后阶 0；明确“没有动态脉冲响应/返回说明而非报错”；不提 VAR(1)。

### Q63　VAR：三变量时自动排除 date 列

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/causal_pair.csv
问题：直接用 sample_data/causal_pair.csv 整张表（含 date 列）做 VAR（maxlags=4），告诉我 n_vars、被排除的列、AIC 选几阶，以及各方程 R²。
```

- **预期能力**：var_fit 自动剔除非数值列；AIC 选择滞后；各方程拟合优度
- **标准答案**：n_vars=**3**；excluded_columns=[**date**]；selected_lag_aic=**2**；R²：spread **0.842**、policy_rate **0.197**、noise_series **0.078**；nobs=598。
- **判定要点**：排除 date、n_vars=3、滞后 2；R² 三个数大致正确。

### Q64　VAR 需要平稳输入：先差分再 VAR

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/causal_pair.csv
问题：对 sample_data/causal_pair.csv 的 spread 与 policy_rate 两列先做一阶差分，再对差分后的表做 VAR（maxlags=4, horizon=6），给出 n_vars、nobs、AIC 选几阶以及差分后各方程的 R²。
```

- **预期能力**：VAR 输入要求平稳 → 先 transform_data(diff) 再 var_fit；nobs 的变化
- **标准答案**：n_vars=**2**；nobs=**595**（600 行先差分丢 1 行 → 599，再扣 4 阶滞后 → 595）；selected_lag_aic=**4**（AIC per lag：1 阶 -1.01、2 阶 -1.45、3 阶 -1.60、4 阶 -1.69）；R²：spread ≈ **0.5730**、policy_rate ≈ **0.2026**。
- **判定要点**：能完成“差分→VAR”链；滞后 4；nobs=595；R² 两个值近似正确。

## 难度 L6 · 回归、结构突变与离散选择（Q65–Q72）

### Q65　HAC 稳健标准误：系数不变、p 值变了

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/firm_cross_section.csv
问题：对同一回归（profitability ~ size + leverage + growth）改用 Newey-West（HAC）稳健标准误，告诉我默认的 nw_maxlags、用 HAC 后的 p 值，以及 HAC 能处理什么问题。
```

- **预期能力**：ols_hac_fit：系数与 OLS 相同、标准误稳健化；NW 滞后阶自动选择
- **标准答案**：nw_maxlags=**5**（floor(4*(300/100)^0.25)=5）；pvalues_hac 全部 ≈0（显著）；系数与 OLS 一致（size 0.5464、leverage -1.2139、growth 1.9449、const 2.0739），R² 仍 0.8615。HAC 同时纠正异方差与自相关，不改变点估计。
- **判定要点**：nw_maxlags=5；系数与 OLS 相等；能说“稳健标准误改的是 SE/p 值而非系数”。

### Q66　简单回归的诊断与多元回归不同

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/firm_cross_section.csv
问题：只用 profitability ~ growth 做一元 OLS，把它与三元回归（size+leverage+growth）的 R²、White p 值、JB p 值对比，并说明为什么模型规格变简单后诊断变好并不等于模型更好。
```

- **预期能力**：遗漏变量偏误；R² 下降但诊断变干净（异方差来自 size 的波动）
- **标准答案**：一元：growth 系数 **2.0375**、const **2.0081**、R² **0.5893**、white_p **0.0578**（>0.05 未拒绝）、jb_p **0.9639**；三元：R² 0.8615、white_p 0.0052、jb_p≈0.000。R² 明显下降；一元回归遗漏了 size/leverage，残差不被解释的部分减少异方差但模型解释力变差，诊断变好不等于模型更优。
- **判定要点**：一元 R²≈0.589；诊断三项对；说清“漏变量/解释力下降”。

### Q67　Chow 断点位置改变时 F 值怎么变

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/regime_change.csv
问题：对 sample_data/regime_change.csv（output ~ input_factor）分别在 break_at=60、120、150 处做 Chow 检验，给出三个 F 值与 p 值，并说明为什么断点偏离真实断点（120）越远 F 值越小。
```

- **预期能力**：Chow 检验的断点选择；F 在正确断点处最大
- **标准答案**：break_at=60：F=**35.6120**；120：F=**98.3944**（最大）；150：F=**27.4852**；三个 p 都 ≈0（p≤0.05，均判存在突变）。真实的斜率变化在第 120 个观测之后（前 120 期斜率 0.5，之后为 1.5），断点偏离越远，分段回归越混入另一段样本、两段差异被稀释，F 越小。
- **判定要点**：三个 F 值近似正确且 120 处最大；p 都显著；解释“断点偏离越远，两段差异越被稀释”。

### Q68　CUSUM 与 Chow 对同一份突变数据为何结论不同

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/regime_change.csv
问题：对 sample_data/regime_change.csv 做回归残差 CUSUM 检验，给出统计量、p 值与结论；让人工做 Chow 检验在 break_at=120 得到 p≤0.05，解释 CUSUM 为什么不显著。
```

- **预期能力**：CUSUM 对“斜率（参数）突变”敏感度有限，偏重截距/结构漂移；Chow 已知断点直接分段，功效高
- **标准答案**：CUSUM stat=**1.0493**、p=**0.2208** → 不能拒绝“参数稳定”（p>0.05）；Chow F=98.39、p≈0 显著。原因：CUSUM 基于递归残差累积和，对斜率类阶跃、且断点在中段的突变可能检不出（统计量 1.05 低于 5% 临界 1.36）；Chow 直接比较分段拟合，功效高但需要预先指定断点。
- **判定要点**：CUSUM p>0.05 判稳定；解释两者对斜率突变的功效差异，不把两者混为一谈。

### Q69　Chow 断点不合法时的报错

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/regime_change.csv
问题：对同一份数据调用 Chow 检验，分别用 break_at=2 和不传 break_at，工具返回什么？说明合法断点的范围。
```

- **预期能力**：chow_test 的参数校验：3 ≤ break_at ≤ n−k−1
- **标准答案**：break_at=2 → `{"error": "break_at 需在 [3, 197] 之间（n=200, k=2）"}`；不传 → `{"error": "请用 break_at 指定断点位置（断点之前/之后第一段的观测数）"}`。
- **判定要点**：两个错误信息都要提到；说清范围 [3,197]（k=2 含常数项）。

### Q70　Probit 模型系数解读

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/credit_default.csv
问题：对 sample_data/credit_default.csv 用 Probit（model='probit'）拟合 default ~ leverage + profit + noise_factor，给出 leverage、profit 的系数与 p 值、pseudo R²、两个变量的平均边际效应，并与 Logit 的系数对比说明为什么不能直接比系数大小。
```

- **预期能力**：Probit vs Logit：两者边际效应接近但系数尺度不同（Probit 系数≈Logit/1.6~1.7）
- **标准答案**：Probit：leverage 系数 **0.6904**（p≈0），profit **-0.4879**（p≈0），noise_factor 0.0168（p=0.6742 不显著）；pseudo R² **0.2143**、LR p≈0；平均边际效应 leverage **0.2094**、profit **-0.1480**。Logit 系数为 1.155/-0.813（约 Probit 的 1.67 倍），但两者的平均边际效应几乎相同（0.208 vs 0.209）——这正说明不同链接函数下系数大小不能直接跨模型比较，应比较边际效应。
- **判定要点**：Probit 系数约 0.69/-0.49；边际效应 0.209/-0.148；指出“系数尺度不同，不能直接比大小，应比边际效应”。

### Q71　不加噪音变量时准确率会更高吗

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/credit_default.csv
问题：对 default ~ leverage + profit 做 Logit（去掉 noise_factor），给出 leverage/profit/noise 的显著性与准确率、基准准确率；再对比加入 noise_factor 的模型准确率，说明“去掉不显著变量一定会提高准确率吗”。
```

- **预期能力**：分类准确率 vs 显著性的关系；不显著变量不应认为“无影响”但删掉不一定提高准确率
- **标准答案**：去掉 noise：leverage 1.1548、profit -0.8139（均 p≈0），准确率 **0.7167**、基准 **0.5708**；加回 noise：准确率 **0.7142**、noise p=0.7366（不显著）。差 0.25 个百分点（约 3 家/1200 家），属于样本内的轻微差别，不能推广为“删掉噪声一定提高准确率”；且准确率提升不代表模型更好。
- **判定要点**：两个准确率对（0.7167 / 0.7142）；不把不显著说成“无影响”；回答“不一定”。

### Q72　Logit 的 over/under：因变量不是 0/1 会怎样

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/credit_default.csv
问题：试着用杠杆率 leverage 当因变量、profit 当自变量做 Logit，工具应返回什么？再试着把 default 之外的非数值列自动纳入会怎样？
```

- **预期能力**：probit_logit_fit 的输入校验：因变量必须是 0/1 二元；非数值列不能进模型
- **标准答案**：y=leverage 时返回 `{"error": "被解释变量必须是 0/1 二元变量，当前取值为 [...]"}`；若用 y=default 但不指定 x_cols（工具模式缺省取该表除 y 外的全部列），字符串列 `firm_id` 会被 `to_numeric(errors="coerce")` 成 NaN，整行被删除后有效观测为 0，返回 `{"error": "样本太少（有效观测 0 < 20）"}`；显式写 `x_cols="leverage,profit,noise_factor,firm_id"` 结果相同（n=1200）。三列数值自变量可正常拟合，`noise_factor` 系数≈0.0226。
- **判定要点**：y=leverage 时能给出“被解释变量必须是 0/1 二元变量”；能说明“因变量必须 0/1”，并指出字符串列会被转成 NaN、导致样本为空——因此必须显式指定数值自变量。

## 难度 L7 · 波动率预测与风险度量（Q73–Q83）

### Q73　ARCH 反例：独立同分布收益没有 ARCH 效应

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/returns_garch.csv
问题：对 sample_data/returns_garch.csv 的 benchmark 列做 ARCH-LM 检验（lags=5），给出 LM 统计量、p 值与结论；与同一文件的 return 列（默认参数）对比。
```

- **预期能力**：ARCH-LM：H0=无 ARCH 效应；反例不显著
- **标准答案**：benchmark：LM=**2.2888**、p=**0.8079** → 无显著 ARCH 效应；return：LM=**196.6376**、p≈0 → 存在显著 ARCH 效应。说明 bench 是 iid 造的、无需 GARCH 建模。
- **判定要点**：benchmark p 大、判无 ARCH；return p 小、判有 ARCH。

### Q74　GARCH 预测（5 天）与逐步上升的方差路径

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/returns_garch.csv
问题：对 return 列做 GARCH 波动率预测（1,1），horizon=5，给出 5 天预测的条件方差与波动率路径；若把 annualize 设为 252，年化波动率路径是多少？
```

- **预期能力**：garch_forecast 常用参数；预测方差向无条件方差收敛（当前从下方单调接近）；annualize 输出 √(252·预测方差)
- **标准答案**：forecast_var：**4.318e-05、4.349e-05、4.378e-05、4.406e-05、4.434e-05**；forecast_vol：**0.0065715、0.0065945、0.0066167、0.0066381、0.0066587**；annualized_vol：**0.104319…0.105703**（约 10.43%→10.57%）。
- **判定要点**：5 天路径近似正确且单调上升；年化波动率约 10.4%~10.6%。

### Q75　GARCH 模型的残差诊断

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/returns_garch.csv
问题：对 return 列拟合 GARCH(1,1)，给出 converged、loglik、AIC、BIC、persistence、unconditional_var，以及平方标准化残差的 Ljung-Box(12) p 值，并判断模型是否充分。
```

- **预期能力**：GARCH 拟合输出全字段；对平方标准化残差做 LB 检验判断是否残留 ARCH
- **标准答案**：converged=**true**；loglik **7151.23**、AIC **-14294.46**、BIC **-14272.06**；persistence **0.966433**；unconditional_var **5.2e-05**（≈0.000052）；lb12_pvalue_on_sq_resid=**0.8465** → 平方标准化残差无显著自相关（LB p>0.05），未见明显残留 ARCH 结构；模型拟合统计量仍以 converged/loglik 等为准。
- **判定要点**：主要字段值正确；LB p>0.05 判“残差无残留 ARCH”。

### Q76　Sortino 与 Sharpe 的关系（benchmark）

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/returns_garch.csv
问题：对 benchmark 列做风险度量，给出年化收益、年化波动、Sharpe 与 Sortino；并说明为什么 Sortino 通常大于 Sharpe（此处恰好如此）。
```

- **预期能力**：Sortino 只用下行波动；全样本波动包含上行波动
- **标准答案**：annual_return **0.035866**、annual_vol **0.124999**；Sharpe **0.2869**、Sortino **0.4123**（Sortino>Sharpe）；因为分母（下行波动）只算负收益部分，通常小于总波动。
- **判定要点**：两个比率值与大小关系对应；解释“Sortino 分母只含下行风险”。

### Q77　freq=1：非年化时的眼睛

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/returns_garch.csv
问题：对 benchmark 列做风险度量但把 freq 设为 1（不做年化），给出 annual_return、annual_vol、Sharpe；说明返回值里字段仍叫 annual_*，但含义其实是什么。
```

- **预期能力**：freq 是年化因子：freq=1 时返回的是每期（日）值，字段名仍是 annual_*
- **标准答案**：annual_return=**0.000142**、annual_vol=**0.007874**、Sharpe=**0.0181**；此时 annual_* 实际就是每期（日频）均值与标准差。注意 Sharpe 并不与 freq 无关：无风险利率 rf 按年给定、收益却按 freq 放大，所以 (μ·freq − rf)/(σ·√freq) 会随 freq 变化；rf=0 时才退化为尺度无关的每期均值/标准差。
- **判定要点**：三个数正确；指出 freq=1 时 annual_* 是单期量、字段名是历史命名；知道 rf≠0 时 Sharpe 会随 freq 变化。

### Q78　无风险利率 rf：超额收益怎么扣

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/returns_garch.csv
问题：对 benchmark 列用 freq=1、rf=0.02 做风险度量，给出 Sharpe 与 Sortino；说明 rf 在 Sharpe 和 Sortino 中的处理方式是否相同。
```

- **预期能力**：rf 是年化无风险利率：Sharpe 减去 rf，Sortino 用 rf/freq 的每期门槛；风险中性 rf=0 时二者分别为 0.0181/0.026
- **标准答案**：annual_return=0.000142、annual_vol=0.007874；Sharpe=**-2.5219**、Sortino=**-0.9297**（rf=0.02 下每期超额收益为负，两个比率都转负）。处理方式：Sharpe 分子是年化收益−rf，Sortino 的每期门槛用 rf/freq。
- **判定要点**：两个负值正确；说清 Sharpe 分子是年化收益减年度 rf、Sortino 的下行偏离用每期 rf（rf/freq）；rf≠0 时 Sharpe 会随 freq 变化。

### Q79　VaR 置信水平改为 99%：VaR 与 CVaR 如何变化

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/returns_garch.csv
问题：对 return 列做风险度量并设置 var_level=0.99，给出 VaR 与 CVaR，与默认 95% 对比；说明为什么两个数都变大。
```

- **预期能力**：var_level 参数：越高分位数越低（损失越大）；CVaR≥VaR 恒成立
- **标准答案**：99%：VaR **0.017609**、CVaR **0.022431**；95%：VaR 0.010997、CVaR 0.015303。置信水平越高，1−α 分位越靠左尾，损失幅度越大；CVaR（尾部均值）始终 ≥ VaR。
- **判定要点**：99% 两个值正确且大于 95%；解释“越高的置信水平看更极端的分位”。

### Q80　把 realized_vol 当收益代入风险度量会怎样

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/returns_garch.csv
问题：把 realized_vol 列（数值全为正，约 0.003–0.036；首期是方差方程的初始种子）当作收益率做风险度量，VaR 是多少？工具会给出什么解释？这说明了什么？
```

- **预期能力**：risk_metrics 要求输入收益率；全正序列会让 VaR 为负并触发 var_interpretation
- **标准答案**：VaR=**-0.004934**（负值）、CVaR **-0.004796**、max_drawdown **0.0**；var_interpretation 提示“95% 置信水平下最差情形仍为盈利 0.4934%，因此 VaR 为负（表示该置信水平没有损失）”。说明 realized_vol 是波动率（已实现标准差）不是收益率，指标全部失真——输入必须是收益率。
- **判定要点**：VaR 为负；引用 var_note/var_interpretation；指出输入是波动率而不是收益率，因而结论失真。

### Q81　对数收益率必须传 ret_type='log'

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/prices_pair.csv
问题：对 stock_a 先用 to_returns(method='log') 生成收益率表，再分别用默认（ret_type='simple'）与 ret_type='log' 计算风险度量，给出两种口径下的 Sharpe、最大回撤、年化收益，并说明差异来源。
```

- **预期能力**：risk_metrics 的 ret_type：simple 用 (1+r) 累乘、log 用 exp(r) 累乘；混用会算偏净值与回撤
- **标准答案**：ret_type='log'：Sharpe **0.4751**、max_drawdown **-0.2133**、annual_return **0.075082**；默认 simple：Sharpe **0.3960**、max_drawdown **-0.2186**、annual_return **0.062596**。差异来自对数收益与简单收益换算（exp(r)−1），简单口径把 log 收益直接当 simple 累乘低估了收益、回撤也不同（与价格直接算的 MDD -0.2133 一致的是 log 口径）。
- **判定要点**：两种口径结果都对；明确指出“对数收益必须传 ret_type='log'”；回撤与价格口径一致。

### Q82　最大回撤的峰、谷与回本所需涨幅（确定性净值路径）

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/drawdown_path.csv
问题：读取 sample_data/drawdown_path.csv（nav 为净值，step 为序号），对 nav 做最大回撤分析：给出最大回撤幅度、峰顶与谷底位置、以及涨回前高需要的涨幅。
```

- **预期能力**：max_drawdown：峰顶取谷前最高点、回本涨幅 = 1/(1+MDD)−1
- **标准答案**：nav 序列 100→120→108→115→**130**→**104**→143；max_drawdown=**-0.20**（104/130−1）；峰值 position **4**（零基，nav=130，第 5 行）、谷底 position **5**（零基，nav=104，第 6 行）；recovery_needed=**0.25**（130/104−1，= 1/(1+MDD)−1）。
- **判定要点**：回撤 -20%；峰/谷在 nav=130 与 104 两处；回本需涨 25%（不是 20%）。

### Q83　把收益率当价格喂给 max_drawdown 会怎样

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/returns_garch.csv
问题：把 return 列（有负收益、含 0 的第一期）直接传给 max_drawdown，工具返回什么？这说明输入应该是什么？
```

- **预期能力**：max_drawdown 需要全正的价格/净值序列
- **标准答案**：工具不会报错（它只在最大值 ≤0 时拒绝），而是返回 `max_drawdown: null`、峰/谷位置都为 0：`return` 首期恰为 0，使累计净值峰值与首值相同且为 0，回撤里出现 0/0（NaN），最大回撤无定义。这说明输入应是全正的价格/净值；收益率要先换算成净值再算回撤。
- **判定要点**：指出工具没有报“必须全为正”的错误、返回 null/0 位置；解释首期 0 导致 0/0；结论是应传全正价格/净值。

## 难度 L8 · 面板与季节分解（Q84–Q89）

### Q84　面板：单向 FE vs RE 的两个系数

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/macro_panel.csv
问题：对 sample_data/macro_panel.csv 以 gdp_growth 为因变量、investment 和 openness 为自变量做单向面板回归（实体=region），分别给出 FE 与 RE 的 investment/openness 系数及 theta；并说明 FE 系数为何比 RE 小。
```

- **预期能力**：FE/RE 同时输出；theta 是 RE 的广义最小二乘权重；FE 与 RE 不同的原因是个体效应与 x 相关
- **标准答案**：FE：investment **2.6264**、openness **-0.8140**；RE：investment **2.7379**、openness **-0.8162**；theta=**0.4646**（RE 更接近 Pooled，被抬高）；n=450、n_entities=30、T_avg=15、balanced=true。FE 去掉了个体效应，而个体效应与 investment 正相关，未控制时（RE 部分控制）会高估投资系数。
- **判定要点**：四个系数对（2.626/2.738、-0.814/-0.816）；theta 0.465；能解释个体效应相关性导致的差异。

### Q85　Hausman 检验的可靠性标记

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/macro_panel.csv
数据文件：sample_data/panel_dummies.csv
问题：分别对 macro_panel.csv（y=gdp_growth, x=investment,openness, entity=region）和 panel_dummies.csv（y=y, x=x,z, entity=region）做单向面板回归，分别报告 Hausman 的 chi2、p 值、reliable 标记与结论；两者在什么情况下会不适用？
```

- **预期能力**：Hausman 的可靠标记（V_FE−V_RE 非正定→reliable=false）；不可靠时的替代方案 alternative
- **标准答案**：macro_panel：chi2 **62.2831**、p≈0、df 2、reliable **true** → 拒绝 RE，用 FE；panel_dummies：chi2=**null**、p=**null**、negative_eig_share=**1.0**（V_FE−V_RE 非正定）、reliable **false** → 结论改为“Hausman 不可靠，以 FE + 个体聚类稳健标准误为准”，并给出 alternative（FE 系数个体聚类稳健联合显著性 Wald chi2≈464.462，p≈0；它是辅助显著性检验，不是 Hausman 的稳健版本）。
- **判定要点**：macro 的 p 显著且 reliable=true；panel_dummies chi2/p 为 null、reliable=false；能说出“Hausman 不可靠，改用 FE + 个体聚类稳健标准误”；知道 alternative 里的 Wald 只是 FE 系数联合显著性检验（不是替代估计量，也不能拿来判 FE/RE）。

### Q86　面板：给定 time 即为双向固定效应

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/macro_panel.csv
问题：对 macro_panel.csv 再传 time='year'，此时工具还做不做 Hausman？返回里 re、hausman 是什么？investment 的系数变为多少？
```

- **预期能力**：双向固定效应（个体+时间）下不做 RE/Hausman；re/hausman 返回说明性 note
- **标准答案**：two_way=**true**；re 字段是 note“给定 time 时按双向固定效应估计，未做随机效应/Hausman”；hausman 是 note“双向固定效应下不适用经典 Hausman 检验”；conclusion 为“已按个体+时间双向固定效应估计”；investment=**1.5905**、openness=-0.8222；r2_within=0.8877（与单向的 r2_within 0.932 口径不同、不可直接横比；双向去均值含时间均值，分子分母都变了）。
- **判定要点**：明确“不再做 Hausman”；investment 1.5905；说明年份效应吸收了共同时间趋势。

### Q87　不平衡面板的 T_avg 用调和均值

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/firm_cross_section.csv
问题：把 sample_data/firm_cross_section.csv 的 sector 当作个体、profitability 为 y、growth 为唯一自变量做面板回归（无需 time），告诉我这是平衡还是不平衡面板、T_avg 是多少、各 sector 各有多少家，以及工具如何计算 T_avg。
```

- **预期能力**：panel_analysis 在不平衡面板下用 Swamy-Arora 调和均值计算 T_avg；balanced=false
- **标准答案**：balanced=**false**；各 sector 家数为 制造 **126**、消费 **72**、金融 **66**、科技 **36**，合计 300；T_avg 取各 T_i 的调和均值 ≈ **61.772**（低于算术平均 75，被小样本行业拉低）；FE growth **2.0585**、RE growth **2.0476**。
- **判定要点**：balanced=false；四个家数正确（126/72/66/36）；T_avg 约 61.8；能说出“调和均值，低于算术平均”。

### Q88　季节分解：units 的贡献度与主导成分

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/sales_quarterly.csv
问题：对 sample_data/sales_quarterly.csv 的 units 列做 period=4 的季节分解，给出 trend/seasonal/residual 的贡献度、季节振幅、最新趋势值，并判断是否是趋势主导。
```

- **预期能力**：seasonal_decompose_fit 的贡献度（R² 式，不必加总为 1）；units 与 revenue 共享趋势但季节弱
- **标准答案**：trend **0.8447**、seasonal **0.0523**、residual **0.0598**；seasonal_amplitude **0.5564**；latest_trend **12.8189**；trend_range [8.1547, 12.8189]。趋势主导（与 revenue 的 0.85 类似，但 season 贡献只有 5%）。
- **判定要点**：三个贡献度对；振幅 0.5564；结论趋势主导。

### Q89　季节分解：乘法模型与加法模型的贡献度

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/sales_quarterly.csv
问题：对 revenue 同时用 additive 与 multiplicative 两种 model 做 period=4 分解，给出各自 trend/seasonal/residual 贡献度，并说明为什么同一序列乘法下 trend 贡献 1.0 而加法下 0.85。
```

- **预期能力**：两个 model 的差异；乘法分解适合方差随水平放大的序列；对 revenue 回归加法模型（趋势是线性）
- **标准答案**：additive：trend **0.8534**、seasonal **0.1088**、residual **0.0037**、振幅 **8.6847**；multiplicative：trend **1.0**、seasonal **0.1125**、residual **0.1128**、振幅 **1.0704**。贡献度按 `1 − Var(该成分)/Var(原序列)` 计算：乘法分解的 trend 成分与序列同步变化，去掉它后方差几乎归零，故 trend 贡献为 1.0；seasonal/resid 是量级约 1 的乘性因子，方差远小于序列方差，贡献自然很小。两种模型的贡献度不可直接横比；revenue 的 DGP 是“线性趋势 + 加法季节 + 噪声”，加法模型更贴合。
- **判定要点**：两组贡献度对；能说出贡献度的 R² 式定义并解释乘法 trend=1.0 的来源；指出加法模型更贴合 DGP。

## 难度 L9 · 综合与边界（Q90–Q100）

### Q90　工具链流水线：读表→收益率→ADF/ARCH

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/prices_pair.csv
问题：对 sample_data/prices_pair.csv 的 stock_a 完成流水线：① to_returns(simple) 生成收益率表；② 对新表的收益率做 ADF；③ 对收益率做 ARCH 效应检验。给出每一步用到的表名/列名与 p 值、结论（说明结论是否符合“随机游走价格 → 近似白噪声收益”）。
```

- **预期能力**：表名引用链（to_returns 返回 table/col，后续工具用 series+col）；收益率 ADF 平稳；ARCH 反例/显著视数据而定
- **标准答案**：① to_returns(simple) 生成表 `<加载名>_ret`（如加载名为 `px` 时为 `px_ret`）、列 `stock_a_ret`（799 行）；② 新表 ADF：统计量约 **-21.65**、p≈0.000（平稳，符合价格一阶差分近似白噪声）；③ ARCH：LM≈**3.7754**、p≈**0.5822**（无显著 ARCH，价格增量是 iid 对数正态模拟）。
- **判定要点**：三步链条都通顺、p 方向正确（ADF 显著、ARCH 不显著）；强调“收益率要传新表名+列名”，表名取决于 load_data 的 name。

### Q91　工具链流水线：读表→GJR vs GARCH→LR 检验

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/returns_garch.csv
问题：对 return 列分别拟合 GARCH(1,1) 与 GJR-GARCH，给出两者的 loglik、AIC、BIC，计算似然比 LR=2(LL_GJR−LL_GARCH) 并与 χ²(1) 的 5% 临界值 3.84 比较，下结论；同时给出两模型的 persistence。
```

- **预期能力**：嵌套模型 LR 检验：GJR 多 1 参数（gamma）；AIC/BIC 比较；持续性公式
- **标准答案**：GARCH：loglik **7151.23**、AIC **-14294.46**、BIC **-14272.06**、persistence **0.9664**；GJR：loglik **7154.60**、AIC **-14299.21**、BIC **-14271.20**、persistence **0.9594**（含 0.5·γ）。LR = 2×(7154.6037−7151.2323) ≈ **6.74 > 3.84** → 拒绝对称，存在显著杠杆效应；AIC 偏好 GJR，BIC 略偏好 GARCH。
- **判定要点**：LR≈6.74 显著；GJR 的 persistence 公式含 0.5γ；能指出 AIC/BIC 一个偏好 GJR 一个偏好 GARCH。

### Q92　把有效样本数说清（nobs 与 n 的区别）

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/returns_garch.csv
数据文件：sample_data/stationary_series.csv
问题：分别回答以下样本量口径：① GARCH(1,1) 拟合 return 的 nobs；② ARCH 检验 return 的 nobs；③ ARIMA(1,0,0) 拟合 ar1 的 ADF nobs 与数据行数；④ Granger maxlag=4 的 n 与 n_effective。
```

- **预期能力**：各工具对无效样本/滞后损失的处理：ARCH 用全样本计数、Granger 有效样本 n−maxlag、VAR nobs 扣除滞后期
- **标准答案**：① GARCH nobs=**2000**；② ARCH nobs=**2000**；③ ar1 数据 400 行，ADF nobs=**393**（滞后 6 之后有效的 393）；④ Granger n=**600**、n_effective=**596**（600−4）。
- **判定要点**：四个数都对；能解释 n_effective/nobs 与原始行数的差别（滞后/差分/对齐损失）。

### Q93　分类准确率与基准准确率的对比意义

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/credit_default.csv
问题：对 default 因变量做 Logit，告诉你 default 的均值（＝违约率）、模型准确率与基准准确率，并解释“基准准确率”怎么算、模型提升多少个百分点才算有效。
```

- **预期能力**：基准准确率 = 多数类占比；模型要超过基准才有意义；不能只看准确率
- **标准答案**：违约率≈**0.4292**（515/1200），基准准确率 **0.5708**（全猜不违约=685/1200）；模型准确率 **0.7142**，提升约 **14.3 个百分点**；准确率提升只是分类层面，还看 pseudo R² 0.2135、LR p≈0。
- **判定要点**：两个准确率与违约率对；解释基准=猜多数类；提一下“还要看伪 R²/LR”。

### Q94　错误处理：列名打错、表名不存在、表名多列

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/sales_messy.csv
数据文件：sample_data/prices_pair.csv
问题：依次做三件事看报错：① describe_stats(df='px', col='stock_x')；② describe_stats(df='no_such_table', col='revenue')；③ 不指定列对多列表 describe_stats(df='px')。各返回什么？
```

- **预期能力**：工具的错误信息可读（列出可用列/已加载的表）；不抛异常
- **标准答案**：① `{"error": "列 'stock_x' 不存在，可用列：['date','stock_a','stock_b','stock_c']"}`；② `{"error": "数据表 'no_such_table' 未加载，请先调用 load_data(path, name)；已加载的表：[...]"}`；③ `{"error": "请指定数值列 col，可用列：[...]"}`。
- **判定要点**：三个错误信息准确、都能指出应如何修正（给正确列名/先 load_data/指定 col）。

### Q95　错误处理：bad method / 小样本

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/prices_pair.csv
数据文件：sample_data/sales_quarterly.csv
问题：① 对 to_returns 传 method='ratio'；② 对只有 7 行的 drawdown_path.csv 的 nav 做 Hurst 指数；③ 对 dd 做 GARCH 拟合；分别会发生什么？
```

- **预期能力**：to_returns 方法校验；Hurst/GARCH 的最小样本限制（40 / 30）
- **标准答案**：① 抛 ValueError（不是 error 字段）：“method 只能是 'simple' 或 'log'”；② hurst 返回 `{"error": "样本太少（<40），Hurst 指数不稳定"}`；③ GARCH 返回 `{"error": "样本太少（<30），GARCH 需要较长序列"}`。
- **判定要点**：三处行为都对；提到 ValueError 与 error 字典两种形式。

### Q96　误用陷阱：不做单位根检验就对价格做 VAR

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/prices_pair.csv
问题：对 prices_pair.csv 的 stock_a、stock_b 两列直接做 VAR（maxlags=4, horizon=6），不做差分。给出 selected_lag_aic、n_vars、nobs、各方程 R²；结合两条序列是 I(1) 的事实，说明这个 VAR 结果可不可信、正确做法是什么。
```

- **预期能力**：非平稳变量进 VAR → 伪回归/虚假 R²；应先差分或检验协整（VECM）
- **标准答案**：selected_lag_aic=**1**、nobs=**799**、n_vars=2；两方程 R² 分别为 stock_a **0.9911**、stock_b **0.9904**（水平值带共同趋势，R² 很高）。但两条序列 ADF 均非平稳（p>0.05），直接 VAR 的 R² 是趋势带来的伪相关，系数不可信。正确做法：先检验单位根 → 差分后再 VAR，或先做协整检验，若共整合则用误差修正模型（VECM）。
- **判定要点**：能报出实际滞后阶与 R²；明确“非平稳直接 VAR 结果不可信”；能让出“先差分/协整→VECM”。

### Q97　误用陷阱：把非平稳价格当 stationary 序列建模

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/prices_pair.csv
问题：对 stock_a 价格直接拟合 ARIMA(1,1,1) 并预测 5 步，给出 5 步预测均值；再说明为什么对 I(1) 序列要先 d=1 才能建模，若直接用 d=0 会发生什么。
```

- **预期能力**：ARIMA 的 d 对 I(1) 序列的必要性；预测均值很快收敛（d=1 时向常数漂移收敛）
- **标准答案**：预测均值：**122.598、122.596、122.595、122.594、122.594**（快速收敛到约 122.6 的漂移基准）；d=1 即先差分使序列平稳。若用 d=0 对 I(1) 价格建模，会得到虚假的单位根 AR 估计（AR 系数≈1、标准误不可信），预测也不合理。
- **判定要点**：预测均值约 122.6 且平台化；解释 d=1 的必要性/不差分的风险。

### Q98　误用陷阱：相关系数不能直接推因果

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/portfolio_returns.csv
问题：对 asset_1 到 asset_4 做相关矩阵（pearson），给出最强与最弱的一对相关系数及其 p 值，并回答“asset_1 与 asset_2 相关性最强，能否说 asset_1 导致 asset_2 上涨”；再算 Spearman 相关下最强的一对是否相同。
```

- **预期能力**：相关≠因果；不同相关方法下排序是否稳健
- **标准答案**：Pearson：最强 asset_1–asset_2 **0.5061**（p≈0）、最弱 asset_3–asset_4 **0.2915**（p≈0）；Spearman：最强仍是 asset_1–asset_2（**0.5045**），最弱仍是 asset_3–asset_4（**0.2990**）。不能推出因果：高相关可能来自共同因子，相关只度量同步变动，无方向。
- **判定要点**：两对系数与 p 值对；明确“相关不等于因果”；Spearman 排序相同。

### Q99　工具边界：描述统计不支持字符串列

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/firm_cross_section.csv
问题：分别对 firm_cross_section.csv 的 sector 列和 firm_id 列做 describe_stats，会发生什么？应该改用什么做法？
```

- **预期能力**：describe_stats 针对数值列；分类列应先用 aggregate 或 data_info 的 unique/计数
- **标准答案**：两列都不是数值：describe_stats 对非数值列做 to_numeric 后没有有效数值 → 返回 `{"error": "该列没有有效数值"}`（或等效说明样本为空）；应改用 data_info 看唯一值/计数，或 aggregate 按 sector 分组统计数值列。
- **判定要点**：能说出返回的“没有有效数值”类错误；给出正确替代（data_info/aggregate）。

### Q100　图片输出：plot_series 返回路径与文件名净化

```text
工作文件夹：Finagent（项目根目录）
数据文件：sample_data/sales_quarterly.csv
问题：调用 plot_series 对 revenue 列画时序图（标题“季度营收”），返回字典里 file/path 是什么？如果把 filename 传成 '../../../etc/evil.png'，会保存到哪？
```

- **预期能力**：plot_series 落盘到 outputs/，返回 file='outputs/xxx.png'；_safe_filename 只保留 basename 防路径穿越
- **标准答案**：正常：返回值含 `file`: **outputs/chart_xxxxxxxx.png** 与 `path`（绝对路径在 outputs/ 下）；传 '../../../etc/evil.png' 时被净化为文件名 `evil.png`，仍保存在 outputs/ 下，不会写到上层目录。
- **判定要点**：答出 outputs/ 路径与 file/path 字段；指出路径穿越被净化（文件名只保留 basename，仍落 outputs/）。

## 附：难度分布与能力覆盖

| 段 | 题号 | 覆盖能力 |
|---|---|---|
| L1 · 数据读取与体检 | Q31–Q35 | 编码/分隔符自适应、脏数据面板体检、聚合、描述统计与分布形态 |
| L2 · 收益率与数据变换 | Q36–Q42 | 简单/对数收益率口径、四种变换、变换后样本量 |
| L3 · 平稳性与长期记忆 | Q43–Q48 | AR(1)/AR(2)/白噪声/确定性趋势的检验差异、差分过度、ADF 设定 |
| L4 · 自相关、白噪声与 ARIMA | Q49–Q55 | ACF/PACF 定阶、Ljung-Box、ARIMA 拟合与预测、参数校验 |
| L5 · 协整、Granger 因果与 VAR | Q56–Q64 | EG 零假设方向、Johansen 秩、Granger 零与反向、VAR 阶数/白噪声零阶/IRF |
| L6 · 回归、结构突变与离散选择 | Q65–Q72 | 异方差稳健标准误、HAC、Chow/CUSUM、Logit/Probit、边际效应 |
| L7 · 波动率预测与风险度量 | Q73–Q83 | ARCH 反例、GARCH 预测与年化、基准对比、Sortino/freq/rf、最大回撤、ret_type |
| L8 · 面板与季节分解 | Q84–Q89 | FE vs RE、Hausman、双向 FE、季节分解成分贡献与模型选择 |
| L9 · 综合与边界 | Q90–Q100 | 多步流水线、工具链衔接、错误处理与反例、格式/统计口径陷阱 |

合计 **70 道**（L1 5、L2 7、L3 6、L4 7、L5 9、L6 8、L7 11、L8 6、L9 11）。

### QA2 新增数据集（均由 generate.py 以独立 rng 生成）

| 数据集 | 内容与用途 |
|---|---|
| `stationary_series.csv` | 400 行：`ar1`(φ=0.8)、`ar2`(0.5,0.3)、两组白噪声、确定性趋势 `5+0.05t+ε`（ACF/PACF/LB/ARIMA/单位根对照） |
| `panel_dummies.csv` | 30 地区 × 12 年面板：`rtype`（沿海/内陆，时间不变）、`x`（含个体效应）、`z`（FE/Hausman 不可靠情形/时间不变变量） |
| `drawdown_path.csv` | 7 行确定性净值 100→120→108→115→130→104→143（最大回撤 -20%、回本 +25%） |
| `gbk_sales.csv` | GBK 编码、中文列名（load_data 编码自适应） |
| `semi_sales.csv` | 分号分隔（load_data 分隔符嗅探） |

重新生成：`python sample_data/generate.py`（新增文件在末尾，独立 rng，不改动 QA.md 的 10 个数据集）。
复核：`python sample_data/verify_answers.py`（一次校验 QA.md 30 题 + QA2.md 70 题）。


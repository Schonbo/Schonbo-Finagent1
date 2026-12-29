# -*- coding: utf-8 -*-
"""generate.py —— 生成 sample_data/ 下的测试数据（固定随机种子，结果可复现）。

设计原则：每个数据集都由**明确的数据生成过程（DGP）**产生，因此"标准答案"是已知的，
而不是事后从数据里猜出来的。数据与配套问答见 QA.md（Q1–Q30，已验证）与
QA2.md（Q31–Q100，补充题）。

注意：主 rng 的消费顺序**不可随意调整**——改变任何一步都会让后续数据集整体变化，
从而使 QA.md 的标准答案全部失效。新增数据集请放在 main() 末尾，或用独立的 rng 实例。
QA2.md 新增的数据集一律使用独立 rng（SEED+3、SEED+4），且不与主 rng 共享状态。

运行（Windows 与 macOS / Linux 语法一致）：
    python sample_data/generate.py                 # 就地重写 sample_data/ 下的 CSV
    python sample_data/generate.py --out /tmp/x    # 写到别的目录（便于对比，不动原数据）
    python sample_data/generate.py --check         # 只读核对现有 CSV 是否与 DGP 一致
    python sample_data/generate.py --only prices_pair.csv --out /tmp/x   # 只生成一份

--check 只读、不改文件，适合在改完代码后确认数据没有被意外改动。
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

OUT = os.path.dirname(os.path.abspath(__file__))
SEED = 20260501


def _write(df, name, **kw):
    path = os.path.join(OUT, name)
    df.to_csv(path, index=False, encoding="utf-8", **kw)
    print(f"  {name:26s} {df.shape[0]:5d} 行 × {df.shape[1]:2d} 列")


def gen_panel(rng):
    """宏观面板：30 个地区 × 15 年。个体效应 alpha_i 与 x1 相关 → 应选固定效应。"""
    n_ent, years = 30, list(range(2005, 2020))
    rows = []
    for i in range(n_ent):
        u = rng.normal(0, 1)                     # 不可观测的地区禀赋
        alpha = 1.8 * u + rng.normal(0, 0.5)     # 与 u 相关（连带到 x1）
        for k, yr in enumerate(years):
            t = k - (len(years) - 1) / 2
            x1 = 0.2 * t + 1.2 * u + rng.normal(0, 0.5)   # x1 同时含时间趋势与地区禀赋
            x2 = rng.normal(10, 2)
            time_effect = 0.3 * t + rng.normal(0, 0.2)
            y = 3.0 + 1.5 * x1 - 0.8 * x2 + alpha + time_effect + rng.normal(0, 0.6)
            rows.append({"region": f"R{i + 1:02d}", "year": yr,
                         "gdp_growth": round(y, 6), "investment": round(x1, 6),
                         "openness": round(x2, 6)})
    return pd.DataFrame(rows)


def gen_prices_pair(rng):
    """协整对：y = 1.5x + AR(1) 平稳误差；z 为独立随机游走（反例）。"""
    n = 800
    dates = pd.bdate_range("2021-01-04", periods=n)
    ex = rng.normal(0, 0.01, n)
    x = 100 * np.exp(np.cumsum(0.0002 + ex))          # 带漂移的随机游走
    u = np.zeros(n)
    for t in range(1, n):
        u[t] = 0.6 * u[t - 1] + rng.normal(0, 0.5)    # 平稳的协整误差
    y = 1.5 * x + u + 30                              # 与 x 协整
    ez = rng.normal(0, 0.01, n)
    z = 50 * np.exp(np.cumsum(ez))                    # 独立随机游走（与 y 无协整）
    return pd.DataFrame({"date": dates.strftime("%Y-%m-%d"),
                         "stock_a": np.round(x, 4), "stock_b": np.round(y, 4),
                         "stock_c": np.round(z, 4)})


def gen_garch(rng):
    """GJR-GARCH 收益率：omega=2e-6, alpha=0.05, gamma=0.08, beta=0.87。
    杠杆效应（gamma>0）与波动聚集都应被检验出来。"""
    n = 2000
    mu, omega, alpha, gamma, beta = 0.0004, 2e-6, 0.05, 0.08, 0.87
    ret = np.zeros(n)
    sig2 = np.full(n, omega / (1 - alpha - 0.5 * gamma - beta))
    z = rng.standard_normal(n)
    for t in range(1, n):
        prev = ret[t - 1]
        sig2[t] = omega + alpha * prev ** 2 + gamma * (prev < 0) * prev ** 2 + beta * sig2[t - 1]
        ret[t] = mu + np.sqrt(sig2[t]) * z[t]
    dates = pd.bdate_range("2018-01-02", periods=n)
    # 另造一个无关的基准收益（用于相关矩阵）
    bench = 0.0002 + rng.normal(0, 0.008, n)
    return pd.DataFrame({"date": dates.strftime("%Y-%m-%d"),
                         "return": np.round(ret, 8),
                         "benchmark": np.round(bench, 8),
                         "realized_vol": np.round(np.sqrt(sig2), 8)})


def gen_seasonal(rng):
    """季度营收：线性趋势 + 周期 4 的强季节 + 噪声。"""
    periods = 64
    t = np.arange(periods)
    trend = 100 + 0.8 * t
    seasonal = 8.0 * np.sin(2 * np.pi * t / 4) + 2.0 * np.cos(2 * np.pi * t / 4)
    revenue = trend + seasonal + rng.normal(0, 1.5, periods)
    years = 2010 + t // 4
    quarters = t % 4 + 1
    return pd.DataFrame({
        "quarter": [f"{y}Q{q}" for y, q in zip(years, quarters)],
        "revenue": np.round(revenue, 4),
        "units": np.round(revenue / 12 + rng.normal(0, 0.5, periods), 4),
    })


def gen_credit(rng):
    """违约二元变量：真实 Logit 系数 b0=-0.5, b1=1.2, b2=-0.9, b3=0（x3 无关）。"""
    n = 1200
    x1 = rng.normal(0, 1, n)          # 杠杆
    x2 = rng.normal(0, 1, n)          # 盈利
    x3 = rng.normal(0, 1, n)          # 纯噪声
    lin = -0.5 + 1.2 * x1 - 0.9 * x2 + 0.0 * x3
    p = 1 / (1 + np.exp(-lin))
    default = rng.binomial(1, p)
    return pd.DataFrame({"firm_id": [f"F{i + 1:04d}" for i in range(n)],
                         "leverage": np.round(x1, 6), "profit": np.round(x2, 6),
                         "noise_factor": np.round(x3, 6), "default": default})


def gen_cross_section(rng):
    """截面回归：y = 2 + 0.5x1 - 1.2x2 + 2.0x3 + 异方差噪声；x4 与 x1 高度共线。"""
    n = 300
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    x3 = rng.normal(0, 1, n)
    x4 = 0.95 * x1 + rng.normal(0, 0.3, n)
    sd = 0.5 * (1 + np.abs(x1))                 # 异方差
    y = 2.0 + 0.5 * x1 - 1.2 * x2 + 2.0 * x3 + rng.normal(0, 1, n) * sd
    sector = rng.choice(["制造", "金融", "消费", "科技"], n, p=[0.4, 0.2, 0.25, 0.15])
    return pd.DataFrame({"firm_id": [f"C{i + 1:04d}" for i in range(n)],
                         "profitability": np.round(y, 6), "size": np.round(x1, 6),
                         "leverage": np.round(x2, 6), "growth": np.round(x3, 6),
                         "size_dup": np.round(x4, 6), "sector": sector})


def gen_causal(rng):
    """VAR 结构：y_t = 0.5y_{t-1} + 0.6x_{t-1} + 0.4x_{t-2} + e；x 外生；z 独立。"""
    n = 600
    x = np.zeros(n)
    y = np.zeros(n)
    z = np.zeros(n)
    for t in range(2, n):
        x[t] = 0.4 * x[t - 1] + rng.normal(0, 0.7)
        y[t] = 0.5 * y[t - 1] + 0.6 * x[t - 1] + 0.4 * x[t - 2] + rng.normal(0, 0.5)
        z[t] = 0.3 * z[t - 1] + rng.normal(0, 0.7)
    dates = pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame({"date": dates.strftime("%Y-%m-%d"),
                         "spread": np.round(y, 6), "policy_rate": np.round(x, 6),
                         "noise_series": np.round(z, 6)})


def gen_portfolio(rng):
    """四资产因子模型日收益：单因子 + 异质冲击，用于相关矩阵与风险度量。"""
    n = 500
    f = rng.normal(0, 0.01, n)
    betas = np.array([1.0, 1.2, 0.6, 0.8])
    idio_sd = np.array([0.010, 0.012, 0.008, 0.015])
    means = np.array([0.0004, 0.0006, 0.0003, 0.0005])
    rets = np.column_stack([means[i] + betas[i] * f + rng.normal(0, idio_sd[i], n)
                            for i in range(4)])
    dates = pd.bdate_range("2022-01-03", periods=n)
    return pd.DataFrame({"date": dates.strftime("%Y-%m-%d"),
                         "asset_1": np.round(rets[:, 0], 8),
                         "asset_2": np.round(rets[:, 1], 8),
                         "asset_3": np.round(rets[:, 2], 8),
                         "asset_4": np.round(rets[:, 3], 8)})


def gen_messy(rng):
    """脏数据（独立 rng，不扰动其他数据集）：重复行、缺失、常数列、乱序时间列。

    用于验证「读取 → 清洗」环节：data_info/load_data 的质量体检必须发现
    重复行、常数列、乱序时间，并在排序后给出正确的时间序列结论。
    """
    n = 60
    dates = pd.bdate_range("2023-01-02", periods=n)
    # 乱序（故意打散），并人为制造重复行与缺失
    shuffled = np.asarray(dates.to_numpy()).copy()
    rng.shuffle(shuffled)
    sales = 1000 + 5 * np.arange(n) + rng.normal(0, 40, n)
    sales[7] = np.nan                     # 少量缺失
    sales[20] = np.nan
    rows = pd.DataFrame({
        "date": pd.to_datetime(shuffled).strftime("%Y-%m-%d"),
        "revenue": np.round(sales, 2),
        "store_id": rng.choice(["S01", "S02", "S03"], n),
        "tax_rate": 0.05,                 # 常数列
    })
    # 前 6 行整体重复
    rows = pd.concat([rows.iloc[:6], rows], ignore_index=True)
    return rows


def gen_regime(rng):
    """结构突变（Chow 测试）：前 120 期 y = 1.0 + 0.5x，后 80 期斜率变为 1.5。
    断点在第 120 期附近，回归残差的 Chow 检验必须显著。"""
    n1, n2 = 120, 80
    x1 = rng.normal(0, 1, n1)
    x2 = rng.normal(0, 1, n2)
    y1 = 1.0 + 0.5 * x1 + rng.normal(0, 0.5, n1)
    y2 = 1.0 + 1.5 * x2 + rng.normal(0, 0.5, n2)
    dates = pd.bdate_range("2019-01-02", periods=n1 + n2)
    return pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "output": np.round(np.concatenate([y1, y2]), 6),
        "input_factor": np.round(np.concatenate([x1, x2]), 6),
    })


# ===========================================================================
# 以下为 QA2.md（70 题补充测试题）新增的数据集。
# 约定：一律使用独立 rng（SEED+3 起），不碰主 rng；每份数据的 DGP 写在函数注释里，
# 因此标准答案可以由 DGP 推出，而不是从数据里"猜"。固定种子 → 结果可复现。
# ===========================================================================

def gen_stationary_series(rng):
    """平稳序列与白噪声：用于 ADF/KPSS/PP 对照、ACF/PACF 定阶、Ljung-Box、ARIMA 建模。

    ar1:          x_t = 0.8 x_{t-1} + e_t                 （e ~ N(0,1)）
    ar2:          x_t = 0.5 x_{t-1} + 0.3 x_{t-2} + e_t   （e ~ N(0,1)）
    white_noise / white_noise2: 两组独立 iid N(0,1)
    trend_series: 5 + 0.05*t + N(0,1)，t=1..400（确定性线性趋势，带常数项的 ADF 检不出平稳）
    所有序列 n=400，AR 过程 burn-in 100。
    """
    n, burn = 400, 100

    def _sim(phi):
        e = rng.normal(0, 1, n + burn)
        x = np.zeros(n + burn)
        for t in range(len(phi), n + burn):
            x[t] = sum(phi[i] * x[t - 1 - i] for i in range(len(phi))) + e[t]
        return x[burn:]

    ar1 = _sim([0.8])
    ar2 = _sim([0.5, 0.3])
    wn1 = rng.normal(0, 1, n)
    wn2 = rng.normal(0, 1, n)
    t = np.arange(1, n + 1)
    trend = 5 + 0.05 * t + rng.normal(0, 1, n)
    return pd.DataFrame({"obs_id": t, "ar1": np.round(ar1, 6), "ar2": np.round(ar2, 6),
                         "white_noise": np.round(wn1, 6), "white_noise2": np.round(wn2, 6),
                         "trend_series": np.round(trend, 6)})


def gen_panel_dummies(rng):
    """带分组与"时间不变变量"的面板：用于 FE/RE/Hausman 与时间不变变量的识别问题。

    30 个地区 × 12 年（2010–2021）：
      y_it = 2.0 + 1.2 x_it - 0.5 z_it + alpha_i + 0.4*(沿海) + 0.1*(year-2010) + e_it
      alpha_i ~ N(0, 0.8)
      x_it = 0.5*alpha_i + N(0, 0.4)   （与个体效应相关 → 固定效应必要）
      z_it ~ N(0, 1)
    rtype（沿海/内陆）不随时间变化，个体固定效应会把它完全吸收。
    """
    rows = []
    for i in range(30):
        alpha = rng.normal(0, 0.8)
        rtype = "沿海" if i < 12 else "内陆"
        for k, yr in enumerate(range(2010, 2022)):
            x = 0.5 * alpha + rng.normal(0, 0.4)
            z = rng.normal(0, 1)
            y = (2.0 + 1.2 * x - 0.5 * z + alpha + 0.4 * (rtype == "沿海")
                 + 0.1 * k + rng.normal(0, 0.5))
            rows.append({"region": f"P{i + 1:02d}", "year": yr, "rtype": rtype,
                         "y": round(y, 6), "x": round(x, 6), "z": round(z, 6)})
    return pd.DataFrame(rows)


def gen_drawdown_path():
    """确定性净值路径：100 → 120 → 108 → 115 → 130（峰）→ 104（谷）→ 143。
    最大回撤 = 104/130 - 1 = -20%；涨回前高需要 130/104 - 1 = 25%。"""
    return pd.DataFrame({"step": [1, 2, 3, 4, 5, 6, 7],
                         "nav": [100.0, 120.0, 108.0, 115.0, 130.0, 104.0, 143.0]})


def gen_encoding_files():
    """两个小文件，用于验证 load_data 的编码/分隔符自适应：
      gbk_sales.csv : GBK 编码，中文列名（地区/月份/销售额），12 行
      semi_sales.csv: 分号分隔（;），列 date/col_a/col_b，12 行
    """
    months = [f"2023-{m:02d}-01" for m in range(1, 13)]
    gbk = pd.DataFrame({"地区": ["上海", "上海", "北京", "北京", "广州", "广州",
                                "深圳", "深圳", "杭州", "杭州", "成都", "成都"],
                        "月份": months,
                        "销售额": np.round(200 + 5 * np.arange(12), 2)})
    semi = pd.DataFrame({"date": months,
                         "col_a": np.round(np.linspace(10, 21, 12), 2),
                         "col_b": np.round(np.linspace(50, 105, 12), 2)})
    return gbk, semi


def main():
    # 主 rng 顺序保持稳定：改动这里的顺序会使全部标准答案失效
    rng = np.random.default_rng(SEED)
    print(f"生成测试数据（seed={SEED}）→ {OUT}")
    _write(gen_panel(rng), "macro_panel.csv")
    _write(gen_prices_pair(rng), "prices_pair.csv")
    _write(gen_garch(rng), "returns_garch.csv")
    _write(gen_seasonal(rng), "sales_quarterly.csv")
    _write(gen_credit(rng), "credit_default.csv")
    _write(gen_cross_section(rng), "firm_cross_section.csv")
    _write(gen_causal(rng), "causal_pair.csv")
    _write(gen_portfolio(rng), "portfolio_returns.csv")
    # 新增数据集放在最后，且用独立 rng，绝不扰动上面的数据
    _write(gen_messy(np.random.default_rng(SEED + 1)), "sales_messy.csv")
    _write(gen_regime(np.random.default_rng(SEED + 2)), "regime_change.csv")
    # ---- QA2.md（70 题）新增数据集：全部使用独立 rng，重新生成不会改动上面任何 CSV ----
    _write(gen_stationary_series(np.random.default_rng(SEED + 3)), "stationary_series.csv")
    _write(gen_panel_dummies(np.random.default_rng(SEED + 4)), "panel_dummies.csv")
    _write(gen_drawdown_path(), "drawdown_path.csv")
    gbk, semi = gen_encoding_files()
    gbk.to_csv(os.path.join(OUT, "gbk_sales.csv"), index=False, encoding="gbk")
    print(f"  {'gbk_sales.csv':26s} {gbk.shape[0]:5d} 行 × {gbk.shape[1]:2d} 列（GBK 编码）")
    semi.to_csv(os.path.join(OUT, "semi_sales.csv"), index=False, sep=";", encoding="utf-8")
    print(f"  {'semi_sales.csv':26s} {semi.shape[0]:5d} 行 × {semi.shape[1]:2d} 列（分号分隔）")
    print("完成。配套 30 道问题见 sample_data/QA.md，70 道补充题见 sample_data/QA2.md")


def check():
    """只读核对：磁盘上的 CSV 是否与当前 DGP 逐行一致（不写任何文件）。"""
    import pandas as pd

    rng = np.random.default_rng(SEED)
    expected = {
        "macro_panel.csv": gen_panel(rng),
        "prices_pair.csv": gen_prices_pair(rng),
        "returns_garch.csv": gen_garch(rng),
        "sales_quarterly.csv": gen_seasonal(rng),
        "credit_default.csv": gen_credit(rng),
        "firm_cross_section.csv": gen_cross_section(rng),
        "causal_pair.csv": gen_causal(rng),
        "portfolio_returns.csv": gen_portfolio(rng),
        "sales_messy.csv": gen_messy(np.random.default_rng(SEED + 1)),
        "regime_change.csv": gen_regime(np.random.default_rng(SEED + 2)),
        "stationary_series.csv": gen_stationary_series(np.random.default_rng(SEED + 3)),
        "panel_dummies.csv": gen_panel_dummies(np.random.default_rng(SEED + 4)),
        "drawdown_path.csv": gen_drawdown_path(),
    }
    gbk, semi = gen_encoding_files()
    expected["gbk_sales.csv"] = gbk
    expected["semi_sales.csv"] = semi
    bad = 0
    print(f"== 只读核对 {OUT} ==")
    for name, want in expected.items():
        path = os.path.join(OUT, name)
        if not os.path.exists(path):
            print(f"  [MISS] {name}")
            bad += 1
            continue
        kw = {"encoding": "gbk"} if name == "gbk_sales.csv" else (
            {"encoding": "utf-8", "sep": ";"} if name == "semi_sales.csv" else {})
        got = pd.read_csv(path, **kw)
        try:
            pd.testing.assert_frame_equal(got, want, check_dtype=False)
            print(f"  [OK]   {name}")
        except AssertionError as exc:
            bad += 1
            first = str(exc).strip().splitlines()[0]
            print(f"  [DIFF] {name}: {first}")
    print(f"不一致 {bad} 份；sales.csv 是固定演示文件，不参与生成。")
    return 0 if bad == 0 else 1


def run(out_dir=None, only=None):
    """按原顺序生成；out_dir 只改变落盘位置，不改变任何 rng 调用。"""
    global OUT
    original = OUT
    if out_dir:
        OUT = os.path.abspath(out_dir)
        os.makedirs(OUT, exist_ok=True)
    try:
        if only:
            rng = np.random.default_rng(SEED)
            if only == "macro_panel.csv":
                _write(gen_panel(rng), only)
            elif only == "prices_pair.csv":
                gen_panel(rng)
                _write(gen_prices_pair(rng), only)
            else:
                raise SystemExit(f"--only 目前只支持 macro_panel.csv / prices_pair.csv（其余数据集依赖主 rng 前序消费）")
        else:
            main()
    finally:
        OUT = original


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="生成 sample_data 下的可复现测试数据")
    parser.add_argument("--out", metavar="DIR", help="输出目录（缺省为 sample_data/）")
    parser.add_argument("--only", metavar="NAME", help="只生成某个 CSV（见 --help 说明）")
    parser.add_argument("--check", action="store_true", help="只读核对现有 CSV 与 DGP 是否一致")
    args = parser.parse_args()
    if args.check:
        sys.exit(check())
    run(args.out, args.only)

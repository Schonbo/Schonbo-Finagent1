# -*- coding: utf-8 -*-
"""verify_answers.py —— 复核 QA.md（Q1–Q30）与 QA2.md（Q31–Q100）的标准答案。

用法（Windows / macOS / Linux 相同，在任意目录均可执行）：
    python sample_data/verify_answers.py             # 全部复核
    python sample_data/verify_answers.py --qa2       # 只复核 QA2
    python sample_data/verify_answers.py --only 85   # 只看某一题（便于排错）

设计说明
--------
* 所有断言都基于 QA2.md 中写明的**标准答案**（不是照抄工具输出），并按
  “数值容差 / 方向性结论”两类区分：数值题给可复现的容差，方向题给硬断言。
* 脚本只读 CSV；会写盘的只有 Q100 的绘图（写进 <项目>/outputs/，用完即删）。
  因此它可以在干净的仓库里运行，不会污染 outputs/。
* 兼容细节：Windows 控制台默认 cp936 无法输出 ✅/❌，这里统一把 stdout/stderr
  改成 UTF-8（errors='replace'）；路径用 pathlib 拼装，不假设分隔符。
* 退出码：0 全部通过；1 有失败项；2 运行环境错误（数据文件缺失等）。
"""
from __future__ import annotations

import argparse
import io
import math
import os
import sys
import traceback

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# ---- 兼容 Windows 控制台编码：必须在任何中文输出之前完成 ----
def _force_utf8():
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is None:
            continue
        enc = (getattr(stream, "encoding", "") or "").lower().replace("_", "").replace("-", "")
        if enc.startswith("utf") and "replace" not in enc:
            continue
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    for name in ("PYTHONIOENCODING",):
        os.environ.setdefault(name, "utf-8")


_force_utf8()

import metrix as mx  # noqa: E402

D = HERE
fails: list[str] = []
passed = 0
ONLY = None
PLOT_CREATED: list[str] = []
# Q100 的图示显式落在这个目录的 outputs/ 下（独立于当前工作目录，脚本可从任意位置运行）。
TMP_PLOT_DIR = ROOT


def check(name, cond, detail=""):
    """记录一条断言；cond 必须是真的布尔值（禁止把 None 当通过）。"""
    global passed
    if ONLY is not None and not name.startswith(f"Q{ONLY}"):
        return
    ok = cond is True or (isinstance(cond, (bool, np.bool_)) and bool(cond))
    if ok:
        passed += 1
        print(f"  [PASS] {name}")
    else:
        fails.append(name)
        shown = detail
        if isinstance(detail, np.ndarray):
            shown = np.round(detail.astype(float), 6).tolist()
        elif isinstance(detail, (dict, list, tuple)):
            shown = repr(detail)[:400]
        elif detail == "":
            shown = ""
        else:
            shown = str(detail)[:400]
        extra = "" if shown == "" else f"  -> {shown}"
        print(f"  [FAIL] {name}{extra}")


def close(a, b, tol=1e-2):
    """数值比较：a/b 任一为 None 一律失败（不能静默跳过）。"""
    if a is None or b is None:
        return False
    try:
        av, bv = float(a), float(b)
    except (TypeError, ValueError):
        return False
    if math.isnan(av) or math.isnan(bv):
        return False
    return abs(av - bv) <= tol


def close_seq(xs, ys, tol):
    """逐项比较两个序列，长度不同直接失败。"""
    if xs is None or ys is None or len(xs) != len(ys):
        return False
    return all(close(a, b, tol) for a, b in zip(xs, ys))


def expect_value_error(fn, *needles):
    """运行 fn 并期望抛出 ValueError；返回 (是否满足, 实际异常文本)。"""
    try:
        fn()
    except ValueError as exc:
        msg = str(exc)
        return all(n in msg for n in needles), msg
    except Exception as exc:            # 其它异常不算通过
        return False, f"{type(exc).__name__}: {exc}"
    return False, "没有抛出异常"


def _require_files():
    need = [
        "macro_panel.csv", "prices_pair.csv", "returns_garch.csv", "sales_quarterly.csv",
        "credit_default.csv", "firm_cross_section.csv", "causal_pair.csv",
        "portfolio_returns.csv", "sales_messy.csv", "regime_change.csv",
        "stationary_series.csv", "panel_dummies.csv", "drawdown_path.csv",
        "gbk_sales.csv", "semi_sales.csv",
    ]
    missing = [f for f in need if not os.path.exists(os.path.join(HERE, f))]
    if missing:
        raise FileNotFoundError(f"缺少数据文件：{missing}（请确认工作目录含 sample_data/）")


def _load_all():
    """载入 QA1 + QA2 用到的全部数据集（只读，不落盘）。"""
    _require_files()
    mx.DATA_STORE.clear()
    items = [
        ("panel", "macro_panel.csv"), ("px", "prices_pair.csv"),
        ("ret", "returns_garch.csv"), ("q", "sales_quarterly.csv"),
        ("cr", "credit_default.csv"), ("cs", "firm_cross_section.csv"),
        ("cs2", "causal_pair.csv"), ("port", "portfolio_returns.csv"),
        ("mess", "sales_messy.csv"), ("rc", "regime_change.csv"),
        ("ss", "stationary_series.csv"), ("pdum", "panel_dummies.csv"),
        ("dd", "drawdown_path.csv"), ("gbk", "gbk_sales.csv"),
        ("semi", "semi_sales.csv"),
    ]
    for name, fname in items:
        mx.load_data(os.path.join(HERE, fname), name=name)


def q1_30():
    """QA.md 的 30 题（Q1–Q30）—— 与验证版保持一致，只做只读复核。"""
    macro = None
    print("\n== L1 基础：数据读取 / 描述统计 / 清洗 / 聚合 ==")
    d = mx.describe_stats("q", "revenue")
    check("Q1 均值≈125.18", close(d["mean"], 125.1774, 0.02), d["mean"])
    check("Q1 中位数≈125.01", close(d["median"], 125.0059, 0.02), d["median"])
    check("Q1 偏度≈0.006（近似对称）", close(d["skewness"], 0.0064, 0.05), d["skewness"])
    mi = mx.data_info("mess")
    qual = mi.get("quality") or {}
    check("Q2 重复行=6", qual.get("duplicate_rows") == 6, qual.get("duplicate_rows"))
    check("Q2 常数列含 tax_rate", "tax_rate" in (qual.get("constant_columns") or []),
          qual.get("constant_columns"))
    check("Q2 乱序时间列已被自动排序",
          bool(mx.DATA_STORE["mess"]["date"].is_monotonic_increasing),
          list(mx.DATA_STORE["mess"]["date"].head(3)))
    ag = mx.aggregate("cs", "sector", "profitability", agg="mean")
    rows = {r["sector"]: r["profitability"] for r in ag["preview"]}
    check("Q3 消费组均值最高", max(rows, key=rows.get) == "消费", rows)
    check("Q3 消费≈2.432", close(rows.get("消费"), 2.4319, 0.02), rows.get("消费"))
    tr = mx.to_returns("px", col="stock_a", method="log")
    check("Q4 对数收益率 n=799", tr["n"] == 799, tr["n"])
    check("Q4 对数均值≈0.000248", close(tr["mean"], 0.000248, 1e-4), tr["mean"])
    td = mx.transform_data("px", cols="stock_a", method="log_diff")
    s_diff = mx.DATA_STORE[td["name"]]["stock_a"]
    ad_diff = mx.adf_test(s_diff)
    check("Q5 log_diff 后 ADF 显著（平稳）", ad_diff["pvalue"] <= 0.05, ad_diff["pvalue"])
    ts = mx.to_returns("px", col="stock_a", method="simple")
    check("Q6 简单收益率均值≈0.000298", close(ts["mean"], 0.000298, 1e-4), ts["mean"])
    check("Q6 最小值≈-0.0319", close(ts["min"], -0.0319, 1e-3), ts["min"])
    c = mx.correlation_matrix("port")
    check("Q7 6 对相关系数", len(c["pvalues"]) == 6, len(c["pvalues"]))
    check("Q7 asset1~asset2≈0.506", close(c["corr"]["asset_1"][1], 0.5061, 0.02),
          c["corr"]["asset_1"][1])
    check("Q7 asset3~asset4≈0.292（最弱）", close(c["corr"]["asset_3"][3], 0.2915, 0.02),
          c["corr"]["asset_3"][3])
    d2 = mx.describe_stats("cs", "profitability")
    check("Q8 偏度≈-0.08（近似对称）", close(d2["skewness"], -0.0817, 0.05), d2["skewness"])
    check("Q8 超额峰度≈-0.24（近正态）", close(d2["kurtosis"], -0.2369, 0.15), d2["kurtosis"])

    print("\n== L2 平稳性：ADF / KPSS / 方差比 / Hurst ==")
    a = mx.adf_test("px", "stock_a")
    check("Q9 stock_a ADF 不显著（非平稳）", a["pvalue"] > 0.05, a["pvalue"])
    check("Q9 ADF 统计量≈-1.47", close(a["stat"], -1.4748, 0.05), a["stat"])
    check("Q10 一阶差分后 ADF 显著", ad_diff["pvalue"] <= 0.05, ad_diff["pvalue"])
    k = mx.kpss_test("px", "stock_a")
    check("Q11 KPSS 拒绝平稳（p<=0.05）", k["pvalue"] <= 0.05, k["pvalue"])
    check("Q11 KPSS 与 ADF 结论一致（都判非平稳）",
          ("非平稳" in (k.get("conclusion") or "")) and a["pvalue"] > 0.05,
          k.get("conclusion"))
    sc = mx.DATA_STORE["px"]["stock_c"]
    vr = mx.variance_ratio_test(sc)
    check("Q12 方差比不能拒绝随机游走（p>0.05）", vr["pvalue"] > 0.05, vr["pvalue"])
    check("Q12 VR≈0.99", close(vr["vr"], 0.9921, 0.05), vr["vr"])
    h = mx.hurst_exponent(sc)
    check("Q13 Hurst≈0.53（接近随机游走）", close(h["hurst"], 0.527, 0.06), h["hurst"])
    ub = mx.unitroot_battery("px", "stock_a")
    check("Q14 电池综合判非平稳", "非平稳" in ub["summary"], ub["summary"])

    print("\n== L3 协整 / 因果 / VAR ==")
    e1 = mx.coint_eg("px", "px", y_col="stock_a", x_col="stock_b")
    check("Q15 a-b 协整显著（p<=0.05）", e1["pvalue"] <= 0.05, e1["pvalue"])
    check("Q15 EG 统计量≈-14.05", close(e1["stat"], -14.0539, 0.2), e1["stat"])
    e2 = mx.coint_eg("px", "px", y_col="stock_a", x_col="stock_c")
    check("Q16 a-c 无协整（p>0.05）", e2["pvalue"] > 0.05, e2["pvalue"])
    mx.load_data(os.path.join(HERE, "prices_pair.csv"), name="px_j")   # 重新载入，后面依赖原表
    j = mx.johansen("px_j")
    check("Q17 Johansen 协整秩=1", j["r_trace_95"] == 1, j["r_trace_95"])
    check("Q17 date 列被排除", "date" in (j.get("excluded_columns") or []),
          j.get("excluded_columns"))
    g1 = mx.granger("cs2", "cs2", y_col="spread", x_col="policy_rate", maxlag=4)
    check("Q18 policy_rate → spread 显著（各阶 p<=0.05）",
          all(pv is not None and pv <= 0.05 for pv in g1["f_pvalues"].values()), g1["f_pvalues"])
    g2 = mx.granger("cs2", "cs2", y_col="policy_rate", x_col="spread", maxlag=4)
    check("Q19 spread ↛ policy_rate（各阶不显著）",
          all(pv is not None and pv > 0.05 for pv in g2["f_pvalues"].values()), g2["f_pvalues"])
    v = mx.var_fit("cs2", maxlags=4, horizon=6)
    check("Q19b VAR AIC 选 2 阶", v["selected_lag_aic"] == 2, v["selected_lag_aic"])
    check("Q19b VAR 排除 date 列", "date" in (v.get("excluded_columns") or []),
          v.get("excluded_columns"))

    print("\n== L4 回归 / 诊断 / 离散选择 / 结构突变 ==")
    o = mx.ols_fit("cs", "cs", y_col="profitability", x_cols="size,leverage,growth")
    check("Q20 size≈0.546", close(o["params"]["size"], 0.5464, 0.03), o["params"]["size"])
    check("Q20 leverage≈-1.214", close(o["params"]["leverage"], -1.2139, 0.03),
          o["params"]["leverage"])
    check("Q20 growth≈1.945", close(o["params"]["growth"], 1.9449, 0.03),
          o["params"]["growth"])
    check("Q20 R²≈0.86", close(o["r2"], 0.8615, 0.03), o["r2"])
    check("Q21 White 检验显著（存在异方差）", o["white_p"] <= 0.05, o["white_p"])
    o2 = mx.ols_fit("cs", "cs", y_col="profitability", x_cols="size,leverage,growth,size_dup")
    check("Q22 size VIF≈12.7（>10 共线）", close(o2["vif"]["size"], 12.7467, 1.5),
          o2["vif"]["size"])
    check("Q22 诊断里点出多重共线性", "多重共线" in o2["diagnostics"], o2["diagnostics"])
    ch = mx.chow_test("rc", "rc", y_col="output", x_cols="input_factor", break_at=120)
    check("Q23 Chow 显著（存在结构突变）", ch["pvalue"] <= 0.05, ch["pvalue"])
    check("Q23 F 统计量≈98.4", close(ch["f_stat"], 98.3944, 3.0), ch["f_stat"])
    lg = mx.probit_logit_fit("cr", "cr", y_col="default",
                             x_cols="leverage,profit,noise_factor", model="logit")
    check("Q24 leverage 显著", lg["pvalues"]["leverage"] <= 0.05, lg["pvalues"]["leverage"])
    check("Q24 noise_factor 不显著", lg["pvalues"]["noise_factor"] > 0.05,
          lg["pvalues"]["noise_factor"])
    check("Q24 leverage 边际效应≈0.208",
          close(lg["avg_marginal_effects"]["leverage"], 0.2084, 0.02),
          lg["avg_marginal_effects"]["leverage"])
    check("Q24 模型准确率高于基准", lg["accuracy"] > lg["baseline_accuracy"],
          (lg["accuracy"], lg["baseline_accuracy"]))

    print("\n== L5 波动率 / 风险 ==")
    ae = mx.arch_effect_test("ret", col="return")
    check("Q25 ARCH 效应显著", ae["pvalue"] <= 0.05, ae["pvalue"])
    gg = mx.garch_fit("ret", col="return")
    check("Q26 GARCH 收敛", gg["converged"], gg["converged"])
    check("Q26 持续性≈0.966", close(gg["persistence"], 0.9664, 0.01), gg["persistence"])
    check("Q26 AIC≈-14294", close(gg["aic"], -14294.46, 5.0), gg["aic"])
    gj = mx.gjr_garch_fit("ret", col="return")
    check("Q27 GJR gamma>0（杠杆效应）", float(np.atleast_1d(gj["gamma"])[0]) > 0, gj["gamma"])
    lr = 2 * (gj["loglik"] - gg["loglik"])
    check("Q27 LR 检验显著（≈6.74>3.84）", lr > 3.84, lr)
    rm = mx.risk_metrics("ret", col="return")
    check("Q28 Sharpe≈0.725", close(rm["sharpe"], 0.7251, 0.05), rm["sharpe"])
    check("Q28 VaR(95%)≈0.011", close(rm["var"], 0.010997, 0.002), rm["var"])
    check("Q28 CVaR≈0.0153", close(rm["cvar"], 0.015303, 0.002), rm["cvar"])
    check("Q28 最大回撤≈-0.19", close(rm["max_drawdown"], -0.1897, 0.02), rm["max_drawdown"])

    print("\n== L6 高级：面板 / 季节分解 ==")
    macro = mx.panel_analysis("panel", "panel", entity="region",
                              y_col="gdp_growth", x_cols="investment,openness")
    check("Q29 Hausman 显著（p<=0.05）", macro["hausman"]["pvalue"] <= 0.05,
          macro["hausman"]["pvalue"])
    check("Q29 Hausman 估计可靠", bool(macro["hausman"]["reliable"]), macro["hausman"]["reliable"])
    check("Q29 单向 FE investment≈2.626", close(macro["fe"]["params"]["investment"], 2.6264, 0.05),
          macro["fe"]["params"]["investment"])
    macro2 = mx.panel_analysis("panel", "panel", entity="region", time="year",
                               y_col="gdp_growth", x_cols="investment,openness")
    check("Q29 双向 FE investment≈1.591", close(macro2["fe"]["params"]["investment"], 1.5905, 0.05),
          macro2["fe"]["params"]["investment"])
    sd = mx.seasonal_decompose_fit("q", col="revenue", period=4)
    check("Q30 趋势贡献最大（≈0.853）", close(sd["contribution"]["trend"], 0.8534, 0.03),
          sd["contribution"])
    check("Q30 季节振幅≈8.68", close(sd["seasonal_amplitude"], 8.6847, 0.3),
          sd["seasonal_amplitude"])


def q31_100():
    """QA2.md 的 70 题（Q31–Q100）标准答案复现。"""
    print("\n== QA2 · L1 数据读取与体检 ==")
    gbk = mx.DATA_STORE["gbk"]
    check("Q31 GBK 中文表 12×3、中文列名",
          gbk.shape == (12, 3) and list(gbk.columns) == ["地区", "月份", "销售额"],
          list(gbk.columns))
    check("Q31 6 个地区各 2 行、销售额合计 2730",
          gbk["地区"].nunique() == 6 and (gbk["地区"].value_counts() == 2).all()
          and close(gbk["销售额"].sum(), 2730, 1e-6), gbk["销售额"].sum())
    gbk_agg = mx.aggregate("gbk", "地区", cols="销售额", agg="mean")
    check("Q31 按地区聚合 6 组、preview 前 5 组、上海均值 202.5",
          gbk_agg["shape"][0] == 6 and len(gbk_agg["preview"]) == 5
          and close(gbk_agg["preview"][0]["销售额"], 202.5, 0.01), gbk_agg["preview"][:1])
    gbk_loaded = mx.load_data(os.path.join(HERE, "gbk_sales.csv"), name="gbk_meta")
    check("Q31 GBK 月份列被识别为日期型时间列", gbk_loaded.get("date_column") == "月份",
          gbk_loaded.get("date_column"))
    mx.DATA_STORE.pop("gbk_meta", None)

    semi = mx.DATA_STORE["semi"]
    check("Q32 分号分隔 12×3、三列",
          semi.shape == (12, 3) and list(semi.columns) == ["date", "col_a", "col_b"], semi.shape)
    check("Q32 col_b 均值=77.5、col_a 均值=15.5",
          close(semi["col_b"].mean(), 77.5, 0.01) and close(semi["col_a"].mean(), 15.5, 0.01),
          (semi["col_b"].mean(), semi["col_a"].mean()))

    qi = mx.data_info("q")
    check("Q33 季度表 64×3、无重复/常数列/高缺失",
          qi["shape"] == [64, 3] and qi["quality"]["duplicate_rows"] == 0
          and qi["quality"]["constant_columns"] == []
          and qi["quality"]["high_missing_columns"] == [], qi["quality"])
    q_dt = mx.DATA_STORE["q"]["quarter"]
    check("Q33 quarter 为日期型且升序、首尾日期正确",
          str(q_dt.dtype).startswith("datetime64") and bool(q_dt.is_monotonic_increasing)
          and q_dt.iloc[0] == pd.Timestamp("2010-01-01")
          and q_dt.iloc[-1] == pd.Timestamp("2025-10-01"),
          (str(q_dt.dtype), str(q_dt.iloc[0]), str(q_dt.iloc[-1])))
    ql = mx.load_data(os.path.join(HERE, "sales_quarterly.csv"), name="q_tmp")
    check("Q33 重新 load_data 时 date_column 识别为 quarter", ql.get("date_column") == "quarter",
          ql.get("date_column"))
    mx.DATA_STORE.pop("q_tmp", None)
    q_cols = {c["name"]: c["dtype"] for c in qi["columns"]}
    check("Q33 revenue/units 为浮点列", q_cols.get("revenue", "").startswith("float")
          and q_cols.get("units", "").startswith("float"), q_cols)
    check("Q33 季度表无质量告警", qi["quality"]["warnings"] == [], qi["quality"]["warnings"])

    mi = mx.data_info("mess")
    qual = mi.get("quality") or {}
    cols_missing = {c["name"]: c["missing"] for c in mi["columns"]}
    check("Q34 重复行 6 / 常数列 tax_rate / 缺失在 revenue",
          qual["duplicate_rows"] == 6 and "tax_rate" in qual["constant_columns"]
          and cols_missing.get("revenue") == 2, (qual, cols_missing))
    check("Q34 时间列 date 已自动升序", bool(mx.DATA_STORE["mess"]["date"].is_monotonic_increasing),
          list(mx.DATA_STORE["mess"]["date"].head(2)))

    cm = mx.aggregate("cr", "default", cols="leverage,profit", agg="mean")
    gm = {int(r["default"]): r for r in cm["preview"]}
    check("Q35 违约组 leverage≈0.5115、profit≈-0.3130",
          close(gm[1]["leverage"], 0.5115, 0.01) and close(gm[1]["profit"], -0.3130, 0.01), gm)
    check("Q35 非违约组 leverage≈-0.3082、profit≈0.2280",
          close(gm[0]["leverage"], -0.3082, 0.01) and close(gm[0]["profit"], 0.2280, 0.01), gm)
    cnt = mx.aggregate("cr", "default", cols="leverage", agg="count")
    gc = {int(r["default"]): r["leverage"] for r in cnt["preview"]}
    check("Q35 家数 685 / 515", gc == {0: 685, 1: 515}, gc)
    check("Q35 违约组杠杆更高、盈利更低",
          gm[1]["leverage"] > gm[0]["leverage"] and gm[1]["profit"] < gm[0]["profit"], gm)

    print("\n== QA2 · L2 收益率与数据变换 ==")
    ps = mx.to_returns("px", col="stock_a", method="simple")
    pl = mx.to_returns("px", col="stock_a", method="log")
    check("Q36 首个简单收益≈-0.004920、对数≈-0.004932",
          close(ps["first_ret"], -0.004920, 1e-5) and close(pl["first_ret"], -0.004932, 1e-5),
          (ps["first_ret"], pl["first_ret"]))
    check("Q36 对数首个值更小（更负）", pl["first_ret"] < ps["first_ret"],
          (pl["first_ret"], ps["first_ret"]))
    cs_ = mx.to_returns("px", col="stock_c", method="simple")
    check("Q37 stock_c n=799、均值≈0.000379",
          cs_["n"] == 799 and close(cs_["mean"], 0.000379, 1e-4), cs_)
    check("Q37 stock_c 最小≈-0.027354、最大≈0.031926",
          close(cs_["min"], -0.027354, 1e-4) and close(cs_["max"], 0.031926, 1e-4), cs_)
    check("Q37 stock_c 均值高于 stock_a", cs_["mean"] > ps["mean"], (cs_["mean"], ps["mean"]))
    bs = mx.to_returns("px", col="stock_b", method="simple")
    bl = mx.to_returns("px", col="stock_b", method="log")
    check("Q38 stock_b 简单均值≈0.000251、对数≈0.000211",
          close(bs["mean"], 0.000251, 1e-4) and close(bl["mean"], 0.000211, 1e-4),
          (bs["mean"], bl["mean"]))
    check("Q38 对数均值更小、两者同为 799 个观测",
          bl["mean"] < bs["mean"] and bs["n"] == 799 and bl["n"] == 799, (bs["n"], bl["n"]))
    al = mx.to_returns("px", "log", col="stock_a", name="stock_a_log")
    check("Q39 落表名 stock_a_log / 列 stock_a_ret",
          al.get("table") == "stock_a_log" and al["col"] == "stock_a_ret",
          (al.get("table"), al.get("col")))
    ad_log = mx.adf_test("stock_a_log", "stock_a_ret")
    check("Q39 新表可做 ADF 且显著（p≤0.05）", ad_log["pvalue"] <= 0.05, ad_log["pvalue"])
    td1 = mx.transform_data("px", cols="stock_a", method="diff")
    td2 = mx.transform_data("px", cols="stock_a", method="log_diff")
    td3 = mx.transform_data("px", cols="stock_a", method="log")
    td4 = mx.transform_data("px", cols="stock_a", method="pct")
    check("Q40 diff 799 行、首值≈-0.4946",
          td1["shape"][0] == 799 and close(td1["preview"][0]["stock_a"], -0.4946, 0.001),
          td1["preview"][:1])
    check("Q40 log_diff 799 行、首值≈-0.004932",
          td2["shape"][0] == 799 and close(td2["preview"][0]["stock_a"], -0.004932, 1e-5),
          td2["preview"][:1])
    check("Q40 log 800 行、首值≈4.6105",
          td3["shape"][0] == 800 and close(td3["preview"][0]["stock_a"], 4.6105, 0.001),
          td3["preview"][:1])
    check("Q40 pct 799 行、首值≈-0.00492",
          td4["shape"][0] == 799 and close(td4["preview"][0]["stock_a"], -0.00492, 1e-5),
          td4["preview"][:1])
    tl = mx.transform_data("px", cols="stock_a", method="lag", periods=5)
    check("Q41 lag(5) 795 行、首值 100.5333",
          tl["shape"][0] == 795 and close(tl["preview"][0]["stock_a"], 100.5333, 1e-4),
          tl["preview"][:1])
    tq = mx.transform_data("q", cols="revenue", method="pct")
    pv = [r["revenue"] for r in tq["preview"]]
    check("Q42 pct 63 行、前 3 值≈0.0855/-0.0694/-0.0635",
          tq["shape"][0] == 63 and close_seq(pv[:3], [0.0855, -0.0694, -0.0635], 5e-4), pv)

    print("\n== QA2 · L3 平稳性 ==")
    a_ar1 = mx.adf_test("ss", "ar1")
    b_ar1 = mx.unitroot_battery("ss", "ar1")
    check("Q43 AR(1) ADF 统计量≈-5.114、p≤0.05",
          a_ar1["pvalue"] <= 0.05 and close(a_ar1["stat"], -5.114, 0.05), a_ar1)
    check("Q43 AR(1) 三检验一致判平稳",
          "三检验一致" in b_ar1["summary"] and b_ar1["is_stationary"] is True, b_ar1["summary"])
    check("Q43 AR(1) KPSS p>0.05、PP p≤0.05",
          b_ar1["kpss"]["pvalue"] > 0.05 and b_ar1["pp"]["pvalue"] <= 0.05, b_ar1)
    check("Q43 AR(1) KPSS stat≈0.1856、PP stat≈-7.4219",
          close(mx.kpss_test("ss", "ar1")["stat"], 0.1856, 0.002)
          and close(mx.pp_test("ss", "ar1")["stat"], -7.4219, 0.02),
          (mx.kpss_test("ss", "ar1")["stat"], mx.pp_test("ss", "ar1")["stat"]))
    a_ar2 = mx.adf_test("ss", "ar2")
    b_ar2 = mx.unitroot_battery("ss", "ar2")
    check("Q44 AR(2) ADF 统计量≈-6.4199、p≤0.05",
          close(a_ar2["stat"], -6.4199, 0.05) and a_ar2["pvalue"] <= 0.05, a_ar2)
    check("Q44 AR(2) 判平稳", b_ar2["is_stationary"] is True, b_ar2["summary"])
    roots = np.roots([-0.3, -0.5, 1.0])
    check("Q44 自回归多项式 1-0.5z-0.3z² 的零点均在单位圆外（|root|>1）",
          all(abs(r) > 1 for r in roots), np.round(roots, 6))
    a_tr = mx.adf_test("ss", "trend_series")
    k_tr = mx.kpss_test("ss", "trend_series")
    check("Q45 trend 默认 ADF 不显著（p≈0.8909）",
          a_tr["pvalue"] > 0.05 and close(a_tr["pvalue"], 0.8909, 0.02), a_tr)
    check("Q45 trend 默认 KPSS 拒绝平稳（p≤0.05）",
          k_tr["pvalue"] <= 0.05 and close(k_tr["pvalue"], 0.01, 0.01), k_tr["pvalue"])
    a_tr_ct = mx.adf_test("ss", "trend_series", regression="ct")
    k_tr_ct = mx.kpss_test("ss", "trend_series", regression="ct")
    check("Q45 ADF(ct) 判平稳（统计量≈-20.1041）",
          a_tr_ct["pvalue"] <= 0.05 and close(a_tr_ct["stat"], -20.1041, 0.1), a_tr_ct)
    check("Q45 KPSS(ct) p=0.0762>0.05 不拒绝平稳",
          k_tr_ct["pvalue"] > 0.05 and close(k_tr_ct["pvalue"], 0.0762, 0.01), k_tr_ct["pvalue"])
    tdiff = mx.transform_data("ss", cols="trend_series", method="diff")
    a_td = mx.adf_test(tdiff["name"], "trend_series")
    check("Q46 trend 差分后 ADF 显著（统计量≈-11.1421）",
          a_td["pvalue"] <= 0.05 and close(a_td["stat"], -11.1421, 0.1), a_td)
    tdiff_ar1 = mx.transform_data("ss", cols="ar1", method="diff")
    a_da = mx.adf_test(tdiff_ar1["name"], "ar1")
    check("Q47 ar1 差分后 ADF 显著（统计量≈-7.7196）",
          a_da["pvalue"] <= 0.05 and close(a_da["stat"], -7.7196, 0.1), a_da)
    b_wn = mx.unitroot_battery("ss", "white_noise")
    check("Q48 白噪声 ADF≈-20.868、PP≈-19.1886",
          close(b_wn["adf"]["stat"], -20.868, 0.1) and close(b_wn["pp"]["stat"], -19.1886, 0.1),
          b_wn)
    check("Q48 白噪声三检验一致判平稳",
          "三检验一致" in b_wn["summary"] and b_wn["is_stationary"] is True, b_wn["summary"])
    k_wn = mx.kpss_test("ss", "white_noise")
    check("Q48 白噪声 KPSS p=0.10 > 0.05", k_wn["pvalue"] > 0.05, k_wn["pvalue"])

    print("\n== QA2 · L4 自相关 / 白噪声 / ARIMA ==")
    ap1 = mx.acf_pacf("ss", "ar1", lags=12)
    check("Q49 AR(1) ACF：1, 0.7964, 0.6000, 0.4240",
          close_seq(ap1["acf"][:4], [1.0, 0.7964, 0.6000, 0.4240], 5e-4), ap1["acf"][:4])
    check("Q49 AR(1) PACF：0.7964, -0.0935, -0.0664（带≈0.098）",
          close_seq(ap1["pacf"][1:4], [0.7964, -0.0935, -0.0664], 5e-4)
          and close(ap1["band_95"], 0.098, 2e-3), ap1["pacf"][:4])
    ap2 = mx.acf_pacf("ss", "ar2", lags=12)
    check("Q50 AR(2) PACF：0.6899, 0.2065, 0.0488",
          close_seq(ap2["pacf"][1:4], [0.6899, 0.2065, 0.0488], 5e-4), ap2["pacf"][:4])
    check("Q50 AR(2) ACF：0.6899, 0.5842, 0.4867",
          close_seq(ap2["acf"][1:4], [0.6899, 0.5842, 0.4867], 5e-4), ap2["acf"][:4])
    check("Q50 AR(2) 第 2 阶 PACF 超带、第 3 阶在带内",
          abs(ap2["pacf"][2]) > ap2["band_95"] and abs(ap2["pacf"][3]) < ap2["band_95"],
          ap2["pacf"][:4])
    apw = mx.acf_pacf("ss", "white_noise", lags=12)
    acf_abs = [abs(v) for v in apw["acf"][1:]]
    check("Q51 白噪声 band≈0.098，1–12 阶 ACF 全部在带内",
          max(acf_abs) < apw["band_95"] and close(apw["band_95"], 0.098, 2e-3), max(acf_abs))
    check("Q51 绝对值最大的是滞后 4（-0.0758）",
          int(np.argmax(acf_abs)) + 1 == 4 and close(apw["acf"][4], -0.0758, 5e-4),
          (int(np.argmax(acf_abs)) + 1, apw["acf"][4]))
    lb1 = mx.ljung_box("ss", "ar1", lags=10)
    lbw = mx.ljung_box("ss", "white_noise", lags=10)
    check("Q52 ar1 LB10 Q≈542.6405、p≤0.05",
          close(lb1["stat"], 542.6405, 0.2) and lb1["pvalue"] <= 0.05, lb1)
    check("Q52 white_noise LB10 Q≈6.3237、p≈0.7874",
          close(lbw["stat"], 6.3237, 0.05) and close(lbw["pvalue"], 0.7874, 0.01), lbw)
    ar = mx.arima_fit("ss", col="ar1", order=[1, 0, 0], forecast_steps=5)
    check("Q53 ARIMA(1,0,0) ar.L1≈0.7946、const≈-0.2699",
          close(ar["params"]["ar.L1"], 0.7946, 0.01) and close(ar["params"]["const"], -0.2699, 0.02),
          ar["params"])
    check("Q53 AIC≈1130.86、残差 LB10 p≈0.1157>0.05",
          close(ar["aic"], 1130.86, 1.0) and ar["resid_lb10_pvalue"] > 0.05
          and close(ar["resid_lb10_pvalue"], 0.1157, 0.02), (ar["aic"], ar["resid_lb10_pvalue"]))
    ar00 = mx.arima_fit("ss", col="ar1", order=[0, 0, 0])
    check("Q53 ARIMA(0,0,0) AIC≈1530.32（明显更差）", close(ar00["aic"], 1530.32, 2.0), ar00["aic"])
    fc = ar["forecast"]["mean"]
    check("Q54 5 步点预测均值正确",
          close_seq(fc, [0.016898, -0.041995, -0.088792, -0.125978, -0.155526], 0.02), fc)
    long_run = ar["params"]["const"] / (1 - ar["params"]["ar.L1"])
    check("Q54 长期均值 c/(1-φ)≈-1.31", close(long_run, -1.31, 0.05), long_run)
    bad1 = mx.arima_fit("ss", col="ar1", order=[-1, 0, 0])
    bad2 = mx.arima_fit("ss", col="ar1", order=[-2, 0, 0])
    bad3 = mx.arima_fit("ss", col="ar1", order=[1, 0])
    check("Q55 [-1,0,0] 返回 error：order 的 p/d/q 必须为非负整数",
          isinstance(bad1, dict) and "非负整数" in str(bad1.get("error", "")), bad1)
    check("Q55 [-2,0,0] 返回 error：order 的 p/d/q 必须为非负整数",
          isinstance(bad2, dict) and "非负整数" in str(bad2.get("error", "")), bad2)
    check("Q55 [1,0] 返回 error：order 需为 [p,d,q] 三元组",
          isinstance(bad3, dict) and "三元组" in str(bad3.get("error", "")), bad3)

    print("\n== QA2 · L5 协整 / Granger / VAR ==")
    ec = mx.coint_eg("px", "px", y_col="stock_c", x_col="stock_a")
    check("Q56 EG c~a 统计量≈-1.3898、p≈0.8010 无协整",
          close(ec["stat"], -1.3898, 0.05) and close(ec["pvalue"], 0.8010, 0.02), ec)
    check("Q56 c~a 判无协整", "无协整" in ec["conclusion"], ec.get("conclusion"))
    cb = mx.coint_eg("px", "px", y_col="stock_c", x_col="stock_b")
    bc = mx.coint_eg("px", "px", y_col="stock_b", x_col="stock_c")
    check("Q57 EG c~b：stat≈-1.3876、p≈0.8017",
          close(cb["stat"], -1.3876, 0.05) and close(cb["pvalue"], 0.8017, 0.02), cb)
    check("Q57 EG b~c：stat≈-2.1139、p≈0.4691",
          close(bc["stat"], -2.1139, 0.05) and close(bc["pvalue"], 0.4691, 0.02), bc)
    check("Q57 两个方向都判无协整（p>0.05）", cb["pvalue"] > 0.05 and bc["pvalue"] > 0.05,
          (cb["pvalue"], bc["pvalue"]))
    check("Q57 EG 方向性：两个方向的统计量/ p 值不同",
          abs(cb["stat"] - bc["stat"]) > 0.2, (cb["stat"], bc["stat"]))

    # 只保留需要的两列，并用独立的表名，避免覆盖 px 原表
    mx.load_data(os.path.join(HERE, "prices_pair.csv"), name="px_ab")
    jab = mx.johansen(pd.DataFrame({"stock_a": mx.DATA_STORE["px_ab"]["stock_a"],
                                    "stock_b": mx.DATA_STORE["px_ab"]["stock_b"]}))
    check("Q58 Johansen a–b：r=1、迹≈180.1965",
          jab["r_trace_95"] == 1 and close(jab["trace_stat"][0], 180.1965, 0.5), jab["trace_stat"])
    check("Q58 a–b 迹统计量相等的 95% 临界值 [15.4943, 3.8415]",
          close_seq(jab["trace_crit_95"], [15.4943, 3.8415], 0.01), jab["trace_crit_95"])
    check("Q58 a–b 最大特征值检验秩也为 1",
          jab["r_maxeig_95"] == 1 and close(jab["maxeig_stat"][0], 177.7272, 0.5),
          (jab["r_maxeig_95"], jab["maxeig_stat"][0]))
    check("Q58 a–b 无数值列被排除", jab["excluded_columns"] == [], jab["excluded_columns"])
    jac = mx.johansen(pd.DataFrame({"stock_a": mx.DATA_STORE["px"]["stock_a"],
                                    "stock_c": mx.DATA_STORE["px"]["stock_c"]}))
    check("Q59 Johansen a–c：r=0、迹≈10.0107",
          jac["r_trace_95"] == 0 and close(jac["trace_stat"][0], 10.0107, 0.2), jac["trace_stat"])
    check("Q59 a–c 迹统计量=[10.0107, 2.5103]，95% 临界值=[15.4943, 3.8415]",
          close_seq(jac["trace_stat"], [10.0107, 2.5103], 0.2)
          and close_seq(jac["trace_crit_95"], [15.4943, 3.8415], 0.01),
          (jac["trace_stat"], jac["trace_crit_95"]))
    check("Q59 a–c 最大特征值检验秩也为 0", jac["r_maxeig_95"] == 0, jac["r_maxeig_95"])
    check("Q59 第一个统计量 10.01<15.49 → 不能拒绝 r=0",
          jac["trace_stat"][0] < jac["trace_crit_95"][0], jac["trace_stat"][0])

    gns = mx.granger("cs2", "cs2", y_col="spread", x_col="noise_series", maxlag=4)
    gsn = mx.granger("cs2", "cs2", y_col="noise_series", x_col="spread", maxlag=4)
    check("Q60 noise→spread 各阶 p>0.05",
          all(v is not None and v > 0.05 for v in gns["f_pvalues"].values()), gns["f_pvalues"])
    check("Q60 spread→noise 各阶 p>0.05",
          all(v is not None and v > 0.05 for v in gsn["f_pvalues"].values()), gsn["f_pvalues"])
    check("Q60 noise→spread 各阶 p≈0.3558/0.1630/0.2673/0.3663",
          close_seq([gns["f_pvalues"][i] for i in (1, 2, 3, 4)],
                    [0.3558, 0.1630, 0.2673, 0.3663], 0.02), gns["f_pvalues"])
    check("Q60 spread→noise 各阶 p≈0.5076/0.2918/0.3317/0.4939",
          close_seq([gsn["f_pvalues"][i] for i in (1, 2, 3, 4)],
                    [0.5076, 0.2918, 0.3317, 0.4939], 0.02), gsn["f_pvalues"])

    g2 = mx.granger("cs2", "cs2", y_col="spread", x_col="policy_rate", maxlag=2)
    check("Q61 maxlag=2 时 1、2 阶均显著、n_effective=598",
          all(v is not None and v <= 0.05 for v in g2["f_pvalues"].values())
          and g2["n_effective"] == 598, g2)
    check("Q61 n=600、检验阶数 [1, 2]", g2["n"] == 600 and g2["lags_tested"] == [1, 2], g2)
    wn2 = pd.DataFrame({"white_noise": mx.DATA_STORE["ss"]["white_noise"],
                        "white_noise2": mx.DATA_STORE["ss"]["white_noise2"]})
    vw = mx.var_fit(wn2, maxlags=5, horizon=5)
    check("Q62 白噪声 VAR：AIC 选 0、R² 为空、irf_cumulative 只有 note",
          vw["selected_lag_aic"] == 0 and vw["r2_per_equation"] == {}
          and set(vw["irf_cumulative"]) == {"note"}, vw)
    check("Q62 note 说明最佳滞后为 0、不提供动态脉冲响应",
          "最佳滞后阶为 0" in vw["irf_cumulative"].get("note", "")
          and "不提供动态脉冲响应" in vw["irf_cumulative"].get("note", ""),
          vw["irf_cumulative"])
    v3 = mx.var_fit("cs2", maxlags=4, horizon=6)
    check("Q63 三变量 VAR：n_vars=3、排除 date、AIC 选 2、nobs=598",
          v3["n_vars"] == 3 and v3["excluded_columns"] == ["date"]
          and v3["selected_lag_aic"] == 2 and v3["nobs"] == 598,
          {k: v3.get(k) for k in ("n_vars", "excluded_columns", "selected_lag_aic", "nobs")})
    check("Q63 R²：spread≈0.842、policy_rate≈0.197、noise≈0.078",
          close(v3["r2_per_equation"]["spread"], 0.842, 0.01)
          and close(v3["r2_per_equation"]["policy_rate"], 0.197, 0.01)
          and close(v3["r2_per_equation"]["noise_series"], 0.078, 0.01),
          v3["r2_per_equation"])
    cp2 = pd.DataFrame({"spread": mx.DATA_STORE["cs2"]["spread"],
                        "policy_rate": mx.DATA_STORE["cs2"]["policy_rate"]})
    dc = mx.transform_data(cp2, method="diff")
    vd = mx.var_fit(dc["name"], maxlags=4, horizon=6)
    check("Q64 先差分再 VAR：n_vars=2、nobs=595、AIC 选 4",
          vd["n_vars"] == 2 and vd["nobs"] == 595 and vd["selected_lag_aic"] == 4,
          {k: vd.get(k) for k in ("n_vars", "nobs", "selected_lag_aic")})
    check("Q64 R²：spread≈0.573、policy_rate≈0.203",
          close(vd["r2_per_equation"]["spread"], 0.573, 0.01)
          and close(vd["r2_per_equation"]["policy_rate"], 0.2026, 0.01), vd["r2_per_equation"])
    check("Q64 AIC by lag≈-1.01/-1.45/-1.60/-1.69",
          close_seq([vd["aic_by_lag"][str(k)] for k in (1, 2, 3, 4)],
                    [-1.01, -1.45, -1.60, -1.69], 0.03), vd["aic_by_lag"])

    print("\n== QA2 · L6 回归 / 结构突变 / 离散选择 ==")
    o = mx.ols_fit("cs", "cs", y_col="profitability", x_cols="size,leverage,growth")
    check("Q65 OLS 诊断含“存在异方差”与“残差非正态”",
          "存在异方差" in o["diagnostics"] and "残差非正态" in o["diagnostics"], o["diagnostics"])
    check("Q65 White≈0.0052、BP≈0.7578、DW≈2.1961",
          close(o["white_p"], 0.0052, 0.002) and close(o["bp_p"], 0.7578, 0.01)
          and close(o["dw"], 2.1961, 0.01), (o["white_p"], o["bp_p"], o["dw"]))
    oh = mx.ols_hac_fit("cs", "cs", y_col="profitability", x_cols="size,leverage,growth")
    check("Q65 nw_maxlags=5、HAC p 全显著",
          oh["nw_maxlags"] == 5
          and all(v is not None and v <= 0.05 for v in oh["pvalues_hac"].values()),
          oh.get("pvalues_hac"))
    check("Q65 HAC 系数与 OLS 一致",
          all(close(oh["params"][k], o["params"][k], 1e-3)
              for k in ("size", "leverage", "growth", "const")), oh["params"])
    check("Q65 HAC R² 仍为 0.8615", close(oh["r2"], 0.8615, 0.005), oh.get("r2"))

    o_g = mx.ols_fit("cs", "cs", y_col="profitability", x_cols="growth")
    check("Q66 一元 growth：R²≈0.5893、White≈0.0578、JB≈0.9639",
          close(o_g["r2"], 0.5893, 0.005) and close(o_g["white_p"], 0.0578, 0.005)
          and close(o_g["jb_p"], 0.9639, 0.02), (o_g["r2"], o_g["white_p"], o_g["jb_p"]))
    check("Q66 一元 growth 系数≈2.0375、const≈2.0081",
          close(o_g["params"]["growth"], 2.0375, 0.01)
          and close(o_g["params"]["const"], 2.0081, 0.01), o_g["params"])
    check("Q66 一元 R² 低于三元 0.8615", o_g["r2"] < o["r2"], (o_g["r2"], o["r2"]))
    for b, f in ((60, 35.612), (120, 98.3944), (150, 27.4852)):
        c = mx.chow_test("rc", "rc", y_col="output", x_cols="input_factor", break_at=b)
        check(f"Q67 Chow@{b} F≈{f}、p≤0.05",
              close(c["f_stat"], f, 0.5) and c["pvalue"] <= 0.05, c.get("f_stat"))
    cu = mx.cusum_test("rc", "rc", y_col="output", x_cols="input_factor")
    check("Q68 CUSUM stat≈1.0493、p≈0.2208>0.05 参数稳定",
          close(cu["stat"], 1.0493, 0.01) and close(cu["pvalue"], 0.2208, 0.01)
          and cu["pvalue"] > 0.05, cu)
    check("Q68 CUSUM 判参数稳定", "参数稳定" in cu["conclusion"], cu.get("conclusion"))
    b1 = mx.chow_test("rc", "rc", y_col="output", x_cols="input_factor", break_at=2)
    b2 = mx.chow_test("rc", "rc", y_col="output", x_cols="input_factor")
    check("Q69 break_at=2 报范围错误 [3, 197]",
          "error" in b1 and "[3, 197]" in b1["error"] and "n=200, k=2" in b1["error"], b1)
    check("Q69 未给 break_at 报提示且含 break_at", "error" in b2 and "break_at" in b2["error"], b2)

    pb = mx.probit_logit_fit("cr", "cr", y_col="default",
                             x_cols="leverage,profit,noise_factor", model="probit")
    check("Q70 Probit leverage≈0.6904、profit≈-0.4879",
          close(pb["params"]["leverage"], 0.6904, 0.01)
          and close(pb["params"]["profit"], -0.4879, 0.01), pb["params"])
    check("Q70 Probit noise_factor≈0.0168、p≈0.6742 不显著",
          close(pb["params"]["noise_factor"], 0.0168, 0.01)
          and pb["pvalues"]["noise_factor"] > 0.05, pb["pvalues"]["noise_factor"])
    check("Q70 pseudo R²≈0.2143、LR p≈0",
          close(pb["pseudo_r2"], 0.2143, 0.005) and pb["lr_pvalue"] <= 0.05, pb["pseudo_r2"])
    check("Q70 平均边际效应 leverage≈0.2094、profit≈-0.1480",
          close(pb["avg_marginal_effects"]["leverage"], 0.2094, 0.005)
          and close(pb["avg_marginal_effects"]["profit"], -0.1480, 0.005),
          pb["avg_marginal_effects"])
    lg = mx.probit_logit_fit("cr", "cr", y_col="default",
                             x_cols="leverage,profit,noise_factor", model="logit")
    check("Q70 Logit 系数≈1.155/-0.813（约 Probit 的 1.67 倍）",
          close(lg["params"]["leverage"], 1.155, 0.01)
          and close(lg["params"]["profit"], -0.813, 0.01), lg["params"])
    check("Q70 Logit 边际效应≈0.208/-0.147（与 Probit≈0.209/-0.148 接近）",
          close(lg["avg_marginal_effects"]["leverage"], 0.208, 0.005)
          and close(lg["avg_marginal_effects"]["profit"], -0.147, 0.005),
          lg["avg_marginal_effects"])
    lgn = mx.probit_logit_fit("cr", "cr", y_col="default", x_cols="leverage,profit", model="logit")
    check("Q71 去噪声后准确率≈0.7167，加噪声后 0.7142",
          close(lgn["accuracy"], 0.7167, 0.001) and close(lg["accuracy"], 0.7142, 0.001),
          (lgn["accuracy"], lg["accuracy"]))
    check("Q71 去噪声后 leverage≈1.1548、profit≈-0.8139，基准 0.5708",
          close(lgn["params"]["leverage"], 1.1548, 0.005)
          and close(lgn["params"]["profit"], -0.8139, 0.005)
          and close(lgn["baseline_accuracy"], 0.5708, 0.002), lgn.get("params"))
    check("Q71 加噪声模型的 noise_factor 不显著",
          lg["pvalues"]["noise_factor"] > 0.05, lg["pvalues"]["noise_factor"])
    bady = mx.probit_logit_fit("cr", "cr", y_col="leverage", x_cols="profit")
    check("Q72 因变量非 0/1 报错", "error" in bady and "0/1" in bady["error"], bady)
    badid = mx.probit_logit_fit("cr", "cr", y_col="default",
                                x_cols="leverage,profit,firm_id", model="logit")
    check("Q72 显式把 firm_id 放进 x_cols → 有效观测 0<20 报错",
          "error" in badid and "样本太少" in badid["error"], badid)
    logit_auto = mx.probit_logit_fit("cr", "cr", y_col="default", model="logit")
    check("Q72 不指定 x_cols 自动取全部列，firm_id 转 NaN → 样本太少报错",
          isinstance(logit_auto, dict) and "error" in logit_auto
          and "样本太少" in logit_auto["error"], logit_auto)
    lg3 = mx.probit_logit_fit("cr", "cr", y_col="default", x_cols="leverage,profit,noise_factor", model="logit")
    check("Q72 三列数值自变量可正常拟合（noise_factor≈0.0226）",
          close(lg3["params"]["noise_factor"], 0.0226, 0.01), lg3.get("params"))

    print("\n== QA2 · L7 波动率预测 / 风险度量 ==")
    ab = mx.arch_effect_test("ret", col="benchmark")
    check("Q73 benchmark ARCH：LM≈2.2888、p≈0.8079、nobs=2000",
          close(ab["lm_stat"], 2.2888, 0.05) and close(ab["pvalue"], 0.8079, 0.01)
          and ab["pvalue"] > 0.05 and ab["nobs"] == 2000, ab)
    ae = mx.arch_effect_test("ret", col="return")
    check("Q73 return ARCH：LM≈196.6376、p≈0、nobs=2000",
          close(ae["lm_stat"], 196.6376, 0.5) and ae["pvalue"] <= 0.05 and ae["nobs"] == 2000, ae)
    gap_p = mx.garch_forecast("ret", col="return", horizon=5)
    gap_v = gap_p["forecast"]["forecast_var"]
    gap_s = gap_p["forecast"]["forecast_vol"]
    check("Q74 5 天预测方差路径正确",
          close_seq(gap_v, [4.318e-05, 4.349e-05, 4.378e-05, 4.406e-05, 4.434e-05], 2e-7), gap_v)
    check("Q74 5 天预测波动率路径正确",
          close_seq(gap_s, [0.0065715, 0.0065945, 0.0066167, 0.0066381, 0.0066587], 2e-5), gap_s)
    gap_a = mx.garch_forecast("ret", col="return", horizon=5, annualize=252)["forecast"]
    check("Q74 年化波动率≈0.104319→0.105703",
          close(gap_a["annualized_vol"][0], 0.104319, 1e-4)
          and close(gap_a["annualized_vol"][-1], 0.105703, 1e-4), gap_a["annualized_vol"])
    check("Q74 方差路径单调上升", all(b > a for a, b in zip(gap_v, gap_v[1:])), gap_v)
    gg = mx.garch_fit("ret", col="return")
    check("Q75 GARCH(1,1)：converged、loglik≈7151.23、AIC≈-14294.46、BIC≈-14272.06",
          gg["converged"] and close(gg["loglik"], 7151.2323, 0.1)
          and close(gg["aic"], -14294.46, 0.1) and close(gg["bic"], -14272.06, 0.1),
          {k: gg.get(k) for k in ("converged", "loglik", "aic", "bic")})
    check("Q75 persistence≈0.966433、unconditional_var≈5.2e-05、LB12 p≈0.8465",
          close(gg["persistence"], 0.966433, 1e-4)
          and close(gg["unconditional_var"], 5.2e-05, 1e-6)
          and close(gg["lb12_pvalue_on_sq_resid"], 0.8465, 0.01),
          {k: gg.get(k) for k in ("persistence", "unconditional_var", "lb12_pvalue_on_sq_resid")})
    rmb = mx.risk_metrics("ret", col="benchmark")
    check("Q76 benchmark 年化≈0.035866/0.124999、Sharpe≈0.2869、Sortino≈0.4123",
          close(rmb["sharpe"], 0.2869, 0.005) and close(rmb["sortino"], 0.4123, 0.005)
          and close(rmb["annual_return"], 0.035866, 0.001)
          and close(rmb["annual_vol"], 0.124999, 0.001), rmb)
    check("Q76 此处 Sortino > Sharpe", rmb["sortino"] > rmb["sharpe"], rmb)
    r1 = mx.risk_metrics("ret", col="benchmark", freq=1)
    check("Q77 freq=1：annual_return≈0.000142、annual_vol≈0.007874、Sharpe≈0.0181",
          close(r1["annual_return"], 0.000142, 1e-5) and close(r1["annual_vol"], 0.007874, 1e-4)
          and close(r1["sharpe"], 0.0181, 0.001), r1)
    check("Q77 rf≠0 时 Sharpe 随 freq 变化：freq=1 为 0.0181、freq=252 为 0.2869",
          not close(r1["sharpe"], rmb["sharpe"], 1e-3)
          and close(r1["sharpe"], 0.0181, 1e-3) and close(rmb["sharpe"], 0.2869, 2e-3),
          (r1["sharpe"], rmb["sharpe"]))
    check("Q77 freq=1 的 annual_* 是单期量（≈每期均值/标准差）",
          close(r1["annual_return"], 0.000142, 1e-5) and close(r1["annual_vol"], 0.007874, 1e-4), r1)
    rrf = mx.risk_metrics("ret", col="benchmark", freq=1, rf=0.02)
    check("Q78 rf=0.02：Sharpe≈-2.5219、Sortino≈-0.9297",
          close(rrf["sharpe"], -2.5219, 0.02) and close(rrf["sortino"], -0.9297, 0.02), rrf)
    check("Q78 rf=0.02 时年化收益/波动仍与 rf=0 相同",
          close(rrf["annual_return"], r1["annual_return"], 1e-6)
          and close(rrf["annual_vol"], r1["annual_vol"], 1e-6), rrf)
    rm = mx.risk_metrics("ret", col="return")
    r99 = mx.risk_metrics("ret", col="return", var_level=0.99)
    check("Q79 99%：VaR≈0.017609、CVaR≈0.022431",
          close(r99["var"], 0.017609, 1e-4) and close(r99["cvar"], 0.022431, 1e-4), r99)
    check("Q79 99% 的 VaR/CVaR 都大于 95%",
          r99["var"] > rm["var"] and r99["cvar"] > rm["cvar"], (r99, rm))
    rvol = mx.risk_metrics("ret", col="realized_vol")
    check("Q80 realized_vol 当收益：VaR≈-0.004934、CVaR≈-0.004796、MDD=0",
          close(rvol["var"], -0.004934, 1e-4) and close(rvol["cvar"], -0.004796, 1e-4)
          and rvol["var"] < 0 and rvol["max_drawdown"] == 0.0, rvol)
    check("Q80 var_interpretation 提示最差情形仍盈利 0.4934%",
          "盈利 0.4934%" in (rvol.get("var_interpretation") or "")
          and "没有损失" in (rvol.get("var_interpretation") or ""), rvol.get("var_interpretation"))
    rlog = mx.risk_metrics("stock_a_log", col="stock_a_ret", ret_type="log")
    rsim = mx.risk_metrics("stock_a_log", col="stock_a_ret")
    check("Q81 ret_type=log：Sharpe≈0.4751、MDD≈-0.2133、年化≈0.075082",
          close(rlog["sharpe"], 0.4751, 0.005) and close(rlog["max_drawdown"], -0.2133, 0.002)
          and close(rlog["annual_return"], 0.075082, 0.001), rlog)
    check("Q81 默认 simple：Sharpe≈0.3960、MDD≈-0.2186、年化≈0.062596",
          close(rsim["sharpe"], 0.3960, 0.005) and close(rsim["max_drawdown"], -0.2186, 0.002)
          and close(rsim["annual_return"], 0.062596, 0.001), rsim)
    check("Q81 两种口径结果确实不同", rlog["sharpe"] != rsim["sharpe"]
          and rlog["max_drawdown"] != rsim["max_drawdown"], (rlog, rsim))
    mdd = mx.max_drawdown("dd", "nav")
    check("Q82 确定性路径：MDD=-0.20、峰/谷 position 4/5、recovery 0.25",
          close(mdd["max_drawdown"], -0.2, 1e-6) and mdd["peak_position"] == 4
          and mdd["trough_position"] == 5 and close(mdd["recovery_needed"], 0.25, 1e-6), mdd)
    badm = mx.max_drawdown("ret", "return")
    check("Q83 收益率当价格：不报错，返回 max_drawdown=null、峰/谷位置为 0",
          isinstance(badm, dict) and "error" not in badm and badm.get("max_drawdown") is None
          and badm.get("peak_position") == 0 and badm.get("trough_position") == 0, badm)

    print("\n== QA2 · L8 面板 / 季节分解 ==")
    p1 = mx.panel_analysis("panel", "panel", entity="region",
                           y_col="gdp_growth", x_cols="investment,openness")
    check("Q84 单向 FE：investment≈2.6264、openness≈-0.8140",
          close(p1["fe"]["params"]["investment"], 2.6264, 0.01)
          and close(p1["fe"]["params"]["openness"], -0.8140, 0.01), p1["fe"]["params"])
    check("Q84 单向 RE：investment≈2.7379、openness≈-0.8162、theta≈0.4646",
          close(p1["re"]["params"]["investment"], 2.7379, 0.01)
          and close(p1["re"]["params"]["openness"], -0.8162, 0.01)
          and close(p1["re"]["theta"], 0.4646, 0.005), p1["re"])
    check("Q84 n=450、n_entities=30、T_avg=15、平衡",
          p1["n"] == 450 and p1["n_entities"] == 30 and p1["re"]["T_avg"] == 15.0
          and p1["re"]["balanced"] is True, {k: p1.get(k) for k in ("n", "n_entities")})
    check("Q84 FE investment 系数小于 RE", p1["fe"]["params"]["investment"] < p1["re"]["params"]["investment"],
          (p1["fe"]["params"]["investment"], p1["re"]["params"]["investment"]))
    check("Q85 macro Hausman：chi2≈62.2831、p≤0.05、df=2、reliable=true",
          close(p1["hausman"]["chi2"], 62.2831, 0.1) and p1["hausman"]["pvalue"] <= 0.05
          and p1["hausman"]["df"] == 2 and p1["hausman"]["reliable"] is True, p1["hausman"])
    pd1 = mx.panel_analysis("pdum", "pdum", entity="region", y_col="y", x_cols="x,z")
    hd = pd1["hausman"]
    check("Q85 panel_dummies：chi2/p 为 null、reliable=false、负特征值占比≈1.0",
          hd["chi2"] is None and hd["pvalue"] is None and hd["reliable"] is False
          and close(hd["negative_eig_share"], 1.0, 0.01), hd)
    check("Q85 替代方案：FE 聚类稳健 Wald≈464.462、p≈0",
          close(hd["alternative"]["eps_wald_chi2"], 464.462, 0.5)
          and hd["alternative"]["pvalue"] <= 0.05, hd["alternative"])
    check("Q85 panel_dummies FE x≈1.0906、z≈-0.4749",
          close(pd1["fe"]["params"]["x"], 1.0906, 0.01)
          and close(pd1["fe"]["params"]["z"], -0.4749, 0.01), pd1["fe"]["params"])
    check("Q85 panel_dummies RE x≈1.5749、theta≈0.5016、T_avg=12、平衡",
          close(pd1["re"]["params"]["x"], 1.5749, 0.01) and close(pd1["re"]["theta"], 0.5016, 0.005)
          and pd1["re"]["T_avg"] == 12.0 and pd1["re"]["balanced"] is True, pd1["re"])
    check("Q85 pdum 规模：360 行、30 个个体、沿海 144 / 内陆 216",
          pd1["n"] == 360 and pd1["n_entities"] == 30
          and mx.DATA_STORE["pdum"]["rtype"].value_counts().to_dict() == {"内陆": 216, "沿海": 144},
          (pd1["n"], pd1["n_entities"]))

    p2 = mx.panel_analysis("panel", "panel", entity="region", time="year",
                           y_col="gdp_growth", x_cols="investment,openness")
    check("Q86 双向 FE：two_way=true、investment≈1.5905、openness≈-0.8222",
          p2["two_way"] is True and close(p2["fe"]["params"]["investment"], 1.5905, 0.01)
          and close(p2["fe"]["params"]["openness"], -0.8222, 0.01), p2["fe"]["params"])
    check("Q86 双向 FE：不做 RE/Hausman，re/hausman 只给 note",
          set(p2["re"]) == {"note"} and "note" in p2["hausman"]
          and "未做随机效应" in p2["re"]["note"] and "双向固定效应" in p2["hausman"]["note"],
          (p2.get("re"), p2.get("hausman")))
    check("Q86 conclusion 说明按个体+时间双向固定效应估计",
          "双向固定效应" in p2["conclusion"] and "个体" in p2["conclusion"], p2["conclusion"])
    check("Q86 双向 FE 的 r2_within≈0.8877（口径与单向 0.932 不同，不可直接横比）",
          close(p2["fe"]["r2_within"], 0.8877, 0.005), p2["fe"]["r2_within"])
    psec = mx.panel_analysis("cs", "cs", entity="sector", y_col="profitability", x_cols="growth")
    sec_counts = mx.DATA_STORE["cs"].groupby("sector").size().to_dict()
    check("Q87 不平衡面板：balanced=false、T_avg≈61.772",
          psec["re"]["balanced"] is False and close(psec["re"]["T_avg"], 61.772, 0.05),
          psec["re"].get("T_avg"))
    check("Q87 各 sector 家数 126/72/66/36（合计 300）",
          sec_counts == {"制造": 126, "消费": 72, "金融": 66, "科技": 36} and psec["n"] == 300,
          sec_counts)
    check("Q87 FE growth≈2.0585、RE growth≈2.0476",
          close(psec["fe"]["params"]["growth"], 2.0585, 0.01)
          and close(psec["re"]["params"]["growth"], 2.0476, 0.01), psec["fe"]["params"])
    check("Q87 4 个个体、n_entities=4、T_avg 低于算术均值 75",
          psec["n_entities"] == 4 and psec["re"]["T_avg"] < 75, psec["n_entities"])
    su = mx.seasonal_decompose_fit("q", col="units", period=4)
    check("Q88 units 分解：trend≈0.8447、seasonal≈0.0523、residual≈0.0598、amp≈0.5564",
          close(su["contribution"]["trend"], 0.8447, 0.01)
          and close(su["contribution"]["seasonal"], 0.0523, 0.005)
          and close(su["contribution"]["residual"], 0.0598, 0.005)
          and close(su["seasonal_amplitude"], 0.5564, 0.01), su)
    check("Q88 units latest_trend≈12.8189、trend_range≈[8.1547, 12.8189]",
          close(su["latest_trend"], 12.8189, 0.01)
          and close_seq(su["trend_range"], [8.1547, 12.8189], 0.01), su)
    sa = mx.seasonal_decompose_fit("q", col="revenue", period=4)
    sm = mx.seasonal_decompose_fit("q", col="revenue", period=4, model="multiplicative")
    check("Q89 加法分解：trend≈0.8534、seasonal≈0.1088、residual≈0.0037、amp≈8.6847",
          close(sa["contribution"]["trend"], 0.8534, 0.01)
          and close(sa["contribution"]["seasonal"], 0.1088, 0.005)
          and close(sa["contribution"]["residual"], 0.0037, 0.005)
          and close(sa["seasonal_amplitude"], 8.6847, 0.01), sa)
    check("Q89 乘法分解：trend=1.0、seasonal≈0.1125、residual≈0.1128、amp≈1.0704",
          close(sm["contribution"]["trend"], 1.0, 0.01)
          and close(sm["contribution"]["seasonal"], 0.1125, 0.005)
          and close(sm["contribution"]["residual"], 0.1128, 0.005)
          and close(sm["seasonal_amplitude"], 1.0704, 0.01), sm)
    check("Q89 贡献度之和不必为 1（乘法 seasonal+residual≈0.225）",
          close(sm["contribution"]["seasonal"] + sm["contribution"]["residual"], 0.225, 0.01),
          sm["contribution"])

    print("\n== QA2 · L9 综合与边界 ==")
    rs = mx.to_returns("px", "simple", col="stock_a")
    table_name = rs.get("table")
    check("Q90 to_returns(simple) 按加载名落表（px_ret）", table_name == "px_ret"
          and rs["n"] == 799, (table_name, rs.get("n")))
    ad_rs = mx.adf_test(table_name, col=rs["col"])
    check("Q90 新表 ADF：统计量≈-21.65、p≈0、nobs=797",
          close(ad_rs["stat"], -21.6522, 0.1) and ad_rs["pvalue"] <= 0.05
          and ad_rs["nobs"] == 797, ad_rs)
    ars = mx.arch_effect_test(table_name, col=rs["col"])
    check("Q90 新表 ARCH：LM≈3.7754、p≈0.5822、nobs=799",
          close(ars["lm_stat"], 3.7754, 0.1) and close(ars["pvalue"], 0.5822, 0.02)
          and ars["nobs"] == 799, ars)

    gj = mx.gjr_garch_fit("ret", col="return")
    gg = mx.garch_fit("ret", col="return")
    lr2 = 2 * (gj["loglik"] - gg["loglik"])
    check("Q91 LR≈6.74、GJR loglik≈7154.60、AIC≈-14299.21、BIC≈-14271.20",
          close(lr2, 6.74, 0.1) and close(gj["loglik"], 7154.6037, 0.1)
          and close(gj["aic"], -14299.21, 0.1) and close(gj["bic"], -14271.20, 0.1),
          (lr2, gj.get("loglik"), gj.get("aic"), gj.get("bic")))
    check("Q91 GARCH BIC≈-14272.06、AIC≈-14294.46",
          close(gg["bic"], -14272.06, 0.1) and close(gg["aic"], -14294.46, 0.1), gg)
    check("Q91 GJR persistence≈0.9594、gamma≈0.0665",
          close(gj["persistence"], 0.959393, 1e-4)
          and close(float(np.atleast_1d(gj["gamma"])[0]), 0.066474, 0.001), gj.get("persistence"))
    check("Q91 LR 显著、AIC 偏好 GJR；BIC 偏好 GARCH",
          lr2 > 3.84 and gj["aic"] < gg["aic"] and gg["bic"] < gj["bic"], (lr2, gj["aic"], gg["bic"]))
    gg_nobs = gg["nobs"]; arn = ae["nobs"]; a1 = mx.adf_test("ss", "ar1")
    g1 = mx.granger("cs2", "cs2", y_col="spread", x_col="policy_rate", maxlag=4)
    check("Q92 nobs：GARCH=2000、ARCH=2000、AR(1) ADF=393、Granger n=600/n_eff=596",
          gg_nobs == 2000 and arn == 2000 and a1["nobs"] == 393
          and g1["n"] == 600 and g1["n_effective"] == 596 and isinstance(a1["nobs"], int),
          (gg_nobs, arn, a1.get("nobs"), g1.get("n"), g1.get("n_effective")))
    lg_acc = mx.probit_logit_fit("cr", "cr", y_col="default",
                                 x_cols="leverage,profit,noise_factor", model="logit")
    cr_mean = float(mx.DATA_STORE["cr"]["default"].mean())
    check("Q93 违约率≈0.4292（515/1200）、基准≈0.5708、模型≈0.7142",
          close(cr_mean, 0.4292, 0.001) and close(lg_acc["baseline_accuracy"], 0.5708, 0.001)
          and close(lg_acc["accuracy"], 0.7142, 0.001), (cr_mean, lg_acc))
    check("Q93 模型比基准高约 14.3 个百分点",
          close((lg_acc["accuracy"] - lg_acc["baseline_accuracy"]) * 100, 14.3, 0.2),
          lg_acc["accuracy"] - lg_acc["baseline_accuracy"])
    check("Q93 pseudo R²≈0.2135、LR p≤0.05",
          close(lg_acc["pseudo_r2"], 0.2135, 0.002) and lg_acc["lr_pvalue"] <= 0.05,
          (lg_acc.get("pseudo_r2"), lg_acc.get("lr_pvalue")))

    ok1, m1 = expect_value_error(lambda: mx.describe_stats("px", "stock_x"), "stock_x", "stock_a")
    ok2, m2 = expect_value_error(lambda: mx.describe_stats("no_such_table", "revenue"), "未加载", "load_data")
    ok3, m3 = expect_value_error(lambda: mx.describe_stats("px"), "col", "可用列")
    check("Q94 列名错→ValueError 且列出可用列", ok1, m1)
    check("Q94 表名错→ValueError 且提示先 load_data", ok2, m2)
    check("Q94 多列表未指定 col→ValueError 且提示 col", ok3, m3)
    check("Q94 错误信息包含正确列名 stock_a / stock_b / stock_c",
          "stock_a" in m1 and "stock_b" in m1 and "stock_c" in m1, m1)

    good96, msg96 = expect_value_error(lambda: mx.to_returns("px", method="ratio"), "simple", "log")
    check("Q95 to_returns 非法 method 抛 ValueError", good96, msg96)
    hdd = mx.hurst_exponent("dd", "nav")
    check("Q95 小样本 Hurst 返回 error（<40）", "error" in hdd and "<40" in hdd["error"], hdd)
    gdd = mx.garch_fit("dd", col="nav")
    check("Q95 小样本 GARCH 返回 error（<30）", "error" in gdd and "<30" in gdd["error"], gdd)
    okp, pmsg = expect_value_error(lambda: mx.garch_fit("dd", "nav"), "int", "nav")
    check("Q95 第二位置参数是 p（传 'nav' 抛 ValueError：无法把 'nav' 转成整数）", okp, pmsg)

    vab = mx.var_fit(pd.DataFrame({"stock_a": mx.DATA_STORE["px"]["stock_a"],
                                   "stock_b": mx.DATA_STORE["px"]["stock_b"]}), maxlags=4, horizon=6)
    check("Q96 非平稳价格直接 VAR：selected_lag_aic=1、nobs=799",
          vab["selected_lag_aic"] == 1 and vab["nobs"] == 799, vab)
    check("Q96 该 VAR 两方程 R² 都很高（伪回归）",
          all(v > 0.9 for v in vab["r2_per_equation"].values()), vab["r2_per_equation"])
    arp = mx.arima_fit("px", col="stock_a", order=[1, 1, 1], forecast_steps=5)
    check("Q97 ARIMA(1,1,1) 5 步预测≈122.598→122.594 平台化",
          close_seq(arp["forecast"]["mean"], [122.598, 122.596, 122.595, 122.594, 122.594], 0.01),
          arp["forecast"]["mean"])
    cpz = mx.correlation_matrix("port")
    cps = mx.correlation_matrix("port", method="spearman")
    check("Q98 Pearson：1-2≈0.5061 最强、3-4≈0.2915 最弱",
          close(cpz["corr"]["asset_1"][1], 0.5061, 0.002) and close(cpz["corr"]["asset_3"][3], 0.2915, 0.002),
          cpz["corr"])
    check("Q98 Spearman：1-2≈0.5045 最强、3-4≈0.2990 最弱",
          close(cps["corr"]["asset_1"][1], 0.5045, 0.002) and close(cps["corr"]["asset_3"][3], 0.2990, 0.002),
          cps["corr"])
    check("Q98 Pearson p 值全≈0（显著）",
          all(v is not None and v <= 0.05 for v in cpz["pvalues"].values()), cpz["pvalues"])
    check("Q98 Spearman p 值未提供（None，提示仅供参考）", all(v is None for v in cps["pvalues"].values()), cps["pvalues"])

    esct = mx.describe_stats("cs", "sector")
    check("Q99 字符串列描述统计返回“没有有效数值”", "error" in esct and "没有有效数值" in esct["error"], esct)
    esid = mx.describe_stats("cs", "firm_id")
    check("Q99 firm_id 同样返回 error", "error" in esid and "没有有效数值" in esid["error"], esid)
    good = mx.describe_stats("cs", "size")
    check("Q99 改对列名 size 可正常描述统计", "error" not in good and good.get("count") == 300, good)
    cat_counts = mx.DATA_STORE["cs"]["sector"].value_counts().to_dict()
    check("Q99 aggregate 可按 sector 分组统计",
          mx.aggregate("cs", "sector", cols="profitability", agg="mean")["shape"][0] == len(cat_counts),
          cat_counts)

    # Q100：plot_series 写到 <工作目录>/outputs/。脚本可能从任意目录运行，因此这里显式指定
    # 保存目录（save_dir=ROOT），断言才不依赖当前工作目录；图仍用后即删，不污染 outputs/。
    plot_base = TMP_PLOT_DIR
    norm_plot = mx.plot_series("q", col="revenue", title="季度营收", save_dir=plot_base)
    norm_file = str(norm_plot.get("file", ""))
    check("Q100 plot_series 正常：file=outputs/chart_xxxxxxxx.png、path 绝对路径在 outputs/ 下",
          norm_file.startswith("outputs/chart_") and norm_file.endswith(".png")
          and os.path.dirname(os.path.abspath(norm_plot["path"])) == os.path.join(plot_base, "outputs")
          and os.path.exists(norm_plot["path"]), norm_plot)
    bad_plot = mx.plot_series("q", col="revenue", filename="../../../etc/evil.png", save_dir=plot_base)
    expected_bad = os.path.join(plot_base, "outputs", "evil.png")
    check("Q100 路径穿越被净化：basename evil.png 仍落在 outputs/ 下",
          bad_plot.get("file") == "outputs/evil.png"
          and os.path.abspath(bad_plot["path"]) == expected_bad, bad_plot)
    for shot in (norm_plot, bad_plot):
        path = shot.get("path")
        if path and os.path.isfile(path):
            PLOT_CREATED.append(path)
            try:
                os.remove(path)
            except OSError:
                pass
    check("Q100 临时图已清理", all(not os.path.exists(p) for p in PLOT_CREATED), PLOT_CREATED)


def main(argv=None):
    global ONLY
    parser = argparse.ArgumentParser(description="复核 QA.md（30 题）与 QA2.md（70 题）的标准答案")
    parser.add_argument("--qa2", action="store_true", help="只跑 QA2（Q31–Q100）")
    parser.add_argument("--only", type=int, metavar="N", help="只跑第 N 题（31–100），便于排错")
    args = parser.parse_args(argv)
    ONLY = args.only if args.only is not None else None
    try:
        _load_all()
    except Exception as exc:
        print(f"无法载入数据：{type(exc).__name__}: {exc}")
        return 2
    q1_30()
    q31_100()
    print()
    if fails:
        print(f"失败数: {len(fails)}")
        for name in fails:
            print(f"  - {name}")
        return 1
    print(f"通过 {passed} 项断言：QA.md 30 题 + QA2.md 70 题全部复现 OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

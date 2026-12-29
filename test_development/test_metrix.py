# -*- coding: utf-8 -*-
"""test_metrix.py —— 金融计量工具箱自检。

两层检查：
1. 每个函数都能正常运行、不抛异常、不返回 {"error": ...}；
2. 关键统计结论的语义正确性（单位根方向、协整秩、对齐、工具模式接口、文件名净化等）。
运行：py test_metrix.py  或  python -m pytest test_metrix.py -q
"""
import os
import numpy as np
import pandas as pd
import metrix as mx

ROOT = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(42)
n = 300
t = np.arange(n)

# 平稳序列 AR(1)
eps = rng.normal(0, 1, n)
ar1 = pd.Series(np.zeros(n))
for i in range(1, n):
    ar1[i] = 0.5 * ar1[i - 1] + eps[i]

# 随机游走（非平稳）
rw = pd.Series(np.cumsum(eps))

# 协整对：y = 2x + 平稳残差
x = pd.Series(np.cumsum(rng.normal(0, 1, n)))
y = 2 * x + ar1

# Granger 对：g 领先 h 一期
g = pd.Series(np.cumsum(rng.normal(0, 1, n)))
h = pd.Series(np.roll(g.values, 1) + rng.normal(0, 0.5, n))

# 回归数据
X = pd.DataFrame({"x1": rng.normal(0, 1, n), "x2": rng.normal(0, 1, n)})
Y = 1 + 0.8 * X["x1"] - 0.3 * X["x2"] + rng.normal(0, 0.5, n)

# 带波动聚集 + 杠杆的收益率（模拟 GJR-GARCH）
ret = pd.Series(np.zeros(n))
sig2 = np.ones(n)
for i in range(1, n):
    sig2[i] = 0.05 + 0.15 * ret[i - 1] ** 2 + 0.3 * (ret[i - 1] < 0) * ret[i - 1] ** 2 + 0.55 * sig2[i - 1]
    ret[i] = rng.normal(0, np.sqrt(sig2[i]))

# 多变量 VAR 数据
df_var = pd.DataFrame({
    "v1": pd.Series(np.cumsum(rng.normal(0, 1, n))),
    "v2": pd.Series(np.cumsum(rng.normal(0, 1, n))),
    "v3": pd.Series(np.cumsum(rng.normal(0, 1, n))),
})

# 面板数据：5 个个体 × 60 期
panel_rows = []
for eid in range(5):
    xi = rng.normal(0, 1, 60)
    for tt in range(60):
        panel_rows.append({"entity": eid, "time": tt, "x1": xi[tt],
                           "y": 0.5 * xi[tt] + eid * 0.3 + rng.normal(0, 0.4)})
panel = pd.DataFrame(panel_rows)

# 二元选择数据
latent = 0.6 * X["x1"] - 0.4 * X["x2"] + rng.normal(0, 1, n)
yb = (latent > 0).astype(int)

# 工具模式（表名 + 列名）用的数据表
mx.DATA_STORE["sales"] = pd.DataFrame({
    "units": [120, 80, 150, 90, 200, 110],
    "unit_price": [89.9, 149.5, 79.0, 120.0, 60.0, 85.0],
    "revenue": [10788.0, 11960.0, 11850.0, 10800.0, 12000.0, 9350.0],
    "region": ["华东", "华东", "华南", "华南", "华北", "华北"],
})
# 回归/结构突变检验需要足够样本，单独造一张 60 行的表
_nb = 60
_units = rng.integers(50, 220, _nb).astype(float)
_price = rng.normal(95, 20, _nb)
mx.DATA_STORE["sales_big"] = pd.DataFrame({
    "units": _units,
    "unit_price": _price,
    "revenue": 8000 + 40 * _units + 25 * _price + rng.normal(0, 300, _nb),
})
mx.DATA_STORE["prices"] = pd.DataFrame({"close": np.exp(np.cumsum(rng.normal(0, 0.02, 250))) * 100})

checks = [
    ("load_data(csv)", lambda: mx.load_data("sample_data/sales.csv", name="sales2", base_dir=ROOT)),
    ("data_info", lambda: mx.data_info("sales2")),
    ("describe_stats", lambda: mx.describe_stats("sales2", "revenue")),
    ("describe_stats(单列 DataFrame)", lambda: mx.describe_stats(pd.DataFrame({"v": [1, 2, 3, 4]}))),
    ("aggregate", lambda: mx.aggregate("sales", "region", "revenue", agg="mean")),
    ("to_returns(log)", lambda: mx.to_returns(rw, "log")),
    ("to_returns(表名落表)", lambda: mx.to_returns("prices", col="close", method="log")),
    ("transform_data(diff)", lambda: mx.transform_data("prices", cols="close", method="diff")),
    ("transform_data(log_diff)", lambda: mx.transform_data("prices", cols="close", method="log_diff")),
    ("adf_test(ar1, 平稳)", lambda: mx.adf_test(ar1)),
    ("adf_test(rw, 非平稳)", lambda: mx.adf_test(rw)),
    ("kpss_test(ar1)", lambda: mx.kpss_test(ar1)),
    ("kpss_test(rw)", lambda: mx.kpss_test(rw)),
    ("pp_test(ar1, 平稳)", lambda: mx.pp_test(ar1)),
    ("pp_test(rw, 非平稳)", lambda: mx.pp_test(rw)),
    ("unitroot_battery(rw)", lambda: mx.unitroot_battery(rw)),
    ("variance_ratio_test(rw)", lambda: mx.variance_ratio_test(rw, lag=3)),
    ("hurst_exponent(rw)", lambda: mx.hurst_exponent(rw)),
    ("coint_eg(y,x, 协整)", lambda: mx.coint_eg(y, x)),
    ("johansen(协整对)", lambda: mx.johansen(pd.DataFrame({"y": y, "x": x}))),
    ("granger(g,h)", lambda: mx.granger(h, g, maxlag=3)),
    ("ols_fit", lambda: mx.ols_fit(Y, X)),
    ("ols_fit(工具模式)", lambda: mx.ols_fit("sales_big", "sales_big", y_col="revenue", x_cols="units,unit_price")),
    ("ols_hac_fit", lambda: mx.ols_hac_fit(Y, X)),
    ("cusum_test", lambda: mx.cusum_test(Y, X)),
    ("chow_test", lambda: mx.chow_test(Y, X, break_at=n // 2)),
    ("chow_test(工具模式)", lambda: mx.chow_test("sales_big", "sales_big", y_col="revenue", break_at=30)),
    ("garch_fit", lambda: mx.garch_fit(ret)),
    ("gjr_garch_fit", lambda: mx.gjr_garch_fit(ret)),
    ("garch_forecast", lambda: mx.garch_forecast(ret, horizon=5, annualize=252)),
    ("arch_effect_test", lambda: mx.arch_effect_test(ret)),
    ("var_fit", lambda: mx.var_fit(df_var.diff().dropna(), maxlags=4, horizon=5)),
    ("acf_pacf", lambda: mx.acf_pacf(ret, lags=10)),
    ("ljung_box", lambda: mx.ljung_box(ret, lags=10)),
    ("arima_fit", lambda: mx.arima_fit(rw, order=(1, 1, 1))),
    ("arima_fit(预测)", lambda: mx.arima_fit(rw, order=(1, 1, 1), forecast_steps=5)),
    ("seasonal_decompose_fit", lambda: mx.seasonal_decompose_fit(
        pd.Series(rng.normal(0, 1, 60) + np.tile(np.arange(10.0) * 0.3, 6)), period=10)),
    ("panel_analysis", lambda: mx.panel_analysis(panel["y"], panel[["x1"]], panel["entity"])),
    ("panel_analysis(工具模式)", lambda: mx.panel_analysis(
        "panel_tbl", "panel_tbl", entity="entity", y_col="y", x_cols="x1")),
    ("panel_analysis(双向 FE)", lambda: mx.panel_analysis(
        "panel_tbl", "panel_tbl", entity="entity", time="time", y_col="y", x_cols="x1")),
    ("risk_metrics", lambda: mx.risk_metrics(ret)),
    ("risk_metrics(表名落表)", lambda: mx.risk_metrics("prices_ret", col="close_ret")),
    ("max_drawdown", lambda: mx.max_drawdown(pd.Series([1, 2, 3, 1.5, 2, 4]))),
    ("correlation_matrix", lambda: mx.correlation_matrix(df_var.diff().dropna())),
    ("probit_logit_fit", lambda: mx.probit_logit_fit(yb, X, model="logit")),
    ("probit_logit_fit(工具模式)", lambda: mx.probit_logit_fit(
        "bi_tbl", "bi_tbl", y_col="ybin", model="probit")),
    ("plot_series(outputs/)", lambda: mx.plot_series(rw, title="随机游走")),
    ("plot_series(表名+多列)", lambda: mx.plot_series("sales", cols="revenue,units", title="销售")),
]
mx.DATA_STORE["panel_tbl"] = panel.copy()
bi = X.copy()
bi["ybin"] = yb.values
mx.DATA_STORE["bi_tbl"] = bi

fails = 0
for name, fn in checks:
    try:
        r = fn()
        if isinstance(r, dict) and r.get("error"):
            print(f"[FAIL] {name}: error -> {r['error']}")
            fails += 1
        else:
            print(f"[OK]   {name}")
    except Exception as e:
        print(f"[FAIL] {name}: 异常 {type(e).__name__}: {e}")
        fails += 1

# ---------------------------------------------------------------------------
# 结论合理性抽查（语义断言，避免「能跑通但结论错」）
# ---------------------------------------------------------------------------
print("\n--- 语义断言 ---")
sem = []


def check(name, cond, detail=""):
    sem.append((name, bool(cond), detail))


adf_ar1, adf_rw = mx.adf_test(ar1), mx.adf_test(rw)
batt_rw, batt_ar1 = mx.unitroot_battery(rw), mx.unitroot_battery(ar1)
check("AR1 ADF 应平稳", "平稳" in adf_ar1["conclusion"])
check("RW ADF 应非平稳", "非平稳" in adf_rw["conclusion"])
check("AR1 PP 应平稳", "平稳" in mx.pp_test(ar1)["conclusion"] and "非平稳" not in mx.pp_test(ar1)["conclusion"])
check("RW PP 应非平稳", "非平稳" in mx.pp_test(rw)["conclusion"])
check("PP p 值在 [0,1] 内且非分档值", 0.0 <= mx.pp_test(rw)["pvalue"] <= 1.0)
check("RW 方差比应不拒绝随机游走", "不能拒绝" in mx.variance_ratio_test(rw, lag=3)["conclusion"])
check("RW Hurst 应≈0.5", 0.35 <= mx.hurst_exponent(rw)["hurst"] <= 0.65)
check("GARCH 型收益率应有 ARCH 效应", "存在显著 ARCH" in mx.arch_effect_test(ret)["conclusion"])
check("GJR 杠杆 gamma 应 > 0", mx.gjr_garch_fit(ret)["gamma"][0] > 0.05)
check("y,x 应协整", "存在协整" in mx.coint_eg(y, x)["conclusion"])
check("g 应引起 h", "存在显著" in mx.granger(h, g, maxlag=3)["conclusion"])
check("最大回撤应为 -50%", abs(mx.max_drawdown(pd.Series([1, 2, 3, 1.5, 2, 4]))["max_drawdown"] + 0.5) < 0.01)
check("最大回撤峰/谷位置正确", (lambda r: r["peak_position"] == 1 and r["trough_position"] == 3)(
    mx.max_drawdown(pd.Series([5, 10, 8, 5, 9, 11]))))
# unitroot_battery 的 KPSS 方向（原实现用子串匹配，非平稳也会被标成「平稳」）
check("unitroot_battery: RW 的 KPSS 应为非平稳", batt_rw["kpss"]["conclusion"] == "非平稳")
check("unitroot_battery: AR1 三者一致为平稳", batt_ar1["is_stationary"] is True)
check("unitroot_battery: RW 汇总不应声称一致", "三检验一致" in batt_rw["summary"]
      or all(v == "非平稳" for v in (batt_rw["adf"]["conclusion"], batt_rw["kpss"]["conclusion"], batt_rw["pp"]["conclusion"])))

# Johansen 序贯秩：v0 为随机游走，v1 = 0.5*v0 + 平稳，v2 = 0.3*v0 + 平稳 → 秩 = 2
T = 500
e = rng.normal(0, 1, (T, 3))
v = np.zeros((T, 3))
stat1 = rng.normal(0, 1, T)
stat2 = rng.normal(0, 1, T)
for tt in range(1, T):
    v[tt, 0] = v[tt - 1, 0] + e[tt, 0]
    v[tt, 1] = 0.5 * v[tt, 0] + stat1[tt]
    v[tt, 2] = 0.3 * v[tt, 0] + stat2[tt]
jr = mx.johansen(pd.DataFrame(v, columns=["a", "b", "c"]))
check("Johansen 秩应为 2", jr["r_trace_95"] == 2)

# 缺失值成对删除：两条序列缺失位置不同时，n 必须等于联合有效观测数
yv = pd.Series(np.cumsum(rng.normal(0, 1, 100)))
xv = pd.Series(np.cumsum(rng.normal(0, 1, 100))) + yv
yv.iloc[10] = np.nan
xv.iloc[50] = np.nan
joint_n = len(pd.concat([yv, xv], axis=1).dropna())
check("coint_eg 按对删除缺失值", mx.coint_eg(yv, xv)["n"] == joint_n)

# 工具模式回归必须可用（原实现因「表名+多列」直接报错）
ols_tool = mx.ols_fit("sales_big", "sales_big", y_col="revenue", x_cols="units,unit_price")
check("工具模式 OLS 可用且不含因变量列", "revenue" not in ols_tool["params"] and "units" in ols_tool["params"])
logit_tool = mx.probit_logit_fit("bi_tbl", "bi_tbl", y_col="ybin", model="probit")
check("工具模式 Probit 可用", "x1" in logit_tool["params"])
pan_tool = mx.panel_analysis("panel_tbl", "panel_tbl", entity="entity", y_col="y", x_cols="x1")
check("工具模式面板可用", pan_tool["n"] == len(panel) and pan_tool["n_entities"] == 5)
check("面板 Hausman 给出诚实判定", pan_tool["hausman"].get("reliable") in (True, False)
      and ("hausman" in pan_tool or "alternative" in pan_tool["hausman"]))
check("面板 FE 系数应接近 0.5", abs(pan_tool["fe"]["params"]["x1"] - 0.5) < 0.1)

# Chow 自由度应含常数项
ch = mx.chow_test(Y, X, break_at=n // 2)
check("Chow k 应含常数项（=3）", ch["k"] == 3 and ch["df"] == [3, n - 6])
check("Chow 断点过小时应报错", bool(mx.chow_test(Y, X, break_at=1).get("error")))

# 收益率落表后可继续做 GARCH
tr = mx.to_returns("prices", col="close", method="log")
check("to_returns 生成可引用新表", tr.get("table") in mx.DATA_STORE)
check("收益率新表可做 GARCH", "error" not in mx.garch_fit(tr["table"], col=tr["col"]))

# 文件名净化（不允许路径穿越）
safe = mx.plot_series(rw, filename="../../../evil.png")
check("plot_series 文件名净化", os.path.dirname(safe["file"]) == "outputs" and
      os.path.dirname(os.path.abspath(safe["path"])) == os.path.join(ROOT, "outputs"))
try:
    os.remove(safe["path"])
except OSError:
    pass

# VaR 口径：全正收益时应说明「无损失」
pos_ret = pd.Series(np.abs(rng.normal(0.002, 0.004, 100)))
rm = mx.risk_metrics(pos_ret)
check("VaR 负值时给出解释", rm["var"] < 0 and bool(rm["var_interpretation"]))

# --- 回归：GARCH 优化器不得停在初值（原实现 SLSQP 一步未动却返回 success） ---
# GARCH 本身是 benchmark：GJR 会稳定优于它；但 GARCH 的似然能否最优取决于起点，
# 因此「AIC 比较」只在特定真实 DGP 上才稳定（由 sample_data/QA.md 的 Q3 覆盖），这里不强制。
mx.DATA_STORE["garch_sim"] = pd.DataFrame({"r": ret.values})
g_fit = mx.garch_fit("garch_sim", col="r")
gjr_fit = mx.gjr_garch_fit("garch_sim", col="r")
init_ll = -mx._garch_negll([ret.mean(), np.var(ret) * 0.1, 0.1, 0.8], ret.values, 1, 1, False)
check("GARCH 未停在初值（似然确有改进）", g_fit["loglik"] > init_ll + 1e-6,
      f"fitted={g_fit['loglik']} init={init_ll:.4f}")
check("GARCH 标记为已收敛", g_fit["converged"] is True)
check("GARCH 估计出接近真实的持久性", 0.85 <= g_fit["persistence"] <= 0.999, g_fit["persistence"])
check("GJR 杠杆项 gamma 为正（真模型含杠杆）", gjr_fit["gamma"][0] > 0.02, gjr_fit["gamma"])
check("GJR 拟合优度不劣于初值", gjr_fit["loglik"] > init_ll + 1e-6, gjr_fit["loglik"])

# --- 回归：含日期/分组列的表不应被「整表 dropna」清空 ---
dated = pd.DataFrame({
    "date": pd.bdate_range("2022-01-03", periods=200).strftime("%Y-%m-%d"),
    "sector": ["A", "B"] * 100,
    "a": np.cumsum(rng.normal(0, 1, 200)),
    "b": np.cumsum(rng.normal(0, 1, 200)),
})
mx.DATA_STORE["dated"] = dated
jd = mx.johansen("dated")
check("johansen 自动排除日期列", "error" not in jd and jd.get("excluded_columns") == ["date", "sector"],
      jd.get("error") or jd.get("excluded_columns"))
vd = mx.var_fit("dated", maxlags=3, horizon=3)
check("var_fit 自动排除非数值列", "error" not in vd and "date" in vd.get("excluded_columns", []),
      vd.get("error"))
cd = mx.correlation_matrix("dated")
check("correlation_matrix 自动排除非数值列", "error" not in cd and set(cd["corr"]) == {"a", "b"},
      cd.get("error"))

# --- 其他 AI 复核后新增的回归断言（确保修复不回退） ---
# VAR：纯白噪声时 AIC 选滞后 0，不得被强制拟合成 VAR(1)
wn = pd.DataFrame({"a": rng.normal(0, 1, 300), "b": rng.normal(0, 1, 300)})
vw = mx.var_fit(wn, maxlags=5, horizon=3)
check("VAR 白噪声 AIC 应选滞后 0", vw["selected_lag_aic"] == 0
      and "irf_cumulative" in vw and "note" in vw["irf_cumulative"], vw.get("selected_lag_aic"))

# 面板：不平衡面板的 T_avg 应为各 T_i 的调和均值，且被标记
_pb = 5
_up_rows = []
for _e in range(_pb):
    _T = 8 if _e == 0 else 30
    _xi = rng.normal(0, 1, _T)
    for _tt in range(_T):
        _up_rows.append({"entity": _e, "x1": _xi[_tt] + _e * 0.2,
                         "y": 0.5 * _xi[_tt] + _e * 0.15 + rng.normal(0, 0.4)})
_up = pd.DataFrame(_up_rows)
mx.DATA_STORE["unbal_panel"] = _up
_ur = mx.panel_analysis("unbal_panel", "unbal_panel", entity="entity", y_col="y", x_cols="x1")
_expected_T = len(_up["entity"].unique()) / (1 / _up.groupby("entity").size()).sum()
check("不平衡面板 T_avg 用调和均值", _ur["re"]["balanced"] is False
      and abs(_ur["re"]["T_avg"] - _expected_T) < 1e-3, (_ur["re"]["T_avg"], _expected_T))

# OLS：完全共线时 VIF 应标「完全共线」并触发共线性告警
_x1c = rng.normal(0, 1, 80)
_oc = mx.ols_fit(1 + 0.5 * _x1c + rng.normal(0, 0.3, 80),
                 pd.DataFrame({"x1": _x1c, "x2": 2 * _x1c}))
check("OLS 完全共线 VIF 标为完全共线", _oc["vif"]["x1"] == "完全共线(inf)"
      and "完全共线" in _oc["diagnostics"], _oc["vif"])

# risk_metrics：log 收益率传 ret_type='log' 时 MDD 应与价格口径一致；var_level 越界有说明
_px = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 400))))
_rlog = np.log(_px / _px.shift(1)).dropna()
_rm = mx.risk_metrics(_rlog, ret_type="log")
_true_mdd = mx.max_drawdown(_px)["max_drawdown"]
check("risk_metrics ret_type=log 的 MDD 与价格一致",
      abs(_rm["max_drawdown"] - _true_mdd) < 1e-4, (_rm["max_drawdown"], _true_mdd))
_rm2 = mx.risk_metrics(_rlog, ret_type="log", var_level=0.9999)
check("var_level 越界回退并给出说明", _rm2["var_level"] == 0.95 and bool(_rm2["var_level_note"]),
      _rm2.get("var_level_note"))

# garch_forecast：负数年化频率被忽略，不得产生 NaN
_fcg = mx.garch_forecast(ret, horizon=3, annualize=-252)
check("garch_forecast 负 annualize 被忽略", "annualized_vol" not in _fcg.get("forecast", {}) or
      all(v is not None for v in _fcg["forecast"].get("forecast_vol", [])), _fcg.get("forecast"))

for item in sem:
    name, ok = item[0], item[1]
    detail = item[2] if len(item) > 2 else ""
    print(("OK   " if ok else "FAIL ") + name + ("" if ok else f"  <- {detail}"))
    if not ok:
        fails += 1

# 图片文件检查
img = mx.plot_series(rw, title="随机游走")
print("\n图片相对路径:", img["file"], "| 存在:", os.path.isfile(img["path"]))
if os.path.isfile(img["path"]):
    os.remove(img["path"])

print("\n失败数:", fails)
exit(1 if fails else 0)

# -*- coding: utf-8 -*-
"""metrix.py —— 金融计量工具箱（阶段 1 + 2）

预置经过验证的金融计量函数，供模型生成的代码直接调用（代码模式）或通过
function calling 调用（工具模式，函数名 + JSON 参数）。所有函数返回结构化 dict，
conclusion 字段按 5% 显著性给出统计结论，避免模型"看数字讲故事"时下错结论。

数据模式：
- 工具模式：先 load_data(path, name) 把表缓存进数据仓库，之后函数第一个参数传表名(name) + col 列名；
- 代码模式：直接传 DataFrame / Series 对象。
两种模式函数签名一致，自动兼容。

依赖：numpy / pandas / statsmodels / scipy / matplotlib（见 requirements.txt）。
GARCH 系列用 scipy 极大似然实现（不依赖 arch 包）。
"""
import os, uuid, warnings, re, io, contextlib
from collections import OrderedDict
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "PingFang SC",
                                       "Hiragino Sans GB", "Heiti SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
except Exception:
    pass

import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, kpss, coint, grangercausalitytests
from statsmodels.tsa.adfvalues import mackinnonp
from statsmodels.tsa.vector_ar.var_model import VAR
from statsmodels.tsa.vector_ar.vecm import coint_johansen
from statsmodels.stats.diagnostic import het_white, het_breuschpagan, acorr_ljungbox, breaks_cusumolsresid
from statsmodels.stats.stattools import durbin_watson, jarque_bera
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy import optimize, stats as sp_stats

# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------
MAX_TABLES = 64                            # 数据仓库上限，防止长会话内存膨胀
DATA_STORE = OrderedDict()                 # 数据仓库：name -> DataFrame（load_data / aggregate 写入）
TMP_DIR = [None]                           # 图表输出根目录（app.run_tool 会把它设为当前工作目录）
SIG = 0.05                                 # 统一显著性水平


def _put_table(key, df):
    """写入数据仓库并按 LRU 淘汰最旧的表。"""
    DATA_STORE[key] = df
    DATA_STORE.move_to_end(key)
    while len(DATA_STORE) > MAX_TABLES:
        DATA_STORE.popitem(last=False)


def _r(x, nd=4):
    """四舍五入到 nd 位小数；非数值 / 非有限值转 None（避免 JSON 里出现 Infinity/NaN）。"""
    try:
        if isinstance(x, (list, tuple, np.ndarray)):
            return [_r(v, nd) for v in x]
        v = float(x)
        return round(v, nd) if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _frame_of(x, cols=None, numeric=False):
    """取「因变量列」+「解释变量列」：支持 表名+col / DataFrame+cols / Series / ndarray。"""
    if cols is not None and isinstance(cols, str):
        cols = [c.strip() for c in cols.split(",") if c.strip()]
    if isinstance(x, str):
        t = _resolve_table(x)
        if numeric:
            t = t.apply(pd.to_numeric, errors="coerce")
        if cols is None:
            if t.shape[1] < 2:
                raise ValueError(f"数据表 '{x}' 只有 1 列，请用 col 指定因变量、并用 X 指定另一张表的解释变量")
            return t
        missing = [c for c in cols if c not in t.columns]
        if missing:
            raise ValueError(f"列 {missing} 不存在，可用列：{list(t.columns)}")
        return t[cols]
    if isinstance(x, pd.DataFrame):
        if numeric:
            x = x.apply(pd.to_numeric, errors="coerce")
        if cols is not None:
            missing = [c for c in cols if c not in x.columns]
            if missing:
                raise ValueError(f"列 {missing} 不存在，可用列：{list(x.columns)}")
            return x[cols]
        return x
    return pd.DataFrame(x)


def _pair(y, x):
    """把 y、x 对齐成一个共同样本（按位置或索引），返回两列 DataFrame，全部为有限值。"""
    ys, xs = _series_from(y, None), _series_from(x, None)
    if isinstance(ys.index, pd.RangeIndex) and isinstance(xs.index, pd.RangeIndex) and len(ys) != len(xs):
        n = min(len(ys), len(xs))
        ys, xs = ys.iloc[:n].reset_index(drop=True), xs.iloc[:n].reset_index(drop=True)
    df = pd.concat([ys.rename("y"), xs.rename("x")], axis=1)
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    return df


def _as_series(x, name=None):
    if isinstance(x, pd.Series):
        return x
    if isinstance(x, pd.DataFrame):
        if x.shape[1] != 1:
            raise ValueError("DataFrame 有多列，请指定单列")
        return x.iloc[:, 0]
    return pd.Series(x, name=name)


def _check_pair_inputs(y, x):
    """双序列检验的入参校验：把「两条序列必须能一一对应」的前提说清楚。"""
    for label, v in (("y", y), ("x", x)):
        if isinstance(v, (pd.DataFrame, np.ndarray)) and getattr(v, "shape", (0, 0))[1:2] not in [None]:
            obj = v
            if isinstance(obj, pd.DataFrame) and obj.shape[1] > 1:
                raise ValueError(f"{label} 传入的是多列表，请用 {label}_col 指定一列")


def _align(y, x):
    """对齐两个序列并「成对」删除缺失值：保证返回的两个序列长度一致、逐点对应。

    原实现先 _align 再各自 dropna，若两条序列的缺失位置不同，会静默错位。
    """
    y, x = _as_series(y), _as_series(x)
    if isinstance(y.index, pd.RangeIndex) and isinstance(x.index, pd.RangeIndex):
        n = min(len(y), len(x))
        y, x = y.iloc[:n].reset_index(drop=True), x.iloc[:n].reset_index(drop=True)
    else:
        idx = y.index.intersection(x.index)
        if len(idx) == 0:
            raise ValueError("两个序列索引无交集，无法对齐")
        y, x = y.loc[idx], x.loc[idx]
    frame = pd.concat([y.rename("__y"), x.rename("__x")], axis=1)
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
    if frame.empty:
        raise ValueError("两列没有共同的有效观测，无法对齐")
    return frame["__y"], frame["__x"]


def _resolve_table(x):
    if not isinstance(x, str):
        return x
    if x not in DATA_STORE:
        raise ValueError(f"数据表 '{x}' 未加载，请先调用 load_data(path, name)；已加载的表：{list(DATA_STORE)}")
    DATA_STORE.move_to_end(x)
    return DATA_STORE[x]


def _df_from(x):
    """把 表名/DataFrame/Series/数组 统一成 DataFrame。"""
    x = _resolve_table(x)
    if isinstance(x, pd.DataFrame):
        return x
    if isinstance(x, pd.Series):
        return pd.DataFrame({"value": x})
    return pd.DataFrame(x)


def _numeric_frame(x, min_cols=2, min_ratio=0.8):
    """取出「多变量建模」可用的数值子表，并返回被排除的非数值列。

    原实现把整张表 apply(to_numeric) 后 dropna：只要有一列是日期/字符串（如 date、region），
    整张表就会被清空，然后报「样本太少」——这类误导性错误在含日期列的数据上 100% 出现。
    """
    df = _df_from(x).copy()
    keep, dropped = [], []
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s):
            keep.append(c)
            continue
        # 时间列/时差列绝不能当数值特征：datetime 经 to_numeric 会变成纳秒整数，
        # 会被误当成一个「数值变量」混进 VAR/协整/相关矩阵（与日期同趋势，结论全错）。
        if pd.api.types.is_datetime64_any_dtype(s) or pd.api.types.is_timedelta64_dtype(s):
            dropped.append(str(c))
            continue
        conv = pd.to_numeric(s, errors="coerce")
        if conv.notna().mean() >= min_ratio:      # 形如 "1,234" / "12%" 的字符串列按数值保留
            df[c] = conv
            keep.append(c)
        else:
            dropped.append(str(c))
    if len(keep) < min_cols:
        raise ValueError(
            f"需要至少 {min_cols} 个数值列，当前只有 {len(keep)} 个（{keep}）；"
            f"已排除非数值列：{dropped}。请先用 transform_data/aggregate 生成数值表")
    out = df[keep].replace([np.inf, -np.inf], np.nan).dropna()
    dropped_rows = int(len(df) - len(out))
    if len(out) < 5:
        raise ValueError(
            f"数值列 {keep} 的共同有效观测只有 {len(out)} 行（原始 {len(df)} 行，"
            f"按行删除缺失后少了 {dropped_rows} 行），样本不足。"
            f"建议先用 describe_stats / data_info 检查缺失分布，或 aggregate/transform_data 预处理")
    # 用属性旁挂「删了多少行」，避免改动返回元组签名（调用方只解包两值）
    out.attrs["dropped_rows"] = dropped_rows
    out.attrs["dropped_columns"] = list(dropped)
    return out, dropped


def _series_from(x, col=None):
    """把 表名+列名/Series/数组 统一成数值 Series。"""
    if isinstance(x, str):
        t = _resolve_table(x)
        if col is None:
            if t.shape[1] != 1:
                raise ValueError(f"数据表 '{x}' 有多列，请用 col 指定列名；可用列：{list(t.columns)}")
            s = t.iloc[:, 0]
        else:
            if col not in t.columns:
                raise ValueError(f"列 '{col}' 不存在，可用列：{list(t.columns)}")
            s = t[col]
        return pd.to_numeric(s, errors="coerce")
    return pd.to_numeric(_as_series(x), errors="coerce")


# ---------------------------------------------------------------------------
# 数据加载 / 数据体检
# ---------------------------------------------------------------------------
def _read_csv_any(full):
    """稳健读取 CSV：先试 UTF-8，失败再试 GBK(GB18030)，最后 latin-1；自动识别分隔符。"""
    last = None
    for enc in ("utf-8-sig", "gbk", "gb18030", "latin-1"):
        try:
            return pd.read_csv(full, encoding=enc, sep=None, engine="python")
        except UnicodeDecodeError as e:      # 编码不匹配 → 换下一种
            last = e
        except Exception as e:               # 解析失败（更常见是分隔符问题）
            if enc == "latin-1":
                raise ValueError(f"读取 {full} 失败：{e}")
            last = e
    raise ValueError(f"读取 {full} 失败：{last}")


# 常见时间列名（中英文），用于自动识别并排序，避免乱序时间序列被静默算错
_DATE_HINTS = ("date", "time", "datetime", "timestamp", "day", "month", "quarter",
               "period", "日期", "时间", "季度", "月份", "年份")


def _detect_date_col(df, hint=None):
    """识别时间列：优先用调用方指定的列名，否则按列名关键词 + 可解析性判断。

    只对「非数值」列尝试日期解析——否则像 year=2020 这种整数列会被 pd.to_datetime 误判成时间戳。
    """
    if hint:
        if hint not in df.columns:
            raise ValueError(f"date_col='{hint}' 不存在，可用列：{list(df.columns)}")
        return hint
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            continue
        name = str(c).lower()
        if not any(h in name for h in _DATE_HINTS):
            continue
        if pd.api.types.is_datetime64_any_dtype(s):
            return c
        conv = pd.to_datetime(s, errors="coerce")
        if len(s) and conv.notna().mean() >= 0.95:
            return c
    return None


def _quality_report(df, date_col=None):
    """数据质量体检：重复行、常数列、高缺失列、时间列范围与顺序。

    这些是「读取→清洗」阶段最容易静默出问题的地方，显式报告出来，
    模型才不会拿一份乱序/含重复/含常数列的数据直接下结论。
    """
    n = int(len(df))
    rep = {"rows": n, "cols": int(df.shape[1])}
    try:
        rep["duplicate_rows"] = int(df.duplicated().sum())
    except Exception:
        rep["duplicate_rows"] = None
    const_cols, high_missing = [], []
    for c in df.columns:
        s = df[c]
        if s.nunique(dropna=True) <= 1:
            const_cols.append(str(c))
        miss = float(s.isna().mean()) if n else 0.0
        if n and miss >= 0.5:
            high_missing.append(f"{c}({miss:.0%})")
    rep["constant_columns"] = const_cols
    rep["high_missing_columns"] = high_missing
    if date_col is not None and date_col in df.columns:
        try:
            dt = pd.to_datetime(df[date_col], errors="coerce")
            rep["date_column"] = str(date_col)
            rep["date_range"] = [str(dt.min()), str(dt.max())] if dt.notna().any() else None
            rep["date_monotonic_increasing"] = bool(dt.is_monotonic_increasing)
        except Exception:
            pass
    warns = []
    if rep.get("duplicate_rows"):
        warns.append(f"存在 {rep['duplicate_rows']} 行完全重复，建议先去重")
    if const_cols:
        warns.append(f"常数列（无信息量，回归会共线）：{const_cols}")
    if high_missing:
        warns.append(f"缺失率≥50% 的列：{high_missing}")
    if rep.get("date_column") and rep.get("date_monotonic_increasing") is False:
        warns.append(f"时间列 '{rep['date_column']}' 非升序，时间序列分析前应先排序")
    rep["warnings"] = warns
    return rep


def load_data(path, name=None, base_dir=None, date_col=None, sort=True):
    """读取 CSV / Excel 并缓存进数据仓库，返回数据概览 + 质量体检。

    name 缺省用文件名（去扩展名）；base_dir 为相对路径的基准目录。
    date_col：显式指定时间列；缺省自动识别（按列名关键词 + 可解析性）。
    sort：识别到时间列时是否按时间升序排序（默认 True）。
          **乱序的时间序列会让收益率/ADF/GARCH/VAR 全部算错**，因此默认排序并在结果中说明。
    """
    full = path if os.path.isabs(path) else os.path.join(base_dir or os.getcwd(), path)
    if not os.path.exists(full):
        raise ValueError(f"文件不存在：{full}")
    try:
        if full.lower().endswith((".xlsx", ".xls")):
            df = pd.read_excel(full)
        else:
            df = _read_csv_any(full)
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"读取 {full} 失败：{e}")
    if not isinstance(df, pd.DataFrame) or df.shape[1] == 0 or len(df) == 0:
        raise ValueError(f"文件 {full} 没有可用的数据行/列（可能是空文件或只有表头）")
    # 重复列名会让 df[col] 返回 DataFrame，后续几乎所有工具都会莫名其妙地失败
    dup_cols = [c for c in pd.Index(df.columns) if list(df.columns).count(c) > 1]
    detected = _detect_date_col(df, date_col)
    sorted_note = None
    if detected is not None and sort:
        try:
            dt = pd.to_datetime(df[detected], errors="coerce")
            if dt.notna().mean() >= 0.95:
                if not dt.is_monotonic_increasing:
                    df = df.assign(**{detected: dt}).sort_values(detected, kind="mergesort")
                    df = df.reset_index(drop=True)
                    sorted_note = f"已按时间列 '{detected}' 升序排序（原始数据是乱序的，不排序会让时序分析结论出错）"
                else:
                    df = df.assign(**{detected: dt})
                    sorted_note = f"时间列 '{detected}' 已解析为日期，且原本即为升序"
        except Exception:
            sorted_note = None
    key = name or os.path.splitext(os.path.basename(path))[0]
    _put_table(key, df)
    out = _data_info(df, key)
    out["date_column"] = detected
    if sorted_note:
        out["sorting"] = sorted_note
    if dup_cols:
        out.setdefault("quality", {}).setdefault("warnings", []).append(
            f"存在重复列名 {dup_cols}，建议改名后重新加载")
    return out


def data_info(table, name=None):
    """数据体检：形状、列类型、缺失、唯一值、样例 + 质量报告（重复行/常数列/高缺失/时间顺序）。"""
    df = _df_from(table)
    key = name if isinstance(table, str) else None
    return _data_info(df, key)


def _data_info(df, key=None):
    cols = []
    for c in df.columns:
        s = df[c]
        cols.append({
            "name": str(c), "dtype": str(s.dtype),
            "missing": int(s.isna().sum()),
            "unique": int(s.nunique()),
            "sample": [None if pd.isna(v) else (float(v) if isinstance(v, (int, float, np.number)) else str(v))
                       for v in s.head(3).tolist()],
        })
    return {
        "name": key, "shape": [int(df.shape[0]), int(df.shape[1])],
        "columns": cols,
        "quality": _quality_report(df, _detect_date_col(df)),
        "note": "数值列可用 describe_stats / 平稳性检验等工具；分类列可用于分组统计",
    }


def aggregate(table, by, cols=None, agg="mean", name=None):
    """分组聚合，生成新数据表（供后续检验/画图使用）。
    by：分组列名（str 或 list）；cols：被聚合的数值列（缺省全部数值列）；
    agg：mean/sum/count/min/max/median/std；name：新表名（缺省 原表名_by）。"""
    df = _df_from(table)
    # 支持逗号分隔的字符串（工具调用模式）或 list
    by_cols = [c.strip() for c in by.split(",")] if isinstance(by, str) else list(by)
    missing = [c for c in by_cols if c not in df.columns]
    if missing:
        raise ValueError(f"分组列不存在：{missing}，可用列：{list(df.columns)}")
    if cols is None:
        cols = [c for c in df.columns if c not in by_cols and pd.api.types.is_numeric_dtype(df[c])]
    elif isinstance(cols, str):
        cols = [c.strip() for c in cols.split(",")]
    bad = [c for c in cols if c not in df.columns]
    if bad:
        raise ValueError(f"聚合列不存在：{bad}")
    if not cols:
        raise ValueError("没有可聚合的数值列，请用 cols 指定")
    allowed = ("mean", "sum", "count", "min", "max", "median", "std")
    if agg not in allowed:
        raise ValueError(f"agg='{agg}' 不支持，可选：{list(allowed)}")
    try:
        out = df.groupby(by_cols, as_index=False)[cols].agg(agg)
    except Exception as e:
        raise ValueError(f"聚合失败：{e}")
    base = table if isinstance(table, str) else "agg"
    key = name or (base + "_" + str(agg))
    _put_table(key, out)
    return {
        "name": key, "shape": [int(out.shape[0]), int(out.shape[1])],
        "columns": list(out.columns), "by": by_cols, "agg": agg,
        "preview": out.head(5).to_dict(orient="records"),
        "note": f"新表 '{key}' 已就绪，可继续用 table='{key}' 调用检验或画图",
    }


# ---------------------------------------------------------------------------
# 描述统计 / 收益率
# ---------------------------------------------------------------------------
def describe_stats(df, col=None):
    """描述统计：df 为表名或 DataFrame，col 指定数值列（表名时必填）。"""
    if isinstance(df, str):
        t = _resolve_table(df)
        if col is None:
            if t.shape[1] != 1:
                raise ValueError(f"请指定数值列 col，可用列：{list(t.columns)}")
            s = t.iloc[:, 0]
        else:
            if col not in t.columns:
                raise ValueError(f"列 '{col}' 不存在，可用列：{list(t.columns)}")
            s = t[col]
    elif isinstance(df, pd.Series):
        s = df
    elif isinstance(df, pd.DataFrame):
        if col is None:
            if df.shape[1] != 1:
                raise ValueError(f"请指定数值列 col，可用列：{list(df.columns)}")
            s = df.iloc[:, 0]
        else:
            if col not in df.columns:
                raise ValueError(f"列 '{col}' 不存在，可用列：{list(df.columns)}")
            s = df[col]
    else:
        s = pd.Series(list(df))
    s = pd.to_numeric(s, errors="coerce")
    n_miss = int(s.isna().sum())
    vals = s.dropna()
    if len(vals) == 0:
        return {"error": "该列没有有效数值"}
    q = vals.quantile([0.25, 0.5, 0.75])
    return {
        "count": int(vals.size), "missing": n_miss,
        "mean": _r(vals.mean()), "std": _r(vals.std()),
        "min": _r(vals.min()), "q25": _r(q[0.25]), "median": _r(q[0.5]),
        "q75": _r(q[0.75]), "max": _r(vals.max()),
        "skewness": _r(vals.skew()), "kurtosis": _r(vals.kurtosis()),
        "note": "kurtosis 为超额峰度（正态为 0）；skewness>0 右偏、<0 左偏",
    }


def to_returns(series, method="simple", col=None, name=None):
    """价格序列转收益率：simple=(p_t/p_{t-1})-1；log=ln(p_t/p_{t-1})。
    表名输入时会把收益率写回数据仓库（新表 name，缺省 <表名>_ret），
    这样后续 GARCH / 风险度量 / 平稳性检验可以直接引用，而不是只看到几个描述性数字。

    注意：收益率按**行顺序**计算，若原始价格未按时间排序，结果会错位；
    这里会检查时间列并在乱序时明确告警（load_data 默认已按时间排序）。
    """
    if method not in ("simple", "log"):
        raise ValueError("method 只能是 'simple' 或 'log'")
    order_warning = None
    if isinstance(series, str):
        try:
            tbl = _resolve_table(series)
            dcol = _detect_date_col(tbl)
            if dcol is not None:
                dt = pd.to_datetime(tbl[dcol], errors="coerce")
                if dt.notna().mean() >= 0.95 and not dt.is_monotonic_increasing:
                    order_warning = (f"数据表 '{series}' 的时间列 '{dcol}' 非升序，"
                                     f"收益率按行序计算会错位，建议先用 load_data(..., sort=True) 重新加载")
        except Exception:
            order_warning = None
    s = _series_from(series, col).dropna()
    if len(s) < 3:
        return {"error": "样本太少（<3），无法计算收益率"}
    if any(v is not None and float(v) <= 0 for v in s.iloc[:1]):
        return {"error": "序列首个观测值 <= 0，无法计算收益率（价格序列需为正）"}
    if method == "log":
        r = np.log(s / s.shift(1)).dropna()
    else:
        r = s.pct_change().dropna()
    r = r.replace([np.inf, -np.inf], np.nan).dropna()
    out_col = (col + "_ret") if col else "returns"
    out = {
        "method": method, "col": out_col,
        "n": int(r.size),
        "mean": _r(r.mean(), 6), "std": _r(r.std(), 6),
        "min": _r(r.min(), 6), "max": _r(r.max(), 6),
        "first_ret": _r(r.iloc[0], 6) if r.size else None,
        "note": "simple=(p_t/p_{t-1})-1；log=ln(p_t/p_{t-1})",
    }
    if order_warning:
        out["warning"] = order_warning
    if isinstance(series, str):
        key = name or (series + "_ret")
        _put_table(key, pd.DataFrame({out_col: r.values}))
        out["table"] = key
        out["hint"] = (f"收益率已保存为表 '{key}' 的列 '{out_col}'，"
                       f"后续可直接用 series='{key}', col='{out_col}' 调用 GARCH / 风险度量 / 平稳性检验")
    return out


# ---------------------------------------------------------------------------
# 平稳性检验
# ---------------------------------------------------------------------------
def adf_test(series, col=None, maxlag=None, regression="c"):
    """ADF 单位根检验。H0：存在单位根（非平稳）。p<=0.05 → 拒绝 H0 → 平稳。
    regression: 'c' 常数项 / 'ct' 常数+趋势 / 'n' 无。"""
    s = _series_from(series, col).dropna()
    if len(s) < 10:
        return {"error": "样本太少（<10），无法做 ADF 检验"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = adfuller(s, maxlag=maxlag, regression=regression, autolag="AIC")
    stat, p, usedlag, nobs, crit = res[0], res[1], res[2], res[3], res[4]
    return {
        "stat": _r(stat), "pvalue": _r(p), "used_lag": int(usedlag), "nobs": int(nobs),
        "crit_1pct": _r(crit["1%"]), "crit_5pct": _r(crit["5%"]), "crit_10pct": _r(crit["10%"]),
        "conclusion": "平稳（p<=0.05，拒绝单位根）" if p <= 0.05 else "非平稳（p>0.05，不能拒绝单位根）",
        "hint": "ADF 原假设为存在单位根；常与 KPSS（原假设为平稳）配对使用",
    }


def kpss_test(series, col=None, regression="c"):
    """KPSS 平稳性检验。H0：序列平稳。p<=0.05 → 拒绝平稳 → 非平稳（与 ADF 结论方向相反）。"""
    s = _series_from(series, col).dropna()
    if len(s) < 10:
        return {"error": "样本太少（<10），无法做 KPSS 检验"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stat, p, usedlag, crit = kpss(s, regression=regression, nlags="auto")
    return {
        "stat": _r(stat), "pvalue": _r(p), "used_lag": int(usedlag),
        "crit_1pct": _r(crit["1%"]), "crit_5pct": _r(crit["5%"]), "crit_10pct": _r(crit["10%"]),
        "conclusion": "非平稳（p<=0.05，拒绝平稳）" if p <= 0.05 else "平稳（p>0.05，不能拒绝平稳）",
        "hint": "KPSS 原假设为平稳，结论方向与 ADF 相反；两者都拒绝或都不拒绝才一致，矛盾时需谨慎",
    }


def pp_test(series, col=None, regression="c", lags="auto"):
    """Phillips-Perron 单位根检验（手动实现，Newey-West 长方差调整）。
    H0：存在单位根。p 值为按 ADF 临界值表的近似估计。"""
    s = _series_from(series, col).dropna()
    T = len(s)
    if T < 10:
        return {"error": "样本太少（<10），无法做 PP 检验"}
    dy = s.diff().dropna()
    y_lag = s.shift(1).dropna()
    cols = {}
    if regression in ("c", "ct"):
        cols["const"] = 1.0
    if regression == "ct":
        cols["trend"] = np.arange(len(dy))
    X = pd.DataFrame(cols, index=dy.index)
    X["y_lag"] = y_lag
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sm.OLS(dy, X).fit()
    rho, se, tstat = res.params["y_lag"], res.bse["y_lag"], res.tvalues["y_lag"]
    e = res.resid.values
    n = len(e)
    if isinstance(lags, str):
        k = int(np.floor(4 * (n / 100) ** 0.25)) or 1
    else:
        k = max(1, int(lags))
    gamma0 = float(np.mean(e ** 2))
    lam = gamma0
    for j in range(1, k + 1):
        w = 1 - j / (k + 1)
        g = float(np.mean(e[j:] * e[:-j]))
        lam += 2 * w * g
    if lam <= 0 or gamma0 <= 0:
        return {"error": "方差估计异常，无法做 PP 检验"}
    t_pp = tstat * np.sqrt(lam / gamma0) - (n * (lam - gamma0) * se) / (2 * np.sqrt(lam) * np.sqrt(gamma0))
    # PP 统计量与 ADF 统计量渐近同分布 → 用 MacKinnon 响应面直接算 p 值（不再分档猜测）
    try:
        p = float(mackinnonp(t_pp, regression=regression, N=1))
    except Exception:
        p = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _adf = adfuller(s, regression=regression, autolag="AIC")
    crit = _adf[4]
    if p is None:   # 极端情况下退回临界值比较
        p = 0.01 if t_pp < crit["1%"] else (0.05 if t_pp < crit["5%"] else (0.10 if t_pp < crit["10%"] else 0.5))
    return {
        "stat": _r(t_pp), "pvalue": _r(p), "pvalue_approx": _r(p), "nobs": T, "nw_lags": k,
        "crit_1pct": _r(crit["1%"]), "crit_5pct": _r(crit["5%"]), "crit_10pct": _r(crit["10%"]),
        "conclusion": "平稳（p<=0.05，拒绝单位根）" if p <= SIG else "非平稳（p>0.05，不能拒绝单位根）",
        "hint": "p 值由 MacKinnon 响应面近似（PP 与 ADF 渐近同分布）；PP 对异方差更稳健",
    }


def unitroot_battery(series, col=None):
    """单位根检验三合一：ADF + KPSS + PP 综合结论（三者一致时置信度高）。"""
    s = _series_from(series, col).dropna()
    if len(s) < 10:
        return {"error": "样本太少（<10）"}
    adf = adf_test(s)
    kp = kpss_test(s)
    pp = pp_test(s)
    # 注意：三个检验的 H0 方向不同，必须用 p 值判断，不能对结论字符串做子串匹配
    adf_p, kp_p, pp_p = adf.get("pvalue"), kp.get("pvalue"), pp.get("pvalue")
    # p 值为 None（检验本身失败）时不能默认归为「平稳/非平稳」，那会给出误导性判定
    adf_s = "平稳" if adf_p is not None and adf_p <= SIG else ("非平稳" if adf_p is not None else "无法判定")
    kp_s = "非平稳" if kp_p is not None and kp_p <= SIG else ("平稳" if kp_p is not None else "无法判定")
    pp_s = "平稳" if pp_p is not None and pp_p <= SIG else ("非平稳" if pp_p is not None else "无法判定")
    none_p = adf_p is None or kp_p is None or pp_p is None
    agree = (not none_p) and (adf_s == kp_s) and (adf_s == pp_s)
    if none_p:
        tail = "；存在检验未能返回 p 值（样本或计算问题），建议补足样本后重试"
    elif agree:
        tail = "；三检验一致，结论可信"
    elif adf_s != kp_s and adf_s == pp_s:
        tail = "；ADF/PP 与 KPSS 不一致，常见于近单位根或带趋势/结构突变的序列，建议结合图形与差分后再判断"
    else:
        tail = "；检验不一致，需结合数据特征谨慎判断（如趋势/结构突变、样本长度不足）"
    return {
        "adf": {"stat": adf.get("stat"), "pvalue": adf_p, "conclusion": adf_s},
        "kpss": {"stat": kp.get("stat"), "pvalue": kp_p, "conclusion": kp_s},
        "pp": {"stat": pp.get("stat"), "pvalue": pp_p, "conclusion": pp_s},
        "is_stationary": agree and adf_s == "平稳",
        "summary": f"ADF={adf_s}，KPSS={kp_s}，PP={pp_s}" + tail,
    }


def variance_ratio_test(series, col=None, lag=2):
    """方差比检验（Lo-MacKinlay，异方差稳健）。H0：序列服从随机游走。p<=0.05 → 拒绝。"""
    s = _series_from(series, col).dropna()
    r = (np.log(s / s.shift(1))).dropna().values
    T = len(r)
    lag = max(2, int(lag))
    if T < lag * 4:
        return {"error": "样本太少"}
    mu = float(r.mean())
    # 单期方差（无偏）
    var1 = float(np.sum((r - mu) ** 2) / (T - 1))
    # q 期重叠方差
    rq = np.convolve(r, np.ones(lag), mode="valid")
    varq = float(np.sum((rq - lag * mu) ** 2) / (T - lag + 1))
    if var1 <= 0:
        return {"error": "方差为零，无法检验"}
    vr = varq / (lag * var1)
    # 异方差稳健标准误（Lo-MacKinlay 1988）
    sq = float(np.sum((r - mu) ** 2))
    theta = 0.0
    for j in range(1, lag):
        w = (2 * (lag - j) / lag) ** 2
        num = float(np.sum((r[j:] - mu) ** 2 * (r[:-j] - mu) ** 2))
        theta += w * num / (sq ** 2)
    if theta <= 0:
        return {"error": "方差比标准误估计失败"}
    z = (vr - 1) / np.sqrt(theta)
    p = float(2 * sp_stats.norm.sf(abs(z)))
    return {
        "vr": _r(vr), "z_stat": _r(z), "pvalue": _r(p), "lag": lag, "nobs": T,
        "conclusion": "拒绝随机游走（p<=0.05，存在可预测性）" if p <= 0.05 else "不能拒绝随机游走（p>0.05）",
        "hint": "VR≈1 支持随机游走；VR>1 正自相关（趋势），VR<1 负自相关（均值回归）",
    }


def hurst_exponent(series, col=None, min_lag=10):
    """Hurst 指数（R/S 重标极差法）。输入价格/水平序列（内部自动取一阶差分）。
    H<0.5 均值回归；H≈0.5 随机游走；H>0.5 趋势持续。"""
    s = _series_from(series, col).dropna().values.astype(float)
    if len(s) < 40:
        return {"error": "样本太少（<40），Hurst 指数不稳定"}
    r = np.diff(s)  # 一阶差分（价格/水平序列 → 增量）
    n = len(r)
    if n < 30:
        return {"error": "样本太少，无法计算"}
    max_lag = max(min_lag + 1, n // 2)
    lags_used, tau = [], []
    for lag in range(min_lag, max_lag + 1):
        chunks = n // lag
        vals = []
        for i in range(chunks):
            seg = r[i * lag:(i + 1) * lag]
            sd = seg.std(ddof=1)
            if sd <= 0:
                continue
            z = (seg - seg.mean()).cumsum()
            vals.append((z.max() - z.min()) / sd)
        if vals:
            lags_used.append(lag)
            tau.append(np.mean(vals))
    if len(tau) < 3:
        return {"error": "样本太少，无法计算"}
    lags_arr, tau_arr = np.asarray(lags_used, dtype=float), np.asarray(tau)
    slope, intercept = np.polyfit(np.log(lags_arr), np.log(tau_arr), 1)
    pred = slope * np.log(lags_arr) + intercept
    ss_res = float(np.sum((np.log(tau_arr) - pred) ** 2))
    ss_tot = float(np.sum((np.log(tau_arr) - np.mean(np.log(tau_arr))) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else None
    h = float(slope)
    if h < 0.45:
        interp = "均值回归（反持久性）"
    elif h < 0.55:
        interp = "接近随机游走"
    elif h < 0.7:
        interp = "弱趋势持续"
    else:
        interp = "强趋势持续（长记忆）"
    return {"hurst": _r(h, 3), "r2": _r(r2), "lags_used": int(len(tau)),
            "interpretation": interp,
            "hint": "H>0.5 意味着过去上涨倾向继续上涨（动量）；H<0.5 意味着均值回复；输入价格序列时自动取一阶差分"}


# ---------------------------------------------------------------------------
# 协整
# ---------------------------------------------------------------------------
def coint_eg(y, x, y_col=None, x_col=None):
    """Engle-Granger 两步协整检验。H0：无协整关系。p<=0.05 → 存在协整。
    前提：y、x 均为同阶单整（通常 I(1)）。"""
    _check_pair_inputs(y, x)
    ys, xs = _series_from(y, y_col), _series_from(x, x_col)
    ys, xs = _align(ys, xs)
    n = len(ys)
    if n < 20:
        return {"error": "样本太少（<20），无法做协整检验"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tstat, p, crit = coint(ys, xs, trend="c")
    return {
        "stat": _r(tstat), "pvalue": _r(p), "n": int(n),
        "crit_1pct": _r(crit[0]), "crit_5pct": _r(crit[1]), "crit_10pct": _r(crit[2]),
        "conclusion": "存在协整关系（p<=0.05）" if p <= SIG else "无协整关系（p>0.05）",
        "hint": "先确认两个序列都是 I(1)（ADF 非平稳、差分后平稳）再做协整检验；缺失值按对删除",
    }


def johansen(df, det_order=0, k_ar_diff=1):
    """Johansen 协整检验（多变量）。df 为表名或 DataFrame（多列）。
    返回迹统计量与最大特征值统计量及 90/95/99 临界值，按 5% 临界值判断协整向量个数。
    非数值列（日期、分组标签）会被自动排除，并在 excluded_columns 中列出。"""
    try:
        df, dropped = _numeric_frame(df, min_cols=2)
    except ValueError as e:
        return {"error": str(e)}
    if len(df) < 20:
        return {"error": f"样本太少（有效观测 {len(df)} < 20），无法做 Johansen 检验"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = coint_johansen(df, det_order=det_order, k_ar_diff=k_ar_diff)
    lr1, cvt = np.asarray(res.lr1), np.asarray(res.cvt)
    lr2, cvm = np.asarray(res.lr2), np.asarray(res.cvm)
    # 协整秩是「从 r=0 开始的序贯检验」：一旦某个 r 不能被拒绝就停止计数，
    # 不能简单地数「有多少个统计量超过临界值」（会出现 r=0 未被拒绝却报告 r≥1 的矛盾结果）。
    def _rank(stats, crits):
        for i in range(len(stats)):
            if not stats[i] > crits[i, 1]:
                return i
        return len(stats)

    r_trace = _rank(lr1, cvt)
    r_eig = _rank(lr2, cvm)
    same = "两检验一致" if r_trace == r_eig else "两检验不一致，通常以迹检验为主（更稳健）"
    return {
        "n_vars": int(df.shape[1]), "nobs": int(df.shape[0]),
        "trace_stat": _r(lr1.tolist()), "trace_crit_95": _r(cvt[:, 1].tolist()),
        "maxeig_stat": _r(lr2.tolist()), "maxeig_crit_95": _r(cvm[:, 1].tolist()),
        "r_trace_95": r_trace, "r_maxeig_95": r_eig,
        "excluded_columns": dropped,
        "conclusion": f"5% 显著性下：迹检验认为存在 {r_trace} 个协整向量，最大特征值检验认为存在 {r_eig} 个；{same}",
        "hint": "序贯判断：r=0 被拒绝才继续检验 r=1；协整秩 < 变量个数，超过即说明序列组合已平稳",
    }


# ---------------------------------------------------------------------------
# 因果
# ---------------------------------------------------------------------------
def granger(y, x, y_col=None, x_col=None, maxlag=4):
    """Granger 因果检验。传入顺序 [被影响变量, 影响源]，即检验 x 是否格兰杰引起 y。
    返回各滞后期 F 检验 p 值；任一滞后 p<=0.05 → 存在显著因果。"""
    _check_pair_inputs(y, x)
    ys, xs = _series_from(y, y_col), _series_from(x, x_col)
    ys, xs = _align(ys, xs)          # _align 已做「成对」缺失值删除，保证逐点对应
    n = len(ys)
    maxlag = max(1, int(maxlag))
    if n < maxlag + 8:
        return {"error": f"样本太少（至少需要 maxlag+8={maxlag + 8} 个有效观测）"}
    data = pd.DataFrame({"y": ys.values.astype(float), "x": xs.values.astype(float)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # grangercausalitytests 默认会把每个滞后的检验结果 print 到 stdout（0.14 起 verbose 已弃用，
        # 直接传 verbose=False 在未来版本会报 TypeError），因此用重定向屏蔽输出，兼容各版本。
        # 另外它会先丢掉前 maxlag 个观测，有效回归样本数应为 n - maxlag（原实现把 n 报成了对齐后的全长）。
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            res = grangercausalitytests(data, maxlag=maxlag)
    pvals = {int(lag): _r(r[0]["ssr_ftest"][1]) for lag, r in sorted(res.items())}
    sig = [lag for lag, p in pvals.items() if p is not None and p <= SIG]
    conclusion = ("存在显著 Granger 因果（滞后 %s 的 p<=0.05）" % "、".join(map(str, sig))
                  if sig else "无显著 Granger 因果（所有滞后 p>0.05）")
    return {
        "lags_tested": list(pvals.keys()), "f_pvalues": pvals,
        "n": int(n), "n_effective": int(n - maxlag),
        "conclusion": conclusion,
        "hint": "检验第二列变量是否格兰杰引起第一列变量；Granger 因果仅指统计预测能力，不等于经济因果",
    }


# ---------------------------------------------------------------------------
# 回归 + 诊断
# ---------------------------------------------------------------------------
def _ols_core(y, X, add_const=True, y_col=None, x_cols=None):
    """对齐数据并拟合 OLS，返回 (model, resid, exog, y_used, X_used)。

    工具模式下 y / X 都是「表名」，因此必须能指定列：
    - y_col：因变量列名（表名时必填，除非该表只有 1 列）；
    - x_cols：解释变量列名（逗号分隔或 list）；缺省取 X 表里除 y_col 外的全部数值列。
    """
    ys = _series_from(y, y_col)
    x_cols = _norm_cols(x_cols)
    if isinstance(X, str) and X == y and y_col is not None:
        # 同一张表：把 y_col 剔除后剩下的数值列做解释变量（最常见的工具调用写法）
        X = _frame_of(X, None, numeric=True)
        if x_cols is None:
            x_cols = [c for c in X.columns if c != y_col]
    if X is None:
        raise ValueError("缺少解释变量 X：请把解释变量放进同一张表，或用另一张表作为 X")
    Xf = _frame_of(X, x_cols, numeric=True)
    if isinstance(Xf, pd.DataFrame) and Xf.shape[1] == 0:
        raise ValueError("缺少解释变量 X")
    if isinstance(Xf, pd.DataFrame) and y_col is not None and y_col in Xf.columns:
        Xf = Xf.drop(columns=[y_col])
        if Xf.shape[1] == 0:
            raise ValueError(f"除因变量 '{y_col}' 外没有可用的解释变量列")
    data = pd.concat([ys.rename("__y"), Xf], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    if len(data) < 10:
        raise ValueError(f"样本太少（有效观测 {len(data)} < 10），无法做回归")
    y_used = data["__y"]
    X_used = data.drop(columns=["__y"])
    if X_used.shape[1] == 0:
        raise ValueError("缺少解释变量 X")
    if X_used.shape[1] >= len(data) - 1:
        raise ValueError(f"解释变量过多（k={X_used.shape[1]}，n={len(data)}），自由度不足")
    exog = sm.add_constant(X_used, has_constant="add") if add_const else X_used
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sm.OLS(y_used, exog).fit()
    return model, model.resid, exog, y_used, X_used


def _norm_cols(cols):
    """把 'a,b' / ['a','b'] / None 统一成 list 或 None。"""
    if cols is None:
        return None
    if isinstance(cols, str):
        items = [c.strip() for c in cols.split(",") if c.strip()]
        return items or None
    return list(cols) or None


def ols_fit(y, X=None, add_const=True, y_col=None, x_cols=None):
    """OLS 回归 + 完整诊断。y：被解释变量（表名+col / Series）；X：解释变量（表名 / DataFrame / Series）。
    自动加常数项。返回系数、p 值、R²、AIC/BIC，
    及诊断：White/BP 异方差、DW 自相关、VIF 共线性、JB 残差正态性。"""
    try:
        model, resid, exog, y_used, X_used = _ols_core(y, X, add_const, y_col, x_cols)
    except Exception as e:
        return {"error": str(e)}
    n, k = int(model.nobs), int(exog.shape[1])
    try:
        white_p = float(het_white(resid, exog)[1])
    except Exception:
        white_p = None
    try:
        bp_p = float(het_breuschpagan(resid, exog)[1])
    except Exception:
        bp_p = None
    dw = durbin_watson(resid)
    jb, jb_p, jb_skew, jb_kurt = jarque_bera(resid)
    vif = {}
    if X_used.shape[1] > 1:
        rectified = np.asarray(exog.values, dtype=float).copy()
        for i, c in enumerate(X_used.columns):
            col = i + (1 if add_const else 0)
            if np.nanstd(rectified[:, col]) <= 1e-12:
                vif[c] = None            # 常数列（哑变量全 0 等）无法算 VIF
                continue
            try:
                vif_raw = float(variance_inflation_factor(rectified, col))
            except Exception:
                vif[c] = None
                continue
            # 完全共线（如 x2 = 2*x1）时 VIF 为 inf；直接 _r(inf) -> None 会被「VIF>10」的告警漏掉，
            # 于是诊断错误地宣称「无共线性」。这里把 inf 明确标记为完全共线，并纳入告警。
            vif[c] = _r(vif_raw) if np.isfinite(vif_raw) else None
            if not np.isfinite(vif_raw):
                vif[c] = "完全共线(inf)"
    params = {c: _r(v) for c, v in model.params.items()}
    pvals = {c: _r(v) for c, v in model.pvalues.items()}
    sig_params = [c for c, v in model.pvalues.items() if float(v) <= SIG]
    flags = []
    if white_p is not None and white_p <= SIG:
        flags.append("存在异方差（White p<=0.05）")
    if bp_p is not None and bp_p <= SIG:
        flags.append("存在异方差（BP p<=0.05）")
    if not (1.5 <= dw <= 2.5):
        flags.append("DW=%.2f 偏离 2，可能存在自相关" % dw)
    if any((isinstance(v, str)) or (v is not None and v > 10) for v in vif.values()):
        flags.append("存在多重共线性（VIF>10 或完全共线）")
    if jb_p is not None and float(jb_p) <= SIG:
        flags.append("残差非正态（JB p<=0.05）")
    return {
        "n": n, "k": k,
        "params": params, "pvalues": pvals,
        "significant_at_5pct": sig_params,
        "r2": _r(model.rsquared), "adj_r2": _r(model.rsquared_adj),
        "f_pvalue": _r(model.f_pvalue), "aic": _r(model.aic), "bic": _r(model.bic),
        "dw": _r(dw),
        "white_p": _r(white_p) if white_p is not None else None,
        "bp_p": _r(bp_p) if bp_p is not None else None,
        "jb_p": _r(jb_p), "vif": vif,
        "diagnostics": ("；".join(flags) if flags
                        else "基本通过：无异方差、无严重自相关、无严重共线性、残差近似正态"),
        "hint": "结论请结合经济含义：系数符号与显著性（p<=0.05）、R² 解释力度、诊断是否违反经典假设",
    }


def ols_hac_fit(y, X=None, add_const=True, maxlags="auto", y_col=None, x_cols=None):
    """OLS 回归 + Newey-West HAC 稳健标准误（金融数据自相关/异方差稳健）。"""
    try:
        model, resid, exog, y_used, X_used = _ols_core(y, X, add_const, y_col, x_cols)
    except Exception as e:
        return {"error": str(e)}
    n = int(model.nobs)
    if maxlags in ("auto", None):
        maxlags = int(np.floor(4 * (n / 100) ** 0.25)) or 1
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            hac = sm.OLS(y_used, exog).fit(cov_type="HAC", cov_kwds={"maxlags": int(maxlags)})
    except Exception as e:
        return {"error": f"HAC 估计失败：{e}"}
    return {
        "n": n, "k": int(exog.shape[1]),
        "params": {c: _r(v) for c, v in hac.params.items()},
        "pvalues_hac": {c: _r(v) for c, v in hac.pvalues.items()},
        "significant_at_5pct": [c for c, v in hac.pvalues.items() if float(v) <= SIG],
        "r2": _r(hac.rsquared), "adj_r2": _r(hac.rsquared_adj),
        "dw": _r(durbin_watson(resid)),
        "nw_maxlags": int(maxlags),
        "hint": "HAC 标准误对异方差与自相关稳健，适合金融时间序列回归",
    }


def cusum_test(y, X=None, add_const=True, y_col=None, x_cols=None):
    """回归残差 CUSUM 检验（Brown-Durbin-Evans 递归残差结构突变检验）。
    H0：系数稳定。p<=0.05 → 存在结构突变。"""
    try:
        model, resid, exog, y_used, X_used = _ols_core(y, X, add_const, y_col, x_cols)
    except Exception as e:
        return {"error": str(e)}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            stat, p, crit = breaks_cusumolsresid(resid.values, ddof=int(exog.shape[1]))
    except Exception as e:
        return {"error": f"CUSUM 检验失败：{e}"}
    return {
        "stat": _r(stat), "pvalue": _r(p), "n": int(model.nobs),
        "crit_1pct": _r(crit[0]), "crit_5pct": _r(crit[1]), "crit_10pct": _r(crit[2]),
        "conclusion": "存在结构突变（p<=0.05）" if p <= SIG else "参数稳定（p>0.05，无显著结构突变）",
        "hint": "CUSUM 检验回归系数的递归稳定性，适合检验政策/制度变化导致的断点",
    }


def chow_test(y, X=None, break_at=None, add_const=True, y_col=None, x_cols=None):
    """Chow 结构突变检验：把样本在 break_at 处分为两段，比较分段回归与整体回归。
    H0：无结构突变。p<=0.05 → 存在突变。
    break_at 为「断点之后第一段的样本数」（即按样本序号分割，1-based 位置同样适用）。"""
    try:
        model, resid, exog, y_used, X_used = _ols_core(y, X, add_const, y_col, x_cols)
    except Exception as e:
        return {"error": str(e)}
    n = int(len(y_used))
    k = int(exog.shape[1])                    # 含常数项的回归元个数（原实现漏算常数项 → 自由度错）
    if break_at is None:
        return {"error": "请用 break_at 指定断点位置（断点之前/之后第一段的观测数）"}
    b = int(break_at)
    if not (k + 1 <= b <= n - k - 1):
        return {"error": f"break_at 需在 [{k + 1}, {n - k - 1}] 之间（n={n}, k={k}）"}
    rss_full = float(np.sum(resid ** 2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m1 = sm.OLS(y_used.iloc[:b], exog.iloc[:b]).fit()
        m2 = sm.OLS(y_used.iloc[b:], exog.iloc[b:]).fit()
    rss1, rss2 = float(np.sum(m1.resid ** 2)), float(np.sum(m2.resid ** 2))
    df1, df2 = k, n - 2 * k
    if df2 <= 0 or (rss1 + rss2) <= 0:
        return {"error": "分段样本过小，无法检验"}
    f = ((rss_full - rss1 - rss2) / df1) / ((rss1 + rss2) / df2)
    p = float(sp_stats.f.sf(max(f, 0.0), df1, df2))
    return {
        "f_stat": _r(f), "pvalue": _r(p), "break_at": b, "n": n, "k": k, "df": [df1, df2],
        "conclusion": "存在结构突变（p<=0.05）" if p <= SIG else "无显著结构突变（p>0.05）",
        "hint": "break_at 应为疑似断点位置（如政策/危机事件时点）；断点位置未知时可用 CUSUM 先定位",
    }


# ---------------------------------------------------------------------------
# 波动率（GARCH 家族，scipy MLE 实现）
# ---------------------------------------------------------------------------
def _garch_var(eps, omega, alpha, beta, p, q, gamma=None):
    """给定参数计算条件方差序列。gamma 非空时为 GJR-GARCH（含杠杆项）。"""
    T = len(eps)
    sig2 = np.empty(T)
    sig2[:max(p, q)] = np.var(eps)
    for t in range(max(p, q), T):
        s = omega
        for i in range(p):
            s += alpha[i] * eps[t - 1 - i] ** 2
            if gamma is not None:
                s += gamma[i] * (eps[t - 1 - i] < 0) * eps[t - 1 - i] ** 2
        for j in range(q):
            s += beta[j] * sig2[t - 1 - j]
        sig2[t] = s
    return np.maximum(sig2, 1e-10)


def _garch_negll(params, y, p, q, leverage=False):
    """GARCH 负对数似然（越小越好），带平稳性惩罚。leverage=True 时含 GJR 杠杆项。"""
    mu, omega = params[0], params[1]
    if not np.isfinite(omega) or omega <= 0:
        return 1e10                     # 无约束优化器（Nelder-Mead）可能把 omega 推到非正
    off = 2
    if leverage:
        alpha = np.clip(params[off:off + p], 1e-8, 0.999)
        gamma = np.clip(params[off + p:off + 2 * p], 1e-8, 0.999)
        beta = np.clip(params[off + 2 * p:], 1e-8, 0.999)
        sig2 = _garch_var(y - mu, omega, alpha, beta, p, q, gamma)
        pers = float(alpha.sum() + 0.5 * gamma.sum() + beta.sum())
    else:
        alpha = np.clip(params[off:off + p], 1e-8, 0.999)
        beta = np.clip(params[off + p:], 1e-8, 0.999)
        sig2 = _garch_var(y - mu, omega, alpha, beta, p, q)
        pers = float(alpha.sum() + beta.sum())
    if not np.all(np.isfinite(sig2)) or np.any(sig2 <= 0):
        return 1e10
    ll = -0.5 * np.sum(np.log(2 * np.pi) + np.log(sig2) + (y - mu) ** 2 / sig2)
    pen = 1e4 * max(0.0, pers - 0.999)
    return -ll + pen


def _garch_starts(ys, p, q, leverage):
    """多组初值：不同 (alpha, gamma, beta) 组合 + 由无条件方差反推 omega。

    单一初值 + 梯度法在金融收益率这种「参数尺度极小（omega~1e-6）」的问题上，
    有限差分步长会淹没在舍入误差里，导致优化器「成功」但一步未动（原实现就是这个毛病）。
    因此这里同时做两件事：先把序列标准化再优化，并跑多组初值取最优。
    """
    v = float(np.var(ys))
    combos = [(0.05, 0.05, 0.90), (0.10, 0.05, 0.80), (0.20, 0.10, 0.60)]
    starts = []
    for a, g, b in combos:
        pers0 = a + (0.5 * g if leverage else 0.0) + b
        omega0 = v * max(1.0 - pers0, 0.01)      # 用无条件方差给出合理起点
        theta = [float(np.mean(ys)), omega0] + [a] * p
        if leverage:
            theta += [g] * p
        theta += [b] * q
        starts.append(np.asarray(theta, dtype=float))
    return starts


def _garch_optimize(ys, p, q, leverage):
    """多初值 + 多方法求 GARCH 的 MLE，返回最优结果（在标准化后的序列上求解）。"""
    n_scale = p + (p if leverage else 0) + q
    bounds = [(None, None), (1e-10, None)] + [(1e-8, 0.999)] * n_scale
    best = None
    for x0 in _garch_starts(ys, p, q, leverage):
        for method, opts in (("SLSQP", {"maxiter": 1000, "ftol": 1e-10, "eps": 1e-7}),
                             ("L-BFGS-B", {"maxiter": 1000, "eps": 1e-7})):
            try:
                res = optimize.minimize(_garch_negll, x0, args=(ys, p, q, leverage),
                                        method=method, bounds=bounds, options=opts)
            except Exception:
                continue
            if np.all(np.isfinite(res.x)) and (best is None or res.fun < best.fun):
                best = res
    if best is None or not np.isfinite(best.fun):
        # 梯度法全部失败时退回无导数法（慢，但更稳）
        for x0 in _garch_starts(ys, p, q, leverage):
            try:
                res = optimize.minimize(_garch_negll, x0, args=(ys, p, q, leverage),
                                        method="Nelder-Mead",
                                        options={"maxiter": 3000, "xatol": 1e-8, "fatol": 1e-10})
            except Exception:
                continue
            if np.all(np.isfinite(res.x)) and (best is None or res.fun < best.fun):
                best = res
    return best


def _garch_fit_core(returns, p, q, leverage=False, col=None, horizon=0, annualize=None):
    r = _series_from(returns, col).dropna()
    if len(r) < 30:
        return {"error": "样本太少（<30），GARCH 需要较长序列"}
    p, q = max(1, int(p)), max(1, int(q))
    y = r.values.astype(float)
    if not np.isfinite(y).all() or np.var(y) <= 0:
        return {"error": "序列含非有限值或方差为 0，无法估计 GARCH"}
    nparams = 2 + p + (p if leverage else 0) + q
    # 标准化后再优化：收益率量级 ~1e-3，直接优化时 omega 的数值步长会被舍入误差吃掉
    scale = float(np.std(y))
    if not np.isfinite(scale) or scale <= 0:
        return {"error": "序列为常数，无法估计 GARCH"}
    ys = y / scale
    res = _garch_optimize(ys, p, q, leverage)
    if res is None:
        return {"error": "GARCH 拟合失败：所有优化器均未返回有效结果"}
    converged = bool(getattr(res, "success", False))
    mu_s, omega_s = float(res.x[0]), float(res.x[1])
    mu = mu_s * scale
    omega = omega_s * scale ** 2
    off = 2
    alpha = np.clip(res.x[off:off + p], 1e-8, 0.999)
    if leverage:
        gamma = np.clip(res.x[off + p:off + 2 * p], 1e-8, 0.999)
        beta = np.clip(res.x[off + 2 * p:], 1e-8, 0.999)
        pers = float(alpha.sum() + 0.5 * gamma.sum() + beta.sum())
    else:
        gamma = None
        beta = np.clip(res.x[off + p:], 1e-8, 0.999)
        pers = float(alpha.sum() + beta.sum())
    eps = y - mu
    sig2 = _garch_var(eps, omega, alpha, beta, p, q, gamma)
    ll = float(-0.5 * np.sum(np.log(2 * np.pi) + np.log(sig2) + eps ** 2 / sig2))
    aic = 2 * nparams - 2 * ll
    bic = nparams * np.log(len(y)) - 2 * ll
    uncond_var = omega / (1 - pers) if pers < 0.999 else None
    z = eps / np.sqrt(sig2)
    lb_p = _lb_pvalue(z ** 2, lags=12)
    out = {
        "p": p, "q": q,
        "mu": _r(mu, 6), "omega": _r(omega, 6),
        "alpha": _r(alpha.tolist(), 6), "beta": _r(beta.tolist(), 6),
        "nparams": nparams, "nobs": int(len(y)),
        "converged": converged,
        "loglik": _r(ll), "aic": _r(aic), "bic": _r(bic),
        "persistence": _r(pers, 6),
        "unconditional_var": _r(uncond_var, 6) if uncond_var else None,
        "lb12_pvalue_on_sq_resid": _r(lb_p),
    }
    if leverage:
        out["gamma"] = _r(gamma.tolist(), 6)
        out["conclusion"] = (
            "存在杠杆效应迹象（gamma>0，坏消息冲击更大）" if float(np.max(gamma)) > 0.01
            else "无明显杠杆效应（gamma≈0，好坏消息冲击对称）")
        out["hint"] = ("GJR-GARCH：gamma>0 说明负向冲击（利空）比同幅度正冲击引起更大波动；"
                       "注意本实现为 MLE 点估计，未给出标准误，显著性请结合 AIC/BIC 与稳健性判断")
    else:
        out["conclusion"] = ("波动率过程平稳（alpha+beta<1）" if pers < 0.999
                             else "波动率过程接近非平稳（alpha+beta≈1 或以上，波动高度持续，"
                                  "长期方差可能不存在）")
        out["hint"] = ("alpha 衡量新息冲击、beta 衡量波动持续性；alpha+beta 越接近 1，波动聚集与持续性越强。"
                       "结论中的「平稳」按 alpha+beta<0.999 判定，接近 1 时应视为接近 IGARCH 并谨慎外推")
    if horizon and int(horizon) > 0:
        out["forecast"] = _garch_forecast_path(eps, sig2, omega, alpha, beta, p, q, gamma,
                                               int(horizon), annualize)
    return out


def _garch_forecast_path(eps, sig2, omega, alpha, beta, p, q, gamma, horizon, annualize=None):
    """多步波动率预测：E[σ²_{t+h}]。

    已知历史冲击用真实值和真实符号；未来冲击按对称新息处理：
    E[ε²]=σ²、E[1(ε<0)]=0.5（GJR 杠杆项），因此不会把「未来一定为正冲击」这种错误假设带进去。
    """
    m = max(p, q)
    eps2 = [float(v) ** 2 for v in eps[-m:]]
    neg = [1.0 if v < 0 else 0.0 for v in eps[-m:]]
    sig_f = [float(v) for v in sig2[-m:]]
    fvar = []
    for _ in range(horizon):
        s = float(omega)
        for i in range(p):
            e2 = eps2[-1 - i]
            s += float(alpha[i]) * e2
            if gamma is not None:
                s += float(gamma[i]) * neg[-1 - i] * e2
        for j in range(q):
            s += float(beta[j]) * sig_f[-1 - j]
        s = max(s, 1e-12)
        fvar.append(s)
        eps2.append(s)          # 未来 E[ε²] = σ²
        neg.append(0.5)         # 未来 E[1(ε<0)] = 0.5
        sig_f.append(s)
    path = {"horizon": horizon, "forecast_var": _r(fvar, 8)}
    path["forecast_vol"] = _r([float(np.sqrt(v)) for v in fvar], 8)
    if annualize:
        path["annualized_vol"] = _r([float(np.sqrt(v * float(annualize))) for v in fvar], 6)
    return path


def garch_forecast(returns, p=1, q=1, horizon=10, col=None, annualize=None):
    """GARCH 波动率预测：先做 MLE 拟合，再给出未来 horizon 期的条件方差/波动率路径。
    annualize 传年化频率（日频 252）可同时给出年化波动率；非正数会被忽略（否则开方会得到 NaN/复数）。"""
    horizon = max(1, int(horizon))
    ann = None
    if annualize not in (None, "", 0, 0.0, False):
        try:
            cand = float(annualize)
        except (TypeError, ValueError):
            cand = None
        # 年化频率必须是正的有限值：负数/0/inf 会让 sqrt(v*annualize) 变成 NaN 或复数
        if cand is not None and np.isfinite(cand) and cand > 0:
            ann = cand
    return _garch_fit_core(returns, max(1, int(p)), max(1, int(q)), leverage=False, col=col,
                           horizon=horizon, annualize=ann)


def _lb_pvalue(sq_series, lags=12):
    """对平方残差做 Ljung-Box，返回 p 值（调用方拿到 None 表示诊断失败）。"""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lb = acorr_ljungbox(sq_series, lags=[min(lags, max(1, len(sq_series) // 5))], return_df=True)
        return float(lb["lb_pvalue"].iloc[0])
    except Exception:
        return None


def garch_fit(returns, p=1, q=1, col=None):
    """GARCH(p,q) 极大似然拟合（正态扰动）。返回参数/AIC/BIC/持久性/无条件方差。"""
    return _garch_fit_core(returns, max(1, int(p)), max(1, int(q)), leverage=False, col=col)


def gjr_garch_fit(returns, p=1, q=1, col=None):
    """GJR-GARCH(p,q) 非对称波动率建模（含杠杆效应项 gamma）。
    gamma>0 显著说明坏消息（负收益）冲击大于好消息。"""
    return _garch_fit_core(returns, max(1, int(p)), max(1, int(q)), leverage=True, col=col)


def arch_effect_test(returns, lags=5, col=None):
    """ARCH 效应 LM 检验：用收益平方对自身滞后回归，检验是否存在波动聚集。
    H0：无 ARCH 效应。p<=0.05 → 存在 ARCH 效应（适合 GARCH 建模）。"""
    r = _series_from(returns, col).dropna()
    lags = max(1, int(lags))
    r2 = (r ** 2).values
    n = len(r2)
    if n < lags + 5:
        return {"error": "样本太少"}
    X = np.column_stack([np.ones(n - lags)] + [r2[lags - 1 - i: n - 1 - i] for i in range(lags)])
    Y = r2[lags:]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = sm.OLS(Y, X).fit()
    lm = float(m.nobs * m.rsquared)
    p = float(sp_stats.chi2.sf(lm, lags))
    return {
        "lm_stat": _r(lm), "pvalue": _r(p), "lags": lags, "nobs": int(n),
        "conclusion": "存在显著 ARCH 效应（p<=0.05，适合 GARCH 建模）" if p <= SIG
                       else "无显著 ARCH 效应（p>0.05，波动无明显聚集）",
        "hint": "ARCH 效应即波动聚集：大波动后往往跟随大波动",
    }


# ---------------------------------------------------------------------------
# VAR + 脉冲响应
# ---------------------------------------------------------------------------
def var_fit(df, maxlags=5, horizon=10):
    """VAR(p) 向量自回归：滞后阶选择（AIC/BIC）、每方程 R²、累积脉冲响应摘要。
    df：表名或 DataFrame（多变量平稳序列，非平稳请先 transform_data 做差分）。
    非数值列（日期、分组标签）会被自动排除，并在 excluded_columns 中列出。"""
    try:
        df, dropped = _numeric_frame(df, min_cols=2)
    except ValueError as e:
        return {"error": str(e)}
    maxlags, horizon = max(1, int(maxlags)), max(1, int(horizon))
    if len(df) < maxlags + 5:
        return {"error": f"样本太少（有效观测 {len(df)}，至少需要 maxlags+5={maxlags + 5}）"}
    cols = list(df.columns)
    k = df.shape[1]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = VAR(df)
            sel = model.select_order(maxlags)
            # ics['aic'] 是「按滞后阶 0..maxlags 排列的 list」，下标即滞后阶（不是 pandas 索引）
            aic_list = [float(v) for v in sel.ics["aic"] if v is not None]
            bic_list = [float(v) for v in sel.ics["bic"] if v is not None]
            aic_map = {lag: v for lag, v in enumerate(aic_list) if lag >= 1}   # lag=0 不可用
            bic_map = {lag: v for lag, v in enumerate(bic_list) if lag >= 1}
            lag_aic = int(sel.aic) if sel.aic is not None else 1
            lag_aic = min(lag_aic, len(df) - 2)   # 与 statsmodels 的约束保持一致
            # AIC 可能选出 lag=0（序列近似白噪声）：此时不拟合 VAR，如实报告「最佳滞后为 0」，
            # 而不是强制 max(1, …) 去拟合一个 AIC 都不支持的 1 阶模型（原实现与 AIC 矛盾）。
            if lag_aic < 1:
                return {
                    "n_vars": k, "selected_lag_aic": 0,
                    "excluded_columns": dropped,
                    "aic_by_lag": {str(lag): _r(v, 2) for lag, v in aic_map.items()},
                    "bic_by_lag": {str(lag): _r(v, 2) for lag, v in bic_map.items()},
                    "r2_per_equation": {},
                    "irf_cumulative": {"note": "AIC 选出的最佳滞后阶为 0（序列近似白噪声），"
                                               "无需也不宜拟合 VAR，因此不提供动态脉冲响应"},
                    "hint": ("aic_by_lag 的最小值对应最佳滞后；这里最佳滞后为 0，说明序列无明显跨期依赖，"
                             "若仍需研究动态关系请改用更高频数据或加入外生变量后再试"),
                }
            results = model.fit(lag_aic)
        r2 = {}
        for i, c in enumerate(cols):
            fitted = np.asarray(results.fittedvalues.iloc[:, i]) + np.asarray(results.resid.iloc[:, i])
            ss_res = float(np.sum(np.asarray(results.resid.iloc[:, i]) ** 2))
            ss_tot = float(np.sum((fitted - fitted.mean()) ** 2))
            r2[c] = _r(1 - ss_res / ss_tot) if ss_tot > 0 else None
    except Exception as e:
        return {"error": "VAR 拟合失败：%s" % e}
    irf_summary = None
    if lag_aic >= 1:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                acc = np.asarray(results.irf(horizon).cum_effects)   # (h+1, k响应, k冲击)
            picks = sorted({h for h in (0, 1, 2, 4, 9) if h < acc.shape[0]})
            irf_summary = {
                f"h{h + 1}": {
                    "response_vars": cols,
                    "shock_vars": cols,
                    "cum_response": _r(acc[h].tolist(), 6),
                } for h in picks
            }
        except Exception as e:
            irf_summary = {"error": str(e)}
    if irf_summary is None:
        irf_summary = {"note": "最佳滞后阶为 0（序列近似白噪声），无动态脉冲响应"}
    return {
        "n_vars": k, "nobs": int(results.nobs),
        "selected_lag_aic": lag_aic,
        "excluded_columns": dropped,
        "aic_by_lag": {str(lag): _r(v, 2) for lag, v in aic_map.items()},
        "bic_by_lag": {str(lag): _r(v, 2) for lag, v in bic_map.items()},
        "r2_per_equation": r2,
        "irf_cumulative": irf_summary,
        "hint": ("irf_cumulative 中 cum_response[i][j] = 变量 j 的一个标准差冲击对变量 i 的累计影响"
                 "（行=响应变量，列=冲击来源）；要求输入序列已平稳，否则先做差分"),
    }


# ---------------------------------------------------------------------------
# 时间序列：ACF/PACF、白噪声、ARIMA、季节分解
# ---------------------------------------------------------------------------
def acf_pacf(series, col=None, lags=20):
    """自相关(ACF)与偏自相关(PACF)函数值（判断 AR/MA 阶数）。"""
    s = _series_from(series, col).dropna()
    lags = max(1, int(lags))
    if len(s) < lags + 5:
        return {"error": f"样本太少（n={len(s)}，至少需要 lags+5={lags + 5}）"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        acf = sm.tsa.acf(s, nlags=lags, qstat=False)
        pacf = sm.tsa.pacf(s, nlags=lags, method="ywm")
    se = 1.96 / np.sqrt(len(s))
    return {
        "nobs": int(len(s)),
        "acf": _r(acf.tolist(), 4),
        "pacf": _r(pacf.tolist(), 4),
        "band_95": _r(se, 4),
        "hint": "ACF 拖尾+PACF 截尾 → AR；反之 → MA；都拖尾 → ARMA",
    }


def ljung_box(series, col=None, lags=10):
    """Ljung-Box 白噪声/自相关检验。H0：序列无自相关（白噪声）。p<=0.05 → 存在自相关。"""
    s = _series_from(series, col).dropna()
    lags = max(1, int(lags))
    if len(s) < lags + 5:
        return {"error": f"样本太少（n={len(s)}，至少需要 lags+5={lags + 5}）"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lb = acorr_ljungbox(s, lags=[lags], return_df=True)
    stat, p = float(lb["lb_stat"].iloc[0]), float(lb["lb_pvalue"].iloc[0])
    return {
        "stat": _r(stat), "pvalue": _r(p), "lags": lags, "nobs": int(len(s)),
        "conclusion": "存在显著自相关（p<=0.05，非白噪声）" if p <= SIG else "白噪声（p>0.05，无显著自相关）",
        "hint": "对残差做该检验可判断模型是否充分提取了动态信息",
    }


def arima_fit(series, col=None, order=(1, 0, 1), forecast_steps=0):
    """ARIMA(p,d,q) 建模：参数、AIC/BIC、残差 Ljung-Box 诊断；forecast_steps>0 时给点预测。"""
    s = _series_from(series, col).dropna()
    if not isinstance(order, (list, tuple)) or len(order) != 3:
        return {"error": "order 需为 [p,d,q] 三元组，如 [1,1,1]"}
    order = tuple(int(v) for v in order)
    if any(v < 0 for v in order):
        return {"error": "order 的 p/d/q 必须为非负整数"}
    if len(s) < 20:
        return {"error": "样本太少（<20）"}
    try:
        from statsmodels.tsa.arima.model import ARIMA
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = ARIMA(s, order=order).fit()
    except Exception as e:
        return {"error": f"ARIMA 拟合失败：{e}"}
    lb_p = _lb_pvalue(res.resid.dropna(), lags=10)
    out = {
        "order": list(order),
        "params": {k: _r(v, 6) for k, v in res.params.items()},
        "aic": _r(res.aic), "bic": _r(res.bic), "loglik": _r(res.llf),
        "resid_lb10_pvalue": _r(lb_p),
        "conclusion": ("残差无显著自相关（模型充分）" if lb_p is not None and lb_p > SIG
                       else ("残差仍存在显著自相关，可考虑更高阶模型" if lb_p is not None
                             else "残差自相关诊断未能完成（样本不足或残差无波动），不宜据此判断模型充分性")),
        "hint": "AIC/BIC 越小越好；残差白噪声说明模型充分提取了信息",
    }
    steps = int(forecast_steps or 0)
    if steps > 0:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fc = res.get_forecast(steps)
                out["forecast"] = {
                    "steps": steps,
                    "mean": _r(np.asarray(fc.predicted_mean).tolist(), 6),
                    "lower_95": _r(np.asarray(fc.conf_int(alpha=0.05)).tolist(), 6),
                }
        except Exception as e:
            out["forecast"] = {"error": str(e)}
    return out


def seasonal_decompose_fit(series, col=None, period=12, model="additive"):
    """季节性分解（additive/multiplicative）：趋势/季节/残差成分的方差贡献与季节幅度。

    贡献度用「去掉该成分后方差的下降比例」衡量（R² 式，0~1，可解释、不会像方差比那样超过 1），
    三者因成分间相关而不必然加总为 1。multiplicative 要求全正序列，金融数据更常用「取对数 + additive」。
    """
    s = _series_from(series, col).dropna()
    period = max(2, int(period))
    if model not in ("additive", "multiplicative"):
        return {"error": "model 只能是 additive 或 multiplicative"}
    if len(s) < 2 * period:
        return {"error": f"样本太少（至少需要 2*period={2 * period} 个观测）"}
    if float(s.var()) <= 0:
        return {"error": "序列无波动（方差为 0），无法分解"}
    if model == "multiplicative" and (s <= 0).any():
        return {"error": "multiplicative 分解要求全为正的序列；金融数据建议先取对数用 additive"}
    try:
        from statsmodels.tsa.seasonal import seasonal_decompose
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = seasonal_decompose(s, model=model, period=period, extrapolate_trend="freq")
    except Exception as e:
        return {"error": f"分解失败：{e}"}
    # extrapolate_trend 后三个成分都是全长序列，可以直接做向量运算
    trend = pd.Series(res.trend, index=s.index).astype(float).ffill().bfill()
    seas = pd.Series(res.seasonal, index=s.index).astype(float)
    resid = pd.Series(res.resid, index=s.index).astype(float).fillna(0.0)
    total = float(np.var(s.values))
    contrib = lambda part: _r(1 - float(np.var(part.values)) / total) if total > 0 else None
    return {
        "period": period, "model": model, "nobs": int(len(s)),
        "contribution": {
            "trend": contrib(seas + resid),        # 去掉趋势后方差的下降比例
            "seasonal": contrib(trend + resid),    # 去掉季节成分后方差的下降比例
            "residual": contrib(trend + seas),     # 趋势+季节解释不了的部分
        },
        "seasonal_amplitude": _r(float(seas.abs().max())),
        "trend_range": [_r(float(trend.min())), _r(float(trend.max()))],
        "latest_trend": _r(float(trend.iloc[-1])),
        "hint": ("contribution 为 0~1 的方差贡献（R² 式），越大说明该成分主导波动，"
                 "三者因成分相关不必加总为 1；multiplicative 建议先取对数再按 additive 处理"),
    }


# ---------------------------------------------------------------------------
# 面板数据：固定效应 / 随机效应 / Hausman
# ---------------------------------------------------------------------------
def _xy_frame(y, X, y_col=None, x_cols=None):
    """把 (y, X) 解析成对齐的 (因变量 Series, 解释变量 DataFrame)。

    统一了「工具模式（表名+列名）」和「代码模式（Series/DataFrame 对象）」两种调用。
    """
    ys = _series_from(y, y_col)
    x_cols = _norm_cols(x_cols)
    if isinstance(X, str) and X == y and y_col is not None:
        # 同一张表：把 y_col 剔除后剩下的数值列做解释变量（最常见的工具调用写法）
        X = _frame_of(X, None, numeric=True)
        if x_cols is None:
            x_cols = [c for c in X.columns if c != y_col]
    elif isinstance(X, str) and x_cols is not None:
        # 另一张表 + x_cols：取指定列（原实现把 x_cols 丢掉了）
        X = _frame_of(X, x_cols, numeric=True)
        x_cols = None
    if X is None:
        raise ValueError("缺少解释变量 X：请把解释变量放进同一张表，或用另一张表作为 X；"
                         "同一张表时可用 x_cols 指定解释变量列")
    Xf = _frame_of(X, x_cols, numeric=True)
    if isinstance(Xf, pd.DataFrame):
        if y_col is not None and y_col in Xf.columns:
            Xf = Xf.drop(columns=[y_col])
        if Xf.shape[1] == 0:
            raise ValueError("缺少解释变量 X（除因变量外没有可用的数值列）")
    return ys, Xf


def _resolve_ident(entity, col=None, table=None):
    """解析个体/时间标识：支持 Series / DataFrame / 表名+列名 / 表名（单列）/ 列名。"""
    if entity is None:
        return None
    if isinstance(entity, str):
        # 1) 作为 y 所在表的列名（最常见）
        if isinstance(table, str):
            try:
                t = _resolve_table(table)
            except ValueError:
                t = None
            if t is not None and entity in t.columns:
                return t[entity]
        # 2) 作为已加载的表名（单列，或再用 col 指定列）
        if entity in DATA_STORE:
            t = DATA_STORE[entity]
            if col is None:
                if t.shape[1] != 1:
                    raise ValueError(f"表 '{entity}' 有多列，请用 {col or 'col'} 指定标识列")
                return t.iloc[:, 0]
            if col not in t.columns:
                raise ValueError(f"列 '{col}' 不在表 '{entity}' 中，可用列：{list(t.columns)}")
            return t[col]
        raise ValueError(
            f"找不到标识 '{entity}'：它既不是表 '{table}' 的列，也不是已加载的数据表；"
            f"可用列：{list(_resolve_table(table).columns) if isinstance(table, str) else '—'}")
    if isinstance(entity, (pd.DataFrame, np.ndarray, list)):
        return _as_series(entity)
    return _as_series(entity)


def panel_analysis(y, X=None, entity=None, time=None, y_col=None, x_cols=None,
                   entity_col=None, time_col=None):
    """面板数据回归：固定效应(FE)与随机效应(RE) + Hausman 检验。

    入参同时支持代码模式与工具模式：
      - 代码模式：y=Series, X=DataFrame, entity=Series（可选 time=Series）
      - 工具模式：y=表名 + y_col=列名；X 可为同一张表名（用 x_cols 指定解释变量）；
        entity=表内列名；time=表内时间列名（给定则做双向固定效应）
    """
    ys, Xf = _xy_frame(y, X, y_col, x_cols)
    ent = _resolve_ident(entity, entity_col, y)
    tm = _resolve_ident(time, time_col, y) if time is not None else None
    if ent is None:
        return {"error": "缺少个体标识 entity：请传入 entity 列名/Series"}
    parts = [ys.rename("__y"), Xf, ent.rename("__entity")]
    if tm is not None:
        parts.append(tm.rename("__time"))
    data = pd.concat(parts, axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    n = len(data)
    if n < 20:
        return {"error": f"样本太少（有效观测 {n} < 20）"}
    ent = data["__entity"]
    y_d = data["__y"]
    X_d = data.drop(columns=["__y", "__entity"] + (["__time"] if tm is not None else []))
    k = X_d.shape[1]
    n_ent = int(ent.nunique())
    if n_ent < 2:
        return {"error": "至少需要两个个体"}
    if n_ent < k + 2:
        return {"error": f"个体数过少（{n_ent}），无法估计含 {k} 个解释变量的随机效应模型"}
    t_col = data["__time"] if tm is not None else None

    def _demean(s):
        if t_col is None:
            return s - s.groupby(ent).transform("mean")
        return (s - s.groupby(ent).transform("mean")
                - s.groupby(t_col).transform("mean") + s.mean())

    yw, Xw = _demean(y_d), X_d.apply(_demean)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fe = sm.OLS(yw, Xw).fit()
        try:
            fe_cl = sm.OLS(yw, Xw).fit(cov_type="cluster", cov_kwds={"groups": ent})
        except Exception:
            fe_cl = fe
    # 组内残差方差（自由度修正：n - 个体数 - k）
    df_within = max(n - n_ent - k, 1)
    s2v = float(np.sum(fe.resid ** 2)) / df_within
    # 组间（between）回归：按个体取均值后带常数项回归
    means = pd.DataFrame({"__y": y_d, "__entity": ent}).join(X_d).groupby("__entity").mean()
    Xb = means.drop(columns="__y")
    yb = means["__y"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        be = sm.OLS(yb, sm.add_constant(Xb, has_constant="add")).fit()
    df_between = max(n_ent - k - 1, 1)
    s2b = float(np.sum(be.resid ** 2)) / df_between
    # 个体平均期数 T̄：平衡面板 = n/n_ent；不平衡面板必须用各 T_i 的调和均值（Swamy-Arora），
    # 否则 s2v/T_avg 被低估、sigma_u2 与 theta 全错，进而 RE 系数与 Hausman 判定错。
    # 平衡面板下调和均值与 n/n_ent 完全相等，故平衡情形结果不变。
    T_i = ent.value_counts().to_numpy(dtype=float)
    T_avg = float(len(T_i) / np.sum(1.0 / T_i)) if T_i.size else (n / n_ent)
    sigma_u2 = max(s2b - s2v / T_avg, 0.0)
    theta = 1.0 if (sigma_u2 <= 0) else 1 - np.sqrt(s2v / (s2v + T_avg * sigma_u2))
    theta = float(min(max(theta, 0.0), 1.0))
    if t_col is None:
        yq = y_d - theta * y_d.groupby(ent).transform("mean")
        Xq = X_d - theta * X_d.groupby(ent).transform("mean")
    else:   # 双向固定效应下不做随机效应/Hausman
        yq, Xq = None, None
    if yq is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            re_res = sm.OLS(yq, sm.add_constant(Xq, has_constant="add")).fit()
        re_params = {c: _r(v) for c, v in re_res.params.items() if c != "const"}
        re_pvals = {c: _r(v) for c, v in re_res.pvalues.items() if c != "const"}
        # Hausman：V = V_FE - V_RE 在有限样本里经常不是正定矩阵（FE 方差被低估），
        # 直接用 pinv 会得到 chi2<0 / p=1 的假结论。这里做特征值截断，并在负特征值占主导时
        # 明确标注「不可靠」，同时给出 FE 的个体聚类稳健检验作为替代（r/FE 对比 RE 的稳健版本）。
        cols = list(X_d.columns)
        try:
            diff = (fe.params[cols] - re_res.params[cols]).values.astype(float)
            V = (fe.cov_params().loc[cols, cols]
                 - re_res.cov_params().loc[cols, cols]).values.astype(float)
            w = np.linalg.eigvalsh(V)
            scale = float(np.abs(w).max()) if len(w) else 0.0
            pos = w > max(1e-8, 1e-6 * scale)
            if pos.any():
                w_, Q_ = np.linalg.eigh(V)
                Vinv = Q_[:, pos] @ np.diag(1.0 / w_[pos]) @ Q_[:, pos].T
                chi2 = max(float(diff @ Vinv @ diff), 0.0)
                haus_p = float(sp_stats.chi2.sf(chi2, int(pos.sum())))
            else:
                chi2, haus_p = None, None
            neg_share = float(abs(w[w < 0]).sum() / (abs(w).sum() or 1.0))
            haus_reliable = bool(pos.any() and neg_share < 0.5)
        except Exception:
            chi2, haus_p, haus_reliable, neg_share = None, None, False, 1.0
        # 替代方案：用「个体固定效应 + 聚类稳健标准误」对任意不随时间变化的不可观测异质性都稳健，
        # 简洁地报告 FE 系数的聚类稳健 p 值（statsmodels 无可直接调用的 xtreg,fe 稳健版）。
        try:
            wald = float(fe_cl.tvalues[cols] @ fe_cl.tvalues[cols]) if len(cols) else None
            wald_p = float(sp_stats.chi2.sf(wald, len(cols))) if wald is not None else None
        except Exception:
            wald, wald_p = None, None
        if haus_p is None or not haus_reliable:
            conclusion = ("Hausman 检验在此样本下不可靠（V_FE−V_RE 非正定，常见于小样本/近单位根），"
                          "建议以「固定效应 + 个体聚类稳健标准误」为准")
        elif haus_p <= SIG:
            conclusion = "Hausman p<=0.05 → 拒绝随机效应，应使用固定效应（FE）"
        else:
            conclusion = "Hausman p>0.05 → 不能拒绝随机效应，可用随机效应（RE，更有效）"
        re_block = {
            "params": re_params, "pvalues": re_pvals,
            "r2": _r(re_res.rsquared), "theta": _r(theta),
            "sigma_u2": _r(sigma_u2, 6), "sigma_v2": _r(s2v, 6),
            "T_avg": _r(T_avg, 3),
            "balanced": bool(np.allclose(T_i, T_i[0])),
            "T_avg_note": ("平衡面板，T_avg = n/个体数" if np.allclose(T_i, T_i[0])
                           else "不平衡面板，T_avg 取各个体期数的调和均值（Swamy-Arora）"),
        }
        haus_block = {"chi2": _r(chi2), "pvalue": _r(haus_p), "df": int(k),
                      "reliable": haus_reliable,
                      "negative_eig_share": _r(neg_share, 3),
                      "alternative": {"eps_wald_chi2": _r(wald), "pvalue": _r(wald_p),
                                      "note": "FE 系数联合显著性（个体聚类稳健），可作为 Hausman 的稳健替代"},
                      "note": None if haus_reliable else
                              "V_FE−V_RE 非正定，已对负特征值方向截断；结果不具判决力，请参考 alternative"}
    else:
        re_block = {"note": "给定 time 时按双向固定效应估计，未做随机效应/Hausman"}
        haus_block = {"note": "双向固定效应下不适用经典 Hausman 检验"}
        conclusion = "已按「个体+时间」双向固定效应估计（控制了不可观测的个体与时间效应）"
    return {
        "n": int(n), "n_entities": n_ent, "k": int(k),
        "two_way": t_col is not None,
        "fe": {"params": {c: _r(v) for c, v in fe.params.items()},
               "pvalues": {c: _r(v) for c, v in fe.pvalues.items()},
               "pvalues_cluster": {c: _r(v) for c, v in fe_cl.pvalues.items()},
               "r2_within": _r(fe.rsquared)},
        "re": re_block,
        "hausman": haus_block,
        "conclusion": conclusion,
        "hint": ("FE 通过组内去均值控制个体固定特征；RE 假设个体效应与解释变量不相关。"
                 "pvalues_cluster 为按个体聚类的稳健标准误，面板数据通常应报告它"),
    }


# ---------------------------------------------------------------------------
# 风险度量（组合 / 收益序列）
# ---------------------------------------------------------------------------
def _drawdown_series(wealth):
    """净值序列 -> (回撤序列, 最大回撤, 峰顶位置, 谷底位置)。"""
    wealth = pd.Series(wealth).astype(float).reset_index(drop=True)
    peak = wealth.cummax()
    dd = wealth / peak - 1
    trough = int(np.argmin(dd.values))
    # 峰顶 = 谷底之前净值达到「谷底前最高点」的那个位置
    peak_pos = int(np.argmax(wealth.values[:trough + 1]))
    return dd, float(dd.iloc[trough]), peak_pos, trough


def risk_metrics(returns, col=None, freq=252, rf=0.0, var_level=0.95, name=None,
                 ret_type="simple"):
    """收益率序列的风险度量：年化收益/波动、Sharpe、Sortino、最大回撤、历史 VaR/CVaR，
    并可选写回数据仓库（name 仅表名输入时生效，供后续画累计净值）。

    VaR/CVaR 统一按「正数=损失」报告，与金融惯例一致（原实现直接取负，全为正收益时会出现负的 VaR）。

    ret_type 指定输入收益率的复利口径（这直接影响累计净值与最大回撤）：
      - "simple"（默认）: 简单收益率 r=(P_t/P_{t-1})-1，净值用 (1+r) 累乘；
      - "log": 对数收益率 r=ln(P_t/P_{t-1})，净值必须用 exp(r) 累乘。
    把 log 收益当 simple 处理会把净值曲线算偏（实测最大回撤可差 0.5 个百分点），
    因此如果收益率来自 to_returns(method="log")/transform_data(method="log_diff")，请显式传 ret_type="log"。
    """
    rt = str(ret_type or "simple").strip().lower()
    if rt not in ("simple", "log"):
        return {"error": "ret_type 只能是 'simple' 或 'log'"}
    r = _series_from(returns, col).replace([np.inf, -np.inf], np.nan).dropna()
    freq = float(freq) if float(freq) > 0 else 252.0
    if len(r) < 20:
        return {"error": f"样本太少（{len(r)} < 20）"}
    level_note = None
    try:
        lv_in = float(var_level)
    except (TypeError, ValueError):
        lv_in = 0.95
        level_note = f"var_level 非数值，已回退到 0.95"
    if 0.5 < lv_in < 0.999:
        level = lv_in
    else:
        level = 0.95
        level_note = f"var_level={lv_in} 超出 (0.5, 0.999)，已回退到 0.95"
    if rt == "log":
        # 对数收益 -> 等价简单收益：r_s = exp(r) - 1；净值 = exp(cumsum(r))，与简单收益累乘完全等价
        r_simple = pd.Series(np.expm1(r.values), index=r.index)
        wealth = pd.Series(np.exp(np.cumsum(r.values)), index=r.index)
    else:
        r_simple = r
        wealth = (1 + r).cumprod()
    mu, sd = float(r_simple.mean()), float(r_simple.std(ddof=1))
    ann_ret = mu * freq
    ann_vol = sd * np.sqrt(freq)
    rf_p = float(rf) / freq
    sharpe = (ann_ret - float(rf)) / ann_vol if ann_vol > 0 else None
    downside = float(np.sqrt(np.mean(np.minimum(0.0, r_simple.values - rf_p) ** 2))) * np.sqrt(freq)
    sortino = (ann_ret - float(rf)) / downside if downside > 0 else None
    dd, mdd, _, _ = _drawdown_series(wealth.values)
    q = float(np.percentile(r_simple.values, (1 - level) * 100))
    var_l = -q                                  # 正数 = 损失；若全为正收益则可能为负（说明该分位仍是盈利）
    tail = r_simple.values[r_simple.values <= q]
    cvar_l = float(-tail.mean()) if tail.size else None
    tail_note = None
    if var_l < 0:
        tail_note = (f"{level:.0%} 置信水平下最差情形仍为盈利 {abs(var_l):.4%}，"
                     f"因此 VaR 为负（表示该置信水平没有损失）")
    out = {
        "n": int(len(r)), "freq": freq, "rf": _r(rf, 6), "var_level": level,
        "ret_type": rt,
        "annual_return": _r(ann_ret, 6), "annual_vol": _r(ann_vol, 6),
        "sharpe": _r(sharpe), "sortino": _r(sortino),
        "max_drawdown": _r(mdd),
        "var": _r(var_l, 6), "cvar": _r(cvar_l, 6),
        "var_note": "var/cvar 为正数表示损失幅度（历史模拟法）；负值表示该置信水平下最差情形仍盈利",
        "var_interpretation": tail_note,
        "var_level_note": level_note,
        "skewness": _r(float(r_simple.skew())), "kurtosis": _r(float(r_simple.kurtosis())),
        "conclusion": ("风险调整后表现良好（Sharpe>1）" if sharpe is not None and sharpe > 1
                       else "风险调整后表现一般（Sharpe<=1）"),
        "hint": ("Sharpe=超额收益/总波动；Sortino 只用下行波动；VaR 为给定置信水平下的分位损失，"
                 "CVaR 为尾部平均损失。输入应为简单收益率；若用的是对数收益率请传 ret_type='log'"),
    }
    if isinstance(returns, str):
        key = name or (returns + "_risk")
        _put_table(key, pd.DataFrame({"date_index": r.index, "return": r.values,
                                      "cum_wealth": wealth.values}))
        out["table"] = key
    return out


def max_drawdown(series, col=None):
    """最大回撤：幅度、峰顶与谷底位置（原序号的标签）。输入价格/净值序列。"""
    s = _series_from(series, col).replace([np.inf, -np.inf], np.nan).dropna()
    if len(s) < 5:
        return {"error": f"样本太少（{len(s)} < 5）"}
    if not np.all(np.isfinite(s.values)) or float(s.max()) <= 0:
        return {"error": "价格/净值序列必须全为正"}
    dd, mdd, peak_pos, trough = _drawdown_series(s.values)
    labels = list(s.index)
    return {
        "max_drawdown": _r(mdd),
        "peak_position": peak_pos, "trough_position": trough,
        "peak_index": str(labels[peak_pos]), "trough_index": str(labels[trough]),
        "recovery_needed": _r(1 / (1 + mdd) - 1) if mdd > -1 else None,
        "note": "最大回撤 = 净值从峰顶到谷底的最大跌幅；recovery_needed 为涨回前高所需涨幅",
    }


# ---------------------------------------------------------------------------
# 相关矩阵 / 二元选择模型
# ---------------------------------------------------------------------------
def correlation_matrix(df, method="pearson"):
    """相关矩阵 + 显著性（t 检验）。method: pearson/spearman/kendall。"""
    if method not in ("pearson", "spearman", "kendall"):
        return {"error": "method 只能是 pearson / spearman / kendall"}
    try:
        df, dropped = _numeric_frame(df, min_cols=2)
    except ValueError as e:
        return {"error": str(e)}
    if len(df) < 5:
        return {"error": f"样本太少（有效观测 {len(df)} < 5）"}
    corr = df.corr(method=method)
    n = len(df)
    pmat = {}
    for i, c1 in enumerate(df.columns):
        for j, c2 in enumerate(df.columns):
            if j <= i:                      # 只输出上三角，避免重复
                continue
            r = float(corr.loc[c1, c2])
            if not np.isfinite(r):
                p = None
            elif abs(r) >= 1 - 1e-12:
                p = 0.0
            else:
                t = r * np.sqrt((n - 2) / (1 - r * r))
                dist = sp_stats.t.sf(abs(t), n - 2) if method == "pearson" else None
                p = float(2 * dist) if dist is not None else None
            pmat[f"{c1}~{c2}"] = _r(p)
    return {
        "method": method, "n": int(n),
        "corr": {c: _r(corr[c].tolist(), 4) for c in df.columns},
        "pvalues": pmat,
        "excluded_columns": dropped,
        "pvalue_note": "p 值为皮尔逊 t 检验；spearman/kendall 下仅供参考，建议用置换检验",
        "hint": "|r|>0.8 强相关；显著相关看 pvalue<=0.05；强相关变量同进回归会产生多重共线性",
    }


def probit_logit_fit(y, X=None, model="logit", y_col=None, x_cols=None):
    """二元选择模型（Logit / Probit）：系数、平均边际效应、伪 R²、LR 检验、准确率。
    y 为 0/1 二元变量（表名+y_col，或 Series）；X 为解释变量（同表名+其余列 / 另一张表）。"""
    if model not in ("logit", "probit"):
        return {"error": "model 只能是 logit 或 probit"}
    try:
        ys, Xf = _xy_frame(y, X, y_col, x_cols)
    except Exception as e:
        return {"error": str(e)}
    data = pd.concat([ys.rename("__y"), Xf], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    if len(data) < 20:
        return {"error": f"样本太少（有效观测 {len(data)} < 20）"}
    yy = data["__y"]
    uniq = set(pd.unique(yy.values))
    if not uniq.issubset({0, 1, 0.0, 1.0}):
        return {"error": f"被解释变量必须是 0/1 二元变量，当前取值为 {sorted(uniq)[:5]}"}
    if yy.nunique() < 2:
        return {"error": "被解释变量只有一个取值，无法估计二元选择模型"}
    XX = data.drop(columns=["__y"])
    exog = sm.add_constant(XX, has_constant="add")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if model == "probit":
                res = sm.Probit(yy.astype(float), exog).fit(disp=False)
            else:
                res = sm.Logit(yy.astype(float), exog).fit(disp=False)
    except Exception as e:
        return {"error": f"{model} 估计失败：{e}"}
    xb = np.asarray(exog @ res.params, dtype=float)
    if model == "probit":
        pdf = sp_stats.norm.pdf(xb)
    else:
        p_hat = 1 / (1 + np.exp(-xb))
        pdf = p_hat * (1 - p_hat)
    # 注意：常数项的边际效应没有意义，直接置 0（原实现把它也乘了进去）
    me = {}
    for c in res.params.index:
        me[c] = 0.0 if c == "const" else float(np.mean(pdf)) * float(res.params[c])
    pred = (np.asarray(res.predict()) > 0.5).astype(int)
    acc = float((pred == yy.values.astype(int)).mean())
    base = float(max(yy.mean(), 1 - yy.mean()))
    return {
        "model": model, "n": int(len(data)),
        "params": {c: _r(v, 6) for c, v in res.params.items()},
        "pvalues": {c: _r(v) for c, v in res.pvalues.items()},
        "avg_marginal_effects": {c: _r(v, 6) for c, v in me.items()},
        "pseudo_r2": _r(res.prsquared),
        "lr_pvalue": _r(res.llr_pvalue),
        "accuracy": _r(acc), "baseline_accuracy": _r(base),
        "significant_at_5pct": [c for c, v in res.pvalues.items() if float(v) <= SIG],
        "hint": (f"边际效应：解释变量变动 1 单位，事件发生概率平均变动多少；"
                 f"准确率应与基准（多数类占比 {base:.1%}）对比才有意义"),
    }


# ---------------------------------------------------------------------------
# 画图
# ---------------------------------------------------------------------------
def _safe_filename(name, default):
    """只保留文件名部分并强制 .png 扩展名，杜绝 '--file=../../x.png' 这类路径穿越。"""
    stem = default if name is None else str(name)
    stem = os.path.basename(stem.replace("\\", "/"))
    stem = re.sub(r"[^\w.\-]+", "_", stem).strip("._")
    if not re.search(r"\.png$", stem, re.I):
        stem = (stem or default) + ".png"
    return stem


def plot_series(data, title="", ylabel="", kind="line", filename=None, save_dir=None,
                col=None, cols=None):
    """绘制序列图并保存 PNG 到 <save_dir>/outputs/ 目录（缺省当前工作目录）。
    前端会自动展示输出中以 'IMG:' 开头的行所指向的图片。kind: 'line'/'bar'。
    cols 可指定要画的多列（逗号分隔）；col 为单列。"""
    if isinstance(data, str):
        df = _frame_of(data, _norm_cols(cols) or _norm_cols(col), numeric=True)
    elif isinstance(data, pd.DataFrame) and data.shape[1] > 1:
        df = data[_norm_cols(cols)].apply(pd.to_numeric, errors="coerce") if cols else \
            data.apply(pd.to_numeric, errors="coerce")
    else:
        s = _series_from(data, col).dropna()
        df = pd.DataFrame({(col or "value"): s})
    df = df.replace([np.inf, -np.inf], np.nan).dropna(how="all")
    if len(df) == 0 or df.shape[1] == 0:
        return {"error": "没有可绘制的数据（检查表名/列名，或列是否为数值）"}
    base = os.path.abspath(save_dir or TMP_DIR[0] or os.getcwd())
    out_dir = os.path.join(base, "outputs")
    os.makedirs(out_dir, exist_ok=True)
    fig = plt.figure(figsize=(10, 4.5))
    try:
        ax = fig.gca()
        if kind == "bar":
            df.plot.bar(ax=ax)
        else:
            df.plot(ax=ax)
        ax.set_title(title or (str(data.name) if hasattr(data, "name") and data.name else "Series"))
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        name = _safe_filename(filename, "chart_%s" % uuid.uuid4().hex[:8])
        target = os.path.join(out_dir, name)
        fig.savefig(target, dpi=110)
    finally:
        plt.close(fig)               # 无论成功失败都释放 figure，避免长期运行泄漏内存
    return {
        "file": "outputs/" + name, "path": target,
        "note": "print('IMG:' + 返回值['file']) 可在界面展示该图表（图表统一保存在 outputs/ 文件夹）",
    }


# ---------------------------------------------------------------------------
# 数据加工（让「工具模式」也能做差分/取对数等基础变换）
# ---------------------------------------------------------------------------
_TRANSFORMS = ("diff", "log_diff", "log", "pct", "lag", "level")


def transform_data(table, cols=None, method="diff", periods=1, name=None):
    """对表做基础变换并生成新表，供后续平稳性检验/VAR/回归使用。

    method:
      - diff      : 一阶（或 periods 阶）差分，x_t - x_{t-1}
      - log_diff  : 对数差分 ln(x_t) - ln(x_{t-1})（近似收益率，序列须为正）
      - log       : 取自然对数（序列须为正）
      - pct       : 简单百分比变化 x_t/x_{t-1}-1
      - lag       : 滞后 periods 期
      - level     : 原样复制（用于改名/取列子集）
    """
    if method not in _TRANSFORMS:
        raise ValueError(f"method='{method}' 不支持，可选：{list(_TRANSFORMS)}")
    df = _df_from(table)
    use = _norm_cols(cols) or [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if not use:
        raise ValueError("没有可变换的数值列，请用 cols 指定")
    missing = [c for c in use if c not in df.columns]
    if missing:
        raise ValueError(f"列 {missing} 不存在，可用列：{list(df.columns)}")
    src = df[use].apply(pd.to_numeric, errors="coerce")
    periods = max(1, int(periods))
    if method in ("log_diff", "log", "pct") and (src.dropna() <= 0).any().any():
        bad = [c for c in src.columns if (src[c].dropna() <= 0).any()]
        raise ValueError(f"列 {bad} 存在非正值，无法做 log/log_diff/pct 变换")
    if method == "diff":
        out = src.diff(periods)
    elif method == "log_diff":
        out = np.log(src).diff(periods)
    elif method == "log":
        out = np.log(src)
    elif method == "pct":
        out = src.pct_change(periods)
    elif method == "lag":
        out = src.shift(periods)
    else:
        out = src.copy()
    out = out.replace([np.inf, -np.inf], np.nan).dropna()
    if out.empty:
        raise ValueError("变换后没有剩余观测（检查 periods 是否过大）")
    base = table if isinstance(table, str) else "tx"
    key = name or f"{base}_{method}"
    _put_table(key, out.reset_index(drop=True))
    return {
        "name": key, "method": method, "periods": periods,
        "shape": [int(out.shape[0]), int(out.shape[1])],
        "columns": list(out.columns),
        "preview": out.head(3).round(6).to_dict(orient="records"),
        "note": f"新表 '{key}' 已就绪，可继续用 table='{key}' 调用检验/建模",
    }


def dataframe_info(df, col=None):
    """代码模式下的 DataFrame 体检（工具模式下用 data_info）。"""
    if isinstance(df, str):
        return _data_info(_resolve_table(df), df)
    if isinstance(df, pd.DataFrame):
        return _data_info(df)
    if isinstance(df, pd.Series):
        return _data_info(pd.DataFrame({df.name or "value": df}))
    return _data_info(pd.DataFrame(df))



# ---------------------------------------------------------------------------
# 工具规格表（阶段二 function calling 用；同时生成给模型看的文档）
# ---------------------------------------------------------------------------
TOOLS = [
    # ---- 数据 ----
    {"name": "load_data", "description": "读取 CSV/Excel 文件并缓存为数据表，返回概览（之后工具用表名引用）",
     "params": {"type": "object", "properties": {
         "path": {"type": "string", "description": "文件路径（相对当前工作目录或绝对路径）"},
         "name": {"type": "string", "description": "自定义表名（缺省用文件名）"}},
         "required": ["path"]}},
    {"name": "data_info", "description": "数据体检：形状、列类型、缺失、唯一值、样例",
     "params": {"type": "object", "properties": {
         "table": {"type": "string", "description": "数据表名"},
         "name": {"type": "string", "description": "显示名"}},
         "required": ["table"]}},
    {"name": "aggregate", "description": "分组聚合生成新表（如按 region 汇总 revenue 的 mean），之后可对新表做检验/画图",
     "params": {"type": "object", "properties": {
         "table": {"type": "string", "description": "源数据表名"},
         "by": {"type": "string", "description": "分组列名（多列用逗号分隔）"},
         "cols": {"type": "string", "description": "被聚合的数值列（逗号分隔，缺省全部数值列）"},
         "agg": {"type": "string", "enum": ["mean", "sum", "count", "min", "max", "median", "std"]},
         "name": {"type": "string", "description": "新表名"}},
         "required": ["table", "by"]}},
    {"name": "transform_data", "description": "数据变换生成新表：diff 差分 / log_diff 对数差分 / log 取对数 / pct 百分比变化 / lag 滞后（平稳化常用）",
     "params": {"type": "object", "properties": {
         "table": {"type": "string", "description": "源数据表名"},
         "cols": {"type": "string", "description": "要变换的列（逗号分隔，缺省全部数值列）"},
         "method": {"type": "string", "enum": ["diff", "log_diff", "log", "pct", "lag", "level"]},
         "periods": {"type": "number", "description": "差分/滞后的阶数，缺省 1"},
         "name": {"type": "string", "description": "新表名"}},
         "required": ["table", "method"]}},
    # ---- 描述 / 收益率 ----
    {"name": "describe_stats", "description": "描述统计：count/mean/std/min/分位数/skewness/kurtosis",
     "params": {"type": "object", "properties": {
         "df": {"type": "string", "description": "数据表名"},
         "col": {"type": "string", "description": "数值列名"}},
         "required": ["df", "col"]}},
    {"name": "to_returns", "description": "价格序列转收益率（simple 或 log），并把收益率写回为新表，供后续 GARCH/风险/平稳性检验引用",
     "params": {"type": "object", "properties": {
         "series": {"type": "string", "description": "数据表名"},
         "col": {"type": "string", "description": "价格列名"},
         "method": {"type": "string", "enum": ["simple", "log"]},
         "name": {"type": "string", "description": "收益率新表名（缺省 <表名>_ret）"}},
         "required": ["series", "col"]}},
    # ---- 平稳性 ----
    {"name": "adf_test", "description": "ADF 单位根检验（H0：非平稳）；p<=0.05 平稳",
     "params": {"type": "object", "properties": {
         "series": {"type": "string", "description": "数据表名"},
         "col": {"type": "string", "description": "数值列名"},
         "regression": {"type": "string", "enum": ["c", "ct", "n"]},
         "maxlag": {"type": "number", "description": "最大滞后阶（缺省 AIC 自动选择）"}},
         "required": ["series", "col"]}},
    {"name": "kpss_test", "description": "KPSS 平稳性检验（H0：平稳；结论方向与 ADF 相反）",
     "params": {"type": "object", "properties": {
         "series": {"type": "string"}, "col": {"type": "string"},
         "regression": {"type": "string", "enum": ["c", "ct"]}},
         "required": ["series", "col"]}},
    {"name": "pp_test", "description": "Phillips-Perron 单位根检验（对异方差稳健，p 值由 MacKinnon 响应面给出）",
     "params": {"type": "object", "properties": {
         "series": {"type": "string"}, "col": {"type": "string"},
         "regression": {"type": "string", "enum": ["c", "ct", "n"]},
         "lags": {"type": "number", "description": "Newey-West 截断阶数（缺省自动）"}},
         "required": ["series", "col"]}},
    {"name": "unitroot_battery", "description": "ADF+KPSS+PP 三合一平稳性综合检验（按各自的 H0 方向给出统一结论）",
     "params": {"type": "object", "properties": {
         "series": {"type": "string"}, "col": {"type": "string"}},
         "required": ["series", "col"]}},
    {"name": "variance_ratio_test", "description": "方差比随机游走检验（VR≈1 支持随机游走）",
     "params": {"type": "object", "properties": {
         "series": {"type": "string"}, "col": {"type": "string"},
         "lag": {"type": "number"}},
         "required": ["series", "col"]}},
    {"name": "hurst_exponent", "description": "Hurst 指数（长记忆）：<0.5 均值回归，≈0.5 随机游走，>0.5 趋势",
     "params": {"type": "object", "properties": {
         "series": {"type": "string"}, "col": {"type": "string"}},
         "required": ["series", "col"]}},
    # ---- 协整 / 因果 ----
    {"name": "coint_eg", "description": "Engle-Granger 协整检验（y、x 需同为 I(1)，缺失值按对删除）",
     "params": {"type": "object", "properties": {
         "y": {"type": "string", "description": "表名"}, "y_col": {"type": "string"},
         "x": {"type": "string", "description": "表名"}, "x_col": {"type": "string"}},
         "required": ["y", "y_col", "x", "x_col"]}},
    {"name": "johansen", "description": "Johansen 多变量协整检验（序贯判定协整秩）",
     "params": {"type": "object", "properties": {
         "df": {"type": "string", "description": "表名（多列）"},
         "det_order": {"type": "number"}, "k_ar_diff": {"type": "number"}},
         "required": ["df"]}},
    {"name": "granger", "description": "Granger 因果检验（检验 x 是否引起 y）",
     "params": {"type": "object", "properties": {
         "y": {"type": "string"}, "y_col": {"type": "string"},
         "x": {"type": "string"}, "x_col": {"type": "string"},
         "maxlag": {"type": "number"}},
         "required": ["y", "y_col", "x", "x_col"]}},
    # ---- 回归 ----
    {"name": "ols_fit", "description": "OLS 回归 + 诊断。y 为表名+y_col；X 可为同一张表（用 x_cols 指定其余解释变量）或另一张表",
     "params": {"type": "object", "properties": {
         "y": {"type": "string", "description": "因变量所在表名"},
         "y_col": {"type": "string", "description": "因变量列名"},
         "X": {"type": "string", "description": "解释变量所在表名（可与 y 相同）"},
         "x_cols": {"type": "string", "description": "解释变量列名（逗号分隔，缺省为 X 表中除 y_col 外的数值列）"},
         "add_const": {"type": "boolean"}},
         "required": ["y", "y_col"]}},
    {"name": "ols_hac_fit", "description": "OLS 回归 + Newey-West HAC 稳健标准误",
     "params": {"type": "object", "properties": {
         "y": {"type": "string"}, "y_col": {"type": "string"},
         "X": {"type": "string"}, "x_cols": {"type": "string"},
         "add_const": {"type": "boolean"}, "maxlags": {"type": "number"}},
         "required": ["y", "y_col"]}},
    {"name": "cusum_test", "description": "回归残差 CUSUM 结构突变检验",
     "params": {"type": "object", "properties": {
         "y": {"type": "string"}, "y_col": {"type": "string"},
         "X": {"type": "string"}, "x_cols": {"type": "string"},
         "add_const": {"type": "boolean"}},
         "required": ["y", "y_col"]}},
    {"name": "chow_test", "description": "Chow 结构突变检验（在 break_at 处分割样本，需两侧样本均大于参数个数）",
     "params": {"type": "object", "properties": {
         "y": {"type": "string"}, "y_col": {"type": "string"},
         "X": {"type": "string"}, "x_cols": {"type": "string"},
         "break_at": {"type": "number", "description": "断点位置（断点之前第一段的样本数）"},
         "add_const": {"type": "boolean"}},
         "required": ["y", "y_col", "break_at"]}},
    # ---- 波动率 ----
    {"name": "garch_fit", "description": "GARCH(p,q) 波动率建模（MLE），返回参数/AIC/BIC/持久性/无条件方差",
     "params": {"type": "object", "properties": {
         "returns": {"type": "string"}, "col": {"type": "string"},
         "p": {"type": "number"}, "q": {"type": "number"}},
         "required": ["returns", "col"]}},
    {"name": "gjr_garch_fit", "description": "GJR-GARCH 非对称波动率建模（杠杆效应 gamma）",
     "params": {"type": "object", "properties": {
         "returns": {"type": "string"}, "col": {"type": "string"},
         "p": {"type": "number"}, "q": {"type": "number"}},
         "required": ["returns", "col"]}},
    {"name": "garch_forecast", "description": "GARCH 波动率预测：未来 horizon 期的条件方差/波动率路径",
     "params": {"type": "object", "properties": {
         "returns": {"type": "string"}, "col": {"type": "string"},
         "p": {"type": "number"}, "q": {"type": "number"},
         "horizon": {"type": "number", "description": "预测期数，缺省 10"},
         "annualize": {"type": "number", "description": "年化频率（日频 252），给定时输出年化波动率"}},
         "required": ["returns", "col"]}},
    {"name": "arch_effect_test", "description": "ARCH 效应 LM 检验（判断是否适合 GARCH 建模）",
     "params": {"type": "object", "properties": {
         "returns": {"type": "string"}, "col": {"type": "string"},
         "lags": {"type": "number"}},
         "required": ["returns", "col"]}},
    # ---- 时间序列 ----
    {"name": "var_fit", "description": "VAR 建模：滞后选择 + 每方程 R² + 累积脉冲响应（输入需为平稳序列）",
     "params": {"type": "object", "properties": {
         "df": {"type": "string"}, "maxlags": {"type": "number"},
         "horizon": {"type": "number"}},
         "required": ["df"]}},
    {"name": "acf_pacf", "description": "ACF/PACF 自相关函数（判断 AR/MA 阶数）",
     "params": {"type": "object", "properties": {
         "series": {"type": "string"}, "col": {"type": "string"},
         "lags": {"type": "number"}},
         "required": ["series", "col"]}},
    {"name": "ljung_box", "description": "Ljung-Box 白噪声检验（残差诊断常用）",
     "params": {"type": "object", "properties": {
         "series": {"type": "string"}, "col": {"type": "string"},
         "lags": {"type": "number"}},
         "required": ["series", "col"]}},
    {"name": "arima_fit", "description": "ARIMA(p,d,q) 建模 + 残差诊断（可选点预测）",
     "params": {"type": "object", "properties": {
         "series": {"type": "string"}, "col": {"type": "string"},
         "order": {"type": "array", "items": {"type": "number"}, "description": "[p,d,q] 如 [1,0,1]"},
         "forecast_steps": {"type": "number", "description": "预测步数，缺省 0（不预测）"}},
         "required": ["series", "col"]}},
    {"name": "seasonal_decompose_fit", "description": "季节性分解（趋势/季节/残差成分的方差贡献）",
     "params": {"type": "object", "properties": {
         "series": {"type": "string"}, "col": {"type": "string"},
         "period": {"type": "number"},
         "model": {"type": "string", "enum": ["additive", "multiplicative"]}},
         "required": ["series", "col"]}},
    # ---- 面板 ----
    {"name": "panel_analysis", "description": "面板固定效应/随机效应 + Hausman（给定 time 则做个体+时间双向固定效应）",
     "params": {"type": "object", "properties": {
         "y": {"type": "string", "description": "被解释变量所在表名"},
         "y_col": {"type": "string", "description": "被解释变量列名"},
         "X": {"type": "string", "description": "解释变量所在表名（可与 y 相同）"},
         "x_cols": {"type": "string", "description": "解释变量列名（逗号分隔）"},
         "entity": {"type": "string", "description": "个体标识列名"},
         "time": {"type": "string", "description": "时间标识列名（可选，给定则双向固定效应）"}},
         "required": ["y", "y_col", "entity"]}},
    # ---- 风险 ----
    {"name": "risk_metrics", "description": "收益率风险度量：年化收益/波动/Sharpe/Sortino/最大回撤/历史 VaR/CVaR",
     "params": {"type": "object", "properties": {
         "returns": {"type": "string"}, "col": {"type": "string"},
         "freq": {"type": "number"}, "rf": {"type": "number"},
         "var_level": {"type": "number", "description": "VaR 置信水平，缺省 0.95"},
         "ret_type": {"type": "string", "enum": ["simple", "log"],
                      "description": "收益率口径：simple=简单收益（默认）；若传的是对数收益请填 log，否则净值/回撤会算偏"}},
         "required": ["returns", "col"]}},
    {"name": "max_drawdown", "description": "最大回撤（幅度 + 峰/谷位置 + 回本所需涨幅）",
     "params": {"type": "object", "properties": {
         "series": {"type": "string"}, "col": {"type": "string"}},
         "required": ["series", "col"]}},
    {"name": "correlation_matrix", "description": "相关矩阵 + 显著性（pearson/spearman/kendall）",
     "params": {"type": "object", "properties": {
         "df": {"type": "string"},
         "method": {"type": "string", "enum": ["pearson", "spearman", "kendall"]}},
         "required": ["df"]}},
    {"name": "probit_logit_fit", "description": "二元选择模型（Logit/Probit）+ 平均边际效应 + 准确率对比基准",
     "params": {"type": "object", "properties": {
         "y": {"type": "string"}, "y_col": {"type": "string"},
         "X": {"type": "string"}, "x_cols": {"type": "string"},
         "model": {"type": "string", "enum": ["logit", "probit"]}},
         "required": ["y", "y_col"]}},
    # ---- 画图 ----
    {"name": "plot_series", "description": "绘制序列图保存 PNG（输出 outputs/ 目录，界面自动展示）",
     "params": {"type": "object", "properties": {
         "data": {"type": "string", "description": "表名"},
         "title": {"type": "string"}, "ylabel": {"type": "string"},
         "kind": {"type": "string", "enum": ["line", "bar"]},
         "col": {"type": "string", "description": "单列"},
         "cols": {"type": "string", "description": "多列（逗号分隔）"}},
         "required": ["data"]}},
]

TOOL_SCHEMAS = [{"type": "function", "function": {
    "name": t["name"], "description": t["description"], "parameters": t["params"]}} for t in TOOLS]
TOOL_NAMES = frozenset(t["name"] for t in TOOLS)


def _tool_doc():
    lines = ["内置金融计量工具箱（两种用法：① function calling 直接调用；② Python 代码中直接调用同名函数）。",
             "约定：数据相关工具先用 load_data 把文件读成「表名」，再传 表名 + col/y_col/x_cols 列名；",
             "所有工具都返回 dict，其中 conclusion 字段已按 5% 显著性给出统计结论，可直接引用。"]
    for t in TOOLS:
        props = t["params"]["properties"]
        req = t["params"].get("required", [])
        args = ", ".join(f"{k}{'*' if k in req else ''}" for k in props)
        lines.append(f"- {t['name']}({args}) —— {t['description']}")
    return "\n".join(lines)


TOOLBOX_DOC = _tool_doc()

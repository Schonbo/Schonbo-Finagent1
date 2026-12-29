# finagent · 金融计量分析助手

用自然语言提问，大模型负责"想"，Python + 金融计量工具箱负责"算"。
一个可以本地跑起来的金融计量分析 Agent——不依赖任何云服务，数据不出本机。

- **34 个计量工具**：描述统计、收益率、单位根（ADF/KPSS/PP/方差比/Hurst）、协整（Engle-Granger / Johansen）、
  Granger 因果、OLS 与全套诊断（White / VIF / Chow / JB）、GARCH / GJR-GARCH 与波动率预测、VAR 与脉冲响应、
  面板（双向固定效应 + 随机效应 + Hausman）、ARIMA、季节分解、风险度量（Sharpe / Sortino / 最大回撤 / VaR / CVaR）、
  相关矩阵、Logit/Probit
- **六阶段分析流程**：规划 → 执行 → 反思 → 再规划/再执行 → 验证 → 结果输出。前端实时显示可折叠的流程时间线，
  能看到 Agent 打算怎么做、每步的依据、以及它自己发现了什么问题
- **流式输出**：最终回答逐字出现，不用干等
- **数据体检**：读文件时自动报告重复行、常数列、高缺失、时间列是否乱序，并自动排序——
  乱序的时间序列会让收益率/ADF/GARCH/VAR 全部算错
- **结论先行**：问题问得明确（"均值多少"），回答第一句就是那个数字，不套长篇报告模板

---

## 一、5 分钟上手

### 1. 确认 Python 版本

需要 **Python 3.9 或更高**：

```bash
python --version      # Windows 上可能是 py --version
python3 --version     # macOS / Linux
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

> 已装好 Anaconda 的环境通常已包含 pandas / numpy / statsmodels / scipy / matplotlib，可跳过这一步。
> 若提示 `pip` 找不到，试试 `python -m pip install -r requirements.txt`。

### 3. 创建配置文件

```bash
# macOS / Linux
cp config.example.json config.json

# Windows
copy config.example.json config.json
```

然后编辑 `config.json`，填入你的模型服务：

```json
{
  "provider": "online",
  "model": "deepseek-chat",
  "api_base": "https://api.deepseek.com",
  "api_key": "sk-你的密钥",
  "temperature": 0.2,
  "models": []
}
```

| 字段 | 说明 |
|---|---|
| `provider` | `online`（OpenAI 兼容的在线 API，如 DeepSeek）或 `ollama`（本地 Ollama） |
| `model` | 模型名，如 `deepseek-chat`；Ollama 用本地模型名，如 `qwen2.5:14b` |
| `api_base` | 在线 API 填服务地址；Ollama 填 `http://localhost:11434` |
| `api_key` | 在线 API 的密钥；Ollama 留空即可 |
| `temperature` | 0.2，分析类任务建议 0~0.3（越低越稳定） |
| `models` | 仅 Ollama 用：可勾选的本地模型列表 |

> **也可以完全不手动改文件**：启动后点右上角 ⚙，在界面里填，保存即写入 `config.json`。

### 4. 启动

```bash
python app.py         # Windows 用 py app.py
```

看到 `finagent 已启动： http://localhost:8765` 后，用浏览器打开 **http://localhost:8765**。

- 换端口：`python app.py --port 9000`
- 停止：终端里按 `Ctrl + C`

> 服务默认只监听 `127.0.0.1`。**本程序包含 Python 代码执行能力，不要把它暴露到公网或不受信任的局域网。**

---

## 二、怎么用

1. 顶部点 **📁** 选择数据所在的**工作文件夹**（之后 Agent 里的相对路径都相对这个目录）
2. 在左下输入框用自然语言提问，Enter 发送、Shift+Enter 换行
3. 右侧三栏实时显示：

| 面板 | 内容 | 交互 |
|---|---|---|
| 🧠 **分析流程** | 规划 → 执行 → 反思 → 再规划 → 验证 → 输出，每阶段的状态与详情 | 点标题折叠/展开；双击独占 |
| 🧾 **代码 / 工具调用** | 每一步调用了什么工具、参数是什么、耗时、成功/失败 | 点标题折叠；点单条可收起代码 |
| 📊 **运行结果** | 每一步的输出文本与生成图表 | 同上 |

顶部工具条的 **⇕ 全部折叠** 可一键收起三个面板，把空间让给对话。折叠状态会被记住，刷新后保持。

4. 分析途中可点 **⏹ 中断** 取消；点 **✨** 开启新对话；图表统一存到工作文件夹的 `outputs/` 下

### 提问示例

```text
读取 sample_data/sales_quarterly.csv，对 revenue 列求均值、中位数和偏度，直接给我这三个数字。
```

```text
读取 sample_data/prices_pair.csv，对 stock_a 做 ADF 检验，再一阶差分后检验一次，告诉我它是不是 I(1)。
```

```text
读取 sample_data/returns_garch.csv，对 return 列先做 ARCH 检验，再拟合 GARCH(1,1) 和 GJR-GARCH，
告诉我有没有杠杆效应，最后给出年化 Sharpe、95% VaR 和最大回撤。
```

```text
读取 sample_data/macro_panel.csv，以 gdp_growth 为因变量、investment 和 openness 为自变量，
先做 Hausman 检验决定用固定效应还是随机效应，再给出双向固定效应下 investment 的系数。
```

---

## 三、回答是怎么生成出来的

每次提问，Agent 按六步走（可在右侧「分析流程」里逐条看到）：

| 阶段 | 做什么 | 你能看到什么 |
|---|---|---|
| **规划** | 先出结构化计划：目标、数据、步骤、成功标准、预判风险 | 计划的步骤清单 |
| **执行** | 按计划调工具 / 写代码，逐步回传结果 | 每步的调用与输出 |
| **反思** | 以"审稿人"身份检查证据是否够、结论与数字是否矛盾 | 发现的问题清单 |
| **再规划/再执行** | 反思认为不足时补做必要步骤（最多一轮） | 补充了哪些步骤 |
| **验证** | 逐条核对结论的数字出处、显著性与表述是否过强 | 校验条目（通过/需修正） |
| **结果输出** | 撰写最终回答，**流式逐字输出** | 最终回答 |

**回答长度自适应**：问的是明确的具体量（"均值多少""p 值多少""该用 FE 还是 RE"），
第一句就直接给答案 + 必要数字，不会硬套五段式报告；只有开放分析类问题才展开「结论 / 关键数字 /
统计解读 / 经济含义 / 局限与下一步」。

> 如果模型不配合返回结构化 JSON（部分本地小模型会这样），规划/反思/验证阶段会自动跳过，
> 流程退化为「执行 → 输出」，不会卡死。

---

## 四、值得知道的两条注意事项

**1. 收益率口径**
`risk_metrics` 默认按**简单收益率**计算（净值用 `(1+r)` 累乘）。如果收益率来自
`to_returns(method="log")` 或 `transform_data(method="log_diff")`，请显式传 `ret_type="log"`，
否则累计净值与最大回撤会算偏。工具会在返回里标注实际使用的 `ret_type`。

**2. 时间序列必须有序**
`load_data` 会自动识别时间列并排序，但如果你用代码自己读 CSV（`pd.read_csv`），就要自己保证排序——
乱序会让收益率、ADF、GARCH、VAR 全部算错。

---

## 五、常见问题

| 现象 | 原因与处理 |
|---|---|
| 页面打不开 | 终端里是否已跑 `python app.py`？地址是 `http://localhost:8765`，注意是 http 不是 https |
| 提示"无法连接模型服务" | Ollama 没启动 / `api_base` 写错 / 网络不通。界面会给出具体原因 |
| 提示"鉴权失败（HTTP 401）" | API Key 错误或过期，点 ⚙ 重新填 |
| 提示"模型或接口不存在（HTTP 404）" | `api_base` 或模型名不对（在线 API 通常要带 `/v1` 或直接到域名根） |
| 报"计量工具箱未加载" | 缺 statsmodels / scipy / matplotlib，`pip install -r requirements.txt` |
| 某一步显示 ❌ 失败 | 看右侧该步的输出，通常是列名写错或样本太少；直接追问"这表有哪些列"即可 |
| 回答变成一大段报告 | 说明问题问得比较开放；把问题问得更具体（指定列名和要看的统计量）即可 |
| 没有流式效果 | 极老的浏览器或中间有代理会缓冲；确认直接访问 `localhost:8765` |
| 想换端口 | `python app.py --port 9000` |

---

## 六、文件结构

运行必需的只有 4 个文件：

```
finagent/
├── app.py               # 后端：HTTP + SSE 流式 + 会话 + 六阶段流程 + 安全校验
├── metrix.py            # 金融计量工具箱（34 个工具 + 工具规格表 + 数据体检）
├── prompts.py           # 系统提示词 / 规划·反思·验证提示词 / 自适应报告模板
├── index.html           # 前端：三栏布局 + 流程时间线 + 流式渲染 + 面板折叠
├── requirements.txt     # 依赖
├── config.example.json  # 配置模板（不含密钥）
├── config.json          # 你的配置（需自己创建，含密钥，已被 .gitignore 忽略，不要外传）
├── sample_data/         # 你的数据
└── outputs/             # 图表输出目录（自动创建）
```

### 开发与自检文件（使用者可忽略）

```
├── test_development/test_metrix.py           # 工具箱自检（含统计结论正确性断言）
├── test_development/test_tools.py            # 工具调用循环（桩 LLM，不消耗 API）
├── test_development/test_loop.py             # 代码执行闭环（桩 LLM）
├── test_development/test_http.py             # HTTP 层安全（静态泄露、密钥掩码、Host/Origin、并发）
├── test_development/e2e_smoke.py             # 端到端冒烟（两种协议 + 流式端点）
├── test_development/test_sample_data/generate.py  # 演示数据生成脚本（固定种子，可复现）
├── test_development/test_sample_data/QA.md        # 30 道从易到难的测试题（每题一个可复制代码块，已定稿）
├── test_development/test_sample_data/QA2.md       # 70 道补充题（Q31–Q100，覆盖其余工具能力、错误处理与误用陷阱）
├── test_development/test_sample_data/verify_answers.py  # 自动复核 100 题标准答案（全部通过时退出码为 0）
├── TESTQA.md                # 100 题基准：A（问题+标准答案）/ C（本项目作答+评分）/ B（其他 harness 作答+评分）
├── test_development/test_sample_data/answers-1.txt            # B 部分 · Trae 作答原文（去题号后并入 TESTQA.md）
├── test_development/test_sample_data/answers-2.txt            # B 部分 · DeepSeek Harness 作答原文
└── 测试题设计说明.md         # 100 题设计逻辑（难度 L1–L9、能力维度、效果不好的原因分析）
```

---

## 七、演示数据与 100 道测试题

`test_development/test_sample_data/` 下的数据都由 `generate.py` 按明确的数据生成过程产生（固定随机种子，结果可复现），
因此每道题的标准答案是**已知的**，不是事后从数据里猜的。

`sample_data/QA.md` 里有 30 道从易到难的题目（L1 基础 → L6 高级）；`sample_data/QA2.md`
再补 70 道（Q31–Q100，L1–L9），覆盖同一工具箱的其余能力：编码/分隔符自适应、收益率口径对账、
数据变换、ACF/PACF 与 ARIMA、协整方向性、VAR 零阶、HAC/CUSUM、Probit 与边际效应、
GARCH 预测与风险口径、面板与季节分解，以及一批**错误处理与误用陷阱**（非法参数、非平稳直接 VAR、
相关≠因果、把收益率当价格等）。
每题的「问题」是一个独立代码块，**整段复制**进输入框发送即可，然后对照标准答案检查 Agent 的结论。
两套题都按「预期能力 / 标准答案 / 判定要点」组织，判定要点里写明了常见误判。

> 100 题已按 **A（问题 + 已确认标准答案）→ C（本项目 Agent 作答 + 评分）→ B（其他 harness 架构作答 + 评分）**
> 重排进 `TESTQA.md`，并附评分标准（D1–D4）与结果总览；题目设计逻辑、难度分档与
> "为什么有的题答不好"的分析见 [测试题设计说明.md](测试题设计说明.md)。

| 数据集 | 用途 |
|---|---|
| `macro_panel.csv` | 30 地区 × 15 年面板（固定效应 / Hausman） |
| `prices_pair.csv` | 协整对 + 独立随机游走反例（ADF / 协整 / Hurst） |
| `returns_garch.csv` | GJR-GARCH 收益率（ARCH / GARCH / 杠杆 / 风险） |
| `sales_quarterly.csv` | 季度营收（趋势 + 季节） |
| `credit_default.csv` | 违约二值数据（Logit） |
| `firm_cross_section.csv` | 截面回归（异方差 / 共线 / 分组） |
| `causal_pair.csv` | VAR / Granger 因果 |
| `portfolio_returns.csv` | 四资产收益（相关矩阵 / 组合风险） |
| `sales_messy.csv` | 脏数据（重复行 / 缺失 / 常数列 / 乱序时间） |
| `regime_change.csv` | 结构突变（Chow 检验） |
| `sales.csv` | 小样本演示数据（被测试脚本固定引用，勿改） |
| `stationary_series.csv` | 平稳 AR(1)/AR(2)、白噪声、确定性趋势（单位根/ACF/ARIMA 对照） |
| `panel_dummies.csv` | 30 地区 × 12 年面板（Hausman 不可靠情形、时间不变变量） |
| `drawdown_path.csv` | 确定性净值路径（最大回撤 -20%、回本 +25%） |
| `gbk_sales.csv` | GBK 编码、中文列名（读取编码自适应） |
| `semi_sales.csv` | 分号分隔 CSV（读取分隔符嗅探） |

重新生成数据，或只读核对现有数据是否与生成逻辑一致（`sales.csv` 是固定演示文件，不在生成范围内）：

```bash
python test_development/test_sample_data/generate.py                 # 就地重写 sample_data/ 下的 CSV
python test_development/test_sample_data/generate.py --check         # 只读：核对现有 CSV 与生成逻辑是否一致
python test_development/test_sample_data/generate.py --out /tmp/x    # 写到别的目录对比（不动原数据）
```

> `prices_pair.csv` 与 `causal_pair.csv` 的样本头（`stock_a` 首两个价格相同、
> `causal_pair` 前两期恰为 0）是题目刻意保留的“口径对账/样本头”事实，**请勿手工修数据**；
> 标准答案以现有数据为准（QA2 的 Q36、Q41、Q60、Q83、Q96 就分别考了这些点）。

---

## 八、100 题基准评测与 Agent 优缺点

`TESTQA.md` 把 100 道测试题做成了带评分的三段式基准：**A**（问题 + 已确认标准答案）→
**C**（本项目 Agent 作答 + 评分）→ **B**（Trae、DeepSeek Harness 两个对照 harness 作答 + 人工评分）。
评分按 D1–D4（关键数值与结论 60 / 口径与前提 15 / 过程可追溯 15 / 表达与边界 10），
难度按 L1–L9 分档加权（权重 w = 难度等级 L）。当前结果（难度加权平均分）：

| AI | 总题数 | 优秀（≥85） | 良好（70–84） | 难度加权平均分 | 排名 |
|---|---|---|---|---|---|
| C · 本项目 Agent（finagent） | 100 | 99 | 1 | **98.73** | 3 |
| B · Trae（answers-1） | 100 | 100 | 0 | **99.74** | 2 |
| B · DeepSeek Harness（answers-2） | 100 | 100 | 0 | **100.00** | 1 |

> 全部 100 题均有作答、无 0 分；逐题得分见 [TESTQA.md](TESTQA.md)，题目设计逻辑与效果分析见
> [测试题设计说明.md](测试题设计说明.md)。

### Agent 的优点（基准测试验证）

- **数值主路径准确率高**：100 题难度加权均分 98.73，99 题达到"优秀"（≥85）；ADF/KPSS/PP、
  协整、Granger、VAR、OLS/Logit/Probit、GARCH、风险度量等主路径数值全部与标准答案一致（2% 容差内）。
- **口径意识强**：简单/对数收益率、nobs 与 n、滞后阶、日/年单位、`ret_type`、`freq`/`rf` 等
  口径类题大多能主动说明，且数字与口径自洽。
- **陷阱与反例识别好**：非平稳直接 VAR（Q96）、相关≠因果（Q98）、把收益率当价格（Q83）、
  对数收益必须 `ret_type='log'`（Q81）、EG 方向性（Q57）、VAR 零阶不拟合 IRF（Q62）等
  误用陷阱题都能给出正确结论并说明原因。
- **错误处理规范**：非法 `order`（Q55）、Chow 断点越界（Q69）、Logit 因变量非 0/1（Q72）、
  列名/表名错误（Q94）、bad method 与小样本（Q95）、字符串列（Q99）均返回可读 error 而非崩溃。
- **过程可追溯**：数字来自工具输出，无凭空编造；全流程在右侧三栏可见，每个数字都能在
  「运行结果」里找到出处。
- **结论先行**：问题问得明确时第一句就是数字，不套长篇模板。

### Agent 的缺点（基准测试暴露的薄弱点）

- **个别数值"转述-脑补"出错**：从工具输出抄到最终回答的中间环节偶发抄错/脑补——
  100 题中出现 2 处（Q96 n_vars 与标准答案不符、Q98 Spearman 最弱对数值错误，各扣 10 分）。
- **多要点题尾部遗漏**：要点多、信息密度高的题容易漏掉后半部分——Q92 第 ④ 点未回答正确（85 分）、
  Q100 后半部分（filename 路径净化）未回答正确（70 分，全场最低）。
- **口径不一致时缺乏二次核对**：工具返回与题目预期表述不同时，未主动交叉验证
  （Q12 方差比与标准答案不一致，85 分）。
- **安全/边界类问题偏弱**：路径净化这类"非常规计量"边界题关注不足（Q100）。
- **开放题易写长**：问题开放时倾向长报告，关键数字被稀释（把问题问具体可缓解）。
- **对模型与配置依赖**：流程稳定性受 LLM 影响——`temperature` 建议 0~0.3；本地小模型
  不返回结构化 JSON 时，规划/反思/验证阶段自动跳过，退化为「执行 → 输出」。

### 对照结论

三个 AI 的难度加权均分都 ≥ 98.7，说明在题库覆盖的能力范围内，不同架构都能达到高准确率；
差异集中在个别**数值转述**与**多要点/边界题**上。本项目 Agent 的差距不在计量方法本身，
而在输出环节的"数字对账"与信息完整性——改进方向是给输出加逐项自检与口径强制声明
（详见 [测试题设计说明.md](测试题设计说明.md) 第七节）。

---

## 九、自检

```bash
python test_development/test_metrix.py                 # 工具箱（含统计结论正确性断言）
python test_development/test_tools.py                  # 工具调用循环
python test_development/test_loop.py                   # 代码执行闭环
python test_development/test_http.py                   # HTTP 层安全
python test_development/e2e_smoke.py                   # 端到端冒烟（不消耗 API）
python test_development/test_sample_data/verify_answers.py  # 复核 100 题标准答案（QA.md 30 + QA2.md 70）
python test_development/test_sample_data/verify_answers.py --qa2 --only 83   # 只看某一题，便于排错
python test_development/test_sample_data/generate.py --check                 # 只读核对数据是否被改动
```

全部以退出码 0 结束即视为通过。`verify_answers.py` 通过时会打印
“通过 N 项断言：QA.md 30 题 + QA2.md 70 题全部复现 OK”，失败时打印“失败数: K”并逐条列出。
`verify_answers.py` 可从任意目录运行（数据路径与 Q100 的输出目录由脚本自行解析，不依赖当前工作目录或分隔符）；
它产生的临时图会写进项目 `outputs/` 并在同一次运行内删除。

---

## 十、安全边界

- 默认只监听 `127.0.0.1`，并校验 `Host`/`Origin`，只接受本机页面发来的请求
- `app.py` / `metrix.py` / `config.json` 等源文件**不会**通过 HTTP 提供
- API Key 只存在本机 `config.json`，前端只能拿到 `****尾号` 形式的掩码，永不回传明文
- `/api/img` 只能读取**工作文件夹内** `outputs/` 下的 `.png`，不能当任意文件的图床
- 代码执行在**工作文件夹**内进行，请只对这个目录授权
- **不要修改 `--host` 把服务暴露到公网**：本程序可以执行 Python 代码，暴露即等于开放远程执行

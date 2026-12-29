# -*- coding: utf-8 -*-
"""test_loop.py —— 决策循环的确定性测试（用桩 chat 替代真实 LLM，不消耗 API）。
运行：py test_loop.py
"""
import os
import app

SEED_CODE = ("```python\n"
             "import pandas as pd\n"
             "df = pd.read_csv('sample_data/sales.csv')\n"
             "print(describe_stats(df, 'revenue'))\n"
             "print('IMG:' + plot_series(df['revenue'], title='revenue')['file'])\n"
             "```")


def fake_chat(messages, cfg, tools=None):
    has_code = any(m.get("role") == "assistant" for m in messages)
    if not has_code:
        return {"content": SEED_CODE, "tool_calls": None}
    return {"content": "收入均值 10099.54，标准差 2893.04，均值略大于中位数，数据略微右偏；图表已保存并展示。",
            "tool_calls": None}

app.chat = fake_chat
res = app.agent([{"role": "user", "content": "对 revenue 做描述统计并画图"}], app.ROOT, app.load_config())

assert res["reply"], "reply 为空"
assert len(res["steps"]) == 1, "应只有一轮代码执行"
s = res["steps"][0]
assert s["type"] == "code", "步骤类型应为 code"
assert s["ok"] is True, f"执行应成功: {s['output']}"
assert "均值" in s["output"] or "mean" in s["output"], "输出应包含统计结果"
assert "IMG:" in s["output"], "输出应包含 IMG 标记"
print("回复:", res["reply"])
print("步骤数:", len(res["steps"]), "| ok:", s["ok"], "| 退出码:", s["exit_code"], "| 耗时:", s["elapsed_s"], "s")
print("meta:", res["meta"])
# 清理测试生成的图表（outputs/ 目录）
import re
for m in re.finditer(r"IMG:\s*([\w./\-]+\.png)", s["output"]):
    p = os.path.join(app.ROOT, m.group(1))
    if os.path.isfile(p):
        os.remove(p)
        print("已清理:", p)
print("闭环测试通过 OK")

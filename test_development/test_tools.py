# -*- coding: utf-8 -*-
"""test_tools.py —— 工具调用循环的确定性测试（桩 chat 返回 tool_calls，不消耗 API）。
运行：py test_tools.py
"""
import json
import app
import metrix


def fake_chat(messages, cfg, tools=None):
    tool_rounds = sum(1 for m in messages if m.get("tool_calls"))
    if tool_rounds == 0:
        return {"content": "", "tool_calls": [
            {"id": "call_1", "function": {"name": "load_data",
                                          "arguments": json.dumps(
                                              {"path": "sample_data/sales.csv", "name": "sales"})}}]}
    if tool_rounds == 1:
        return {"content": "", "tool_calls": [
            {"id": "call_2", "function": {"name": "describe_stats",
                                          "arguments": json.dumps({"df": "sales", "col": "revenue"})}}]}
    return {"content": "收入均值 10099.54，中位数 9728.50，均值略大于中位数，数据略微右偏。",
            "tool_calls": None}


app.chat = fake_chat
res = app.agent([{"role": "user", "content": "对 revenue 做描述统计"}], app.ROOT,
                {**app.load_config(), "flow": False})

assert res["reply"], "回复为空"
assert len(res["steps"]) == 2, f"应有 2 个工具步骤，实际 {len(res['steps'])}"
s1, s2 = res["steps"]
assert s1["type"] == "tool" and s1["name"] == "load_data" and s1["ok"], "第 1 步 load_data 应成功"
assert s2["type"] == "tool" and s2["name"] == "describe_stats" and s2["ok"], "第 2 步 describe_stats 应成功"
assert "mean" in s2["output"], "describe_stats 输出应包含统计量"
assert "右偏" in res["reply"] or "均值" in res["reply"], "回复应为中文总结"

print("回复:", res["reply"])
print("步骤:", [(s["name"], s["ok"], s["elapsed_s"]) for s in res["steps"]])
print("meta:", res["meta"])

# --- 健壮性：未知工具 / 非法参数 / 参数名错拼都应是「失败但可继续」，而不是抛异常 ---
metrix.DATA_STORE.clear()
rounds = {"n": 0}


def bad_chat(messages, cfg, tools=None):
    rounds["n"] += 1
    if rounds["n"] == 1:
        return {"content": "", "tool_calls": [
            {"id": "c1", "function": {"name": "no_such_tool", "arguments": "{}"}},
            {"id": "c2", "function": {"name": "describe_stats", "arguments": "{not json"}},
            {"id": "c3", "function": {"name": "describe_stats",
                                      "arguments": json.dumps({"df": "nope", "col": "x", "bogus": 1})}},
        ]}
    return {"content": "工具调用失败，已说明原因。", "tool_calls": None}


app.chat = bad_chat
res2 = app.agent([{"role": "user", "content": "测试错误路径"}], app.ROOT,
                 {**app.load_config(), "flow": False})
bad = [s for s in res2["steps"] if s["type"] == "tool"]
assert len(bad) == 3, "3 个工具调用都应有步骤记录"
assert all(not s["ok"] for s in bad), "3 个调用都应标记失败"
assert "未知工具" in bad[0]["output"], "未知工具应给出中文提示"
assert "不是合法 JSON" in bad[1]["output"] or "JSON" in bad[1]["output"], "非法参数应被识别"
assert "已忽略未知参数" in bad[2]["output"], "错拼参数应被忽略并提示"
print("错误路径 3/3 均被安全处理")

# --- 模型服务异常时也要返回可读提示并保留步骤 ---
def broken_chat(messages, cfg, tools=None):
    raise app.ModelError("无法连接模型服务：测试用例")


app.chat = broken_chat
res3 = app.agent([{"role": "user", "content": "x"}], app.ROOT,
                 {**app.load_config(), "flow": False})
assert res3.get("error") and "无法连接模型服务" in res3["reply"], "应返回可读的模型服务错误"
print("模型服务异常可读:", res3["reply"][:40])

metrix.DATA_STORE.clear()
print("工具调用闭环测试通过 OK")

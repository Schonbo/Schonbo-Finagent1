# -*- coding: utf-8 -*-
"""e2e_smoke.py —— 端到端冒烟测试（不消耗 API：临时把 LLM 配置指向本地桩服务）。

流程：起桩 LLM（OpenAI 兼容 + Ollama 两种协议）-> 起 finagent -> 走真实 HTTP 接口
-> 断言工具调用、代码执行、图表落盘与展示链路都通。
运行：py e2e_smoke.py
"""
import json
import os
import threading
import time
import urllib.request
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import app

WORK = os.path.join(app.ROOT, "sample_data")


def _looks_like_exec_feedback(m):
    """识别 app.exec_result 注入的「执行结果：」反馈（模拟真实模型据此进入总结阶段）。"""
    c = m.get("content")
    return isinstance(c, str) and c.startswith("执行结果：")


# ---------------------------------------------------------------------------
# 桩 LLM：按请求内容决定下一步动作（工具调用 / 代码 / 总结）
# ---------------------------------------------------------------------------
class StubLLM(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        msgs = body.get("messages") or []
        n_tool = sum(1 for m in msgs if m.get("tool_calls"))
        n_toolmsg = sum(1 for m in msgs if m.get("role") == "tool")
        n_user = sum(1 for m in msgs if m.get("role") == "user")
        provider = "ollama" if self.path.endswith("/api/chat") else "openai"

        if n_user <= 1 and n_tool == 0:
            reply = {"content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {
                    "name": "load_data",
                    "arguments": json.dumps({"path": "sales.csv", "name": "sales"})}}]}
        elif n_toolmsg == 1:
            reply = {"content": "", "tool_calls": [
                {"id": "c2", "type": "function", "function": {
                    "name": "describe_stats",
                    "arguments": json.dumps({"df": "sales", "col": "revenue"})}}]}
        elif any(_looks_like_exec_feedback(m) for m in msgs):
            # 已经收到过一次「执行结果：」，说明代码跑过了 -> 进入总结阶段
            reply = {"content": "结论：revenue 均值约 1.01 万，右偏；图表已生成。", "tool_calls": None}
        elif n_toolmsg >= 2:
            # 让模型走「写代码」分支：输出一个会生成图表的 python 代码块
            # 注意：子进程是独立解释器，不像交互式 REPL 那样缓存上一段的 df，
            # 正确写法是自包含（加载表 + 计算 + 画图），这里顺便验证引导头与 metrix 可用。
            code = ("t = load_data('sales.csv', name='sales')\n"
                    "df = DATA_STORE['sales']\n"
                    "print('mean=', round(df['revenue'].mean(), 2))\n"
                    "print('IMG:' + plot_series(df, cols='revenue', title='revenue')['file'])\n")
            reply = {"content": "```python\n" + code + "```", "tool_calls": None}
        else:
            reply = {"content": "结论：已获取数据概览。", "tool_calls": None}

        if provider == "ollama":
            out = {"model": body.get("model"), "message": {"role": "assistant",
                   "content": reply["content"], "tool_calls": reply["tool_calls"]}}
        else:
            out = {"id": "x", "choices": [{"index": 0, "message": {
                "role": "assistant",
                "content": reply["content"] or None,
                "tool_calls": reply["tool_calls"]}}]}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


stub = ThreadingHTTPServer(("127.0.0.1", 0), StubLLM)
stub_port = stub.server_address[1]
threading.Thread(target=stub.serve_forever, daemon=True).start()
STUB = f"http://127.0.0.1:{stub_port}"

harness = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
harness.daemon_threads = True
hport = harness.server_address[1]
threading.Thread(target=harness.serve_forever, daemon=True).start()
BASE = f"http://127.0.0.1:{hport}"

fails = 0


def check(name, cond, extra=""):
    global fails
    print(("[OK]   " if cond else "[FAIL] ") + name + ("" if cond else f"  <- {extra}"))
    if not cond:
        fails += 1


def post(path, payload):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(BASE + path, data=data,
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=20) as r:
        return r.status, r.read(), r.headers.get("Content-Type", "")


def run_protocol(provider, label):
    cfg_path = app.CONFIG_PATH
    backup = open(cfg_path, "rb").read() if os.path.isfile(cfg_path) else None
    try:
        app.save_config({"provider": provider, "model": "stub-model",
                         "api_base": STUB, "api_key": "sk-stub-12345678", "temperature": 0.0})
        res = post("/api/chat", {"session": f"e2e-{provider}", "dir": WORK, "message": "分析 revenue"})
        steps = res.get("steps") or []
        tools = [s for s in steps if s["type"] == "tool"]
        codes = [s for s in steps if s["type"] == "code"]
        check(f"[{label}] 工具调用成功 load_data/describe_stats",
              len(tools) >= 2 and all(s["ok"] for s in tools), json.dumps(tools, ensure_ascii=False)[:300])
        check(f"[{label}] 代码块被执行且成功", len(codes) == 1 and codes[0]["ok"],
              (codes[0]["output"][:300] if codes else "无代码步骤"))
        check(f"[{label}] 代码输出含统计结果", codes and "mean=" in codes[0]["output"])
        check(f"[{label}] 代码输出含 IMG 标记", codes and "IMG:" in codes[0]["output"])
        if codes and "IMG:" in codes[0]["output"]:
            png = codes[0]["output"].split("IMG:")[-1].strip().splitlines()[0].strip()
            check(f"[{label}] 图表文件已落盘", os.path.isfile(os.path.join(WORK, png)), png)
            st, data, ctype = get("/api/img?dir=" + urllib.parse.quote(WORK) + "&name=" + urllib.parse.quote(png))
            check(f"[{label}] 图表可通过 HTTP 展示", st == 200 and data[:8] == b"\x89PNG\r\n\x1a\n" and "png" in ctype)
            try:
                os.remove(os.path.join(WORK, png))
            except OSError:
                pass
        check(f"[{label}] 最终回复为中文总结", "结论" in (res.get("reply") or ""), res.get("reply"))
        check(f"[{label}] 未返回错误字段", not res.get("error"), res.get("error"))
    finally:
        if backup is not None:
            app.save_config(json.loads(backup.decode("utf-8")))
        app.SESSIONS.clear()


try:
    run_protocol("online", "OpenAI 兼容")
    run_protocol("ollama", "Ollama 原生")
    # 空 api_base 必须给出可读错误，而不是 Traceback
    backup = open(app.CONFIG_PATH, "rb").read() if os.path.isfile(app.CONFIG_PATH) else None
    try:
        app.save_config({"provider": "online", "model": "m", "api_base": "", "api_key": ""})
        res = post("/api/chat", {"session": "e2e-bad", "dir": WORK, "message": "hi"})
        check("空 api_base 返回可读错误", "API Base" in (res.get("reply") or ""), res.get("reply"))
    finally:
        if backup is not None:
            app.save_config(json.loads(backup.decode("utf-8")))
finally:
    stub.shutdown()
    harness.shutdown()

print("\n失败数:", fails)
raise SystemExit(1 if fails else 0)

# -*- coding: utf-8 -*-
"""test_http.py —— HTTP 层测试：静态目录泄露、密钥回传、Host/Origin 校验、会话并发、图片越权。
运行：py test_http.py（会在随机端口临时起服务，不访问外网）
"""
import json
import os
import threading
import urllib.error
import urllib.parse
import urllib.request
from http.server import ThreadingHTTPServer

import app

HOST, PORT = "127.0.0.1", 8791
httpd = ThreadingHTTPServer((HOST, PORT), app.Handler)
httpd.daemon_threads = True
threading.Thread(target=httpd.serve_forever, daemon=True).start()
BASE = f"http://{HOST}:{PORT}"

# 配置测试会写 config.json：先备份，结束后原样恢复，避免污染用户配置
_config_backup = None
if os.path.isfile(app.CONFIG_PATH):
    with open(app.CONFIG_PATH, "rb") as f:
        _config_backup = f.read()

fails = 0


def check(name, cond, extra=""):
    global fails
    ok = bool(cond)
    print(("[OK]   " if ok else "[FAIL] ") + name + ("" if ok else f"  <- {extra}"))
    if not ok:
        fails += 1


def get(path, headers=None):
    req = urllib.request.Request(BASE + path, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def post(path, payload, headers=None):
    data = json.dumps(payload).encode()
    hdrs = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(BASE + path, data=data, headers=hdrs, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


try:
    # 1) 只服务 index.html：源码与配置绝不能通过静态服务拿到
    st, body = get("/")
    check("首页 200 且返回 HTML", st == 200 and b"<html" in body.lower())
    for leak in ("/config.json", "/metrix.py", "/app.py", "/requirements.txt", "/test_metrix.py"):
        st, _ = get(leak)
        check(f"静态泄露已封堵 {leak}", st == 404, f"status={st}")

    # 2) /api/config 不回传明文 api_key
    st, body = get("/api/config")
    cfg = json.loads(body)
    check("/api/config 可用", st == 200 and "provider" in cfg)
    real_key = app.load_config().get("api_key") or ""
    check("/api/config 不泄露明文 api_key", (not cfg.get("api_key")) and
          (not real_key or cfg.get("api_key") != real_key))
    check("/api/config 提供 has_api_key 标记", "has_api_key" in cfg)

    # 3) Host / Origin 校验（防 DNS rebinding 与跨站直连）
    st, _ = get("/api/config", {"Host": "evil.example.com"})
    check("伪造 Host 被拒", st == 403, f"status={st}")
    st, _ = post("/api/config", {"model": "x"}, {"Origin": "https://evil.example.com"})
    check("跨站 Origin 被拒", st == 403, f"status={st}")
    st, _ = get("/api/config", {"Host": f"localhost:{PORT}"})
    check("localhost Host 允许", st == 200, f"status={st}")

    # 4) 图片越权：只允许 <工作目录>/outputs/*.png
    st, _ = get("/api/img?dir=" + urllib.parse.quote(app.ROOT) + "&name=config.json")
    check("非 png 文件名被拒", st == 400 or st == 404, f"status={st}")
    st, _ = get("/api/img?dir=" + urllib.parse.quote(app.ROOT) + "&name=" + urllib.parse.quote("../x.png"))
    check("带 .. 的文件名被拒", st == 400, f"status={st}")
    bad_dir = os.path.join(app.ROOT, "sample_data")
    st, _ = get("/api/img?dir=" + urllib.parse.quote(bad_dir) + "&name=sales.csv")
    check("非 outputs 目录的读取被拒", st in (400, 404), f"status={st}")
    # 正常图表：工具返回 'outputs/xxx.png'，前端按这个路径请求，必须能取到
    import metrix
    img = metrix.plot_series(__import__("pandas").Series([1.0, 2.0, 1.5, 3.0]), filename="http_test_chart")
    try:
        st, body = get("/api/img?dir=" + urllib.parse.quote(app.ROOT) +
                       "&name=" + urllib.parse.quote(img["file"]))
        check("outputs/ 前缀的图表可正常展示", st == 200 and body[:8] == b"\x89PNG\r\n\x1a\n",
              f"status={st}")
    finally:
        try:
            os.remove(img["path"])
        except OSError:
            pass

    # 5) 请求体校验
    st, _ = post("/api/chat", {})
    check("空消息 400", st == 400, f"status={st}")
    st, _ = post("/api/chat", {"message": "hi", "dir": os.path.join(app.ROOT, "no_such_dir")})
    check("不存在的目录 400", st == 400, f"status={st}")
    req = urllib.request.Request(BASE + "/api/chat", data=b"not json",
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        urllib.request.urlopen(req, timeout=5)
        st = 200
    except urllib.error.HTTPError as e:
        st = e.code
    check("非法 JSON 400", st == 400, f"status={st}")

    # 6) 会话并发保护：处理中再发应是 409 而不是排队/覆盖
    app.chat = lambda messages, cfg, tools=None: (time_sleep(), {"content": "ok", "tool_calls": None})[1]
    results = {}

    def slow_send():
        results["first"] = post("/api/chat", {"session": "sess-test", "message": "快", "dir": app.ROOT})

    def time_sleep():
        import time as _t
        _t.sleep(1.0)

    th = threading.Thread(target=slow_send)
    th.start()
    import time as _t
    _t.sleep(0.25)
    st_second, body_second = post("/api/chat", {"session": "sess-test", "message": "再发", "dir": app.ROOT})
    th.join()
    check("同一会话并发请求返回 409", st_second == 409, f"status={st_second}")
    check("首次请求正常完成", results.get("first", (None,))[0] == 200)

    # 7) 会话历史恢复 & 重置
    app.chat = lambda messages, cfg, tools=None: {"content": "好的", "tool_calls": None}
    post("/api/chat", {"session": "sess-h", "message": "你好", "dir": app.ROOT})
    st, body = get("/api/history?session=sess-h")
    msgs = json.loads(body)["messages"]
    check("历史包含 user/assistant", [m["role"] for m in msgs] == ["user", "assistant"])
    check("历史里不返回 steps 给模型（内部字段仍在但结构正确）", isinstance(msgs[1].get("steps"), list))
    post("/api/reset", {"session": "sess-h"})
    st, body = get("/api/history?session=sess-h")
    check("重置后历史为空", json.loads(body)["messages"] == [])

    # 8) 配置保存：空 api_key 不覆盖已有密钥
    st, body = post("/api/config", {"api_key": "", "model": "same-model"})
    check("保存配置成功", st == 200, f"status={st}")
    after = app.load_config()
    check("留空 api_key 不会清空已存密钥", after.get("api_key") == real_key)
finally:
    httpd.shutdown()
    if _config_backup is not None:
        with open(app.CONFIG_PATH, "wb") as f:
            f.write(_config_backup)

print("\n失败数:", fails)
raise SystemExit(1 if fails else 0)

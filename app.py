# -*- coding: utf-8 -*-
"""finagent：自然语言 -> LLM -> 金融计量工具箱 / Python -> 结果总结 的最小闭环。

- 会话持久化、请求日志、LLM 错误分类、执行器增强、图表展示、历史恢复
- 结构化工具调用（function calling，失败自动回退到 ```python 代码执行）
- 跨平台：Windows / macOS 均可运行（盘符与字体已适配）
- 安全：只监听回环地址、只服务 index.html、api_key 不明文回传、Host/Origin 校验、
  工具白名单、请求体上限、会话繁忙保护
"""
import argparse
import inspect
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

from prompts import (build_system, exec_result, plan_message, reflect_message, report_message,
                     verify_message, PLAN_PROMPT, REFLECT_PROMPT, VERIFY_PROMPT)
from metrix import TOOL_SCHEMAS, TOOL_NAMES

ROOT = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(ROOT, "config.json")
DEFAULT_CONFIG = {
    "provider": "ollama",                 # ollama | online
    "model": "gemma4:e4b",                # 当前使用的模型
    "models": ["gemma4:e4b"],             # 本地备选模型（可多选）
    "api_base": "http://localhost:11434", # online 时填 https://xxx/v1
    "api_key": "",
    "temperature": 0.2,
}
CODE_RE = re.compile(r"```(?:python|py)?[ \t]*\r?\n?(.*?)```", re.S)

_cfg_lock = threading.Lock()
_sess_lock = threading.RLock()
SESSIONS = OrderedDict()  # session_id -> {"messages": [...], "busy": False}
MAX_SESSIONS = 100        # 会话数上限（超出淘汰最久未使用）
MAX_HISTORY = 40          # 每会话保留消息条数
MAX_ROUNDS = 8            # 决策循环轮数上限（工具调用多轮）
MAX_TOOL_CALLS = 6        # 单轮最多执行的工具调用数
LLM_TIMEOUT = 180         # 单次 LLM 请求超时（秒）
EXEC_TIMEOUT = 120        # 代码执行超时（秒）
MAX_BODY = 2 * 1024 * 1024  # 请求体上限
ALLOWED_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]"}

# 注入到生成代码开头的引导头：把工具箱所在目录加入 sys.path 并导入 metrix。
BOOTSTRAP = f"""import sys as _s
_s.path.insert(0, {ROOT!r})
import matplotlib
matplotlib.use('Agg')
try:
    from metrix import *
    print('[toolbox] 计量工具箱已加载')
except Exception as _e:
    print('[toolbox] 警告: 计量工具箱未加载: {{_e!r}}')
"""


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
def load_config():
    with _cfg_lock:
        try:
            with open(CONFIG_PATH, encoding="utf-8") as f:
                cfg = {**DEFAULT_CONFIG, **json.load(f)}
        except Exception:
            cfg = dict(DEFAULT_CONFIG)
    return cfg


def save_config(cfg):
    allowed = {k: cfg[k] for k in DEFAULT_CONFIG if k in cfg}
    with _cfg_lock:
        tmp = CONFIG_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(allowed, f, ensure_ascii=False, indent=2)
        os.replace(tmp, CONFIG_PATH)
    return allowed


def public_config(cfg):
    """返回给前端的安全配置：不回传明文 api_key，只给是否存在与尾号提示。"""
    out = {k: v for k, v in cfg.items() if k != "api_key"}
    key = cfg.get("api_key") or ""
    out["has_api_key"] = bool(key)
    out["api_key_hint"] = ("****" + key[-4:]) if len(key) >= 8 else ("****" if key else "")
    out["api_key"] = ""          # 前端表单里留空 = 不修改
    return out


def log(kind, **kw):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {kind} " + " ".join(f"{k}={v}" for k, v in kw.items()), flush=True)


# ---------------------------------------------------------------------------
# LLM 调用
# ---------------------------------------------------------------------------
class ModelError(ValueError):
    """模型服务相关错误（带中文可读提示）。"""


def _content_text(content):
    """兼容 content 为字符串 / [{type:text,text:...}] 两种返回形式。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict) and isinstance(p.get("text"), str):
                parts.append(p["text"])
            elif isinstance(p, str):
                parts.append(p)
        return "".join(parts)
    return "" if content is None else str(content)


def _post_json(url, payload, headers, timeout):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    try:
        return json.loads(raw.decode("utf-8", "replace"))
    except json.JSONDecodeError:
        raise ModelError(f"模型服务返回的不是 JSON（前 200 字符）：{raw[:200]!r}")


def chat(messages, cfg, tools=None):
    """调用 LLM（Ollama / OpenAI 兼容），支持 tools（function calling）。

    返回 {"content": str, "tool_calls": [{"id","type","function":{"name","arguments"}}] | None}。
    失败时抛出带中文提示的 ModelError。
    """
    provider = cfg.get("provider", "ollama")
    model = (cfg.get("model") or "").strip()
    if not model:
        raise ModelError("未配置模型：请点右上 ⚙ 选择或填写模型名")
    temperature = float(cfg.get("temperature", 0.2) or 0.2)
    if provider == "ollama":
        base = (cfg.get("api_base") or "http://localhost:11434").rstrip("/")
        url = base + "/api/chat"
        payload = {"model": model, "messages": messages, "stream": False,
                   "options": {"temperature": temperature}}
        headers = {"Content-Type": "application/json"}
    else:
        base = (cfg.get("api_base") or "").strip().rstrip("/")
        if not base:
            raise ModelError("在线 API 需要填写 API Base（如 https://api.deepseek.com）")
        url = base + "/chat/completions"
        payload = {"model": model, "messages": messages, "stream": False,
                   "temperature": temperature}
        headers = {"Content-Type": "application/json",
                   "Authorization": "Bearer " + (cfg.get("api_key") or "")}
    if tools:
        payload["tools"] = tools
    data = None
    last_err = None
    for attempt in range(3):
        try:
            data = _post_json(url, payload, headers, LLM_TIMEOUT)
            break
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", "replace")[:300]
            except Exception:
                pass
            if e.code in (401, 403):
                raise ModelError(f"模型服务鉴权失败（HTTP {e.code}）：请检查 api_key 是否正确/有权限 {detail}")
            if e.code == 404:
                raise ModelError(f"模型或接口不存在（HTTP 404）：请检查 api_base 与模型名 {detail}")
            if e.code == 429 or 500 <= e.code < 600:
                last_err = f"HTTP {e.code} {detail}"
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise ModelError(f"模型服务暂时不可用（{last_err}），已重试 3 次")
            raise ModelError(f"模型服务返回错误（HTTP {e.code}）：{e.reason or ''} {detail}")
        except (TimeoutError, OSError) as e:
            # socket.timeout 是 TimeoutError 的子类；URLError 会被 OSError 捕获
            last_err = str(e)
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise ModelError(f"无法连接模型服务或请求超时：{e}（请检查 api_base、网络与是否已启动 Ollama）")
        except ModelError:
            raise
    if data is None:
        raise ModelError(f"模型服务调用失败：{last_err}")
    if isinstance(data, dict) and data.get("error"):
        raise ModelError(f"模型服务返回错误：{str(data['error'])[:300]}")

    if provider == "ollama":
        msg = data.get("message")
        if not isinstance(msg, dict):
            raise ModelError(f"Ollama 返回格式异常：{str(data)[:200]}")
    else:
        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            raise ModelError(f"模型返回格式异常（缺少 choices）：{str(data)[:200]}")
        msg = choices[0].get("message") or {}
    tool_calls = msg.get("tool_calls") or None
    normalized = []
    if tool_calls:
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            args = fn.get("arguments")
            if isinstance(args, dict):          # Ollama 直接给 dict
                args = json.dumps(args, ensure_ascii=False)
            normalized.append({
                "id": tc.get("id") or f"call_{len(normalized)}",
                "type": "function",
                "function": {"name": fn.get("name") or "", "arguments": args or "{}"},
            })
    return {"content": _content_text(msg.get("content")), "tool_calls": normalized or None}


def chat_stream(messages, cfg):
    """流式调用 LLM，逐块 yield {"delta": 文本片段}。

    只用于「最终报告」这类纯文本生成（不传 tools）；工具调用轮次仍用 chat()，
    因为 function calling 的增量分片解析容易出错、收益也低。
    失败时抛 ModelError（与 chat 一致）。
    """
    provider = cfg.get("provider", "ollama")
    model = (cfg.get("model") or "").strip()
    if not model:
        raise ModelError("未配置模型：请点右上 ⚙ 选择或填写模型名")
    temperature = float(cfg.get("temperature", 0.2) or 0.2)
    if provider == "ollama":
        base = (cfg.get("api_base") or "http://localhost:11434").rstrip("/")
        url = base + "/api/chat"
        payload = {"model": model, "messages": messages, "stream": True,
                   "options": {"temperature": temperature}}
        headers = {"Content-Type": "application/json"}
    else:
        base = (cfg.get("api_base") or "").strip().rstrip("/")
        if not base:
            raise ModelError("在线 API 需要填写 API Base（如 https://api.deepseek.com）")
        url = base + "/chat/completions"
        payload = {"model": model, "messages": messages, "stream": True,
                   "temperature": temperature}
        headers = {"Content-Type": "application/json",
                   "Authorization": "Bearer " + (cfg.get("api_key") or "")}
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        resp = urllib.request.urlopen(req, timeout=LLM_TIMEOUT)
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = e.read().decode("utf-8", "replace")[:300]
        except Exception:
            pass
        if e.code in (401, 403):
            raise ModelError(f"模型服务鉴权失败（HTTP {e.code}）：请检查 api_key {detail}")
        if e.code == 404:
            raise ModelError(f"模型或接口不存在（HTTP 404）：请检查 api_base 与模型名 {detail}")
        raise ModelError(f"模型服务返回错误（HTTP {e.code}）：{detail}")
    except (TimeoutError, OSError) as e:
        raise ModelError(f"无法连接模型服务或请求超时：{e}")
    with resp:
        if provider == "ollama":
            for raw in resp:                      # NDJSON：每行一个 JSON
                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if obj.get("error"):
                    raise ModelError(f"模型服务返回错误：{str(obj['error'])[:300]}")
                msg = obj.get("message") or {}
                text = _content_text(msg.get("content"))
                if text:
                    yield {"delta": text}
                if obj.get("done"):
                    break
        else:
            for raw in resp:                      # SSE：data: {...}
                line = raw.decode("utf-8", "replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if obj.get("error"):
                    raise ModelError(f"模型服务返回错误：{str(obj['error'])[:300]}")
                choices = obj.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                text = _content_text(delta.get("content"))
                if text:
                    yield {"delta": text}


# ---------------------------------------------------------------------------
# 执行器
# ---------------------------------------------------------------------------
def run_tool(name, args, cwd):
    """在服务进程内执行 metrix 工具（load_data 注入 base_dir、plot_series 注入 save_dir）。"""
    import metrix
    t0 = time.time()
    if name not in TOOL_NAMES:
        return {"ok": False, "output": json.dumps({"error": f"未知工具：{name}"}, ensure_ascii=False),
                "elapsed_s": 0.0}
    fn = getattr(metrix, name)
    if not isinstance(args, dict):
        args = {}
    # 丢弃模型臆造的参数，保留函数真正接受的键（避免 TypeError 直接失败）
    accepted = set(inspect.signature(fn).parameters)
    cleaned, dropped = {}, []
    for k, v in args.items():
        if k in accepted:
            cleaned[k] = v
        else:
            dropped.append(k)
    if name == "load_data" and "base_dir" not in cleaned:
        cleaned["base_dir"] = cwd
    if name == "plot_series" and "save_dir" not in cleaned:
        cleaned["save_dir"] = cwd
    try:
        out = fn(**cleaned)
        ok = not (isinstance(out, dict) and out.get("error"))
    except Exception as e:
        out, ok = {"error": f"{type(e).__name__}: {e}"}, False
    try:
        text = json.dumps(out, ensure_ascii=False, default=str)
    except Exception:
        text = str(out)
    if dropped:
        text += f"\n（已忽略未知参数：{dropped}；可用参数：{sorted(accepted)}）"
    if len(text) > 8000:
        text = text[:8000] + "……(结果过长已截断)"
    return {"ok": ok, "output": text, "elapsed_s": round(time.time() - t0, 2)}


def run_python(code, cwd):
    """把模型给的代码写成临时 .py，在指定目录用子进程执行。返回结构化结果。"""
    if not code or not code.strip():
        return {"ok": False, "exit_code": None, "elapsed_s": 0.0,
                "stdout": "", "stderr": "空代码", "output": "空代码"}
    fd, path = tempfile.mkstemp(suffix=".py", text=True)
    os.close(fd)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
    env.pop("PYTHONPATH", None)
    t0 = time.time()
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(BOOTSTRAP + "\n" + code)
        workdir = cwd if os.path.isdir(cwd) else ROOT
        try:
            p = subprocess.run([sys.executable, path], cwd=workdir, capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=EXEC_TIMEOUT, env=env)
            ok, exit_code = p.returncode == 0, p.returncode
            out, err = p.stdout or "", p.stderr or ""
        except subprocess.TimeoutExpired:
            ok, exit_code = False, None
            out, err = "", f"执行超时（>{EXEC_TIMEOUT} 秒）"
        except OSError as e:
            ok, exit_code = False, None
            out, err = "", f"无法启动 Python 子进程：{e}"
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    elapsed = round(time.time() - t0, 2)
    merged = (out + ("\n" + err if err else "")).strip()
    return {
        "ok": ok, "exit_code": exit_code, "elapsed_s": elapsed,
        "stdout": out[:6000], "stderr": err[:4000],
        "output": merged[:8000] or "(无输出)",
    }


def _history_slice(messages):
    """会话历史 -> 可发给模型的消息：去掉内部字段（如 steps），保证以 user 开头。"""
    cleaned = []
    for m in messages:
        role = m.get("role")
        if role in ("user", "assistant"):
            content = m.get("content")
            if isinstance(content, str) and content.strip():
                cleaned.append({"role": role, "content": content})
    # 只保留最近 20 条，且截断到以 user 开头的连续片段（部分 API 拒绝 assistant 开头的上下文）
    cleaned = cleaned[-20:]
    while cleaned and cleaned[0]["role"] != "user":
        cleaned.pop(0)
    # 合并相邻同角色消息，避免出现连续两条 user（部分在线 API 会报 400）
    merged = []
    for m in cleaned:
        if merged and merged[-1]["role"] == m["role"]:
            merged[-1]["content"] += "\n" + m["content"]
        else:
            merged.append(dict(m))
    return merged


def _json_from_chat(content):
    """从模型回复里尽量提取一个 JSON 对象（容忍被代码围栏/多余文字包裹）。"""
    if not content:
        return None
    txt = str(content)
    txt = txt.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", txt, re.S)
    if fence:
        txt = fence.group(1).strip()
    try:
        return json.loads(txt)
    except Exception:
        # 去掉包裹文本，再找第一个 { 到最后一个 }
        i, j = txt.find("{"), txt.rfind("}")
        if i >= 0 and j > i:
            try:
                return json.loads(txt[i:j + 1])
            except Exception:
                return None
        return None


def _flow_call(prompt, user_text, cwd, cfg):
    """发一次「结构化阶段」调用（规划/反思/验证）。返回 (parsed_json|None, ok)。

    打桩/不配合的模型返回 tool_calls 或非 JSON 文本时，静默返回 (None, False)，
    调用方据此跳过该阶段，保证对旧桩 LLM 完全兼容。
    """
    if not cfg.get("flow", True):
        return None, False
    try:
        resp = chat([{"role": "system", "content": prompt},
                     {"role": "user", "content": user_text}], cfg)
    except ModelError:
        return None, False
    if resp.get("tool_calls"):
        return None, False
    return _json_from_chat(resp.get("content")), True


def agent(messages, cwd, cfg, emit=None):
    """决策循环：规划 -> 执行(工具/代码) -> 反思 -> 再执行 -> 验证 -> 结果。

    返回 {"reply", "steps", "meta"}；`meta.flow` 是五阶段的结构化记录（供前端渲染可折叠时间线）：
      {plan, execution:[step...], reflect, second_execution:[...], verify, rounds}
    模型服务出错时也返回已执行的 steps，并在 reply 中给出可读错误。
    `steps` 与 `meta.execution` 共用同一批工具/代码记录，仅 tools/代码步骤被列入 steps，
    以便既有测试（打桩，flow 默认可关）保持兼容。
    """
    flow = bool(cfg.get("flow", True))
    provider = cfg.get("provider", "ollama")

    def _emit(ev):
        """事件推送：SSE 模式下把阶段/步骤实时发给前端；普通模式下是空操作。"""
        if emit is None:
            return
        try:
            emit(ev)
        except Exception:
            pass

    def _phase(key, title, status, detail=None):
        _emit({"type": "phase", "phase": key, "title": title,
               "status": status, "detail": detail})
    msgs = [{"role": "system", "content": build_system(cwd)}] + _history_slice(messages)
    steps, reply, t0, calls = [], "", time.time(), 0
    error = None
    reflect = None
    verify = None
    user_text = messages[-1]["content"] if messages else ""

    # ---- 阶段 1：规划 ----
    plan = None
    if flow:
        _phase("plan", "规划", "start")
        plan, _ = _flow_call(PLAN_PROMPT, plan_message(user_text, cwd), cwd, cfg)
        if plan:
            _emit({"type": "plan", "plan": plan})
            calls += 1
            plan["steps"] = plan.get("steps", []) or []
            msgs.append({"role": "system",
                         "content": "已按如下计划推进，若需调整请先说明再改：\n" + json.dumps(plan, ensure_ascii=False)})
        _phase("plan", "规划", "done",
               (plan or {}).get("goal") or ("模型未返回结构化计划，直接执行" if not plan else None))

    def _execute(extra_note=""):
        """一次执行循环（工具调用 / 代码块），返回该轮产生的 steps 子集。"""
        nonlocal calls, msgs
        batch = []
        for _ in range(MAX_ROUNDS):
            calls += 1
            resp = chat(msgs, cfg, tools=TOOL_SCHEMAS)
            tool_calls = resp["tool_calls"]
            if tool_calls:
                asst = {"role": "assistant", "content": resp["content"] or (None if provider != "ollama" else ""),
                        "tool_calls": tool_calls}
                msgs.append(asst)
                for tc in tool_calls[:MAX_TOOL_CALLS]:
                    raw = tc["function"].get("arguments") or "{}"
                    try:
                        args = json.loads(raw) if isinstance(raw, str) else dict(raw)
                        if not isinstance(args, dict):
                            raise ValueError("arguments 不是 JSON 对象")
                    except Exception as e:
                        args = {}
                        res = {"ok": False, "elapsed_s": 0.0,
                               "output": json.dumps({"error": f"工具参数不是合法 JSON：{e}；原始参数：{raw[:200]}"},
                                                    ensure_ascii=False)}
                    else:
                        res = run_tool(tc["function"].get("name") or "", args, cwd)
                    step = {"type": "tool", "name": tc["function"].get("name"), "args": args, **res}
                    batch.append(step)
                    _emit({"type": "step", "step": step, "index": len(steps) + len(batch)})
                    if provider == "ollama":
                        msgs.append({"role": "tool", "content": res["output"]})
                    else:
                        msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": res["output"]})
                continue
            m = CODE_RE.search(resp["content"])
            if not m:
                return batch, resp["content"].strip()
            code = m.group(1).strip()
            res = run_python(code, cwd)
            step = {"type": "code", "code": code, **res}
            batch.append(step)
            _emit({"type": "step", "step": step, "index": len(steps) + len(batch)})
            msgs += [{"role": "assistant", "content": resp["content"]},
                     {"role": "user", "content": exec_result(res["output"])}]
        return batch, ""

    # ---- 阶段 2：执行 ----
    try:
        _phase("execute", "执行", "start")
        first_exec, final_text = _execute()
        _phase("execute", "执行", "done", f"完成 {len(first_exec)} 个步骤")
        steps += first_exec
        reply = final_text

        # ---- 阶段 3 + 4：反思 -> 不足则再执行 ----
        if flow and steps:
            _phase("reflect", "反思", "start")
            exec_records = "\n".join(
                (f"- [{s.get('name') or 'code'}] ok={s['ok']} output={s.get('output', '')[:400]}")
                for s in steps)
            reflect, _ = _flow_call(REFLECT_PROMPT, reflect_message(exec_records), cwd, cfg)
            if reflect:
                _emit({"type": "reflect", "reflect": reflect})
                calls += 1
                sufficient = bool(reflect.get("sufficient"))
                next_steps = reflect.get("next_steps") or []
                # 反思认为不足，且还有执行轮次可用 -> 再执行一轮（再规划）
                if not sufficient and next_steps and not error:
                    msgs.append({"role": "system",
                                 "content": "反思认为证据不足。请按以下补充步骤继续，一次做完，不要再重复已完成的部分：\n"
                                             + json.dumps(next_steps, ensure_ascii=False)})
                    _phase("replan", "再规划", "start")
                    _phase("replan", "再规划", "done", "；".join(
                        str(x.get("goal") or x) for x in next_steps[:3]))
                    _phase("execute2", "再执行", "start")
                    second_exec, reply = _execute()
                    steps += second_exec
                    reflect["second_execution"] = second_exec
                    _phase("execute2", "再执行", "done", f"补充 {len(second_exec)} 个步骤")
            _phase("reflect", "反思", "done",
                   ("证据充分" if reflect and reflect.get("sufficient") else
                    ("需要补充" if reflect else "模型未返回结构化反思，跳过")))
        else:
            if not flow:
                # 关闭流程时：轮数耗尽后给一次「只总结」的机会，保持旧语义
                if not reply:
                    try:
                        reply = CODE_RE.sub("", chat(msgs, cfg).get("content", "")).strip()
                    except ModelError as e:
                        error = str(e)
                        reply = ""
                    calls += 1
                if not reply:
                    reply = "已达到最大工具调用轮数限制（%d 轮）。请缩小问题范围，或指定更明确的工具/列名后重试。" % MAX_ROUNDS
        # ---- 阶段 5：验证 ----
        if flow and reply and not error:
            _phase("verify", "验证", "start")
            exec_records = "\n".join(
                (f"- [{s.get('name') or 'code'}] ok={s['ok']} output={s.get('output', '')[:400]}")
                for s in steps)
            verify, _ = _flow_call(VERIFY_PROMPT, verify_message(reply, exec_records), cwd, cfg)
            if verify:
                calls += 1
                _emit({"type": "verify", "verify": verify})
                if verify.get("verdict") == "revise" and verify.get("note"):
                    # 结论需修正：把校验意见并入最终回复，避免输出与证据矛盾
                    reply = reply.rstrip() + "\n\n> ⚠️ 校验提示：" + verify["note"]
            _phase("verify", "验证", "done",
                   ("通过" if verify and verify.get("verdict") == "pass" else
                    ("需修正" if verify else "模型未返回结构化校验，跳过")))

        # ---- 阶段 6：结果输出（流式）----
        # 只有 SSE 模式（emit 非空）才额外做一次「撰写最终报告」的流式调用：
        # 这样前端能看到逐字输出，而普通 /api/chat 仍用执行阶段的草稿，避免多一次请求开销。
        if flow and emit is not None and not error:
            _phase("report", "结果输出", "start")
            records = "\n".join(
                (f"- [{s.get('name') or 'code'}] ok={s['ok']} output={s.get('output', '')[:500]}")
                for s in steps)
            draft = reply
            req = report_message(user_text, records, draft)
            streamed = []
            try:
                for chunk in chat_stream(
                        [{"role": "system", "content": build_system(cwd)},
                         {"role": "user", "content": req}], cfg):
                    txt = chunk.get("delta") or ""
                    if txt:
                        streamed.append(txt)
                        _emit({"type": "delta", "text": txt})
            except ModelError:
                streamed = []
            streamed_text = "".join(streamed).strip()
            if len(streamed_text) >= 20:
                reply = streamed_text
            elif draft:
                # 流式失败/模型不配合 -> 把草稿补发出去，保证前端不会空白
                _emit({"type": "delta", "text": draft})
                reply = draft
            _phase("report", "结果输出", "done", "流式输出" if streamed_text else "回退为草稿")
    except ModelError as e:
        error = str(e)
        reply = ""
    if error:
        reply = f"⚠️ {error}"
    if not reply:
        reply = "（模型未返回文本结果，请检查模型服务或重试）"
    meta = {"calls": calls, "rounds": len(steps),
            "elapsed_ms": int((time.time() - t0) * 1000),
            "flow": {"plan": plan, "execution": steps,
                     "reflect": reflect, "second_execution": (reflect or {}).get("second_execution"),
                     "verify": verify, "enabled": bool(flow)}}
    out = {"reply": reply, "steps": steps, "meta": meta}
    if error:
        out["error"] = error
    return out


# ---------------------------------------------------------------------------
# 会话
# ---------------------------------------------------------------------------
def get_session(sid, create=True):
    with _sess_lock:
        sess = SESSIONS.get(sid)
        if sess is None:
            if not create:
                return None
            while len(SESSIONS) >= MAX_SESSIONS:
                # 优先淘汰「非 busy」的会话；若全部都在忙，才退而求其次淘汰最久未使用的，
                # 避免把正在处理的会话从 SESSIONS 里弹出，导致其 finally 里的 busy=False 落到孤儿 dict 上丢数据。
                for victim in list(SESSIONS.values()):
                    if not victim.get("busy"):
                        SESSIONS.pop(next(k for k, v in SESSIONS.items() if v is victim), None)
                        break
                else:
                    SESSIONS.popitem(last=False)
            sess = {"messages": [], "busy": False}
            SESSIONS[sid] = sess
        SESSIONS.move_to_end(sid)                 # LRU：访问即刷新
        return sess


def _validated_dir(raw):
    """校验前端传来的工作目录，返回绝对路径；未提供时返回 ROOT。"""
    if not raw:
        return ROOT
    path = os.path.abspath(os.path.expanduser(str(raw)))
    if not os.path.isdir(path):
        raise ValueError(f"工作目录不存在或不是文件夹：{path}")
    return path


# ---------------------------------------------------------------------------
# 目录浏览
# ---------------------------------------------------------------------------
def list_dirs(path):
    import string
    if not path:
        if os.name == "nt":  # Windows：列出全部盘符
            return {"path": "", "parent": "",
                    "dirs": [f"{c}:\\" for c in string.ascii_uppercase if os.path.exists(f"{c}:\\")]}
        root = "/"
        try:
            dirs = sorted(d for d in os.listdir(root)
                          if os.path.isdir(os.path.join(root, d)) and not d.startswith("."))
        except OSError:
            dirs = []
        return {"path": "/", "parent": "", "dirs": dirs}
    path = os.path.abspath(os.path.expanduser(str(path)))
    if not os.path.isdir(path):
        path = os.path.dirname(path) or ROOT
    parent = os.path.dirname(path.rstrip("\\/")) or ""
    if parent == path:
        parent = ""
    try:
        dirs = sorted(d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d)))
    except OSError:
        dirs = []
    return {"path": path, "parent": parent, "dirs": dirs}


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------
class Handler(SimpleHTTPRequestHandler):
    server_version = "Finagent/3.0"

    def __init__(self, *a, **kw):
        super().__init__(*a, directory=ROOT, **kw)

    def log_message(self, *a):
        pass

    # ---- 安全辅助 ----
    def _host_ok(self):
        """防 DNS rebinding / 跨站直连本机服务：Host 与 Origin 必须是回环地址。"""
        host = (self.headers.get("Host") or "").strip().lower()
        if host:
            name = host.rsplit(":", 1)[0] if not host.startswith("[") else host.split("]")[0] + "]"
            if name not in ALLOWED_HOSTS:
                return False
        origin = self.headers.get("Origin")
        if origin:
            hostname = (urllib.parse.urlparse(origin).hostname or "").lower()
            if hostname not in {"127.0.0.1", "localhost", "::1"}:
                return False
        return True

    def _deny(self, msg="forbidden", status=403):
        self.send_json({"error": msg}, status)

    def send_json(self, obj, status=200):
        data = json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _serve_index(self):
        try:
            with open(os.path.join(ROOT, "index.html"), "rb") as f:
                data = f.read()
        except OSError:
            return self.send_json({"error": "index.html 不存在"}, 404)
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        if not self._host_ok():
            return self._deny("非法 Host/Origin（仅允许本机访问）")
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query)
        if u.path == "/api/config":
            return self.send_json(public_config(load_config()))
        if u.path == "/api/dirs":
            return self.send_json(list_dirs(q.get("path", [""])[0]))
        if u.path == "/api/history":
            sess = get_session(q.get("session", [""])[0][:64], create=False)
            return self.send_json({"messages": sess["messages"] if sess else []})
        if u.path == "/api/img":
            return self.serve_img(q.get("dir", [""])[0], q.get("name", [""])[0])
        if u.path == "/api/models":
            cfg = load_config()
            base = ((cfg.get("api_base") or "").strip().rstrip("/")
                    if cfg.get("provider") == "ollama" else "http://localhost:11434")
            try:
                with urllib.request.urlopen(base + "/api/tags", timeout=5) as r:
                    return self.send_json([m["name"] for m in json.load(r).get("models", [])])
            except Exception:
                return self.send_json([])
        if u.path == "/api/health":
            return self.send_json({"ok": True, "model": load_config().get("model")})
        if u.path in ("/", "/index.html"):
            return self._serve_index()
        if u.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        # 其余路径一律 404：绝不把项目目录（含 config.json / 源码）当静态资源暴露
        return self._deny("not found", 404)

    def serve_img(self, dir, name):
        """只读取「工作目录/outputs/」下的 png 图表，且文件名不得含路径分隔符。

        前端传来的 name 通常是工具返回的 'outputs/xxx.png'，这里允许并剥掉 outputs/ 前缀。
        """
        name = (name or "").strip()
        if name.lower().startswith("outputs/"):
            name = name[len("outputs/"):]
        if not re.fullmatch(r"[\w.\-]+\.png", name, re.I) or ".." in name:
            return self.send_json({"error": "非法文件名"}, 400)
        try:
            base = _validated_dir(dir)
        except ValueError as e:
            return self.send_json({"error": str(e)}, 400)
        # 只允许读取「项目根目录内」的工作目录下的 outputs/：图片本应由本项目生成，
        # 拒绝把任意本机目录当图床（原实现只校验目录存在，可能读 /etc/outputs/xxx.png 之类）。
        if not os.path.commonpath([os.path.abspath(base), ROOT]) == ROOT:
            return self.send_json({"error": "仅允许读取项目内工作目录的图表"}, 400)
        target = os.path.abspath(os.path.join(base, "outputs", name))
        out_dir = os.path.abspath(os.path.join(base, "outputs"))
        if os.path.dirname(target) != out_dir:
            return self.send_json({"error": "路径越界"}, 400)
        if not os.path.isfile(target):
            return self.send_json({"error": "文件不存在"}, 404)
        try:
            with open(target, "rb") as f:
                data = f.read()
        except OSError as e:
            return self.send_json({"error": f"读取失败：{e}"}, 500)
        try:
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        if not self._host_ok():
            return self._deny("非法 Host/Origin（仅允许本机访问）")
        u = urllib.parse.urlparse(self.path)
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length > MAX_BODY:
            return self.send_json({"error": "请求体过大"}, 413)
        ctype = (self.headers.get("Content-Type") or "").lower()
        if "application/json" not in ctype:
            return self.send_json({"error": "请求体必须是 application/json"}, 415)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(body, dict):
                raise ValueError("请求体必须是 JSON 对象")
        except Exception:
            return self.send_json({"error": "请求体不是合法 JSON"}, 400)

        if u.path == "/api/config":
            try:
                incoming = dict(body)
                clear_key = bool(incoming.pop("clear_api_key", False))
                new_key = incoming.pop("api_key", None)
                provider = incoming.get("provider", None)
                if provider is not None and provider not in ("ollama", "online"):
                    return self.send_json({"error": "provider 只能是 ollama 或 online"}, 400)
                if "models" in incoming:
                    if not isinstance(incoming["models"], list):
                        return self.send_json({"error": "models 必须是字符串数组"}, 400)
                    incoming["models"] = [str(m) for m in incoming["models"] if str(m).strip()]
                if "model" in incoming and not str(incoming["model"]).strip():
                    return self.send_json({"error": "model 不能为空"}, 400)
                if "temperature" in incoming:
                    try:
                        incoming["temperature"] = min(max(float(incoming["temperature"]), 0.0), 2.0)
                    except (TypeError, ValueError):
                        return self.send_json({"error": "temperature 必须是数字"}, 400)
                cfg = {**load_config(), **incoming}
                if clear_key:
                    cfg["api_key"] = ""
                elif isinstance(new_key, str) and new_key.strip():
                    cfg["api_key"] = new_key.strip()
                save_config(cfg)
                return self.send_json({"ok": True, "config": public_config(load_config())})
            except Exception as e:
                return self.send_json({"error": f"保存配置失败：{e}"}, 500)
        if u.path == "/api/reset":
            with _sess_lock:
                sid = body.get("session") or ""
                sess = SESSIONS.get(sid)
                if sess and sess.get("busy"):
                    return self.send_json({"error": "该会话正在处理中，请稍后再试"}, 409)
                SESSIONS.pop(sid, None)
            return self.send_json({"ok": True})
        if u.path in ("/api/chat", "/api/chat/stream"):
            ctx, err, status = self._chat_context(body)
            if err is not None:
                return self.send_json(err, status)
            sid, text, workdir, cfg, sess, history = ctx
            t0 = time.time()
            if u.path == "/api/chat":
                try:
                    res = agent(history + [{"role": "user", "content": text}], workdir, cfg)
                except Exception as e:      # 兜底：任何未预期异常都不让服务挂掉
                    log("chat_error", session=sid[:8], error=repr(e))
                    res = {"reply": f"⚠️ 内部错误：{type(e).__name__}: {e}", "steps": [],
                           "meta": {"calls": 0, "rounds": 0, "elapsed_ms": 0}, "error": str(e)}
                finally:
                    with _sess_lock:
                        sess["busy"] = False
                self._save_turn(sess, text, res)
                self._log_chat(sid, cfg, res, t0)
                return self.send_json(res)

            # ---- SSE 流式：阶段/步骤/增量文本 逐条推送 ----
            closed = {"v": False}

            def emit(ev):
                if closed["v"]:
                    return
                data = ("data: " + json.dumps(ev, ensure_ascii=False, default=str) + "\n\n").encode("utf-8")
                try:
                    self.wfile.write(data)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    closed["v"] = True

            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()
                self.close_connection = True
                try:
                    res = agent(history + [{"role": "user", "content": text}], workdir, cfg, emit=emit)
                except Exception as e:
                    log("chat_error", session=sid[:8], error=repr(e))
                    res = {"reply": f"⚠️ 内部错误：{type(e).__name__}: {e}", "steps": [],
                           "meta": {"calls": 0, "rounds": 0, "elapsed_ms": 0}, "error": str(e)}
                finally:
                    with _sess_lock:
                        sess["busy"] = False
                self._save_turn(sess, text, res)
                self._log_chat(sid, cfg, res, t0)
                emit({"type": "done", **res})
            except (BrokenPipeError, ConnectionResetError):
                closed["v"] = True
            return None
        return self.send_json({"error": "not found"}, 404)

    def _chat_context(self, body):
        """校验 chat 请求并占用会话；返回 (ctx, error, status)。ctx=(sid,text,workdir,cfg,sess,history)"""
        sid = str(body.get("session") or "default")[:64]
        text = (body.get("message") or "").strip()
        if not text and isinstance(body.get("messages"), list):
            # 兼容旧版前端：从 messages 里取最后一条用户消息
            for m in reversed(body["messages"]):
                if isinstance(m, dict) and m.get("role") == "user" and (m.get("content") or "").strip():
                    text = m["content"].strip()
                    break
        if not text:
            return None, {"error": "消息不能为空"}, 400
        try:
            workdir = _validated_dir(body.get("dir"))
        except ValueError as e:
            return None, {"error": str(e)}, 400
        cfg = load_config()
        sess = get_session(sid)
        with _sess_lock:
            if sess["busy"]:
                return None, {"error": "该会话正在处理上一条消息，请稍候"}, 409
            sess["busy"] = True
            history = list(sess["messages"])
        return (sid, text, workdir, cfg, sess, history), None, None

    def _save_turn(self, sess, text, res):
        with _sess_lock:
            sess["messages"] += [{"role": "user", "content": text},
                                 {"role": "assistant", "content": res.get("reply", ""),
                                  "steps": res.get("steps", [])}]
            sess["messages"] = sess["messages"][-MAX_HISTORY:]

    def _log_chat(self, sid, cfg, res, t0):
        meta = res.get("meta") or {}
        log("chat", session=sid[:8], model=cfg.get("model"),
            calls=meta.get("calls"), steps=len(res.get("steps") or []),
            elapsed_ms=meta.get("elapsed_ms"),
            total_ms=int((time.time() - t0) * 1000),
            error=bool(res.get("error")))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Finagent · 金融计量 Agent")
    ap.add_argument("--port", type=int, default=8765, help="监听端口（默认 8765）")
    ap.add_argument("--host", default="127.0.0.1",
                    help="监听地址（默认 127.0.0.1；改成 0.0.0.0 会让本机代码执行器暴露到局域网）")
    args = ap.parse_args(argv)
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print(f"⚠️ 警告：正在监听 {args.host}，本服务含代码执行能力，仅应在可信网络使用。")
    server_cls = ThreadingHTTPServer
    server_cls.daemon_threads = True
    httpd = server_cls((args.host, args.port), Handler)
    print(f"Finagent 已启动： http://localhost:{args.port}  (Ctrl+C 停止)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()

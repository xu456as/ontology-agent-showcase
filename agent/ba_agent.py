"""Banking BA assistant — openjiuwen ReActAgent with deterministic fallback.

The agent is a BA's apprentice: it reads the DBMS schema from the conversation
and generates business SQL.  When an LLM is configured (OPENAI_API_KEY etc.)
the real ``openjiuwen.core.single_agent.agents.react_agent.ReActAgent`` is
used; otherwise a deterministic, schema-aware fallback assistant answers so
the demo always runs.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv

from .tools import make_tool_cards

load_dotenv(
    override=os.environ.get("LOAD_DOTENV_OVERRIDE", "false").lower()
    in ("1", "true", "yes", "on")
)

# ---------------------------------------------------------------------------
# Optional full HTTP request/response trace (gated by HTTP_DEBUG=1).
#
# openjiuwen 底层用 httpx.AsyncClient，创建时支持 event_hooks。我们在这里
# 猴子补丁 httpx.AsyncClient.__init__，把 request / response 钩子注入进去，
# 这样每一次 LLM 调用的 HTTP 细节都会打到日志里，方便排查连接问题。
#
# 设 HTTP_DEBUG=1 启用；不需要时删掉即可。
# ---------------------------------------------------------------------------
def _install_httpx_trace_hook() -> None:
    """给 httpx 的 Client/AsyncClient 注入 request/response 钩子。

    - 无条件安装：OpenAI API 的 60s 请求超时、Gemini tool 兼容改写都必须
      一直生效，不能依赖 HTTP_DEBUG；
    - 只有 HTTP_DEBUG=1 时才输出完整请求/响应日志（否则 logger 级别提到
      WARNING，所有 debug/info 记录自动静默）。
    """
    _debug = os.environ.get("HTTP_DEBUG", "").lower() in ("1", "true", "yes", "on")

    # 私有 OpenAI 兼容端点常用自签证书。openai SDK 默认 http_client 的
    # verify=True，握手阶段就会证书校验失败（表现为 APIConnectionError，
    # 且 5s connect 超时内就报错，和 60s 请求超时无关）。
    # 设 OPENAI_SSL_VERIFY=false 可对所有 httpx 客户端关闭证书校验；
    # 不设置时保持原样。
    _insecure = os.environ.get("OPENAI_SSL_VERIFY", "").lower() in (
        "0",
        "false",
        "no",
        "off",
    )

    import httpx

    # 这个环境的 openai SDK 绑定的是 httpx2（openai/_base_client.py:37
    # `import httpx2`，DefaultHttpxClient / DefaultAsyncHttpxClient 都是 httpx2 的类）。
    # httpx2 与 httpx 是两个独立模块，除非显式调用 httpx2.alias_httpx()，
    # 否则两边的 Client 不是同一个类，需要分别 hook。
    try:
        import httpx2  # type: ignore[import-not-found]
    except ImportError:
        httpx2 = None  # type: ignore[assignment]

    _trace_logger = logging.getLogger("httpx.trace")
    # 非 debug 模式把级别提到 WARNING：钩子照常执行（超时/兼容 patch 必须生效），
    # 但所有 debug/info 日志自动静默。
    _trace_logger.setLevel(logging.DEBUG if _debug else logging.WARNING)
    # Ensure at least one handler is attached so debug output isn't lost.
    if not _trace_logger.handlers:
        _handler = logging.StreamHandler()
        _handler.setFormatter(logging.Formatter(
            "%(asctime)s [%(levelname)s] httpx.trace: %(message)s"
        ))
        _trace_logger.addHandler(_handler)
    _trace_logger.propagate = False

    if _insecure:
        _trace_logger.warning(
            "OPENAI_SSL_VERIFY=false: 已对 httpx/httpx2 客户端关闭 TLS 证书校验"
        )

    # 未关闭校验时，可选加载自签 CA：OPENAI_SSL_CA_CERT 既可以是证书文件路径，
    # 也可以直接是 PEM 内容（容器里通过环境变量传证书时用后者）。
    _ca_context: Any = None
    _ca_cert = os.environ.get("OPENAI_SSL_CA_CERT", "").strip()
    _ca_is_pem = "BEGIN CERTIFICATE" in _ca_cert
    if _ca_cert and not _insecure:
        import ssl as _ssl

        _ctx = _ssl.create_default_context()  # 保留系统 CA，额外信任自签证书
        try:
            if _ca_is_pem:
                _ctx.load_verify_locations(cadata=_ca_cert)
            else:
                _ctx.load_verify_locations(cafile=_ca_cert)
            _ca_context = _ctx
            _trace_logger.warning(
                "OPENAI_SSL_CA_CERT: 已加载自签 CA（%s）",
                "<inline PEM>" if _ca_is_pem else _ca_cert,
            )
        except (OSError, _ssl.SSLError) as exc:
            _trace_logger.warning(
                "OPENAI_SSL_CA_CERT 加载失败，回退系统 CA：%s", exc
            )

    def _apply_verify(kwargs: dict) -> None:
        """决定 httpx 客户端的 verify 参数。

        优先级：调用方显式 verify=False > OPENAI_SSL_VERIFY=false >
        自签 CA（OPENAI_SSL_CA_CERT）> 系统默认。
        """
        if kwargs.get("verify") is False:
            return
        if _insecure:
            kwargs["verify"] = False
        elif _ca_context is not None:
            kwargs["verify"] = _ca_context

    def _sanitize_headers(headers: dict) -> dict:
        out = {}
        for k, v in headers.items():
            lk = k.lower()
            if lk in ("authorization", "x-api-key", "api-key"):
                out[k] = "***REDACTED***"
            else:
                out[k] = v if isinstance(v, str) else str(v)[:120]
        return out

    def _body_text(body: Any) -> str:
        # HTTP_DEBUG=1 下输出完整 body（不做截断）——排查节点对特定内容返回
        # 400 Bad Request 时需要看到全量请求/响应，截断会丢掉关键证据。
        if body is None:
            return ""
        return body if isinstance(body, str) else str(body)

    def _is_chat_completions(url: Any) -> bool:
        """只对 chat/completions 请求做 patch；其他 endpoint 原样放行。"""
        u = str(url).lower()
        return "chat/completions" in u

    _OPENAI_TIMEOUT_SECONDS = 60.0

    def _is_openai_api(url: Any) -> bool:
        """OpenAI API 调用：chat/completions 与 embeddings。"""
        u = str(url).lower()
        return "chat/completions" in u or "embeddings" in u

    def _apply_timeout(request: "httpx.Request") -> None:
        """把 OpenAI API 请求的超时统一改成 1 分钟。

        httpx 在 send() 里会先按 client 级 timeout 填好
        request.extensions["timeout"]（{connect,read,write,pool} 字典），
        事件钩子在其后执行，直接覆盖即可；httpcore 读的就是这个字典，
        因此无论上层 SDK / jiuwen 传了多大的 timeout，都会被这里压到 60s。
        """
        if not _is_openai_api(request.url):
            return
        request.extensions["timeout"] = {
            "connect": _OPENAI_TIMEOUT_SECONDS,
            "read": _OPENAI_TIMEOUT_SECONDS,
            "write": _OPENAI_TIMEOUT_SECONDS,
            "pool": _OPENAI_TIMEOUT_SECONDS,
        }

    def _patch_gemini_tool_compat(body_str: str) -> tuple[str, list[str]]:
        """修补 Gemini OpenAI 兼容层在 tool-calling 上的三个已知坑。

        Bug ①：assistant 消息带 tool_calls 且 content=None 时，Gemini 400
               `Expected string or list of content parts, got: null`
        Bug ②：tool_calls[].id 为空字符串，且回传的 tool 消息对应
               tool_call_id 也为空时，Gemini 400
               `function_response.name: Name cannot be empty`
        Bug ③：端点不接受 role="tool"，只认把工具结果塞进 user 文本的形式
               `"[Tool Response for <name>]:\n<content>"`（私有 Gemini 网关
               常见限制）。此时把每条 tool 消息改写成 user 消息。

        私有部署的 Gemini 模型名不一定含 "gemini"，无法靠名字/URL 识别，
        因此三个补丁统一对所有 chat/completions 请求生效。
        返回 (patch 后 body, 变更摘要列表)。
        """
        try:
            payload = json.loads(body_str)
        except (json.JSONDecodeError, TypeError):
            return body_str, []

        messages = payload.get("messages")
        if not isinstance(messages, list):
            return body_str, []

        changes: list[str] = []

        # --- Bug ①：把 tool-calling 的 assistant 消息 content=None 改为 "" ---
        for msg in messages:
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                tool_calls = msg.get("tool_calls")
                if tool_calls and msg.get("content") is None:
                    msg["content"] = ""
                    changes.append("assistant.content null -> '' (tool_calls present)")

        # --- Bug ②：把 tool_calls[].id 为空的补上占位，并同步对应 tool 消息 ---
        empty_id_map: dict[int, str] = {}  # tool_calls 的 index -> 占位 id
        for msg in messages:
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                tool_calls = msg.get("tool_calls") or []
                if isinstance(tool_calls, list):
                    for i, tc in enumerate(tool_calls):
                        if isinstance(tc, dict) and not tc.get("id"):
                            placeholder = f"call_patched_{i}"
                            tc["id"] = placeholder
                            empty_id_map[i] = placeholder
                            changes.append(
                                f"tool_call[{i}].id '' -> '{placeholder}'"
                            )

        if empty_id_map:
            # tool_call 顺序就是 tool 消息回传时要匹配的顺序。openjiuwen 严格
            # 按 ReAct step 顺序：一个 assistant(tool_calls=N) 之后紧跟 N 个
            # tool 消息，它们的 tool_call_id 分别对应 tool_calls[0..N-1].id。
            patch_iter = iter(empty_id_map.values())
            for msg in messages:
                if (
                    isinstance(msg, dict)
                    and msg.get("role") == "tool"
                    and not msg.get("tool_call_id")
                ):
                    try:
                        msg["tool_call_id"] = next(patch_iter)
                        changes.append(
                            f"tool.tool_call_id '' -> '{msg['tool_call_id']}'"
                        )
                    except StopIteration:
                        pass

        # --- Bug ③：端点不支持 role="tool"，把工具结果改写成 user 文本 ---
        # 目标形态（私有 Gemini 网关只认这种）：
        #   {"role": "user", "content": "[Tool Response for get_schema]:\nTABLE ..."}
        # 先从 assistant.tool_calls 建 id -> 函数名 映射，再逐条替换 tool 消息。
        id_to_name: dict[str, str] = {}
        for msg in messages:
            if not (isinstance(msg, dict) and msg.get("role") == "assistant"):
                continue
            for tc in msg.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function")
                name = fn.get("name") if isinstance(fn, dict) else None
                if name:
                    id_to_name[str(tc.get("id") or "")] = str(name)

        rewritten = 0
        for i, msg in enumerate(messages):
            if not (isinstance(msg, dict) and msg.get("role") == "tool"):
                continue
            name = id_to_name.get(
                str(msg.get("tool_call_id") or ""), "unknown_tool"
            )
            content = msg.get("content")
            if not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False)
            messages[i] = {
                "role": "user",
                "content": f"[Tool Response for {name}]:\n{content}",
            }
            rewritten += 1

        if rewritten:
            changes.append(
                f"{rewritten} tool message(s) -> user text "
                "'[Tool Response for <name>]: ...'"
            )

        if not changes:
            return body_str, []
        return json.dumps(payload, ensure_ascii=False), changes

    def _maybe_patch_request_body(request: "httpx.Request") -> None:
        """改写 chat/completions 请求的真实 body（不只是 request.content 属性）。

        关键：httpx 的 transport 发送的是 ``request.stream``，不是 ``_content``
        （``httpx/_transports/default.py`` 里 ``content=request.stream``）。
        构造 Request 时 ``_content`` 已由 ``read()`` 填好，之后只改 ``_content``
        不会重建 stream——那样改的只是 ``request.content`` 属性，真正上网线的
        还是旧 body。因此必须同时替换 ``stream`` 和 ``Content-Length``。
        """
        if not _is_chat_completions(request.url):
            return
        raw = request.content
        if not raw:
            return
        body_str = raw.decode("utf-8", errors="replace")
        patched, changes = _patch_gemini_tool_compat(body_str)
        if not changes:
            return

        patched_bytes = patched.encode("utf-8")
        # 用请求所归属模块（httpx / httpx2）的 ByteStream，避免跨包时
        # transport 里的 isinstance(stream, Sync/AsyncByteStream) 断言失败。
        pkg = __import__(type(request).__module__.split(".", 1)[0])
        request._content = patched_bytes  # type: ignore[attr-defined]
        request.stream = pkg.ByteStream(patched_bytes)
        request.headers["Content-Length"] = str(len(patched_bytes))

        _trace_logger.info(
            "GEMINI_COMPAT patched chat/completions body: %s",
            "; ".join(changes),
        )

    async def _on_request(request: "httpx.Request") -> None:
        # 先发 patch（在打日志之前，这样日志能看到 patch 后的真实 payload）
        _maybe_patch_request_body(request)
        _apply_timeout(request)
        request._trace_start = time.monotonic()  # type: ignore[attr-defined]
        _trace_logger.debug(
            "\n>>> HTTP REQUEST >>>\n"
            "method=%s url=%s\n"
            "headers=%s\n"
            "body=%s\n"
            "<<<<<<<<<<<<<<<<<<<<",
            request.method,
            str(request.url),
            json.dumps(_sanitize_headers(dict(request.headers)), ensure_ascii=False),
            _body_text(request.content.decode("utf-8", errors="replace") if request.content else ""),
        )

    def _wrap_stream_logging(response: "httpx.Response") -> None:
        """包装 aiter_bytes：每个 SSE chunk 流经时打印，不抢消费。

        OpenAI SDK 经 response.aiter_bytes() 消费 SSE（openai/_streaming.py），
        httpx 的 aiter_lines/aiter_text 也委托到 aiter_bytes，包装这一处即可
        同时覆盖两类消费方，且不会重复打日志。
        """
        orig_aiter_bytes = response.aiter_bytes

        async def _logging_aiter_bytes():
            chunk_no = 0
            async for chunk in orig_aiter_bytes():
                chunk_no += 1
                _trace_logger.debug(
                    "\n<<< HTTP STREAM CHUNK #%d <<<\n%s\n>>>>>>>>>>>>>>>>>>>>",
                    chunk_no,
                    _body_text(chunk.decode("utf-8", errors="replace")),
                )
                yield chunk

        response.aiter_bytes = _logging_aiter_bytes  # type: ignore[method-assign]

    async def _on_response(response: "httpx.Response") -> None:
        start = getattr(response.request, "_trace_start", None) or time.monotonic()
        elapsed_ms = (time.monotonic() - start) * 1000
        # 流式响应绝不能 aread()——会抢在消费方之前把流读完。改为包装
        # aiter_bytes，让每个 chunk 在被消费时顺手打印。
        is_stream = (
            "text/event-stream" in str(response.headers.get("content-type", "")).lower()
            or response.headers.get("transfer-encoding", "").lower() == "chunked"
        )
        body_text = ""
        if is_stream:
            _wrap_stream_logging(response)
            body_text = "<streaming — SSE chunks 逐条打印如下>"
        else:
            try:
                await response.aread()
                body_text = response.content.decode("utf-8", errors="replace")
            except Exception:
                body_text = "<binary or undecodable>"
        _trace_logger.debug(
            "\n<<< HTTP RESPONSE <<<\n"
            "status=%s reason=%s elapsed_ms=%.1f\n"
            "headers=%s\n"
            "body=%s\n"
            ">>>>>>>>>>>>>>>>>>>>",
            response.status_code,
            response.reason_phrase,
            elapsed_ms,
            json.dumps(_sanitize_headers(dict(response.headers)), ensure_ascii=False),
            _body_text(body_text),
        )

    def _make_patched_async_init(orig_init):
        """基于各自的原始 __init__ 生成异步 hook 注入器。

        httpx.AsyncClient 与 httpx2.AsyncClient 是不同模块里的类，不能共用
        同一个 orig_init，否则会用一方的实现去初始化另一方的实例。
        """

        def _patched_init(self, *args, **kwargs) -> None:
            existing = kwargs.get("event_hooks") or {}
            # Merge with existing hooks (openjiuwen may already inject a request hook).
            merged: dict[str, list] = {
                "request": list(existing.get("request", []) or []) + [_on_request],
                "response": list(existing.get("response", []) or []) + [_on_response],
            }
            kwargs["event_hooks"] = merged
            _apply_verify(kwargs)
            orig_init(self, *args, **kwargs)

        return _patched_init

    httpx.AsyncClient.__init__ = _make_patched_async_init(  # type: ignore[assignment]
        httpx.AsyncClient.__init__
    )
    _trace_logger.info("HTTP trace hook installed on httpx.AsyncClient")

    # openai SDK 不传 http_client 时默认用 httpx2.AsyncClient
    # （openai/_base_client.py:1595/1606 DefaultAsyncHttpxClient = httpx2.AsyncClient），
    # 与 httpx.AsyncClient 是两个不同的类，不 hook 这条异步链路会漏日志。
    if httpx2 is not None and httpx2.AsyncClient is not httpx.AsyncClient:
        httpx2.AsyncClient.__init__ = _make_patched_async_init(  # type: ignore[assignment]
            httpx2.AsyncClient.__init__
        )
        _trace_logger.info("HTTP trace hook installed on httpx2.AsyncClient")

    # -------- synchronous clients (同步 OpenAI SDK / _learn_terminology) --------
    # graph_store._learn_terminology() 用 from openai import OpenAI 且不传
    # http_client，SDK 会自己 new 一个默认 client。这个环境的 openai SDK 绑定的是
    # httpx2（openai/_base_client.py:37 `import httpx2`，
    # DefaultHttpxClient = httpx2.Client）；而 jiuwen 走 AsyncOpenAI 时注入的是
    # plain httpx.AsyncClient。两个包里的 Client 是不同的类，必须分别 hook，
    # 否则同步链路（httpx2.Client）会完全没有日志。
    try:
        _orig_client_init = httpx.Client.__init__
    except AttributeError:
        _orig_client_init = None  # httpx.Client may not be importable in some envs

    if _orig_client_init is not None:

        def _on_request_sync(request: "httpx.Request") -> None:
            # 同步 httpx.Client（_learn_terminology 用的同步 OpenAI SDK）也同样 patch
            _maybe_patch_request_body(request)
            _apply_timeout(request)
            request._trace_start = time.monotonic()  # type: ignore[attr-defined]
            _trace_logger.debug(
                "\n>>> HTTP REQUEST (sync) >>>\n"
                "method=%s url=%s\n"
                "headers=%s\n"
                "body=%s\n"
                "<<<<<<<<<<<<<<<<<<<<",
                request.method,
                str(request.url),
                json.dumps(
                    _sanitize_headers(dict(request.headers)), ensure_ascii=False
                ),
                _body_text(
                    request.content.decode("utf-8", errors="replace")
                    if request.content
                    else ""
                ),
            )

        def _wrap_stream_logging_sync(response: "httpx.Response") -> None:
            """包装 iter_bytes：同步 SSE 流的每个 chunk 流经时打印，不抢消费。

            同步 OpenAI SDK 经 response.iter_bytes() 消费 SSE
            （openai/_streaming.py），包装这一处同步覆盖同步流式路径。
            """
            orig_iter_bytes = response.iter_bytes

            def _logging_iter_bytes():
                chunk_no = 0
                for chunk in orig_iter_bytes():
                    chunk_no += 1
                    _trace_logger.debug(
                        "\n<<< HTTP STREAM CHUNK (sync) #%d <<<\n%s\n"
                        ">>>>>>>>>>>>>>>>>>>>",
                        chunk_no,
                        _body_text(chunk.decode("utf-8", errors="replace")),
                    )
                    yield chunk

            response.iter_bytes = _logging_iter_bytes  # type: ignore[method-assign]

        def _on_response_sync(response: "httpx.Response") -> None:
            start = getattr(response.request, "_trace_start", None) or time.monotonic()
            elapsed_ms = (time.monotonic() - start) * 1000
            is_stream = (
                "text/event-stream"
                in str(response.headers.get("content-type", "")).lower()
                or response.headers.get("transfer-encoding", "").lower() == "chunked"
            )
            body_text = ""
            if is_stream:
                _wrap_stream_logging_sync(response)
                body_text = "<streaming (sync) — SSE chunks 逐条打印如下>"
            else:
                try:
                    response.read()  # 同步拉取 body，类似 async 版的 aread()
                    body_text = response.content.decode("utf-8", errors="replace")
                except Exception:
                    body_text = "<binary or undecodable>"
            _trace_logger.debug(
                "\n<<< HTTP RESPONSE (sync) <<<\n"
                "status=%s reason=%s elapsed_ms=%.1f\n"
                "headers=%s\n"
                "body=%s\n"
                ">>>>>>>>>>>>>>>>>>>>",
                response.status_code,
                response.reason_phrase,
                elapsed_ms,
                json.dumps(
                    _sanitize_headers(dict(response.headers)), ensure_ascii=False
                ),
                _body_text(body_text),
            )

        def _make_patched_sync_init(orig_init):
            """基于各自的原始 __init__ 生成 hook 注入器。

            httpx.Client 与 httpx2.Client 是不同模块里的类，不能共用同一个
            orig_init，否则会用一方的实现去初始化另一方的实例。
            """

            def _patched_init(self, *args, **kwargs) -> None:
                existing = kwargs.get("event_hooks") or {}
                merged: dict[str, list] = {
                    "request": list(existing.get("request", []) or [])
                    + [_on_request_sync],
                    "response": list(existing.get("response", []) or [])
                    + [_on_response_sync],
                }
                kwargs["event_hooks"] = merged
                _apply_verify(kwargs)
                orig_init(self, *args, **kwargs)

            return _patched_init

        httpx.Client.__init__ = _make_patched_sync_init(  # type: ignore[assignment]
            httpx.Client.__init__
        )
        _trace_logger.info("HTTP trace hook installed on httpx.Client (sync)")

        # openai SDK 默认客户端用的是 httpx2.Client（不传 http_client 时），
        # 必须单独 hook 才能覆盖 _learn_terminology 这条同步链路。
        if httpx2 is not None and httpx2.Client is not httpx.Client:
            httpx2.Client.__init__ = _make_patched_sync_init(  # type: ignore[assignment]
                httpx2.Client.__init__
            )
            _trace_logger.info("HTTP trace hook installed on httpx2.Client (sync)")


_install_httpx_trace_hook()

SYSTEM_PROMPT = (
    "You are the assistant of a corporate banking Business Analyst (BA). "
    "Your job is to translate the BA's natural-language business questions "
    "into correct SQL queries against the bank's risk-monitoring database.\n\n"
    "Long-term memory:\n"
    "Every message you receive from the BA is prepended with a block titled "
    "\"## Long-term memory — what the BA has taught me so far\". It contains "
    "business calibers, vocabulary, and rules the BA established earlier in "
    "this session or in previous sessions — things like the definitions of "
    "NPL, exposure, special mention, group credit host, guarantee coverage "
    "ratio, industry concentration, and so on. Treat this block as the "
    "authoritative source of truth for business terminology. Use it to "
    "translate terms into the correct columns and predicates; when your SQL "
    "depends on a caliber from memory, name that caliber in your explanation.\n"
    "If the block is empty or missing, you have no long-term memory yet — "
    "rely only on the current turn's wording and the database schema.\n\n"
    "Workflow:\n"
    "1. Call get_schema() to understand available tables and columns.\n"
    "2. Map the BA's business terms to columns. First consult the long-term "
    "memory block; if the caliber is defined there, follow it. Otherwise "
    "infer the meaning from context and the schema.\n"
    "3. Call run_sql(sql) with a single SELECT/WITH statement.\n"
    "4. Explain the result to the BA in plain business language and cite the "
    "caliber you used.\n\n"
    "Conversational behavior:\n"
    "- This is a MULTI-TURN conversation. Use the conversation history to "
    "resolve follow-up questions, pronouns ('it', 'that customer', 'the same "
    "group') and references to earlier results or earlier SQL.\n"
    "- When the BA asks a short follow-up, prefer continuing the previous "
    "topic instead of restarting from scratch.\n"
    "- If a reference is ambiguous, state your interpretation in one short "
    "sentence before answering.\n\n"
    "Only output SELECT/WITH SQL, never modify data."
)


@dataclass
class AgentTurn:
    """One turn of the BA <-> agent conversation."""

    user: str
    assistant: str
    sql: str = ""
    result_preview: str = ""
    tool_trace: list[str] = field(default_factory=list)


class BAAgent:
    """Facade over the openjiuwen ReActAgent (or a deterministic fallback).

    Multi-turn conversation: the real LLM path keeps history per
    ``conversation_id`` through openjiuwen's session checkpointer (verified:
    follow-up turns see earlier turns). The deterministic fallback inherits
    context from the most recent turns itself.
    """

    def __init__(self) -> None:
        self._agent = None
        self._use_real_llm = False
        self._history: list[AgentTurn] = []
        self._conversation_id = "ba-demo-1"
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_lock = threading.Lock()
        self._init()

    # ------------------------------------------------------------------ init
    def _init(self) -> None:
        api_key = os.getenv("OPENAI_API_KEY", "")
        api_base = os.getenv("OPENAI_API_BASE", "")
        model = os.getenv("LLM_MODEL", "gpt-4o-mini")
        provider = os.getenv("LLM_PROVIDER", "openai")

        if not api_key or not api_base:
            self._use_real_llm = False
            return

        try:
            # Build the ReActAgent ON the agent's persistent event loop: its
            # async model client binds to the loop it was created on, and a
            # loop created on the main thread (no running loop) is never
            # run — later turns would fail with "Event loop is closed".
            loop = self._get_loop()
            future = asyncio.run_coroutine_threadsafe(
                self._build_agent(provider, api_key, api_base, model), loop
            )
            self._agent, self._use_real_llm = future.result(timeout=120)
        except Exception:  # noqa: BLE001
            self._use_real_llm = False

    async def _build_agent(
        self, provider: str, api_key: str, api_base: str, model: str
    ) -> tuple[Any, bool]:
        from openjiuwen.core.single_agent.agents.react_agent import (
            ReActAgent,
            ReActAgentConfig,
        )
        from openjiuwen.core.single_agent.schema.agent_card import AgentCard

        card = AgentCard(
            name="ba_assistant",
            description="Banking BA assistant that translates business questions into SQL.",
        )
        agent = ReActAgent(card=card)
        for tool_card, tool in make_tool_cards():
            agent._ability_manager.add_ability(tool_card, tool)

        cfg = (
            ReActAgentConfig()
            .configure_model_client(provider, api_key, api_base, model)
            .configure_prompt_template([{"role": "system", "content": SYSTEM_PROMPT}])
            .configure_context_engine(default_window_round_num=10)
            .configure_max_iterations(8)
        )
        agent.configure(cfg)
        return agent, True

    # ----------------------------------------------------------- conversation
    def new_conversation(self) -> None:
        """Start a fresh conversation: rotate the session id (LLM path) and
        clear the in-process history (fallback path)."""
        import uuid

        self._conversation_id = f"ba-demo-{uuid.uuid4().hex[:8]}"
        self._history.clear()

    @property
    def turns(self) -> int:
        return len(self._history)

    # ----------------------------------------------------------------- chat
    def _get_loop(self) -> asyncio.AbstractEventLoop:
        """Return the agent's long-lived background event loop.

        The ReActAgent and its OpenAI-compatible async client bind resources
        to the event loop they were first used on. Calling ``asyncio.run``
        per turn (new loop each time) fails on the second turn with
        ``RuntimeError: Event loop is closed`` — so every turn is submitted
        to one persistent loop instead.
        """
        if self._loop is not None and not self._loop.is_closed():
            return self._loop
        with self._loop_lock:
            if self._loop is None or self._loop.is_closed():
                self._loop = asyncio.new_event_loop()
                threading.Thread(
                    target=self._loop.run_forever,
                    daemon=True,
                    name="ba-agent-loop",
                ).start()
        return self._loop

    def chat(self, query: str) -> AgentTurn:
        """Synchronous entry point used by Streamlit."""
        loop = self._get_loop()
        # ---- read the long-term memory FIRST (prefetch), then chat ---------
        # Inject retrieved memory units into the query BEFORE it reaches the
        # agent (so both the real-LLM and fallback paths see the same block).
        try:
            from memory.graph_store import get_bank_memory

            mem_block = get_bank_memory().prefetch(query, top_k=6)
            if mem_block:
                augmented = f"{mem_block}\n\nBA says: {query}"
            else:
                augmented = query
        except Exception as exc:  # noqa: BLE001
            augmented = query
            # Don't fail the turn just because memory is unavailable.
            # (prefetch returns "" on its own failures anyway, so this is
            # defence in depth.)

        turn = asyncio.run_coroutine_threadsafe(self._achat(augmented), loop).result(
            timeout=300
        )
        # The AgentTurn still records the raw user query for the UI transcript.
        turn.user = query

        # Feed the BA's words to the JiuwenMemory kernel: its construction
        # pipeline infers entities/relations from the dialogue automatically.
        # Runs on the caller thread — the kernel's sync add() manages its own
        # event loop internally (must not run on the agent loop above).
        try:
            from memory.graph_store import get_bank_memory

            # Recent turns give the terminology extractor context for
            # pronoun resolution ("it", "that group", ...) in follow-ups.
            recent = "\n".join(
                f"BA: {t.user}\nAssistant: {t.assistant[:200]}"
                for t in self._history[-2:]
            )
            note = get_bank_memory().remember(query, context=recent)
            turn.tool_trace.append(f"[memory] remember(user turn) -> {note}")
        except Exception as exc:  # noqa: BLE001
            turn.tool_trace.append(f"[memory] remember failed: {exc}")
        self._history.append(turn)
        return turn

    async def _achat(self, query: str) -> AgentTurn:
        if self._use_real_llm and self._agent is not None:
            return await self._chat_with_llm(query)
        return self._chat_fallback(query)

    # ------------------------------------------------------------- real LLM
    async def _chat_with_llm(self, query: str) -> AgentTurn:
        try:
            result = await self._agent.invoke(
                {"query": query, "conversation_id": self._conversation_id}
            )
            output = (result or {}).get("output", "") if isinstance(result, dict) else str(result)
            return AgentTurn(user=query, assistant=output or "(no response)")
        except Exception as exc:  # noqa: BLE001
            return AgentTurn(
                user=query,
                assistant=f"LLM agent failed: {exc}. Falling back to schema-aware assistant.",
            )

    # ----------------------------------------------------------- fallback
    def _chat_fallback(self, query: str) -> AgentTurn:
        """Deterministic multi-turn assistant: context -> intent -> SQL ->
        execute -> explain.

        Keeps the demo fully functional without an LLM, including follow-up
        turns: short/pronoun questions inherit the previous turn's intent
        (and its SQL) instead of failing to match. Ontology extraction is
        handled by the JiuwenMemory kernel in ``chat()`` for every turn,
        regardless of which path produced the answer.
        """
        from db import get_connection

        q = query.lower()
        trace: list[str] = ["[tool] get_schema(table_name='') -> banking risk schema (6 tables)"]

        last = self._history[-1] if self._history else None
        sql = self._generate_sql(q)
        is_followup = False

        if sql is None and self._is_followup(query, last):
            # Follow-up turn ("what about its guarantors?"): continue the
            # previous topic by reusing its SQL.
            sql = last.sql if last else None
            is_followup = sql is not None
            trace.append("[context] follow-up detected -> continuing previous query intent")
        elif sql is None and last is not None:
            # Fall back to intent matching over the recent conversation
            # context (e.g. "and the groups?" after a warning-pool question).
            ctx = " ".join(t.user.lower() for t in self._history[-3:])
            sql = self._generate_sql(q + " " + ctx)
            if sql is not None:
                trace.append("[context] matched intent against recent conversation history")

        if sql is None:
            return AgentTurn(
                user=query,
                assistant=(
                    "I couldn't map your request to a known query pattern. "
                    "Try asking about the warning pool, customer exposure, "
                    "group exposure ranking, or guarantee-chain risk — or ask "
                    "a short follow-up about the previous result."
                ),
                tool_trace=trace,
            )

        trace.append(f"[tool] run_sql(sql='{sql[:80]}...')")
        preview = ""
        try:
            import pandas as pd

            conn = get_connection()
            df = pd.read_sql_query(sql, conn)
            conn.close()
            preview = df.head(10).to_string(index=False)
            row_count = len(df)
        except Exception as exc:  # noqa: BLE001
            return AgentTurn(
                user=query,
                assistant=f"SQL execution failed: {exc}",
                sql=sql,
                tool_trace=trace,
            )

        explanation = self._explain(q, row_count, is_followup=is_followup, last=last)
        return AgentTurn(
            user=query,
            assistant=explanation,
            sql=sql,
            result_preview=preview,
            tool_trace=trace,
        )

    @staticmethod
    def _is_followup(query: str, last: "AgentTurn | None") -> bool:
        """Heuristic follow-up detection: short questions or pronoun-bearing
        questions continue the previous topic."""
        if last is None:
            return False
        q = query.lower().strip()
        markers = (
            "it ", "its ", "it'", "them", "they ", "that ", "this ", "the same",
            "what about", "how about", "and the", "any ", "more ",
            "它", "它们", "上面", "刚才", "继续", "还有", "呢", "那些",
        )
        if any(m in q for m in markers):
            return True
        return len(q) < 30 and last.sql != ""

    def _explain(self, q: str, row_count: int, *, is_followup: bool = False,
                 last: "AgentTurn | None" = None) -> str:
        prefix = ""
        if is_followup and last is not None:
            topic = (last.user or "").strip().rstrip("?.!")
            prefix = f"Following up on \"{topic[:60]}\" — "

        if any(k in q for k in ("warning pool", "预警", "risky")):
            return (
                prefix
                + f"Found {row_count} customers in the warning pool. A customer enters the pool "
                "if it is overdue 90+ days, or if its guarantor is overdue 90+ days. "
                "Exposure is calculated as outstanding on-balance loans plus active off-balance "
                "bank guarantees (excluding settled/expired records), per your caliber."
            )
        if any(k in q for k in ("group exposure", "group risk", "top group")):
            return (
                prefix
                + f"Here are the groups ranked by total risk exposure. "
                "Exposure = outstanding loans + active guarantees, summed across all group members."
            )
        if any(k in q for k in ("exposure", "敞口")):
            return (
                prefix
                + f"Exposure breakdown for {row_count} customers. Each customer's exposure "
                "= on-balance outstanding loans + off-balance active guarantees."
            )
        if any(k in q for k in ("guarant", "担保")):
            return (
                prefix
                + f"Guarantee-chain risk view ({row_count} rows). When a guarantor falls into "
                "the overdue-90+ set, its guaranteed customers are flagged for cross-risk."
            )
        if any(k in q for k in ("core enterprise", "核心")):
            return (
                prefix
                + f"Core enterprises ({row_count}): a group is core when it has a group credit "
                "host unit AND at least 3 member units."
            )
        return prefix + f"Continuing the previous query — it returned {row_count} rows this time."

    # ------------------------------------------------------- SQL generation
    def _generate_sql(self, q: str) -> str | None:
        # Warning pool customers with exposure + guarantor cross-risk
        if any(k in q for k in ("warning pool", "预警", "risky customer", "risk list")):
            return _WARNING_POOL_SQL

        # Group-level exposure ranking
        if any(k in q for k in ("group exposure", "group risk", "top group", "largest exposure", "集团敞口")):
            return _GROUP_EXPOSURE_SQL

        # Customer exposure (on vs off balance)
        if any(k in q for k in ("exposure", "敞口", "risk exposure")):
            return _CUSTOMER_EXPOSURE_SQL

        # Guarantee chain risk
        if any(k in q for k in ("guarant", "担保", "guarantee chain", "cross risk")):
            return _GUARANTEE_CHAIN_SQL

        # Core enterprises
        if any(k in q for k in ("core enterprise", "核心企业", "core customer")):
            return _CORE_ENTERPRISE_SQL

        # No direct match — the caller decides how to continue (follow-up
        # inheritance, context matching, or a friendly clarification).
        return None


# ---------------------------------------------------------------------------
# Pre-built SQL patterns (used by the deterministic fallback)
# ---------------------------------------------------------------------------

_WARNING_POOL_SQL = """WITH overdue_set AS (
  SELECT cust_id FROM overdue WHERE overdue_days >= 90
),
warning_pool AS (
  SELECT cust_id FROM overdue_set
  UNION
  SELECT g.cust_id FROM guarantee_relation g
  JOIN overdue_set o ON g.guarantor_cust_id = o.cust_id
),
exposure AS (
  SELECT cust_id, SUM(balance) AS amt FROM loan
   WHERE loan_status='OUTSTANDING' GROUP BY cust_id
  UNION ALL
  SELECT cust_id, SUM(balance) FROM bank_guarantee
   WHERE g_status='ACTIVE' GROUP BY cust_id
)
SELECT c.cust_name AS customer, gm.group_name AS "group", c.host_branch AS branch,
       COALESCE(SUM(e.amt),0) AS exposure_wan,
       g.guarantor_cust_id AS guarantor,
       CASE WHEN g.guarantor_cust_id IN (SELECT cust_id FROM warning_pool)
            THEN 'guarantor also in warning pool' ELSE '' END AS cross_risk
FROM warning_pool w
JOIN ecif_customer c ON w.cust_id=c.cust_id
LEFT JOIN group_metadata gm ON c.group_id=gm.group_id
LEFT JOIN exposure e ON c.cust_id=e.cust_id
LEFT JOIN guarantee_relation g ON c.cust_id=g.cust_id
GROUP BY c.cust_name, gm.group_name, c.host_branch, g.guarantor_cust_id
ORDER BY exposure_wan DESC"""

_GROUP_EXPOSURE_SQL = """WITH exposure AS (
  SELECT cust_id, SUM(balance) AS amt FROM loan WHERE loan_status='OUTSTANDING' GROUP BY cust_id
  UNION ALL
  SELECT cust_id, SUM(balance) FROM bank_guarantee WHERE g_status='ACTIVE' GROUP BY cust_id
)
SELECT gm.group_name AS "group",
       COUNT(DISTINCT c.cust_id) AS members,
       COALESCE(SUM(e.amt),0) AS total_exposure_wan
FROM group_metadata gm
LEFT JOIN ecif_customer c ON c.group_id=gm.group_id
LEFT JOIN exposure e ON e.cust_id=c.cust_id
GROUP BY gm.group_name
ORDER BY total_exposure_wan DESC"""

_CUSTOMER_EXPOSURE_SQL = """WITH on_bal AS (
  SELECT cust_id, SUM(balance) AS on_balance FROM loan WHERE loan_status='OUTSTANDING' GROUP BY cust_id
), off_bal AS (
  SELECT cust_id, SUM(balance) AS off_balance FROM bank_guarantee WHERE g_status='ACTIVE' GROUP BY cust_id
)
SELECT c.cust_name,
       COALESCE(o.on_balance,0) AS on_balance_loan_wan,
       COALESCE(f.off_balance,0) AS off_balance_guarantee_wan,
       COALESCE(o.on_balance,0)+COALESCE(f.off_balance,0) AS total_exposure_wan
FROM ecif_customer c
LEFT JOIN on_bal o ON c.cust_id=o.cust_id
LEFT JOIN off_bal f ON c.cust_id=f.cust_id
ORDER BY total_exposure_wan DESC"""

_GUARANTEE_CHAIN_SQL = """WITH overdue_set AS (
  SELECT cust_id FROM overdue WHERE overdue_days >= 90
)
SELECT c.cust_name AS guaranteed_customer,
       g2.cust_name AS guarantor,
       gr.guarantee_amt AS guarantee_amt_wan,
       CASE WHEN gr.guarantor_cust_id IN (SELECT cust_id FROM overdue_set)
            THEN 'guarantor overdue 90+' ELSE 'ok' END AS guarantor_status
FROM guarantee_relation gr
JOIN ecif_customer c ON gr.cust_id=c.cust_id
JOIN ecif_customer g2 ON gr.guarantor_cust_id=g2.cust_id
ORDER BY guarantor_status DESC, guarantee_amt_wan DESC"""

_CORE_ENTERPRISE_SQL = """SELECT gm.group_name, gm.group_type,
       COUNT(c.cust_id) AS member_count,
       MAX(CASE WHEN c.is_group_host='Y' THEN 1 ELSE 0 END) AS has_host,
       CASE WHEN MAX(CASE WHEN c.is_group_host='Y' THEN 1 ELSE 0 END)=1
                 AND COUNT(c.cust_id)>=3 THEN 'Y' ELSE 'N' END AS is_core_enterprise
FROM group_metadata gm
LEFT JOIN ecif_customer c ON c.group_id=gm.group_id
GROUP BY gm.group_name, gm.group_type
ORDER BY is_core_enterprise DESC, member_count DESC"""


# -- module-level singleton -------------------------------------------------

_ba_agent: BAAgent | None = None


def get_ba_agent() -> BAAgent:
    global _ba_agent
    if _ba_agent is None:
        _ba_agent = BAAgent()
    return _ba_agent

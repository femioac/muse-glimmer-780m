"""HTTP request handling for the shifter-780m server."""

import json
import os
import socket
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler
from urllib.parse import unquote

from shifter_serve.engine import ClientGone, DEFAULT_CACHE_DIR, Preempted, _socket_disconnected
from shifter_serve.generation import Model, THINK_CLOSE_TAG
from shifter_serve.output import InklingParser, MuseParser, parse_tool_calls
from shifter_serve import responses as responses_api


def _think_close_index(held):
    """Index of a think-close tag that ends the reasoning block, or None.

    Matches llama.cpp: the block ends at ``\\n</think>`` (the tag at the start of
    a line) or at a bare ``</think>``. Streaming feeds the tag in as its own
    token, so a real close sits at the start of the buffer, at the start of a
    line, or just arrived at the end of the buffer. A tag found mid-line (text
    before and after it) is not a close and returns None so the caller keeps it
    as reasoning instead of closing early and leaking reasoning into the answer.
    """
    i = held.find(THINK_CLOSE_TAG)
    while i >= 0:
        if i == 0 or held[i - 1] == "\n" or i + len(THINK_CLOSE_TAG) == len(held):
            return i
        i = held.find(THINK_CLOSE_TAG, i + 1)
    return None


def is_codex_thread_title(body):
    cm = body.get("client_metadata")
    if not isinstance(cm, dict):
        return False
    raw = cm.get("x-codex-turn-metadata")
    if isinstance(raw, str):
        try:
            meta = json.loads(raw)
        except ValueError:
            return False
    elif isinstance(raw, dict):
        meta = raw
    else:
        return False
    return isinstance(meta, dict) and meta.get("thread_source") == "thread_title"


def is_ephemeral_request(body):
    """Detect one-shot background utility prompts (e.g. OpenCode session titling)
    that should never be cached and don't need long chain-of-thought thinking."""
    if is_codex_thread_title(body):
        return True
    if body.get("tools"):
        return False
    msgs = body.get("messages") or []
    if not msgs or len(msgs) > 3:
        return False
    sys_parts = []
    for m in msgs:
        if m.get("role") not in ("system", "developer"):
            break
        c = m.get("content")
        if isinstance(c, str):
            sys_parts.append(c)
        elif isinstance(c, list):
            for part in c:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    sys_parts.append(part["text"])
    if not sys_parts:
        return False
    text = "\n".join(sys_parts).lower()
    return (
        "you name conversations so the user can find them later" in text
        or "title generator" in text
        or "output only a thread title" in text
        or ("generate a" in text and "title" in text and len(text) < 4000)
    )


def api_path(path):
    """Request path without trailing slash; also accepts /chat/completions etc. without /v1
    (some agent clients call the base URL without /v1, as llama-server allows)."""
    p = path.split("?", 1)[0].rstrip("/")
    if p in ("/models", "/chat/completions", "/completions") or p.startswith("/models/"):
        p = "/v1" + p
    return p


_REASONING_PRESETS = {
    "none": {"effort": "none", "description": "Disable reasoning"},
    "low": {"effort": "low", "description": "Fast responses with lighter reasoning"},
    "medium": {"effort": "medium", "description": "Balances speed and reasoning depth"},
    "high": {"effort": "high", "description": "Greater reasoning depth for complex tasks"},
    "xhigh": {"effort": "xhigh", "description": "Maximum reasoning depth"},
}


def _model_reasoning_info(model):
    thinking_off = getattr(model, "default_thinking", None) is False
    if getattr(model, "is_muse", False):
        efforts = ("low", "medium", "high", "xhigh")
        default = "low" if thinking_off else "high"
    elif getattr(model, "is_qwen4", False):
        efforts = ("none", "low", "high", "xhigh")
        default = "none" if thinking_off else "high"
    elif getattr(model, "is_inkling", False):
        efforts = ("none", "low", "medium", "high", "xhigh")
        default = "none" if thinking_off else "high"
    else:
        efforts = ("none", "high")
        default = "none" if thinking_off else "high"
    return default, [dict(_REASONING_PRESETS[e]) for e in efforts]


def model_list_payload(model):
    cap = model.engine.capacity
    default_effort, levels = _model_reasoning_info(model)
    modalities = ["text", "image"] if getattr(model.engine, "vision", False) else ["text"]
    codex_entry = {
        "slug": model.name,
        "display_name": model.name,
        "description": f"Local {model.name} served by shifter-780m",
        "visibility": "list",
        "supported_in_api": True,
        "priority": 0,
        "minimal_client_version": "0.0.0",
        "prefer_websockets": False,
        "shell_type": "shell_command",
        "default_reasoning_summary": "none",
        "default_reasoning_level": default_effort,
        "supported_reasoning_levels": levels,
        "support_verbosity": False,
        "experimental_supported_tools": [],
        "base_instructions": "You are a helpful coding assistant.",
        "context_window": cap,
        "max_context_window": cap,
        "input_modalities": modalities,
        "supports_reasoning_summaries": True,
        "supports_parallel_tool_calls": True,
        "truncation_policy": {"mode": "tokens", "limit": 10000},
    }
    openai_entry = {
        "id": model.name,
        "object": "model",
        "type": "model",
        "display_name": model.name,
        "owned_by": "local",
        "context_length": cap,
        "max_context_length": cap,
        "max_input_tokens": cap,
        "max_model_len": cap,
        "context_window": cap,
        "default_reasoning_level": default_effort,
        "supported_reasoning_levels": levels,
        "supports_reasoning_summaries": True,
        "input_modalities": modalities,
    }
    return {
        "object": "list",
        "data": [openai_entry],
        "models": [codex_entry],
        "has_more": False,
        "first_id": model.name,
        "last_id": model.name,
    }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    model: Model = None
    _stream_started = False
    _stream_done = False
    _stream_open = False   # a chunked response is in progress
    _responded = False     # a complete response (stream or JSON) was already sent

    def _client_sock(self):
        sock = getattr(self, "connection", None)
        if not isinstance(sock, socket.socket):
            return None
        try:
            return sock if sock.fileno() >= 0 else None
        except OSError:
            return None

    def _client_gone(self):
        return _socket_disconnected(self._client_sock())

    def log_message(self, fmt, *a):
        sys.stderr.write("%s %s\n" % (self.address_string(), fmt % a))

    def send_json(self, code, obj, extra_headers=None):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)
        self._responded = True

    def _send_error(self, code, message, type_):
        """Answer a failed request: JSON, or an SSE error event plus the
        terminating chunk when a chunked stream is already in progress."""
        obj = {"error": {"message": message, "type": type_}}
        if self._stream_open:
            # A second status line would corrupt the chunked body already sent.
            self._stream_open = False
            self._stream_done = True
            self._responded = True
            try:
                self.sse(obj)
                self.wfile.write(b"0\r\n\r\n")  # terminating chunk, no [DONE] sentinel
                self.wfile.flush()
            except (ClientGone, OSError):
                pass  # the client is gone; nobody is left to tell
        elif not self._responded and not self._stream_done:
            try:
                self.send_json(code, obj)
            except OSError:
                pass  # the client is gone; nobody is left to tell
        else:
            sys.stderr.write("chat: error after the response was already sent\n")

    def do_GET(self):
        path = api_path(self.path)
        if path == "/v1/models":
            self.send_json(200, model_list_payload(self.model))
        elif path == "/codex/models.json":
            self.send_json(200, {"models": model_list_payload(self.model)["models"]})
        elif path.startswith("/v1/models/"):
            mid = unquote(path[len("/v1/models/"):])
            if mid == self.model.name:
                self.send_json(200, model_list_payload(self.model)["data"][0])
            else:
                self.send_json(404, {"error": {"message": f"Model '{mid}' not found",
                                               "type": "not_found_error", "code": "model_not_found"}})
        elif path in ("/health", ""):
            self.send_json(200, {"status": "ok"})
        else:
            self.send_json(404, {"error": {"message": "not found"}})

    def _dump_debug_request(self, path, body):
        if not getattr(self.model, "debug_requests", False):
            return None
        cache_dir = getattr(getattr(self.model, "engine", None), "cache_dir", "") or DEFAULT_CACHE_DIR
        try:
            os.makedirs(cache_dir, exist_ok=True)
            ts = time.strftime("%Y%m%d-%H%M%S")
            fname = f"debug-{ts}-{uuid.uuid4().hex[:8]}.json"
            fpath = os.path.join(cache_dir, fname)
            record = {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "path": path,
                "client": self.address_string() if hasattr(self, "client_address") else "",
                "request": body,
                "server_tool_rounds": [],
            }
            with open(fpath, "w", encoding="utf-8") as f:
                json.dump(record, f, ensure_ascii=False, indent=2)
            sys.stderr.write(f"debug: saved request to {fpath}\n")
            return fpath, record
        except OSError as e:
            sys.stderr.write(f"debug: failed saving request: {e}\n")
            return None

    def _update_debug_record(self, debug_ctx, entry):
        if not debug_ctx:
            return
        fpath, record = debug_ctx
        record["server_tool_rounds"].append(entry)
        try:
            with open(fpath, "w", encoding="utf-8") as f:
                json.dump(record, f, ensure_ascii=False, indent=2)
        except OSError:
            pass

    def do_POST(self):
        self._stream_started = False
        self._stream_done = False
        self._stream_open = False
        self._responded = False
        self._debug_ctx = None
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            path = api_path(self.path)
            if path in ("/v1/chat/completions", "/v1/completions", "/v1/responses", "/responses"):
                self._debug_ctx = self._dump_debug_request(path, body)
            if path == "/v1/chat/completions":
                self.chat(body)
            elif path == "/v1/completions":
                self.completion(body)
            elif path in ("/v1/responses", "/responses"):
                self.responses_post(body)
            else:
                self.send_json(404, {"error": {"message": "not found"}})
        except Preempted:
            # Answer the superseded request (an SSE error event if its stream is
            # open) so its client does not wait on a keep-alive connection.
            sys.stderr.write("chat: preempted by a newer request\n")
            self._send_error(409, "request superseded by a newer request", "request_superseded")
        except ClientGone:
            # Client switched sessions/reloaded mid-stream; generation stops and the
            # engine is rolled back to the prompt state, so nothing to report.
            self.close_connection = True
            sys.stderr.write("chat: client disconnected mid-stream\n")
        except (BrokenPipeError, ConnectionError):
            pass  # client hung up; the connection is gone, nothing left to report
        except (ValueError, KeyError, TypeError) as e:
            self._send_error(400, str(e), "invalid_request_error")
        except Exception as e:  # engine failure or any other server fault
            self._send_error(500, str(e), "server_error")

    def sse(self, obj):
        data = ("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode()
        try:
            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
            self.wfile.flush()
        except OSError as e:
            raise ClientGone from e

    def sse_resp(self, event):
        """Write one Responses API SSE frame: an ``event:`` line plus the
        ``data:`` line. The Responses wire format names each event with an
        ``event:`` field (the chat-completions stream is data-only); the JSON
        payload also carries the same name in its ``type`` field."""
        name = event.get("type", "message")
        data = ("event: " + name + "\ndata: " + json.dumps(event, ensure_ascii=False) + "\n\n").encode()
        try:
            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
            self.wfile.flush()
        except OSError as e:
            raise ClientGone from e

    def start_stream(self, extra_headers=None):
        self._stream_open = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self._stream_started = True

    def end_stream(self):
        self._stream_open = False
        self._stream_done = True
        self._responded = True
        try:
            self.wfile.write(b"e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n")
            self.wfile.flush()
        except OSError as e:
            raise ClientGone from e

    def end_resp_stream(self):
        """Terminate a Responses API chunked stream. Unlike chat completions,
        the Responses stream has no ``[DONE]`` sentinel (llama.cpp ends it the
        same way), so only the terminating chunk is written."""
        self._stream_open = False
        self._stream_done = True
        self._responded = True
        try:
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except OSError as e:
            raise ClientGone from e

    def _build_usage(self, m, stats, reasoning_text):
        eff_toks = stats["effective_prompt_tokens"]
        orig_toks = stats["original_prompt_tokens"]
        report_eff = m.compaction_config.report_effective_usage
        prompt_toks = eff_toks if report_eff else orig_toks
        comp_toks = stats["completion_tokens"]
        r_clean = (reasoning_text or "").strip("\n")
        reasoning_toks = m._count_text_tokens(r_clean) if r_clean else 0
        usage = {
            "prompt_tokens": prompt_toks,
            "completion_tokens": comp_toks,
            "total_tokens": prompt_toks + comp_toks,
            "prompt_tokens_details": {"cached_tokens": stats["cached_tokens"]},
            "completion_tokens_details": {"reasoning_tokens": reasoning_toks},
        }
        if stats.get("compaction") is not None:
            usage["shifter_compaction"] = stats["compaction"]
        return usage

    def _build_timings(self, stats):
        """llama.cpp-compatible timings object (tools/server/server-common.cpp,
        server_slot_stats::to_json), attached top-level as "timings" in streaming
        and non-streaming responses. prompt_n/prompt_ms cover only the tokens that
        were not served from cache (the cached count goes in cache_n); rates use
        predicted_n - 1 decode steps because the first token is free: the engine
        samples it from the logits left over by prefill, exactly like llama.cpp."""
        prompt_n = stats.get("prefilled", 0)
        prompt_ms = (stats.get("prefill_s") or 0.0) * 1e3
        pred_n = stats.get("completion_tokens", 0)
        pred_ms = (stats.get("decode_s") or 0.0) * 1e3
        steps = pred_n - 1 if pred_n > 0 else 0
        t = {
            "cache_n": stats.get("cached_tokens", 0),
            "prompt_n": prompt_n,
            "prompt_ms": round(prompt_ms, 3),
            "prompt_per_token_ms": round(prompt_ms / prompt_n, 3) if prompt_n else 0.0,
            "prompt_per_second": round(1e3 / prompt_ms * prompt_n, 2) if prompt_ms > 0 else 0.0,
            "predicted_n": pred_n,
            "predicted_ms": round(pred_ms, 3),
            "predicted_per_token_ms": round(pred_ms / steps, 3) if steps > 0 else 0.0,
            "predicted_per_second": round(1e3 / pred_ms * steps, 2) if pred_ms > 0 and steps > 0 else 0.0,
        }
        drafted = stats.get("spec_drafted", 0)
        if drafted > 0:
            t["draft_n"] = drafted
            t["draft_n_accepted"] = stats.get("spec_accepted", 0)
        return t

    def chat(self, body):
        m = self.model
        ephemeral = is_ephemeral_request(body)
        serial = m.engine.begin_fg_wait() if not ephemeral else None
        try:
            # Only with --preempt does a newer request stop this one; otherwise
            # requests queue as before (several clients may share the server).
            self._chat_locked(body, ephemeral, serial if m.engine.preempt else None)
        finally:
            if not ephemeral:
                m.engine.end_fg_wait()

    def _chat_prepare(self, body, ephemeral):
        """Validate the request and build the generation context.

        Shared by /v1/chat/completions and /v1/responses. Runs before any
        response bytes are written, so a validation failure (e.g. context
        capacity exceeded) is reported as a plain JSON error instead of
        corrupting an in-progress stream.

        Returns a dict with everything _chat_run needs.
        """
        m = self.model
        cap = m.chat_reasoning_budget(body, ephemeral)
        tkw = m.template_kwargs(body, ephemeral=ephemeral) if cap >= 0 else None
        prompt, ids, images, prep_ctx = m.prepare_chat(body, ephemeral=ephemeral, tkw=tkw)
        budget = None
        if cap >= 0:
            close_token = m.reasoning_close_token(prompt, ids, tkw)
            if close_token is not None:
                budget = (cap, close_token)
        if ephemeral:
            split = sys_split = query_split = preuser_split = None
        else:
            split, sys_split, query_split, preuser_split = m.compute_splits(body, ids, prep_ctx=prep_ctx)
        return {"body": body, "ephemeral": ephemeral, "ids": ids, "images": images,
                "prompt": prompt, "comp_ctx": (prep_ctx[2], prep_ctx[3]), "budget": budget,
                "split": split, "sys_split": sys_split,
                "query_split": query_split, "preuser_split": preuser_split,
                "thinking": prompt.endswith(("<think>\n", "<think>"))}

    def _chat_run(self, ctx, serial, on_delta=None, on_progress=None, on_call=None):
        """Run the generation loop over a context from _chat_prepare.

        on_delta: optional callback invoked as on_delta(kind, piece) for each
        logical output delta (kind is "reasoning" or "content"); invoked only
        when given, i.e. for streaming requests.
        on_progress: optional callback for prefill progress events.

        Returns {"reasoning", "content", "calls", "finish", "usage", "stats"}.
        Raises Preempted when a newer request superseded this one.
        """
        m = self.model
        body, ephemeral = ctx["body"], ctx["ephemeral"]
        ids, images, comp_ctx = ctx["ids"], ctx["images"], ctx["comp_ctx"]
        prompt = ctx["prompt"]
        budget, thinking = ctx["budget"], ctx["thinking"]
        split, sys_split = ctx["split"], ctx["sys_split"]
        query_split, preuser_split = ctx["query_split"], ctx["preuser_split"]
        stats = {}
        finish = None
        client_sock = self._client_sock()
        client_gone = self._client_gone if client_sock is not None else None
        if m.is_inkling or getattr(m, "is_muse", False):
            if getattr(m, "is_muse", False):
                ip = MuseParser(initial_mode="header", tools=body.get("tools"))
            else:
                init_mode = "text" if prompt.endswith("<|message_model|><|content_text|>") else "idle"
                ip = InklingParser(initial_mode=init_mode)
            emitted_calls = 0
            for delta, fin in m.run(ids, body, split=split, sys_split=sys_split,
                                    query_split=query_split, preuser_split=preuser_split,
                                    serial=serial, ephemeral=ephemeral,
                                    on_progress=on_progress, images=images, comp_ctx=comp_ctx,
                                    client_sock=client_sock, client_gone=client_gone,
                                    stats_out=stats):
                if fin:
                    finish = fin
                if delta:
                    for kind, piece in ip.feed(delta):
                        if on_delta is not None and piece:
                            on_delta(kind, piece)
                    if on_call is not None:
                        while emitted_calls < len(ip.calls):
                            on_call(ip.calls[emitted_calls])
                            emitted_calls += 1
            if finish is None:
                raise Preempted
            for kind, piece in ip.finalize():
                if on_delta is not None and piece:
                    on_delta(kind, piece)
            if on_call is not None:
                while emitted_calls < len(ip.calls):
                    on_call(ip.calls[emitted_calls])
                    emitted_calls += 1
            reasoning = ip.reasoning
            content = ip.content
            calls = ip.calls
            if calls:
                finish = "tool_calls"
            usage = self._build_usage(m, stats, reasoning)
            stats.setdefault("cache_hit_str", "")
            sys.stderr.write("chat: %(prompt_tokens)d prompt (%(prefilled)d prefilled, %(prefill_s).2f s, %(cache)s%(cache_hit_str)s), "
                             "%(completion_tokens)d out (%(decode_s).2f s, %(tok_s).1f tok/s%(spec_str)s)\n" % stats)
            return {"reasoning": reasoning, "content": content, "calls": calls,
                    "segments": getattr(ip, "segments", None),
                    "finish": finish, "usage": usage, "stats": stats}
        text, in_think, held, sent_content = "", thinking, "", ""
        for delta, fin in m.run(ids, body, split=split, sys_split=sys_split,
                                query_split=query_split, preuser_split=preuser_split,
                                serial=serial, ephemeral=ephemeral,
                                on_progress=on_progress, images=images, comp_ctx=comp_ctx,
                                reasoning_budget=budget,
                                client_sock=client_sock, client_gone=client_gone,
                                stats_out=stats):
            text += delta
            if fin:
                finish = fin
            if on_delta is None or not delta:
                continue
            held += delta
            if in_think:
                close_at = _think_close_index(held)
                if close_at is not None:
                    r, held = held[:close_at], held[close_at + len(THINK_CLOSE_TAG):].lstrip("\n")
                    if r:
                        on_delta("reasoning", r)
                    in_think = False
                elif not THINK_CLOSE_TAG.startswith(held[-8:].lstrip()) or len(held) > 16:
                    keep = 8
                    r, held = held[:-keep], held[-keep:]
                    if r:
                        on_delta("reasoning", r)
            if not in_think and held:
                if not sent_content:
                    held = held.lstrip("\n")
                    if not held:
                        continue
                if "<tool_call>" in text.split(THINK_CLOSE_TAG)[-1]:
                    continue  # tool calls are sent whole at the end
                safe = held if "<" not in held[-12:] else held[:held.rfind("<")]
                if safe:
                    on_delta("content", safe)
                    sent_content += safe
                    held = held[len(safe):]
        if finish is None:
            raise Preempted
        reasoning, content = "", text
        if thinking:
            close_at = _think_close_index(text)
            if close_at is None:
                close_at = text.find(THINK_CLOSE_TAG)
            if close_at >= 0:
                reasoning, content = text[:close_at], text[close_at + len(THINK_CLOSE_TAG):]
            else:
                reasoning, content = text, ""
        content, calls = parse_tool_calls(content.strip("\n"), body.get("tools"))
        if calls:
            finish = "tool_calls"
        usage = self._build_usage(m, stats, reasoning)
        if stats.get("compaction"):
            cm = stats["compaction"]
            comp_note = (f", compact orig={cm['original_prompt_tokens']} eff={cm['effective_prompt_tokens']} "
                         f"turns={cm['compacted_turns']}/{cm['completed_turns']} masked={cm['masked_tool_outputs']}")
        else:
            comp_note = ""
        stats.setdefault("cache_hit_str", "")
        sys.stderr.write(("chat: %(prompt_tokens)d prompt (%(prefilled)d prefilled, %(prefill_s).2f s, %(cache)s%(cache_hit_str)s), "
                          "%(completion_tokens)d out (%(decode_s).2f s, %(tok_s).1f tok/s%(spec_str)s)" % stats)
                         + comp_note + "\n")
        if on_delta is not None:
            if held and not in_think and not calls:
                if not sent_content:
                    held = held.lstrip("\n")
                if held:
                    on_delta("content", held)
            elif in_think and held:
                on_delta("reasoning", held)
            if calls and content:
                if content.startswith(sent_content):
                    rem = content[len(sent_content):]
                elif sent_content.rstrip() == content.rstrip():
                    rem = ""
                else:
                    rem = "" if sent_content else content
                if rem:
                    on_delta("content", rem)
        return {"reasoning": reasoning, "content": content, "calls": calls,
                "finish": finish, "usage": usage, "stats": stats}

    def _prepare_server_tools(self, body, ephemeral, tool_hints=None):
        registry = None if ephemeral else getattr(self.model, "server_tools", None)
        client_tools = body.get("tools")
        if registry is None or not getattr(registry, "tools", None):
            return body, None, set(), client_tools
        merged_tools, server_names = registry.merge_tools(
            client_tools,
            tool_choice=body.get("tool_choice"),
            extra_server_names=tool_hints,
        )
        if not server_names:
            return body, None, set(), client_tools
        eff_body = dict(body)
        eff_body["tools"] = merged_tools
        return eff_body, registry, server_names, client_tools

    @staticmethod
    def _merge_usage(acc, cur):
        if acc is None:
            return {
                "prompt_tokens": cur["prompt_tokens"],
                "completion_tokens": cur["completion_tokens"],
                "total_tokens": cur["total_tokens"],
                "prompt_tokens_details": dict(cur.get("prompt_tokens_details") or {}),
                "completion_tokens_details": dict(cur.get("completion_tokens_details") or {}),
                **({"shifter_compaction": cur["shifter_compaction"]} if "shifter_compaction" in cur else {}),
            }
        pt = acc["prompt_tokens"] + cur["prompt_tokens"]
        ct = acc["completion_tokens"] + cur["completion_tokens"]
        cached = (acc.get("prompt_tokens_details") or {}).get("cached_tokens", 0) + (cur.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        rt = (acc.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) + (cur.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
        out = {
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": pt + ct,
            "prompt_tokens_details": {"cached_tokens": cached},
            "completion_tokens_details": {"reasoning_tokens": rt},
        }
        if "shifter_compaction" in cur:
            out["shifter_compaction"] = cur["shifter_compaction"]
        return out

    def _run_with_server_tools(self, first_ctx, eff_body, registry, server_names, client_tools,
                               ephemeral, serial, on_delta=None, on_progress=None, on_call=None):
        if registry is None or not server_names:
            return self._chat_run(first_ctx, serial, on_delta=on_delta, on_progress=on_progress, on_call=on_call)
        work_messages = list(eff_body.get("messages") or [])
        ctx = first_ctx
        total_usage = None
        all_reasoning = []
        max_rounds = registry.max_rounds
        for round_idx in range(max_rounds + 1):
            result = self._chat_run(ctx, serial, on_delta=on_delta, on_progress=on_progress)
            total_usage = self._merge_usage(total_usage, result["usage"])
            if result["reasoning"]:
                all_reasoning.append(result["reasoning"].strip("\n"))
            calls = result["calls"]
            server_calls = [c for c in calls if (c.get("function") or {}).get("name") in server_names]
            if not server_calls or round_idx >= max_rounds:
                result["usage"] = total_usage
                result["reasoning"] = "\n".join(all_reasoning)
                return result
            exec_results = registry.execute_calls(server_calls)
            self._update_debug_record(getattr(self, "_debug_ctx", None), {
                "round": round_idx,
                "calls": server_calls,
                "results": exec_results,
            })
            if on_delta is not None:
                for r in exec_results:
                    status = "ok" if r["ok"] else "error"
                    note = f"\n[tool: {r['name']}] {status} ({r['elapsed_s']:.2f}s)\n"
                    on_delta("reasoning", note)
                    all_reasoning.append(note.strip("\n"))
            asst_msg = {"role": "assistant", "content": result["content"], "tool_calls": server_calls}
            if result["reasoning"]:
                asst_msg["reasoning_content"] = result["reasoning"].strip("\n")
            work_messages.append(asst_msg)
            for r in exec_results:
                work_messages.append({
                    "role": "tool",
                    "tool_call_id": r["call_id"],
                    "name": r["name"],
                    "content": r["content"],
                })
            next_body = dict(eff_body)
            next_body["messages"] = work_messages
            if round_idx + 1 >= max_rounds:
                if client_tools:
                    next_body["tools"] = client_tools
                else:
                    next_body.pop("tools", None)
            ctx = self._chat_prepare(next_body, ephemeral)
        return result

    def _chat_locked(self, body, ephemeral, serial=None):
        m = self.model
        eff_body, registry, server_names, client_tools = self._prepare_server_tools(body, ephemeral)
        ctx = self._chat_prepare(eff_body, ephemeral)
        stream = bool(body.get("stream"))
        cid, created = "chatcmpl-" + uuid.uuid4().hex, int(time.time())
        base = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": m.name}
        stream_opts = body.get("stream_options") if isinstance(body.get("stream_options"), dict) else {}
        send_prefill = (
            stream
            and body.get("prefill_progress") is not False
            and stream_opts.get("include_prefill") is not False
        )
        if stream:
            self.start_stream()
            self.sse(dict(base, choices=[{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]))
        on_progress = (
            (lambda info: self.sse(dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": None}], prefill=info)))
            if send_prefill else None
        )

        def on_delta(kind, piece):
            field = "reasoning_content" if kind == "reasoning" else "content"
            self.sse(dict(base, choices=[{"index": 0, "delta": {field: piece}, "finish_reason": None}]))

        result = self._run_with_server_tools(
            ctx, eff_body, registry, server_names, client_tools, ephemeral, serial,
            on_delta=on_delta if stream else None,
            on_progress=on_progress,
        )
        reasoning, content, calls = result["reasoning"], result["content"], result["calls"]
        finish, usage = result["finish"], result["usage"]
        timings = self._build_timings(result["stats"])

        if stream:
            if calls:
                self.sse(dict(base, choices=[{"index": 0, "delta": {"tool_calls": [
                    dict(c, index=i) for i, c in enumerate(calls)]}, "finish_reason": None}]))
            self.sse(dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": finish}],
                          usage=usage, timings=timings))
            self.end_stream()
            if not ephemeral:
                msg = {"role": "assistant", "content": content}
                if reasoning:
                    msg["reasoning_content"] = reasoning.strip("\n")
                if calls:
                    msg["tool_calls"] = calls
                m.notify_turn_finished(body["messages"], msg, body.get("tools"), m.template_kwargs(body, ephemeral=False))
            return
        msg = {"role": "assistant", "content": content}
        if reasoning:
            msg["reasoning_content"] = reasoning.strip("\n")
        if calls:
            msg["tool_calls"] = calls
        self.send_json(200, {"id": cid, "object": "chat.completion", "created": created, "model": m.name,
                             "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                             "usage": usage, "timings": timings})
        if not ephemeral:
            m.notify_turn_finished(body["messages"], msg, body.get("tools"), m.template_kwargs(body, ephemeral=False))

    def responses_post(self, body):
        """OpenAI Responses API (POST /v1/responses): convert the request to a
        chat body, run the shared generation pipeline, and format the result as
        a Responses object (or its SSE event stream)."""
        m = self.model
        chat_body = responses_api.responses_to_chat(body)
        ephemeral = is_ephemeral_request(chat_body)
        serial = m.engine.begin_fg_wait() if not ephemeral else None
        try:
            self._responses_locked(chat_body, body, ephemeral, serial if m.engine.preempt else None)
        finally:
            if not ephemeral:
                m.engine.end_fg_wait()

    def _responses_locked(self, chat_body, resp_body, ephemeral, serial=None):
        m = self.model
        tool_hints = responses_api.extract_builtin_tools(resp_body.get("tools"))
        eff_body, registry, server_names, client_tools = self._prepare_server_tools(
            chat_body, ephemeral, tool_hints=tool_hints,
        )
        ctx = self._chat_prepare(eff_body, ephemeral)
        stream = bool(resp_body.get("stream"))
        resp_id = "resp_" + uuid.uuid4().hex
        created_at = int(time.time())
        tool_name_map = responses_api.extract_tool_map(resp_body.get("tools"))
        ctx_headers = {"X-Model-Context-Length": str(m.engine.capacity)}
        if stream:
            self.start_stream(extra_headers=ctx_headers)
            emitter = responses_api.ResponsesStream(resp_id, m.name, created_at, tool_name_map=tool_name_map)
            for event in emitter.start_events():
                self.sse_resp(event)

            def on_delta(kind, piece):
                for event in (emitter.reasoning_delta(piece) if kind == "reasoning"
                              else emitter.content_delta(piece)):
                    self.sse_resp(event)

            def on_call(call):
                for event in emitter.call_done(call):
                    self.sse_resp(event)
        else:
            emitter = None
            on_delta = None
            on_call = None

        result = self._run_with_server_tools(
            ctx, eff_body, registry, server_names, client_tools, ephemeral, serial,
            on_delta=on_delta, on_call=on_call,
        )
        reasoning, content, calls = result["reasoning"], result["content"], result["calls"]
        finish, usage = result["finish"], result["usage"]

        if stream:
            for event in emitter.final_events(reasoning, content, calls, finish, usage):
                self.sse_resp(event)
            self.end_resp_stream()
        else:
            self.send_json(200, responses_api.build_responses_response(
                resp_id, m.name, created_at, reasoning, content, calls, finish, usage,
                tool_name_map=tool_name_map, segments=result.get("segments")), extra_headers=ctx_headers)
        if not ephemeral:
            msg = {"role": "assistant", "content": content}
            if reasoning:
                msg["reasoning_content"] = reasoning.strip("\n")
            if calls:
                msg["tool_calls"] = calls
            m.notify_turn_finished(chat_body["messages"], msg, chat_body.get("tools"),
                                   m.template_kwargs(chat_body, ephemeral=False))

    def completion(self, body):
        m = self.model
        prompt = body["prompt"]
        ids = m.tok.encode(prompt, add_special_tokens=False).ids
        stats = {}
        text, finish = "", None
        for delta, fin in m.run(ids, body, skip_special_tokens=True, stats_out=stats):
            text += delta
            finish = fin or finish
        self.send_json(200, {"id": "cmpl-" + uuid.uuid4().hex, "object": "text_completion",
                             "created": int(time.time()), "model": m.name,
                             "choices": [{"index": 0, "text": text, "finish_reason": finish}],
                             "usage": {"prompt_tokens": len(ids), "completion_tokens": stats["completion_tokens"]},
                             "timings": self._build_timings(stats)})

"""OpenAI Responses API request conversion and response assembly.

The shared generation pipeline speaks chat completions, so a Responses request
is first converted into a chat-completions body (``responses_to_chat``); the
generation result is then formatted back into a Responses object
(``build_responses_response``) or its SSE event stream (``ResponsesStream``).

Modeled on llama.cpp's ``server_chat_convert_responses_to_chatcmpl`` and
``to_json_oaicompat_resp`` / ``to_json_oaicompat_resp_stream``.
"""

from collections import Counter
import json
import time
import uuid


def _new_id(prefix):
    return prefix + uuid.uuid4().hex


def _split_call_id(call_id):
    """Return the raw id behind a chat-completions tool-call id.

    shifter-780m emits tool-call ids as ``call_<hex>``. The Responses wire
    format wants the function_call item id as ``fc_<hex>`` and its ``call_id``
    as ``call_<hex>``, so strip any existing ``call_`` prefix and rebuild both
    from the raw id (llama.cpp always re-prefixes).
    """
    if isinstance(call_id, str) and call_id.startswith("call_"):
        return call_id[len("call_"):]
    return call_id or ""


def _responses_usage(usage):
    """Map shifter's chat-completions usage dict onto the Responses shape."""
    in_details = usage.get("prompt_tokens_details") or {}
    out_details = usage.get("completion_tokens_details") or {}
    mapped = {
        "input_tokens": usage.get("prompt_tokens", 0),
        "output_tokens": usage.get("completion_tokens", 0),
        "total_tokens": usage.get("total_tokens", 0),
        "input_tokens_details": {"cached_tokens": in_details.get("cached_tokens", 0)},
    }
    reasoning_tokens = out_details.get("reasoning_tokens", 0)
    if reasoning_tokens:
        mapped["output_tokens_details"] = {"reasoning_tokens": reasoning_tokens}
    return mapped


def _termination(finish):
    """(incomplete, incomplete_details) for a shifter finish reason.

    shifter reports "length" when the token budget cut the reply off; the
    Responses API surfaces that as status "incomplete" with reason
    "max_output_tokens". "stop" and "tool_calls" are normal completions.
    """
    if finish == "length":
        return True, {"reason": "max_output_tokens"}
    return False, None


def _flatten_responses_tools(tools):
    if not isinstance(tools, list):
        raise ValueError("'tools' must be an array of objects")
    flat = []
    for tool in tools:
        if not isinstance(tool, dict):
            raise ValueError("'tools' must be an array of objects")
        ttype = tool.get("type", "")
        if ttype == "namespace":
            raw_ns = tool.get("name")
            ns = raw_ns if isinstance(raw_ns, str) and raw_ns else None
            members = tool.get("tools") or []
            if not isinstance(members, list):
                raise ValueError("'tools' must be an array of objects")
            for inner in members:
                if not isinstance(inner, dict):
                    raise ValueError("'tools' must be an array of objects")
                if inner.get("type", "function") != "function":
                    continue
                fn = dict(inner["function"]) if isinstance(inner.get("function"), dict) else {
                    k: v for k, v in inner.items() if k != "type"
                }
                if fn.get("name"):
                    flat.append((fn, ns))
            continue
        if ttype != "function":
            continue
        fn = dict(tool["function"]) if isinstance(tool.get("function"), dict) else {
            k: v for k, v in tool.items() if k != "type"
        }
        if fn.get("name"):
            flat.append((fn, None))

    counts = Counter(fn["name"] for fn, _ in flat)
    to_exposed = {}
    from_exposed = {}
    chat_tools = []
    for fn, ns in flat:
        orig_name = fn["name"]
        exposed = f"{ns}__{orig_name}" if (ns and counts[orig_name] > 1) else orig_name
        to_exposed[(ns, orig_name)] = exposed
        from_exposed[exposed] = (orig_name, ns)
        if ns:
            from_exposed.setdefault(f"{ns}.{orig_name}", (orig_name, ns))
            from_exposed.setdefault(f"{ns}__{orig_name}", (orig_name, ns))
        fn_out = dict(fn)
        fn_out["name"] = exposed
        fn_out.setdefault("strict", True)
        chat_tools.append({"type": "function", "function": fn_out})
    return chat_tools, to_exposed, from_exposed


def extract_tool_map(tools):
    """Return {exposed_name: (orig_name, namespace)} for Responses tools."""
    if not tools:
        return {}
    _, _, from_exposed = _flatten_responses_tools(tools)
    return from_exposed


def extract_builtin_tools(tools):
    """Map built-in Responses tool types (e.g. web_search) to server tool names."""
    hints = set()
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        t = tool.get("type")
        if t in ("web_search", "web_search_preview", "web_search_preview_2025_03_11"):
            hints.add("web_search")
    return hints


def _convert_responses_tools(tools):
    chat_tools, _, _ = _flatten_responses_tools(tools)
    return chat_tools


def _convert_tool_choice(tc, to_exposed):
    if isinstance(tc, str):
        return "required" if tc == "any" else tc
    if isinstance(tc, dict):
        t = tc.get("type")
        if t == "auto":
            return "auto"
        if t in ("any", "required"):
            return "required"
        if t == "none":
            return "none"
        if t == "function":
            if isinstance(tc.get("function"), dict) and tc["function"].get("name"):
                name = tc["function"]["name"]
                return {"type": "function", "function": {"name": to_exposed.get((None, name), name)}}
            if tc.get("name"):
                raw_ns = tc.get("namespace")
                ns = raw_ns if isinstance(raw_ns, str) and raw_ns else None
                name = tc["name"]
                return {"type": "function", "function": {"name": to_exposed.get((ns, name), name)}}
    return tc


def _extract_reasoning_text(item):
    parts = []
    for s in item.get("summary") or []:
        if isinstance(s, dict) and s.get("type") in ("summary_text", "text") and isinstance(s.get("text"), str):
            parts.append(s["text"])
    if not parts:
        raw_content = item.get("content")
        if isinstance(raw_content, list):
            for c in raw_content:
                if isinstance(c, dict) and c.get("type") in ("reasoning_text", "text") and isinstance(c.get("text"), str):
                    parts.append(c["text"])
    return "".join(parts)


def _convert_input_item(item, messages, to_exposed=None, call_id_to_name=None):
    """Append one Responses input item to ``messages`` (merging into the last
    assistant message when the item continues it)."""
    if isinstance(item, str):
        messages.append({"role": "user", "content": item})
        return
    if not isinstance(item, dict):
        raise ValueError("Cannot determine type of 'item'")
    to_exposed = to_exposed or {}
    if call_id_to_name is None:
        call_id_to_name = {}
    merge_prev = bool(messages) and messages[-1].get("role") == "assistant"

    role = item.get("role")
    itype = item.get("type")
    content = item.get("content")

    if itype == "reasoning":
        text = _extract_reasoning_text(item)
        if text:
            if (merge_prev and not messages[-1].get("tool_calls")
                    and not messages[-1].get("content") and not messages[-1].get("reasoning_content")):
                messages[-1]["reasoning_content"] = text
            else:
                messages.append({"role": "assistant", "content": [], "reasoning_content": text})
        return

    if itype == "function_call":
        raw_name = item.get("name")
        if not isinstance(raw_name, str) or not raw_name:
            raise ValueError("Cannot determine type of 'item'")
        raw_ns = item.get("namespace")
        ns = raw_ns if isinstance(raw_ns, str) and raw_ns else None
        exposed_name = to_exposed.get((ns, raw_name), raw_name)
        call_id = item.get("call_id") or item.get("id") or _new_id("call_")
        arguments = item.get("arguments")
        if arguments is None:
            arguments = "{}"
        elif not isinstance(arguments, str):
            arguments = json.dumps(arguments, ensure_ascii=False)
        call_id_to_name[call_id] = exposed_name
        tool_call = {
            "function": {"arguments": arguments, "name": exposed_name},
            "id": call_id,
            "type": "function",
        }
        if merge_prev:
            prev = messages[-1]
            if not isinstance(prev.get("tool_calls"), list):
                prev["tool_calls"] = []
            prev["tool_calls"].append(tool_call)
        else:
            messages.append({"role": "assistant", "tool_calls": [tool_call]})
        return

    if itype == "function_call_output" and "output" in item:
        call_id = item.get("call_id") or item.get("id") or ""
        raw_ns = item.get("namespace")
        ns = raw_ns if isinstance(raw_ns, str) and raw_ns else None
        raw_name = item.get("name") if isinstance(item.get("name"), str) and item.get("name") else None
        if raw_name:
            tool_name = to_exposed.get((ns, raw_name), raw_name)
        else:
            tool_name = call_id_to_name.get(call_id) or "unknown"
        output = item["output"]
        if isinstance(output, str):
            out_content = output
        elif isinstance(output, list):
            chat_outputs = []
            for out in output:
                if not isinstance(out, dict) or "type" not in out:
                    raise ValueError("Output of tool call missing 'type' field")
                otype = out["type"]
                if otype in ("input_text", "text", "output_text"):
                    out = dict(out)
                    out["type"] = "text"
                    chat_outputs.append(out)
                elif otype in ("input_image", "image_url"):
                    if "image_url" not in out:
                        raise ValueError("'image_url' is required")
                    out = dict(out)
                    out["type"] = "image_url"
                    if isinstance(out["image_url"], str):
                        out["image_url"] = {"url": out["image_url"]}
                    chat_outputs.append(out)
                else:
                    raise ValueError("Output of tool call should be 'Input text' or 'Input image'")
            out_content = chat_outputs
        else:
            out_content = json.dumps(output, ensure_ascii=False)
        messages.append({"content": out_content, "role": "tool", "tool_call_id": call_id, "name": tool_name})
        return

    if isinstance(content, str):
        item = dict(item)
        content = [{"text": content, "type": "input_text"}]
        item["content"] = content

    if isinstance(content, list) and role in ("user", "system", "developer"):
        chat_content = []
        for part in content:
            ptype = part.get("type", "") if isinstance(part, dict) else ""
            if ptype in ("input_text", "text"):
                if not isinstance(part, dict) or "text" not in part:
                    raise ValueError("'Input text' requires 'text'")
                chat_content.append({"text": part["text"], "type": "text"})
            elif ptype in ("input_image", "image_url"):
                if not isinstance(part, dict) or "image_url" not in part:
                    raise ValueError("'image_url' is required")
                iu = part["image_url"]
                chat_content.append({"image_url": iu if isinstance(iu, dict) else {"url": iu}, "type": "image_url"})
            elif ptype == "input_file":
                raise ValueError("'input_file' is not supported at this moment")
            else:
                raise ValueError("'type' must be one of 'input_text', 'input_image', or 'input_file'")
        msg = {k: v for k, v in item.items() if k not in ("type", "status")}
        msg["content"] = chat_content
        messages.append(msg)
    elif role == "assistant" and itype in ("message", None):
        chat_content = []
        if isinstance(content, list):
            for part in content:
                ptype = part.get("type", "") if isinstance(part, dict) else ""
                if ptype in ("output_text", "input_text", "text"):
                    if not isinstance(part, dict) or "text" not in part:
                        raise ValueError("'Output text' requires 'text'")
                    chat_content.append({"text": part["text"], "type": "text"})
                elif ptype == "refusal":
                    if not isinstance(part, dict) or "refusal" not in part:
                        raise ValueError("'Refusal' requires 'refusal'")
                    chat_content.append({"refusal": part["refusal"], "type": "refusal"})
                else:
                    raise ValueError("'type' must be one of 'output_text' or 'refusal'")
        if merge_prev and not messages[-1].get("tool_calls"):
            prev = messages[-1]
            if not isinstance(prev.get("content"), list):
                prev["content"] = []
            prev["content"].extend(chat_content)
        else:
            msg = {k: v for k, v in item.items() if k not in ("type", "status")}
            msg["content"] = chat_content
            messages.append(msg)
    elif role == "tool":
        call_id = item.get("tool_call_id") or item.get("call_id") or ""
        raw_name = item.get("name") if isinstance(item.get("name"), str) and item.get("name") else None
        tool_name = to_exposed.get((None, raw_name), raw_name) if raw_name else (call_id_to_name.get(call_id) or "unknown")
        chat_content = []
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") in ("input_text", "text", "output_text") and "text" in part:
                    chat_content.append({"text": part["text"], "type": "text"})
        messages.append({
            "role": "tool",
            "tool_call_id": call_id,
            "name": tool_name,
            "content": chat_content if len(chat_content) != 1 else chat_content[0]["text"],
        })
    else:
        raise ValueError("Cannot determine type of 'item'")


def responses_to_chat(body):
    """Convert a Responses API request body into a chat-completions body."""
    if "input" not in body:
        raise ValueError("'input' is required")
    if body.get("previous_response_id"):
        raise ValueError("previous_response_id is not supported")

    input_value = body["input"]
    chat_body = dict(body)
    chat_body.pop("input", None)
    messages = []

    to_exposed = {}
    if "tools" in body:
        chat_tools, to_exposed, _ = _flatten_responses_tools(body["tools"])
        chat_body.pop("tools", None)
        if chat_tools:
            chat_body["tools"] = chat_tools

    if "tool_choice" in body:
        chat_body["tool_choice"] = _convert_tool_choice(body["tool_choice"], to_exposed)

    if "instructions" in body:
        instructions = body["instructions"]
        if isinstance(instructions, str) and instructions:
            messages.append({"role": "system", "content": instructions})
        chat_body.pop("instructions", None)

    call_id_to_name = {}
    if isinstance(input_value, str):
        messages.append({"role": "user", "content": input_value})
    elif isinstance(input_value, list):
        for item in input_value:
            _convert_input_item(item, messages, to_exposed=to_exposed, call_id_to_name=call_id_to_name)
    else:
        raise ValueError("'input' must be a string or array of objects")

    chat_body["messages"] = messages

    if "max_output_tokens" in body:
        chat_body.pop("max_output_tokens", None)
        chat_body["max_tokens"] = body["max_output_tokens"]

    if "reasoning" in body:
        reasoning = body["reasoning"]
        if isinstance(reasoning, dict) and isinstance(reasoning.get("effort"), str):
            chat_body["reasoning_effort"] = reasoning["effort"]
        chat_body.pop("reasoning", None)

    if "text" in body:
        text = body["text"]
        if not isinstance(text, dict):
            raise ValueError("'text' must be an object")
        chat_body.pop("text", None)
        fmt = text.get("format")
        if fmt is not None:
            if not isinstance(fmt, dict):
                raise ValueError("'text.format' must be an object")
            ftype = fmt.get("type", "")
            if ftype == "json_schema":
                schema = dict(fmt)
                schema.pop("type", None)
                chat_body["response_format"] = {"type": "json_schema", "json_schema": schema}
            elif ftype in ("json_object", "text"):
                chat_body["response_format"] = fmt
            elif ftype:
                raise ValueError("'text.format.type' must be one of 'text', 'json_object', or 'json_schema'")

    # llama.cpp/shifter extra params (e.g. seed, min_p) ride under extra_params.
    if "extra_params" in body:
        chat_body.pop("extra_params", None)
        extra = body["extra_params"]
        if isinstance(extra, dict):
            chat_body.update(extra)

    return chat_body


def _resolve_output_tool(name, tool_name_map):
    if tool_name_map and name in tool_name_map:
        return tool_name_map[name]
    return name, None


def build_responses_response(resp_id, model, created_at, reasoning, content, calls, finish, usage,
                             tool_name_map=None, segments=None):
    """Assemble the non-streaming Responses object."""
    calls = calls or []
    incomplete, incomplete_details = _termination(finish)
    status = "incomplete" if incomplete else "completed"
    completed_at = None if incomplete else int(time.time())

    message_incomplete = incomplete and not calls
    reasoning_incomplete = message_incomplete and not content

    output = []
    if segments:
        last_idx = len(segments) - 1
        for i, (kind, val) in enumerate(segments):
            seg_incomplete = incomplete and i == last_idx
            if kind == "reasoning" and val:
                output.append({
                    "id": _new_id("rs_"),
                    "summary": [],
                    "type": "reasoning",
                    "content": [{"text": val, "type": "reasoning_text"}],
                    "encrypted_content": "",
                    "status": "incomplete" if seg_incomplete else "completed",
                })
            elif kind == "content" and val:
                output.append({
                    "content": [{"type": "output_text", "annotations": [], "logprobs": [], "text": val}],
                    "id": _new_id("msg_"),
                    "role": "assistant",
                    "status": "incomplete" if seg_incomplete else "completed",
                    "type": "message",
                })
            elif kind == "call":
                raw = _split_call_id(val["id"])
                orig_name, namespace = _resolve_output_tool(val["function"]["name"], tool_name_map)
                fc_item = {
                    "id": "fc_" + raw,
                    "type": "function_call",
                    "status": "incomplete" if seg_incomplete else "completed",
                    "arguments": val["function"]["arguments"],
                    "call_id": "call_" + raw,
                    "name": orig_name,
                }
                if namespace:
                    fc_item["namespace"] = namespace
                output.append(fc_item)
    else:
        if reasoning:
            output.append({
                "id": _new_id("rs_"),
                "summary": [],
                "type": "reasoning",
                "content": [{"text": reasoning, "type": "reasoning_text"}],
                "encrypted_content": "",
                "status": "incomplete" if reasoning_incomplete else "completed",
            })
        if content:
            output.append({
                "content": [{"type": "output_text", "annotations": [], "logprobs": [], "text": content}],
                "id": _new_id("msg_"),
                "role": "assistant",
                "status": "incomplete" if message_incomplete else "completed",
                "type": "message",
            })
        for i, call in enumerate(calls):
            call_incomplete = incomplete and i + 1 == len(calls)
            raw = _split_call_id(call["id"])
            orig_name, namespace = _resolve_output_tool(call["function"]["name"], tool_name_map)
            fc_item = {
                "id": "fc_" + raw,
                "type": "function_call",
                "status": "incomplete" if call_incomplete else "completed",
                "arguments": call["function"]["arguments"],
                "call_id": "call_" + raw,
                "name": orig_name,
            }
            if namespace:
                fc_item["namespace"] = namespace
            output.append(fc_item)

    return {
        "completed_at": completed_at,
        "created_at": created_at,
        "id": resp_id,
        "model": model,
        "object": "response",
        "output": output,
        "status": status,
        "incomplete_details": incomplete_details,
        "usage": _responses_usage(usage),
    }


class ResponsesStream:
    """Emits the OpenAI Responses API SSE event sequence for one streaming reply.

    Each method returns a list of event dicts (with a ``type`` field); the HTTP
    layer writes them as ``event: <type>`` + ``data: <json>`` SSE frames.
    """

    def __init__(self, resp_id, model, created_at, tool_name_map=None):
        self.resp_id = resp_id
        self.model = model
        self.created_at = created_at
        self.tool_name_map = tool_name_map or {}
        self.reasoning_id = _new_id("rs_")
        self.message_id = _new_id("msg_")
        self._reasoning_started = False
        self._content_started = False
        self._next_index = 0
        self._reasoning_idx = None
        self._content_idx = None
        self._cur_reasoning = ""
        self._cur_content = ""
        self._emitted_output = []
        self._emitted_calls = 0

    def start_events(self):
        minimal = {"id": self.resp_id, "object": "response", "status": "in_progress"}
        return [
            {"type": "response.created", "response": dict(minimal)},
            {"type": "response.in_progress", "response": dict(minimal)},
        ]

    def reasoning_delta(self, piece):
        events = []
        if not self._reasoning_started:
            self._reasoning_idx = self._next_index
            self._next_index += 1
            events.append({"type": "response.output_item.added", "output_index": self._reasoning_idx, "item": {
                "id": self.reasoning_id, "summary": [], "type": "reasoning",
                "content": [], "encrypted_content": "", "status": "in_progress"}})
            self._reasoning_started = True
        self._cur_reasoning += piece
        events.append({"type": "response.reasoning_text.delta", "output_index": self._reasoning_idx,
                       "content_index": 0, "delta": piece, "item_id": self.reasoning_id})
        return events

    def content_delta(self, piece):
        events = []
        if not self._content_started:
            self._content_idx = self._next_index
            self._next_index += 1
            events.append({"type": "response.output_item.added", "output_index": self._content_idx, "item": {
                "content": [], "id": self.message_id, "role": "assistant",
                "status": "in_progress", "type": "message"}})
            events.append({"type": "response.content_part.added", "item_id": self.message_id,
                           "output_index": self._content_idx, "content_index": 0,
                           "part": {"type": "output_text", "text": ""}})
            self._content_started = True
        self._cur_content += piece
        events.append({"type": "response.output_text.delta", "item_id": self.message_id,
                       "output_index": self._content_idx,
                       "content_index": 0, "delta": piece})
        return events

    def _flush_open_items(self, events, reasoning_incomplete=False, message_incomplete=False):
        if self._reasoning_started:
            item = {
                "id": self.reasoning_id, "summary": [], "type": "reasoning",
                "content": [{"text": self._cur_reasoning, "type": "reasoning_text"}],
                "encrypted_content": "",
                "status": "incomplete" if reasoning_incomplete else "completed",
            }
            events.append({"type": "response.output_item.done", "output_index": self._reasoning_idx, "item": item})
            self._emitted_output.append(item)
            self._reasoning_started = False
            self._reasoning_idx = None
            self._cur_reasoning = ""
            self.reasoning_id = _new_id("rs_")
        if self._content_started:
            idx = self._content_idx
            events.append({"type": "response.output_text.done", "item_id": self.message_id,
                           "output_index": idx, "content_index": 0, "text": self._cur_content})
            content_part = {"type": "output_text", "annotations": [], "logprobs": [], "text": self._cur_content}
            events.append({"type": "response.content_part.done", "item_id": self.message_id,
                           "output_index": idx, "content_index": 0, "part": content_part})
            item = {
                "type": "message",
                "status": "incomplete" if message_incomplete else "completed",
                "id": self.message_id,
                "content": [content_part],
                "role": "assistant",
            }
            events.append({"type": "response.output_item.done", "output_index": idx, "item": item})
            self._emitted_output.append(item)
            self._content_started = False
            self._content_idx = None
            self._cur_content = ""
            self.message_id = _new_id("msg_")

    def call_done(self, call, call_incomplete=False):
        events = []
        self._flush_open_items(events)
        raw = _split_call_id(call["id"])
        item_id = "fc_" + raw
        idx = self._next_index
        self._next_index += 1
        orig_name, namespace = _resolve_output_tool(call["function"]["name"], self.tool_name_map)
        added_item = {
            "id": item_id, "arguments": "", "call_id": "call_" + raw,
            "name": orig_name, "type": "function_call", "status": "in_progress",
        }
        if namespace:
            added_item["namespace"] = namespace
        events.append({"type": "response.output_item.added", "output_index": idx, "item": added_item})
        args_str = call["function"]["arguments"]
        if args_str:
            events.append({"type": "response.function_call_arguments.delta", "item_id": item_id,
                           "output_index": idx, "delta": args_str})
        if not call_incomplete:
            events.append({"type": "response.function_call_arguments.done", "item_id": item_id,
                           "output_index": idx, "arguments": args_str})
        item = {
            "id": item_id,
            "type": "function_call",
            "status": "incomplete" if call_incomplete else "completed",
            "arguments": args_str,
            "call_id": "call_" + raw,
            "name": orig_name,
        }
        if namespace:
            item["namespace"] = namespace
        events.append({"type": "response.output_item.done", "output_index": idx, "item": item})
        self._emitted_output.append(item)
        self._emitted_calls += 1
        return events

    def final_events(self, reasoning, content, calls, finish, usage):
        calls = calls or []
        incomplete, incomplete_details = _termination(finish)
        status = "incomplete" if incomplete else "completed"
        completed_at = None if incomplete else int(time.time())

        if self._emitted_calls > 0:
            events = []
            rem_calls = calls[self._emitted_calls:]
            msg_inc = incomplete and not rem_calls
            rsn_inc = msg_inc and not self._content_started
            self._flush_open_items(events, reasoning_incomplete=rsn_inc, message_incomplete=msg_inc)
            for i, call in enumerate(rem_calls):
                events.extend(self.call_done(call, call_incomplete=(incomplete and i + 1 == len(rem_calls))))
            terminal = "response.incomplete" if incomplete else "response.completed"
            events.append({"type": terminal, "response": {
                "id": self.resp_id,
                "object": "response",
                "created_at": self.created_at,
                "completed_at": completed_at,
                "status": status,
                "incomplete_details": incomplete_details,
                "model": self.model,
                "output": list(self._emitted_output),
                "usage": _responses_usage(usage),
            }})
            return events

        message_incomplete = incomplete and not calls
        reasoning_incomplete = message_incomplete and not content

        events = []
        output = []
        output_index = 0

        if reasoning:
            if not self._reasoning_started:
                events.append({"type": "response.output_item.added", "output_index": output_index, "item": {
                    "id": self.reasoning_id, "summary": [], "type": "reasoning",
                    "content": [], "encrypted_content": "", "status": "in_progress"}})
            item = {
                "id": self.reasoning_id, "summary": [], "type": "reasoning",
                "content": [{"text": reasoning, "type": "reasoning_text"}],
                "encrypted_content": "",
                "status": "incomplete" if reasoning_incomplete else "completed",
            }
            events.append({"type": "response.output_item.done", "output_index": output_index, "item": item})
            output.append(item)
            output_index += 1

        if content:
            idx = output_index
            if not self._content_started:
                events.append({"type": "response.output_item.added", "output_index": idx, "item": {
                    "content": [], "id": self.message_id, "role": "assistant",
                    "status": "in_progress", "type": "message"}})
                events.append({"type": "response.content_part.added", "item_id": self.message_id,
                               "output_index": idx, "content_index": 0,
                               "part": {"type": "output_text", "text": ""}})
            events.append({"type": "response.output_text.done", "item_id": self.message_id,
                           "output_index": idx, "content_index": 0, "text": content})
            content_part = {"type": "output_text", "annotations": [], "logprobs": [], "text": content}
            events.append({"type": "response.content_part.done", "item_id": self.message_id,
                           "output_index": idx, "content_index": 0, "part": content_part})
            item = {
                "type": "message",
                "status": "incomplete" if message_incomplete else "completed",
                "id": self.message_id,
                "content": [content_part],
                "role": "assistant",
            }
            events.append({"type": "response.output_item.done", "output_index": idx, "item": item})
            output.append(item)
            output_index += 1

        for i, call in enumerate(calls):
            call_incomplete = incomplete and i + 1 == len(calls)
            raw = _split_call_id(call["id"])
            item_id = "fc_" + raw
            idx = output_index
            orig_name, namespace = _resolve_output_tool(call["function"]["name"], self.tool_name_map)
            added_item = {
                "id": item_id, "arguments": "", "call_id": "call_" + raw,
                "name": orig_name, "type": "function_call", "status": "in_progress",
            }
            if namespace:
                added_item["namespace"] = namespace
            events.append({"type": "response.output_item.added", "output_index": idx, "item": added_item})
            args_str = call["function"]["arguments"]
            if args_str:
                events.append({"type": "response.function_call_arguments.delta", "item_id": item_id,
                               "output_index": idx, "delta": args_str})
            if not call_incomplete:
                events.append({"type": "response.function_call_arguments.done", "item_id": item_id,
                               "output_index": idx, "arguments": args_str})
            item = {
                "id": item_id,
                "type": "function_call",
                "status": "incomplete" if call_incomplete else "completed",
                "arguments": args_str,
                "call_id": "call_" + raw,
                "name": orig_name,
            }
            if namespace:
                item["namespace"] = namespace
            events.append({"type": "response.output_item.done", "output_index": idx, "item": item})
            output.append(item)
            output_index += 1

        terminal = "response.incomplete" if incomplete else "response.completed"
        events.append({"type": terminal, "response": {
            "id": self.resp_id,
            "object": "response",
            "created_at": self.created_at,
            "completed_at": completed_at,
            "status": status,
            "incomplete_details": incomplete_details,
            "model": self.model,
            "output": output,
            "usage": _responses_usage(usage),
        }})
        return events
"""Tool-call and Inkling control-token output parsing."""

import json
import re
import uuid


TOOL_RE = re.compile(r"<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*</tool_call>", re.S)
PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)


def _is_string_schema(sch):
    """True when a JSON schema accepts a string: type "string" (alone or in a type list), an
    anyOf/oneOf branch that does, or an untyped enum of strings."""
    if not isinstance(sch, dict):
        return False
    t = sch.get("type")
    if t == "string" or (isinstance(t, list) and "string" in t):
        return True
    if any(_is_string_schema(b) for k in ("anyOf", "oneOf") for b in sch.get(k) or []):
        return True
    return t is None and bool(sch.get("enum")) and all(isinstance(e, str) for e in sch["enum"])


def _string_params(tools):
    """{tool name: names of its parameters whose schema accepts a string}."""
    out = {}
    for t in tools or []:
        fn = t.get("function", t) if isinstance(t, dict) else {}
        if not isinstance(fn, dict):
            continue
        props = (fn.get("parameters") or {}).get("properties") or {}
        out[fn.get("name")] = {k for k, sch in props.items() if _is_string_schema(sch)}
    return out


def parse_tool_calls(text, tools=None):
    # Parameter values are raw text in the Qwen XML format. Decode them as JSON (numbers, booleans,
    # arrays, objects) except where the tool's schema says the parameter is a string: there "42",
    # "true" or the body of a .json file must stay text (issue #14).
    strings = _string_params(tools)
    calls = []
    for m in TOOL_RE.finditer(text):
        args = {}
        keep = strings.get(m.group(1).strip(), set())
        for p in PARAM_RE.finditer(m.group(2)):
            v = p.group(2)
            if p.group(1) in keep:
                args[p.group(1)] = v
                continue
            try:
                args[p.group(1)] = json.loads(v)
            except ValueError:
                args[p.group(1)] = v
        calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                      "function": {"name": m.group(1).strip(), "arguments": json.dumps(args, ensure_ascii=False)}})
    content = TOOL_RE.sub("", text).strip() if calls else text
    return content, calls


INKLING_TAGS = (
    "<|message_model|>",
    "<|content_thinking|>",
    "<|content_text|>",
    "<|content_invoke_tool_json|>",
    "<|end_message|>",
    "<|content_model_end_sampling|>",
)


def _safe_tag_cut(s, tags=INKLING_TAGS):
    idx = s.rfind("<")
    if idx < 0:
        return len(s)
    tail = s[idx:]
    for tag in tags:
        if tag.startswith(tail):
            return idx
    return len(s)


class InklingParser:
    """Incremental parser for Inkling-2-Mini typed control-token segments."""

    def __init__(self, initial_mode="idle"):
        self.buf = ""
        self.mode = initial_mode
        self.header = ""
        self.reasoning = ""
        self.content = ""
        self.calls = []

    def _find_next(self, tags):
        best_i, best_t = -1, None
        for tag in tags:
            i = self.buf.find(tag)
            if i >= 0 and (best_i < 0 or i < best_i):
                best_i, best_t = i, tag
        return best_i, best_t

    def _record_tool(self, raw):
        raw = raw.strip()
        fn_name = self.header
        fn_args = {}
        try:
            obj = json.loads(raw) if raw else {}
            if isinstance(obj, dict):
                fn_name = str(obj.get("name") or fn_name)
                args = obj.get("args", obj.get("arguments", {}))
                fn_args = args if isinstance(args, dict) else {"value": args}
        except ValueError:
            fn_args = {"raw": raw}
        if fn_name:
            self.calls.append({
                "id": "call_" + uuid.uuid4().hex[:24],
                "type": "function",
                "function": {"name": fn_name, "arguments": json.dumps(fn_args, ensure_ascii=False)},
            })

    def feed(self, chunk):
        self.buf += chunk
        out = []
        while self.buf:
            if self.mode == "idle":
                i, tag = self._find_next(INKLING_TAGS)
                if i < 0:
                    cut = _safe_tag_cut(self.buf)
                    self.buf = self.buf[cut:]
                    break
                self.buf = self.buf[i + len(tag):]
                if tag == "<|message_model|>":
                    self.mode, self.header = "header", ""
                elif tag == "<|content_thinking|>":
                    self.mode = "thinking"
                elif tag == "<|content_text|>":
                    self.mode = "text"
                elif tag == "<|content_invoke_tool_json|>":
                    self.mode = "tool"
            elif self.mode == "header":
                i, tag = self._find_next(("<|content_thinking|>", "<|content_text|>",
                                          "<|content_invoke_tool_json|>", "<|end_message|>",
                                          "<|content_model_end_sampling|>"))
                if i < 0:
                    break
                hdr = self.buf[:i]
                self.buf = self.buf[i + len(tag):]
                if tag == "<|content_thinking|>":
                    self.mode = "thinking"
                elif tag == "<|content_text|>":
                    self.mode = "text"
                elif tag == "<|content_invoke_tool_json|>":
                    self.header = hdr.strip()
                    self.mode = "tool"
                else:
                    self.mode = "idle"
            elif self.mode in ("thinking", "text"):
                i, tag = self._find_next(("<|end_message|>", "<|message_model|>",
                                          "<|content_model_end_sampling|>"))
                kind = "reasoning" if self.mode == "thinking" else "content"
                if i >= 0:
                    piece = self.buf[:i]
                    self.buf = self.buf[i + len(tag):]
                    if piece:
                        out.append((kind, piece))
                        if kind == "reasoning":
                            self.reasoning += piece
                        else:
                            self.content += piece
                    self.mode = "header" if tag == "<|message_model|>" else "idle"
                    self.header = ""
                else:
                    cut = _safe_tag_cut(self.buf)
                    if cut <= 0:
                        break
                    piece = self.buf[:cut]
                    self.buf = self.buf[cut:]
                    out.append((kind, piece))
                    if kind == "reasoning":
                        self.reasoning += piece
                    else:
                        self.content += piece
                    break
            elif self.mode == "tool":
                i, tag = self._find_next(("<|end_message|>", "<|content_model_end_sampling|>"))
                if i < 0:
                    break
                raw = self.buf[:i]
                self.buf = self.buf[i + len(tag):]
                self._record_tool(raw)
                self.mode = "idle"
                self.header = ""
        return out

    def finalize(self):
        out = []
        if self.buf:
            if self.mode == "thinking":
                out.append(("reasoning", self.buf))
                self.reasoning += self.buf
            elif self.mode == "text":
                out.append(("content", self.buf))
                self.content += self.buf
            elif self.mode == "tool":
                self._record_tool(self.buf)
            self.buf = ""
        return out


MUSE_TAGS = ("<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|end_of_text|>")
ATEM_INVOKE_RE = re.compile(r'<atem:invoke\s+name="([^"]+)">(.*?)</atem:invoke>', re.S)
ATEM_PARAM_RE = re.compile(r'<atem:parameter\s+name="([^"]+)">(.*?)</atem:parameter>', re.S)


class MuseParser:
    """Incremental parser for Muse-Glimmer-1.5 recipient-routed segments & ATEM tool calls."""

    def __init__(self, initial_mode="header", tools=None):
        self.buf = ""
        self.mode = initial_mode  # header | thinking | content | tool | idle
        self.recipient = ""
        self.reasoning = ""
        self.content = ""
        self.calls = []
        self.segments = []
        self._seg_buf = ""
        self._strings = _string_params(tools)

    def _find_next(self, tags):
        best_i, best_t = -1, None
        for tag in tags:
            i = self.buf.find(tag)
            if i >= 0 and (best_i < 0 or i < best_i):
                best_i, best_t = i, tag
        return best_i, best_t

    def _record_atem(self, raw):
        for m in ATEM_INVOKE_RE.finditer(raw):
            name = m.group(1).strip()
            keep = self._strings.get(name, set())
            args = {}
            for p in ATEM_PARAM_RE.finditer(m.group(2)):
                k, v = p.group(1), p.group(2)
                if k in keep:
                    args[k] = v
                else:
                    try:
                        args[k] = json.loads(v)
                    except ValueError:
                        args[k] = v
            call = {
                "id": "call_" + uuid.uuid4().hex[:24],
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
            }
            self.calls.append(call)
            self.segments.append(("call", call))

    def feed(self, chunk):
        self.buf += chunk
        out = []
        while self.buf:
            if self.mode == "idle":
                i, tag = self._find_next(("<|start|>", "<|eot|>", "<|end_of_text|>"))
                if i < 0:
                    cut = _safe_tag_cut(self.buf, MUSE_TAGS)
                    self.buf = self.buf[cut:]
                    break
                self.buf = self.buf[i + len(tag):]
                if tag == "<|start|>":
                    self.mode, self.recipient = "header", ""
            elif self.mode == "header":
                i, tag = self._find_next(("<|message|>", "<|eom|>", "<|eot|>", "<|end_of_text|>"))
                if i < 0:
                    break
                hdr = self.buf[:i].strip()
                self.buf = self.buf[i + len(tag):]
                if tag != "<|message|>":
                    self.mode = "idle"
                    continue
                rec = "user"
                m = re.search(r"to=([^\s]+)", hdr)
                if m:
                    rec = m.group(1).strip()
                self.recipient = rec
                if rec == "self":
                    self.mode = "thinking"
                    self._seg_buf = ""
                elif rec in ("user", "commentary"):
                    self.mode = "content"
                    self._seg_buf = ""
                else:
                    self.mode = "tool"
            elif self.mode in ("thinking", "content"):
                i, tag = self._find_next(("<|eom|>", "<|eot|>", "<|end_of_text|>", "<|start|>"))
                kind = "reasoning" if self.mode == "thinking" else "content"
                if i >= 0:
                    piece = self.buf[:i]
                    self.buf = self.buf[i + len(tag):]
                    if piece:
                        out.append((kind, piece))
                        self._seg_buf += piece
                        if kind == "reasoning":
                            self.reasoning += piece
                        else:
                            self.content += piece
                    if self._seg_buf:
                        self.segments.append((kind, self._seg_buf))
                        self._seg_buf = ""
                    self.mode = "header" if tag == "<|start|>" else "idle"
                else:
                    cut = _safe_tag_cut(self.buf, MUSE_TAGS)
                    if cut <= 0:
                        break
                    piece = self.buf[:cut]
                    self.buf = self.buf[cut:]
                    out.append((kind, piece))
                    self._seg_buf += piece
                    if kind == "reasoning":
                        self.reasoning += piece
                    else:
                        self.content += piece
                    break
            elif self.mode == "tool":
                i, tag = self._find_next(("<|eom|>", "<|eot|>", "<|end_of_text|>", "<|start|>"))
                if i < 0:
                    break
                raw = self.buf[:i]
                self.buf = self.buf[i + len(tag):]
                self._record_atem(raw)
                self.mode = "header" if tag == "<|start|>" else "idle"
        return out

    def finalize(self):
        out = []
        if self.buf:
            if self.mode == "thinking":
                out.append(("reasoning", self.buf))
                self.reasoning += self.buf
                self._seg_buf += self.buf
            elif self.mode == "content":
                out.append(("content", self.buf))
                self.content += self.buf
                self._seg_buf += self.buf
            elif self.mode == "tool":
                self._record_atem(self.buf)
            self.buf = ""
        if self._seg_buf and self.mode in ("thinking", "content"):
            kind = "reasoning" if self.mode == "thinking" else "content"
            self.segments.append((kind, self._seg_buf))
            self._seg_buf = ""
        return out

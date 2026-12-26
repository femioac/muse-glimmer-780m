from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from dataclasses import dataclass
import importlib.util
import json
import os
import sys
import time
from typing import Any, Callable


DEFAULT_MAX_TOOL_ROUNDS = 6
DEFAULT_TOOL_TIMEOUT = 30.0
DEFAULT_MAX_OUTPUT_CHARS = 16000


@dataclass
class ToolContext:
    env: Any
    timeout: float = DEFAULT_TOOL_TIMEOUT
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict
    handler: Callable[[dict, ToolContext], Any]
    timeout: float = DEFAULT_TOOL_TIMEOUT
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS
    source: str = ""

    def openai_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def _client_tool_names(tools) -> set[str]:
    names = set()
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        fn = t.get("function", t)
        if isinstance(fn, dict) and isinstance(fn.get("name"), str) and fn["name"]:
            names.add(fn["name"])
    return names


def _truncate(text: str, limit: int) -> str:
    if limit > 0 and len(text) > limit:
        return text[:limit] + "\n...[truncated]"
    return text


class ToolRegistry:
    def __init__(
        self,
        mode: str = "merge",
        max_rounds: int = DEFAULT_MAX_TOOL_ROUNDS,
        default_timeout: float = DEFAULT_TOOL_TIMEOUT,
        default_max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
        env=None,
    ):
        if mode not in ("merge", "when_empty"):
            raise ValueError(f"unsupported server-tools mode: {mode}")
        self.mode = mode
        self.max_rounds = max(1, int(max_rounds))
        self.default_timeout = float(default_timeout)
        self.default_max_output_chars = int(default_max_output_chars)
        self.env = os.environ if env is None else env
        self.tools: dict[str, ToolSpec] = {}

    def register_spec(self, item: Any, source: str = "") -> None:
        if isinstance(item, ToolSpec):
            spec = item
            if not spec.source:
                spec.source = source
        elif isinstance(item, dict):
            name = item.get("name")
            handler = item.get("handler")
            if not isinstance(name, str) or not name or not callable(handler):
                raise ValueError(f"invalid tool spec in {source or '<memory>'}: missing name or callable handler")
            spec = ToolSpec(
                name=name,
                description=str(item.get("description") or ""),
                parameters=item.get("parameters") if isinstance(item.get("parameters"), dict) else {"type": "object", "properties": {}},
                handler=handler,
                timeout=float(item.get("timeout", self.default_timeout)),
                max_output_chars=int(item.get("max_output_chars", self.default_max_output_chars)),
                source=source,
            )
        else:
            raise ValueError(f"unsupported tool spec type in {source or '<memory>'}")
        self.tools[spec.name] = spec

    def load_file(self, path: str, allow_names: set[str] | None = None) -> list[str]:
        mod_name = f"_shifter_tool_plugin_{os.path.splitext(os.path.basename(path))[0]}_{abs(hash(path))}"
        spec = importlib.util.spec_from_file_location(mod_name, path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load plugin {path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        ctx = ToolContext(env=self.env, timeout=self.default_timeout, max_output_chars=self.default_max_output_chars)
        items = mod.register(ctx) if callable(getattr(mod, "register", None)) else getattr(mod, "TOOLS", [])
        loaded = []
        for item in items or []:
            name = item.name if isinstance(item, ToolSpec) else (item.get("name") if isinstance(item, dict) else None)
            if allow_names is not None and name not in allow_names:
                continue
            self.register_spec(item, source=path)
            loaded.append(name)
        return loaded

    def load_dirs(self, dirs: list[str], allow_names: set[str] | None = None) -> list[str]:
        loaded = []
        for d in dirs:
            if not d:
                continue
            if not os.path.isdir(d):
                sys.stderr.write(f"server_tools: directory not found: {d}\n")
                continue
            for fn in sorted(os.listdir(d)):
                if not fn.endswith(".py") or fn.startswith("_"):
                    continue
                path = os.path.join(d, fn)
                if not os.path.isfile(path):
                    continue
                try:
                    names = self.load_file(path, allow_names=allow_names)
                    loaded.extend(names)
                except Exception as e:
                    sys.stderr.write(f"server_tools: failed loading {path}: {e}\n")
        if loaded:
            sys.stderr.write(f"server_tools: loaded {', '.join(loaded)} (mode={self.mode}, max_rounds={self.max_rounds})\n")
        return loaded

    def merge_tools(
        self,
        client_tools: list | None,
        tool_choice: Any = None,
        extra_server_names: set[str] | None = None,
    ) -> tuple[list | None, set[str]]:
        if not self.tools or tool_choice == "none":
            return client_tools, set()
        hints = set(extra_server_names or ())
        if self.mode == "when_empty" and client_tools and not hints:
            return client_tools, set()
        client_names = _client_tool_names(client_tools)
        merged = list(client_tools or [])
        active = set()
        for name, spec in self.tools.items():
            if self.mode == "when_empty" and client_tools and name not in hints:
                continue
            if name in client_names:
                continue
            merged.append(spec.openai_schema())
            active.add(name)
        return (merged or None), active

    def _run_one(self, call: dict) -> dict:
        call_id = call.get("id") or ""
        fn = call.get("function") or {}
        name = fn.get("name") or ""
        raw_args = fn.get("arguments", "{}")
        spec = self.tools.get(name)
        t0 = time.monotonic()
        if spec is None:
            return {"call_id": call_id, "name": name, "content": f"Error: unknown server tool '{name}'", "elapsed_s": 0.0, "ok": False}
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
        except Exception as e:
            return {"call_id": call_id, "name": name, "content": f"Error: invalid arguments for '{name}': {e}", "elapsed_s": time.monotonic() - t0, "ok": False}
        ctx = ToolContext(env=self.env, timeout=spec.timeout, max_output_chars=spec.max_output_chars)
        try:
            res = spec.handler(args, ctx)
            text = res if isinstance(res, str) else json.dumps(res, ensure_ascii=False)
            out = _truncate(text, spec.max_output_chars)
            elapsed = time.monotonic() - t0
            sys.stderr.write(f"server_tool: {name} ok ({len(out)} chars, {elapsed:.2f}s)\n")
            return {
                "call_id": call_id,
                "name": name,
                "content": out,
                "elapsed_s": elapsed,
                "ok": True,
            }
        except Exception as e:
            elapsed = time.monotonic() - t0
            sys.stderr.write(f"server_tool: {name} error: {e} ({elapsed:.2f}s)\n")
            return {
                "call_id": call_id,
                "name": name,
                "content": f"Error executing '{name}': {e}",
                "elapsed_s": elapsed,
                "ok": False,
            }

    def execute_calls(self, calls: list[dict]) -> list[dict]:
        if not calls:
            return []
        if len(calls) == 1:
            call = calls[0]
            spec = self.tools.get((call.get("function") or {}).get("name") or "")
            timeout = spec.timeout if spec else self.default_timeout
            pool = ThreadPoolExecutor(max_workers=1)
            t0 = time.monotonic()
            fut = pool.submit(self._run_one, call)
            try:
                res = fut.result(timeout=timeout)
            except FuturesTimeout:
                name = (call.get("function") or {}).get("name") or ""
                res = {
                    "call_id": call.get("id") or "",
                    "name": name,
                    "content": f"Error: tool '{name}' timed out after {timeout:.1f}s",
                    "elapsed_s": time.monotonic() - t0,
                    "ok": False,
                }
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
            return [res]

        pool = ThreadPoolExecutor(max_workers=min(8, len(calls)))
        futs = []
        t0 = time.monotonic()
        for call in calls:
            spec = self.tools.get((call.get("function") or {}).get("name") or "")
            timeout = spec.timeout if spec else self.default_timeout
            futs.append((call, timeout, pool.submit(self._run_one, call)))
        results = []
        try:
            for call, timeout, fut in futs:
                rem = max(0.05, timeout - (time.monotonic() - t0))
                try:
                    results.append(fut.result(timeout=rem))
                except FuturesTimeout:
                    name = (call.get("function") or {}).get("name") or ""
                    results.append({
                        "call_id": call.get("id") or "",
                        "name": name,
                        "content": f"Error: tool '{name}' timed out after {timeout:.1f}s",
                        "elapsed_s": time.monotonic() - t0,
                        "ok": False,
                    })
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        return results

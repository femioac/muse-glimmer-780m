#!/usr/bin/env python3
import io
import json
import os
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import compaction  # noqa: E402
from shifter_serve.http_api import Handler  # noqa: E402
from shifter_serve.server_tools import ToolContext, ToolRegistry  # noqa: E402


def _http_post(body, model, path="/v1/chat/completions"):
    data = json.dumps(body).encode()
    h = Handler.__new__(Handler)
    h.path = path
    h.requestline = f"POST {path} HTTP/1.1"
    h.request_version = "HTTP/1.1"
    h.command = "POST"
    h.client_address = ("127.0.0.1", 51000)
    h.log_message = lambda *a: None
    h.headers = {"Content-Length": str(len(data))}
    h.rfile = io.BytesIO(data)
    h.wfile = io.BytesIO()
    h.model = model
    h.do_POST()
    return h.wfile.getvalue()


def _parse_json_response(raw: bytes):
    head, body = raw.split(b"\r\n\r\n", 1)
    status = int(head.split(b" ", 2)[1])
    return status, json.loads(body.decode())


def _make_scripted_model(outputs, registry):
    seen_bodies = []
    idx = [0]

    def prepare_chat(body, ephemeral=False, tkw=None):
        seen_bodies.append(json.loads(json.dumps(body)))
        return "prompt", [1, 2], [], ({}, {}, None, 0)

    def run(*args, **kwargs):
        out = outputs[idx[0]]
        idx[0] += 1
        stats_out = kwargs.get("stats_out")
        if stats_out is not None:
            stats_out.update({
                "prompt_tokens": 10, "original_prompt_tokens": 10, "effective_prompt_tokens": 10,
                "prefilled": 5, "prefill_s": 0.01, "cache": "live@5", "decode_s": 0.02,
                "tok_s": 50.0, "spec_str": "", "completion_tokens": 4, "cached_tokens": 5,
            })
        yield out, "stop"

    model = types.SimpleNamespace(
        name="stub",
        is_inkling=False,
        is_muse=False,
        server_tools=registry,
        engine=types.SimpleNamespace(begin_fg_wait=lambda: None, end_fg_wait=lambda: None, capacity=4096, preempt=False),
        prepare_chat=prepare_chat,
        compute_splits=lambda body, ids, prep_ctx=None: (None, None, None, None),
        run=run,
        compaction_config=compaction.CompactionConfig(mode="off"),
        _count_text_tokens=lambda s: 0,
        template_kwargs=lambda *a, **k: {},
        chat_reasoning_budget=lambda *a, **k: -1,
        notify_turn_finished=lambda *a, **k: None,
    )
    return model, seen_bodies


class TestServerToolsCore(unittest.TestCase):
    def test_merge_precedence_and_timeout_and_truncation(self):
        reg = ToolRegistry(mode="merge", max_rounds=3, default_timeout=0.1, default_max_output_chars=20)
        reg.register_spec({
            "name": "web_search",
            "description": "search",
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
            "handler": lambda args, ctx: "x" * 50,
        })
        reg.register_spec({
            "name": "slow",
            "description": "slow",
            "parameters": {"type": "object", "properties": {}},
            "handler": lambda args, ctx: (time.sleep(0.5), "done")[1],
            "timeout": 0.05,
        })
        client_tools = [{"type": "function", "function": {"name": "web_search", "parameters": {}}}]
        merged, active = reg.merge_tools(client_tools)
        self.assertEqual(active, {"slow"})
        self.assertEqual([t["function"]["name"] for t in merged], ["web_search", "slow"])

        res = reg.execute_calls([
            {"id": "c1", "function": {"name": "web_search", "arguments": '{"q":"hi"}'}},
            {"id": "c2", "function": {"name": "slow", "arguments": "{}"}},
        ])
        self.assertTrue(res[0]["ok"])
        self.assertTrue(res[0]["content"].endswith("...[truncated]"))
        self.assertFalse(res[1]["ok"])
        self.assertIn("timed out", res[1]["content"])

    def test_chat_multi_round_and_responses_builtin(self):
        called = []
        reg = ToolRegistry(mode="merge", max_rounds=3)
        reg.register_spec({
            "name": "web_search",
            "description": "search",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
            "handler": lambda args, ctx: (called.append(args["query"]), f"result for {args['query']}")[1],
        })
        tool_out = "<tool_call>\n<function=web_search>\n<parameter=query>\nshifter 780m\n</parameter>\n</function>\n</tool_call>"
        model, seen = _make_scripted_model([tool_out, "Final answer."], reg)
        status, resp = _parse_json_response(_http_post({"messages": [{"role": "user", "content": "check shifter"}]}, model))
        self.assertEqual(status, 200)
        self.assertEqual(called, ["shifter 780m"])
        self.assertEqual(resp["choices"][0]["message"]["content"], "Final answer.")
        self.assertEqual(resp["usage"]["completion_tokens"], 8)
        self.assertEqual(len(seen), 2)
        self.assertEqual(seen[1]["messages"][-1]["role"], "tool")
        self.assertIn("result for shifter 780m", seen[1]["messages"][-1]["content"])

        # Responses API with built-in web_search hint under when_empty mode
        reg_empty = ToolRegistry(mode="when_empty", max_rounds=2)
        reg_empty.register_spec(reg.tools["web_search"])
        model2, seen2 = _make_scripted_model([tool_out, "Done."], reg_empty)
        status2, resp2 = _parse_json_response(_http_post(
            {
                "input": "search this",
                "tools": [
                    {"type": "function", "name": "client_fn", "parameters": {"type": "object", "properties": {}}},
                    {"type": "web_search"},
                ],
            },
            model2,
            path="/v1/responses",
        ))
        self.assertEqual(status2, 200)
        self.assertEqual(resp2["output"][-1]["content"][0]["text"], "Done.")
        self.assertIn("web_search", [t["function"]["name"] for t in seen2[0]["tools"]])

    def test_debug_requests_saved_in_cache_dir(self):
        reg = ToolRegistry(mode="merge", max_rounds=2)
        reg.register_spec({
            "name": "web_search",
            "description": "search",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
            "handler": lambda args, ctx: "hit",
        })
        tool_out = "<tool_call>\n<function=web_search>\n<parameter=query>\nq\n</parameter>\n</function>\n</tool_call>"
        model, _ = _make_scripted_model([tool_out, "ok"], reg)
        with tempfile.TemporaryDirectory() as tmp:
            model.debug_requests = True
            model.engine.cache_dir = tmp
            status, _ = _parse_json_response(_http_post({"messages": [{"role": "user", "content": "find q"}]}, model))
            self.assertEqual(status, 200)
            files = [f for f in os.listdir(tmp) if f.startswith("debug-") and f.endswith(".json")]
            self.assertEqual(len(files), 1)
            with open(os.path.join(tmp, files[0]), encoding="utf-8") as f:
                saved = json.load(f)
            self.assertEqual(saved["request"]["messages"][0]["content"], "find q")
            self.assertEqual(len(saved["server_tool_rounds"]), 1)
            self.assertEqual(saved["server_tool_rounds"][0]["results"][0]["content"], "hit")

    def test_codex_thread_title_ephemeral_and_slim_flag(self):
        reg = ToolRegistry(mode="merge", max_rounds=2)
        reg.register_spec({
            "name": "web_search",
            "description": "search",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
            "handler": lambda args, ctx: "hit",
        })
        title_req = {
            "input": [
                {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "sys"}]},
                {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "perms"}]},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "# AGENTS.md ..."}]},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Generate title\n\nUser prompt:\nhi"}]},
            ],
            "client_metadata": {"x-codex-turn-metadata": json.dumps({"thread_source": "thread_title"})},
        }
        model, seen = _make_scripted_model(['{"title":"Hi"}'], reg)
        status, _ = _parse_json_response(_http_post(title_req, model, path="/v1/responses"))
        self.assertEqual(status, 200)
        self.assertIsNone(seen[0].get("tools"))
        self.assertEqual(len(seen[0]["messages"]), 4)


class TestBuiltinPlugins(unittest.TestCase):
    def test_exa_web_ssrf_and_search(self):
        reg = ToolRegistry(env={"EXA_API_KEY": "test-key"})
        loaded = reg.load_file(os.path.join(ROOT, "server_tools", "exa_web.py"))
        self.assertEqual(set(loaded), {"web_search", "web_fetch"})

        fetch_spec = reg.tools["web_fetch"]
        ctx = ToolContext(env={"EXA_API_KEY": "test-key"})
        with self.assertRaises(ValueError):
            fetch_spec.handler({"url": "http://127.0.0.1:8000/v1/models"}, ctx)
        with self.assertRaises(ValueError):
            fetch_spec.handler({"url": "file:///etc/passwd"}, ctx)

        fake_resp = mock.MagicMock()
        fake_resp.read.return_value = json.dumps({
            "results": [{"title": "Exa Doc", "url": "https://exa.ai", "highlights": ["fast search"]}]
        }).encode()
        fake_resp.__enter__.return_value = fake_resp
        with mock.patch("urllib.request.urlopen", return_value=fake_resp):
            out = reg.tools["web_search"].handler({"query": "exa"}, ctx)
        self.assertIn("Exa Doc", out)
        self.assertIn("fast search", out)

    def test_remote_sync_guards_and_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {
                "RCLONE_ALLOWED_REMOTES": "nas:backup",
                "RCLONE_ALLOWED_LOCAL_ROOTS": tmp,
            }
            with mock.patch("shutil.which", return_value="/usr/bin/rclone"):
                reg = ToolRegistry(env=env)
                loaded = reg.load_file(os.path.join(ROOT, "server_tools", "remote_sync.py"))
            self.assertEqual(loaded, ["remote_sync"])
            handler = reg.tools["remote_sync"].handler
            ctx = ToolContext(env=env)

            with self.assertRaises(ValueError):
                handler({"action": "sync", "src": tmp, "dst": "nas:backup/a"}, ctx)
            with self.assertRaises(ValueError):
                handler({"action": "copy", "src": "/etc/passwd", "dst": "nas:backup/a"}, ctx)
            with self.assertRaises(ValueError):
                handler({"action": "copy", "src": tmp, "dst": "nas:other/a"}, ctx)
            with self.assertRaises(ValueError):
                handler({"action": "copy", "src": tmp, "dst": "nas:backup/../secret"}, ctx)
            with self.assertRaises(ValueError):
                handler({"action": "copy", "src": "--config=/tmp/x", "dst": "nas:backup/a"}, ctx)

            fake_proc = types.SimpleNamespace(returncode=0, stdout="ok\n", stderr="")
            with mock.patch("subprocess.run", return_value=fake_proc) as mrun:
                out = handler({"action": "copy", "src": tmp, "dst": "nas:backup/sub", "dry_run": True}, ctx)
            self.assertIn("exit_code: 0", out)
            cmd = mrun.call_args.args[0]
            self.assertEqual(cmd[:4], ["rclone", "copy", os.path.realpath(tmp), "nas:backup/sub"])
            self.assertIn("--dry-run", cmd)
            self.assertFalse(mrun.call_args.kwargs["shell"])

    def test_wiki_search_lang_markdown_and_image_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {"WIKI_IMAGE_DIR": tmp}
            reg = ToolRegistry(env=env)
            loaded = reg.load_file(os.path.join(ROOT, "server_tools", "wiki_search.py"))
            self.assertEqual(loaded, ["wiki_search"])
            handler = reg.tools["wiki_search"].handler
            ctx = ToolContext(env=env)

            with self.assertRaises(ValueError):
                handler({"query": "test", "lang": "en.evil.com/#"}, ctx)
            with self.assertRaises(ValueError):
                handler({"query": "test", "format": "html"}, ctx)

            seen_urls = []
            api_payload = {
                "query": {
                    "pages": [{
                        "pageid": 42,
                        "index": 1,
                        "title": "Python",
                        "fullurl": "https://zh.wikipedia.org/wiki/Python",
                        "extract": "Intro text.\n\n== History ==\nCreated in 1991.",
                        "pageimage": "Python_logo.png",
                        "thumbnail": {"source": "https://upload.wikimedia.org/wikipedia/commons/Python_logo.png"},
                    }]
                }
            }

            def fake_urlopen(req, timeout=None):
                seen_urls.append(req.full_url)
                resp = mock.MagicMock()
                resp.read.return_value = json.dumps(api_payload).encode()
                resp.__enter__.return_value = resp
                return resp

            def fake_open(req, timeout=None):
                resp = mock.MagicMock()
                resp.headers = {"Content-Type": "image/png"}
                resp.read.return_value = b"\x89PNG\r\n\x1a\nfakeimg"
                resp.__enter__.return_value = resp
                return resp

            fake_opener = mock.MagicMock()
            fake_opener.open.side_effect = fake_open
            fake_addr = [(2, 1, 6, "", ("208.80.154.240", 443))]

            with (
                mock.patch("urllib.request.urlopen", side_effect=fake_urlopen),
                mock.patch("urllib.request.build_opener", return_value=fake_opener),
                mock.patch("socket.getaddrinfo", return_value=fake_addr),
            ):
                out_md = handler({"query": "Python", "lang": "zh", "download_images": True, "max_images": 1}, ctx)

            self.assertTrue(seen_urls[0].startswith("https://zh.wikipedia.org/w/api.php?"))
            self.assertIn("## 1. [Python](https://zh.wikipedia.org/wiki/Python)", out_md)
            self.assertIn("### History", out_md)
            files = os.listdir(tmp)
            self.assertEqual(len(files), 1)
            local_img = os.path.join(tmp, files[0])
            self.assertIn(f"![Python logo.png]({local_img})", out_md)
            with open(local_img, "rb") as f:
                self.assertEqual(f.read(), b"\x89PNG\r\n\x1a\nfakeimg")


if __name__ == "__main__":
    unittest.main()

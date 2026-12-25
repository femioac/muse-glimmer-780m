#!/usr/bin/env python3
"""Unit tests for MuseParser incremental routing and ATEM tool-call parsing."""

import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from shifter_serve.output import MuseParser  # noqa: E402
from shifter_serve.prompt import muse_glimmer_grid_size  # noqa: E402
from shifter_serve import generation  # noqa: E402

TOOLS = [
    {"type": "function", "function": {"name": "write", "parameters": {"type": "object", "properties": {
        "path": {"type": "string"}, "content": {"type": "string"}, "mode": {"type": "integer"}}}}},
    {"type": "function", "function": {"name": "ns.run", "parameters": {"type": "object", "properties": {
        "args": {"type": "array"}, "dry": {"type": "boolean"}}}}},
]


def run_chunks(text, step, tools=TOOLS):
    p = MuseParser(initial_mode="header", tools=tools)
    events = []
    for i in range(0, len(text), step):
        events.extend(p.feed(text[i:i + step]))
    events.extend(p.finalize())
    return p, events


class TestMuseParser(unittest.TestCase):
    def test_multi_segment_and_chunk_splitting(self):
        stream = (
            " to=self<|message|>Plan: a < b and <tag> ok.<|eom|>"
            "<|start|>assistant to=commentary<|message|>Running tool...<|eom|>"
            "<|start|>assistant to=write<|message|>"
            '<atem:function_calls>\n<atem:invoke name="write">\n'
            '<atem:parameter name="path">x.json</atem:parameter>\n'
            '<atem:parameter name="content">{"k": 42}\nline2</atem:parameter>\n'
            '<atem:parameter name="mode">644</atem:parameter>\n'
            "</atem:invoke>\n</atem:function_calls><|eom|>"
            "<|start|>assistant to=ns.run<|message|>"
            '<atem:function_calls>\n<atem:invoke name="ns.run">\n'
            '<atem:parameter name="args">["a", 1]</atem:parameter>\n'
            '<atem:parameter name="dry">true</atem:parameter>\n'
            "</atem:invoke>\n</atem:function_calls><|eom|>"
            "<|start|>assistant to=user<|message|>Done!<|eot|>"
        )
        for step in (1, 2, 3, 7, 19, len(stream)):
            p, events = run_chunks(stream, step)
            self.assertEqual(p.reasoning, "Plan: a < b and <tag> ok.")
            self.assertEqual(p.content, "Running tool...Done!")
            self.assertEqual("".join(v for k, v in events if k == "reasoning"), p.reasoning)
            self.assertEqual("".join(v for k, v in events if k == "content"), p.content)
            self.assertEqual(len(p.calls), 2)
            self.assertEqual(p.calls[0]["function"]["name"], "write")
            a0 = json.loads(p.calls[0]["function"]["arguments"])
            self.assertEqual(a0, {"path": "x.json", "content": '{"k": 42}\nline2', "mode": 644})
            self.assertIsInstance(a0["content"], str)
            self.assertEqual(p.calls[1]["function"]["name"], "ns.run")
            self.assertEqual(json.loads(p.calls[1]["function"]["arguments"]), {"args": ["a", 1], "dry": True})

    def test_finalize_flushes_unclosed_segments(self):
        p1, _ = run_chunks(" to=self<|message|>half thought", 4)
        self.assertEqual(p1.reasoning, "half thought")
        p2, _ = run_chunks(" to=user<|message|>partial <", 2)
        self.assertEqual(p2.content, "partial <")
        p3, _ = run_chunks(
            ' to=tool<|message|><atem:function_calls>\n<atem:invoke name="write">\n'
            '<atem:parameter name="path">a</atem:parameter>\n</atem:invoke>\n</atem:function_calls>',
            5,
        )
        self.assertEqual(len(p3.calls), 1)
        self.assertEqual(json.loads(p3.calls[0]["function"]["arguments"]), {"path": "a"})


class TestMuseVisionHelpers(unittest.TestCase):
    def test_grid_size_multiples_of_28_and_cap(self):
        for w, h in ((448, 224), (1920, 1080), (4000, 3000), (10, 10), (1000, 100)):
            tw, th = muse_glimmer_grid_size(w, h, patch_hw=28, max_tokens=1024)
            self.assertEqual(tw % 28, 0)
            self.assertEqual(th % 28, 0)
            self.assertGreaterEqual(tw, 28)
            self.assertGreaterEqual(th, 28)
            self.assertLessEqual((tw // 28) * (th // 28), 1024)

    def test_encode_with_sentinels_emits_muse_image_tokens(self):
        from types import SimpleNamespace
        m = generation.Model.__new__(generation.Model)
        m.is_muse = True
        m.tok = SimpleNamespace(encode=lambda s, add_special_tokens=False: SimpleNamespace(ids=[ord(c) for c in s]))
        info = {"width": 56, "height": 28, "nx": 2, "ny": 1, "n_vis": 2, "hash": "abc:2x1", "rgb_b64": ""}
        keys, spans = m._encode_with_sentinels("A__IMG__B", {"__IMG__": info})
        self.assertEqual(keys, [ord("A"), generation.MUSE_IMAGE_START_ID,
                                (generation.MUSE_IMAGE_TOKEN_ID, "abc:2x1"),
                                (generation.MUSE_IMAGE_TOKEN_ID, "abc:2x1"),
                                generation.MUSE_IMAGE_END_ID, ord("B")])
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0]["offset"], 2)


if __name__ == "__main__":
    unittest.main()

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import glimmer_chat_helper as helper

MODEL = str(Path.home() / "Models/muse-glimmer-1.5-int4")
TOOLS = [{"type": "function", "function": {"name": "demo", "description": "Demo", "parameters": {"type": "object", "properties": {"flag": {"type": "boolean"}, "n": {"type": "integer"}, "f": {"type": "number"}, "obj": {"type": "object"}, "quoted": {"type": "string"}, "numeric": {"type": "string"}}}}}]

class HelperTests(unittest.TestCase):
    def test_render_efforts(self):
        messages = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}, {"role": "user", "content": "Again"}]
        for effort in ("low", "medium", "high", "xhigh"):
            text = helper.render_prompt(messages, TOOLS, effort, True, MODEL)
            self.assertIn("Reasoning strength:", text)
            self.assertIn('"name": "demo"', text)
            self.assertTrue(text.endswith("<|start|>assistant"))

    def test_roundtrip(self):
        text = helper.render_prompt([{"role": "user", "content": "Hello"}], model_dir=MODEL)
        tok = __import__("tokenizers").Tokenizer.from_file(str(Path(MODEL) / "tokenizer.json"))
        ids = tok.encode(text, add_special_tokens=False).ids
        self.assertEqual(tok.decode(ids, skip_special_tokens=False), text)

    def test_parse(self):
        parsed = helper.parse_assistant_output("<|start|>assistant to=self<|message|>thinking<|eom|><|start|>assistant to=user<|message|>Hello<|eot|>")
        self.assertEqual(parsed["reasoning_content"], "thinking")
        self.assertEqual(parsed["content"], "Hello")

    def test_tools_and_parallel(self):
        schema = TOOLS
        raw = '<atem:function_calls><atem:invoke name="demo"><atem:parameter name="flag">true</atem:parameter><atem:parameter name="n">3</atem:parameter><atem:parameter name="f">1.5</atem:parameter><atem:parameter name="obj">{"x":1}</atem:parameter><atem:parameter name="quoted">&quot;hi&quot; &amp; bye</atem:parameter><atem:parameter name="numeric">42</atem:parameter></atem:invoke><atem:invoke name="demo"><atem:parameter name="n">4</atem:parameter></atem:invoke></atem:function_calls>'
        calls = helper.parse_assistant_output(raw, schema)["tool_calls"]
        self.assertEqual(len(calls), 2)
        args = json.loads(calls[0]["function"]["arguments"])
        self.assertIs(args["flag"], True); self.assertEqual(args["n"], 3); self.assertEqual(args["f"], 1.5)
        self.assertEqual(args["obj"], {"x": 1}); self.assertEqual(args["numeric"], "42")
        self.assertEqual(calls[1]["id"], "call_1")

    def test_stdio(self):
        proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve().parents[1] / "tools/glimmer_chat_helper.py"), "--model", MODEL], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        reqs = [{"op":"ping"}, {"op":"render_encode", "messages":[{"role":"user","content":"Hi"}], "tools":None,"reasoning_effort":"low","add_generation_prompt":True}, {"op":"parse_assistant","raw_text":"<|start|>assistant to=user<|message|>ok<|eot|>"}]
        out, _ = proc.communicate("".join(json.dumps(x)+"\n" for x in reqs), timeout=30)
        results = [json.loads(x) for x in out.splitlines()]
        self.assertTrue(all(x["ok"] for x in results)); self.assertEqual(results[0]["eos_token_ids"], [200001,200008])

if __name__ == "__main__": unittest.main()

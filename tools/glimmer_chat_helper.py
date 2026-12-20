#!/usr/bin/env python3
import argparse
import datetime
import html
from functools import lru_cache
import json
import re
import sys
from pathlib import Path

from jinja2 import Environment, StrictUndefined
from tokenizers import Tokenizer


def _deserialize(messages):
    messages = json.loads(json.dumps(messages))
    for message in messages:
        for call in message.get("tool_calls", []):
            args = call.get("function", {}).get("arguments")
            if isinstance(args, str):
                call["function"]["arguments"] = json.loads(args)
    return messages


@lru_cache(maxsize=4)
def _template(model_dir):
    template = (Path(model_dir) / "chat_template.jinja").read_text()
    env = Environment(undefined=StrictUndefined, autoescape=False, keep_trailing_newline=False)
    env.filters["tojson"] = lambda x: json.dumps(x, ensure_ascii=False)
    env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(msg))
    env.add_extension("jinja2.ext.do")
    env.globals["generation"] = lambda: ""
    env.globals["strftime_now"] = lambda fmt: datetime.datetime.now().strftime(fmt)
    template = template.replace("{%- generation %}", "").replace("{%- endgeneration %}", "")
    return env.from_string(template)

def render_prompt(messages, tools=None, reasoning_effort="high", add_generation_prompt=True, model_dir=None):
    model_dir = model_dir or str(Path.home() / "Models/muse-glimmer-1.5-int4")
    return _template(model_dir).render(messages=_deserialize(messages), tools=tools, reasoning_effort=reasoning_effort,
        add_generation_prompt=add_generation_prompt, bos_token="<|begin_of_text|>")


def _schema_map(tools):
    result = {}
    for tool in tools or []:
        fn = tool.get("function", tool)
        for name, spec in fn.get("parameters", {}).get("properties", {}).items():
            result[(fn.get("name"), name)] = spec.get("type")
    return result


def parse_assistant_output(raw_text, tools=None, partial=False):
    schema = _schema_map(tools)
    reasoning, content, calls = [], [], []
    start = '<|start|>assistant'
    message = '<|message|>'
    if raw_text.startswith((' to=', message)):
        raw_text = start + raw_text
    elif partial and any(x.startswith(raw_text) for x in (' to=', message, start)):
        raw_text = ''
    if partial:
        # Do not publish half a channel marker or an incomplete UTF-8 token.
        raw_text = raw_text.rstrip('\ufffd')
        markers = (start, '<|eom|>', '<|eot|>', '<|end_of_text|>', '<atem:function_calls>')
        for n in range(min(len(raw_text), max(map(len, markers))-1), 0, -1):
            if any(x.startswith(raw_text[-n:]) and len(x) > n for x in markers):
                raw_text = raw_text[:-n]
                break
    prefix, *segments = raw_text.split(start)
    if prefix:
        segments.insert(0, message + prefix)
    for segment in segments:
        header, sep, body = segment.partition(message)
        if not sep:
            continue
        body = re.split(r'<\|(?:eom|eot|end_of_text)\|>', body, maxsplit=1)[0]
        if header.strip() == 'to=self':
            reasoning.append(body)
            continue
        if '<atem:function_calls>' not in body:
            if not header.strip() or header.strip() in ('to=user', 'to=commentary'):
                content.append(body)
            continue
        content.append(body.split('<atem:function_calls>', 1)[0])
        for invoke in re.finditer(r'<atem:invoke\s+name="([^"]+)"\s*>(.*?)</atem:invoke>', body, re.S):
            name, inside = invoke.groups()
            args = {}
            if tools and not any(t.get('function', t).get('name') == name for t in tools):
                continue
            try:
                for p in re.finditer(r'<atem:parameter\s+name="([^"]+)"\s*>(.*?)</atem:parameter>', inside, re.S):
                    key, val = p.groups()
                    key, val = html.unescape(key), html.unescape(val)
                    typ = schema.get((name, key))
                    if typ == 'boolean':
                        val = {'true': True, 'false': False}[val.strip().lower()]
                    elif typ == 'integer': val = int(val)
                    elif typ == 'number': val = float(val)
                    elif typ in ('object', 'array'): val = json.loads(val)
                    elif typ == 'null' and val.strip() == 'null': val = None
                    args[key] = val
                arguments = json.dumps(args, ensure_ascii=False, allow_nan=False)
            except (ValueError, KeyError):
                continue
            calls.append({'id': f'call_{len(calls)}', 'type': 'function',
                          'function': {'name': name, 'arguments': arguments}})
    return {'reasoning_content': ''.join(reasoning), 'content': ''.join(content), 'tool_calls': calls}


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--model", required=True); args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(Path(args.model) / "tokenizer.json"))
    for line in sys.stdin:
        try:
            req = json.loads(line); op = req.get("op")
            if op == "ping": out = {"ok": True, "eos_token_ids": [200001, 200008]}
            elif op == "encode": out = {"ok": True, "ids": tokenizer.encode(req["text"], add_special_tokens=False).ids}
            elif op == "decode": out = {"ok": True, "text": tokenizer.decode(req["ids"], skip_special_tokens=req.get("skip_special_tokens", False))}
            elif op == "render_encode":
                text = render_prompt(req["messages"], req.get("tools"), req.get("reasoning_effort", "high"), req.get("add_generation_prompt", True), args.model)
                out = {"ok": True, "ids": tokenizer.encode(text, add_special_tokens=False).ids, "prompt_text": text}
            elif op == "parse_assistant": out = {"ok": True, **parse_assistant_output(req["raw_text"], req.get("tools"), req.get("partial", False))}
            else: raise ValueError("unknown op")
        except Exception as exc: out = {"ok": False, "error": str(exc)}
        print(json.dumps(out, ensure_ascii=False), flush=True)

if __name__ == "__main__": main()

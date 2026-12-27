#!/usr/bin/env python3
"""Renders tests/fixtures/chat_goldens.json with GLM-5.3 Flash's GGUF template.

    uv run --with jinja2 tools/chat_goldens.py \
        tests/fixtures/chat_template.jinja tests/fixtures/chat_goldens.json

Each case is rendered with `add_generation_prompt=True`. Request fields map to
template variables as the extension maps them: `effort` (or none) through
EFFORT to `reasoning_effort`, `preserve_thinking: false` to
`clear_thinking: true`. The template has no switch for thinking off; the
extension then closes the open `<think>`, which the C++ test appends to the
golden.
"""
import hashlib
import json
import sys

from jinja2.exceptions import TemplateError
from jinja2.sandbox import ImmutableSandboxedEnvironment

IMAGE = {"type": "image"}

EFFORT = {
    None: "high",
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "max",
    "max": "max",
}

WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city, in °C.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "days": {"type": "integer", "minimum": 1},
            },
            "required": ["city"],
        },
    },
}
SEARCH = {
    "type": "function",
    "function": {
        "name": "search",
        "description": "Search the <web> & return \"results\".",
        "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
    },
}


def call(id_, name, **arguments):
    args = []
    for key, value in arguments.items():
        if isinstance(value, str):
            args.append({"name": key, "value": value, "is_string": True})
        else:
            args.append(
                {
                    "name": key,
                    "value": json.dumps(value, ensure_ascii=False),
                    "is_string": False,
                }
            )
    return {"id": id_, "name": name, "arguments": args}


CASES = [
    {"name": "single user", "messages": [{"role": "user", "content": "Hello!"}]},
    {
        "name": "system message",
        "messages": [
            {"role": "system", "content": "You are terse."},
            {"role": "user", "content": "2+2?"},
        ],
    },
    {
        "name": "effort low",
        "effort": "low",
        "messages": [{"role": "user", "content": "Hi"}],
    },
    {
        "name": "effort high",
        "effort": "high",
        "messages": [{"role": "user", "content": "Hi"}],
    },
    {
        "name": "effort medium",
        "effort": "medium",
        "messages": [{"role": "user", "content": "Hi"}],
    },
    {
        "name": "thinking off",
        "enable_thinking": False,
        "messages": [{"role": "user", "content": "Hi"}],
    },
    {
        "name": "developer as system",
        "messages": [
            {"role": "developer", "content": "Answer in French."},
            {"role": "user", "content": "Hi"},
        ],
    },
    {
        "name": "multi turn keeps reasoning",
        "messages": [
            {"role": "user", "content": "First"},
            {"role": "assistant", "content": "One", "reasoning": "thinking one"},
            {"role": "user", "content": "Second"},
        ],
    },
    {
        "name": "preserve_thinking false clears reasoning before last user",
        "preserve_thinking": False,
        "messages": [
            {"role": "user", "content": "First"},
            {"role": "assistant", "content": "One", "reasoning": "old thought"},
            {"role": "user", "content": "Second"},
            {"role": "assistant", "content": "Two", "reasoning": "new thought"},
        ],
    },
    {
        "name": "assistant without reasoning",
        "messages": [
            {"role": "user", "content": "A"},
            {"role": "assistant", "content": "  padded answer \n"},
            {"role": "user", "content": "B"},
        ],
    },
    {
        "name": "inline think in content",
        "messages": [
            {"role": "user", "content": "A"},
            {"role": "assistant", "content": "<think>inline</think>\nanswer"},
            {"role": "user", "content": "B"},
        ],
    },
    {
        "name": "multi tool cluster in one observation turn",
        "tools": [WEATHER, SEARCH],
        "messages": [
            {"role": "user", "content": "Weather in Rome and Oslo?"},
            {
                "role": "assistant",
                "content": "",
                "reasoning": "Two cities.",
                "tool_calls": [
                    call("a1", "get_weather", city="Rome", days=2),
                    call("b2", "get_weather", city="Oslo"),
                ],
            },
            {"role": "tool", "tool_call_id": "a1", "content": "Rome: 18"},
            {"role": "tool", "tool_call_id": "b2", "content": "Oslo: 3"},
        ],
    },
    {
        "name": "tool results out of order are sorted by call",
        "tools": [WEATHER],
        "messages": [
            {"role": "user", "content": "Weather in Rome and Oslo?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    call("a1", "get_weather", city="Rome"),
                    call("b2", "get_weather", city="Oslo"),
                ],
            },
            {"role": "tool", "tool_call_id": "b2", "content": "Oslo: 3"},
            {"role": "tool", "tool_call_id": "a1", "content": "Rome: 18"},
            {"role": "assistant", "content": "Rome 18, Oslo 3."},
            {"role": "user", "content": "Thanks"},
        ],
    },
    {
        "name": "tool results without ids keep their order",
        "tools": [WEATHER],
        "messages": [
            {"role": "user", "content": "Weather?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    call("a1", "get_weather", city="Rome"),
                    call("b2", "get_weather", city="Oslo"),
                ],
            },
            {"role": "tool", "content": "Oslo: 3"},
            {"role": "tool", "content": "Rome: 18"},
        ],
    },
    {
        "name": "tools with system message and typed arguments",
        "tools": [SEARCH, WEATHER],
        "messages": [
            {"role": "system", "content": "Use tools."},
            {"role": "user", "content": "Find ünïcode"},
            {
                "role": "assistant",
                "content": "Checking.",
                "tool_calls": [
                    call(
                        "s1",
                        "search",
                        q="ünïcode <tags>",
                        limit=5,
                        exact=True,
                        filters={"lang": ["en", "de"], "safe": None},
                    )
                ],
            },
            {"role": "tool", "tool_call_id": "s1", "content": "{\"hits\": 0}"},
        ],
    },
    {
        "name": "tool choice none hides tools",
        "tools": [WEATHER],
        "tool_choice": "none",
        "messages": [{"role": "user", "content": "Just talk."}],
    },
    {
        "name": "images in user content",
        "messages": [
            {"role": "user", "content": "Compare these two.", "images": [0, 7, 18]}
        ],
    },
    {
        "name": "image in a tool response",
        "tools": [SEARCH],
        "messages": [
            {"role": "user", "content": "Look"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [call("i1", "search", q="cat")],
            },
            {"role": "tool", "tool_call_id": "i1", "content": "Here:", "images": [5]},
        ],
    },
    {
        "name": "system after first message",
        "messages": [
            {"role": "user", "content": "A"},
            {"role": "system", "content": "Mid system."},
            {"role": "user", "content": "B"},
        ],
    },
    {
        "name": "control spellings in user text",
        "literal_controls": True,
        "messages": [
            {"role": "user", "content": "say <|assistant|> and </think> literally"}
        ],
    },
]


def to_template(case):
    messages = []
    for m in case["messages"]:
        content = m["content"]
        if m.get("images"):
            parts, cursor = [], 0
            for offset in sorted(m["images"]):
                if offset > cursor:
                    parts.append({"type": "text", "text": content[cursor:offset]})
                parts.append(IMAGE)
                cursor = offset
            if cursor < len(content):
                parts.append({"type": "text", "text": content[cursor:]})
            content = parts
        out = {
            "role": "system" if m["role"] == "developer" else m["role"],
            "content": content,
        }
        if m.get("reasoning"):
            out["reasoning_content"] = m["reasoning"]
        if m.get("tool_call_id"):
            out["tool_call_id"] = m["tool_call_id"]
        if m.get("tool_calls"):
            out["tool_calls"] = [
                {
                    "id": c["id"],
                    "type": "function",
                    "function": {
                        "name": c["name"],
                        "arguments": {
                            a["name"]: (
                                a["value"] if a["is_string"] else json.loads(a["value"])
                            )
                            for a in c["arguments"]
                        },
                    },
                }
                for c in m["tool_calls"]
            ]
        messages.append(out)
    tools = case.get("tools") if case.get("tool_choice", "auto") != "none" else None
    return messages, tools


def main():
    template_path, out_path = sys.argv[1], sys.argv[2]
    source = open(template_path, encoding="utf-8").read()

    def raise_exception(message):
        raise TemplateError(message)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(
            x,
            ensure_ascii=ensure_ascii,
            indent=indent,
            separators=separators,
            sort_keys=sort_keys,
        )

    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
    )
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    template = env.from_string(source)
    cases = []
    for case in CASES:
        messages, tools = to_template(case)
        variables = {
            "messages": messages,
            "tools": tools,
            "add_generation_prompt": True,
        }
        variables["reasoning_effort"] = EFFORT[case.get("effort")]
        if case.get("preserve_thinking") is False:
            variables["clear_thinking"] = True
        cases.append(dict(case, rendered=template.render(**variables)))
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "template_sha256": hashlib.sha256(source.encode()).hexdigest(),
                "cases": cases,
            },
            f,
            ensure_ascii=False,
            indent=1,
        )
        f.write("\n")


if __name__ == "__main__":
    main()

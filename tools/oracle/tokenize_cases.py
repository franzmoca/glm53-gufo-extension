#!/usr/bin/env python3
"""Tokenizer oracle cases, one JSON object per line, for a vocab-only
llama.cpp harness that adds a `tokens` field to each line.

    tokenize_cases.py > cases.jsonl
    vocab_tok MODEL-00001-of-0000N.gguf cases.jsonl > tokens.jsonl
    tokenize_cases.py --collect tokens.jsonl > tests/fixtures/tokenizer_oracle.json
"""
import json
import sys

CHAT = (
    "[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>What is 2+2?"
    "<|assistant|><think>Simple.</think>4<|user|>Use a tool<|assistant|><think>"
    "</think><tool_call>search<arg_key>q</arg_key><arg_value>cats</arg_value>"
    "</tool_call><|observation|><tool_response>none</tool_response><|assistant|><think>"
)

CASES = [
    ("english", "The capital of France is", False),
    ("numbers", "Order #1234567890: 3.14159265 + 42 = 45.14159265! 1,000,000 and 12", False),
    ("digits_unicode", "Arabic-Indic ٣٤٥٦ and full-width １２３４ and ½¾", False),
    ("contractions", "I'm, you're, he's, we'll, they'd, can't, I'VE, YOU'RE, It'S, o'clock", False),
    ("unicode_nfc", "Umlauts: äöü ÄÖÜ ß — decomposed: ü ä ö", False),
    ("cjk", "東京と大阪、こんにちは世界！カタカナテスト12345。中文分词测试，北京欢迎你。", False),
    ("korean_emoji", "안녕하세요 👋🏽 family: 👨‍👩‍👧‍👦 flags 🇮🇹🇯🇵", False),
    ("code_json", 'def f(x: int) -> dict:\n    return {"k": [1, 2, 3], "ok": True}\n', False),
    ("code_cpp", "for (int i = 0; i < n; ++i) {\n\tsum += a[i] * b[i];  // dot\n}\n", False),
    ("whitespace", "a  b\t\tc\n\n\nd   e\r\nf \n \n  g    \n", False),
    ("trailing_spaces", "end with spaces   ", False),
    ("long_word", "Pneumonoultramicroscopicsilicovolcanoconiosis antidisestablishmentarianism", False),
    ("punctuation", "Wait... what?! (yes) [no] {maybe} <tag/> --flag=value ~/.config/app.json", False),
    ("urls", "https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF/tree/main?x=1&y=2#frag", False),
    ("specials_as_text", "<|user|> and <think> written as text", False),
    ("chat_specials", CHAT, True),
    ("nothink_special", "Answer briefly /nothink", True),
]


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--collect":
        cases = [json.loads(line) for line in open(sys.argv[2], encoding="utf-8")]
        json.dump({"tokenize": cases}, sys.stdout, ensure_ascii=False, indent=1)
        sys.stdout.write("\n")
        return
    for name, text, special in CASES:
        print(json.dumps({"name": name, "text": text, "parse_special": special},
                         ensure_ascii=False))


if __name__ == "__main__":
    main()

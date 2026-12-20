"""Эталонный рендер шаблона Muse Glimmer 1.5 (jinja2 через transformers) и
сравнение с нашим: входы и наши рендеры пишет тест
`synaptix-tokenizer --test muse_glimmer_15_template` (MUSE15_DUMP=<каталог>).

    python3 -I muse15_template_ref.py <каталог дампа> <каталог модели>
"""
import json
import sys

from transformers import AutoTokenizer

dump, model = sys.argv[1], sys.argv[2]
tok = AutoTokenizer.from_pretrained(model)
cases = json.load(open(f"{dump}/cases.json"))
bad = 0
for c in cases:
    msgs = []
    for m in c["messages"]:
        m = dict(m)
        for tc in m.get("tool_calls", []):
            tc["function"]["arguments"] = json.loads(tc["function"]["arguments"])
        msgs.append(m)
    ref = tok.apply_chat_template(
        msgs,
        tools=c["tools"] or None,
        tokenize=False,
        add_generation_prompt=c["gen"],
        **c["vars"],
    )
    ours = open(f"{dump}/{c['name']}.txt").read()
    if ref == ours:
        print(f"{c['name']}: совпало ({len(ours)} симв.)")
    else:
        bad += 1
        i = next((i for i, (a, b) in enumerate(zip(ref, ours)) if a != b), min(len(ref), len(ours)))
        print(f"{c['name']}: РАСХОДИТСЯ с {i}:\n  эталон: {ref[max(0, i - 80):i + 120]!r}\n  наше:   {ours[max(0, i - 80):i + 120]!r}")
sys.exit(1 if bad else 0)

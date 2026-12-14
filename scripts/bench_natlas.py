"""Where an N-ATLaS explanation spends its time: reading the prompt vs writing the reply.

Times one AFAN field with the real model (about 5 minutes): the prompt alone and the whole reply,
from an empty cache; whether the next field reuses the shared system prompt; generation with 4 and
8 threads; and how many tokens Hausa costs against English. Close other heavy programs and plug
the laptop in first, or the numbers say more about the machine than about the code.

Usage:  python scripts/bench_natlas.py
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import explain  # noqa: E402
import model  # noqa: E402

FORM = ROOT / 'samples' / 'actual_nigerian_forms' / 'afan_fields.json'


def main():
    form = json.loads(FORM.read_text(encoding='utf-8'))
    fields = [f for f in form['fields'] if explain.is_asked(f)]
    sections = {s['id']: s for s in form.get('sections') or []}

    def messages(field):
        return explain.build_messages(field, (sections.get(field.get('section')) or {}).get('title'),
                                      'afan', 'hausa')

    def call(llm, msgs, max_tokens):
        start = time.time()
        reply = llm.create_chat_completion(messages=msgs, max_tokens=max_tokens, temperature=0)
        return time.time() - start, reply['usage']

    start = time.time()
    llm = model.load_model()
    print(f'load {time.time() - start:.1f}s, threads={model.n_threads()}', flush=True)

    for field in fields[:2]:
        llm.reset()
        prompt_s, usage = call(llm, messages(field), 1)
        llm.reset()
        total_s, full = call(llm, messages(field), explain.MAX_NEW_TOKENS)
        made = full['completion_tokens']
        print(f'{field.get("label")!r}: prompt {usage["prompt_tokens"]} tok in {prompt_s:.1f}s '
              f'({usage["prompt_tokens"] / prompt_s:.1f} tok/s); reply {made} tok in {total_s - prompt_s:.1f}s '
              f'({(made - 1) / max(0.01, total_s - prompt_s):.2f} tok/s); total {total_s:.1f}s', flush=True)

    llm.reset()
    call(llm, messages(fields[0]), 1)
    seconds, usage = call(llm, messages(fields[2]), 1)
    print(f'next field straight after another (same system prompt): prompt {usage["prompt_tokens"]} tok '
          f'in {seconds:.1f}s', flush=True)

    for threads in (4, 8):
        model.unload_model()
        model.n_threads = lambda t=threads: t
        llm = model.load_model()
        llm.reset()
        prompt_s, _ = call(llm, messages(fields[0]), 1)
        llm.reset()
        total_s, full = call(llm, messages(fields[0]), 60)
        print(f'threads {threads}: reply {(full["completion_tokens"] - 1) / (total_s - prompt_s):.2f} tok/s',
              flush=True)

    def tokens(text):
        return len(llm.tokenize(text.encode('utf-8'), add_bos=False))
    hausa = 'Rubuta cikakken sunanka kamar yadda yake a takardar shaidarka.'
    english = 'Write your full name as it is on your identity document.'
    print(f'tokens: Hausa {tokens(hausa)} for {len(hausa.split())} words; '
          f'English {tokens(english)} for {len(english.split())} words')


if __name__ == '__main__':
    main()

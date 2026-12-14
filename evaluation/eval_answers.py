"""Subsystem 3b, spoken answers -> English (voice_answers.english_answer), from transcripts.

Gold: gold/answers_cases.json, what was said -> what the form should get (null: nothing may be
accepted). The ASR is not in this score (eval_asr.py measures it), so a transcript here is what
was said, or what the ASR wrote.
- right: the accepted English equals the expected value (null expected: nothing accepted);
- accepted wrong: an answer was accepted ('ok') but is not the expected one. This is the
  dangerous error: it goes into the form without anyone looking;
- held for review: not accepted, so a person sees it.
Cases the model is needed for are counted as 'not run' without --slow.
"""
from evaluation.common import GOLD, rate, read_json

NAME = 'answers'


class NeedsModel(Exception):
    pass


def _no_model(messages, max_new_tokens=None):
    raise NeedsModel


def _same(a, b):
    return ' '.join(str(a or '').split()).casefold() == ' '.join(str(b or '').split()).casefold()


def outcome(expected, entry):
    """'right', 'accepted wrong' or 'held for review' for one english_answer entry."""
    accepted = entry['english'] if entry['status'] == 'ok' else None
    if expected is None:
        return 'right' if accepted is None else 'accepted wrong'
    if accepted is not None:
        return 'right' if _same(accepted, expected) else 'accepted wrong'
    return 'held for review'


def evaluate(slow=False, **_):
    import voice_answers as va
    ask = None
    if slow:
        from model import ask
    results = []
    for case in read_json(GOLD / 'answers_cases.json')['cases']:
        field = dict({'id': case['id'], 'key': case['id'], 'options': [], 'section': None, 'ask_user': True},
                     **case['field'])
        explanation = ({'options': [{'value': v, 'translated': t} for v, t in case['translations'].items()]}
                       if case.get('translations') else None)
        entry = va.english_answer(field, case['transcript'], case['language'],
                                  ask or _no_model, explanation=explanation)
        if entry['status'] == 'error' and entry['reasons'][0].startswith(NeedsModel.__name__):
            # english_answer catches model errors itself, so the skipped call shows up as its reason
            results.append({'id': case['id'], 'language': case['language'], 'outcome': 'not run (needs N-ATLaS)'})
            continue
        results.append({'id': case['id'], 'language': case['language'], 'outcome': outcome(case['expected'], entry),
                        'expected': case['expected'], 'english': entry['english'], 'status': entry['status'],
                        'method': entry['method'], 'reasons': entry['reasons']})
    rows = []
    for language in sorted({r['language'] for r in results}):
        mine = [r for r in results if r['language'] == language]
        ran = [r for r in mine if not r['outcome'].startswith('not run')]
        dataset = f'{language} seed cases' + ('' if slow else ' (no model)')
        rows += [rate(NAME, dataset, 'right', sum(r['outcome'] == 'right' for r in ran), len(ran),
                      note=f'{len(mine) - len(ran)} cases need N-ATLaS (--slow)' if len(ran) < len(mine) else None),
                 rate(NAME, dataset, 'accepted wrong', sum(r['outcome'] == 'accepted wrong' for r in ran), len(ran),
                      note='went into the form unchecked'),
                 rate(NAME, dataset, 'held for review', sum(r['outcome'] == 'held for review' for r in ran), len(ran))]
    return rows, {'cases': results}

"""Subsystem 4, explanations in the user's language (explain.py, N-ATLaS).

Nothing automatic can say whether a translation is right, so this scores against human verdicts
(gold/explain_labels.json): each verdict is on an exact English text + translated text pair, and
counts wherever that same pair appears again. A changed translation has no verdict until a
person judges it, so "judged" coverage shows how much of the output a person has really checked.

Measured per set in gold/explain_sets.json:
- complete: replies with every part (status ok);
- flagged: entries the automatic checks send to review;
- judged: translated parts (label, options, explanation) that have a human verdict;
- judged correct: of those, the share judged correct;
- flag recall: fields with a part judged wrong or awkward that the checks flagged;
- false flags: fields whose judged parts are all correct but that were flagged.
Without --slow the saved files are scored; with --slow they are made again with N-ATLaS.
"""
import re
import time
from pathlib import Path

from evaluation.common import GOLD, ROOT, count, rate, read_json, write_json

NAME = 'explain'


def _norm(text):
    return re.sub(r'\s+', ' ', str(text or '').replace('’', "'")).strip().strip('.').casefold()


def _verdicts(language):
    table = {}
    for label in read_json(GOLD / 'explain_labels.json')['labels']:
        if label['language'] == language:
            field = _norm(label['field']) if label.get('field') else None
            table[(label['part'], _norm(label['english']), _norm(label['text']), field)] = label['verdict']
    return table


def _parts(entry):
    """(part, English, translation) for every translated part of one entry."""
    parts = [('label', entry['label'], entry.get('label_translated'))]
    parts += [('option', o['value'], o.get('translated')) for o in entry.get('options') or []]
    parts.append(('explanation', entry['label'], entry.get('explanation')))
    return [p for p in parts if p[2]]


def score(result, language, dataset):
    verdicts = _verdicts(language)
    entries = list(result['explanations'].values())
    judged, correct, bad, good, bad_flagged, good_flagged, parts_total = 0, 0, 0, 0, 0, 0, 0
    wrong_seen, missed = [], []
    for entry in entries:
        found = []
        for part, english, text in _parts(entry):
            parts_total += 1
            pair = (part, _norm(english), _norm(text))
            verdict = verdicts.get(pair + (_norm(entry['label']),)) or verdicts.get(pair + (None,))
            if verdict:
                found.append(verdict)
                if verdict != 'correct':
                    wrong_seen.append(f'{entry["id"]}: {part} {english!r} -> {text!r} ({verdict})')
        judged += len(found)
        correct += found.count('correct')
        if any(v != 'correct' for v in found):
            bad += 1
            bad_flagged += bool(entry.get('needs_review'))
            if not entry.get('needs_review'):
                missed.append(entry['id'])
        elif found:
            good += 1
            good_flagged += bool(entry.get('needs_review'))
    rows = [rate(NAME, dataset, 'complete', sum(e['status'] == 'ok' for e in entries), len(entries)),
            rate(NAME, dataset, 'flagged', sum(bool(e.get('needs_review')) for e in entries), len(entries)),
            rate(NAME, dataset, 'judged by a person', judged, parts_total,
                 note='parts with a human verdict on this exact text'),
            rate(NAME, dataset, 'judged correct', correct, judged),
            rate(NAME, dataset, 'flag recall', bad_flagged, bad,
                 note='fields judged wrong/awkward that the checks flagged'),
            rate(NAME, dataset, 'false flags', good_flagged, good,
                 note='fields judged correct that were flagged')]
    return rows, {'judged_problems': wrong_seen, 'problems_not_flagged': missed}


def evaluate(slow=False, out_dir=None, **_):
    rows, details = [], {}
    for item in read_json(GOLD / 'explain_sets.json')['sets']:
        name = item['name']
        try:
            if slow:
                from explain import explain_fields
                start = time.time()
                result = explain_fields(read_json(ROOT / item['fields']), item['language'])
                seconds = time.time() - start
                write_json(Path(out_dir) / f'{name.replace(" ", "_")}_explanations.json', result)
                rows.append(count(NAME, name, 'seconds per field',
                                  round(seconds / max(1, len(result['explanations'])), 1)))
            else:
                result = read_json(ROOT / item['saved'])
        except Exception as error:
            details[name] = {'error': f'{type(error).__name__}: {error}'}
            rows.append(count(NAME, name, 'crashed', 1, note=details[name]['error'][:120]))
            continue
        set_rows, details[name] = score(result, item['language'], name)
        details[name]['scored'] = 'fresh run' if slow else item['saved']
        rows += set_rows
    return rows, details

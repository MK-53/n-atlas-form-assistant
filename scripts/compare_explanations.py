"""Compare two explanations JSON files of the same form, and score them against a human review.

For each field: the old and new label, whether the label changed, the reviewer's verdict on the
old text (it carries over only while the text is unchanged), whether the new label matches the
reviewer's correction, and the automatic checks (explain.review_reasons) on both versions.

Usage:  python scripts/compare_explanations.py OLD.json NEW.json [--review REVIEW.json]
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from explain import review_reasons  # noqa: E402


def load(path):
    with open(path, encoding='utf-8') as file:
        return json.load(file)


def words(text):
    return re.findall(r'\w+', str(text or '').casefold())


def checks(entry, language):
    """Re-run today's automatic checks on an entry (also on files written before they existed)."""
    field = {'label': entry['label'], 'type': entry['type'],
             'options': [o['value'] for o in entry['options']]}
    return review_reasons(entry, field, entry.get('section'), language)


def reason_kind(reason):
    return reason.split(':')[0].split(' (')[0]


def compare(old, new, review=None):
    language = new['form']['language']
    reviewed = (review or {}).get('fields', {})
    rows, totals = [], Counter()
    for id, after in new['explanations'].items():
        before = old['explanations'].get(id)
        if before is None:
            continue
        verdict = reviewed.get(id, {}).get('verdict')
        correction = reviewed.get(id, {}).get('correction')
        label_same = words(before['label_translated']) == words(after['label_translated'])
        row = {'id': id, 'label': after['label'], 'old_label': before['label_translated'],
               'new_label': after['label_translated'], 'label_changed': not label_same,
               'explanation_changed': before['explanation'] != after['explanation'],
               'verdict_on_old': verdict, 'correction': correction,
               'matches_correction': (words(after['label_translated']) == words(correction))
               if correction else None,
               'old_checks': checks(before, language), 'new_checks': checks(after, language)}
        rows.append(row)
        totals['fields'] += 1
        totals['labels changed'] += row['label_changed']
        totals['explanations changed'] += row['explanation_changed']
        if verdict:
            key = f'reviewed {verdict}'
            totals[f'{key}: label kept'] += label_same
            totals[f'{key}: label changed (needs re-review)'] += not label_same
        if correction:
            totals['corrections matched exactly'] += bool(row['matches_correction'])
        totals['flagged, old'] += bool(row['old_checks'])
        totals['flagged, new'] += bool(row['new_checks'])
    kinds_old = Counter(reason_kind(r) for row in rows for r in row['old_checks'])
    kinds_new = Counter(reason_kind(r) for row in rows for r in row['new_checks'])
    return rows, totals, kinds_old, kinds_new


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description='Compare two explanations files (and a review).')
    parser.add_argument('old')
    parser.add_argument('new')
    parser.add_argument('--review')
    args = parser.parse_args()
    rows, totals, kinds_old, kinds_new = compare(load(args.old), load(args.new),
                                                 load(args.review) if args.review else None)
    for row in rows:
        mark = 'CHANGED' if row['label_changed'] else 'same'
        print(f"{row['label']}")
        print(f"  label   {mark:7} {row['old_label']!r} -> {row['new_label']!r}"
              + (f"   [review: {row['verdict_on_old']}]" if row['verdict_on_old'] else ''))
        if row['correction']:
            print(f"  correction {row['correction']!r}: "
                  f"{'matched' if row['matches_correction'] else 'not matched'}")
        print(f"  explanation {'changed' if row['explanation_changed'] else 'same'}")
        print(f"  checks old: {'; '.join(row['old_checks']) or '-'}")
        print(f"  checks new: {'; '.join(row['new_checks']) or '-'}")
    print('\nTotals:')
    for key, value in totals.items():
        print(f'  {key}: {value}')
    print('Check reasons (old -> new):')
    for kind in sorted(set(kinds_old) | set(kinds_new)):
        print(f'  {kind}: {kinds_old[kind]} -> {kinds_new[kind]}')


if __name__ == '__main__':
    main()

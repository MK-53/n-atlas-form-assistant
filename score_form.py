"""
score_form.py - score the system's fields.json against the QA answer key.

Usage (from the project folder, with the virtual environment on):
  python qa\\score_form.py --key qa\\QA_Log.xlsx --form F04 --fields samples\\real\\F04_fields.json --pages 1
  python qa\\score_form.py --key qa\\F04_key.csv --form F04 --fields samples\\real\\F04_fields.json

--key      the QA workbook (reads its "Ground truth" tab) OR a CSV with the same columns:
           Form, Page, Field label, Sub-field, Type, Options, Ask user?, Notes
--form     form ID in the key (F01, F02, ...)
--fields   the fields.json written by layout.py
--pages    optional, e.g. 1 or 1,2 : only score these pages (decisions D-09, D-13)
--decisions optional CSV (key_id, field_id, decision) to overrule the automatic matching:
           decision = accept (force this pair) or reject (never pair these)
--out      optional CSV of every key row and every extra field, with its status

The script only checks LABEL + PAGE (+ reading order for repeated labels).
It cannot see WHERE the answer area is drawn: check the boxes picture for that.
Close calls (score below 0.85) are listed under REVIEW: confirm them by eye.
Needs only the Python standard library (plus openpyxl when --key is an .xlsx).
"""
import argparse, csv, json, re, sys
from difflib import SequenceMatcher

ACCEPT = 0.65      # below this a pair is never made
SURE = 0.85        # below this a pair is listed for review
SYNONYMS = {'sign': 'signature', 'signed': 'signature', 'dob': 'birth', 'tel': 'phone', 'telephone': 'phone'}
LABEL_OK = 0.90    # label counts as "right" at or above this


def norm(text):
    text = (text or '').lower().replace('’', "'")
    text = re.sub(r'\([^)]*(\)|$)', ' ', text)          # drop (notes in brackets)
    text = re.sub(r"[^a-z0-9' ]+", ' ', text)       # punctuation -> space
    words = [SYNONYMS.get(w, w) for w in text.split() if w != 'undefined']
    while words and (re.fullmatch(r'\d+[a-z]?', words[0]) or words[0] in ('part', 'ii', 'i', 'section')) and len(words) > 1:
        words.pop(0)                                # item numbers, "Part II"
    return words


def same_word(a, b):
    return a == b or (len(a) > 3 and len(b) > 3 and a.rstrip('s') == b.rstrip('s'))


def label_score(key_label, rep_label):
    a, b = norm(key_label), norm(rep_label)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    ratio = SequenceMatcher(None, ' '.join(a), ' '.join(b)).ratio()
    hits = sum(1 for w in a if any(same_word(w, v) for v in b))
    dice = 2 * hits / (len(a) + len(b))
    score = max(ratio * min(1.0, 0.5 + hits / len(a)), dice)   # a similar-looking string with few shared words is not a match
    small, big = (a, b) if len(a) <= len(b) else (b, a)
    if all(any(same_word(w, v) for v in big) for w in small):   # one label sits inside the other
        score = max(score, 0.66 if len(small) == 1 else 0.70)
    return score


def read_key(path, form):
    rows = []
    if path.lower().endswith('.xlsx'):
        import openpyxl
        ws = openpyxl.load_workbook(path, data_only=True)['Ground truth']
        raw = [[c for c in r] for r in ws.iter_rows(min_row=2, values_only=True)]
    else:
        with open(path, encoding='utf-8-sig', newline='') as f:
            raw = list(csv.reader(f))[1:]
    for r in raw:
        r = (list(r) + [None] * 8)[:8]
        if str(r[0]).strip() == form:
            rows.append({'page': int(r[1] or 1), 'label': str(r[2] or '').strip(), 'sub': r[3] or '',
                         'type': (r[4] or '').strip().lower(), 'options': r[5] or '',
                         'ask': str(r[6] or '').strip().lower()})
    for i, k in enumerate(rows, 1):
        k['id'] = f'{form}-{i:02d}'
        k['opts'] = {o.strip().lower() for o in re.split(r'[;|]', str(k['options'])) if o.strip()}
    return rows


def read_fields(path):
    with open(path, encoding='utf-8') as f:
        data = json.load(f)
    fields = [x for x in data['fields']]
    # fillable fields labelled from a tooltip have no label_box: sort those by their answer box
    place = lambda x: x.get('label_box') or x.get('answer_box') or [0, 0, 0, 0]
    fields.sort(key=lambda x: (x.get('page', 1), place(x)[1], place(x)[0]))
    for i, x in enumerate(fields, 1):
        x['_n'] = i
        x['_asked'] = x.get('ask_user', True) is not False
        x['opts'] = {str(o).strip().lower() for o in (x.get('options') or [])}
    return fields


def read_decisions(path):
    accept, reject = set(), set()
    if path:
        with open(path, encoding='utf-8-sig', newline='') as f:
            for r in csv.DictReader(f):
                pair = (r['key_id'].strip(), r['field_id'].strip())
                (accept if r['decision'].strip().lower().startswith('a') else reject).add(pair)
    return accept, reject


def match(keys, fields, accept, reject):
    """One-to-one pairing, best label score first, on the same page, using reading order to break ties."""
    pairs, used_k, used_f = {}, set(), set()
    for kid, fid in accept:
        k = next((k for k in keys if k['id'] == kid), None)
        f = next((f for f in fields if f['id'] == fid), None)
        if k and f:
            pairs[kid] = (f, 1.0); used_k.add(kid); used_f.add(fid)
    cands = []
    for k in keys:
        same_page_k = [x for x in keys if x['page'] == k['page']]
        kr = same_page_k.index(k) / max(1, len(same_page_k) - 1)
        for f in fields:
            if f['page'] != k['page'] or (k['id'], f['id']) in reject:
                continue
            s = label_score(k['label'], f['label'])
            if s < ACCEPT:
                continue
            same_page_f = [x for x in fields if x['page'] == f['page']]
            fr = same_page_f.index(f) / max(1, len(same_page_f) - 1)
            cands.append((s - 0.08 * abs(kr - fr), s, k, f))
    for _, s, k, f in sorted(cands, key=lambda c: -c[0]):
        if k['id'] in used_k or f['id'] in used_f:
            continue
        pairs[k['id']] = (f, s); used_k.add(k['id']); used_f.add(f['id'])
    return pairs


def pct(a, b):
    return f'{100 * a / b:.0f}%' if b else 'n/a'


def score(keys, fields, accept=(), reject=()):
    """Match and count. Returns the pairs and every list the report prints (also used by evaluation/)."""
    pairs = match(keys, fields, accept, reject)
    matched_f = {f['id'] for f, _ in pairs.values()}

    real = [k for k in keys if k['ask'] == 'yes']
    should_skip = [k for k in keys if k['ask'] == 'no']
    unclear_f = {pairs[k['id']][0]['id'] for k in keys if k['ask'] == 'unclear' and k['id'] in pairs}
    reported = [f for f in fields if f['_asked'] and f['id'] not in unclear_f]

    correct = [(k, *pairs[k['id']]) for k in real if k['id'] in pairs and pairs[k['id']][0]['_asked']]
    asked_ids = {f['id'] for f in reported}
    wrongly_asked = [(k, *pairs[k['id']]) for k in should_skip if k['id'] in pairs and pairs[k['id']][0]['id'] in asked_ids]
    skipped_ok = len(should_skip) - len(wrongly_asked)
    extras = [f for f in reported if f['id'] not in matched_f]
    label_ok = [c for c in correct if label_score(c[0]['label'], c[1]['label']) >= LABEL_OK]
    type_ok = [c for c in correct if (c[1].get('type') or '') == c[0]['type']]
    choice_keys = [k for k in real if k['type'] == 'choice']
    options_ok = [k for k in choice_keys if k['id'] in pairs and pairs[k['id']][0]['opts'] == k['opts']]
    return {'pairs': pairs, 'real': real, 'should_skip': should_skip, 'reported': reported,
            'correct': correct, 'wrongly_asked': wrongly_asked, 'skipped_ok': skipped_ok, 'extras': extras,
            'label_ok': label_ok, 'type_ok': type_ok, 'choice_keys': choice_keys, 'options_ok': options_ok}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--key', required=True); ap.add_argument('--form', required=True)
    ap.add_argument('--fields', required=True); ap.add_argument('--pages')
    ap.add_argument('--decisions'); ap.add_argument('--out')
    a = ap.parse_args()
    pages = {int(p) for p in a.pages.split(',')} if a.pages else None

    keys = [k for k in read_key(a.key, a.form) if not pages or k['page'] in pages]
    fields = [f for f in read_fields(a.fields) if not pages or f['page'] in pages]
    if not keys:
        sys.exit(f'No rows for {a.form} in the key.')
    accept, reject = read_decisions(a.decisions)
    s = score(keys, fields, accept, reject)
    pairs, real, should_skip, reported = s['pairs'], s['real'], s['should_skip'], s['reported']
    correct, wrongly_asked, skipped_ok, extras = s['correct'], s['wrongly_asked'], s['skipped_ok'], s['extras']
    label_ok, type_ok, choice_keys, options_ok = s['label_ok'], s['type_ok'], s['choice_keys'], s['options_ok']

    R, P, C = len(real), len(reported), len(correct)
    recall = C / R if R else 0
    precision = C / P if P else 0
    f1 = 2 * C / (P + R) if (P + R) else 0

    print(f'\n=== {a.form}  pages: {a.pages or "all"}  ===')
    print(f'Real fields to fill (key, ask = yes) : {R}')
    print(f'Reported (system would ask)          : {P}')
    print(f'Correct                              : {C}')
    print(f'Missed                               : {R - C}')
    print(f'Extra (not real)                     : {len(extras)}')
    print(f'Wrongly asked (key says skip)        : {len(wrongly_asked)} of {len(should_skip)}')
    print(f'Recall {pct(C, R)}   Precision {pct(C, P)}   F1 {100 * f1:.0f}%')
    print(f'Label accuracy {pct(len(label_ok), C)} ({len(label_ok)}/{C})   Type accuracy {pct(len(type_ok), C)} ({len(type_ok)}/{C})')
    print(f'Options accuracy {pct(len(options_ok), len(choice_keys))} ({len(options_ok)}/{len(choice_keys)} choice fields)   '
          f'Skip accuracy {pct(skipped_ok, len(should_skip))} ({skipped_ok}/{len(should_skip)})')
    print('\nNumbers for the Metrics tab -> Reported / Correct / Right label / Right type / Exact options / Correctly skipped:')
    print(f'  {P} / {C} / {len(label_ok)} / {len(type_ok)} / {len(options_ok)} / {skipped_ok}')

    review = [(k, f, s) for k, f, s in correct if s < SURE] + [(k, f, s) for k, f, s in wrongly_asked if s < SURE]
    if review:
        print('\nREVIEW (close calls, check by eye; reject wrong ones in a decisions file):')
        for k, f, s in review:
            print(f'  {k["id"]}  key "{k["label"]}"  ~  field {f["id"]} p{f["page"]} "{f["label"][:60]}"  (score {s:.2f})')
    print('\nMISSED (in the key, not found):')
    for k in real:
        if k['id'] not in pairs:
            print(f'  {k["id"]} p{k["page"]}  {k["label"]}')
    print('\nEXTRA (reported, not in the key):')
    for f in extras:
        print(f'  p{f["page"]} #{f["_n"]}  {f["label"][:70]}  [{f.get("type")}]')
    if wrongly_asked:
        print('\nWRONGLY ASKED (key says skip):')
        for k, f, s in wrongly_asked:
            print(f'  {k["id"]}  {k["label"]}')
    bad_type = [c for c in correct if c not in type_ok]
    if bad_type:
        print('\nWRONG TYPE:')
        for k, f, s in bad_type:
            print(f'  {k["label"][:45]}: key {k["type"]}, system {f.get("type")}')

    if a.out:
        with open(a.out, 'w', encoding='utf-8-sig', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['status', 'key_id', 'key_label', 'key_type', 'field_id', 'field_label', 'field_type', 'page', 'score'])
            wa = {k['id'] for k, _, _ in wrongly_asked}
            for k in keys:
                if k['id'] in pairs:
                    f, s = pairs[k['id']]
                    st = ('UNCLEAR' if k['ask'] == 'unclear' else 'WRONGLY ASKED' if k['id'] in wa
                          else 'SKIPPED OK' if k['ask'] == 'no' else 'CORRECT')
                    w.writerow([st, k['id'], k['label'], k['type'], f['id'], f['label'], f.get('type'), k['page'], round(s, 2)])
                else:
                    w.writerow(['SKIPPED OK' if k['ask'] == 'no' else 'UNCLEAR (not found)' if k['ask'] == 'unclear' else 'MISSED',
                                k['id'], k['label'], k['type'], '', '', '', k['page'], ''])
            for f in extras:
                w.writerow(['EXTRA', '', '', '', f['id'], f['label'], f.get('type'), f['page'], ''])
        print(f'\nSaved {a.out}')


if __name__ == '__main__':
    main()

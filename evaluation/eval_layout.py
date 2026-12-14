"""Subsystem 1, form reading (layout.py): fields found, labels, types, options, not-asked marks.

Two datasets:
- real forms F01-F06 against the QA answer key (gold/layout_key.csv), scored with score_form.py's
  matching (label + page; it cannot see where the answer area is drawn);
- generated forms (make_test_pdfs.py, fillable / flat / image-only) against their exact truth,
  which also checks the answer area. Generated forms only run with --slow.

Without --slow the saved <form>_fields.json files are scored (they may be from older code).
With --slow layout.analyse_form runs again on each PDF (about 1 minute per form; saved words are
reused so no OCR is needed for the real forms).
"""
import csv
import re
import tempfile
import time
from collections import Counter
from pathlib import Path

import score_form
from evaluation.common import GOLD, ROOT, count, rate, read_json, write_json

NAME = 'layout'
GENERATED_SEEDS = [(1, 9), (2, 8), (3, 10), (4, 7)]   # generated forms: (seed, field count)
IOU_OK = 0.5


def _score_counts(keys, fields):
    s = score_form.score(keys, fields)
    return {'real': len(s['real']), 'reported': len(s['reported']), 'correct': len(s['correct']),
            'label_ok': len(s['label_ok']), 'type_ok': len(s['type_ok']), 'choice': len(s['choice_keys']),
            'options_ok': len(s['options_ok']), 'should_skip': len(s['should_skip']), 'skipped_ok': s['skipped_ok'],
            'missed': [k['label'] for k in s['real'] if k['id'] not in s['pairs']],
            'extra': [f['label'] for f in s['extras']],
            'wrongly_asked': [k['label'] for k, _, _ in s['wrongly_asked']]}


def _rows(dataset, c):
    p, r, k = c['reported'], c['real'], c['correct']
    return [rate(NAME, dataset, 'recall', k, r), rate(NAME, dataset, 'precision', k, p),
            rate(NAME, dataset, 'F1', 2 * k, p + r),
            rate(NAME, dataset, 'label accuracy', c['label_ok'], k),
            rate(NAME, dataset, 'type accuracy', c['type_ok'], k),
            rate(NAME, dataset, 'options accuracy', c['options_ok'], c['choice']),
            rate(NAME, dataset, 'skip accuracy', c['skipped_ok'], c['should_skip'])]


def real_forms(slow, forms_dir, fields_dir, out_dir, only=None):
    config = read_json(GOLD / 'layout_forms.json')['forms']
    key_path = str(GOLD / 'layout_key.csv')
    with open(key_path, encoding='utf-8') as file:
        in_key = {r[0] for r in list(csv.reader(file))[1:] if r}
    rows, details, total = [], {}, Counter()
    for form_id, conf in config.items():
        if form_id not in in_key or (only and form_id not in only):
            continue
        pdf = Path(forms_dir) / conf['file']
        try:
            if slow:
                from layout import analyse_form
                words_path = pdf.with_name(f'{pdf.stem}_words.json')
                words = read_json(words_path) if words_path.exists() else None
                start = time.time()
                form = analyse_form(str(pdf), words)
                rows.append(count(NAME, form_id, 'seconds', round(time.time() - start, 1)))
                fields_path = Path(out_dir) / f'{form_id}_fields.json'
                write_json(fields_path, form)
            else:
                fields_path = Path(fields_dir or forms_dir) / f'{pdf.stem}_fields.json'
                if not fields_path.exists():
                    details[form_id] = {'error': f'no saved {fields_path.name}'}
                    continue
            pages = set(conf['pages']) if conf.get('pages') else None
            keys = [k for k in score_form.read_key(key_path, form_id) if not pages or k['page'] in pages]
            fields = [f for f in score_form.read_fields(str(fields_path)) if not pages or f['page'] in pages]
        except Exception as error:  # one broken form must not stop the others
            details[form_id] = {'error': f'{type(error).__name__}: {error}'}
            rows.append(count(NAME, form_id, 'crashed', 1, note=details[form_id]['error'][:120]))
            continue
        c = _score_counts(keys, fields)
        details[form_id] = dict(c, fields=str(fields_path.relative_to(ROOT) if fields_path.is_relative_to(ROOT)
                                              else fields_path), pages=sorted(pages) if pages else 'all')
        rows += _rows(form_id, c)
        total.update({k: v for k, v in c.items() if isinstance(v, int)})
    if total:
        rows = _rows('real forms, this code' if slow else 'real forms, SAVED fields', total) + rows
    return rows, details


def _iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _norm(text):
    return re.sub(r'[^a-z0-9]+', ' ', str(text or '').lower()).strip()


def generated_forms(out_dir):
    """Every truth field of every generated form: found (by label, or by answer area), right label,
    right answer area, right type, right options; and how many asked fields are not real."""
    from layout import analyse_form
    from make_test_pdfs import make_fillable_pdf, make_flat_pdf, make_image_pdf
    from evaluation.generated import expected_type
    rows, details = [], {}
    with tempfile.TemporaryDirectory() as tmp:
        for kind in ('fillable', 'flat', 'image'):
            c = dict(real=0, found=0, label_ok=0, area_ok=0, type_ok=0, options=0, options_ok=0,
                     reported=0, reported_real=0)
            problems = []
            for seed, n in GENERATED_SEEDS:
                path = Path(tmp) / f'{kind}{seed}.pdf'
                try:
                    if kind == 'image':
                        flat = Path(tmp) / f'src{seed}.pdf'
                        truth = make_flat_pdf(flat, seed, n)
                        make_image_pdf(flat, path)
                    else:
                        truth = (make_fillable_pdf if kind == 'fillable' else make_flat_pdf)(path, seed, n)
                    form = analyse_form(str(path))
                except Exception as error:
                    problems.append(f'seed {seed}: {type(error).__name__}: {error}')
                    continue
                page = form['form']['pages'][0]
                sx, sy = page['width_px'] / truth['page_size_pt'][0], page['height_px'] / truth['page_size_pt'][1]
                h = truth['page_size_pt'][1]
                asked = [f for f in form['fields'] if f.get('ask_user', True) is not False]
                c['reported'] += len(asked)
                used = set()
                for t in truth['fields']:
                    c['real'] += 1
                    rects = [[r[0] * sx, (h - r[3]) * sy, r[2] * sx, (h - r[1]) * sy] for r in t['rects']]
                    union = [min(r[0] for r in rects), min(r[1] for r in rects),
                             max(r[2] for r in rects), max(r[3] for r in rects)]

                    def area(f):
                        boxes = [f.get('answer_box')] + list(f.get('option_boxes') or [])
                        return max([_iou(b, r) for b in boxes if b for r in rects + [union]] or [0])
                    by_label = [f for f in asked if f['id'] not in used and _norm(f.get('label')) == _norm(t['label'])]
                    by_area = sorted((f for f in asked if f['id'] not in used and area(f) >= IOU_OK), key=area, reverse=True)
                    field = (by_label or by_area or [None])[0]
                    if field is None:
                        problems.append(f'seed {seed}: missed {t["label"]!r}')
                        continue
                    used.add(field['id'])
                    c['found'] += 1
                    c['reported_real'] += 1
                    c['label_ok'] += bool(by_label and by_label[0] is field)
                    c['area_ok'] += area(field) >= IOU_OK
                    want = expected_type(t, kind == 'fillable')
                    if field.get('type') == want:
                        c['type_ok'] += 1
                    else:
                        problems.append(f'seed {seed}: {t["label"]!r} type {field.get("type")}, expected {want}')
                    if len(t.get('options') or []) >= 2 and t['style'] != 'combo' or (kind == 'fillable' and t.get('options')):
                        c['options'] += 1
                        c['options_ok'] += [_norm(o) for o in field.get('options') or []] == [_norm(o) for o in t['options']]
            dataset = f'generated {kind}'
            rows += [rate(NAME, dataset, 'recall', c['found'], c['real']),
                     rate(NAME, dataset, 'precision', c['reported_real'], c['reported']),
                     rate(NAME, dataset, 'label accuracy', c['label_ok'], c['found']),
                     rate(NAME, dataset, 'answer area accuracy', c['area_ok'], c['found'],
                          note=f'answer box overlaps the true box by IoU >= {IOU_OK}'),
                     rate(NAME, dataset, 'type accuracy', c['type_ok'], c['found']),
                     rate(NAME, dataset, 'options accuracy', c['options_ok'], c['options'])]
            details[dataset] = dict(c, problems=problems)
    return rows, details


def evaluate(slow=False, forms_dir=None, fields_dir=None, out_dir=None, forms=None, **_):
    forms_dir = Path(forms_dir or ROOT / 'New folder')
    rows, details = real_forms(slow, forms_dir, fields_dir, out_dir, forms)
    if slow and not forms:
        more_rows, more = generated_forms(out_dir)
        rows += more_rows
        details.update(more)
    return rows, details

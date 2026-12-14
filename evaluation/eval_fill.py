"""Subsystem 2, filling (fill_form.py), on its own: it gets the true fields of generated forms
(make_test_pdfs.py), so a stage 1 mistake cannot lower its score.

For each form it fills (a) a valid answer for every field, (b) an invalid answer for every typed
field, (c) a few hard answers (a curly apostrophe, Hausa letters, a long address). Then it checks
the written PDF itself, not only fill_form's own verification:
- fillable: the value read back with pypdf;
- flat: the words pdfplumber finds inside the answer box, and an X in the chosen box only.
"""
import hashlib
import tempfile
from pathlib import Path

from evaluation.common import rate

NAME = 'fill'
SEEDS = [(1, 9), (2, 8), (3, 10), (4, 7)]
INVALID = 'not valid'
# answer -> what fill_form should do with it in a plain flat text field
HARD_ANSWERS = {'O’Brien Street, Lagos': 'filled',                   # curly apostrophe: in Windows-1252
                'Ɗanjuma Ƙabir': 'skipped',                          # not in the flat font: skipped, with a reason
                ' '.join(['No. 12 Ahmadu Bello Way, Kaduna North'] * 4): 'filled'}   # long: must fit or wrap


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _flat_fields(truth, render):
    from evaluation.generated import to_px
    fields = []
    for n, t in enumerate(truth['fields']):
        field = {'id': f'f{n}', 'label': t['label'], 'page': 1, 'type': t['type'], 'options': t.get('options', [])}
        if t['style'] in ('line', 'box', 'combo'):
            field.update(answer_box=to_px(t['rects'][0], truth, render), answer_method='box')
        else:
            boxes = [to_px(r, truth, render) for r in t['rects']]
            field.update(answer_box=boxes[0], answer_method='checkboxes', option_boxes=boxes)
        fields.append(field)
    return fields


def _flat_written(out, fields, answers, before):
    """Independent check of a flat fill: field id -> True if exactly the answer is on the page in place."""
    import pdfplumber

    from ocr import prepare_pages
    after = prepare_pages(out)[0].mean(axis=2)
    with pdfplumber.open(str(out)) as pdf:
        page = pdf.pages[0]
        words = page.extract_words()
        scale = before.shape[1] / float(page.width)
    seen = {}
    for field in fields:
        if field['id'] not in answers:
            continue
        if field['answer_method'] == 'checkboxes':
            index = field['options'].index(answers[field['id']]) if answers[field['id']] in field['options'] else -1
            marks = []
            for box in field['option_boxes']:
                x0, y0, x1, y1 = [int(round(v)) for v in box]
                inner = slice(y0 + 4, y1 - 4), slice(x0 + 4, x1 - 4)
                marks.append(((after[inner] < 128) & (before[inner] >= 128)).mean() > 0.03)
            seen[field['id']] = marks == [i == index for i in range(len(marks))]
            continue
        x0, y0, x1, y1 = field['answer_box']
        inside = [w['text'] for w in words if x0 - 2 <= w['x0'] * scale and w['x1'] * scale <= x1 + 2
                  and y0 - 2 <= w['top'] * scale and w['bottom'] * scale <= y1 + 2]
        seen[field['id']] = ' '.join(inside) == answers[field['id']]
    return seen


def _fillable_written(out, form, answers):
    from pypdf import PdfReader
    values = {k: v.get('/V') for k, v in (PdfReader(str(out)).get_fields() or {}).items()}
    seen = {}
    for field in form['fields']:
        if field['id'] not in answers:
            continue
        value = str(values.get(field['pdf_field_name']))
        if field['pdf']['field_type'] == 'Btn' and field.get('options'):
            index = field['options'].index(answers[field['id']])
            seen[field['id']] = value == '/' + field['pdf']['option_values'][index]
        else:
            seen[field['id']] = value == answers[field['id']]
    return seen


def evaluate(**_):
    from fill_form import fill_form
    from make_test_pdfs import make_fillable_pdf, make_flat_pdf
    from ocr import prepare_pages
    from pdf_input import describe_pdf
    from evaluation.generated import example_answer, fillable_form
    c = {kind: dict(valid=0, filled=0, written=0, self_ok=0, agree=0, invalid=0, refused=0, not_written=0,
                    hard=0, hard_ok=0, crashes=0, original_same=0, runs=0) for kind in ('fillable', 'flat')}
    problems = []
    with tempfile.TemporaryDirectory() as tmp:
        for kind in ('fillable', 'flat'):
            k = c[kind]
            for seed, n in SEEDS:
                path = Path(tmp) / f'{kind}{seed}.pdf'
                truth = (make_fillable_pdf if kind == 'fillable' else make_flat_pdf)(path, seed, n)
                original = _sha(path)
                if kind == 'fillable':
                    form = fillable_form(path)
                    by_name = {t['name']: t for t in truth['fields']}
                    answers = {f['id']: example_answer(by_name[f['pdf_field_name']]) for f in form['fields']}
                    fields = form['fields']
                else:
                    before = prepare_pages(path)[0]
                    fields = _flat_fields(truth, before)
                    form = {'form': {'pdf_kind': 'flat_text', 'pages': describe_pdf(path)['pages']},
                            'fields': fields, 'sections': []}
                    answers = {f['id']: example_answer(t) for f, t in zip(fields, truth['fields'])}
                typed = [f for f in fields if f.get('type') in ('number', 'date', 'email', 'phone')
                         and not f.get('options')]
                runs = [('valid', answers), ('invalid', {f['id']: INVALID for f in typed})]
                plain = next((f for f in fields if f.get('type') == 'text' and not f.get('options')), None)
                if kind == 'flat' and plain:
                    runs += [('hard', {plain['id']: text}) for text in HARD_ANSWERS]
                for run, given in runs:
                    if not given:
                        continue
                    out = Path(tmp) / f'{kind}{seed}_{run}_{len(problems)}.pdf'
                    k['runs'] += 1
                    if run == 'hard':
                        k['hard'] += 1
                    try:
                        report = {r['id']: r for r in fill_form(path, form, given, out)}
                    except Exception as error:
                        k['crashes'] += 1
                        problems.append(f'{kind} seed {seed} {run} {list(given.values())[0][:30]!r}: '
                                        f'crashed: {type(error).__name__}: {error}')
                        continue
                    k['original_same'] += _sha(path) == original
                    seen = (_fillable_written(out, form, given) if kind == 'fillable'
                            else _flat_written(out, fields, given, prepare_pages(path)[0].mean(axis=2)))
                    for fid, value in given.items():
                        entry = report.get(fid, {})
                        if run == 'valid':
                            k['valid'] += 1
                            k['filled'] += entry.get('status') == 'filled'
                            k['written'] += bool(seen.get(fid))
                            self_ok = bool(entry.get('verified')) and all(entry['verified'].values())
                            k['self_ok'] += self_ok
                            k['agree'] += self_ok == bool(seen.get(fid))
                            if not seen.get(fid):
                                problems.append(f'{kind} seed {seed}: {value!r} not found in place '
                                                f'(status {entry.get("status")}, {entry.get("reason")})')
                        elif run == 'invalid':
                            k['invalid'] += 1
                            k['refused'] += entry.get('status') == 'refused'
                            k['not_written'] += not seen.get(fid)
                        else:
                            ok = entry.get('status') == HARD_ANSWERS[value] and (
                                seen.get(fid) if HARD_ANSWERS[value] == 'filled' else not seen.get(fid))
                            k['hard_ok'] += bool(ok)
                            if not ok:
                                problems.append(f'flat seed {seed} hard answer {value[:30]!r}: status '
                                                f'{entry.get("status")} ({entry.get("reason") or entry.get("warning")}), expected '
                                                f'{HARD_ANSWERS[value]}, written in place: {seen.get(fid)}')
    rows = []
    for kind, k in c.items():
        dataset = f'generated {kind}'
        rows += [rate(NAME, dataset, 'valid answers filled', k['filled'], k['valid']),
                 rate(NAME, dataset, 'written exactly in place', k['written'], k['valid'],
                      note='checked on the written PDF, not by fill_form'),
                 rate(NAME, dataset, 'own verification agrees', k['agree'], k['valid']),
                 rate(NAME, dataset, 'invalid answers refused', k['refused'], k['invalid']),
                 rate(NAME, dataset, 'refused answers not written', k['not_written'], k['invalid']),
                 rate(NAME, dataset, 'runs without a crash', k['runs'] - k['crashes'], k['runs']),
                 rate(NAME, dataset, 'original PDF unchanged', k['original_same'], k['runs'] - k['crashes'])]
        if k['hard']:
            rows.append(rate(NAME, dataset, 'hard answers handled', k['hard_ok'], k['hard'],
                             note='curly apostrophe, Hausa letters, long address'))
    return rows, dict(c, problems=problems)

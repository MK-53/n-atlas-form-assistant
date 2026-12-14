"""Run the chain on every form in a folder and write one summary row per form.

Stage 1 always runs (layout.analyse_form). With --fill, every asked field gets a placeholder
answer that fits its type, the form is filled (fill_form) and the per-field report is counted.
With --lang, the asked fields are explained with N-ATLaS (explain.py; slow: 10-50 s per field).
Each form's JSON files go to --save-dir; the summary is a CSV, also printed as a table.
A form that fails is recorded with its error; the others go on.

The counts are what the pipeline says about itself (fields found, flagged, filled and verified).
They are not accuracy: that needs hand-checked fields per form.

Usage:  python scripts/run_corpus.py FOLDER_OR_PDF [...] [--fill] [--lang hausa]
                                     [--save-dir corpus_out] [--out corpus_summary.csv]
"""
import argparse
import csv
import re
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# A placeholder answer per type; each passes field_types.check_value for that type.
PLACEHOLDERS = {'text': 'TEST', 'unknown': 'TEST', 'number': '12', 'date': '01/02/2000',
                'email': 'test@example.com', 'phone': '08012345678', 'yes_no': 'Yes'}
COMB_PLACEHOLDER = '1234'
COLUMNS = ['form', 'pdf_kind', 'pages', 'fields', 'asked', 'flagged_fields', 'sections',
           'flagged_sections', 'types', 'notes', 'stage1_s',
           'filled', 'fill_verified', 'fill_refused', 'fill_skipped',
           'explained', 'explain_ok', 'explain_incomplete', 'explain_error', 'explain_flagged',
           'explain_flag_reasons', 'explain_s_per_field', 'error']


def placeholder(field):
    """An answer that fits the field: its first option, else one for its type."""
    if field.get('options'):
        return field['options'][0]
    if field.get('answer_method') == 'comb':
        return COMB_PLACEHOLDER
    return PLACEHOLDERS.get(field.get('type'), 'TEST')


def counted(counter):
    return '; '.join(f'{name} {count}' for name, count in counter.most_common())


def reason_kind(reason):
    """'option left in English: 'Single'' -> 'option left in English' (to count reasons)."""
    return re.split(r"[:(]", reason, maxsplit=1)[0].strip()


def run_form(pdf, args, save_dir):
    from explain import explain_fields, is_asked, write_json
    from layout import analyse_form

    row = {'form': pdf.name}
    stem = save_dir / pdf.stem
    start = time.time()
    form = analyse_form(str(pdf))
    row['stage1_s'] = round(time.time() - start, 1)
    write_json(f'{stem}_fields.json', form)
    fields, sections = form['fields'], form.get('sections') or []
    asked = [f for f in fields if is_asked(f)]
    row.update(pdf_kind=form['form'].get('pdf_kind'), pages=len(form['form'].get('pages') or []),
               fields=len(fields), asked=len(asked),
               flagged_fields=sum(bool(f.get('needs_review')) for f in fields),
               sections=len(sections), flagged_sections=sum(bool(s.get('needs_review')) for s in sections),
               types=counted(Counter(f.get('type') for f in fields)),
               notes=len(form['form'].get('notes') or []))

    if args.fill:
        from fill_form import fill_form
        answers = {f['id']: placeholder(f) for f in asked}
        write_json(f'{stem}_answers.json', answers)
        report = fill_form(str(pdf), form, answers, out_path=f'{stem}_filled.pdf')
        write_json(f'{stem}_fill_report.json', report)
        statuses = Counter(entry['status'] for entry in report)
        row.update(filled=statuses['filled'], fill_refused=statuses['refused'],
                   fill_skipped=statuses['skipped'],
                   fill_verified=sum(1 for e in report if e['status'] == 'filled' and e.get('verified')
                                     and all(e['verified'].values())))

    if args.lang:
        times = []
        result = explain_fields(form, args.lang, progress=lambda entry, seconds: times.append(seconds))
        write_json(f'{stem}_explanations_{args.lang}.json', result)
        entries = list(result['explanations'].values())
        statuses = Counter(e['status'] for e in entries)
        row.update(explained=len(entries), explain_ok=statuses['ok'],
                   explain_incomplete=statuses['incomplete'], explain_error=statuses['error'],
                   explain_flagged=sum(e['needs_review'] for e in entries),
                   explain_flag_reasons=counted(Counter(reason_kind(r) for e in entries
                                                        for r in e['review_reasons'])),
                   explain_s_per_field=round(sum(times) / len(times), 1) if times else None)
    return row


def forms_in(paths):
    for path in map(Path, paths):
        yield from sorted(path.glob('*.pdf')) if path.is_dir() else [path]


def print_table(rows, columns):
    shown = [c for c in columns if any(row.get(c) not in (None, '') for row in rows)]
    widths = {c: max(len(c), *(len(str(row.get(c, ''))) for row in rows)) for c in shown}
    print(' | '.join(c.ljust(widths[c]) for c in shown))
    print('-+-'.join('-' * widths[c] for c in shown))
    for row in rows:
        print(' | '.join(str(row.get(c, '')).ljust(widths[c]) for c in shown))


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description='Run the pipeline on every form in a folder.')
    parser.add_argument('inputs', nargs='+', help='folders of PDFs, or PDF files')
    parser.add_argument('--fill', action='store_true', help='fill each form with placeholder answers')
    parser.add_argument('--lang', help='also explain the fields in this language (slow)')
    parser.add_argument('--save-dir', default='corpus_out', help="where each form's JSON files go")
    parser.add_argument('--out', default='corpus_summary.csv')
    args = parser.parse_args()
    if args.lang:
        from explain import language_name
        language_name(args.lang)  # fail on a bad language before the slow steps
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for pdf in forms_in(args.inputs):
        print(f'== {pdf}', flush=True)
        try:
            row = run_form(pdf, args, save_dir)
        except Exception as error:  # one bad form must not stop the others
            traceback.print_exc()
            row = {'form': pdf.name, 'error': f'{type(error).__name__}: {error}'}
        rows.append(row)
        # written after every form, so a long run that is stopped keeps what it has
        with open(args.out, 'w', encoding='utf-8', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
    print()
    print_table(rows, COLUMNS)
    print(f'\nSaved {args.out}; per-form files in {save_dir}.')


if __name__ == '__main__':
    main()

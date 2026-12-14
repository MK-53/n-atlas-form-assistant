"""Turn a filled-in review sheet (.xlsx) into a review JSON that scripts/compare_explanations.py can score.

The sheet layout: a header row with '#', 'English label', '<Language> label', 'Explanation ...',
'Correct / Wrong / Awkward', 'Correction', 'Comment', then one row per explained field, in the
order of the explanations JSON it was made from. Reads .xlsx with the standard library only.

Usage:  python scripts/import_review.py REVIEW.xlsx EXPLANATIONS.json --reviewer NAME --out REVIEW.json
          [--note TEXT] [--slashes]   (--slashes: the reviewer typed '\\' for '/' in corrections)
"""
import argparse
import json
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

M = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'


def read_rows(path):
    """First sheet of an .xlsx -> list of rows, each a dict {column letter: text}."""
    book = zipfile.ZipFile(path)
    shared = []
    if 'xl/sharedStrings.xml' in book.namelist():
        shared = [''.join(t.text or '' for t in si.iter(M + 't'))
                  for si in ET.fromstring(book.read('xl/sharedStrings.xml')).findall(M + 'si')]
    rows = []
    for row in ET.fromstring(book.read('xl/worksheets/sheet1.xml')).iter(M + 'row'):
        cells = {}
        for cell in row.findall(M + 'c'):
            value = cell.find(M + 'v')
            if cell.get('t') == 's' and value is not None:
                text = shared[int(value.text)]
            elif cell.get('t') == 'inlineStr':
                text = ''.join(t.text or '' for t in cell.iter(M + 't'))
            else:
                text = value.text if value is not None else None
            if text not in (None, ''):
                cells[re.match(r'[A-Z]+', cell.get('r')).group(0)] = text
        rows.append(cells)
    return rows


def import_review(sheet, explanations, reviewer, note=None, slashes=False):
    rows = read_rows(sheet)
    header = next(i for i, r in enumerate(rows) if 'Correction' in r.values())
    columns = {text: col for col, text in rows[header].items()}
    verdict_col = next(col for text, col in columns.items() if 'wrong' in text.lower())
    label_col = columns['English label']
    entries = list(explanations['explanations'].values())
    fields = {}
    for entry, row in zip(entries, [r for r in rows[header + 1:] if r.get(label_col)]):
        if row[label_col] != entry['label']:
            sys.exit(f'row for {row[label_col]!r} does not match field {entry["label"]!r}: '
                     'the sheet was not made from this explanations JSON')
        correction = row.get(columns['Correction'])
        if correction and slashes:
            correction = correction.replace('\\', '/')
        fields[entry['id']] = {'label': entry['label'], 'reviewed_label': entry['label_translated'],
                               'reviewed_explanation': entry['explanation'],
                               'verdict': (row.get(verdict_col) or '').strip().lower() or None,
                               'correction': correction, 'comment': row.get(columns['Comment'])}
    verdicts = [f['verdict'] for f in fields.values()]
    return {'review': {'sheet': Path(sheet).name, 'explanations': explanations['form'].get('source_file'),
                       'language': explanations['form'].get('language'), 'reviewer': reviewer,
                       'note': note,
                       'counts': {v: verdicts.count(v) for v in sorted(set(verdicts), key=str)}},
            'fields': fields}


def main():
    parser = argparse.ArgumentParser(description='Review sheet (.xlsx) -> review JSON.')
    parser.add_argument('sheet')
    parser.add_argument('explanations', help='the explanations JSON the sheet was made from')
    parser.add_argument('--reviewer', required=True)
    parser.add_argument('--note')
    parser.add_argument('--slashes', action='store_true', help="corrections: read '\\' as '/'")
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    with open(args.explanations, encoding='utf-8') as file:
        explanations = json.load(file)
    review = import_review(args.sheet, explanations, args.reviewer, args.note, args.slashes)
    with open(args.out, 'w', encoding='utf-8', newline='\n') as file:
        json.dump(review, file, indent=2, ensure_ascii=False)
        file.write('\n')
    print(f"{len(review['fields'])} reviewed fields -> {args.out}: {review['review']['counts']}")


if __name__ == '__main__':
    main()

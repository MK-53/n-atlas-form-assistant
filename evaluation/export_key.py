"""Copy the "Ground truth" tab of the QA workbook to evaluation/gold/layout_key.csv.

The workbook (kept out of git, *.xlsx) stays the source of truth: the QA member edits it there,
then runs this again. Reads .xlsx with the standard library only (no openpyxl needed).

Usage:  python -m evaluation.export_key [QA_Log_....xlsx] [--out evaluation/gold/layout_key.csv]
"""
import argparse
import csv
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
M = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
R = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}'
COLUMNS = ['Form', 'Page', 'Field label', 'Sub-field', 'Type', 'Options', 'Ask user?', 'Notes']


def read_sheet(path, name):
    """One named sheet of an .xlsx -> list of rows (lists of text, '' for empty cells)."""
    book = zipfile.ZipFile(path)
    shared = []
    if 'xl/sharedStrings.xml' in book.namelist():
        shared = [''.join(t.text or '' for t in si.iter(M + 't'))
                  for si in ET.fromstring(book.read('xl/sharedStrings.xml')).findall(M + 'si')]
    targets = {r.get('Id'): r.get('Target')
               for r in ET.fromstring(book.read('xl/_rels/workbook.xml.rels'))}
    sheets = ET.fromstring(book.read('xl/workbook.xml')).find(M + 'sheets')
    sheet = next((s for s in sheets if s.get('name') == name), None)
    if sheet is None:
        sys.exit(f'{path} has no sheet named {name!r}')
    target = targets[sheet.get(R + 'id')].lstrip('/')
    target = target if target.startswith('xl/') else 'xl/' + target
    rows = []
    for row in ET.fromstring(book.read(target)).iter(M + 'row'):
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
                letters = re.match(r'[A-Z]+', cell.get('r')).group(0)
                cells[sum((ord(c) - 64) * 26 ** i for i, c in enumerate(reversed(letters))) - 1] = text
        rows.append([cells.get(i, '') for i in range(max(cells) + 1)] if cells else [])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('workbook', nargs='?', help='default: the newest QA_Log_*.xlsx in the project folder')
    parser.add_argument('--out', default=str(ROOT / 'evaluation' / 'gold' / 'layout_key.csv'))
    args = parser.parse_args()
    workbook = args.workbook or max(ROOT.glob('QA_Log_*.xlsx'), key=lambda p: p.stat().st_mtime, default=None)
    if not workbook:
        sys.exit('No QA_Log_*.xlsx found; give its path.')
    rows = [r for r in read_sheet(workbook, 'Ground truth')[1:] if r and re.fullmatch(r'F\d+', r[0].strip())]
    with open(args.out, 'w', encoding='utf-8', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)
        writer.writerows((r + [''] * len(COLUMNS))[:len(COLUMNS)] for r in rows)
    forms = sorted({r[0] for r in rows})
    print(f'{len(rows)} key rows ({", ".join(forms)}) from {Path(workbook).name} -> {args.out}')


if __name__ == '__main__':
    main()

"""Evaluate each subsystem on its own gold data, and print one table against the pass marks.

Usage (from the project folder):
  .venv\\Scripts\\python.exe -m evaluation                    fast: no ML models, about 1 minute
  .venv\\Scripts\\python.exe -m evaluation --slow             runs layout, N-ATLaS and ASR again (an hour or more)
  .venv\\Scripts\\python.exe -m evaluation fill explain       only these subsystems
  .venv\\Scripts\\python.exe -m evaluation layout --slow --forms F02 F05

Subsystems: layout, fill, explain, answers, asr (see evaluation/eval_<name>.py).
Writes evaluation/results/<run>/ (every detail, one JSON per subsystem, not in git) and adds
one line per metric to evaluation/results/history.csv (in git, to compare runs over time).
"""
import argparse
import importlib
import sys
import time
import traceback
from datetime import datetime

from evaluation.common import RESULTS, append_history, commit, count, target, verdict, write_json

SUBSYSTEMS = ['layout', 'fill', 'explain', 'answers', 'asr']
LOWER_IS_BETTER = {'accepted wrong', 'false flags', 'WER', 'CER'}


def shown(row):
    value = row['value']
    if value is None:
        return 'n/a'
    if row['hits'] is None:
        return str(value)
    return f'{100 * value:.0f}%'


def print_table(rows):
    print(f'\n{"subsystem":10} {"dataset":28} {"metric":28} {"value":>6} {"n":>9}  {"pass/goal":11} status')
    last = None
    for row in rows:
        if row['subsystem'] != last and last is not None:
            print()
        last = row['subsystem']
        n = f'{row["hits"]}/{row["total"]}' if row['hits'] is not None else ''
        mark = target(row)
        marks = f'{mark["pass"]:.0%}/{mark.get("goal", mark["pass"]):.0%}' if mark else ''
        arrow = ' (lower better)' if row['metric'] in LOWER_IS_BETTER else ''
        note = f'  {row["note"]}' if row.get('note') else ''
        print(f'{row["subsystem"]:10} {row["dataset"][:28]:28} {row["metric"][:28]:28} {shown(row):>6} {n:>9}  '
              f'{marks:11} {verdict(row)}{arrow}{note}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('subsystems', nargs='*', help=f'any of {", ".join(SUBSYSTEMS)} (default: all)')
    parser.add_argument('--slow', action='store_true',
                        help='run the ML models again (layout, N-ATLaS, ASR) instead of scoring saved outputs')
    parser.add_argument('--forms-dir', help="layout: folder with F01.pdf ... and their saved files (default 'New folder')")
    parser.add_argument('--layout-fields', help='layout: score <form>_fields.json files from this folder')
    parser.add_argument('--forms', nargs='+', help='layout: only these form ids (F01 ...)')
    parser.add_argument('--no-history', action='store_true', help='do not add this run to history.csv')
    args = parser.parse_args()
    unknown = [name for name in args.subsystems if name not in SUBSYSTEMS]
    if unknown:
        parser.error(f'unknown subsystem {", ".join(unknown)}; choose from {", ".join(SUBSYSTEMS)}')
    chosen = args.subsystems or SUBSYSTEMS

    run = datetime.now().strftime('%Y-%m-%d_%H%M')
    out_dir = RESULTS / run
    sha = commit()
    mode = 'slow' if args.slow else 'fast'
    print(f'Evaluation {run}, commit {sha}, {mode} mode: {", ".join(chosen)}')
    rows, summary = [], {'run': run, 'commit': sha, 'mode': mode, 'subsystems': {}}
    for name in chosen:
        print(f'  {name} ...', flush=True)
        start = time.time()
        try:
            module = importlib.import_module(f'evaluation.eval_{name}')
            got, details = module.evaluate(slow=args.slow, forms_dir=args.forms_dir, fields_dir=args.layout_fields,
                                           out_dir=out_dir / name, forms=args.forms)
        except Exception as error:  # one broken evaluator must not stop the others
            got = [count(name, 'evaluator', 'crashed', 1, note=f'{type(error).__name__}: {error}'[:150])]
            details = {'error': traceback.format_exc()}
        seconds = round(time.time() - start, 1)
        print(f'  {name}: {seconds} s', flush=True)
        rows += got
        write_json(out_dir / f'{name}.json', {'rows': got, 'details': details, 'seconds': seconds})
        summary['subsystems'][name] = seconds
    summary['rows'] = rows
    write_json(out_dir / 'summary.json', summary)
    if not args.no_history:
        append_history(run, sha, rows, mode)
    print_table(rows)
    failing = [r for r in rows if verdict(r) == 'FAIL']
    print(f'\n{len(rows)} metrics; {len(failing)} below their pass mark. Details: {out_dir}')
    return 1 if any(r['metric'] == 'crashed' for r in rows) else 0


if __name__ == '__main__':
    sys.exit(main())

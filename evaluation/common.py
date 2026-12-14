"""Shared pieces of the evaluation: one metric row, pass marks, the commit, the results files."""
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / 'evaluation' / 'gold'
RESULTS = ROOT / 'evaluation' / 'results'
HISTORY = RESULTS / 'history.csv'
HISTORY_COLUMNS = ['run', 'commit', 'subsystem', 'dataset', 'metric', 'value', 'hits', 'total', 'mode']
sys.path.insert(0, str(ROOT))


def read_json(path):
    with open(path, encoding='utf-8') as file:
        return json.load(file)


def write_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


TARGETS = read_json(ROOT / 'evaluation' / 'targets.json')


def rate(subsystem, dataset, metric, hits, total, note=None):
    """A share: hits of total (value None when there is nothing to count)."""
    return {'subsystem': subsystem, 'dataset': dataset, 'metric': metric,
            'value': round(hits / total, 4) if total else None, 'hits': hits, 'total': total, 'note': note}


def count(subsystem, dataset, metric, value, note=None):
    """A plain number (a count or seconds), never compared with a pass mark."""
    return {'subsystem': subsystem, 'dataset': dataset, 'metric': metric, 'value': value,
            'hits': None, 'total': None, 'note': note}


def target(row):
    return TARGETS.get(row['subsystem'], {}).get(row['metric']) if row['hits'] is not None else None


def verdict(row):
    """'pass', 'below goal' (passes, not yet the goal), 'FAIL', or '' when no pass mark is set."""
    mark = target(row)
    if not mark or row['value'] is None:
        return ''
    if row['value'] < mark['pass']:
        return 'FAIL'
    return 'pass' if row['value'] >= mark.get('goal', mark['pass']) else 'below goal'


def commit():
    try:
        sha = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        return sha + ('+changes' if dirty else '')
    except (OSError, subprocess.CalledProcessError):
        return 'unknown'


def append_history(run, sha, rows, mode):
    """One line per metric in results/history.csv (kept in git, so runs can be compared)."""
    new = not HISTORY.exists()
    HISTORY.parent.mkdir(parents=True, exist_ok=True)
    with open(HISTORY, 'a', encoding='utf-8', newline='') as file:
        writer = csv.writer(file)
        if new:
            writer.writerow(HISTORY_COLUMNS)
        for row in rows:
            writer.writerow([run, sha, row['subsystem'], row['dataset'], row['metric'], row['value'],
                             row['hits'], row['total'], mode])

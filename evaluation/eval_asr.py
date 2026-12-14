"""Subsystem 3a, speech to text (asr.py, NCAIR Whisper models): word and character error rates.

Gold: gold/asr_manifest.csv, one row per recording: audio (path from the project folder),
language (hausa / yoruba / igbo), reference (what was really said, typed by a person), source.
No recordings exist yet (README section 15): until rows are added this reports nothing.
Runs only with --slow (it loads the speech model, about 1 GB per language).

WER = word edits (substitute, insert, delete) / reference words; CER the same on characters.
Text is compared in lower case without punctuation; tone marks and hooked letters are kept,
since a lost tone mark can change a Yoruba word.
"""
import csv
import re
import time

from evaluation.common import GOLD, ROOT, count, rate

NAME = 'asr'


def _clean(text):
    return re.sub(r'\s+', ' ', re.sub(r"[^\w\s']", ' ', str(text or '').casefold())).strip()


def edits(reference, heard):
    """Levenshtein distance between two sequences."""
    previous = list(range(len(heard) + 1))
    for i, a in enumerate(reference, 1):
        current = [i]
        for j, b in enumerate(heard, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def evaluate(slow=False, **_):
    with open(GOLD / 'asr_manifest.csv', encoding='utf-8-sig', newline='') as file:
        cases = [r for r in csv.DictReader(file) if (r.get('audio') or '').strip()]
    if not cases:
        return [count(NAME, 'recordings', 'cases', 0, note='no recordings in gold/asr_manifest.csv yet')], {}
    if not slow:
        return [count(NAME, 'recordings', 'cases', len(cases), note='not run: needs --slow')], {}
    import asr
    rows, details = [], {'cases': []}
    for language in sorted({c['language'].strip().lower() for c in cases}):
        word_edits = words = char_edits = chars = 0
        audio_s = run_s = 0.0
        for case in (c for c in cases if c['language'].strip().lower() == language):
            path = ROOT / case['audio']
            audio, rate_hz = asr.read_audio(str(path))
            start = time.time()
            heard = asr.transcribe(audio, rate_hz, language)
            run_s += time.time() - start
            audio_s += len(audio) / rate_hz
            ref, hyp = _clean(case['reference']), _clean(heard)
            w = edits(ref.split(), hyp.split())
            ch = edits(ref, hyp)
            word_edits, words, char_edits, chars = word_edits + w, words + len(ref.split()), char_edits + ch, chars + len(ref)
            details['cases'].append({'audio': case['audio'], 'language': language, 'reference': case['reference'],
                                     'heard': heard, 'word_edits': w, 'words': len(ref.split())})
        rows += [rate(NAME, language, 'WER', word_edits, words),
                 rate(NAME, language, 'CER', char_edits, chars),
                 count(NAME, language, 'seconds per audio second', round(run_s / audio_s, 2) if audio_s else None)]
    return rows, details

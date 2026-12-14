"""Spoken answers (Hausa, Yoruba or Igbo) -> answers.json in English for fill_form.

For each field with ask_user: true:
  1. speech -> text in that language with NCAIR's ASR for it (asr.py), from a recording or an
     audio file;
  2. that text -> the English answer the field accepts:
     - a field with options: an option whose English value or translation (from the
       explanations JSON, when given) is said is taken directly; otherwise N-ATLaS picks the
       option by number, or says none fits;
     - digits that the ASR already wrote, for a phone or number field, are taken directly;
     - anything else: N-ATLaS turns the words into English in the field's format (a date as
       DD/MM/YYYY, a phone number as digits); names of people and places are kept as said;
  3. letters the flat fill cannot write (ƙ, ɗ, ɓ, ẹ, ọ, ṣ...) become their plain Latin letter, as
     names are written in English documents (Ɗanjuma -> Danjuma);
  4. the answer is checked with fill_form's own rules (type and options).
An answer that fails a check, was cut inside speech, or that N-ATLaS could not place, is not put
in answers.json: it is listed in the report with its reasons for a person to confirm.

Usage:
  python voice_answers.py --fields form_fields.json --lang hausa --record
         [--explanations form_explanations.json] [--save-audio audio_dir]
  python voice_answers.py --fields form_fields.json --lang hausa --audio-dir audio_dir
         (one file per field, named by its key or id: full_name.wav ...)
  then: python fill_form.py FORM.pdf --form form_fields.json --answers answers.json
  or add --fill FORM.pdf to do it in the same run.
"""
import argparse
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

from explain import field_options, is_asked, language_name, read_json, write_json

# ---- Config ----
AUDIO_TYPES = ('.wav', '.flac', '.ogg', '.mp3')
MAX_NEW_TOKENS = 120
# What N-ATLaS should write for each type; each fits field_types.check_value.
# No examples: the model copied an example date (05/03/1990) instead of the date said.
FORMAT_RULES = {
    'date': 'the date as DD/MM/YYYY in digits: day, month and year exactly as said',
    'phone': 'the phone number as digits only, no spaces or words',
    'number': 'the number in digits only',
    'email': 'the e-mail address, written as an address (with @), in lower case',
    'text': 'only the value that goes in the field, in English, as short as on a filled form: '
            'not a sentence',
    'unknown': 'only the value that goes in the field, in English, as short as on a filled form: '
               'not a sentence',
}
# Digits said one by one (phone numbers, ID numbers) are read with this list, not by the model:
# the model got 11 spoken Hausa digits wrong. English digit words are kept for code-switching.
ENGLISH_DIGITS = {'zero': '0', 'oh': '0', 'one': '1', 'two': '2', 'three': '3', 'four': '4',
                  'five': '5', 'six': '6', 'seven': '7', 'eight': '8', 'nine': '9'}
# Words are matched in plain letters without tone marks or hyphens (márùn-ún -> marunun), so each
# spelling the ASR may write is listed once. Yoruba: counting form (ẹ̀ta) and adjectival form
# (mẹ́ta). Igbo: itoolu and iteghete are both 9 (by dialect).
DIGIT_WORDS = {
    'hausa': {'sifiri': '0', 'sufuri': '0', 'sifili': '0', 'daya': '1', 'biyu': '2', 'uku': '3',
              'hudu': '4', 'biyar': '5', 'shida': '6', 'bakwai': '7', 'takwas': '8', 'tara': '9'},
    'yoruba': {'odo': '0', 'ofo': '0', 'okan': '1', 'eni': '1', 'eji': '2', 'meji': '2',
               'eta': '3', 'meta': '3', 'erin': '4', 'merin': '4', 'arun': '5', 'marun': '5',
               'marunun': '5', 'efa': '6', 'mefa': '6', 'eje': '7', 'meje': '7', 'ejo': '8',
               'mejo': '8', 'esan': '9', 'mesan': '9', 'mesanan': '9'},
    'igbo': {'efu': '0', 'otu': '1', 'ofu': '1', 'abuo': '2', 'ato': '3', 'ano': '4', 'ise': '5',
             'isii': '6', 'asaa': '7', 'asato': '8', 'itoolu': '9', 'itolu': '9', 'toolu': '9',
             'iteghete': '9', 'teghete': '9'},
}
MIN_SPOKEN_DIGITS = 4     # a shorter run of digit words is a number said in words, not digits
# The fields where Yoruba and Igbo number words become digits. Their number words are also
# everyday words once tone marks are gone (Yoruba ogun "war", ewa "beans", okan "heart"; Igbo otu
# "how", na "and"), so text fields keep the words as said.
NUMBER_FIELD_TYPES = ('date', 'number', 'phone')
REPEATED_REASON = ('the speech model may have repeated itself (the same words over and over); '
                   'check the number against what was said')
# In other fields (names, addresses), a number said as one word is part of a name and stays as said
# ("Gidan Bakwai", a place called Tara), unless it follows one of these words ("lamba goma" -> "lamba
# 10"). Two or more number words together are a number ("goma sha biyu" -> 12).
NUMBER_MARKERS = {'lamba', 'namba', 'nomba', 'number', 'no', 'num'}

# Yoruba 11-99 are single words: a unit (mọ́kàn 1 ... márùn-ún 5), then -lá (+10), or lé (plus) or
# dín (minus) and a ten written with l-: mẹ́rìnlélógún = 4 + 20 = 24, mẹ́rìndínlógún = 20 - 4 = 16.
# Ordinals (dates) start with k- for m-: kẹrìnlá = 14th. The l- tens are also listed alone, for a
# compound the ASR writes as separate words.
YORUBA_PREFIXES = (('marunun', 5), ('mokan', 1), ('marun', 5), ('merin', 4), ('meji', 2), ('meta', 3))
# The l- of láàádọ́ta (50) adds a vowel: laaadota as well as laadota.
YORUBA_L_TENS = {'logun': 20, 'logbon': 30, 'logoji': 40, 'laadota': 50, 'laaadota': 50, 'logota': 60,
                 'laadorin': 70, 'laaadorin': 70, 'logorin': 80, 'laadorun': 90, 'laaadorun': 90,
                 'laadorunun': 90, 'laaadorunun': 90, 'logorun': 100, 'logorunun': 100}
# 20 - 5 and 30 - 5 are irregular: mẹ́ẹ̀ẹ́dógún (meeedogun), also written mẹ́ẹ̀dógún.
YORUBA_SPECIAL = {'meeedogun': 15, 'meedogun': 15, 'meeedogbon': 25, 'meedogbon': 25}


def yoruba_compound(word):
    """A one-word Yoruba number from 11 to 99 (or its ordinal) -> its value, else None."""
    for form in (word, 'm' + word[1:]) if word.startswith('k') else (word,):
        if form in YORUBA_SPECIAL:
            return YORUBA_SPECIAL[form]
        for prefix, unit in YORUBA_PREFIXES:
            if not form.startswith(prefix):
                continue
            rest = form[len(prefix):]
            if rest == 'la':
                return 10 + unit
            for op, sign in (('le', 1), ('din', -1)):
                if rest.startswith(op) and rest[len(op):] in YORUBA_L_TENS:
                    return YORUBA_L_TENS[rest[len(op):]] + sign * unit
    return None


# Numbers said in words are turned into digits before the model sees them: the model read
# "dubu biyu da ashirin da hudu" (2024) as 2022. Per language:
# - units, tens: words with a value; multipliers: followed by the unit they multiply
#   ("dubu biyu" = 2000);
# - joiners: words between parts that add ("da", "sha" in goma sha biyu = 12);
# - minus: a word after which the next part is taken away (Yoruba ẹgbàá ó dín mẹ́wàá = 2000 - 10);
#   a word in reversed_after_minus takes away the part before instead (mẹ́rin dín lógún = 20 - 4);
# - compound: a function for numbers written as one word;
# - only_types: the conversion applies only to these field types (and digit boxes).
NUMBER_WORDS = {
    'hausa': {'units': {'daya': 1, 'biyu': 2, 'uku': 3, 'hudu': 4, 'biyar': 5, 'shida': 6,
                        'bakwai': 7, 'takwas': 8, 'tara': 9},
              'tens': {'goma': 10, 'ashirin': 20, 'talatin': 30, 'arbain': 40, 'hamsin': 50,
                       'sittin': 60, 'sabain': 70, 'tamanin': 80, 'casain': 90},
              'multipliers': {'dari': 100, 'dubu': 1000},
              'joiners': {'da', 'sha'}},
    # Years: ẹgbàá (2000) ó lé / ó dín ... (2024 = ẹgbàá ó lé mẹ́rìnlélógún), or ẹgbẹ̀rún (1000)
    # times a unit plus hundreds (ẹ̀ẹ́dẹ́gbẹ̀rún = 900). Dates use ordinals: ọjọ́ kẹrin = the 4th day.
    'yoruba': {'units': {'okan': 1, 'eni': 1, 'kan': 1, 'meji': 2, 'eji': 2, 'meta': 3, 'eta': 3,
                         'merin': 4, 'erin': 4, 'marun': 5, 'marunun': 5, 'arun': 5, 'mefa': 6,
                         'efa': 6, 'meje': 7, 'eje': 7, 'mejo': 8, 'ejo': 8, 'mesan': 9,
                         'mesanan': 9, 'esan': 9,
                         'kini': 1, 'kiini': 1, 'kinni': 1, 'ikini': 1, 'keji': 2, 'keta': 3,
                         'kerin': 4, 'karun': 5, 'karunun': 5, 'kefa': 6, 'keje': 7, 'kejo': 8,
                         'kesan': 9, 'kesanan': 9},
               'tens': {'ewa': 10, 'ewaa': 10, 'mewa': 10, 'mewaa': 10, 'kewa': 10, 'kewaa': 10,
                        'ogun': 20, 'ogbon': 30, 'ogoji': 40, 'aadota': 50, 'ogota': 60,
                        'aadorin': 70, 'ogorin': 80, 'aadorun': 90, 'aadorunun': 90,
                        'ogorun': 100, 'ogorunun': 100, 'igba': 200, 'oodunrun': 300,
                        'irinwo': 400, 'eedegbeta': 500, 'egbeta': 600, 'eedegberin': 700,
                        'egberin': 800, 'eedegberun': 900, 'egbaa': 2000, **YORUBA_L_TENS},
               'multipliers': {'egberun': 1000},
               'joiners': {'o', 'le'},
               'minus': {'din'},
               'reversed_after_minus': set(YORUBA_L_TENS),
               'compound': yoruba_compound,
               'only_types': NUMBER_FIELD_TYPES},
    # Tens, hundreds and thousands multiply the unit after them: iri abụọ = 20,
    # puku abụọ na iri abụọ na anọ = 2024. Dates: ụbọchị nke anọ = the 4th day; mbụ = first.
    'igbo': {'units': {'otu': 1, 'ofu': 1, 'mbu': 1, 'abuo': 2, 'ato': 3, 'ano': 4, 'ise': 5,
                       'isii': 6, 'asaa': 7, 'asato': 8, 'itoolu': 9, 'itolu': 9, 'toolu': 9,
                       'iteghete': 9, 'teghete': 9},
             'tens': {},
             'multipliers': {'iri': 10, 'nari': 100, 'puku': 1000},
             'joiners': {'na'},
             'only_types': NUMBER_FIELD_TYPES},
}
# An English answer to a text field that came back as a sentence: "I am a farmer." -> "Farmer",
# "I live in Gwale" -> "Gwale" (Hausa "Ina zaune a Gwale"). The "where I live" openings come first,
# so "I am living at" is not cut after "I am".
SENTENCE_START = re.compile(r"^((i|we|they)( am| are|'m|'re)? (live|living|stay|staying|reside|residing)|"
                            r"(he|she) (lives|stays|resides)) (in|at|on)\s+(a |an |the |his |her |my |our |their )?|"
                            r"^(i am|i'm|i work as|he is|she is|it is|it's|this is|my [\w ]{1,30}? is|"
                            r"the [\w ]{1,30}? is)\s+(a |an |the |his |her |my |their )?", re.IGNORECASE)
# Letters with no plain Latin form in Unicode decomposition (hooked letters).
PLAIN_LETTERS = str.maketrans({'ƙ': 'k', 'Ƙ': 'K', 'ɗ': 'd', 'Ɗ': 'D', 'ɓ': 'b', 'Ɓ': 'B',
                               'ƴ': 'y', 'Ƴ': 'Y', 'ŋ': 'n', 'Ŋ': 'N', 'ʼ': "'", '’': "'"})

SYSTEM_PROMPT = (
    'You turn answers that people in Nigeria gave in {language} on an official form into the '
    'English the form needs. Use only what the person said. Do not add, guess or explain anything. '
    'Keep names of people, places, streets and organisations exactly as said; do not translate '
    'them. If the answer does not fit the field, or nothing was said, reply NONE.')
USER_PROMPT = (
    'Field label: {label}\n'
    'Section: {section}\n'
    'What the person said ({language}): {transcript}\n\n'
    'Write {rule}.\n'
    'Reply in exactly this format and nothing else:\n'
    'ANSWER: <the English answer, or NONE>')
OPTION_PROMPT = (
    'Field label: {label}\n'
    'Section: {section}\n'
    'Options:\n{options}\n'
    'What the person said ({language}): {transcript}\n\n'
    'Which option did the person choose?\n'
    'Reply in exactly this format and nothing else:\n'
    'OPTION: <the option number, or NONE>')
REPLY = re.compile(r'^[\s*#>-]*(answer|option)[\s*]*[:：][\s*]*(.*)$', re.IGNORECASE)


def plain_latin(text):
    """'Ɗanjuma Ƙabir', 'Adéṣọlá' -> 'Danjuma Kabir', 'Adesola' (letters Helvetica can write)."""
    text = str(text).translate(PLAIN_LETTERS)
    text = unicodedata.normalize('NFD', text)
    return unicodedata.normalize('NFC', ''.join(c for c in text if not unicodedata.combining(c)))


def _words(text):
    return re.findall(r'\w+', plain_latin(text).casefold())


def _contains(said, phrase):
    """Every word of phrase appears in said, in order and next to each other."""
    phrase = _words(phrase)
    return bool(phrase) and any(said[i:i + len(phrase)] == phrase for i in range(len(said) - len(phrase) + 1))


def said_option(transcript, options, translations):
    """The one option whose English value or translation is said, else None (none, or several)."""
    said = _words(transcript)
    hits = {index for index, value in enumerate(options)
            if _contains(said, value) or _contains(said, translations.get(value) or '')}
    return options[hits.pop()] if len(hits) == 1 else None


def said_digits(transcript, field, language):
    """Digits for a phone, number or digit-box field, without the model:
    - digits the ASR already wrote, when they are the whole answer;
    - digits said one by one ("sifiri takwas sifiri uku ..."): the longest run of digit words or
      digits, if it has at least MIN_SPOKEN_DIGITS digits (words before it, "my number is", are
      left out)."""
    if field.get('type') not in ('phone', 'number') and field.get('answer_method') != 'comb':
        return None
    if re.fullmatch(r'[\d\s+().\-/]+', transcript.strip()) and re.search(r'\d', transcript):
        keep = r'[^\d+]' if field.get('type') == 'phone' else r'\D'
        return re.sub(keep, '', transcript)
    words = {**ENGLISH_DIGITS, **DIGIT_WORDS.get(str(language).strip().lower(), {})}
    best, run = '', ''
    for token in re.findall(r'\w+(?:-\w+)*', plain_latin(transcript).casefold()):
        token = token.replace('-', '')                 # márùn-ún -> marunun
        digit = token if token.isdigit() else words.get(token)
        run = run + digit if digit is not None else ''
        best = max(best, run, key=len)
    return best if len(best) >= MIN_SPOKEN_DIGITS else None


def expects_number(field):
    return field.get('type') in NUMBER_FIELD_TYPES or field.get('answer_method') == 'comb'


def number_words_to_digits(transcript, language, field=None):
    """Each run of number words -> its value in digits; other words unchanged.
    'ranar biyar ga Maris dubu biyu da ashirin da hudu' -> 'ranar 5 ga Maris 2024'.
    With a field, a language with only_types (Yoruba, Igbo) converts only in number fields; in the
    other fields of other languages, a lone number word stays unless it follows a NUMBER_MARKERS word."""
    grammar = NUMBER_WORDS.get(str(language).strip().lower())
    if not grammar or (field is not None and grammar.get('only_types') and not expects_number(field)):
        return transcript
    units, tens, mults, joiners = grammar['units'], grammar['tens'], grammar['multipliers'], grammar['joiners']
    minus, compound = grammar.get('minus', set()), grammar.get('compound')
    reversed_after_minus = grammar.get('reversed_after_minus', set())
    lone_words_kept = field is not None and not expects_number(field)
    # Combining marks (the tone marks of mọ́, ẹ̀) are not \w, but belong to the word.
    word_chars = r"[\w\u0300-\u036f'ʼ’]+"
    tokens = re.findall(rf"{word_chars}(?:-{word_chars})*|[^\w\s]+|\s+", transcript)
    key = lambda token: re.sub(r"['ʼ’-]", '', plain_latin(token).casefold())  # noqa: E731

    def value(word):
        found = units.get(word, tens.get(word))
        return compound(word) if found is None and compound else found

    out, i = [], 0
    while i < len(tokens):
        if value(key(tokens[i])) is None and key(tokens[i]) not in mults:
            out.append(tokens[i])
            i += 1
            continue
        # joined: a joiner or minus came since the last part. Without one, a part must be smaller
        # than the one before (dubu biyu dari biyar = 2500), or it starts a new number: Yoruba
        # oṣù kẹta ẹgbàá ... is month 3, then a year, not 2003.
        total, last, sign, joined, j, last_number, parts = 0, None, 1, False, i, i, 0
        while j < len(tokens):
            word = key(tokens[j])
            if not word.strip():                       # spaces inside the run
                j += 1
                continue
            if word in mults or value(word) is not None:
                factor, k = None, j
                if word in mults:
                    k = j + 1
                    while k < len(tokens) and not tokens[k].strip():
                        k += 1
                    factor = units.get(key(tokens[k])) if k < len(tokens) else None
                    part = mults[word] * (factor or 1)
                else:
                    part = value(word)
                if last is not None and not joined and part >= last:
                    break
                if sign < 0 and word in reversed_after_minus:   # mẹ́rin dín lógún: 20 - 4
                    total, part = total - last + (part - last), part - last
                else:
                    total += sign * part
                last, sign, joined, parts = part, 1, False, parts + (2 if factor else 1)
                last_number, j = (k, k + 1) if factor else (j, j + 1)
            elif word in minus:
                sign, joined, j = -1, True, j + 1
            elif word in joiners:
                joined, j = True, j + 1
            else:
                break
        before = next((key(t) for t in reversed(out) if re.search(r'\w', t)), '')   # 'No.' too
        if lone_words_kept and parts == 1 and before not in NUMBER_MARKERS:
            out.extend(tokens[i:last_number + 1])       # "Gidan Bakwai": a name, as said
        else:
            out.append(str(total))
        i = last_number + 1
    return ''.join(out)


def short_value(english):
    """'I am a farmer.' -> 'Farmer': a text answer that came back as a sentence."""
    value = SENTENCE_START.sub('', english.strip()).rstrip('.').strip()
    return value[:1].upper() + value[1:] if value != english.strip() else english.strip()


def parse_reply(text, kind):
    """'ANSWER: ...' / 'OPTION: 2' -> the value ('' for NONE, None when the line is missing)."""
    for line in (text or '').splitlines():
        match = REPLY.match(line)
        if match and match.group(1).lower() == kind:
            value = match.group(2).strip().strip('"').strip()
            return '' if value.upper().rstrip('.') in ('NONE', '<NONE>') else value
    return None


def answer_messages(field, transcript, language, section=None, options=None, translations=None):
    name = language_name(language)
    system = SYSTEM_PROMPT.format(language=name)
    common = dict(label=field.get('label') or '(no label)', section=section or '(none)',
                  language=name, transcript=transcript)
    if options:
        listed = '\n'.join(f'{i}. {value}' + (f' ({translations[value]})' if translations.get(value) else '')
                           for i, value in enumerate(options, 1))
        user = OPTION_PROMPT.format(options=listed, **common)
    else:
        user = USER_PROMPT.format(rule=FORMAT_RULES.get(field.get('type'), FORMAT_RULES['text']), **common)
    return [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]


def guard_repeats(field):
    """Decode this field's speech without repeated phrases? Yes for answers that are words; no for
    numbers, phone numbers and dates, where the same digit twice is a real answer."""
    return field.get('type') not in NUMBER_FIELD_TYPES


def english_answer(field, transcript, language, ask=None, section=None, explanation=None, cuts_in_speech=0,
                   repeated=False):
    """One field's transcript -> its report entry: english (or None), status ('ok', 'needs_review',
    'no_speech' or 'error'), method, reasons, and the model reply when the model was asked."""
    from fill_form import _flat_problem
    options = field_options(field)
    translations = {o['value']: o.get('translated') for o in (explanation or {}).get('options') or []}
    entry = {'id': field.get('id'), 'key': field.get('key'), 'label': field.get('label'),
             'type': field.get('type'), 'transcript': transcript, 'english': None, 'method': None,
             'status': 'needs_review', 'reasons': [], 'model_reply': None}
    if not (transcript or '').strip():
        entry.update(status='no_speech', reasons=['nothing was heard'])
        return entry
    english = said_option(transcript, options, translations) if options else said_digits(transcript, field, language)
    if english is not None:
        entry['method'] = 'option_said' if options else 'digits_said'
    else:
        if ask is None:
            from model import ask
        heard = number_words_to_digits(transcript, language, field)
        if heard != transcript:
            entry['transcript_numbers'] = heard
        messages = answer_messages(field, heard, language, section, options, translations)
        try:
            entry['model_reply'] = ask(messages, MAX_NEW_TOKENS)
        except Exception as error:  # one bad field must not stop the others
            entry.update(status='error', reasons=[f'{type(error).__name__}: {error}'])
            return entry
        entry['method'] = 'model'
        value = parse_reply(entry['model_reply'], 'option' if options else 'answer')
        if value is None:
            entry['reasons'].append('the model reply has no answer line')
        elif value == '':
            entry['reasons'].append('the model found no answer for this field in what was said')
        elif options:
            number = re.match(r'\d+', value)
            if number and 1 <= int(number.group()) <= len(options):
                english = options[int(number.group()) - 1]
            else:
                entry['reasons'].append(f'the model did not give an option number: {value!r}')
        else:
            english = short_value(value) if field.get('type') in ('text', 'unknown', None) else value
            if english != value:
                entry['model_answer'] = value
    if english is not None:
        plain = plain_latin(english).strip()
        if plain != english.strip():
            entry['plain_latin_from'] = english.strip()
        entry['english'] = plain
        problem = _flat_problem(field, plain)   # a yes_no field with no options takes Yes/No
        if problem:
            entry['reasons'].append(problem)
    if cuts_in_speech:
        entry['reasons'].append(f'the recording was cut inside speech {cuts_in_speech} time(s); a word may be missing')
    if repeated and field.get('type') in NUMBER_FIELD_TYPES:
        entry['reasons'].append(REPEATED_REASON)
    entry['status'] = 'ok' if entry['english'] and not entry['reasons'] else 'needs_review'
    return entry


def _as_form(fields):
    return read_json(fields) if isinstance(fields, (str, Path)) else fields


def audio_for(field, audio_dir):
    """The audio file for a field: named by its key or id, any of AUDIO_TYPES."""
    for name in (field.get('key'), field.get('id')):
        for suffix in AUDIO_TYPES:
            path = Path(audio_dir) / f'{name}{suffix}'
            if name and path.is_file():
                return path
    return None


def collect_answers(fields, language, hear, explanations=None, ask=None, progress=None):
    """Every asked field -> report entry. hear(field) returns asr.transcribe_detail's dict, or None
    when there is no audio for the field. Returns {'answers': {id: english}, 'report': [...]}."""
    form = _as_form(fields)
    explained = (_as_form(explanations) or {}).get('explanations', {}) if explanations else {}
    titles = {s.get('id'): s.get('title') for s in form.get('sections') or []}
    answers, report = {}, []
    for field in form.get('fields') or []:
        if not is_asked(field):
            continue
        start = time.time()
        heard = hear(field)
        if heard is None:
            report.append({'id': field['id'], 'key': field.get('key'), 'label': field.get('label'),
                           'status': 'no_audio', 'reasons': ['no recording for this field']})
            continue
        entry = english_answer(field, heard['text'], language, ask, titles.get(field.get('section')),
                               explained.get(field['id']), heard.get('cuts_in_speech', 0),
                               heard.get('repeated', False))
        entry['audio_seconds'] = heard.get('seconds')
        entry['seconds'] = round(time.time() - start, 1)
        if entry['status'] == 'ok':
            answers[field['id']] = entry['english']
        report.append(entry)
        if progress:
            progress(entry)
    return {'answers': answers, 'report': report}


def _prompt_field(field, explanation):
    print(f"\n== {field.get('label')}  [{field.get('type')}]")
    if explanation:
        if explanation.get('label_translated'):
            print(f"   {explanation['label_translated']}")
        if explanation.get('explanation'):
            print(f"   {explanation['explanation']}")
        for option in explanation.get('options') or []:
            print(f"   - {option.get('translated') or option['value']} ({option['value']})")
    print('   Speak now (it stops when you stop; say nothing for 10 s to skip)...', flush=True)


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description='Spoken answers -> answers.json in English.')
    parser.add_argument('--fields', required=True, help='form_fields.json from layout.py')
    parser.add_argument('--lang', required=True, help='language spoken (hausa, yoruba or igbo)')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--record', action='store_true', help='ask each field and record from the microphone')
    source.add_argument('--audio-dir', help='one audio file per field, named by its key or id')
    parser.add_argument('--explanations', help='form_explanations.json: read out in --record mode, '
                                               'and its option translations are matched')
    parser.add_argument('--save-audio', help='--record: save each recording here as <key>.wav')
    parser.add_argument('--out', default='answers.json')
    parser.add_argument('--report', default='answers_report.json')
    parser.add_argument('--fill', metavar='FORM_PDF', help='then fill this PDF with the answers')
    parser.add_argument('--no-denoise', action='store_true',
                        help='do not take steady background noise out before transcribing (it is by default)')
    args = parser.parse_args()
    language_name(args.lang)
    import asr
    asr.config(args.lang)     # a language with no speech model stops here, before any recording
    form = read_json(args.fields)
    explained = read_json(args.explanations).get('explanations', {}) if args.explanations else {}

    def options(field):
        return dict(guard_repeats=guard_repeats(field), denoise=False if args.no_denoise else None)

    def hear(field):
        if args.audio_dir:
            path = audio_for(field, args.audio_dir)
            return asr.transcribe_detail(*asr.read_audio(path), language=args.lang, **options(field)) if path else None
        _prompt_field(field, explained.get(field['id']))
        audio = asr.record_answer()
        if args.save_audio and len(audio):
            import soundfile
            Path(args.save_audio).mkdir(parents=True, exist_ok=True)
            soundfile.write(str(Path(args.save_audio) / f"{field.get('key') or field['id']}.wav"), audio, asr.SAMPLE_RATE)
        return asr.transcribe_detail(audio, language=args.lang, **options(field))

    def progress(entry):
        english = entry['english'] if entry['english'] is not None else '-'
        print(f"   heard: {entry['transcript'] or '(nothing)'}\n   English: {english}  "
              f"[{entry['status']}{': ' + '; '.join(entry['reasons']) if entry['reasons'] else ''}]  "
              f"({entry['seconds']}s)", flush=True)

    result = collect_answers(form, args.lang, hear, args.explanations, progress=progress)
    write_json(args.out, result['answers'])
    write_json(args.report, result['report'])
    statuses = [e['status'] for e in result['report']]
    print(f"\n{len(result['answers'])} answers saved to {args.out}; "
          + ', '.join(f'{statuses.count(s)} {s}' for s in ('ok', 'needs_review', 'no_speech', 'no_audio', 'error')
                      if s in statuses)
          + f'. Details: {args.report}')
    if args.fill:
        from fill_form import fill_form, filled_path
        report = fill_form(args.fill, form, result['answers'])
        filled = sum(e['status'] == 'filled' for e in report)
        print(f'filled {filled} fields -> {filled_path(args.fill)}')


if __name__ == '__main__':
    main()

"""Stage 4: translate each field's label and explain the field in the user's language with N-ATLaS.

The model sees only what form_fields.json already holds: label, type, options, section and the
form's file name, plus the rule fill_form applies to that type (no glossary, no retrieval). Only
fields with ask_user: true are explained. Generic checks on each reply (label or option left in
English, too long, formats or examples not in the field data, polite instead of informal address) set needs_review
and list review_reasons; they do not judge whether the translation is right. A reply flagged for
such a content problem is asked for once more with the problems named, and the second reply is
kept only if it has fewer problems (retried, retry_kept, first_reply, second_reply and their
review reasons record what happened). Two checks look across the form: the template's <...>
brackets copied into a reply, and one translation given for several different English labels.
A back-translation check sends the translated label and options back to English in a call that
does not see the English, and flags a part whose meaning words did not come back (back_translation).
A section that stage 1 flagged needs_review is not shown to the model (the model takes the
section title as the topic, so a false heading such as "Year" would replace the label);
section_withheld records its title.
Output: form_explanations.json, keyed by field id like form_fields.json. Filling stays in English:
each option keeps its English value next to its translation. Every entry is unreviewed model
output until a fluent speaker has checked it.

Usage:  python explain.py FORM.pdf --lang hausa [--fields form_fields.json] [--out form_explanations.json]
        (without --fields the form is analysed first, as layout.py does)
"""
import argparse
import json
import re
import sys
import textwrap
import time
import unicodedata
from pathlib import Path

from field_types import PHONE_DIGITS

# ---- Config ----
# Per language: how to address the reader (informally, as one person: the owner's decision of
# 9 Nov), the polite or plural "you" words that should not be used (checked in the reply), the
# words that introduce an example ("for example"), and fixed phrases in which one of those words
# means something else (left out before both checks). Words are compared without combining tone
# marks (ẹ̀ is checked as ẹ).
LANGUAGES = {
    'hausa': {'name': 'Hausa',
              'address': 'Address the reader informally, as one person: use "ka"; never the polite "ku".',
              'formal': ['ku', 'kuna', 'kun', 'kuke', 'kuka', 'naku'],
              'example_words': ['misali', 'kamar'],
              # kamar yadda "as" (not "such as")
              'fixed_phrases': ['kamar yadda']},
    'yoruba': {'name': 'Yoruba',
               'address': 'Address the reader informally, as one person: use "o", "ìwọ" and "rẹ"; '
                          'never the polite "ẹ" or "yín".',
               'formal': ['ẹ', 'yín', 'yin'],
               'example_words': ['àpẹẹrẹ', 'apeere'], 'fixed_phrases': []},
    'igbo': {'name': 'Igbo',
             'address': 'Address the reader informally, as one person: use "gị" and "ị"; never "unu".',
             'formal': ['unu', 'ụnụ'],
             'example_words': ['ọmụmaatụ', 'omumaatu'], 'fixed_phrases': []},
}
REVIEW_STATUS = 'unreviewed_model_output'
MAX_NEW_TOKENS = 300
MAX_SENTENCES = 2          # an explanation longer than this is flagged (the prompt asks for one)
# A yes/no field with no printed options still takes these words (fill_form accepts them).
YES_NO_OPTIONS = ['Yes', 'No']
TYPE_TEXT = {'text': 'text', 'number': 'a number', 'date': 'a date', 'email': 'an e-mail address',
             'phone': 'a phone number', 'yes_no': 'yes or no', 'choice': 'one of the options',
             'unknown': 'not known (any text)'}
# What fill_form accepts for each type (field_types.check_value; options are checked by fill_form).
ANSWER_RULES = {
    'text': 'any text',
    'unknown': 'any text',
    'number': 'a number in digits (a decimal point, thousands commas or a % sign are allowed)',
    'date': 'a date: day, month and year in any common order, with numbers or the month name',
    'email': 'an e-mail address (it contains @)',
    'phone': f'a phone number with {PHONE_DIGITS[0]} to {PHONE_DIGITS[1]} digits',
    'yes_no': 'yes or no',
    'choice': 'exactly one of the options',
}
MULTIPLE_RULE = 'one or more of the options'
EXAMPLE_WORDS = ['e.g.', 'for example', 'for instance', 'such as']   # English, in any language's reply
# English words that do not change what a label asks: "Name in Full" and "Full name" are one label
# in the same-translation check. "and"/"or" are kept ("Name or Number" is not "Name and Number").
LABEL_SMALL_WORDS = {'a', 'an', 'the', 'of', 'in', 'on', 'at', 'for', 'to', 'by', 'your', 's'}
# Placeholders such as YYYY-MM-DD or dd/mm/yyyy, alone or joined.
FORMAT_TOKEN = re.compile(r'\b(?:YYYY|YY|MM|DD|yyyy|yy|mm|dd)(?:\s*[-/.]\s*(?:YYYY|YY|MM|DD|yyyy|yy|mm|dd))+\b'
                          r'|\bYYYY\b|\byyyy\b')
# The reply format's placeholders are written <like this>; a reply that keeps them copied the template.
TEMPLATE_BRACKETS = re.compile(r'[<>]')
QUOTED = re.compile(r'"([^"]+)"|“([^”]+)”|«([^»]+)»')
# A flagged reply is asked for once more, with what the checks found; these reasons are not
# content problems, so asking again does not help.
NOT_RETRIED = ('no reply from the model', 'the reply is missing a part')
# Asking again samples instead of decoding greedily: greedy, the model gave the same reply word for
# word (Ward/Village/Town left in English). A fixed seed keeps it repeatable on one machine. On AFAN
# Hausa (10 Nov, 17 flagged first replies) the retry had fewer problems in 4 cases greedy, 6-7 at
# 0.3, 9-11 at 0.6 (seeds 0 and 1). The retry is kept only when it has fewer problems.
RETRY_SAMPLING = {'temperature': 0.6, 'seed': 0}
RETRY_PROMPT = (
    'Your reply has these problems: {problems}. Reply again in {language}, in exactly the same '
    'format, and fix them: translate every word of the label into {language}, do not add formats, '
    'examples or quoted text, and keep the explanation to one short sentence. {address}')

SYSTEM_PROMPT = (
    'You help people in Nigeria fill in official forms. You translate form field labels into '
    '{language} and explain in {language} what to write in each field. Use only the field '
    'information you are given. Do not invent requirements, rules, documents or formats that are '
    'not in it. Do not add formats, examples, sample answers or lists of details that the label '
    'does not name. Translate every word of the label into {language}; do not copy the English '
    'label. If the label is unclear, say so in one short sentence. {address} '
    'Keep every answer short.')
USER_PROMPT = (
    'Form: {form}\n'
    'Section: {section}\n'
    'Field label (English): {label}\n'
    'Answer type: {type}\n'
    'The form accepts: {rule}\n'
    '{options}\n\n'
    'Reply in {language}, in exactly this format and nothing else:\n'
    'LABEL: <the field label in {language}>\n'
    'EXPLANATION: <one short sentence in {language}: what to write in this field>'
    '{option_lines}')

# Back-translation: the translated label and options go back to English in a separate call that
# never sees the English original, so a changed meaning (Widowed -> "child") shows up.
# Without the request in the user message, N-ATLaS often sent the lines back untranslated.
BACK_SYSTEM_PROMPT = 'You translate {language} into English. Reply in English only.'
BACK_USER_PROMPT = 'Translate from {language} into English. Keep the "LABEL:" and "OPTION n:" prefixes.\n\n{lines}'
BACK_MAX_NEW_TOKENS = 120
# Comparing the English with what came back: words that carry no meaning of their own here, and
# English words that name the same thing on a form (the back-translation picks its own words).
BACK_SMALL_WORDS = {'and', 'or', 'is', 'are', 'be', 'you', 'please', 'write', 'enter', 'here', 'with',
                    'from', 'its', 'their', 'his', 'her', 'my', 'our', 'this', 'that', 'what', 'which',
                    'if', 'any', 'all', 'do', 'does', 'have', 'has', 'ever', 'how', 'when', 'where'}
BACK_SAME = {'gender': 'sex', 'telephone': 'phone', 'mobile': 'phone', 'gsm': 'phone',
             'job': 'occupation', 'work': 'occupation', 'profession': 'occupation',
             'employment': 'occupation', 'residence': 'address', 'residential': 'address',
             'no': 'number', 'num': 'number', 'born': 'birth', 'birthday': 'date birth', 'dob': 'date birth',
             'details': 'information', 'info': 'information', 'particulars': 'information',
             'kin': 'relative', 'family': 'relative', 'relation': 'relative',
             'closest': 'next', 'nearest': 'next', 'close': 'next',
             'woman': 'female', 'women': 'female', 'man': 'male', 'men': 'male',
             'lastname': 'surname', 'last': 'surname', 'complete': 'full', 'whole': 'full',
             'position': 'rank', 'group': 'association', 'union': 'association', 'organization': 'association', 'organisation': 'association', 'product': 'commodity', 'goods': 'commodity',
             'educated': 'literate', 'education': 'literate', 'uneducated': 'illiterate',
             'illiteracy': 'illiterate', 'identification': 'id', 'identity': 'id',
             'animals': 'livestock', 'animal': 'livestock', 'years': 'age', 'marriage': 'marital',
             'choice': 'choose', 'select': 'choose', 'option': 'choose', 'check': 'choose'}
# More than this share of the English meaning words must come back, so a two-word label needs both.
BACK_MIN_SHARE = 0.5
# Letters that English labels never use: a reply with them was not (fully) translated. Hausa hooks,
# Yoruba and Igbo dots, and tone marks, as one letter or as a combining accent (Ìlú, ẹ̀).
NOT_ENGLISH = re.compile('[ƙɗɓƴẹọṣụịṅàáèéìíòóùúǹńḿ̀-ͯ]', re.IGNORECASE)

# 'LABEL: ...', '**Explanation:** ...', 'Option 2: ...' (the model sometimes adds markdown).
REPLY_LINE = re.compile(r'^[\s*#>-]*(label|explanation|option\s*(\d+))[\s*]*[:：][\s*]*(.*)$',
                        re.IGNORECASE)
# Any 'keyword: value' line, for a reply whose keywords were translated (a short keyword of
# letters, maybe with a number, then the value).
_KEY_CHAR = '(?:[^\\W_]|[̀-ͯ])'      # \w misses combining accents (ÌTÚMỌ̀)
KEYED_LINE = re.compile(rf'^[\s*#>-]*[^\W\d_]{_KEY_CHAR}*(?:[ \t]+{_KEY_CHAR}+){{0,2}}[\s*]*[:：][\s*]*(.+)$')


def _as_form(fields):
    """form_fields.json object, its path, or a bare fields list -> {'form', 'sections', 'fields'}."""
    if isinstance(fields, (str, Path)):
        fields = read_json(fields)
    if isinstance(fields, dict):
        return fields
    return {'form': {}, 'sections': [], 'fields': list(fields)}


def language_config(language):
    """'hausa' or 'Hausa' -> its LANGUAGES entry."""
    config = LANGUAGES.get(str(language).strip().lower())
    if config is None:
        raise ValueError(f'unknown language {language!r}; use one of {", ".join(LANGUAGES)}')
    return config


def language_name(language):
    return language_config(language)['name']


def answer_rule(field):
    """What fill_form accepts for this field, in words (from the type, options and max length)."""
    rule = MULTIPLE_RULE if field.get('multiple') else ANSWER_RULES.get(field.get('type'), 'any text')
    max_length = (field.get('pdf') or {}).get('max_length')
    if max_length:
        rule += f'; at most {max_length} characters'
    return rule


def is_asked(field):
    return field.get('ask_user') is True and not field.get('hidden')


def skip_reason(field):
    if field.get('skip_reason'):
        return field['skip_reason']
    if field.get('hidden'):
        return 'hidden field'
    return 'ask_user is not true'


def field_options(field):
    if field.get('type') == 'yes_no' and not field.get('options'):
        return list(YES_NO_OPTIONS)
    if field.get('type') in ('choice', 'yes_no'):
        return list(field.get('options') or [])
    return []


def build_messages(field, section, form_name, language):
    """The fixed prompt for one field (language: 'hausa' or its display name 'Hausa')."""
    config = language_config(language)
    language = config['name']
    options = field_options(field)
    kind = TYPE_TEXT.get(field.get('type'), TYPE_TEXT['unknown'])
    if field.get('multiple'):
        kind = 'one or more of the options'
    if options:
        listed = 'Options (English):\n' + '\n'.join(f'{i}. {o}' for i, o in enumerate(options, 1))
    else:
        listed = 'Options: none'
    option_lines = ''.join(f'\nOPTION {i}: <"{o}" in {language}>' for i, o in enumerate(options, 1))
    user = USER_PROMPT.format(form=form_name or '(unknown)', section=section or '(none)',
                              label=field.get('label') or '(no label was found for this field)',
                              type=kind, rule=answer_rule(field), options=listed,
                              language=language, option_lines=option_lines)
    system = SYSTEM_PROMPT.format(language=language, address=config['address'])
    return [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]


def _words(text):
    return re.findall(r'\w+', str(text or '').casefold())


def _without_fixed_phrases(text, config):
    """text, casefolded, with the language's fixed phrases blanked out."""
    text = str(text or '').casefold()
    for phrase in config['fixed_phrases']:
        text = re.sub(rf'(?<!\w){re.escape(phrase.casefold())}(?!\w)', ' ', text)
    return text


def _label_key(label):
    """What an English label asks, ignoring word order and small words."""
    return frozenset(w for w in _words(label) if w not in LABEL_SMALL_WORDS)


def _sentences(text):
    """Sentences in an explanation; quoted text does not end one ('"Rajistar No."')."""
    text = QUOTED.sub('""', text or '')
    return [s for s in re.split(r'(?<=[.!?])\s+', text.strip()) if re.search(r'\w', s)]


def _not_latin(text):
    """Letters of another script in a reply ('' if none). Hausa, Yoruba and Igbo are written here in
    Latin letters (ƙ, ɗ, ẹ, ọ, ṣ, ụ are Latin); a sampled retry once wrote an Arabic letter (سaura).
    Modifier letters such as ʼ are not counted."""
    found = []
    for char in text:
        if char.isalpha() and unicodedata.category(char) != 'Lm' \
                and not unicodedata.name(char, '').startswith('LATIN') and char not in found:
            found.append(char)
    return ''.join(found)


def review_reasons(entry, field, section, language):
    """Generic checks on one reply -> reasons a person should look at it ([] = nothing found).
    They need no knowledge of the language beyond its LANGUAGES entry."""
    config = language_config(language)
    reasons = []
    if entry['status'] == 'error':
        return ['no reply from the model']
    if entry['status'] == 'incomplete':
        reasons.append('the reply is missing a part')
    label, translated = field.get('label'), entry['label_translated']
    if label and translated and set(_words(translated)) <= set(_words(label)):
        reasons.append('label left in English')
    for option in entry['options']:
        if re.search(r'[^\W\d_]', option['value']) and option['translated'] \
                and _words(option['translated']) == _words(option['value']):
            reasons.append(f"option left in English: {option['value']!r}")
    explanation = entry['explanation'] or ''
    if len(_sentences(explanation)) > MAX_SENTENCES:
        reasons.append(f'explanation has more than {MAX_SENTENCES} sentences')
    # Formats and examples: anything in the explanation that is not in the field data.
    known = ' '.join(str(t) for t in [label, translated, section, *field_options(field),
                                      *[o['translated'] for o in entry['options']]] if t)
    if FORMAT_TOKEN.search(explanation) and not FORMAT_TOKEN.search(known):
        reasons.append(f'gives a format not in the field data: {FORMAT_TOKEN.search(explanation).group(0)!r}')
    folded = _without_fixed_phrases(explanation, config)
    for word in EXAMPLE_WORDS + config['example_words']:
        if re.search(rf'(?<!\w){re.escape(word.casefold())}(?!\w)', folded):
            reasons.append(f'gives an example ({word!r})')
            break
    known_words = set(_words(known))
    for match in QUOTED.finditer(explanation):
        quoted = next(g for g in match.groups() if g)
        if not set(_words(quoted)) <= known_words:
            reasons.append(f'quotes text not in the field data: {quoted!r}')
    replied = [translated, explanation, *[o['translated'] for o in entry['options']]]
    foreign = _not_latin(' '.join(t for t in replied if t))
    if foreign:
        reasons.append(f"letters from another script: {foreign!r}")
    if any(TEMPLATE_BRACKETS.search(t or '') for t in replied):
        reasons.append("copies the reply template's <...> brackets")
    numbers = [n for n in re.findall(r'\d+', explanation) if n not in known_words and len(n) >= 2]
    if numbers:
        reasons.append(f'gives numbers not in the field data: {", ".join(numbers)}')
    # Label and explanation separately, so a reply that fixes one of them counts as better.
    formal = sorted(set(_words(_without_fixed_phrases(translated, config))) & set(config['formal']))
    if formal:
        reasons.append(f'polite address in the label, not informal ({", ".join(formal)})')
    formal = sorted(set(_words(_without_fixed_phrases(explanation, config))) & set(config['formal']))
    if formal:
        reasons.append(f'polite address, not informal ({", ".join(formal)})')
    return reasons


def same_translation_reasons(explanations):
    """One translated label given for several different English labels -> {field id: reason}.
    Two fields that ask different things should not read the same to the user (a false section
    title, for one, can turn several labels into the same word). Labels with the same words apart
    from order and small words ("Name in Full", "Full name") count as one label."""
    groups = {}
    for entry in explanations.values():
        if entry['label_translated'] and entry['label']:
            groups.setdefault(tuple(_words(entry['label_translated'])), []).append(entry)
    reasons = {}
    for entries in groups.values():
        labels = {}
        for e in entries:
            labels.setdefault(_label_key(e['label']), e['label'])   # the first spelling of each
        if len(labels) < 2:
            continue
        for entry in entries:
            others = [label for key, label in labels.items() if key != _label_key(entry['label'])]
            reasons[entry['id']] = ('same translation as for other labels: '
                                    + ', '.join(repr(label) for label in others))
    return reasons


def parse_reply(text, option_count):
    """Model reply -> (label, explanation, [option translations]); missing parts are None."""
    label, explanation, options = None, None, [None] * option_count
    current = None
    for line in (text or '').splitlines():
        match = REPLY_LINE.match(line)
        if match:
            name, number, value = match.group(1).lower(), match.group(2), match.group(3).strip()
            if name == 'label':
                label, current = value or label, 'label'
            elif name == 'explanation':
                explanation, current = value, 'explanation'
            elif number and 1 <= int(number) <= option_count:
                options[int(number) - 1], current = value or None, None
            else:
                current = None
        elif current == 'explanation' and line.strip():
            # an explanation the model wrapped over several lines
            explanation = f'{explanation} {line.strip()}'.strip()
    if label is None and explanation is None:
        return _parse_by_order(text, option_count)
    return label or None, explanation or None, options


def _parse_by_order(text, option_count):
    """The model sometimes translates the format's keywords too ('Àkọlé: …', 'Àlàyé: …' for
    LABEL and EXPLANATION). Then the 'keyword: value' lines are read in their order: the label,
    the explanation, then the options. At least two such lines are needed."""
    keyed, rest = [], []
    for line in (text or '').splitlines():
        match = KEYED_LINE.match(line)
        if match:
            keyed.append(match.group(1).strip())
        elif keyed and len(keyed) == 2 and line.strip():
            rest.append(line.strip())          # the explanation wrapped over several lines
    if len(keyed) < 2:
        return None, None, [None] * option_count
    explanation = ' '.join([keyed[1]] + rest)
    options = (keyed[2:2 + option_count] + [None] * option_count)[:option_count]
    return keyed[0] or None, explanation or None, options


def back_translate(entry, language, ask):
    """The entry's translated label and options in English, from a call that does not see the
    English -> (label, [option or None]). Parts with no translation are sent as nothing."""
    lines = [f"LABEL: {entry['label_translated']}"] if entry['label_translated'] else []
    numbered = [(i, o['translated']) for i, o in enumerate(entry['options'], 1) if o['translated']]
    lines += [f'OPTION {i}: {text}' for i, text in numbered]
    if not lines:
        return None, [None] * len(entry['options'])
    name = language_name(language)
    messages = [{'role': 'system', 'content': BACK_SYSTEM_PROMPT.format(language=name)},
                {'role': 'user', 'content': BACK_USER_PROMPT.format(language=name, lines='\n'.join(lines))}]
    label, _, options = parse_reply(ask(messages, BACK_MAX_NEW_TOKENS), len(entry['options']))
    return (label if entry['label_translated'] else None), options


def _meaning(text):
    """English meaning words of a label, as rough stems: 'Widowed' and 'widow' are one word."""
    stems = set()
    text = re.sub(r'(?i)\be[\s-]?mail', 'email', str(text or ''))
    for found in _words(text):
        single = found[:-1] if len(found) > 3 and found.endswith('s') and not found.endswith('ss') else found
        for word in BACK_SAME.get(found, BACK_SAME.get(single, single)).split():
            if word in LABEL_SMALL_WORDS or word in BACK_SMALL_WORDS or word.isdigit():
                continue
            stems.add(word[:4] if len(word) >= 4 else word)    # 'widowed' and 'widow' -> 'wido'
    return stems


def same_meaning(english, back, local=''):
    """Did the English meaning come back? True, False, or None when it cannot be told: the reply
    was not translated (the same words as `local`, the translation sent, or letters English never
    uses), or there are no meaning words to compare. Words of `local` left untranslated in the
    reply may stand for meaning words that did not come back: they could not be checked."""
    if not back or (local and _words(local) == _words(back)) or NOT_ENGLISH.search(back):
        return None
    wanted, found = _meaning(english), _meaning(back)
    if not wanted or not found:
        return None
    untranslated = (set(_words(back)) & set(_words(local))) - set(_words(english))
    kept = len(wanted & found) + min(len(untranslated), len(wanted - found))
    return kept / len(wanted) > BACK_MIN_SHARE


def back_translation_reasons(entry, back_label, back_options):
    """Parts whose back-translation lost the English meaning -> review reasons."""
    reasons = []
    if entry['label_translated'] and same_meaning(entry['label'], back_label, entry['label_translated']) is False:
        reasons.append(f'back-translation differs: the label came back as {back_label!r}')
    for option, back in zip(entry['options'], back_options):
        if option['translated'] and re.search(r'[^\W\d_]', option['value']) \
                and same_meaning(option['value'], back, option['translated']) is False:
            reasons.append(f"back-translation differs: option {option['value']!r} came back as {back!r}")
    return reasons


def reason_retried(reason):
    """Content problems are worth one more try; a failed call or a missing part is not."""
    return not reason.startswith(NOT_RETRIED)


def _use_reply(entry, reply):
    """Fill entry from one model reply (label, explanation, option translations, status)."""
    label, explanation, translated = parse_reply(reply, len(entry['options']))
    entry['model_reply'] = reply
    entry['label_translated'], entry['explanation'] = label, explanation
    for option, text in zip(entry['options'], translated):
        option['translated'] = text
    entry['status'] = 'ok' if label and explanation and all(translated) else 'incomplete'


def _ask_again(entry, field, section, language, messages, ask):
    """Ask once more, telling the model what the checks found. The second reply is kept only
    when it has fewer problems; otherwise the first stays. Either way the first is recorded."""
    first = {k: (v if k != 'options' else [dict(o) for o in v]) for k, v in entry.items()}
    retry = messages + [{'role': 'assistant', 'content': entry['model_reply']},
                        {'role': 'user', 'content': RETRY_PROMPT.format(
                            problems='; '.join(entry['review_reasons']),
                            language=language_name(language),
                            address=language_config(language)['address'])}]
    entry['retried'], entry['retry_sampling'] = True, dict(RETRY_SAMPLING)
    entry['first_reply'], entry['first_review_reasons'] = first['model_reply'], first['review_reasons']
    try:
        _use_reply(entry, ask(retry, MAX_NEW_TOKENS, **RETRY_SAMPLING))
        entry['review_reasons'] = review_reasons(entry, field, section, language)
        entry['second_reply'], entry['second_review_reasons'] = entry['model_reply'], entry['review_reasons']
    except Exception as error:
        entry['retry_error'] = f'{type(error).__name__}: {error}'
        print(f'WARNING: field {field.get("id")!r}: asking again failed: {entry["retry_error"]}',
              file=sys.stderr)
        entry['review_reasons'] = first['review_reasons'] + ['asking again failed']
    if len(entry['review_reasons']) >= len(first['review_reasons']):
        for key in ('model_reply', 'label_translated', 'explanation', 'options', 'status'):
            entry[key] = first[key]
        entry['review_reasons'] = first['review_reasons']
        entry['retry_kept'] = 'first'
    else:
        entry['retry_kept'] = 'second'


def _explain_field(field, sections, form_name, language, ask, back_check):
    """One asked field -> its explanation entry (never raises; a failure is recorded in it)."""
    options = field_options(field)
    found = sections.get(field.get('section')) or {}
    withheld = found.get('title') if found.get('needs_review') else None
    section = None if withheld else found.get('title')
    entry = {'id': field.get('id'), 'key': field.get('key'), 'label': field.get('label'),
             'type': field.get('type'), 'section': section, 'section_withheld': withheld,
             'label_translated': None,
             'explanation': None,
             'options': [{'value': o, 'translated': None} for o in options],
             'status': 'error', 'error': None, 'needs_review': True, 'review_reasons': [],
             'model_reply': None, 'retried': False, 'retry_sampling': None, 'retry_kept': None, 'retry_error': None,
             'first_reply': None, 'first_review_reasons': [], 'second_reply': None,
             'second_review_reasons': [], 'back_translation': None, 'back_error': None,
             'review_status': REVIEW_STATUS}
    messages = build_messages(field, section, form_name, language_name(language))
    try:
        _use_reply(entry, ask(messages, MAX_NEW_TOKENS))
    except Exception as error:  # one bad field must not stop the others
        entry['error'] = f'{type(error).__name__}: {error}'
        print(f'WARNING: field {field.get("id")!r} failed: {entry["error"]}', file=sys.stderr)
    entry['review_reasons'] = review_reasons(entry, field, section, language)
    if any(reason_retried(r) for r in entry['review_reasons']):
        _ask_again(entry, field, section, language, messages, ask)
    if back_check and entry['status'] != 'error':
        try:
            back_label, back_options = back_translate(entry, language, ask)
            entry['back_translation'] = {'label': back_label, 'options': back_options}
            entry['review_reasons'] += back_translation_reasons(entry, back_label, back_options)
        except Exception as error:   # the explanation stands; only this check is missing
            entry['back_error'] = f'{type(error).__name__}: {error}'
            print(f'WARNING: field {field.get("id")!r}: back-translation failed: {entry["back_error"]}',
                  file=sys.stderr)
    entry['needs_review'] = bool(entry['review_reasons'])
    return entry


def explain_fields(fields, language, ask=None, progress=None, back_check=True, pick=None, done=None,
                   stop=None):
    """Explain every asked field of a form in `language` ('hausa', 'yoruba' or 'igbo').
    back_check: translate each label and its options back to English in a second call and flag
    those whose meaning changed (one more model call per field).

    fields: form_fields.json object, its path, or the fields list. ask(messages, max_new_tokens)
    defaults to model.ask (N-ATLaS). A failing field is logged and recorded; the rest go on.
    progress(entry, seconds) is called after each field. Returns the form_explanations.json object;
    form.complete is False when stop ended it early.

    For the UI, which shows each question as soon as it is explained:
    pick(waiting) -> the field to explain next, of the asked fields not done yet (default: the
    first, in form order); done: {field id: entry} explained before (kept, not asked again);
    stop() -> True ends it before the next field.
    """
    form = _as_form(fields)
    name = language_name(language)
    if ask is None:
        from model import ask, model_path
        model_name = model_path().name
    else:
        model_name = getattr(ask, '__name__', 'custom')
    sections = {s.get('id'): s for s in form.get('sections') or []}
    source = form.get('form', {}).get('source_file')
    form_name = re.sub(r'[_-]+', ' ', Path(source).stem).strip() if source else None

    asked, skipped = [], []
    for field in form.get('fields') or []:
        if is_asked(field):
            asked.append(field)
        else:
            skipped.append({'id': field.get('id'), 'key': field.get('key'),
                            'label': field.get('label'), 'reason': skip_reason(field)})
    found = dict(done or {})
    waiting = [f for f in asked if f.get('id') not in found]
    while waiting:
        field = pick(waiting) if pick else waiting[0]
        if stop and stop():                 # checked last thing before the model is asked
            break
        waiting.remove(field)
        start = time.time()
        entry = _explain_field(field, sections, form_name, language, ask, back_check)
        found[field.get('id')] = entry
        if progress:
            progress(entry, time.time() - start)
    explanations = {f.get('id'): found[f.get('id')] for f in asked if f.get('id') in found}
    for field_id, reason in same_translation_reasons(explanations).items():
        if reason not in explanations[field_id]['review_reasons']:
            explanations[field_id]['review_reasons'].append(reason)
        explanations[field_id]['needs_review'] = True

    return {'form': {'source_file': source, 'language': language.strip().lower(),
                     'language_name': name, 'model': model_name, 'review_status': REVIEW_STATUS,
                     'complete': not waiting,
                     'note': f'Machine output from N-ATLaS, not checked by a fluent {name} speaker. '
                             'Fill the form with the English option values.'},
            'explanations': explanations, 'skipped': skipped}


def write_json(path, data):
    """UTF-8 without a BOM; letters such as ƙ, ɗ, ẹ, ọ, ṣ are written as themselves."""
    with open(path, 'w', encoding='utf-8', newline='\n') as file:
        json.dump(data, file, indent=2, ensure_ascii=False)
        file.write('\n')


def read_json(path):
    with open(path, encoding='utf-8') as file:
        return json.load(file)


def print_table(result, width=(30, 30, 60)):
    head = ('English label', 'Translated label', 'Explanation')
    rule = '-+-'.join('-' * w for w in width)

    def row(cells):
        wrapped = [textwrap.wrap(str(c or '-'), w) or ['-'] for c, w in zip(cells, width)]
        for parts in zip(*[col + [''] * (max(map(len, wrapped)) - len(col)) for col in wrapped]):
            print(' | '.join(p.ljust(w) for p, w in zip(parts, width)))

    row(head)
    print(rule)
    for entry in result['explanations'].values():
        explanation = entry['explanation'] or f"({entry['status']}{': ' + entry['error'] if entry['error'] else ''})"
        row((entry['label'], entry['label_translated'], explanation))
        for option in entry['options']:
            row((f"  option: {option['value']}", option['translated'], ''))
        if entry.get('review_reasons'):
            row(('  NEEDS REVIEW', '', '; '.join(entry['review_reasons'])))
        print(rule)


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')  # Hausa letters on a cp1252 console
    parser = argparse.ArgumentParser(description='Explain the fields of a form in Hausa, Yoruba or Igbo.')
    parser.add_argument('input', help='form PDF (or image)')
    parser.add_argument('--lang', required=True, help=', '.join(LANGUAGES))
    parser.add_argument('--fields', help='use this form_fields.json instead of analysing the form')
    parser.add_argument('--ocr-json', help='reuse saved words when analysing (as in layout.py)')
    parser.add_argument('--fields-out', default='form_fields.json', help='where the analysis is saved')
    parser.add_argument('--out', default='form_explanations.json')
    parser.add_argument('--no-back-check', action='store_true',
                        help='skip translating each label back to English (one call per field fewer)')
    args = parser.parse_args()
    language_name(args.lang)  # fail on a bad language before the slow steps

    start = time.time()
    if args.fields:
        form = read_json(args.fields)
    else:
        from layout import analyse_form
        items = read_json(args.ocr_json) if args.ocr_json else None
        form = analyse_form(args.input, items)
        write_json(args.fields_out, form)
        print(f'analysed {args.input} in {time.time() - start:.1f}s -> {args.fields_out}')

    asked = sum(is_asked(f) for f in form['fields'])
    print(f'{asked} of {len(form["fields"])} fields are asked; explaining them in {language_name(args.lang)}...')
    times = []

    def progress(entry, seconds):
        times.append(seconds)
        again = f'  (asked again, kept {entry["retry_kept"]})' if entry['retried'] else ''
        print(f'  [{len(times)}/{asked}] {seconds:6.1f}s  {entry["status"]:10} {entry["label"]!r}{again}',
              flush=True)

    result = explain_fields(form, args.lang, progress=progress, back_check=not args.no_back_check)
    write_json(args.out, result)
    print()
    print_table(result)
    statuses = [e['status'] for e in result['explanations'].values()]
    summary = ', '.join(f'{statuses.count(s)} {s}' for s in ('ok', 'incomplete', 'error') if s in statuses)
    if times:
        print(f'{len(times)} fields ({summary}); per field: mean {sum(times) / len(times):.1f}s, '
              f'min {min(times):.1f}s, max {max(times):.1f}s; total {time.time() - start:.1f}s.')
    flagged = sum(e['needs_review'] for e in result['explanations'].values())
    print(f'{flagged} of {len(statuses)} flagged needs_review by the automatic checks (see review_reasons).')
    print(f'{len(result["skipped"])} fields not asked (office use, signature, read-only, hidden...).')
    print(f'Saved {args.out}. review_status: {REVIEW_STATUS} - a fluent speaker must check it.')


if __name__ == '__main__':
    main()

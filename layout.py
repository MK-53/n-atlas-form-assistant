"""Form understanding: OCR items + page images -> list of fields (Shape 2).

LayoutLM is the primary method; layout_rules is used only if LayoutLM fails or finds nothing.

Usage:  python layout.py FORM_IMAGE_OR_PDF [--fields form_fields.json] [--boxes form_boxes.png]
"""
import argparse
import json
import re
import sys
from collections import Counter

from answer_areas import (continuation_lines, detect_regions, find_answer_box, median_text_height,
                          nearby_checkboxes, next_to_checkbox)
from field_types import guess_type
from layout_rules import (ENUMERATOR, _merge_wrapped_labels, clean_items, clean_label, draw_boxes,
                          extract_fields, is_option_word, option_list, split_numbered, union_box)

REVIEW_BELOW_CONFIDENCE = 0.6
# Answer areas found this way are plausible but often wrong (e.g. a section heading's own row).
GUESSED_METHODS = {'own_cell', 'empty_right', 'empty_below', 'none'}
# Answer areas drawn on the form itself: text tagged as a heading that has one is a field.
# 'printed_options': options printed as text with the label ('Sex: Male/Female'), chosen by circling.
DRAWN_METHODS = {'table_cell', 'box', 'comb', 'underline', 'checkboxes', 'layoutlm_answer',
                 'box_below', 'underline_below', 'line_above', 'printed_options'}
# Areas that are lines or boxes on the page (a caption can be printed under or after them).
RULED_METHODS = {'table_cell', 'box', 'comb', 'underline', 'box_below', 'underline_below', 'line_above'}
# Short text printed under another field's line or boxes ('Day  Month  Year'), or right after its
# line ('Age ____ Year'), is a caption of that field, not a field: at most this many words.
CAPTION_MAX_WORDS = 2
CAPTION_GAP = 1.0           # ...within this many text heights of the line or box (below, or after it)
# A capitals heading continued on the next line ('FOR OFFICIAL' / 'USE ONLY'): the second line has
# at most this many words and starts within this many text heights below the first.
HEADING_CONTINUATION_WORDS = 4
HEADING_LINE_GAP = 1.2
# A label alone in a table row at least this wide (share of the page's text width) is a heading.
SECTION_ROW_SHARE = 0.6
# A label with only a guessed answer area, printed this much taller than the page's median
# text, is a heading (headings are usually set larger).
SECTION_TEXT_SCALE = 1.15
# Fields for an official, not the person filling in the form (generic wording, in the label or
# the section heading above it).
OFFICIAL_USE = re.compile(
    r'\b(official|office)\s+use\b|\bofficials?\s+only\b|\bfor\s+office\b'
    r'|\b(approv(al|ed)|recommend(ation|ed)|endorse(ment|d)|verifi(cation|ed)|certifi(cation|ed)'
    r'|attest(ation|ed)|countersign(ed)?)\s+by\b'
    r'|\bbank\s+use\b'
    r'|\bto\s+be\s+(completed|filled|signed)\s+by\s+(the\s+)?'
    r'(officer|office|official|bank|staff|secretary|chairman|coordinator|agent)', re.IGNORECASE)
# A line that says only 'For Official Use', 'Office use only', 'For bank use only' (maybe after
# 'Section F:') heads the part of the page an official fills in, wherever stage 1 put it.
OFFICE_HEADING = re.compile(
    r'^\W*(section\s+\w{1,3}\W*)?(for\s+)?(the\s+)?(official|office|bank)\s+use(\s+only)?\W*$'
    r'|^\W*(for\s+)?officials?\s+only\W*$', re.IGNORECASE)
# A write-in line typed as text after a label ('Mr/Mrs/Miss ________'): somewhere to write.
WRITE_IN_TEXT = re.compile(r'_{3,}|\.{5,}|…{2,}')
# Fields signed or thumb-printed by hand on the printed form: they cannot be typed in.
SIGNATURE = re.compile(r'\bsignature\b|\bsign\s+here\b|\bthumb\s*print\b|\binitials\b', re.IGNORECASE)


def _same_row(a, b, share=0.5):
    overlap = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return overlap >= share * min(a[3] - a[1], b[3] - b[1])


INSTRUCTION_START = re.compile(r'^(please|kindly|note|n\.b|important)\b', re.IGNORECASE)
MAX_QUESTION_WORDS = 12


def _items_in(box, items, page):
    """OCR items on `page` that overlap box (a LayoutLM entity can be part of an OCR line)."""
    return [item for item in items if item['page'] == page
            and min(box[2], item['box'][2]) > max(box[0], item['box'][0])
            and min(box[3], item['box'][3]) > max(box[1], item['box'][1])]


def _is_instruction(text):
    """Sentences telling the user what to do are not fields, even if tagged as questions."""
    return bool(INSTRUCTION_START.match(text)) or (
        len(text.split()) > MAX_QUESTION_WORDS and not text.rstrip().endswith('?'))


def _layoutlm_candidates(items, pages, entities=None):
    """Return (label candidates, other LayoutLM entities: answers/headers/other text).
    entities: reuse an earlier extract_entities() result instead of running the model again."""
    from layout_lm import extract_entities
    entities = extract_entities(items, pages) if entities is None else entities
    questions = [e for e in entities if e['kind'] == 'question']
    others = [e for e in entities if e['kind'] != 'question']

    # Join question pieces that sit side by side on one row (the model sometimes splits a label).
    questions.sort(key=lambda e: (e['page'], e['box'][1], e['box'][0]))
    merged = []
    for entity in questions:
        last = merged[-1] if merged else None
        height = entity['box'][3] - entity['box'][1]
        if (last and last['page'] == entity['page'] and _same_row(last['box'], entity['box'])
                and 0 <= entity['box'][0] - last['box'][2] <= height):
            last['text'] += ' ' + entity['text']
            last['box'] = union_box([last['box'], entity['box']])
            last['confidence'] = min(last['confidence'], entity['confidence'])
        else:
            merged.append(dict(entity))

    candidates = []
    for entity in merged:
        label = clean_label(entity['text'])
        if not re.search(r'[A-Za-z]{2,}', label) or is_option_word(label):
            others.append(entity)
            continue
        candidates.append({
            'label': label,
            'label_box': entity['box'],
            'page': entity['page'],
            'confidence': entity['confidence'],
            'source': 'layoutlm',
            'label_items': _items_in(entity['box'], items, entity['page']),
        })
    candidates, _ = _merge_wrapped_labels(candidates, items)
    # Instructions are dropped after merging, so their wrapped second lines go with them.
    kept = []
    for candidate in candidates:
        # Check the whole OCR line too: the model may split 'Please' off its sentence.
        # A long question wrapped over lines that ends in ':' or '?' asks for an answer.
        long_but_prompt = candidate.get('ends_like_prompt') and not INSTRUCTION_START.match(candidate['label'])
        if (_is_instruction(candidate['label']) and not long_but_prompt) or any(
                INSTRUCTION_START.match(item['text']) for item in candidate['label_items']):
            others.append({'kind': 'other', 'text': candidate['label'],
                           'box': candidate['label_box'], 'page': candidate['page']})
        else:
            kept.append(candidate)
    return kept, others


def _slug(label, used):
    base = re.sub(r'[^a-z0-9]+', '_', label.lower()).strip('_')[:40].strip('_') or 'field'
    slug, number = base, 2
    while slug in used:
        slug, number = f'{base}_{number}', number + 1
    used.add(slug)
    return slug


def _printed_answer(answer_box, regions, text_height):
    """True if an answer area is only printed text: no line, write-in box or cell is drawn there."""
    for line in regions['lines']:
        y = (line[1] + line[3]) / 2
        if (answer_box[1] - text_height <= y <= answer_box[3] + text_height
                and min(line[2], answer_box[2]) > max(line[0], answer_box[0])):
            return False
    # An option word next to a checkbox ('No' beside its box) belongs to drawn input too.
    if any(_same_row(c, answer_box, 0.3) and c[0] - 2 * text_height <= answer_box[0] <= c[2] + 2 * text_height
           for c in regions['checkboxes']):
        return False
    cx, cy = (answer_box[0] + answer_box[2]) / 2, (answer_box[1] + answer_box[3]) / 2
    return not any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3]
                   for b in regions.get('boxes', []) + regions['cells'])


def _raw_text(candidate):
    """The printed text a label candidate came from (its OCR lines), which may hold more than the
    label: 'Sex: Male/Female' for the label 'Sex'."""
    if candidate.get('raw_text'):
        return candidate['raw_text']
    lines = sorted(candidate.get('label_items', []), key=lambda i: (i['box'][1], i['box'][0]))
    return ' '.join(i['text'] for i in lines) or candidate['label']


def _part_boxes(text, box, parts, start=0):
    """Boxes of parts of one printed line, estimated by character position (OCR gives a box per
    line, not per word). parts must appear in text in order, from `start`."""
    boxes, width, total = [], box[2] - box[0], max(1, len(text))
    for part in parts:
        begin = text.find(part, start)
        if begin < 0:
            return []
        end = begin + len(part)
        boxes.append([int(box[0] + width * begin / total), box[1], int(box[0] + width * end / total), box[3]])
        start = end
    return boxes


def _inline_options(candidate, method, answer_box, page_items, page_answers, text_height):
    """Options printed as text with a label and no boxes to tick. Returns (label, options,
    option_boxes) or None. Three layouts, none tied to any wording:
    - 'Label: A/B/C' (the options after the label's colon);
    - a label that is itself 'A/B' ('(a) Literate/Illiterate'), when it is a numbered item or there
      is nowhere to write after it. With a line, a box, blank space or a typed '____' after it,
      'A/B' is a label ('Village/Town ____', 'City/Town' before an empty space) and stays a text
      field; a heading ('Linking/Correction Form') is never options;
    - the label's answer text (from LayoutLM, or the next text on the row) is 'A/B/C'."""
    raw = _raw_text(candidate)
    label_box = candidate.get('anchor_box') or candidate['label_box']

    def located(options):
        """Option boxes from the printed line that holds the options (the label's own line or
        the next text on its row), else estimated inside the label box."""
        lines = candidate.get('label_items', []) + [i for i in page_items if _same_row(label_box, i['box'])]
        for line in lines:
            boxes = _part_boxes(line['text'], line['box'], options)
            if boxes:
                return boxes
        return _part_boxes(raw, label_box, options)

    if ':' in raw:
        before, after = raw.rsplit(':', 1)
        options = option_list(after)
        if options and clean_label(before):
            return clean_label(before), options, located(options)
    nowhere_to_write = method == 'none' and not WRITE_IN_TEXT.search(raw)
    if (nowhere_to_write or ENUMERATOR.match(raw)) and not candidate.get('from_header') \
            and method not in RULED_METHODS and method != 'checkboxes':
        options = option_list(candidate['label'])  # the label is only the options: short, plain parts
        if options and all(len(o.split()) <= 2 and '(' not in o for o in options):
            return candidate['label'], options, located(options)
    # Options on the label's own row, right after it (an answer text below the label is another row).
    texts = [a for a in page_answers if method == 'layoutlm_answer' and a['box'] == answer_box]
    texts += [i for i in page_items if not any(i is l for l in candidate.get('label_items', []))]
    texts = sorted([t for t in texts if _same_row(label_box, t['box'])
                    and -0.5 * text_height <= t['box'][0] - label_box[2] <= 2 * text_height],
                   key=lambda t: t['box'][0])[:1]
    for text in texts:
        options = option_list(text['text'])
        if options:
            return candidate['label'], options, _part_boxes(text['text'], text['box'], options)
    return None


def _attach_captions(fields, heights):
    """Remove captions printed with another field's answer area and keep them on that field
    ('captions'): two or more short texts in a row just under its line or boxes ('Day Month
    Year' under a date) or one in brackets ('(Specify)'), or one short text right after its line
    ('Age ____ Year'). Generic: only position, length and brackets are used."""
    def short(field):
        return len(field['label'].split()) <= CAPTION_MAX_WORDS and not field['options']

    owners = {}
    for i, field in enumerate(fields):
        if not short(field):
            continue
        height, box = heights[field['page']], field['label_box']
        centre = (box[0] + box[2]) / 2
        for j, other in enumerate(fields):
            area = other['answer_box']
            if (j == i or other['page'] != field['page'] or not area
                    or other['answer_method'] not in RULED_METHODS):
                continue
            under = (area[0] - height <= centre <= area[2] + height
                     and -0.3 * height <= box[1] - area[3] <= CAPTION_GAP * height)
            if under:
                owners.setdefault(j, []).append(i)
                break
    # Two or more in a row; or one alone when it is in brackets ('(Specify)', '(Surname first)').
    captions = {i: j for j, members in owners.items() for i in members
                if len(members) >= 2 or re.fullmatch(r'\(.*\)', fields[i]['label'].strip())}
    for i, field in enumerate(fields):
        if i in captions or not short(field) or field['answer_method'] in RULED_METHODS - {'line_above'}:
            continue
        height, box = heights[field['page']], field['label_box']
        for j, other in enumerate(fields):
            area = other['answer_box']
            if (j != i and other['page'] == field['page'] and area
                    and other['answer_method'] in ('underline', 'box', 'comb')
                    and other['label_box'][0] < box[0] and _same_row(box, area, 0.3)
                    and -0.3 * height <= box[0] - area[2] <= CAPTION_GAP * height):
                captions[i] = j
                break
    for i, j in sorted(captions.items(), key=lambda entry: fields[entry[0]]['label_box'][0]):
        fields[j].setdefault('captions', []).append(fields[i]['label'])
    return [field for i, field in enumerate(fields) if i not in captions]


def _split_numbered_candidates(candidates):
    """A label holding a second numbered item ('Age ____ Year 18. Nationality') becomes one
    candidate per item; the label box is split by character position."""
    result = []
    for candidate in candidates:
        pieces = split_numbered(candidate['label'])
        raw = _raw_text(candidate)
        raw_pieces = split_numbered(raw)
        if len(pieces) < 2 or candidate.get('from_header'):
            result.append(candidate)
            continue
        single = len(candidate.get('label_items', [])) == 1
        text = raw if single and candidate['label_box'] == candidate['label_items'][0]['box'] else candidate['label']
        boxes = _part_boxes(text, candidate['label_box'],
                            raw_pieces if text is raw and len(raw_pieces) == len(pieces) else pieces)
        if len(boxes) != len(pieces):
            result.append(candidate)
            continue
        for index, (piece, box) in enumerate(zip(pieces, boxes)):
            raw_piece = raw_pieces[index] if len(raw_pieces) == len(pieces) else piece
            label = clean_label(piece.split(':')[0] if ':' in piece else piece)
            if re.search(r'[A-Za-z]{2,}', label):
                result.append(dict(candidate, label=label, label_box=box, raw_text=raw_piece,
                                   anchor_box=None))
    return result


def _finish(candidates, items, pages, entities=(), checkbox_rule=False, blank_form=False, notes=None):
    """Add answer_box, type, id and needs_review to each label candidate.
    entities = non-question LayoutLM entities (answers are used; other text blocks empty space).
    checkbox_rule (PDFs): a checkbox group is 'choice', a lone checkbox is 'yes_no'.
    blank_form (PDFs): nothing is filled in yet, so text the model tags as an answer is printed
    information (an address in a letterhead); a label whose only answer area is such text, with
    nothing drawn there, is not a field. It is listed in `notes` instead."""
    answers = [e for e in entities if e['kind'] == 'answer']
    header_boxes = [c['label_box'] for c in candidates if c.get('from_header')]
    blockers = [{'text': e['text'], 'box': e['box'], 'page': e['page']}
                for e in entities if e['kind'] != 'answer' and e['box'] not in header_boxes]
    regions, heights = {}, {}
    for page in {c['page'] for c in candidates}:
        page_items = [item for item in items if item['page'] == page]
        heights[page] = median_text_height(page_items)
        regions[page] = detect_regions(pages[page - 1], heights[page], page_items)
    # Text at or just right of a checkbox is an option of another field, not a label.
    candidates = [c for c in candidates
                  if not next_to_checkbox(c['label_box'], regions[c['page']]['checkboxes'],
                                          heights[c['page']])]
    fields, used_ids = [], set()
    candidates = sorted(candidates, key=lambda c: (c['page'], c['label_box'][1], c['label_box'][0]))
    for candidate in candidates:
        page = candidate['page']
        page_items = [item for item in items if item['page'] == page]
        image = pages[page - 1]
        text_height = heights[page]
        box = candidate['label_box']
        # A question wrapped over lines: its answer sits next to its last line.
        anchor = candidate.get('anchor_box') or box

        # Do not let an answer area run into the next label on the same row.
        next_labels = [c['label_box'][0] for c in candidates
                       if c is not candidate and c['page'] == page
                       and _same_row(anchor, c['label_box']) and c['label_box'][0] > anchor[2]]
        right_limit = min(next_labels) - text_height * 0.3 if next_labels else None

        page_answers = [a for a in answers if a['page'] == page]
        blocking = page_items + [b for b in blockers if b['page'] == page]
        answer_box, method = find_answer_box(
            anchor, blocking, regions[page], (image.shape[1], image.shape[0]), text_height,
            page_answers, candidate['label_items'], right_limit)

        inline = (None if method == 'checkboxes' else
                  _inline_options(candidate, method, answer_box, page_items, page_answers, text_height))
        label = inline[0] if inline else candidate['label']
        if inline and method not in RULED_METHODS and inline[2]:
            answer_box, method = union_box(inline[2]), 'printed_options'  # circled, nothing to write on
        if (blank_form and method == 'layoutlm_answer' and not inline
                and _printed_answer(answer_box, regions[page], text_height)):
            if notes is not None:
                notes.append(f"p{page} {candidate['label']!r} is not a field: its answer is printed text "
                             f"({next((a['text'] for a in page_answers if a['box'] == answer_box), '')!r}).")
            continue
        answer_lines = []
        if method in ('underline', 'underline_below', 'line_above'):
            more = continuation_lines(answer_box, regions[page]['lines'], page_items, text_height)
            if more:  # an answer ruled over several lines: one area, filled line by line
                answer_lines = [list(answer_box)] + more
                answer_box = [min(b[0] for b in answer_lines), answer_box[1],
                              max(b[2] for b in answer_lines), more[-1][3]]

        limit = right_limit if right_limit is not None else image.shape[1]
        checkboxes = nearby_checkboxes(anchor, regions[page], page_items, text_height, limit)
        option_items = [item for item in page_items
                        if _same_row(anchor, item['box'], 0.3) and anchor[2] < item['box'][0] < limit
                        and (is_option_word(item['text'])
                             or next_to_checkbox(item['box'], checkboxes, text_height))]
        options = [item['text'] for item in option_items]
        field_type = guess_type(label, options, len(checkboxes))
        if checkbox_rule and method == 'checkboxes':
            field_type = 'choice' if len(checkboxes) >= 2 else 'yes_no'
        # The checkbox each option belongs to (the nearest one to the option's left), for filling.
        option_boxes = []
        for item in option_items:
            if checkboxes:
                left_of = [c for c in checkboxes if c[0] <= item['box'][0] + text_height
                           and _same_row(c, item['box'], 0.3)]
                if left_of:
                    option_boxes.append(max(left_of, key=lambda c: c[0]))
        if inline:  # options printed as text: each option's own text is where it is marked
            options, option_boxes = inline[1], inline[2]
            field_type = guess_type(label, options)

        confidence = round(float(candidate['confidence']), 3)
        section_reason = _section_reason(candidate, method, box, regions[page], page_items, text_height)
        fields.append({
            'id': _slug(label, used_ids),
            'label': label,
            'label_box': [int(v) for v in box],
            'answer_box': [int(v) for v in answer_box] if answer_box else None,
            'type': field_type,
            'source': candidate['source'],
            'confidence': confidence,
            'needs_review': (confidence < REVIEW_BELOW_CONFIDENCE or method in GUESSED_METHODS
                             or bool(candidate.get('from_header'))),
            'page': page,
            'answer_method': method,
            'options': options,
            'option_boxes': [[int(v) for v in b] for b in option_boxes]
            if len(option_boxes) == len(options) else [],
            'answer_lines': [[int(v) for v in b] for b in answer_lines],
            'section_reason': section_reason,
        })
    return _attach_captions(fields, heights)


def _section_reason(candidate, method, label_box, regions, page_items, text_height=None):
    """Why this label is a section heading rather than a field, or None.
    Generic: uses the model's own 'header' tag, the shape of the row and the text size,
    never the wording."""
    from answer_areas import _cell_of
    if candidate.get('from_header'):
        return None if method in DRAWN_METHODS else candidate.get('heading_reason', 'layoutlm_header')
    if method == 'none':
        return 'no_answer_area'
    line_heights = [item['box'][3] - item['box'][1] for item in candidate.get('label_items', [])]
    if (text_height and method in GUESSED_METHODS and line_heights
            and min(line_heights) >= SECTION_TEXT_SCALE * text_height):
        return 'larger_text_no_drawn_area'
    if method == 'own_cell':
        cell = _cell_of(label_box, regions['cells'])
        left = min(item['box'][0] for item in page_items)
        right = max(item['box'][2] for item in page_items)
        if cell and (cell[2] - cell[0]) >= SECTION_ROW_SHARE * max(1, right - left):
            return 'alone_in_full_width_row'
    return None


def _split_sections(entries):
    """Separate section headings from fields; link every field to the nearest heading above it."""
    fields, sections = [], []
    for entry in sorted(entries, key=lambda e: (e['page'], e['label_box'][1], e['label_box'][0])):
        reason = entry.pop('section_reason', None)
        if reason:
            sections.append({
                'id': 'section_' + entry['id'],
                'title': entry['label'],
                'box': entry['label_box'],
                'page': entry['page'],
                'source': entry['source'],
                'reason': reason,
                'confidence': entry['confidence'],
                # The model's own header tag is trusted; geometry-only headings are a guess.
                'needs_review': reason != 'layoutlm_header' or entry['confidence'] < REVIEW_BELOW_CONFIDENCE,
            })
        else:
            fields.append(entry)
    _assign_sections(fields, sections)
    return fields, sections


def _inside(box, outer, share=0.8):
    """True if at least `share` of box's area lies within outer."""
    ix = max(0, min(box[2], outer[2]) - max(box[0], outer[0]))
    iy = max(0, min(box[3], outer[3]) - max(box[1], outer[1]))
    return ix * iy >= share * max(1, (box[2] - box[0]) * (box[3] - box[1]))


def _whole_line(entity, items):
    """(text, box) of the text lines a heading entity sits in: the model may tag only part of a
    heading (e.g. 'information' of 'Other information') as header."""
    lines = _items_in(entity['box'], items, entity['page'])
    if not lines:
        return entity['text'], entity['box']
    lines.sort(key=lambda item: (item['box'][1], item['box'][0]))
    return ' '.join(item['text'] for item in lines), union_box([item['box'] for item in lines])


def _header_candidates(entities, items):
    """Text the model tagged as a heading, as label candidates (checked for an answer area)."""
    candidates, seen = [], set()
    for entity in entities:
        if entity['kind'] != 'header':
            continue
        text, box = _whole_line(entity, items)
        if (entity['page'], tuple(box)) in seen:
            continue  # two header pieces of one line
        seen.add((entity['page'], tuple(box)))
        entity = dict(entity, text=text, box=box)
        label = clean_label(entity['text'])
        if not re.search(r'[A-Za-z]{2,}', label) or _is_instruction(label):
            continue
        candidates.append({'label': label, 'label_box': entity['box'], 'page': entity['page'],
                           'confidence': entity['confidence'], 'source': 'layoutlm',
                           'label_items': _items_in(entity['box'], items, entity['page']),
                           'from_header': True})
    return candidates


def _caps_heading_candidates(items, candidates):
    """Lines printed in capitals (2+ words, alone on their row, no ':' and no final '.') that no
    label candidate covers: headings the model left untagged ('other'). Checked for an answer
    area like the model's own headers."""
    found = []
    for item in items:
        text = item['text'].strip()
        words = re.findall(r'[A-Za-z]{2,}', text)
        if (len(words) < 2 or not ''.join(words).isupper() or ':' in text or text.endswith('.')
                or _is_instruction(text)):
            continue
        if any(c['page'] == item['page'] and _inside(item['box'], c['label_box'], 0.5) for c in candidates):
            continue
        if any(other is not item and other['page'] == item['page'] and _same_row(other['box'], item['box'])
               for other in items):
            continue
        found.append({'label': clean_label(text), 'label_box': list(item['box']), 'page': item['page'],
                      'confidence': 0.5, 'source': 'rules', 'label_items': [item],
                      'from_header': True, 'heading_reason': 'caps_line'})
    return found


def find_fields_and_sections(ocr_items, image_path, method='auto', clean=True, entities=None,
                             checkbox_rule=False, blank_form=False, notes=None):
    """Flat forms: words (Shape 1) + the form file -> (fields (Shape 2), section headings).

    method: 'auto' (LayoutLM, falling back to rules), 'layoutlm', or 'rules'.
    entities: reuse an earlier layout_lm.extract_entities() result.
    checkbox_rule, blank_form: see _finish (both on for PDFs; the photo path keeps the old
    behaviour). notes: a list that receives what was left out and why.
    """
    from ocr import prepare_pages
    pages = prepare_pages(image_path, clean)
    items = clean_items(ocr_items)
    others = []
    candidates = None
    if method in ('auto', 'layoutlm'):
        try:
            candidates, others = _layoutlm_candidates(items, pages, entities)
            if not candidates:
                raise RuntimeError('LayoutLM found no question/label text.')
            headers = _header_candidates(others, items)
            # A 'question' piece inside a heading's line is part of that heading, not a field.
            candidates = [c for c in candidates if not any(
                h['page'] == c['page'] and _inside(c['label_box'], h['label_box']) for h in headers)]
            candidates += headers
        except Exception as error:
            if method == 'layoutlm':
                raise
            print(f'LayoutLM failed ({error!r}); using rule-based fallback.', file=sys.stderr)
            candidates, others = None, []
    if candidates is None:
        candidates = extract_fields(items)
    candidates += _caps_heading_candidates(items, candidates)
    candidates = _split_numbered_candidates(candidates)
    fields, sections = _split_sections(_finish(candidates, items, pages, others, checkbox_rule, blank_form, notes))
    _join_heading_lines(sections, fields, items)
    _assign_sections(fields, sections)
    return fields, sections


def _join_heading_lines(sections, fields, items):
    """A heading in capitals continued on the line below ('FOR OFFICIAL' / 'USE ONLY') is one
    heading: the next line is short, in capitals, directly below and overlapping it, and is not
    a field label. If that line was taken as a heading of its own, the two become one and its
    fields move to the joined heading."""
    labels = [(f['page'], f['label_box']) for f in fields if f['label_box']]
    for section in list(sections):
        if section not in sections:
            continue  # already joined into the heading above it
        letters = re.sub(r'[^A-Za-z]', '', section['title'])
        if not letters or not letters.isupper():
            continue
        box, height = section['box'], section['box'][3] - section['box'][1]
        for item in sorted((i for i in items if i['page'] == section['page']), key=lambda i: i['box'][1]):
            b, text = item['box'], item['text'].strip()
            words = re.findall(r'[A-Za-z]{2,}', text)
            overlap = min(b[2], box[2]) - max(b[0], box[0])
            if not (0 <= b[1] - box[3] <= HEADING_LINE_GAP * height
                    and overlap >= 0.5 * min(b[2] - b[0], box[2] - box[0])
                    and words and ''.join(words).isupper() and len(text.split()) <= HEADING_CONTINUATION_WORDS
                    and not any(page == section['page'] and _inside(b, other, 0.5) for page, other in labels)):
                continue
            for other in [s for s in sections if s is not section and s['page'] == section['page']
                          and _inside(b, s['box'], 0.5)]:
                sections.remove(other)
                for field in fields:
                    if field.get('section') == other['id']:
                        field['section'] = section['id']
            section['title'] = f"{section['title']} {clean_label(text)}"
            section['box'] = union_box([box, b])
            break


def find_fields(ocr_items, image_path, method='auto', clean=True):
    """OCR items (Shape 1) + the form file they came from -> list of fields (Shape 2).
    Section headings are left out; use find_fields_and_sections() to get them too."""
    return find_fields_and_sections(ocr_items, image_path, method, clean)[0]


def _assign_sections(fields, sections):
    """Each field belongs to the nearest heading above it. Headings side by side on one row
    ('PARTICULARS OF CHILD' and a 'FOR OFFICIAL USE' column) split the page into columns: the
    field takes the one over its own column."""
    for field in fields:
        anchor = field['label_box'] or field['answer_box']
        above = sorted((s for s in sections if (s['page'], s['box'][1]) <= (field['page'], anchor[1])),
                       key=lambda s: (s['page'], s['box'][1]))
        if not above:
            field['section'] = None
            continue
        nearest = above[-1]
        row = [s for s in above if s['page'] == nearest['page'] and _same_row(s['box'], nearest['box'])]
        if len(row) > 1:
            right = max(anchor[2], (field.get('answer_box') or anchor)[2])
            centre = (anchor[0] + right) / 2
            nearest = max(row, key=lambda s: (min(right, s['box'][2]) - max(anchor[0], s['box'][0]),
                                              -abs((s['box'][0] + s['box'][2]) / 2 - centre)))
        field['section'] = nearest['id']


def _fillable_sections(entities, fields, items):
    """Headings on a fillable PDF: text the model tagged as a header that is not a field label."""
    labels = [(f['page'], f['label_box']) for f in fields if f['label_box']]
    widgets = [(w['page'], w['box']) for f in fields for w in f['pdf']['widgets']]
    sections, used, seen = [], set(), set()
    for entity in entities:
        if entity['kind'] == 'header':
            text, box = _whole_line(entity, items)
            if (entity['page'], tuple(box)) in seen:
                continue  # two header pieces of one line
            seen.add((entity['page'], tuple(box)))
            entity = dict(entity, text=text, box=box)
        title = clean_label(entity['text'])
        if (entity['kind'] != 'header' or not re.search(r'[A-Za-z]{2,}', title)
                or _is_instruction(title)):
            continue
        box = entity['box']
        if any(page == entity['page'] and min(box[2], b[2]) > max(box[0], b[0])
               and min(box[3], b[3]) > max(box[1], b[1]) for page, b in labels + widgets):
            continue
        sections.append({'id': 'section_' + _slug(title, used), 'title': title, 'box': box,
                         'page': entity['page'], 'source': 'layoutlm', 'reason': 'layoutlm_header',
                         'confidence': round(float(entity['confidence']), 3),
                         'needs_review': entity['confidence'] < REVIEW_BELOW_CONFIDENCE})
    return sorted(sections, key=lambda s: (s['page'], s['box'][1], s['box'][0]))


PDF_KINDS = ('fillable', 'flat_text', 'flat_scanned', 'mixed')


def page_kind(page):
    """'fillable' (has widgets), 'flat_text' (words from the text layer) or 'flat_scanned'."""
    if page.get('widgets'):
        return 'fillable'
    return 'flat_text' if str(page.get('word_source', '')).startswith('pdf_text') else 'flat_scanned'


def pdf_kind(pages):
    """The pages' common kind, or 'mixed' when pages differ. 'instructions' pages (no widgets and
    no real fields, in a PDF that has widgets) do not count."""
    kinds = {page.get('kind') or page_kind(page) for page in pages} - {'instructions'}
    return kinds.pop() if len(kinds) == 1 else 'mixed'


def _anchor(field):
    box = field['label_box'] or field['answer_box'] or [0, 0, 0, 0]
    return field['page'], box[1], box[0]


def _add_keys(fields):
    """Readable key next to each id (answers.json may use either). Flat ids are already made from
    the label, so key = id; fillable keys come from the label, with a suffix on collisions with
    another key or another field's id."""
    ids = {f['id'] for f in fields}
    used = {f['id'] for f in fields if f.get('pdf_field_name') is None}
    for field in fields:
        if field.get('pdf_field_name') is None:
            field['key'] = field['id']
            continue
        taken = used | (ids - {field['id']})
        base = _slug(field['label'] or '', set())
        key, number = base, 2
        while key in taken:
            key, number = f'{base}_{number}', number + 1
        used.add(key)
        field['key'] = key


def _not_asked(field, reason):
    """Keep the field, but do not ask the user for it (fill_form skips it too)."""
    field['ask_user'] = False
    field['skip_reason'] = '; '.join(filter(None, [field.get('skip_reason'), reason]))


def _office_headings(items, fields, sections):
    """A line that says only 'For Official Use' (OFFICE_HEADING) is a section heading, whatever
    LayoutLM made of it: a field made from it is dropped, and a heading the earlier steps missed
    is added, so the fields under it get the office-use mark. Generic: the wording is the one
    used on forms everywhere for the part an official fills in."""
    used = {s['id'] for s in sections}
    for item in items:
        text = re.sub(r'\s+', ' ', item['text']).strip()
        if not OFFICE_HEADING.match(text):
            continue
        page, box = item['page'], list(item['box'])
        for field in [f for f in fields if f['page'] == page and f.get('label_box')
                      and _inside(f['label_box'], box, 0.5)]:
            fields.remove(field)
        if any(s['page'] == page and (_inside(box, s['box'], 0.5) or _inside(s['box'], box, 0.5))
               for s in sections):
            continue
        title = clean_label(text)
        sections.append({'id': 'section_' + _slug(title, used), 'title': title, 'box': box, 'page': page,
                         'source': 'rules', 'reason': 'office_use_heading', 'confidence': 1.0,
                         'needs_review': False})


def _mark_official_use(fields, sections):
    """Fields whose label or section heading says an official fills them ('For official use',
    'Approval by ...', 'Recommendation by ...') are not asked; flagged, as wording can mislead.
    A section heading counts on its own page only (an office box does not run onto the next page),
    and only for fields that start at or right of its left edge: a field further left is in another
    column ('OFFICIAL USE' over the right half of a page does not cover the applicant's left half)."""
    by_id = {s['id']: s for s in sections}
    for field in fields:
        section = by_id.get(field.get('section')) or {}
        own = section.get('page', field.get('page')) == field.get('page')
        if own and section.get('box'):
            box = section['box']
            left = min(b[0] for b in (field.get('label_box'), field.get('answer_box')) if b)
            own = left >= box[0] - 2 * (box[3] - box[1])
        for text in (field.get('label'), section.get('title') if own else None):
            if text and OFFICIAL_USE.search(text):
                _not_asked(field, f'for official use ({text!r})')
                field['needs_review'] = True
                break


def _mark_signatures(fields):
    """Signature / thumbprint fields (by label, or an AcroForm signature field) are not asked:
    they are signed by hand. A date of signature is still asked."""
    for field in fields:
        signature_field = (field.get('pdf') or {}).get('field_type') == 'Sig'
        if signature_field or (field.get('label') and SIGNATURE.search(field['label'])
                               and field.get('type') != 'date'):
            _not_asked(field, 'signature or thumbprint: done by hand on the printed form')


def _flag_shared_labels(fields):
    """Fields with the same label (e.g. several boxes under one printed label) cannot be told
    apart by a user who only hears the label: each one is reviewed."""
    def norm(label):
        return re.sub(r'[^a-z0-9]+', ' ', label.lower()).strip()
    counts = Counter(norm(f['label']) for f in fields if f.get('label'))
    for field in fields:
        if field.get('label') and counts[norm(field['label'])] > 1:
            field['needs_review'] = True


def analyse_form(path, ocr_items=None, method='auto', clean=True):
    """Whole pipeline for one form -> one JSON-ready object:
    {'form': {source_file, pdf_kind, pages: [{page, width_px, height_px, dpi, ...}], method, notes},
     'sections': [...], 'fields': [...]}.
    Pages with widgets use the AcroForm fields; other pages use the flat path. In a PDF with
    widgets, flagged flat fields are dropped, and a page left with no fields is 'instructions';
    'mixed' means a page without widgets still holds real fields. All boxes are pixels of the page images from ocr.prepare_pages (PDFs: the dpi render)."""
    from pathlib import Path

    from ocr import PDF_SUFFIXES, prepare_pages, read_form
    items = read_form(path, clean) if ocr_items is None else ocr_items
    pages = prepare_pages(path, clean)
    is_pdf = Path(path).suffix.lower() in PDF_SUFFIXES
    if is_pdf:
        from pdf_input import describe_pdf
        info = describe_pdf(path, items)
    else:  # photo fallback: an image is a scanned flat page
        info = {'file': str(path), 'dpi': None,
                'pages': [{'page': n, 'width_px': int(p.shape[1]), 'height_px': int(p.shape[0]),
                           'dpi': None, 'word_source': 'ocr'} for n, p in enumerate(pages, start=1)]}
    notes, entities = [], None
    if method != 'rules':
        try:
            from layout_lm import extract_entities
            entities = extract_entities(clean_items(items), pages)
        except Exception as error:
            if method == 'layoutlm':
                raise
            notes.append(f'LayoutLM failed ({error!r}); labels come from rules/nearby text.')

    for page in info['pages']:
        page['kind'] = page_kind(page)
    widget_pages = {p['page'] for p in info['pages'] if p['kind'] == 'fillable'}
    fields, sections, used = [], [], []
    if widget_pages:
        from pdf_fields import find_fillable_fields
        fillable, error = find_fillable_fields(path, items, entities is not None, entities)
        if error:
            notes.append(f'LayoutLM label linking failed ({error}).')
        on_pages = [e for e in entities or [] if e['page'] in widget_pages]
        sections += _fillable_sections(on_pages, fillable, clean_items(items))
        fields += fillable
        used.append('acroform+layoutlm' if entities is not None else 'acroform')
    flat_items = [item for item in items if item['page'] not in widget_pages]
    if flat_items:
        flat_entities = None if entities is None else [
            e for e in entities if e['page'] not in widget_pages]
        flat, flat_sections = find_fields_and_sections(
            flat_items, path, 'rules' if entities is None else method, clean, flat_entities,
            checkbox_rule=is_pdf, blank_form=is_pdf, notes=notes)
        if widget_pages:
            # A fillable PDF: pages without widgets are usually instructions. Only confident flat
            # fields count as real ones there; flagged ones (low confidence, guessed answer area,
            # heading-like) are dropped.
            dropped = [f for f in flat if f['needs_review']]
            if dropped:
                notes.append(f'{len(dropped)} low-confidence field(s) dropped on pages without widgets: '
                             + ', '.join(f"p{f['page']} {f['label']!r}" for f in dropped))
            flat = [f for f in flat if not f['needs_review']]
            flat_sections = [s for s in flat_sections if s['page'] in {f['page'] for f in flat}]
        taken = {f['id'] for f in fields}
        for field in flat:
            if field['id'] in taken:  # mixed PDF: a flat id equal to an AcroForm name
                field['id'] = _slug(field['id'], taken)
            field.update(pdf_field_name=None, required=None)  # flat pages print no 'required' flag
        seen = {s['id'] for s in sections}
        for section in flat_sections:
            if section['id'] in seen:
                section['id'] = _slug(section['id'], seen)
        sections += flat_sections
        fields += flat
        if flat or not widget_pages:  # instructions pages add no method
            used.append('+'.join(sorted({f['source'] for f in flat})) or 'none')
    if widget_pages:
        field_pages = {f['page'] for f in fields}
        for page in info['pages']:
            if page['kind'] != 'fillable' and page['page'] not in field_pages:
                page['kind'] = 'instructions'
    for field in fields:  # only AcroForm fields can be read-only, calculated or hidden
        field.setdefault('ask_user', True)
        field.setdefault('skip_reason', None)
        field.setdefault('hidden', False)
        field.setdefault('editable', False)
    _office_headings(clean_items(items), fields, sections)
    _flag_shared_labels(fields)
    fields.sort(key=_anchor)
    sections.sort(key=lambda s: (s['page'], s['box'][1], s['box'][0]))
    _assign_sections(fields, sections)
    _mark_official_use(fields, sections)
    _mark_signatures(fields)
    _add_keys(fields)
    form = {'source_file': info['file'], 'pdf_kind': pdf_kind(info['pages']),
            'pages': info['pages'], 'method': ', '.join(used) or 'none', 'notes': notes}
    return {'form': form, 'sections': sections, 'fields': fields}


def explain_fields_in_language(fields, language, ask=None, back_check=True):
    """Explain each asked field in Hausa/Yoruba/Igbo with N-ATLaS (explain.explain_fields).
    fields: the analyse_form object, its JSON path, or the fields list."""
    from explain import explain_fields
    return explain_fields(fields, language, ask, back_check=back_check)


def main():
    parser = argparse.ArgumentParser(description='Find fields on a form image or PDF.')
    parser.add_argument('input', help='form image (photo/scan) or PDF')
    parser.add_argument('--ocr-json', help='reuse OCR output from this file instead of running OCR')
    parser.add_argument('--ocr-out', default='ocr_output.json')
    parser.add_argument('--fields', default='form_fields.json')
    parser.add_argument('--boxes', default='form_boxes.png')
    parser.add_argument('--method', choices=['auto', 'layoutlm', 'rules'], default='auto')
    parser.add_argument('--no-clean', action='store_true', help='skip photo cleaning')
    args = parser.parse_args()
    clean = not args.no_clean

    if args.ocr_json:
        with open(args.ocr_json, encoding='utf-8') as file:
            ocr_items = json.load(file)
    else:
        from ocr import read_form
        ocr_items = read_form(args.input, clean)
        with open(args.ocr_out, 'w', encoding='utf-8') as file:
            json.dump(ocr_items, file, indent=2, ensure_ascii=False)

    form = analyse_form(args.input, ocr_items, args.method, clean)
    fields, sections = form['fields'], form['sections']
    with open(args.fields, 'w', encoding='utf-8') as file:
        json.dump(form, file, indent=2, ensure_ascii=False)
    draw_boxes(fields, args.input, args.boxes, clean=clean, sections=sections)

    info = form['form']
    pages = ', '.join(f"p{p['page']}={p['kind']}/{p.get('word_source')}" for p in info['pages'])
    print(f"pdf_kind={info['pdf_kind']} method={info['method']} pages: {pages}")
    for note in info['notes']:
        print('NOTE:', note)
    for section in sections:
        flag = ' (review)' if section['needs_review'] else ''
        print(f"p{section['page']} SECTION {section['title']!r} [{section['reason']}]{flag}")
    for field in fields:
        flag = ' (review)' if field['needs_review'] else ''
        how = field.get('label_source') or field['answer_method']
        print(f"p{field['page']} {field['key']:28} {field['label']!r:45} {field['type']:8} "
              f"{field['source']}/{how}{flag}")
    print(f'{len(fields)} fields, {len(sections)} sections. Saved {args.fields} and {args.boxes} '
          '(red = label, blue = answer area, green = section).')


if __name__ == '__main__':
    main()

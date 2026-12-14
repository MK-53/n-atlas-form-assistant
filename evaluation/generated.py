"""Helpers for scoring the generated forms (make_test_pdfs.py): page coordinates, the type each
truth field should get, an answer that fits it, and a fillable form read the way stage 1 reads it."""


def to_px(rect, truth, render):
    """Ground-truth rect (PDF points, bottom-left origin) -> pixels of the page render."""
    width_pt, height_pt = truth['page_size_pt']
    sx, sy = render.shape[1] / width_pt, render.shape[0] / height_pt
    return [rect[0] * sx, (height_pt - rect[3]) * sy, rect[2] * sx, (height_pt - rect[1]) * sy]


def expected_type(truth_field, fillable):
    # A fillable text field with no format hint or type words is plain text, never 'unknown'.
    if fillable and truth_field['type'] == 'unknown' and truth_field['style'] in ('line', 'box'):
        return 'text'
    # On a flat page a combo box is an empty rectangle: its options are not visible.
    if not fillable and truth_field['style'] == 'combo':
        return 'unknown'
    # A group of options (radio or checkboxes, even Yes/No) is 'choice' on PDFs.
    if len(truth_field.get('options') or []) >= 2 and truth_field['style'] != 'combo':
        return 'choice'
    return truth_field['type']


def example_answer(truth_field):
    if truth_field.get('options'):
        return truth_field['options'][-1]
    return {'date': '01/02/2026', 'number': '42', 'email': 'a.b@example.com',
            'phone': '08030000000'}.get(truth_field['type'], 'Lagos')


def fillable_form(path):
    """A generated fillable PDF -> its form_fields.json object (no LayoutLM)."""
    from ocr import prepare_pages
    from pdf_fields import link_fields, read_acroform
    from pdf_input import describe_pdf, read_pdf_words
    items = read_pdf_words(path, ocr_images=False)
    fields, _ = link_fields(read_acroform(path), items, prepare_pages(path), use_layoutlm=False)
    return {'form': {'pdf_kind': 'fillable', 'pages': describe_pdf(path)['pages']},
            'fields': fields, 'sections': []}

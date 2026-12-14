"""Build docs/N-ATLAS_Code_Guide.pdf from docs/guide/N-ATLAS_Code_Guide.html with headless Chrome.

Chrome draws the page numbers (CSS @page margin boxes) and makes the PDF outline from the
headings. The table of contents gets its page numbers in a second pass: the first PDF's outline
says on which page each heading landed, those numbers are written into a copy of the HTML, and
that copy is printed again. Chrome keeps Hausa and Yoruba letters (ƙ ɗ ẹ ọ ṣ) as real text.

Usage (from the project folder):  .venv\\Scripts\\python.exe docs\\guide\\build_guide.py
Needs Google Chrome or Microsoft Edge (or set CHROME to its path) and pypdf (in requirements.txt).
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'N-ATLAS_Code_Guide.html'
OUTPUT = HERE.parent / 'N-ATLAS_Code_Guide.pdf'
BROWSERS = [r'C:\Program Files\Google\Chrome\Application\chrome.exe',
            r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe',
            r'C:\Program Files\Microsoft\Edge\Application\msedge.exe']
TOC_ENTRY = re.compile(r'(<a href="#([\w-]+)">.*?</a><span class="dots"></span><span class="pg">)(\d*)(</span>)')


def browser():
    for path in [os.environ.get('CHROME')] + BROWSERS:
        if path and Path(path).is_file():
            return path
    sys.exit('Chrome or Edge not found; set CHROME to its full path.')


def print_pdf(html, pdf):
    profile = tempfile.mkdtemp(prefix='guide-chrome-')
    try:
        subprocess.run([browser(), '--headless', '--disable-gpu', '--no-pdf-header-footer',
                        '--generate-pdf-document-outline', f'--user-data-dir={profile}',
                        f'--print-to-pdf={pdf}', html.as_uri()],
                       check=True, capture_output=True, timeout=180)
    finally:
        shutil.rmtree(profile, ignore_errors=True)


def heading_pages(pdf):
    """{heading title: page number (1-based)} from the PDF outline Chrome writes."""
    from pypdf import PdfReader
    reader = PdfReader(str(pdf))
    pages = {}

    def walk(items):
        for item in items:
            if isinstance(item, list):
                walk(item)
            else:
                title = ' '.join(item.title.split())
                half = len(title) // 2
                if len(title) % 2 == 0 and title[:half] == title[half:]:
                    title = title[:half]   # Chrome doubles the title of a heading moved to a new page
                pages.setdefault(title, reader.get_destination_page_number(item) + 1)
    walk(reader.outline)
    return pages, len(reader.pages)


def heading_titles(html):
    """{id: title text} of every heading that has an id."""
    titles = {}
    for hid, inner in re.findall(r'<h[23][^>]*\bid="([\w-]+)"[^>]*>(.*?)</h[23]>', html, re.S):
        text = re.sub(r'<[^>]+>', '', inner)
        text = text.replace('&amp;', '&').replace('&lt;', '<').replace('&gt;', '>')
        titles[hid] = ' '.join(text.split())
    return titles


def with_page_numbers(html, pages):
    titles = heading_titles(html)
    missing = []

    def put(match):
        number = pages.get(titles.get(match.group(2), ''))
        if number is None:
            missing.append(match.group(2))
            return match.group(0)
        return f'{match.group(1)}{number}{match.group(4)}'
    result = TOC_ENTRY.sub(put, html)
    if missing:
        print('WARNING: no page found for', ', '.join(missing))
    return result


def main():
    html = SOURCE.read_text(encoding='utf-8')
    work = HERE / '_build.html'          # next to the source, so img/ and guide.css resolve
    first = HERE / '_pass1.pdf'
    try:
        work.write_text(html, encoding='utf-8')
        print_pdf(work, first)
        pages, count = heading_pages(first)
        for attempt in range(3):         # numbers can change the layout; repeat until stable
            work.write_text(with_page_numbers(html, pages), encoding='utf-8')
            print_pdf(work, OUTPUT)
            again, count = heading_pages(OUTPUT)
            if again == pages:
                break
            pages = again
    finally:
        for path in (work, first):
            path.unlink(missing_ok=True)
    print(f'{OUTPUT} ({count} pages)')


if __name__ == '__main__':
    main()

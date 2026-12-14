"""Session files on disk and background jobs in memory.

One session = one uploaded PDF, in .sessions/<id>/:
    <name>.pdf            the upload (fill_form writes <name>_filled.pdf next to it)
    meta.json             file name, hash, language, notices
    form.json             layout.analyse_form's output
    explanations_<lang>.json
    answers.json          field id -> English answer (only answers the user accepted)
    pages/<n>.png         page previews
Analysis and explanations are also kept in .sessions/cache/<sha256 of the PDF>/, so the same file
is not analysed or explained twice. Everything is deleted with "Delete my data", and
automatically when a session has not been used for KEEP_MINUTES. Answers and transcripts are
never logged. JSON is UTF-8 without a BOM.
"""
import hashlib
import json
import os
import re
import secrets
import shutil
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SESSIONS_DIR = Path(os.environ.get('NATLAS_UI_SESSIONS') or ROOT / '.sessions')
KEEP_MINUTES = float(os.environ.get('NATLAS_UI_KEEP_MINUTES') or 120)
SESSION_ID = re.compile(r'^[A-Za-z0-9_-]{16,64}$')


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with open(tmp, 'w', encoding='utf-8', newline='\n') as file:
        json.dump(data, file, indent=2, ensure_ascii=False)
        file.write('\n')
    os.replace(tmp, path)


def read_json(path, default=None):
    try:
        with open(path, encoding='utf-8') as file:
            return json.load(file)
    except FileNotFoundError:
        return default


def safe_stem(filename):
    """'My Form (2024).PDF' -> 'My_Form_(2024)': letters, digits, - _ ( ) only."""
    stem = Path(filename or '').stem
    stem = re.sub(r'[^\w\-()]+', '_', stem, flags=re.ASCII).strip('._')[:60]
    return stem or 'form'


class Session:
    def __init__(self, folder):
        self.dir = Path(folder)
        self.id = self.dir.name
        self.root = self.dir.parent

    @property
    def meta(self):
        return read_json(self.dir / 'meta.json', {})

    def update_meta(self, **changes):
        meta = self.meta
        meta.update(changes)
        write_json(self.dir / 'meta.json', meta)

    @property
    def pdf(self):
        return self.dir / f"{self.meta['stem']}.pdf"

    @property
    def cache(self):
        return self.root / 'cache' / self.meta['sha256']

    def touch(self):
        os.utime(self.dir, None)

    # Analysis and explanations: read from the cache, written to both.
    def form(self):
        return read_json(self.dir / 'form.json') or read_json(self.cache / 'form.json')

    def save_form(self, form):
        write_json(self.dir / 'form.json', form)
        write_json(self.cache / 'form.json', form)

    def explanations(self, language):
        name = f'explanations_{language}.json'
        return read_json(self.dir / name) or read_json(self.cache / name)

    def save_explanations(self, language, data):
        """Written after each question while they are explained (form.complete False until the
        last). Nothing is written for a session deleted meanwhile, so its folder is not made again."""
        if not self.dir.is_dir():
            return
        name = f'explanations_{language}.json'
        write_json(self.dir / name, data)
        write_json(self.cache / name, data)

    def pages_dir(self):
        return self.cache / 'pages'

    def answers(self):
        return read_json(self.dir / 'answers.json', {})

    def save_answers(self, answers):
        write_json(self.dir / 'answers.json', answers)


class Store:
    def __init__(self, root=None):
        self.root = Path(root or SESSIONS_DIR)
        self.lock = threading.Lock()

    def create(self, filename, data):
        session_id = secrets.token_urlsafe(18)
        folder = self.root / session_id
        folder.mkdir(parents=True)
        session = Session(folder)
        stem = safe_stem(filename)
        (folder / f'{stem}.pdf').write_bytes(data)
        write_json(folder / 'meta.json', {
            'name': Path(filename or 'form.pdf').name, 'stem': stem,
            'sha256': hashlib.sha256(data).hexdigest(), 'created': time.time(),
            'language': 'english', 'notices': []})
        return session

    def get(self, session_id):
        if not SESSION_ID.match(session_id or ''):
            return None
        folder = self.root / session_id
        if not (folder / 'meta.json').is_file():
            return None
        session = Session(folder)
        session.touch()
        return session

    def sessions(self):
        if not self.root.is_dir():
            return []
        return [Session(p) for p in self.root.iterdir()
                if p.is_dir() and p.name != 'cache' and SESSION_ID.match(p.name)]

    def delete(self, session):
        """Remove the session, and its file's cache unless another session uses the same file."""
        sha = session.meta.get('sha256')
        shutil.rmtree(session.dir, ignore_errors=True)
        if sha and not any(s.meta.get('sha256') == sha for s in self.sessions()):
            shutil.rmtree(self.root / 'cache' / sha, ignore_errors=True)

    def delete_old(self, keep_minutes=None):
        """Delete sessions unused for keep_minutes, and caches no session uses any more."""
        limit = time.time() - 60 * (KEEP_MINUTES if keep_minutes is None else keep_minutes)
        removed = 0
        for session in self.sessions():
            try:
                old = session.dir.stat().st_mtime < limit
            except FileNotFoundError:
                continue
            if old:
                self.delete(session)
                removed += 1
        used = {s.meta.get('sha256') for s in self.sessions()}
        cache = self.root / 'cache'
        if cache.is_dir():
            for folder in cache.iterdir():
                if folder.name not in used and folder.stat().st_mtime < limit:
                    shutil.rmtree(folder, ignore_errors=True)
        return removed


class Job:
    def __init__(self, kind, session_id):
        self.id = secrets.token_urlsafe(12)
        self.kind, self.session_id = kind, session_id
        self.state = 'running'          # running, done, failed
        self.message = 'Starting'
        self.step, self.steps = 0, 0
        self.result, self.error = None, None

    def say(self, message, step=None, steps=None):
        self.message = message
        if step is not None:
            self.step = step
        if steps is not None:
            self.steps = steps

    def is_running(self):
        return self.state == 'running'

    def as_json(self):
        return {'id': self.id, 'kind': self.kind, 'state': self.state, 'message': self.message,
                'step': self.step, 'steps': self.steps, 'result': self.result, 'error': self.error}


class Jobs:
    def __init__(self):
        self.jobs = {}

    def start(self, kind, session_id, work, friendly, **attributes):
        """Run work(job) in a thread. A failure shows friendly(error), never a stack trace; only
        the error's type is logged, since a message may hold an answer. attributes are set on the
        job before it starts (e.g. language=, found again by running())."""
        job = Job(kind, session_id)
        for name, value in attributes.items():
            setattr(job, name, value)
        self.jobs[job.id] = job

        def run():
            try:
                job.result = work(job)
                job.state = 'done'
            except Exception as error:
                print(f'[ui] {kind} job failed: {type(error).__name__}', flush=True)
                job.error = friendly(error)
                job.state = 'failed'
        threading.Thread(target=run, name=f'job-{kind}', daemon=True).start()
        return job

    def get(self, job_id):
        return self.jobs.get(job_id)

    def running(self, session_id, kind, **match):
        """The running job of this kind for the session (with these attributes), or None."""
        for job in self.jobs.values():
            if job.session_id == session_id and job.kind == kind and job.is_running()                     and all(getattr(job, k, None) == v for k, v in match.items()):
                return job
        return None

    def forget(self, session_id):
        for job_id in [j.id for j in self.jobs.values() if j.session_id == session_id]:
            self.jobs.pop(job_id, None)

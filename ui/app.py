"""FastAPI app: one page (ui/static) and a JSON API over ui.pipeline.Pipeline.

Steps: upload and analyse -> language (and N-ATLaS explanations) -> answers (typed in English, or
spoken or written in the user's language and then accepted by the user) -> fill. Slow work runs as a background job the page polls.

Explanations are saved after each question, so the questions are shown as soon as the first is
explained and the rest follow in the background: the question on screen first (the page says
which, see looking_at), then the ones after it.
"""
import asyncio
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException

from ui.pipeline import MISSING, NOT_LOADED, READY, Pipeline
from ui.store import KEEP_MINUTES, Jobs, Store

STATIC = Path(__file__).resolve().parent / 'static'
MAX_WRITTEN = 500       # letters in an answer written in the user's language


class FreshStaticFiles(StaticFiles):
    """The page's CSS and JS, checked with the server on every load (ETag), so an edit shows
    on a normal refresh instead of the browser's saved copy."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers['Cache-Control'] = 'no-cache'
        return response


MAX_UPLOAD_MB = 30
PHOTO_SUFFIXES = ('.jpg', '.jpeg', '.png')
PHOTO_MAGIC = (bytes([0xFF, 0xD8, 0xFF]), bytes([0x89]) + b"PN")   # JPEG, PNG
LANGUAGES = {'english': 'English', 'hausa': 'Hausa', 'yoruba': 'Yoruba', 'igbo': 'Igbo'}
JANITOR_SECONDS = 300
# A model unused this long is freed (the next step that needs it loads it again); 0 = never.
IDLE_MINUTES = float(os.environ.get('NATLAS_UI_IDLE_MINUTES') or 30)
PAGE_JPEG_QUALITY = 85


class Problem(Exception):
    """An error the user can act on: shown as it is, with an HTTP status."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.message, self.status = message, status


def friendly(action):
    """error -> a message for the page. Known causes get their own words; the rest, a plain one."""
    def message(error):
        name = type(error).__name__
        if isinstance(error, Problem):
            return error.message
        if name == 'ModelNotFoundError':
            return 'A model this step needs is not installed on this computer.'
        if name == 'PortAudioError' or 'sounddevice' in type(error).__module__:
            return 'No microphone could be used. Check that one is plugged in and allowed, then try again.'
        if isinstance(error, MemoryError):
            return f'The computer ran out of memory while {action}. Close other programs and try again.'
        return f'Something went wrong while {action}. Try again; if it happens again, restart the app.'
    return message


def _boxes(field):
    widgets = (field.get('pdf') or {}).get('widgets') or []
    answer = [{'page': w.get('page', field.get('page')), 'box': w['box']} for w in widgets if w.get('box')]
    if not answer and field.get('answer_box'):
        answer = [{'page': field.get('page'), 'box': field['answer_box']}]
    return {'label': field.get('label_box'), 'answer': answer}


def client_field(field, explanation, sections):
    from explain import field_options, is_asked
    section = sections.get(field.get('section')) or {}
    data = {
        'id': field['id'], 'key': field.get('key'), 'label': field.get('label') or '(no label)',
        'type': field.get('type') or 'unknown', 'options': field_options(field),
        'multiple': bool(field.get('multiple')), 'page': field.get('page', 1),
        'section': section.get('title') if section and not section.get('needs_review') else None,
        'section_id': field.get('section') if section and not section.get('needs_review') else None,
        'needs_review': bool(field.get('needs_review')), 'asked': is_asked(field),
        'flat': not field.get('pdf_field_name'), 'long': bool(field.get('answer_lines')),
        'max_length': (field.get('pdf') or {}).get('max_length'), 'boxes': _boxes(field),
    }
    if explanation:
        data['translation'] = {
            'label': explanation.get('label_translated'),
            'explanation': explanation.get('explanation'),
            'options': {o['value']: o.get('translated') for o in explanation.get('options') or []},
            'flagged': bool(explanation.get('needs_review')),
            'failed': explanation.get('status') != 'ok'}
    return data


def complete(explanations):
    """Saved explanations with every question done (files from before 8 Nov have no flag: complete)."""
    return bool(explanations) and (explanations.get('form') or {}).get('complete', True) is not False


def _not_drawable(text):
    """Letters the flat fill's Helvetica (cp1252) cannot draw: fill_form skips such answers."""
    bad = []
    for char in str(text):
        try:
            char.encode('cp1252')
        except UnicodeEncodeError:
            if char not in bad:
                bad.append(char)
    return bad


def create_app(pipeline=None, store=None, preload=True):
    pipeline = pipeline or Pipeline()
    store = store or Store()
    jobs = Jobs()
    pending = {}            # (session id, field id) -> voice answer waiting for the user's choice
    looking = {}            # session id -> the field id on the user's screen (explained first)
    left = set()            # sessions the page left for another form: their explaining stops
    recording = {}          # session id -> (field id, Event set by Stop) while an answer is recorded

    def stop_recording(session_id, field_id=None):
        """End the session's recording (only if it is for field_id, when given) -> was one running."""
        current = recording.get(session_id)
        if current is None or (field_id is not None and current[0] != field_id):
            return False
        current[1].set()
        return True

    def janitor():
        while True:
            time.sleep(JANITOR_SECONDS)
            try:
                store.delete_old()
            except Exception as error:
                print(f'[ui] cleanup failed: {type(error).__name__}', flush=True)
            if IDLE_MINUTES > 0:
                try:
                    pipeline.unload_idle(IDLE_MINUTES * 60)
                except Exception as error:
                    print(f'[ui] freeing idle models failed: {type(error).__name__}', flush=True)

    @asynccontextmanager
    async def lifespan(app):
        store.delete_old()
        threading.Thread(target=janitor, name='janitor', daemon=True).start()
        if preload:
            threading.Thread(target=pipeline.preload, name='preload', daemon=True).start()
        yield

    app = FastAPI(title='N-ATLAS Form Assistant', docs_url=None, redoc_url=None, openapi_url=None,
                  lifespan=lifespan)
    app.state.pipeline, app.state.store, app.state.jobs, app.state.pending = pipeline, store, jobs, pending

    # ---- errors: always JSON with a message, never a stack trace ----
    @app.exception_handler(Problem)
    def on_problem(request, error):
        return JSONResponse({'error': error.message}, status_code=error.status)

    @app.exception_handler(HTTPException)
    def on_http(request, error):
        message = 'This page or file does not exist.' if error.status_code == 404 else str(error.detail)
        return JSONResponse({'error': message}, status_code=error.status_code)

    @app.exception_handler(RequestValidationError)
    def on_invalid(request, error):
        return JSONResponse({'error': 'The request was not complete. Reload the page and try again.'},
                            status_code=400)

    @app.exception_handler(Exception)
    def on_error(request, error):
        print(f'[ui] request failed: {type(error).__name__}', flush=True)
        return JSONResponse({'error': 'Something went wrong. Try again; if it happens again, restart the app.'},
                            status_code=500)

    def session_or_404(session_id):
        session = store.get(session_id)
        if session is None:
            raise Problem('This form is no longer here: it was deleted, or removed after '
                          f'{int(KEEP_MINUTES)} minutes without use. Upload it again to start over.', 404)
        return session

    def field_or_404(form, field_id):
        for field in form.get('fields') or []:
            if field['id'] == field_id:
                return field
        raise Problem('This question is not on the form.', 404)

    # ---- page ----
    @app.get('/')
    def index():
        # The CSS and JS links carry their file's change time, so a browser that kept an older
        # copy (saved before they were sent with no-cache) fetches the new one.
        page = (STATIC / 'index.html').read_text(encoding='utf-8')
        for name in ('app.css', 'app.js'):
            version = int((STATIC / name).stat().st_mtime)
            page = page.replace(f'"/static/{name}"', f'"/static/{name}?v={version}"')
        return HTMLResponse(page, headers={'Cache-Control': 'no-store'})

    app.mount('/static', FreshStaticFiles(directory=STATIC), name='static')

    @app.get('/api/status')
    def status():
        return {'models': pipeline.status(), 'keep_minutes': KEEP_MINUTES,
                'languages': LANGUAGES}

    # ---- step 1: upload and analyse ----
    @app.post('/api/sessions')
    async def upload(file: UploadFile = File(...)):
        data = await file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
        name = file.filename or ''
        if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
            raise Problem(f'This file is larger than {MAX_UPLOAD_MB} MB. Choose a smaller file.')
        if Path(name).suffix.lower() in PHOTO_SUFFIXES and data[:3] in PHOTO_MAGIC:
            # a photo of a paper form: cleaned and kept as a one-page scanned PDF from here on
            from ocr import photo_to_pdf
            try:
                data = await asyncio.to_thread(photo_to_pdf, data)
            except ValueError as error:
                raise Problem(str(error))
        elif not name.lower().endswith('.pdf') or b'%PDF-' not in data[:1024]:
            raise Problem('This file is not a PDF or a photo. Choose a form saved as a PDF file, '
                          'or a JPEG or PNG photo of it.')
        session = store.create(name, data)
        job = jobs.start('analyse', session.id, lambda job: analyse(session, job), friendly('reading the form'))
        return {'session': session.id, 'job': job.as_json()}

    def analyse(session, job):
        import cv2
        steps = 4
        job.say('Saved your file. Opening it', 1, steps)
        form = session.form()
        if form is None:
            job.say('Reading the words on each page. A scanned page is read with OCR, which can '
                    'take a few minutes', 2, steps)
            words = pipeline.read_words(session.pdf)
            job.say('Finding the questions and where each answer goes', 3, steps)
            form = pipeline.analyse(session.pdf, words)
        else:
            job.say('This file was read before; using that result', 3, steps)
        session.save_form(form)
        job.say('Drawing the page preview', 4, steps)
        folder = session.pages_dir()
        folder.mkdir(parents=True, exist_ok=True)
        for number, image in enumerate(pipeline.page_images(session.pdf), start=1):
            target = folder / f'{number}.jpg'
            if not target.is_file():
                ok, encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, PAGE_JPEG_QUALITY])
                if not ok:
                    raise RuntimeError('page preview could not be encoded')
                target.write_bytes(encoded.tobytes())
        job.say('Done', steps, steps)
        return summary(session)

    def summary(session):
        meta, form = session.meta, session.form() or {}
        language = meta.get('language', 'english')
        saved = (session.explanations(language) or {}) if language != 'english' else {}
        explained = saved.get('explanations', {})
        running = jobs.running(session.id, 'explain', language=language)
        sections = {s['id']: s for s in form.get('sections') or []}
        fields = [client_field(f, explained.get(f['id']), sections) for f in form.get('fields') or []]
        pages = [{'page': p['page'], 'width': p['width_px'], 'height': p['height_px'],
                  'url': f"/api/sessions/{session.id}/pages/{p['page']}.jpg"}
                 for p in (form.get('form') or {}).get('pages') or []]
        answers = session.answers()
        return {'session': session.id, 'name': meta.get('name'), 'stem': meta.get('stem'),
                'analysed': bool(form), 'pdf_kind': (form.get('form') or {}).get('pdf_kind'),
                'field_count': len(fields), 'asked_count': sum(f['asked'] for f in fields),
                'pages': pages, 'fields': [f for f in fields if f['asked']],
                'language': language, 'explained': complete(saved),
                'explaining': running.as_json() if running else None,
                'explained_count': len(explained), 'notices': meta.get('notices', []),
                'answers': {fid: answers[fid] for fid in answers},
                'filled': (session.dir / f"{meta.get('stem')}_filled.pdf").is_file()}

    @app.get('/api/jobs/{job_id}')
    def job_status(job_id: str):
        job = jobs.get(job_id)
        if job is None:
            raise Problem('This task is no longer running. Reload the page.', 404)
        return job.as_json()

    @app.get('/api/sessions/{session_id}')
    def get_session(session_id: str):
        return summary(session_or_404(session_id))

    @app.get('/api/sessions/{session_id}/pages/{number}.jpg')
    def page_image(session_id: str, number: int):
        path = session_or_404(session_id).pages_dir() / f'{number}.jpg'
        if not path.is_file():
            raise Problem('This page preview is not ready.', 404)
        return FileResponse(path, media_type='image/jpeg', headers={'Cache-Control': 'no-store'})

    @app.delete('/api/sessions/{session_id}')
    def delete_session(session_id: str):
        session = store.get(session_id)
        if session is not None:
            store.delete(session)
        stop_recording(session_id)
        jobs.forget(session_id)
        for key in [k for k in pending if k[0] == session_id]:
            pending.pop(key, None)
        looking.pop(session_id, None)
        left.discard(session_id)
        return {'deleted': True}

    @app.post('/api/sessions/{session_id}/leave')
    def leave_session(session_id: str):
        """The page went on to another form ("Use another form"). This form's questions stop being
        explained, so N-ATLaS works for the new form only (it answers one call at a time). The
        files stay until they are deleted or removed after KEEP_MINUTES, like any session."""
        left.add(session_id)
        looking.pop(session_id, None)
        stop_recording(session_id)
        return {'left': True}

    # ---- step 2: language ----
    @app.post('/api/sessions/{session_id}/language')
    async def choose_language(session_id: str, request: Request):
        session = session_or_404(session_id)
        body = await request.json()
        language = str(body.get('language', '')).strip().lower()
        if body.get('field'):
            looking[session.id] = str(body['field'])
        left.discard(session.id)            # the page is back on this form
        if language not in LANGUAGES:
            raise Problem('Choose English, Hausa, Yoruba or Igbo.')
        if language in pipeline.asr_languages() and pipeline.status()['asr'][language] == NOT_LOADED:
            # ready by the time the first answer is spoken; it replaces another language's model
            threading.Thread(target=pipeline.load_asr, args=(language,), name='load-asr', daemon=True).start()
        if language == 'english' or complete(session.explanations(language)):
            session.update_meta(language=language)
            return {'language': language, 'job': None, 'summary': summary(session)}
        if not pipeline.natlas_present():
            notice = ('The N-ATLaS language model is not installed on this computer, so the questions '
                      'are shown in English only.')
            session.update_meta(language='english', notices=[notice])
            return {'language': 'english', 'job': None, 'notice': notice, 'summary': summary(session)}
        form = session.form()
        if not form:
            raise Problem('Read the form first (step 1).')
        # the page shows this language's questions from now on; another language's job stops
        session.update_meta(language=language, notices=[])
        job = jobs.running(session.id, 'explain', language=language) or jobs.start(
            'explain', session.id, lambda job: explain(session, form, language, job),
            friendly('explaining the questions'), language=language)
        return {'language': language, 'job': job.as_json()}

    @app.post('/api/sessions/{session_id}/looking-at')
    async def looking_at(session_id: str, request: Request):
        """The page says which question is on screen; it is explained next if it is not yet."""
        session = session_or_404(session_id)
        field = (await request.json()).get('field')
        if field:
            looking[session.id] = str(field)
        return {'ok': True}

    def explain(session, form, language, job):
        from explain import is_asked
        asked = [f['id'] for f in form.get('fields') or [] if is_asked(f)]
        total = len(asked)
        earlier = session.explanations(language) or {}
        done = dict(earlier.get('explanations') or {})      # a stopped run goes on where it was
        if pipeline.status()['natlas'] != READY:
            job.say('Loading the N-ATLaS language model. The first time takes about a minute', len(done), total)
        else:
            job.say(f'Explaining question {len(done) + 1} of {total}', len(done), total)

        def stopped():
            return (store.get(session.id) is None or session.meta.get('language') != language
                    or session.id in left)

        def pick(waiting):
            """The question on screen, else the first after it, else the first before it."""
            ids = [f['id'] for f in waiting]
            wanted = looking.get(session.id)
            if wanted in ids:
                return waiting[ids.index(wanted)]
            place = asked.index(wanted) if wanted in asked else -1
            later = [f for f in waiting if asked.index(f['id']) > place]
            return (later or waiting)[0]

        def progress(entry, seconds):
            done[entry['id']] = entry
            if stopped():
                return
            session.save_explanations(language, {
                'form': {'language': language, 'complete': False}, 'explanations': done, 'skipped': []})
            message = f'Explaining question {len(done) + 1} of {total}' if len(done) < total else 'Saving'
            job.say(message, len(done), total)
        result = pipeline.explain(form, language, progress, pick=pick, done=done, stop=stopped)
        if not stopped():
            session.save_explanations(language, result)
        job.say('Done', total, total)
        return summary(session) if store.get(session.id) else None

    # ---- step 3: answers ----
    @app.put('/api/sessions/{session_id}/answers/{field_id}')
    async def save_answer(session_id: str, field_id: str, request: Request):
        session = session_or_404(session_id)
        field = field_or_404(session.form() or {}, field_id)
        value = (await request.json()).get('value')
        if isinstance(value, list):
            value = [str(v).strip() for v in value if str(v).strip()]
            if not field.get('multiple'):
                raise Problem('Choose one option for this question.')
        elif value is not None:
            value = str(value).strip()
        answers = session.answers()
        if value in (None, '', []):
            answers.pop(field_id, None)
            problem = None
        else:
            answers[field_id] = value
            problem = None if isinstance(value, list) else pipeline.problem(field, value)
        session.save_answers(answers)
        pending.pop((session.id, field_id), None)
        return {'saved': field_id in answers, 'value': answers.get(field_id), 'problem': problem,
                'letters': _not_drawable(value) if field.get('pdf_field_name') is None and isinstance(value, str) else []}

    def answer_context(session, form, field, language):
        """The section title (None when the section is unsure) and the field's explanation in
        language, which N-ATLaS is given with a spoken or written answer."""
        explained = (session.explanations(language) or {}).get('explanations', {})
        sections = {s['id']: s for s in form.get('sections') or []}
        section = sections.get(field.get('section')) or {}
        title = None if section.get('needs_review') else section.get('title')
        return title, explained.get(field['id'])

    @app.post('/api/sessions/{session_id}/written/{field_id}')
    async def write_answer(session_id: str, field_id: str, request: Request):
        """An answer typed in Hausa, Yoruba or Igbo: put into English as a spoken one is (no
        microphone or speech model), then waits for "Use this answer" like a spoken one."""
        session = session_or_404(session_id)
        form = session.form() or {}
        field = field_or_404(form, field_id)
        language = session.meta.get('language', 'english')
        if language not in pipeline.asr_languages():
            raise Problem('Writing an answer in your language works in Hausa, Yoruba or Igbo. Choose one '
                          'of them in step 2, or type the answer in English.', 409)
        text = str((await request.json()).get('text') or '').strip()
        if not text:
            raise Problem('Write the answer first.')
        if len(text) > MAX_WRITTEN:
            raise Problem(f'Write a shorter answer (at most {MAX_WRITTEN} letters).')
        title, explanation = answer_context(session, form, field, language)
        pending.pop((session.id, field_id), None)

        def work(job):
            job.say('Turning it into English', 1, 1)
            shown = voice_result(field, pipeline.english(field, text, language, title, explanation))
            shown['written'] = True
            if shown['english'] is not None:
                pending[(session.id, field_id)] = shown
            return shown
        job = jobs.start('voice', session.id, work, friendly('putting the answer into English'))
        return {'job': job.as_json()}

    @app.post('/api/sessions/{session_id}/voice/{field_id}')
    def record_answer(session_id: str, field_id: str):
        session = session_or_404(session_id)
        form = session.form() or {}
        field = field_or_404(form, field_id)
        language = session.meta.get('language', 'english')
        if language not in pipeline.asr_languages():
            raise Problem('Speaking an answer works in Hausa, Yoruba or Igbo. Choose one of them in step 2, '
                          'or type the answer.', 409)
        if pipeline.status()['asr'][language] == MISSING:
            raise Problem(f'The {LANGUAGES[language]} speech model is not installed on this computer. '
                          'Type the answer instead.', 409)
        title, explanation = answer_context(session, form, field, language)
        pending.pop((session.id, field_id), None)
        stop_recording(session.id)          # one recording per page: an older one ends
        stopped = threading.Event()         # set by Stop (or by leaving the form); made before the
        recording[session.id] = (field_id, stopped)     # job starts, so an early Stop is not lost

        def work(job):
            job.say('Listening. Speak your answer, then press Stop', 1, 3)
            try:
                audio = pipeline.record(stopped.is_set)
            finally:
                if recording.get(session.id, (None, None))[1] is stopped:
                    recording.pop(session.id, None)
            if not len(audio):
                return {'status': 'no_speech', 'transcript': '', 'english': None,
                        'reasons': ['Nothing was heard. Press the microphone button, speak, then press Stop.']}
            loading = '' if pipeline.status()['asr'][language] == READY else ' (loading the speech model first)'
            job.say('Writing down what you said' + loading, 2, 3)
            try:
                from voice_answers import guard_repeats
                heard = pipeline.transcribe(audio, language, guard_repeats(field))
            finally:
                del audio           # the recording is never kept, on disk or in memory
            job.say('Turning it into English', 3, 3)
            entry = pipeline.english(field, heard['text'], language, title, explanation,
                                     heard.get('cuts_in_speech', 0), heard.get('repeated', False))
            shown = voice_result(field, entry)
            if shown['english'] is not None:
                pending[(session.id, field_id)] = shown
            return shown
        job = jobs.start('voice', session.id, work, friendly('listening to the answer'))
        return {'job': job.as_json()}

    @app.post('/api/sessions/{session_id}/voice/{field_id}/stop')
    def stop_answer(session_id: str, field_id: str):
        """The Stop button: the recording ends within FRAME_SECONDS and the answer is written down
        as usual (the voice job's result). Nothing to stop (it already ended) is not an error."""
        return {'stopped': stop_recording(session_id, field_id)}

    def voice_result(field, entry):
        from explain import field_options
        options = field_options(field)
        english = entry.get('english')
        reasons = []
        for reason in entry.get('reasons') or []:
            if reason.startswith('ModelNotFoundError'):
                reason = 'The N-ATLaS language model is not installed, so this answer could not be put into English.'
            elif reason.split(':')[0].endswith('Error'):
                reason = 'The answer could not be put into English.'
            reasons.append(reason)
        return {'status': entry.get('status'), 'transcript': entry.get('transcript') or '',
                'english': english, 'reasons': reasons,
                'matched_option': english if options and english in options else None,
                'method': entry.get('method')}

    @app.post('/api/sessions/{session_id}/voice/{field_id}/use')
    def use_voice_answer(session_id: str, field_id: str):
        session = session_or_404(session_id)
        field = field_or_404(session.form() or {}, field_id)
        heard = pending.pop((session.id, field_id), None)
        if heard is None:
            raise Problem('There is no spoken answer waiting for this question. Record it again.', 409)
        answers = session.answers()
        answers[field_id] = [heard['english']] if field.get('multiple') else heard['english']
        session.save_answers(answers)
        return {'saved': True, 'value': answers[field_id], 'problem': pipeline.problem(field, heard['english'])}

    @app.delete('/api/sessions/{session_id}/voice/{field_id}')
    def drop_voice_answer(session_id: str, field_id: str):
        pending.pop((session_or_404(session_id).id, field_id), None)
        return {'dropped': True}

    # ---- step 4: fill ----
    @app.get('/api/sessions/{session_id}/fill/check')
    def fill_check(session_id: str):
        session = session_or_404(session_id)
        form = session.form() or {}
        answers = session.answers()
        warnings = []
        for field in form.get('fields') or []:
            value = answers.get(field['id'])
            if isinstance(value, str) and field.get('pdf_field_name') is None:
                letters = _not_drawable(value)
                if letters:
                    warnings.append({'id': field['id'], 'label': field.get('label'), 'letters': letters})
        return {'answers': len(answers), 'warnings': warnings}

    @app.post('/api/sessions/{session_id}/fill')
    def fill(session_id: str):
        session = session_or_404(session_id)
        form = session.form()
        if not form:
            raise Problem('Read the form first (step 1).')
        answers = session.answers()
        if not answers:
            raise Problem('There are no answers yet. Answer at least one question in step 3.')

        def work(job):
            job.say('Writing your answers into the form and checking each one', 1, 2)
            report, out = pipeline.fill(session.pdf, form, answers)
            job.say('Done', 2, 2)
            return fill_summary(form, answers, report, out)
        job = jobs.start('fill', session.id, work, friendly('filling the form'))
        return {'job': job.as_json()}

    def fill_summary(form, answers, report, out):
        labels = {f['id']: f.get('label') or f['id'] for f in form.get('fields') or []}
        written, refused, empty = [], [], 0
        for entry in report:
            fid = entry.get('id')
            item = {'id': fid, 'label': labels.get(fid, fid)}
            if entry.get('status') == 'filled':
                written.append(dict(item, value=entry.get('value', answers.get(fid)),
                                    warning=entry.get('warning'), needs_review=bool(entry.get('needs_review'))))
            elif fid in answers or entry.get('status') == 'refused':
                refused.append(dict(item, value=answers.get(fid), reason=entry.get('reason') or 'not written'))
            else:
                empty += 1
        return {'written': written, 'refused': refused, 'empty': empty, 'filename': out.name}

    @app.get('/api/sessions/{session_id}/filled.pdf')
    def filled_pdf(session_id: str, download: int = 0):
        session = session_or_404(session_id)
        path = session.dir / f"{session.meta['stem']}_filled.pdf"
        if not path.is_file():
            raise Problem('The form has not been filled yet.', 404)
        disposition = 'attachment' if download else 'inline'
        return FileResponse(path, media_type='application/pdf', headers={
            'Content-Disposition': f'{disposition}; filename="{path.name}"', 'Cache-Control': 'no-store'})

    return app

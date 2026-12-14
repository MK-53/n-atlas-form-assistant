"""The UI's only door to the pipeline: each method calls an existing function unchanged.

    read_words      ocr.read_form                       words with boxes (text layer or OCR)
    analyse         layout.analyse_form                 fields, sections, PDF kind
    page_images     ocr.prepare_pages                   the page images the boxes refer to
    explain         explain.explain_fields              N-ATLaS labels and explanations
    record          asr.record_answer                   one answer from the microphone (until Stop)
    transcribe      asr.transcribe_detail               speech -> Hausa, Yoruba or Igbo text
    english         voice_answers.english_answer        that text -> checked English answer
    problem         fill_form._flat_problem             would fill_form refuse this answer?
    fill            fill_form.fill_form                 writes <name>_filled.pdf and the report

Tests replace this object with a fake, so no model is needed there. N-ATLaS is loaded at start
(preload, in a background thread). One speech model is in memory at a time (asr.load_model): the
one for the language chosen in step 2 is loaded then (load_asr), and replaces any other. Each
model is used by one caller at a time.

Idle models are freed: unload_idle (called by the app's cleanup thread) frees each of N-ATLaS,
the speech model, and stage 1's PaddleOCR + LayoutLM + cached page images that has not been
used for a while and is not in use. The next call that needs one loads it again.
"""
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

# A model is 'missing' (no file), 'not_loaded', 'loading', 'ready' or 'failed'.
MISSING, NOT_LOADED, LOADING, READY, FAILED = 'missing', 'not_loaded', 'loading', 'ready', 'failed'


class Pipeline:
    def __init__(self):
        self._status = {'natlas': NOT_LOADED}
        self._asr_state = {}        # language -> LOADING or FAILED; READY comes from asr itself
        self._locks = {'natlas': threading.Lock(), 'asr': threading.Lock()}
        self._mic = threading.Lock()
        self.clock = time.monotonic                 # tests replace it
        self._gate = threading.Lock()               # guards _busy and _last_used; held while freeing
        self._busy = {name: 0 for name in self.MODEL_GROUPS}
        self._last_used = {name: self.clock() for name in self.MODEL_GROUPS}

    # ---- freeing idle models ----
    MODEL_GROUPS = ('natlas', 'asr', 'stage1')

    @contextmanager
    def _using(self, name):
        """Mark a model group in use for the length of a call; its idle time starts after it."""
        with self._gate:
            self._busy[name] += 1
        try:
            yield
        finally:
            with self._gate:
                self._busy[name] -= 1
                self._last_used[name] = self.clock()

    def _loaded(self, name):
        """Is anything of this group in memory? A module never imported holds nothing."""
        modules = sys.modules
        if name == 'natlas':
            return 'model' in modules and modules['model'].is_loaded()
        if name == 'asr':
            return 'asr' in modules and modules['asr'].loaded_language() is not None
        return any(m in modules and modules[m].is_loaded() for m in ('ocr', 'layout_lm'))

    def _unload(self, name):
        if name == 'natlas':
            sys.modules['model'].unload_model()
            self._status['natlas'] = NOT_LOADED
        elif name == 'asr':
            sys.modules['asr'].unload_model()
        else:
            for module, free in (('ocr', 'unload_ocr'), ('layout_lm', 'unload_model')):
                if module in sys.modules:
                    getattr(sys.modules[module], free)()

    def unload_idle(self, idle_seconds):
        """Free each model group unused for idle_seconds and not in use now -> the groups freed."""
        freed = []
        with self._gate:
            now = self.clock()
            for name in self.MODEL_GROUPS:
                if self._busy[name] == 0 and now - self._last_used[name] >= idle_seconds                         and self._loaded(name):
                    self._unload(name)
                    freed.append(name)
        return freed

    # ---- models ----
    def natlas_present(self):
        from model import model_path
        return model_path().is_file()

    def asr_languages(self):
        from asr import ASR_MODELS
        return list(ASR_MODELS)

    def asr_present(self, language):
        from asr import is_installed
        return is_installed(language)

    def asr_loaded(self):
        from asr import loaded_language
        return loaded_language()

    def status(self):
        """{'natlas': state, 'asr': {language: state}}."""
        natlas = self._status['natlas'] if self.natlas_present() else MISSING
        loaded = self.asr_loaded()
        speech = {}
        for language in self.asr_languages():
            if not self.asr_present(language):
                speech[language] = MISSING
            elif language in self._asr_state:
                speech[language] = self._asr_state[language]
            else:
                speech[language] = READY if language == loaded else NOT_LOADED
        return {'natlas': natlas, 'asr': speech}

    def preload(self):
        """Load N-ATLaS if its file is here. Never raises."""
        import model
        if not self.natlas_present():
            return
        self._status['natlas'] = LOADING
        try:
            with self._using('natlas'), self._locks['natlas']:
                model.load_model()
            self._status['natlas'] = READY
        except Exception:
            self._status['natlas'] = FAILED

    def load_asr(self, language):
        """Load the speech model for `language` (replacing any other) if its files are here.
        Never raises; status() shows the outcome."""
        import asr
        if not self.asr_present(language):
            return
        self._asr_state[language] = LOADING
        try:
            with self._using('asr'), self._locks['asr']:
                asr.load_model(language)
            self._asr_state.pop(language, None)
        except Exception:
            self._asr_state[language] = FAILED

    def ask(self, messages, max_new_tokens=300, **sampling):
        """model.ask, one call at a time (llama.cpp is not safe to share between threads).
        sampling: model.ask's temperature and seed (explain.py's retry)."""
        from model import ask
        with self._using('natlas'), self._locks['natlas']:
            reply = ask(messages, max_new_tokens, **sampling)
        self._status['natlas'] = READY
        return reply

    # ---- stage 1 ----
    def read_words(self, pdf):
        from ocr import read_form
        with self._using('stage1'):
            return read_form(str(pdf), True)

    def analyse(self, pdf, words):
        from layout import analyse_form
        with self._using('stage1'):
            return analyse_form(str(pdf), words)

    def page_images(self, pdf):
        from ocr import prepare_pages
        with self._using('stage1'):
            return prepare_pages(str(pdf), True)

    # ---- stage 4 ----
    def explain(self, form, language, progress=None, **order):
        """order: explain_fields' pick, done and stop (the UI explains the question on screen first)."""
        from explain import explain_fields
        from model import model_path
        result = explain_fields(form, language, ask=self.ask, progress=progress, **order)
        result['form']['model'] = model_path().name   # explain_fields names a custom ask by its function
        return result

    # ---- spoken answers ----
    def record(self, stop=None):
        """stop: true once the user pressed Stop (pressed while waiting for the microphone, the
        recording ends as soon as it starts)."""
        from asr import record_answer
        with self._mic:
            return record_answer(stop)

    def transcribe(self, audio, language, guard_repeats=False):
        from asr import transcribe_detail
        with self._using('asr'), self._locks['asr']:
            # loads the model if needed; noise reduction unless ASR_DENOISE=0
            heard = transcribe_detail(audio, language=language, guard_repeats=guard_repeats)
        self._asr_state.pop(language, None)
        return heard

    def english(self, field, transcript, language, section=None, explanation=None, cuts_in_speech=0,
                repeated=False):
        from voice_answers import english_answer
        return english_answer(field, transcript, language, self.ask, section, explanation, cuts_in_speech,
                              repeated)

    # ---- stage 2 ----
    def problem(self, field, answer):
        from fill_form import _flat_problem
        return _flat_problem(field, answer)

    def fill(self, pdf, form, answers):
        from fill_form import fill_form, filled_path
        report = fill_form(str(pdf), form, answers)
        return report, Path(filled_path(str(pdf)))

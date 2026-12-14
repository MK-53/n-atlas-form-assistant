"""Speech to text in Hausa, Yoruba or Igbo with NCAIR's ASR models, on CPU, offline.
(NCAIR1/Hausa-ASR, NCAIR1/Yoruba-ASR, NCAIR1/Igbo-ASR; each a Whisper Small fine-tune.)

THIS IS THE COMMENTED VERSION OF asr-1.py. Every public function name is the same, so other files
can still `import asr`-style from it. One behaviour is new: AUDIO OVERLAP. When a long recording
has to be cut inside speech, the next piece starts OVERLAP_SECONDS earlier so no word is lost at
the seam, and the repeated words are removed when the texts are joined (OVERLAP_SECONDS = 0 gives
the old behaviour exactly).

WHAT IT DOES
    It turns speech into text in that language and nothing more (voice_answers.py does the rest).

THE PIPELINE (read the file top to bottom in this order)
    audio in
      -> [optional] noise reduction            (section 6)
      -> mono, 16 kHz                          (section 4)
      -> silence check                         (section 4)
      -> split into <= 30 s pieces at pauses   (section 5; overlapped when a cut lands in speech)
      -> model turns each piece into text      (section 7, with the optional repeat guard)
      -> join the pieces (drop words repeated in an overlap), check for repeats    (section 7)
    For live use, section 8 first records one answer and picks out the voice nearest the device.

SETUP (the models are gated on Hugging Face; download each once, with your own account)
    1. accept the terms on https://huggingface.co/NCAIR1/Hausa-ASR (and Yoruba-ASR, Igbo-ASR)
    2. hf auth login                          (paste a read token; it stays on this machine)
    3. python asr.py --lang hausa --download  (into models/Hausa-ASR, about 1 GB each)
    After that nothing reaches the network: each model loads from its folder under models/ only.

USAGE
    python asr.py [--lang L] AUDIO_FILE [...]  (wav, flac, ogg, mp3: anything libsndfile reads)
    python asr.py [--lang L] --record 5        (speak for 5 seconds into the default microphone)
    python asr.py [--lang L] --verify          (files present, model loads, one call on silence and a tone)
    L is hausa (the default), yoruba or igbo.
    --denoise       takes steady background noise out first (off by default; ASR_DENOISE=1 turns it
                    on everywhere, the UI too).
    --guard-repeats decodes without repeated phrases (voice_answers and the UI use it for answers
                    that are words, not numbers).

CONTENTS
    1. Config                        constants you can tune
    2. Model management              find, load, unload (one model in memory at a time)
    3. Download                      one-time fetch + SHA256 check
    4. Audio preparation             mono, resample to 16 kHz, silence check
    5. Splitting long audio          cut at pauses so no word is split; overlap if a cut is in speech
    6. Noise reduction (optional)    remove steady background noise
    7. Transcription                 the model call, repeat guard, repeat detection, stitching overlaps
    8. Recording                     fixed-length and "listen until the answer ends"
    9. Verify and command line
"""
import argparse
import gc
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np


# =====================================================================================
# 1. CONFIG
#    Everything tunable lives here. The thresholds are the author's choices, not
#    benchmarked values: test them on your own recordings before trusting them.
# =====================================================================================

# Where the models live: a "models" folder next to this file.
MODELS_DIR = Path(__file__).resolve().parent / 'models'

# One entry per language:
#   repo - the Hugging Face repo (its name is also the folder name under models/)
#   env  - an environment variable that can point to a different folder
#   flag - Whisper's language flag. Whisper has no Igbo, so the Igbo model gets None and
#          decodes the way it was fine-tuned.
ASR_MODELS = {
    'hausa': {'name': 'Hausa', 'repo': 'NCAIR1/Hausa-ASR', 'env': 'HAUSA_ASR_PATH', 'flag': 'hausa'},
    'yoruba': {'name': 'Yoruba', 'repo': 'NCAIR1/Yoruba-ASR', 'env': 'YORUBA_ASR_PATH', 'flag': 'yoruba'},
    'igbo': {'name': 'Igbo', 'repo': 'NCAIR1/Igbo-ASR', 'env': 'IGBO_ASR_PATH', 'flag': None},
}
DEFAULT_LANGUAGE = 'hausa'

# --- Audio format the model expects ---
SAMPLE_RATE = 16000          # Whisper models take 16 kHz audio
MAX_SECONDS = 30             # Whisper's window; longer audio is cut into pieces of at most this
MIN_PIECE_SECONDS = 10       # a cut is looked for between this and MAX_SECONDS into each piece
FRAME_SECONDS = 0.1          # loudness is measured per frame of this length
PAUSE_SHARE = 0.15           # a frame quieter than this share of the loud frames (90th pct) is a pause
MIN_SECONDS = 0.5            # shorter audio is not transcribed
SILENCE_RMS = 0.005          # quieter audio (float samples in -1..1) is not transcribed

# --- Overlap between pieces of long audio ---
# A cut in a PAUSE splits no word, so those pieces simply follow each other. When there is no
# pause and the cut has to go inside speech, a word may be split. So the next piece starts this
# much EARLIER than the cut: the words around the cut are then heard whole by one piece or the
# other, and join_overlapping() removes the words both pieces heard. 0 turns overlap off.
# (It is kept well under MIN_PIECE_SECONDS, so every piece still moves forward.)
OVERLAP_SECONDS = 2.0
# Most words join_overlapping() will compare at a seam (2 s of speech is roughly 4-8 words).
MAX_OVERLAP_WORDS = 15

# --- Recording one answer (used by take_answer) ---
# Stop after this much silence once speech has started; give up when nothing is said for
# START_TIMEOUT; never record more than MAX_ANSWER_SECONDS.
END_SILENCE_SECONDS = 1.5
END_PAUSE_KEEP_SECONDS = 0.3 # of that closing silence, this much stays in the recording (not clipped)
START_TIMEOUT_SECONDS = 10
MAX_ANSWER_SECONDS = 90
NOISE_SECONDS = 0.3          # the first frames set the noise floor
SPEECH_OVER_NOISE = 3        # speech is louder than this many times the noise floor

# --- Picking the voice close to the device in a noisy room ---
# One microphone cannot tell voices apart by direction, but by level it can: a voice at 30 cm
# is about 15-20 dB louder than one 2-3 m away.
SPEECH_BAND_HZ = (150, 4000) # loudness is measured in this band, so hum and rumble do not count
ROOM_SECONDS = 3             # the room level is the median of this much of the latest audio before speech
START_SECONDS = 0.2          # speech must stay over the threshold this long to start (not a cough or a bang)
NEAR_SHARE = 0.25            # a frame below this share of the speaker's own level (-12 dB) is not theirs
HANGOVER_SECONDS = 0.2       # kept around each of the speaker's frames (soft word starts and ends)
LEAD_SECONDS = 0.3           # kept before the speaker starts
OTHER_GAIN = 0.1             # what is not the speaker is turned down to this (-20 dB), not cut out

# --- Decoding ---
MAX_NEW_TOKENS = 200         # the most words/pieces the model may produce for one 30 s piece

# Whisper can get stuck repeating a phrase until it runs out of words. For answers that are
# words (names, addresses, occupations) decoding is told not to repeat itself (settings from the
# Yoruba ASR notebook a teammate tried). NOT for numbers, phone numbers and dates: "0803 0803"
# or "biyu biyu biyu" are real answers there; a repeat is flagged instead (looks_repeated).
REPEAT_GUARD = {'repetition_penalty': 1.2, 'no_repeat_ngram_size': 4}
# A transcript looks stuck when one word comes this many times in a row (more than a phone
# number has of one digit), or a phrase of 2 to 6 words this many times in a row.
REPEAT_WORD_RUN = 8
REPEAT_PHRASE_RUN = 3

# --- Noise reduction (optional) ---
# Spectral gating with the noisereduce package, as in the same notebook: steady noise such as a
# fan or a generator is taken out before transcription. OFF by default: Whisper models were
# trained on noisy audio and the gating can leave artefacts that make them worse, so it is to be
# measured on real recordings first. On with --denoise, or ASR_DENOISE=1 for the UI.
DENOISE_ENV = 'ASR_DENOISE'
DENOISE_DECREASE = 0.85      # how much of the noise is taken out (1 = all)

# --- Download ---
# Only what inference needs: the repo also holds training leftovers (optimizer.pt alone is
# 1.9 GB, plus scheduler, RNG states and training arguments).
DOWNLOAD_FILES = ['config.json', 'generation_config.json', 'preprocessor_config.json',
                  'pytorch_model.bin', 'tokenizer.json', 'tokenizer_config.json', 'vocab.json',
                  'merges.txt', 'normalizer.json', 'added_tokens.json', 'special_tokens_map.json',
                  'README.md']
WEIGHTS_FILE = 'pytorch_model.bin'   # the big file; it arrives last, so its presence means "complete"

# The ONE model held in memory, as (language, processor, model). None when nothing is loaded.
_MODEL = None


class ModelNotFoundError(FileNotFoundError):
    """Raised when a language's model has not been downloaded yet."""


# =====================================================================================
# 2. MODEL MANAGEMENT
#    Find a model on disk, load it offline, keep only one in memory (each is ~1 GB).
# =====================================================================================

def config(language=DEFAULT_LANGUAGE):
    """The ASR_MODELS entry for a language name; a clear error for an unknown one."""
    key = str(language).strip().lower()
    if key not in ASR_MODELS:
        raise ValueError(f'no speech model for {language!r}; choose one of: {", ".join(ASR_MODELS)}')
    return ASR_MODELS[key]


def model_dir(language=DEFAULT_LANGUAGE):
    """The folder holding the model: the environment variable if it is set, else models/<name>."""
    entry = config(language)
    return Path(os.environ.get(entry['env']) or MODELS_DIR / entry['repo'].split('/')[1])


def is_installed(language=DEFAULT_LANGUAGE):
    """The config and the weights are both there (the weights arrive last in a download)."""
    path = model_dir(language)
    return (path / 'config.json').is_file() and (path / WEIGHTS_FILE).is_file()


def loaded_language():
    """The language whose model is in memory, or None."""
    return _MODEL[0] if _MODEL else None


def load_model(language=DEFAULT_LANGUAGE):
    """(processor, model) for `language`, from its local folder; never touches the network.

    It stays in memory until another language's model is asked for, which replaces it: each is
    about 1 GB, next to N-ATLaS. (Trade-off: switching language is slower, RAM stays low.)"""
    global _MODEL
    key = str(language).strip().lower()
    entry = config(key)
    # Only do work if nothing is loaded, or a DIFFERENT language is loaded.
    if _MODEL is None or _MODEL[0] != key:
        os.environ['HF_HUB_OFFLINE'] = '1'          # force offline: no network calls from here on
        path = model_dir(key)
        if not is_installed(key):
            raise ModelNotFoundError(
                f'{entry["name"]} ASR model not found in {path}\n'
                f'Accept the terms on https://huggingface.co/{entry["repo"]}, run `hf auth login`, '
                f'then `python asr.py --lang {key} --download`; or set {entry["env"]} to the model folder.')
        if _MODEL is not None:      # free the previous model BEFORE the next one loads
            _MODEL = None
            gc.collect()
        # Imported here, not at the top, so `import asr` stays fast and light.
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        processor = AutoProcessor.from_pretrained(str(path), local_files_only=True)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(str(path), local_files_only=True)
        model.eval()                # inference mode: no training behaviour such as dropout
        _MODEL = (key, processor, model)
    return _MODEL[1:]


def unload_model():
    """Free the speech model in memory, if any; the next transcription loads it again."""
    global _MODEL
    if _MODEL is not None:
        _MODEL = None
        gc.collect()


# =====================================================================================
# 3. DOWNLOAD
#    One-time fetch of the gated model, then a fingerprint check of the weights.
# =====================================================================================

def sha256(path, chunk=1 << 20):
    """SHA256 fingerprint of a file, read 1 MB at a time so a 1 GB file never sits in memory."""
    digest = hashlib.sha256()
    with open(path, 'rb') as file:
        for block in iter(lambda: file.read(chunk), b''):
            digest.update(block)
    return digest.hexdigest()


def download(language=DEFAULT_LANGUAGE, target=None):
    """Fetch the inference files with the token saved by `hf auth login` (the terms must be
    accepted), then check the weights against the SHA256 the Hub publishes for them."""
    # Plain HTTPS: the Xet transfer stalled at 0 bytes on this network (3 Nov 2026).
    os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
    from huggingface_hub import HfApi, snapshot_download
    repo = config(language)['repo']
    target = Path(target or model_dir(language))
    info = HfApi().model_info(repo, files_metadata=True)
    # revision=info.sha pins the download to one exact version of the repo.
    snapshot_download(repo, revision=info.sha, local_dir=str(target), allow_patterns=DOWNLOAD_FILES)
    # Compare our copy of the weights with the fingerprint the Hub publishes.
    published = next(s.lfs.sha256 for s in info.siblings if s.rfilename == WEIGHTS_FILE)
    actual = sha256(target / WEIGHTS_FILE)
    if actual != published:
        raise RuntimeError(f'{WEIGHTS_FILE}: SHA256 {actual} does not match the published {published}')
    print(f'revision {info.sha}; {WEIGHTS_FILE} SHA256 matches the Hub: {actual}')
    return target


# =====================================================================================
# 4. AUDIO PREPARATION
#    The model wants mono, 16 kHz audio, and must never be asked to "transcribe" silence
#    (it would invent words).
# =====================================================================================

def to_mono(audio):
    """Stereo (samples x channels) -> mono by averaging the channels; mono passes through."""
    audio = np.asarray(audio, dtype=np.float32)
    return audio.mean(axis=1) if audio.ndim == 2 else audio


def resample(audio, rate, target=SAMPLE_RATE):
    """Mono float32 audio at `rate` -> `target` Hz.

    Going DOWN (e.g. 44.1 kHz -> 16 kHz): low-pass first with a windowed sinc filter, so
    frequencies above the new limit do not fold back into the speech band (aliasing). Then
    interpolate to the new number of samples."""
    audio = np.asarray(audio, dtype=np.float32)
    if rate == target or len(audio) == 0:
        return audio
    if rate > target:
        cutoff = 0.5 * target / rate                     # in cycles per input sample
        taps = np.arange(-64, 65)                        # a 129-tap filter
        kernel = 2 * cutoff * np.sinc(2 * cutoff * taps) * np.hamming(len(taps))
        audio = np.convolve(audio, kernel / kernel.sum(), mode='same').astype(np.float32)
    count = int(round(len(audio) * target / rate))
    return np.interp(np.linspace(0, len(audio) - 1, count), np.arange(len(audio)), audio).astype(np.float32)


def is_speech(audio):
    """False for audio too short or too quiet to hold speech (it is not sent to the model)."""
    long_enough = len(audio) >= MIN_SECONDS * SAMPLE_RATE
    loud_enough = float(np.sqrt(np.mean(audio ** 2))) >= SILENCE_RMS     # RMS = average loudness
    return long_enough and loud_enough


def read_audio(path):
    """An audio file -> (float32 samples, sample rate)."""
    import soundfile
    audio, rate = soundfile.read(str(path), dtype='float32', always_2d=False)
    return audio, rate


# =====================================================================================
# 5. SPLITTING LONG AUDIO
#    Whisper handles 30 s at most. Cut longer audio at PAUSES so no word is split.
# =====================================================================================

def frame_loudness(audio):
    """RMS loudness of each FRAME_SECONDS (0.1 s) frame: one number per frame."""
    step = int(FRAME_SECONDS * SAMPLE_RATE)             # samples per frame (1600)
    count = len(audio) // step
    frames = audio[:count * step].reshape(count, step) if count else np.zeros((0, step))
    return np.sqrt(np.mean(frames ** 2, axis=1))


def _longest_pause(pause, first, last):
    """Among frames first..last, the longest run of pause frames -> (length, start) or None.
    On a tie the LATER run wins, which keeps pieces long."""
    best, run, run_start = None, 0, None
    for frame in range(first, last):
        if pause[frame]:
            run_start = frame if run == 0 else run_start     # a new run begins here
            run += 1
            if best is None or run >= best[0]:
                best = (run, run_start)
        else:
            run = 0                                          # speech: the run is broken
    return best


def split(audio):
    """Audio -> [(piece, cut_in_speech)], each piece at most MAX_SECONDS (Whisper's window).

    Each cut goes in the middle of the longest pause between MIN_PIECE_SECONDS and MAX_SECONDS
    into the piece, so no word is cut. A pause is a frame quieter than PAUSE_SHARE of the loud
    frames (relative, so a noisy microphone still has pauses). With no pause in that stretch the
    cut goes at the quietest frame of its last 5 s and cut_in_speech is True: a word may be
    split there.

    OVERLAP: after a cut in speech the next piece starts OVERLAP_SECONDS BEFORE the cut, so the two
    pieces share that stretch of audio. So cut_in_speech=True on a piece also means "the next piece
    overlaps this one". After a cut in a pause the next piece starts exactly at the cut."""
    size = MAX_SECONDS * SAMPLE_RATE
    if len(audio) <= size:                              # short enough: one piece, nothing to cut
        return [(audio, False)]

    step = int(FRAME_SECONDS * SAMPLE_RATE)
    loudness = frame_loudness(audio)
    # A frame is a "pause" if it is very quiet compared with the loud parts (90th percentile),
    # but never below the absolute silence floor. Relative, so a noisy mic still has pauses.
    pause = loudness < max(SILENCE_RMS, PAUSE_SHARE * float(np.percentile(loudness, 90)))

    result, start = [], 0
    while len(audio) - start > size:                    # more than one window of audio left
        # Look for a cut between 10 s and 30 s into this piece (in frame numbers).
        first, last = (start + MIN_PIECE_SECONDS * SAMPLE_RATE) // step, (start + size) // step
        best = _longest_pause(pause, first, last)
        if best:
            cut, in_speech = (best[1] + best[0] / 2) * step, False   # middle of the longest pause
        else:
            # No pause at all: cut at the quietest frame of the last 5 s (reversed so the later
            # frame wins a tie), and flag it: a word may be damaged.
            tail = loudness[last - 5 * SAMPLE_RATE // step:last][::-1]
            cut, in_speech = (last - int(np.argmin(tail)) - 0.5) * step, True
        cut = int(cut)
        result.append((audio[start:cut], in_speech))
        # A cut in a pause: the next piece starts at the cut. A cut in speech: it starts
        # OVERLAP_SECONDS earlier, so a word split by the cut is heard whole in the next piece.
        # (Clamped to half of MIN_PIECE_SECONDS so the start always moves forward.)
        overlap = int(min(OVERLAP_SECONDS, MIN_PIECE_SECONDS / 2) * SAMPLE_RATE)
        start = cut - overlap if in_speech else cut
    result.append((audio[start:], False))               # whatever is left is the last piece
    return result


def pieces(audio):
    """Just the audio pieces from split(), without the in-speech flags."""
    return [piece for piece, _ in split(audio)]


# =====================================================================================
# 6. NOISE REDUCTION (optional, off by default)
# =====================================================================================

def denoise_default():
    """Noise reduction is on only when ASR_DENOISE is 1, true or yes."""
    return os.environ.get(DENOISE_ENV, '').strip().lower() in ('1', 'true', 'yes')


def reduce_noise(audio):
    """Steady background noise taken out of 16 kHz mono audio (spectral gating, noisereduce)."""
    try:
        import noisereduce
    except ImportError:
        raise RuntimeError('Noise reduction needs the noisereduce package: '
                           '.venv\\Scripts\\python.exe -m pip install noisereduce') from None
    return noisereduce.reduce_noise(y=audio, sr=SAMPLE_RATE, prop_decrease=DENOISE_DECREASE).astype(np.float32)


# =====================================================================================
# 7. TRANSCRIPTION
#    The model call, the repeat guard, and the whole pipeline wrapped in one function.
# =====================================================================================

def _generate(processor, model, audio, flag=None, guard_repeats=False):
    """One piece of audio (<= 30 s) -> (text, whether decoding stopped at MAX_NEW_TOKENS)."""
    import torch
    # Turn the waveform into the log-mel "features" Whisper reads.
    features = processor(audio, sampling_rate=SAMPLE_RATE, return_tensors='pt').input_features
    extra = dict(REPEAT_GUARD) if guard_repeats else {}      # repetition penalties, if asked for
    with torch.inference_mode():                             # no gradients: faster, less memory
        ids = None
        if flag:                                             # Hausa/Yoruba: tell Whisper the language
            try:
                ids = model.generate(features, language=flag, task='transcribe',
                                     max_new_tokens=MAX_NEW_TOKENS, **extra)
            except (ValueError, TypeError):                  # a model that does not take the language flag
                pass
        if ids is None:                                      # Igbo (no flag), or the flag was refused
            ids = model.generate(features, max_new_tokens=MAX_NEW_TOKENS, **extra)
    text = processor.batch_decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()
    # If the output used up every allowed token, decoding probably ran away: report it.
    return text, ids.shape[-1] >= MAX_NEW_TOKENS


def looks_repeated(text):
    """True when a transcript repeats itself the way a stuck decoder does: one word REPEAT_WORD_RUN
    times in a row, or a phrase of 2-6 words REPEAT_PHRASE_RUN times in a row."""
    import re
    words = re.findall(r'\w+', str(text or '').casefold())
    # Check 1: the same single word many times in a row.
    run = 1
    for i in range(1, len(words)):
        run = run + 1 if words[i] == words[i - 1] else 1
        if run >= REPEAT_WORD_RUN:
            return True
    # Check 2: a phrase of 2 to 6 words repeated back to back. (A phrase of one repeated
    # word, like "biyu biyu", is skipped here on purpose: len(set(phrase)) > 1.)
    for size in range(2, 7):
        for start in range(len(words) - size * REPEAT_PHRASE_RUN + 1):
            phrase = words[start:start + size]
            if len(set(phrase)) > 1 and all(words[start + k * size:start + (k + 1) * size] == phrase
                                            for k in range(1, REPEAT_PHRASE_RUN)):
                return True
    return False


def join_overlapping(previous, new):
    """Join the texts of two pieces whose audio overlapped, saying the overlap's words only once.

    The end of `previous` and the start of `new` are the same stretch of speech, so they should
    hold the same words. The longest run of words that ends `previous` and starts `new` is kept
    once (case and punctuation ignored). Because the first piece was cut inside speech, its last
    word may be half heard, and the second piece may start in the middle of a word; so for runs
    of 2 or more words, ONE word at either edge may differ and is dropped. Runs of a single word
    must match exactly, so a real repeat ("biyu biyu") is never thrown away by mistake.
    If nothing matches, the two texts are simply joined (a word may then be said twice)."""
    import re
    if not previous or not new:
        return previous or new
    old, fresh = previous.split(), new.split()
    norm = lambda words: [re.sub(r'\W+', '', word.casefold()) for word in words]
    a, b = norm(old), norm(fresh)
    for run in range(min(len(a), len(b), MAX_OVERLAP_WORDS), 0, -1):       # longest match first
        # drop: ignore the last word of `previous`; skip: ignore the first word of `new`.
        for drop, skip in ([(0, 0)] if run == 1 else [(0, 0), (1, 0), (0, 1), (1, 1)]):
            end = len(a) - drop
            if end >= run and a[end - run:end] == b[skip:skip + run]:
                return ' '.join(old[:end] + fresh[skip + run:])
    return ' '.join(old + fresh)


def transcribe_detail(audio, sampling_rate=SAMPLE_RATE, language=DEFAULT_LANGUAGE, guard_repeats=False,
                      denoise=None):
    """Mono or stereo float audio -> {'text', 'seconds', 'pieces', 'cuts_in_speech', 'repeated',
    'denoised'}. text is '' for silence or audio too short; cuts_in_speech counts the cuts made
    inside speech (audio over MAX_SECONDS with no pause to cut at); the pieces overlap there by
    OVERLAP_SECONDS and join_overlapping() stitches their texts, so a word is rarely lost.
    guard_repeats: decode with REPEAT_GUARD (for answers that are words, not numbers).
    denoise: take steady noise out first (None: ASR_DENOISE decides; off by default).
    repeated: the text looks stuck (looks_repeated) or decoding ran to MAX_NEW_TOKENS."""
    # Step 1: mono, 16 kHz.
    audio = resample(to_mono(audio), int(sampling_rate))
    detail = {'text': '', 'seconds': round(len(audio) / SAMPLE_RATE, 2), 'pieces': 0, 'cuts_in_speech': 0,
              'repeated': False, 'denoised': False}
    # Step 2: silence or too short -> return empty text without loading or calling the model.
    if not is_speech(audio):
        return detail
    # Step 3: optional noise reduction (an explicit True/False wins over the environment setting).
    if denoise if denoise is not None else denoise_default():
        audio = reduce_noise(audio)
        detail['denoised'] = True
    # Step 4: cut into pieces the model can take.
    parts = split(audio)
    # Step 5: transcribe each piece that actually holds speech.
    processor, model = load_model(language)
    flag = config(language)['flag']
    # Pieces are joined as they come. If the previous piece ended on a cut inside speech, this
    # piece started OVERLAP_SECONDS earlier, so its first words repeat the previous piece's last
    # words; join_overlapping() drops the repeat. Otherwise the texts are just put side by side.
    text, ran_to_limit, overlapped = '', False, False
    for piece, in_speech in parts:
        if is_speech(piece):
            heard, full = _generate(processor, model, piece, flag, guard_repeats)
            ran_to_limit = ran_to_limit or full
            text = join_overlapping(text, heard) if overlapped else ' '.join(t for t in (text, heard) if t)
        overlapped = in_speech and OVERLAP_SECONDS > 0      # does the NEXT piece overlap this one?
    # Step 6: fill in the report.
    detail.update(text=text, pieces=len(parts), cuts_in_speech=sum(in_speech for _, in_speech in parts),
                  repeated=looks_repeated(text) or ran_to_limit)
    return detail


def transcribe(audio, sampling_rate=SAMPLE_RATE, language=DEFAULT_LANGUAGE, guard_repeats=False, denoise=None):
    """Mono or stereo float audio -> text in `language` ('' for silence or audio too short)."""
    return transcribe_detail(audio, sampling_rate, language, guard_repeats, denoise)['text']


def transcribe_file(path, language=DEFAULT_LANGUAGE, guard_repeats=False, denoise=None):
    """Read an audio file, then transcribe it."""
    audio, rate = read_audio(path)
    return transcribe(audio, rate, language, guard_repeats, denoise)


# =====================================================================================
# 8. RECORDING
#    record(): a fixed number of seconds.
#    record_answer(): listen until the person has finished answering, and favour the voice
#    closest to the microphone (for a noisy room).
# =====================================================================================

def record(seconds):
    """Record from the default microphone at 16 kHz mono -> float32 samples."""
    import sounddevice
    audio = sounddevice.rec(int(seconds * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1,
                            dtype='float32')
    sounddevice.wait()
    return audio[:, 0]


def band_loudness(block, rate=SAMPLE_RATE):
    """RMS of `block` counting only SPEECH_BAND_HZ (hum, rumble and hiss left out)."""
    if len(block) == 0:
        return 0.0
    spectrum = np.fft.rfft(block)                           # frequency content of the block
    freqs = np.fft.rfftfreq(len(block), 1 / rate)           # the frequency of each bin
    band = (freqs >= SPEECH_BAND_HZ[0]) & (freqs <= SPEECH_BAND_HZ[1])   # keep 150-4000 Hz only
    return float(np.sqrt(2 * np.sum(np.abs(spectrum[band]) ** 2)) / len(block))


def focus(taken, near):
    """Frames and which are the speaker's -> one array where everything else is turned down to
    OTHER_GAIN, so the model does not hear the room in the speaker's pauses. HANGOVER_SECONDS
    around each speaker frame stay; the gain changes smoothly from frame to frame."""
    near = np.asarray(near, dtype=bool)
    # Widen the "speaker" frames by the hangover on both sides, so soft word starts and ends survive.
    reach = int(round(HANGOVER_SECONDS / FRAME_SECONDS))
    kept = near.copy()
    for shift in range(1, reach + 1):
        kept[shift:] |= near[:-shift]
        kept[:-shift] |= near[shift:]
    # Speaker frames keep full volume; the rest are turned down (not muted).
    gains = np.where(kept, 1.0, OTHER_GAIN)
    # Place each frame's gain at its centre and interpolate between centres, so the volume
    # slides smoothly instead of clicking at frame edges.
    lengths = [len(block) for block in taken]
    centres = np.cumsum(lengths) - np.asarray(lengths) / 2
    audio = np.concatenate(taken)
    return (audio * np.interp(np.arange(len(audio)), centres, gains)).astype(np.float32)


def take_answer(blocks):
    """Frames from a microphone (float32 arrays of FRAME_SECONDS) -> the recorded answer.

    Made for a noisy room, to keep the voice close to the device:
    - the room level is the median loudness of the last ROOM_SECONDS before speech, kept up to date
      (chatter around raises it), and speech must be SPEECH_OVER_NOISE times louder for
      START_SECONDS to start;
    - once started, a frame counts as the speaker's only when it is at least NEAR_SHARE of the
      speaker's own level, so voices further away do not keep the recording going;
    - the result starts LEAD_SECONDS before the speaker, and everything that is not the speaker
      is turned down (see focus).
    Stops END_SILENCE_SECONDS after the speaker stops, or at MAX_ANSWER_SECONDS. Returns an
    empty array when nothing is said within START_TIMEOUT_SECONDS."""
    # State, kept per frame:
    #   taken - every frame received            near  - True where the frame is the speaker's
    #   room  - loudness history before speech  voice - loudness of the speaker's own frames
    #   started - has speech begun?             run   - consecutive loud frames so far
    #   quiet - seconds of silence since the speaker last spoke
    #   first - index of the frame where speech began
    taken, near, room, voice = [], [], [], []
    started, run, quiet, first = False, 0, 0.0, 0
    room_frames = int(round(ROOM_SECONDS / FRAME_SECONDS))
    start_frames = max(1, int(round(START_SECONDS / FRAME_SECONDS)))

    for block in blocks:
        block = np.asarray(block, dtype=np.float32).reshape(-1)
        taken.append(block)
        near.append(False)                                  # not the speaker until proven otherwise
        seconds = len(taken) * FRAME_SECONDS
        loud = band_loudness(block)                         # loudness in the speech band only

        # (a) The very first frames only measure the room's noise floor.
        if seconds <= NOISE_SECONDS:
            room.append(loud)
            continue

        # The speech threshold follows the room level (median of the last ROOM_SECONDS).
        threshold = max(SILENCE_RMS, SPEECH_OVER_NOISE * float(np.median(room[-room_frames:])))

        if not started:
            # (b) Waiting for speech. Keep the room level up to date, and count how many frames
            #     in a row are over the threshold; START_SECONDS of them means speech began.
            room.append(loud)
            run = run + 1 if loud >= threshold else 0
            if run >= start_frames:
                started, first = True, len(taken) - run
                near[first:] = [True] * run                 # those loud frames are the speaker's
                voice = [band_loudness(b) for b in taken[first:]]
            elif seconds >= START_TIMEOUT_SECONDS:
                return np.zeros(0, dtype=np.float32)        # nothing said in time: give up
        else:
            # (c) Speech has started. A frame is the speaker's only if it is loud enough in
            #     absolute terms AND at least NEAR_SHARE of the speaker's own typical level,
            #     which rejects voices further away.
            if loud >= max(threshold, NEAR_SHARE * float(np.median(voice))):
                near[-1], quiet = True, 0.0
                voice.append(loud)
            else:
                quiet += FRAME_SECONDS                      # the speaker paused (or stopped)
                if quiet >= END_SILENCE_SECONDS:
                    break                                   # long enough silence: the answer is over

        if seconds >= MAX_ANSWER_SECONDS:                   # hard cap on the recording length
            break

    if not started:
        return np.zeros(0, dtype=np.float32)
    # Trim: drop the trailing silence except 0.3 s, and start LEAD_SECONDS before the speaker.
    keep = len(taken) - max(0, int(round((quiet - END_PAUSE_KEEP_SECONDS) / FRAME_SECONDS)))
    lead = max(0, first - int(round(LEAD_SECONDS / FRAME_SECONDS)))
    # Turn everything that is not the speaker down, then hand back one array.
    return focus(taken[lead:keep], near[lead:keep])


def record_answer():
    """Record one spoken answer from the default microphone (see take_answer)."""
    import sounddevice
    step = int(FRAME_SECONDS * SAMPLE_RATE)                 # one frame = 0.1 s of samples
    with sounddevice.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype='float32', blocksize=step) as stream:
        def blocks():
            while True:                                     # an endless stream of 0.1 s frames;
                yield stream.read(step)[0][:, 0]            # take_answer decides when to stop
        return take_answer(blocks())


# =====================================================================================
# 9. VERIFY AND COMMAND LINE
# =====================================================================================

def verify(language=DEFAULT_LANGUAGE):
    """Files present, model loads offline, silence gives '' without a call, a tone gives a string."""
    path = model_dir(language)
    print(f'model folder: {path}')
    files = sorted(p.name for p in path.glob('*') if p.is_file())
    print('files:', ', '.join(files) or '(none)')
    start = time.time()
    load_model(language)
    print(f'loaded offline in {time.time() - start:.1f}s')
    # Silence must come back empty, and without ever reaching the model.
    silence = np.zeros(SAMPLE_RATE * 2, dtype=np.float32)
    assert transcribe(silence, language=language) == '', 'silence should give no text'
    # A 220 Hz tone is not speech, but it is loud enough to prove a real model call works.
    tone = 0.1 * np.sin(2 * np.pi * 220 * np.arange(SAMPLE_RATE * 2) / SAMPLE_RATE)
    start = time.time()
    text = transcribe(tone, language=language)
    print(f'2 s tone -> {text!r} in {time.time() - start:.1f}s (any text is fine; it only shows a call works)')


def main():
    """Command-line front end."""
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')  # ƙ, ɗ, ẹ, ọ on a cp1252 console
    parser = argparse.ArgumentParser(description='Hausa, Yoruba or Igbo speech to text (NCAIR1 ASR), offline.')
    parser.add_argument('audio', nargs='*', help='audio files to transcribe')
    parser.add_argument('--lang', default=DEFAULT_LANGUAGE, choices=list(ASR_MODELS),
                        help=f'language spoken (default {DEFAULT_LANGUAGE})')
    parser.add_argument('--record', type=float, metavar='SECONDS', help='record from the microphone')
    parser.add_argument('--save', help='with --record: also save the recording here (.wav)')
    parser.add_argument('--download', action='store_true', help=f'fetch the --lang model into {MODELS_DIR}')
    parser.add_argument('--verify', action='store_true', help='check that the --lang model loads and runs')
    parser.add_argument('--denoise', action='store_true', help='take steady background noise out first (off by default)')
    parser.add_argument('--guard-repeats', action='store_true',
                        help='decode without repeating phrases (for words; not for numbers)')
    args = parser.parse_args()
    # denoise=None means "let ASR_DENOISE decide"; the flag forces it on.
    options = dict(guard_repeats=args.guard_repeats, denoise=True if args.denoise else None)

    if args.download:
        print(f'downloaded to {download(args.lang)}')
    if args.verify:
        verify(args.lang)
    for path in args.audio:
        start = time.time()
        text = transcribe_file(path, args.lang, **options)
        print(f'{path}  ({time.time() - start:.1f}s)\n  {text or "(no speech)"}')
    if args.record:
        print(f'Speak now ({args.record:g} s)...', flush=True)
        audio = record(args.record)
        if args.save:
            import soundfile
            soundfile.write(args.save, audio, SAMPLE_RATE)
            print(f'saved {args.save}')
        start = time.time()
        text = transcribe(audio, language=args.lang, **options)
        print(f'({time.time() - start:.1f}s)\n  {text or "(no speech)"}')
    if not (args.download or args.verify or args.audio or args.record):
        parser.print_help()


if __name__ == '__main__':
    main()

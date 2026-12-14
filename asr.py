"""Speech to text in Hausa, Yoruba or Igbo with NCAIR's ASR models (NCAIR1/Hausa-ASR,
NCAIR1/Yoruba-ASR, NCAIR1/Igbo-ASR; each a Whisper Small fine-tune), on CPU, offline.

It turns speech into text in that language and nothing more (voice_answers.py does the rest).
One model is in memory at a time: asking for another language's model replaces it.

The models are gated on Hugging Face. Download each once, with your own account:
    1. accept the terms on https://huggingface.co/NCAIR1/Hausa-ASR (and Yoruba-ASR, Igbo-ASR)
    2. hf auth login                          (paste a read token; it stays on this machine)
    3. python asr.py --lang hausa --download  (into models/Hausa-ASR, about 1 GB each)
After that nothing reaches the network: each model loads from its folder under models/ only.

Usage:  python asr.py [--lang L] AUDIO_FILE [...]  (wav, flac, ogg, mp3: anything libsndfile reads)
        python asr.py [--lang L] --record 5        (speak for 5 seconds into the default microphone)
        python asr.py [--lang L] --verify          (files present, model loads, one call on silence and a tone)
L is hausa (the default), yoruba or igbo. Steady background noise is taken out first (on by default
since 10 Nov; --no-denoise, or ASR_DENOISE=0 everywhere, the UI too, turns it off). --guard-repeats decodes without repeated
phrases (voice_answers and the UI use it for answers that are words, not numbers).
"""
import argparse
import gc
import hashlib
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

# ---- Config ----
MODELS_DIR = Path(__file__).resolve().parent / 'models'
# Per language: the Hub repo (its name is also the folder under models/), the environment variable
# that overrides that folder, and Whisper's language flag. Whisper has no Igbo, so the Igbo model
# gets no flag and decodes the way it was fine-tuned.
# 'piece': the longest piece sent to the model at once (see split). Yoruba's tone marks make about
# 4.4 tokens a word (Hausa 2.2, Igbo 3.1), so 30 s of fast Yoruba could pass MAX_NEW_TOKENS.
ASR_MODELS = {
    'hausa': {'name': 'Hausa', 'repo': 'NCAIR1/Hausa-ASR', 'env': 'HAUSA_ASR_PATH', 'flag': 'hausa',
              'piece': 30},
    'yoruba': {'name': 'Yoruba', 'repo': 'NCAIR1/Yoruba-ASR', 'env': 'YORUBA_ASR_PATH', 'flag': 'yoruba',
               'piece': 20},
    'igbo': {'name': 'Igbo', 'repo': 'NCAIR1/Igbo-ASR', 'env': 'IGBO_ASR_PATH', 'flag': None, 'piece': 30},
}
DEFAULT_LANGUAGE = 'hausa'
SAMPLE_RATE = 16000          # what Whisper models take
MAX_SECONDS = 30             # Whisper's window; longer audio is cut into pieces of at most this
MIN_PIECE_SECONDS = 10       # a cut is looked for between this and the piece length into each piece
OVERLAP_SECONDS = 2.0        # a cut inside speech: the next piece starts this much earlier (0: no overlap)
MAX_OVERLAP_WORDS = 15       # the words heard twice in an overlap are looked for among this many
FRAME_SECONDS = 0.1          # loudness is measured per frame of this length
PAUSE_SHARE = 0.15           # a frame quieter than this share of the loud frames (90th pct) is a pause
MIN_SECONDS = 0.5            # shorter audio is not transcribed
SILENCE_RMS = 0.005          # quieter audio (float samples in -1..1) is not transcribed
# Recording one answer: in the UI the user ends it with a Stop button; without one (voice_answers.py)
# it stops after END_SILENCE of silence once speech has started and gives up when nothing is said
# for START_TIMEOUT. Never more than MAX_ANSWER_SECONDS either way.
END_SILENCE_SECONDS = 1.5
START_TIMEOUT_SECONDS = 10
MAX_ANSWER_SECONDS = 90
NOISE_SECONDS = 0.3          # the first frames set the noise floor
SPEECH_OVER_NOISE = 3        # speech is louder than this many times the noise floor
# Picking the voice close to the device in a noisy room. One microphone cannot tell voices apart
# by direction, but by level it can: a voice at 30 cm is about 15-20 dB louder than one 2-3 m away.
SPEECH_BAND_HZ = (150, 4000) # loudness is measured in this band, so hum and rumble do not count
ROOM_SECONDS = 3             # the room level is the median of this much of the latest audio before speech
START_SECONDS = 0.2          # speech must stay over the threshold this long to start (not a cough or a bang)
NEAR_SHARE = 0.25            # a frame below this share of the speaker's own level (-12 dB) is not theirs
HANGOVER_SECONDS = 0.2       # kept around each of the speaker's frames (soft word starts and ends)
LEAD_SECONDS = 0.3           # kept before the speaker starts
OTHER_GAIN = 0.1             # what is not the speaker is turned down to this (-20 dB), not cut out
# Tokens written per piece at most: Whisper's decoder holds 448 with the 4 prompt tokens. At 200,
# 18 s of steady Yoruba was cut short; a short answer stops long before the limit, so it costs nothing.
MAX_NEW_TOKENS = 440
# Whisper can get stuck repeating a phrase until it runs out of words. For answers that are words
# (names, addresses, occupations) decoding is told not to repeat itself (settings from the Yoruba
# ASR notebook a teammate tried). Not for numbers, phone numbers and dates: "0803 0803" or
# "biyu biyu biyu" are real answers there; a repeat is flagged instead (looks_repeated).
REPEAT_GUARD = {'repetition_penalty': 1.2, 'no_repeat_ngram_size': 4}
# A transcript looks stuck when one word comes this many times in a row (more than a phone number
# has of one digit), or a phrase of 2 to 6 words this many times in a row.
REPEAT_WORD_RUN = 8
REPEAT_PHRASE_RUN = 3
# Noise reduction (spectral gating with the noisereduce package, as in the same notebook): steady
# noise such as a fan or a generator is taken out before transcription. ON by default (owner's
# choice, 10 Nov), not yet measured: Whisper models were trained on noisy audio and the gating can
# leave artefacts that make them worse, so compare on real recordings. Off with --no-denoise, or
# ASR_DENOISE=0 (also false or no) for the UI.
DENOISE_ENV = 'ASR_DENOISE'
DENOISE_DECREASE = 0.85      # how much of the noise is taken out (1 = all)
# Only what inference needs: the repo also holds training leftovers (optimizer.pt alone is 1.9 GB,
# plus scheduler, RNG states and training arguments).
DOWNLOAD_FILES = ['config.json', 'generation_config.json', 'preprocessor_config.json',
                  'pytorch_model.bin', 'tokenizer.json', 'tokenizer_config.json', 'vocab.json',
                  'merges.txt', 'normalizer.json', 'added_tokens.json', 'special_tokens_map.json',
                  'README.md']
WEIGHTS_FILE = 'pytorch_model.bin'

_MODEL = None              # (language, processor, model): the one model in memory


class ModelNotFoundError(FileNotFoundError):
    pass


def config(language=DEFAULT_LANGUAGE):
    key = str(language).strip().lower()
    if key not in ASR_MODELS:
        raise ValueError(f'no speech model for {language!r}; choose one of: {", ".join(ASR_MODELS)}')
    return ASR_MODELS[key]


def model_dir(language=DEFAULT_LANGUAGE):
    entry = config(language)
    return Path(os.environ.get(entry['env']) or MODELS_DIR / entry['repo'].split('/')[1])


def is_installed(language=DEFAULT_LANGUAGE):
    """The config and the weights are both there (the weights arrive last in a download)."""
    path = model_dir(language)
    return (path / 'config.json').is_file() and (path / WEIGHTS_FILE).is_file()


def loaded_language():
    """The language whose model is in memory, or None."""
    return _MODEL[0] if _MODEL else None


def download(language=DEFAULT_LANGUAGE, target=None):
    """Fetch the inference files with the token saved by `hf auth login` (the terms must be
    accepted), then check the weights against the SHA256 the Hub publishes for them."""
    # Plain HTTPS: the Xet transfer stalled at 0 bytes on this network (3 Nov 2026).
    os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
    from huggingface_hub import HfApi, snapshot_download
    repo = config(language)['repo']
    target = Path(target or model_dir(language))
    info = HfApi().model_info(repo, files_metadata=True)
    snapshot_download(repo, revision=info.sha, local_dir=str(target), allow_patterns=DOWNLOAD_FILES)
    published = next(s.lfs.sha256 for s in info.siblings if s.rfilename == WEIGHTS_FILE)
    actual = sha256(target / WEIGHTS_FILE)
    if actual != published:
        raise RuntimeError(f'{WEIGHTS_FILE}: SHA256 {actual} does not match the published {published}')
    print(f'revision {info.sha}; {WEIGHTS_FILE} SHA256 matches the Hub: {actual}')
    return target


def sha256(path, chunk=1 << 20):
    digest = hashlib.sha256()
    with open(path, 'rb') as file:
        for block in iter(lambda: file.read(chunk), b''):
            digest.update(block)
    return digest.hexdigest()


def load_model(language=DEFAULT_LANGUAGE):
    """(processor, model) for `language`, from its local folder; never touches the network.
    It stays in memory until another language's model is asked for, which replaces it: each is
    about 1 GB, next to N-ATLaS."""
    global _MODEL
    key = str(language).strip().lower()
    entry = config(key)
    if _MODEL is None or _MODEL[0] != key:
        os.environ['HF_HUB_OFFLINE'] = '1'
        path = model_dir(key)
        if not is_installed(key):
            raise ModelNotFoundError(
                f'{entry["name"]} ASR model not found in {path}\n'
                f'Accept the terms on https://huggingface.co/{entry["repo"]}, run `hf auth login`, '
                f'then `python asr.py --lang {key} --download`; or set {entry["env"]} to the model folder.')
        if _MODEL is not None:      # free the previous model before the next one loads
            _MODEL = None
            gc.collect()
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        processor = AutoProcessor.from_pretrained(str(path), local_files_only=True)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(str(path), local_files_only=True)
        model.eval()
        _MODEL = (key, processor, model)
    return _MODEL[1:]


def unload_model():
    """Free the speech model in memory, if any; the next transcription loads it again."""
    global _MODEL
    if _MODEL is not None:
        _MODEL = None
        gc.collect()


def resample(audio, rate, target=SAMPLE_RATE):
    """Mono float32 audio at `rate` -> `target` Hz. Low-pass first when going down (a windowed
    sinc filter), so higher frequencies do not fold into the speech band; then interpolate."""
    audio = np.asarray(audio, dtype=np.float32)
    if rate == target or len(audio) == 0:
        return audio
    if rate > target:
        cutoff = 0.5 * target / rate                     # in cycles per input sample
        taps = np.arange(-64, 65)
        kernel = 2 * cutoff * np.sinc(2 * cutoff * taps) * np.hamming(len(taps))
        audio = np.convolve(audio, kernel / kernel.sum(), mode='same').astype(np.float32)
    count = int(round(len(audio) * target / rate))
    return np.interp(np.linspace(0, len(audio) - 1, count), np.arange(len(audio)), audio).astype(np.float32)


def to_mono(audio):
    audio = np.asarray(audio, dtype=np.float32)
    return audio.mean(axis=1) if audio.ndim == 2 else audio


def is_speech(audio):
    """False for audio too short or too quiet to hold speech (it is not sent to the model)."""
    return len(audio) >= MIN_SECONDS * SAMPLE_RATE and float(np.sqrt(np.mean(audio ** 2))) >= SILENCE_RMS


def frame_loudness(audio):
    """RMS per FRAME_SECONDS frame."""
    step = int(FRAME_SECONDS * SAMPLE_RATE)
    count = len(audio) // step
    frames = audio[:count * step].reshape(count, step) if count else np.zeros((0, step))
    return np.sqrt(np.mean(frames ** 2, axis=1))


def split(audio, seconds=MAX_SECONDS):
    """Audio -> [(piece, cut_in_speech)], each piece at most `seconds` (at most Whisper's window).

    Each cut goes in the middle of the longest pause between MIN_PIECE_SECONDS and `seconds`
    into the piece, so no word is cut. A pause is a frame quieter than PAUSE_SHARE of the loud
    frames (relative, so a noisy microphone still has pauses). With no pause in that stretch the
    cut goes at the quietest frame of its last 5 s and cut_in_speech is True: a word may be
    split there, so the next piece starts OVERLAP_SECONDS earlier (join_overlapping drops the
    words heard twice)."""
    size = min(seconds, MAX_SECONDS) * SAMPLE_RATE
    if len(audio) <= size:
        return [(audio, False)]
    step = int(FRAME_SECONDS * SAMPLE_RATE)
    loudness = frame_loudness(audio)
    pause = loudness < max(SILENCE_RMS, PAUSE_SHARE * float(np.percentile(loudness, 90)))
    result, start = [], 0
    while len(audio) - start > size:
        first, last = (start + MIN_PIECE_SECONDS * SAMPLE_RATE) // step, (start + size) // step
        best, run, run_start = None, 0, None
        for frame in range(first, last):
            if pause[frame]:
                run_start = frame if run == 0 else run_start
                run += 1
                if best is None or run >= best[0]:   # the longest pause; the later one on a tie
                    best = (run, run_start)
            else:
                run = 0
        if best:
            cut, in_speech = (best[1] + best[0] / 2) * step, False
        else:   # the quietest frame of the last 5 s (the later one on a tie), so pieces stay long
            tail = loudness[last - 5 * SAMPLE_RATE // step:last][::-1]
            cut, in_speech = (last - int(np.argmin(tail)) - 0.5) * step, True
        cut = int(cut)
        result.append((audio[start:cut], in_speech))
        start = cut - int(min(OVERLAP_SECONDS, MIN_PIECE_SECONDS / 2) * SAMPLE_RATE) if in_speech else cut
    result.append((audio[start:], False))
    return result


def join_overlapping(previous, new, min_words=1):
    """Two pieces' texts whose audio overlapped -> (one text, joined). The longest run of words
    (at most MAX_OVERLAP_WORDS, at least min_words) that ends previous and starts new is kept once;
    one word at the seam may differ (heard cut in half in one piece). joined is False when no such
    run is found: both texts are kept whole, and a word may be there twice or missing."""
    if not previous or not new:
        return previous or new, True
    old, fresh = previous.split(), new.split()
    a, b = ([re.sub(r'\W+', '', word.casefold()) for word in words] for words in (old, fresh))
    for run in range(min(len(a), len(b), MAX_OVERLAP_WORDS), max(min_words, 1) - 1, -1):
        for drop, skip in [(0, 0)] if run == 1 else [(0, 0), (1, 0), (0, 1), (1, 1)]:
            end = len(a) - drop
            if end >= run and a[end - run:end] == b[skip:skip + run]:
                return ' '.join(old[:end] + fresh[skip + run:]), True
    return ' '.join(old + fresh), False


def pieces(audio):
    return [piece for piece, _ in split(audio)]


def _generate(processor, model, audio, flag=None, guard_repeats=False):
    """One piece of audio -> (text, whether decoding stopped at MAX_NEW_TOKENS)."""
    import torch
    features = processor(audio, sampling_rate=SAMPLE_RATE, return_tensors='pt').input_features
    extra = dict(REPEAT_GUARD) if guard_repeats else {}
    with torch.inference_mode():
        ids = None
        if flag:
            try:
                ids = model.generate(features, language=flag, task='transcribe',
                                     max_new_tokens=MAX_NEW_TOKENS, **extra)
            except (ValueError, TypeError):   # a model that does not take the language flag
                pass
        if ids is None:
            ids = model.generate(features, max_new_tokens=MAX_NEW_TOKENS, **extra)
    text = processor.batch_decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()
    return text, ids.shape[-1] >= MAX_NEW_TOKENS


def denoise_default():
    """Noise reduction is on unless ASR_DENOISE is 0, false or no."""
    return os.environ.get(DENOISE_ENV, '').strip().lower() not in ('0', 'false', 'no')


def reduce_noise(audio):
    """Steady background noise taken out of 16 kHz mono audio (spectral gating, noisereduce)."""
    try:
        import noisereduce
    except ImportError:
        raise RuntimeError('Noise reduction needs the noisereduce package: '
                           '.venv\\Scripts\\python.exe -m pip install noisereduce') from None
    return noisereduce.reduce_noise(y=audio, sr=SAMPLE_RATE, prop_decrease=DENOISE_DECREASE).astype(np.float32)


def looks_repeated(text):
    """True when a transcript repeats itself the way a stuck decoder does: one word REPEAT_WORD_RUN
    times in a row, or a phrase of 2-6 words REPEAT_PHRASE_RUN times in a row."""
    import re
    words = re.findall(r'\w+', str(text or '').casefold())
    run = 1
    for i in range(1, len(words)):
        run = run + 1 if words[i] == words[i - 1] else 1
        if run >= REPEAT_WORD_RUN:
            return True
    for size in range(2, 7):
        for start in range(len(words) - size * REPEAT_PHRASE_RUN + 1):
            phrase = words[start:start + size]
            if len(set(phrase)) > 1 and all(words[start + k * size:start + (k + 1) * size] == phrase
                                            for k in range(1, REPEAT_PHRASE_RUN)):
                return True
    return False


def transcribe_detail(audio, sampling_rate=SAMPLE_RATE, language=DEFAULT_LANGUAGE, guard_repeats=False,
                      denoise=None):
    """Mono or stereo float audio -> {'text', 'seconds', 'pieces', 'cuts_in_speech', 'repeated',
    'denoised'}. text is '' for silence or audio too short; cuts_in_speech counts the cuts made
    inside speech (audio over the language's piece length with no pause to cut at) whose overlap
    could not be joined, where a word may be lost or there twice.
    guard_repeats: decode with REPEAT_GUARD (for answers that are words, not numbers).
    denoise: take steady noise out first (None: ASR_DENOISE decides; on by default).
    repeated: the text looks stuck (looks_repeated) or decoding ran to MAX_NEW_TOKENS."""
    audio = resample(to_mono(audio), int(sampling_rate))
    detail = {'text': '', 'seconds': round(len(audio) / SAMPLE_RATE, 2), 'pieces': 0, 'cuts_in_speech': 0,
              'repeated': False, 'denoised': False}
    if not is_speech(audio):
        return detail
    if denoise if denoise is not None else denoise_default():
        audio = reduce_noise(audio)
        detail['denoised'] = True
    parts = split(audio, config(language)['piece'])
    processor, model = load_model(language)
    flag = config(language)['flag']
    # a numbers answer (no repeat guard) can say the same word twice: one shared word is not an overlap
    min_words = 1 if guard_repeats else 2
    text, full, lost, overlapped = '', False, 0, False
    for piece, in_speech in parts:
        if is_speech(piece):
            heard, ran_out = _generate(processor, model, piece, flag, guard_repeats)
            full = full or ran_out
            if overlapped and OVERLAP_SECONDS > 0:
                text, joined = join_overlapping(text, heard, min_words)
                lost += not joined
            else:
                text = ' '.join(t for t in (text, heard) if t)
                lost += overlapped
        overlapped = in_speech
    detail.update(text=text, pieces=len(parts), cuts_in_speech=lost,
                  repeated=looks_repeated(text) or full)
    return detail


def transcribe(audio, sampling_rate=SAMPLE_RATE, language=DEFAULT_LANGUAGE, guard_repeats=False, denoise=None):
    """Mono or stereo float audio -> text in `language` ('' for silence or audio too short)."""
    return transcribe_detail(audio, sampling_rate, language, guard_repeats, denoise)['text']


def read_audio(path):
    """An audio file -> (float32 samples, sample rate)."""
    import soundfile
    audio, rate = soundfile.read(str(path), dtype='float32', always_2d=False)
    return audio, rate


def transcribe_file(path, language=DEFAULT_LANGUAGE, guard_repeats=False, denoise=None):
    audio, rate = read_audio(path)
    return transcribe(audio, rate, language, guard_repeats, denoise)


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
    spectrum = np.fft.rfft(block)
    freqs = np.fft.rfftfreq(len(block), 1 / rate)
    band = (freqs >= SPEECH_BAND_HZ[0]) & (freqs <= SPEECH_BAND_HZ[1])
    return float(np.sqrt(2 * np.sum(np.abs(spectrum[band]) ** 2)) / len(block))


def focus(taken, near):
    """Frames and which are the speaker's -> one array where everything else is turned down to
    OTHER_GAIN, so the model does not hear the room in the speaker's pauses. HANGOVER_SECONDS
    around each speaker frame stay; the gain changes smoothly from frame to frame."""
    near = np.asarray(near, dtype=bool)
    reach = int(round(HANGOVER_SECONDS / FRAME_SECONDS))
    kept = near.copy()
    for shift in range(1, reach + 1):
        kept[shift:] |= near[:-shift]
        kept[:-shift] |= near[shift:]
    gains = np.where(kept, 1.0, OTHER_GAIN)
    lengths = [len(block) for block in taken]
    centres = np.cumsum(lengths) - np.asarray(lengths) / 2
    audio = np.concatenate(taken)
    return (audio * np.interp(np.arange(len(audio)), centres, gains)).astype(np.float32)


def take_answer(blocks, stop=None):
    """Frames from a microphone (float32 arrays of FRAME_SECONDS) -> the recorded answer.

    Made for a noisy room, to keep the voice close to the device:
    - the room level is the median loudness of the last ROOM_SECONDS before speech, kept up to date
      (chatter around raises it), and speech must be SPEECH_OVER_NOISE times louder for
      START_SECONDS to start;
    - once started, a frame counts as the speaker's only when it is at least NEAR_SHARE of the
      speaker's own level, so voices further away do not keep the recording going;
    - the result starts LEAD_SECONDS before the speaker, and everything that is not the speaker
      is turned down (see focus).
    stop: a function that is true once the user has pressed Stop (the UI). With it, the answer
    ends there, pauses and silence before speaking do not end it, and the pause after the last
    words is cut off (0.3 s kept). Without it, the answer stops END_SILENCE_SECONDS after the
    speaker stops, and is empty when nothing is said within START_TIMEOUT_SECONDS. Never more
    than MAX_ANSWER_SECONDS. Returns an empty array when no speech was found."""
    taken, near, room, voice = [], [], [], []
    started, run, quiet, first = False, 0, 0.0, 0
    room_frames = int(round(ROOM_SECONDS / FRAME_SECONDS))
    start_frames = max(1, int(round(START_SECONDS / FRAME_SECONDS)))
    for block in blocks:
        if stop is not None and stop():
            break
        block = np.asarray(block, dtype=np.float32).reshape(-1)
        taken.append(block)
        near.append(False)
        seconds = len(taken) * FRAME_SECONDS
        loud = band_loudness(block)
        if seconds <= NOISE_SECONDS:
            room.append(loud)
            continue
        threshold = max(SILENCE_RMS, SPEECH_OVER_NOISE * float(np.median(room[-room_frames:])))
        if not started:
            room.append(loud)
            run = run + 1 if loud >= threshold else 0
            if run >= start_frames:
                started, first = True, len(taken) - run
                near[first:] = [True] * run
                voice = [band_loudness(b) for b in taken[first:]]
            elif stop is None and seconds >= START_TIMEOUT_SECONDS:
                return np.zeros(0, dtype=np.float32)
        else:
            if loud >= max(threshold, NEAR_SHARE * float(np.median(voice))):
                near[-1], quiet = True, 0.0
                voice.append(loud)
            else:
                quiet += FRAME_SECONDS
                if stop is None and quiet >= END_SILENCE_SECONDS:
                    break
        if seconds >= MAX_ANSWER_SECONDS:
            break
    if not started:
        return np.zeros(0, dtype=np.float32)
    keep = len(taken) - max(0, int(round((quiet - 0.3) / FRAME_SECONDS)))   # keep 0.3 s of the end pause
    lead = max(0, first - int(round(LEAD_SECONDS / FRAME_SECONDS)))
    return focus(taken[lead:keep], near[lead:keep])


def record_answer(stop=None):
    """Record one spoken answer from the default microphone (see take_answer; stop: the Stop
    button, checked every FRAME_SECONDS)."""
    import sounddevice
    step = int(FRAME_SECONDS * SAMPLE_RATE)
    with sounddevice.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype='float32', blocksize=step) as stream:
        def blocks():
            while True:
                yield stream.read(step)[0][:, 0]
        return take_answer(blocks(), stop)


def verify(language=DEFAULT_LANGUAGE):
    """Files present, model loads offline, silence gives '' without a call, a tone gives a string."""
    path = model_dir(language)
    print(f'model folder: {path}')
    files = sorted(p.name for p in path.glob('*') if p.is_file())
    print('files:', ', '.join(files) or '(none)')
    start = time.time()
    load_model(language)
    print(f'loaded offline in {time.time() - start:.1f}s')
    silence = np.zeros(SAMPLE_RATE * 2, dtype=np.float32)
    assert transcribe(silence, language=language) == '', 'silence should give no text'
    tone = 0.1 * np.sin(2 * np.pi * 220 * np.arange(SAMPLE_RATE * 2) / SAMPLE_RATE)
    start = time.time()
    text = transcribe(tone, language=language)
    print(f'2 s tone -> {text!r} in {time.time() - start:.1f}s (any text is fine; it only shows a call works)')


def main():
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
    parser.add_argument('--no-denoise', action='store_true', help='do not take steady background noise out first (it is by default)')
    parser.add_argument('--guard-repeats', action='store_true',
                        help='decode without repeating phrases (for words; not for numbers)')
    args = parser.parse_args()
    options = dict(guard_repeats=args.guard_repeats, denoise=False if args.no_denoise else None)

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

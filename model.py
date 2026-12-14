"""N-ATLaS (Llama-3 8B, GGUF) on CPU with llama-cpp-python: load once, ask() for a chat reply.

The model file is not in git. Put it in models/ or point N_ATLAS_MODEL_PATH at it.
Check a model file:  python model.py --verify   (GGUF header, size, SHA256, loads, one short reply)
"""
import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

# ---- Config ----
MODEL_PATH_ENV = 'N_ATLAS_MODEL_PATH'
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / 'models' / 'N-ATLaS-GGUF-Q4_K_M.gguf'
N_CTX = 4096
SEED = 0                    # fixed, so replies are repeatable (greedy needs none; a retry samples)
GGUF_MAGIC = b'GGUF'
# An 8B Llama model at Q4_K_M is about 4.6-5.0 GB; anything far outside this is not that file.
EXPECTED_SIZE_GB = (4.0, 5.5)

_MODEL = None
_SYSTEM_STATES = {}         # system message tokens -> model state after reading exactly them


class ModelNotFoundError(FileNotFoundError):
    pass


def model_path():
    return Path(os.environ.get(MODEL_PATH_ENV) or DEFAULT_MODEL_PATH)


def n_threads():
    """All logical CPUs (on the i7-10510U, 8 threads were slightly faster than its 4 cores)."""
    return max(1, os.cpu_count() or 1)


def load_model():
    """Load the GGUF model once. Raises ModelNotFoundError (saying where the file should be)."""
    global _MODEL
    if _MODEL is None:
        os.environ['HF_HUB_OFFLINE'] = '1'  # nothing here may reach the network at run time
        path = model_path()
        if not path.is_file():
            raise ModelNotFoundError(
                f'N-ATLaS model file not found: {path}\n'
                f'Put N-ATLaS-GGUF-Q4_K_M.gguf at {DEFAULT_MODEL_PATH}, '
                f'or set {MODEL_PATH_ENV} to the file\'s full path.')
        from llama_cpp import Llama
        _MODEL = Llama(model_path=str(path), n_ctx=N_CTX, n_threads=n_threads(), seed=SEED,
                       verbose=False)
    return _MODEL


def is_loaded():
    return _MODEL is not None


def unload_model():
    """Free the model (about 5 GB); the next ask() loads it again."""
    global _MODEL
    if _MODEL is not None:
        close = getattr(_MODEL, 'close', None)
        _MODEL = None
        _SYSTEM_STATES.clear()
        if close:
            close()
        import gc
        gc.collect()


def _system_tokens(llm, messages):
    """The tokens of the chat prompt up to the end of its system message (None without one)."""
    if not messages or messages[0].get('role') != 'system':
        return None
    from llama_cpp.llama_chat_format import Jinja2ChatFormatter
    text = lambda token: llm.detokenize([token], special=True).decode('utf-8')   # noqa: E731
    formatter = Jinja2ChatFormatter(template=llm.metadata['tokenizer.chat_template'],
                                    eos_token=text(llm.token_eos()), bos_token=text(llm.token_bos()))
    tokens = llm.tokenize(formatter(messages=messages[:1]).prompt.encode('utf-8'), add_bos=False, special=True)
    end = tokens.index(llm.token_eos()) + 1 if llm.token_eos() in tokens else None
    return tuple(tokens[:end]) if end else None


def _start_from_system(llm, messages):
    """Put the model in the state of having read exactly this prompt's system message (saved the
    first time, restored after), so llama-cpp-python reads only the rest of the prompt.

    Faster: the system prompt (131 tokens of explain.py's ~250) is not read again for every
    field. Repeatable: a prompt read in two pieces gives slightly different numbers than read in
    one, which can change a reply; llama-cpp-python by itself reuses whatever start the previous
    call shared, so a reply depended on the call before it (2 of 4 AFAN fields, 10 Nov). Now every
    call is read the same way: the system message, then the rest."""
    key = _system_tokens(llm, messages)
    if key is None:
        llm.reset()
        return
    if key not in _SYSTEM_STATES:
        llm.reset()
        llm.eval(list(key))
        _SYSTEM_STATES[key] = llm.save_state()   # about 10-20 MB; one per system prompt and language
    else:
        llm.load_state(_SYSTEM_STATES[key])


def ask(messages, max_new_tokens=300, temperature=0, seed=SEED):
    """Chat completion: messages = [{'role': ..., 'content': ...}, ...]. Greedy decoding by
    default (temperature 0: the most likely token each time). A temperature above 0 samples
    (llama-cpp-python's top_k 40, top_p 0.95, min_p 0.05), repeatably for a given seed on this
    machine; explain.py does that only when it asks again (RETRY_SAMPLING). The same messages give
    the same reply whatever was asked before (see _start_from_system)."""
    llm = load_model()
    _start_from_system(llm, messages)
    reply = llm.create_chat_completion(messages=messages, max_tokens=max_new_tokens,
                                       temperature=temperature, seed=seed)
    return reply['choices'][0]['message']['content'].strip()


def sha256(path, chunk=1 << 20):
    digest = hashlib.sha256()
    with open(path, 'rb') as file:
        for block in iter(lambda: file.read(chunk), b''):
            digest.update(block)
    return digest.hexdigest()


def check_file(path):
    """Problems with a model file, without loading it: [] when the header and size look right."""
    path = Path(path)
    if not path.is_file():
        return [f'{path} does not exist']
    problems = []
    with open(path, 'rb') as file:
        if file.read(4) != GGUF_MAGIC:
            problems.append('the file does not start with the GGUF magic bytes')
    size_gb = path.stat().st_size / 1e9
    low, high = EXPECTED_SIZE_GB
    if not low <= size_gb <= high:
        problems.append(f'size {size_gb:.2f} GB is outside {low}-{high} GB (Q4_K_M of an 8B model)')
    return problems


def main():
    parser = argparse.ArgumentParser(description='Check the N-ATLaS model file and that it loads.')
    parser.add_argument('--verify', action='store_true', help='header, size, SHA256, load, one reply')
    args = parser.parse_args()
    path = model_path()
    print(f'model file: {path}')
    problems = check_file(path)
    if path.is_file():
        print(f'size: {path.stat().st_size:,d} bytes')
    for problem in problems:
        print('PROBLEM:', problem)
    if problems or not args.verify:
        sys.exit(1 if problems else 0)
    print('GGUF header: ok')
    print('sha256:', sha256(path))
    start = time.time()
    load_model()
    print(f'loaded in {time.time() - start:.1f}s with n_threads={n_threads()}, n_ctx={N_CTX}')
    start = time.time()
    print('reply:', ask([{'role': 'user', 'content': 'Say "ready" and nothing else.'}], 10))
    print(f'reply took {time.time() - start:.1f}s')


if __name__ == '__main__':
    main()

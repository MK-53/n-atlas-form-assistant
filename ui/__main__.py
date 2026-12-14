"""python -m ui [--port 8765] [--no-browser] [--no-preload]

Serves the UI on 127.0.0.1 only (never on the network) and opens it in the default browser.
"""
import argparse
import os
import sys
import threading
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOST = '127.0.0.1'


def main():
    parser = argparse.ArgumentParser(prog='python -m ui', description='N-ATLAS Form Assistant, local web UI.')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--no-browser', action='store_true', help='do not open the browser')
    parser.add_argument('--no-preload', action='store_true',
                        help='load the models only when a step needs them (uses less memory at start)')
    args = parser.parse_args()
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    os.environ['HF_HUB_OFFLINE'] = '1'          # nothing may reach the network at run time
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))               # the pipeline modules live at the project root

    import uvicorn

    from ui.app import create_app
    app = create_app(preload=not args.no_preload)
    url = f'http://{HOST}:{args.port}/'
    print(f'N-ATLAS Form Assistant: {url}  (Ctrl+C to stop)', flush=True)
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    # access_log off: request lines are not needed, and nothing about the user is printed.
    uvicorn.run(app, host=HOST, port=args.port, access_log=False, log_level='warning')


if __name__ == '__main__':
    main()

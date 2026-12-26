"""Exercise a local release in isolated browsers with synthetic progress."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread

ROOT = Path(__file__).resolve().parents[1]
SUITES = ['browser', 'reader-browser', 'learning-browser', 'statistics-browser', 'llm-browser']


class Handler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def main():
    handler = partial(Handler, directory=str(ROOT / 'dist'))
    with ThreadingHTTPServer(('127.0.0.1', 0), handler) as server, TemporaryDirectory() as temp:
        Thread(target=server.serve_forever, daemon=True).start()
        env = {**os.environ, 'PORTAL_TEST_URL': f'http://127.0.0.1:{server.server_port}/'}
        output = Path(os.environ.get('PORTAL_QA_DIR', temp))
        try:
            subprocess.run(['npm', 'run', 'test:performance'], cwd=ROOT, env=env, check=True)
            for name in SUITES:
                print(f'Running {name}', flush=True)
                env['PORTAL_QA_DIR'] = str(output / name)
                subprocess.run(['node', f'tests/{name}.cjs', 'playwright', '', '@axe-core/playwright'],
                               cwd=ROOT, env=env, check=True)
        finally:
            server.shutdown()


if __name__ == '__main__':
    main()

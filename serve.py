import argparse
import json
import logging
import os
import socket
import threading
import time
import urllib.request
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOGGER = logging.getLogger('qwen-server')


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, '.js': 'text/javascript'}

    def end_headers(self):
        self.send_header('Cache-Control', 'no-store')
        super().end_headers()

    def list_directory(self, path):
        self.send_error(404)

    def log_message(self, message, *args):
        LOGGER.info('%s %s', self.client_address[0], message % args)

    def do_GET(self):
        if self.path == '/__qwen_health__':
            body = json.dumps({'app': 'qwen-lab', 'root': str(ROOT)}).encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()


class IPv6Server(ThreadingHTTPServer):
    address_family = socket.AF_INET6


def open_when_ready(url):
    # Ignore proxy environment variables for this loopback-only health check.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    last_error = None
    for attempt in range(2):
        try:
            with opener.open(url + '__qwen_health__', timeout=1.5) as response:
                if json.load(response).get('app') != 'qwen-lab':
                    raise RuntimeError('Unexpected application at the server address')
            LOGGER.info('SELF-CHECK OK: %s', url)
            LOGGER.info('Opening browser. If the browser times out, the server self-check has already passed.')
            break
        except Exception as error:
            last_error = error
            if attempt < 1:
                time.sleep(0.25)
    else:
        LOGGER.error('SELF-CHECK FAILED: %s. Details: %s', url, last_error)
        return False
    (ROOT / 'qwen-server-url.txt').write_text(url + '\n', encoding='utf-8')
    try:
        if not webbrowser.open(url):
            LOGGER.warning('Could not open the browser automatically. Open %s manually.', url)
    except Exception:
        LOGGER.exception('Browser launch failed. Open %s manually.', url)
    return True


def run_endpoint(server, host, open_browser):
    url_host = '[::1]' if host == '::1' else host
    url = f'http://{url_host}:{server.server_port}/'
    LOGGER.info('LISTENING: %s (PID %s)', url, os.getpid())
    print(f'Qwen lab: {url}\nKeep this window open. Press Ctrl+C to stop.', flush=True)
    failed = threading.Event()

    def check_and_open():
        if not open_when_ready(url):
            failed.set()
            server.shutdown()

    if open_browser:
        # The HTTP loop must run independently of both the check and browser launch.
        threading.Thread(target=check_and_open, daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        return True
    return not failed.is_set()


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                        handlers=[logging.StreamHandler(), logging.FileHandler(ROOT / 'qwen-server.log', mode='w', encoding='utf-8')])
    (ROOT / 'qwen-server-url.txt').unlink(missing_ok=True)
    parser = argparse.ArgumentParser(description='Serve the Qwen lab on this computer.')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--open', action='store_true', help='Open the default browser.')
    args = parser.parse_args()
    handler = partial(Handler, directory=str(ROOT))

    # Keep all listeners local. Try a fresh IPv4 port and IPv6 if the first route fails.
    endpoints = list(dict.fromkeys([('127.0.0.1', args.port), ('127.0.0.1', 0), ('::1', 0)]))
    for host, port in endpoints:
        server_type = IPv6Server if host == '::1' else ThreadingHTTPServer
        try:
            server = server_type((host, port), handler)
        except OSError as error:
            LOGGER.warning('Cannot bind %s:%s: %s', host, port, error)
            continue
        with server:
            if run_endpoint(server, host, args.open):
                return
        LOGGER.warning('Trying the next loopback address/port.')
    raise RuntimeError('All local connection checks failed. See qwen-server.log. The page has not loaded yet.')


if __name__ == '__main__':
    try:
        main()
    except Exception:
        LOGGER.exception('Server startup failed')
        raise

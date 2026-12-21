#!/usr/bin/env python3
"""One OpenAI endpoint for every VLM of the comparison; starts and swaps the backends on demand.

Runs on the Windows host (stdlib only). The live demo points VS_VLM_URL here and can then switch
between all models from its dropdown without knowing where each one runs:

    python scripts/vlm_gateway.py                 # http://localhost:8010/v1

    qwen4-35b-a3b, gemma-4-e4b  -> llama-server (scripts/gguf_vlm_server.py, port 8012),
                                   one at a time
    claude-*, gpt-*             -> CLI shim (scripts/cli_vlm_server.py, port 11436)
    anything else               -> host Ollama (port 11434)

Extra endpoints: POST /v1/load {"model": ...} waits until that model is served,
POST /v1/unload stops llama-server (frees VRAM and RAM), GET /v1/status, POST /v1/shutdown.
Gemma 4 gets thinking switched on unless the request says otherwise (chat_template_kwargs).
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import cli_vlm_server  # noqa: E402
import gguf_vlm_server  # noqa: E402

# The local servers listen on IPv6 loopback: with WSL mirrored networking and Docker running,
# Windows refuses connections to 127.0.0.1 (WSAEACCES)
GGUF_URL = f'http://[::1]:{gguf_vlm_server.PORT}'
CLI_URL = 'http://[::1]:11436'
OLLAMA_URL = 'http://127.0.0.1:11434'
THINKING_DEFAULT = {'gemma-4-e4b'}
OWNER = 'vs-gateway'  # vlm.py calls /v1/load only on servers that list models with this owner
_lock = threading.Lock()


def _http(url, body=None, timeout=5.0):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data, {'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def _alive(url):
    try:
        _http(f'{url}/v1/models', timeout=2)
        return True
    except Exception:
        return False


def served_gguf():
    try:
        return _http(f'{GGUF_URL}/v1/models', timeout=2)['data'][0]['id']
    except Exception:
        return None


def stop_gguf():
    subprocess.run(['taskkill', '/IM', 'llama-server.exe', '/F'],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(30):
        if served_gguf() is None:
            return
        time.sleep(0.5)


def _spawn(script, *args):
    flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    subprocess.Popen([sys.executable, str(SCRIPTS / script), *args], creationflags=flags,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _wait(cond, seconds, what):
    end = time.time() + seconds
    while time.time() < end:
        if cond():
            return
        time.sleep(1)
    raise RuntimeError(f'timeout waiting for {what}')


def backend(model):
    if model in gguf_vlm_server.MODELS:
        return GGUF_URL
    if model.startswith(('claude', 'gpt')):
        return CLI_URL
    return OLLAMA_URL


def ensure(model):
    """Start or swap the backend so that `model` is served; returns its base URL."""
    url = backend(model)
    with _lock:
        if url == GGUF_URL:
            if served_gguf() != model:
                stop_gguf()
                print(f'loading {model} into llama-server', flush=True)
                _spawn('gguf_vlm_server.py', model)
                _wait(lambda: served_gguf() == model, 300, f'llama-server with {model}')
        else:
            stop_gguf()  # the GPU belongs to perception and the other models again
            if url == CLI_URL and not _alive(CLI_URL):
                print('starting the CLI shim', flush=True)
                _spawn('cli_vlm_server.py', '--idle-exit', '3600')
                _wait(lambda: _alive(CLI_URL), 60, 'CLI shim')
    return url


def all_models():
    return list(gguf_vlm_server.MODELS) + list(cli_vlm_server.MODELS)


def own_addresses():
    """Addresses of this computer. WSL (mirrored networking) reaches the gateway reliably only
    through the host's LAN address, so it listens on all interfaces; requests from other
    computers are refused, they would run the CLI models on this user's account."""
    infos = socket.getaddrinfo(socket.gethostname(), None)
    return {'127.0.0.1', '::1'} | {i[4][0] for i in infos}


class Handler(BaseHTTPRequestHandler):
    def parse_request(self):
        if not super().parse_request():
            return False
        if self.client_address[0] not in own_addresses():
            self.send_error(403, 'only requests from this computer')
            return False
        return True

    def _send(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _body(self):
        n = int(self.headers.get('Content-Length') or 0)
        return json.loads(self.rfile.read(n)) if n else {}

    def do_GET(self):
        path = self.path.rstrip('/')
        if path.endswith('/models'):
            self._send(200, {'object': 'list', 'data': [
                {'id': m, 'object': 'model', 'owned_by': OWNER} for m in all_models()]})
        elif path.endswith('/status'):
            self._send(200, {'llama_server': served_gguf(), 'cli_shim': _alive(CLI_URL)})
        else:
            self._send(404, {'error': 'not found'})

    def do_POST(self):
        path = self.path.rstrip('/')
        try:
            if path.endswith('/load'):
                model = self._body()['model']
                t0 = time.time()
                ensure(model)
                return self._send(200, {'loaded': model, 'seconds': round(time.time() - t0, 1)})
            if path.endswith('/unload'):
                with _lock:
                    stop_gguf()
                return self._send(200, {'unloaded': True})
            if path.endswith('/shutdown'):
                with _lock:
                    stop_gguf()
                self._send(200, {'shutdown': True})
                threading.Thread(target=lambda: (time.sleep(0.5), os._exit(0))).start()
                return
            if not path.endswith('/chat/completions'):
                return self._send(404, {'error': 'not found'})
            req = self._body()
            model = req.get('model', '')
            if model in THINKING_DEFAULT and 'chat_template_kwargs' not in req:
                req['chat_template_kwargs'] = {'enable_thinking': True}
                req['max_tokens'] = max(int(req.get('max_tokens') or 0), 2048)
            url = ensure(model)
            self._send(200, _http(f'{url}/v1/chat/completions', req, timeout=300))
        except urllib.error.HTTPError as exc:
            self._send(exc.code, {'error': exc.read().decode(errors='replace')[:500]})
        except Exception as exc:  # report to the detector instead of dropping the connection
            self._send(502, {'error': str(exc)})

    def log_message(self, fmt, *args):
        print(f'{time.strftime("%H:%M:%S")} {fmt % args}', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--port', type=int, default=8010)
    ap.add_argument('--host', default='0.0.0.0',
                    help='bind address; 0.0.0.0 so WSL/docker reach it through mirrored '
                         'networking')
    args = ap.parse_args()
    print(f'VLM gateway on http://localhost:{args.port}/v1: {", ".join(all_models())}', flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()

"""Loopback-only Ollama client. Generated content is never retained."""

import json
import re
import time
from contextlib import contextmanager
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from metrics import BenchmarkError, measure


DEFAULT_ENDPOINT = "http://127.0.0.1:11434"
MAX_BYTES = 8 * 1024 * 1024


def endpoint(value):
    match = re.fullmatch(r"http://(?:127\.0\.0\.1|localhost)(?::([0-9]{1,5}))?/?", value)
    if not match or not 1 <= int(match[1] or 80) <= 65535:
        raise ValueError("Use http://127.0.0.1:PORT or http://localhost:PORT")
    return f"http://127.0.0.1:{int(match[1] or 80)}"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _object(raw):
    try:
        value = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise BenchmarkError("Malformed JSON from Ollama") from exc
    if not isinstance(value, dict):
        raise BenchmarkError("Expected a JSON object from Ollama")
    if "error" in value:
        raise BenchmarkError("Ollama reported an error; check the model and server log")
    return value


def remote(info):
    return bool(info.get("remote_model") or info.get("remote_host"))


class Ollama:
    def __init__(self, address=DEFAULT_ENDPOINT, timeout=120, *, clock=time.monotonic_ns):
        self.address = endpoint(address)
        self.timeout = timeout
        self.clock = clock
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    @contextmanager
    def _open(self, path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = Request(self.address + path, data=data, headers={"Content-Type": "application/json"})
        try:
            with self.opener.open(req, timeout=self.timeout) as response:
                if response.status != 200:
                    raise BenchmarkError(f"Unexpected HTTP status {response.status}")
                yield response
        except HTTPError as exc:
            exc.close()
            raise BenchmarkError(f"Ollama HTTP {exc.code} at {path}; redirects are disabled") from exc
        except (URLError, OSError, HTTPException) as exc:
            if isinstance(getattr(exc, "reason", exc), TimeoutError):
                raise BenchmarkError(f"Ollama timed out at {path}") from exc
            raise BenchmarkError(f"Cannot communicate with Ollama at {self.address}; check the server and port") from exc

    def _read(self, path, body=None):
        with self._open(path, body) as response:
            raw = response.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise BenchmarkError("Ollama metadata exceeds the size limit")
        return _object(raw)

    def models(self):
        entries = self._read("/api/tags").get("models")
        if not isinstance(entries, list):
            raise BenchmarkError("Invalid model list from /api/tags")
        names = set()
        for item in entries:
            name = item.get("name") if isinstance(item, dict) else None
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9._:/-]{0,254}", name):
                raise BenchmarkError("Invalid model name from /api/tags")
            if not remote(item) and not name.casefold().endswith((":cloud", "-cloud")):
                names.add(name)
        if not names:
            raise BenchmarkError("No local models found. Check 'ollama list' first.")
        return sorted(names)

    def verify_local(self, name):
        info = self._read("/api/show", {"model": name})
        metadata = info.get("model_info")
        if remote(info) or not isinstance(metadata, dict) or not metadata:
            raise BenchmarkError("Model is remote or lacks local metadata; refusing generation")

    def generate(self, model, prompt, max_tokens):
        body = {"model": model, "prompt": prompt, "stream": True,
                "options": {"temperature": 0, "seed": 42, "num_predict": max_tokens}}
        first = None
        start = self.clock()
        with self._open("/api/generate", body) as response:
            while True:
                line = response.readline(MAX_BYTES + 1)
                if not line:
                    raise BenchmarkError("Incomplete response: missing final done record")
                now = self.clock() - start
                if len(line) > MAX_BYTES:
                    raise BenchmarkError("Stream record exceeds the size limit")
                if not line.strip():
                    continue
                chunk = _object(line)
                text = chunk.get("response", "")
                if not isinstance(text, str) or type(chunk.get("done")) is not bool:
                    raise BenchmarkError("Malformed generation stream record")
                if first is None and text.strip():
                    first = now
                if chunk["done"]:
                    return measure(chunk, first, now)

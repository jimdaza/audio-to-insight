"""A stand-in language-model server for the end-to-end tests: real HTTP on
127.0.0.1, speaking both the OpenAI-compatible API (DKFZ's, Blablador's,
any other service's) and Ollama's own API, so the pipeline's real client
(llm.Client) is exercised exactly as on a Mac, with no model.

It translates German lines it knows (else repeats them), codes a
transcript with one real quote and one invented one (which the engine must
reject), merges themes, and records every request for the tests to check
(the model named, the thinking switch, the key, the answer format).
It can also refuse the json_schema answer format, as some servers do, and
answer 429 with a Retry-After, as a used-up limit does."""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ENGLISH = {
    "Ich habe jetzt drei Kinder zu Hause": "I have three children at home now",
    # services.LIVE_LINES (make services LIVE=1)
    "Wie lange wohnen Sie schon in dieser Stadt?": (
        "How long have you lived in this city?"
    ),
    "Seit drei Jahren. Am Anfang war es schwer, aber meine Nachbarn haben mir "
    "viel geholfen.": (
        "For three years. It was hard at first, but my neighbors helped me a lot."
    ),
    "Jetzt arbeite ich in einer Klinik und habe zwei Kinder.": (
        "Now I work in a clinic and have two children."
    ),
}
LINE = re.compile(r"^\[[0-9:]+ - [0-9:]+\]\s*(?:[^:\n]{1,40}:\s*)?(.+)$")


class StandIn:
    """One server. `models`: {id: root or None}; `key`: the bearer token an
    OpenAI-compatible request must carry (None: none checked); `english`:
    how a line is translated (default: the German lines above, else as it
    is); `language`: the source language the answers name."""

    def __init__(
        self,
        models: dict[str, str | None],
        key: str | None = None,
        *,
        english: Callable[[str], str] | None = None,
        language: str = "de",
    ):
        self.models = models
        self.key = key
        self.english = english or (lambda text: ENGLISH.get(text, text))
        self.language = language
        self.refuse_schema = False  # answer json_schema with HTTP 400
        self.throttle: list[str] = []  # Retry-After values for the next chats
        self.asked: list[dict] = []  # every chat request body
        self.paths: list[str] = []
        stand = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, body, code=200, headers=()):
                data = json.dumps(body).encode()
                self.send_response(code)
                for name, value in headers:
                    self.send_header(name, value)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _authorized(self) -> bool:
                if stand.key is None:
                    return True
                if self.headers.get("Authorization") == f"Bearer {stand.key}":
                    return True
                self._send({"error": "invalid key"}, 401)
                return False

            def do_GET(self):
                stand.paths.append(self.path)
                if self.path == "/v1/models":
                    if not self._authorized():
                        return None
                    return self._send(
                        {
                            "data": [
                                {"id": m, "root": r or m, "max_model_len": 131072}
                                for m, r in stand.models.items()
                            ]
                        }
                    )
                if self.path == "/api/version":
                    return self._send({"version": "0.12.6"})
                if self.path == "/api/tags":
                    return self._send(
                        {
                            "models": [
                                {"name": m, "model": m, "digest": "0123456789abcdef"}
                                for m in stand.models
                            ]
                        }
                    )
                return self._send({"error": "not found"}, 404)

            def do_POST(self):
                stand.paths.append(self.path)
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/api/show":
                    return self._send(
                        {
                            "details": {
                                "parameter_size": "4.5B",
                                "quantization_level": "Q8_0",
                                "family": "gemma4",
                                "format": "gguf",
                            }
                        }
                    )
                if self.path == "/v1/chat/completions":
                    if not self._authorized():
                        return None
                    if body.get("model") not in stand.models:
                        return self._send({"error": "model not found"}, 404)
                    stand.asked.append(body)
                    if stand.throttle:
                        return self._send(
                            {"error": "Too many requests"},
                            429,
                            [("Retry-After", stand.throttle.pop(0))],
                        )
                    kind = (body.get("response_format") or {}).get("type")
                    if stand.refuse_schema and kind == "json_schema":
                        return self._send(
                            {"error": "response_format json_schema not supported"},
                            400,
                        )
                    content = json.dumps(stand.answer(body["messages"]))
                    return self._send(
                        {
                            "choices": [
                                {
                                    "finish_reason": "stop",
                                    "message": {"content": content},
                                }
                            ],
                            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                        }
                    )
                if self.path == "/api/chat":
                    stand.asked.append(body)
                    content = json.dumps(stand.answer(body["messages"]))
                    return self._send(
                        {
                            "message": {"content": content},
                            "done_reason": "stop",
                            "prompt_eval_count": 100,
                            "eval_count": 20,
                        }
                    )
                return self._send({"error": "not found"}, 404)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_port
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def api(self) -> str:
        """The OpenAI-compatible address, as services.yaml writes one."""
        return f"{self.url}/v1"

    def close(self) -> None:
        self.server.shutdown()

    # -- the answers ----------------------------------------------------------------

    def answer(self, messages: list[dict]) -> dict:
        user = messages[-1]["content"]
        if user.startswith("Below are candidate themes"):
            names = re.findall(r"^- (.+?): ", user, re.MULTILINE)
            return {
                "codes": [
                    {
                        "name": "Family at home",
                        "definition": "Who lives at home",
                        "merges": names,
                    }
                ]
            }
        if user.startswith("Read this"):
            text = user.split("<<<", 1)[1].rsplit(">>>", 1)[0]
            first = next(
                (m.group(1).strip() for m in map(LINE.match, text.splitlines()) if m),
                "",
            )
            return {
                "summary": "A participant talks about home.",
                "themes": [
                    {
                        "name": "Children at home",
                        "definition": "The participant's children",
                        "quotes": [first, "a sentence nobody said"],
                    }
                ],
            }
        ask = json.loads(user)  # a translation window
        return {
            "source_language": self.language,
            "lines": [
                {"id": x["id"], "text": self.english(x["text"])} for x in ask["lines"]
            ],
        }

"""One client for every language model the project asks: translation
(translate.py, by hand and in every run), AI coding in the run and the
coding evaluation (src/analysis). Owner, 2026-10-31: one way to talk to a
model, so a fix reaches every use at once.

Three backends:

  ollama      a model in Ollama on this Mac, through Ollama's own API on
              127.0.0.1 (Ollama's cloud models are refused). Nothing leaves
              the Mac.
  dkfz        DKFZ's own API (ITCF), https://llm-api.aic.dkfz.de/v1,
              OpenAI-compatible, key in DKFZ_API_KEY. Models by their fixed
              names, dkfz/<model-name> (from 11.11.26 the only names that
              work); its repointed aliases (dkfz/default, dkfz/text, ...)
              are refused.
  blablador   Helmholtz Blablador at FZJ (Juelich), OpenAI-compatible, key
              in BLABLADOR_API_KEY (a Helmholtz Codebase token). It names
              its models by aliases (alias-large ...) whose model can
              change: the model actually behind the alias (`root` in its
              /v1/models) is recorded in `details`, so every result names
              what answered.

The same rules for every use:
- An address that is not this machine needs allow_cloud, the caller's
  deliberate choice (translation and coding allow the services in
  config/services.yaml, each cleared by the owner). Never an automatic
  fallback.
- The same request: temperature 0, seed 42, a JSON answer (held to a JSON
  schema when one is given), thinking off unless asked (no_thinking), no
  cap on the answer's length unless asked.
- Ollama gets a 16,384-token context (OLLAMA_CONTEXT): its own default cut
  long requests off without saying so.
- The model is checked before use (check_model): offered by the server, and
  for Ollama pulled and local; Ollama's digest, quantization and version go
  into `details`, since its tags move to new builds.
- No error quotes the model's answer: it is interview content, and errors
  reach the log.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from urllib.parse import urlparse

from audio_to_insight import services

# Every service fact (addresses, keys, model names, aliases, thinking
# switches, limits) comes from config/services.yaml, read once by
# services.py: when DKFZ's IT or Blablador change something, that file is
# the one place to change (docs/MAINTENANCE.md).
BACKENDS = services.urls()
LABELS = services.labels()
# The key each remote backend needs, from the environment only (hard rule 4).
KEY_VARIABLES = services.key_variables()
LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")
SEED = 42
OLLAMA_CONTEXT = 16384  # tokens; Ollama's default would cut a request off
DEFAULT_TIMEOUT = 900  # a slow Mac can take minutes for one request
# A 429 is a limit (DKFZ: per key, per minute, its answer says when it
# "resets at"; Blablador: per model, per minute, its block doubling with
# every further violation). A wait the server states (a reset time,
# Retry-After, or seconds in its answer, else a minute) is waited out, at
# most THROTTLE_WAIT_MAX seconds at a time and THROTTLE_RETRIES times; a
# longer one stops the run, as a used-up quota does.
THROTTLE_WAIT_MAX, THROTTLE_RETRIES = services.throttle()
# Names that are not chat models (embeddings, rerankers, images, Blablador's
# anonymizer: automatic de-identification is deliberately not part of the
# pipeline), and speech recognition on a server (hard rule 1).
NOT_CHAT = services.pattern("not_chat")
SERVER_ASR = services.pattern("server_asr")

logger = logging.getLogger(__name__)

# Thinking is off unless asked (owner, 2026-10-28: "not so useful and takes
# more time"): the request fields per model family (services.yaml,
# thinking_off). Ollama has its own switch (`think`), sent to every model.
NO_THINKING = services.thinking_off()


class LLMError(RuntimeError):
    pass


class CloudNotAllowed(LLMError):
    """A model that is not on this machine, without allow_cloud."""


class RateLimited(LLMError):
    """The server's quota is used up (HTTP 429); trying again only adds to it."""


class ModelMissing(LLMError):
    """The server does not offer the model (or Ollama has not pulled it)."""


# What went wrong with the connection, as types, not words in a message
# (owner, 2026-11-01: one test of "the service is gone" for every caller).
class Unreachable(LLMError):
    """The service cannot be reached at all (no network to it, a wrong
    address, Ollama not running): never a file's fault."""


class TimedOut(LLMError):
    """The service took the request but gave no answer in time. On one file
    again and again, it counts against that file (three, then a person)."""


class CutOff(LLMError):
    """The answer stopped at the server's length limit."""


def _caused_by(exc: BaseException | None, kind: type) -> bool:
    """`exc` is, or was raised from, an error of `kind` (callers wrap the
    client's errors in their own, always `from` the original)."""
    seen = 0
    while exc is not None and seen < 10:
        if isinstance(exc, kind):
            return True
        exc, seen = exc.__cause__, seen + 1
    return False


def unreachable(exc: BaseException) -> bool:
    return _caused_by(exc, Unreachable)


def timed_out(exc: BaseException) -> bool:
    return _caused_by(exc, TimedOut)


def cut_off(exc: BaseException) -> bool:
    return _caused_by(exc, CutOff)


def is_local(base_url: str) -> bool:
    return (urlparse(base_url).hostname or "") in LOCAL_HOSTS


def no_thinking(model: str) -> dict:
    """The request fields that switch this model's thinking off on an
    OpenAI-compatible server. Refused for a model with no known switch,
    rather than leaving it thinking."""
    for family, fields in NO_THINKING:
        if family in model.lower():
            return fields
    raise LLMError(
        f"no known way to switch thinking off for {model} (known: "
        + ", ".join(f for f, _ in NO_THINKING)
        + "); pass --thinking to use it as it is"
    )


# Why a name is refused before anything is asked (name_problem), short
# enough for a list of models (make models).
SPEECH, ALIAS, OLD_NAME, NOT_A_CHAT_MODEL = (
    "speech recognition on a server",
    "an alias the service repoints",
    "not a name the service accepts",
    "not a chat model",
)


def name_problem(model: str, backend: str) -> str | None:
    """None for a name the pipeline may use on this service, else the
    reason: never speech recognition on a server, the service's own naming
    rule (DKFZ: dkfz/<model-name>, never a repointed alias), a chat model."""
    if backend == "ollama":
        return None
    if SERVER_ASR.search(model):
        return SPEECH
    if model in services.field(backend, "refused_aliases", []):
        return ALIAS
    prefix = str(services.field(backend, "name_prefix"))
    if prefix and not model.startswith(prefix):
        return OLD_NAME
    if NOT_CHAT.search(model):
        return NOT_A_CHAT_MODEL
    return None


def check_name(model: str, backend: str) -> str:
    """The client's and config.yaml's check of a name (name_problem), with
    what to do instead. Raises LLMError."""
    problem = name_problem(model, backend)
    if problem is None:
        return model
    example = services.translation_model(backend)
    hint = f" (e.g. {example}; make models lists them)" if example else ""
    label = LABELS[backend]
    raise LLMError(
        {
            SPEECH: f"{model} is speech recognition on a server: never (audio "
            "is transcribed on this machine only); name a chat model",
            ALIAS: f"{model} is an alias the {label} moves to newer models; name "
            f"the model itself{hint}, so every result names the model that "
            "made it",
            OLD_NAME: f"{model}: the {label} names its models "
            f"{services.field(backend, 'name_prefix')}<model-name> (other names "
            f"are switched off){hint}",
            NOT_A_CHAT_MODEL: f"{model} is not a chat model (embeddings, "
            f"reranking, images or anonymization); name a chat model{hint}",
        }[problem]
    )


@dataclass
class Client:
    model: str
    backend: str = "ollama"
    base_url: str | None = None
    allow_cloud: bool = False
    api_key: str | None = None
    thinking: bool = False
    temperature: float = 0.0
    seed: int = SEED
    timeout: int = DEFAULT_TIMEOUT
    # Only to list what the service offers (make models): no model named,
    # nothing asked of a model.
    listing: bool = False
    calls: int = 0
    seconds: float = 0.0
    prompt_tokens: int = 0  # as the server counts them (usage), summed
    completion_tokens: int = 0
    # Exactly which model answered (Ollama: digest, quantization, version).
    details: dict = field(default_factory=dict)
    _send_think: bool = field(default=True, repr=False)
    _schema_ok: bool = field(default=True, repr=False)

    def __post_init__(self):
        if self.backend not in BACKENDS:
            raise LLMError(f"unknown backend {self.backend!r}; use {sorted(BACKENDS)}")
        if not self.model and not self.listing:
            raise LLMError(
                "name the Ollama model (ollama list shows them), e.g. MODEL=gemma4:e4b"
                if self.backend == "ollama"
                else f"name the {LABELS[self.backend]} model (make models lists them)"
            )
        url = self.base_url
        if url is None and self.backend == "ollama":
            url = os.environ.get("AUDIO_TO_INSIGHT_OLLAMA_URL")
        url = (url or BACKENDS[self.backend]).rstrip("/")
        if self.backend == "ollama":
            url = url.removesuffix("/v1")  # an address of its OpenAI API
            if "cloud" in self.model.lower():
                raise CloudNotAllowed(
                    f"{self.model} is one of Ollama's cloud models: the text "
                    "would leave this Mac. Use a model that runs here (ollama pull ...)"
                )
            if not is_local(url):
                raise CloudNotAllowed(
                    f"Ollama at {url} is not on this Mac; only a local Ollama is used"
                )
        elif not is_local(url) and not self.allow_cloud:
            raise CloudNotAllowed(
                f"{url} is not on this machine: interview text would leave it. "
                "Pass --allow-cloud to use it deliberately; it is never used "
                "automatically."
            )
        self.base_url = url
        variable = KEY_VARIABLES.get(self.backend)
        if self.api_key is None and variable:
            self.api_key = os.environ.get(variable)
            if not self.api_key:
                raise LLMError(f"{variable} is not set")
        self.extra: dict = {}
        if self.listing:
            return
        check_name(self.model, self.backend)
        # The fields that switch thinking off on an OpenAI-compatible
        # server. A strict service (DKFZ): a model with no known switch is
        # refused. A lenient one (Blablador, which names models by
        # aliases): the switch of the model behind the alias, found at
        # check_model, else the model's own default.
        if not self.thinking and self.backend != "ollama":
            try:
                self.extra = no_thinking(self.model)
            except LLMError:
                if services.strict_thinking(self.backend):
                    raise

    # -- what it is ----------------------------------------------------------------

    @property
    def local(self) -> bool:
        return is_local(self.base_url)

    @property
    def label(self) -> str:
        return LABELS[self.backend]

    @property
    def host(self) -> str:
        if self.backend == "ollama":
            return "this Mac (Ollama)"
        return urlparse(self.base_url).hostname or ""

    def settings(self) -> dict:
        """Everything about the request that decides the answer, besides
        the prompts: for records and for caching answers."""
        out = {
            "backend": self.backend,
            "model": self.model,
            "temperature": self.temperature,
            "seed": self.seed,
        }
        out["thinking"] = self.thinking_state
        if self.backend == "ollama":
            out["num_ctx"] = OLLAMA_CONTEXT
        elif self.extra:
            out["extra"] = self.extra
        if not self._schema_ok:
            out["answer_format"] = "json_object (the server refused json_schema)"
        return out

    @property
    def thinking_state(self) -> str:
        """ "on", "off", or "model default" (a Blablador model with no known
        switch: it thinks if the model does)."""
        if self.thinking:
            return "on"
        if "gpt-oss" in self._served().lower() and self.extra:
            return "low"  # gpt-oss's least reasoning; it has no off
        if self.backend == "ollama" or self.extra:
            return "off"
        if services.strict_thinking(self.backend):
            return "off"
        return "model default"

    def _served(self) -> str:
        """The model that answers: behind an alias, its root."""
        return str(self.details.get("serves") or self.model)

    # -- asking --------------------------------------------------------------------

    def chat_json(
        self,
        system: str,
        user: str,
        schema: dict | None = None,
        max_tokens: int | None = None,
    ) -> dict:
        """One chat call that must return a JSON object. With `schema`, the
        answer is held to that JSON schema by the server; it is still parsed
        and checked by the caller. `max_tokens` caps the answer (none by
        default: reasoning models count their thinking against it)."""
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        started = time.monotonic()
        if self.backend == "ollama":
            content = self._ollama_chat(messages, schema, max_tokens)
        else:
            content = self._openai_chat(messages, schema, max_tokens)
        self.seconds += time.monotonic() - started
        self.calls += 1
        return parse_json_object(content)

    def _openai_chat(self, messages, schema, max_tokens) -> str:
        if schema is not None and not self._schema_ok:
            schema = None  # the server refused json_schema once: json_object
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "seed": self.seed,
            "response_format": (
                {
                    "type": "json_schema",
                    "json_schema": {"name": "answer", "schema": schema, "strict": True},
                }
                if schema
                else {"type": "json_object"}
            ),
        }
        if max_tokens:
            payload["max_tokens"] = max_tokens
        payload.update(self.extra)
        try:
            answer = self._post(f"{self.base_url}/chat/completions", payload)
        except LLMError as exc:
            # A server without structured output refuses the schema itself
            # (HTTP 400 naming it): once as a plain JSON answer, and not
            # again with this client. The answer is checked as always.
            text = str(exc)
            if (
                schema is not None
                and "HTTP 400" in text
                and ("json_schema" in text or "response_format" in text)
            ):
                self._schema_ok = False
                return self._openai_chat(messages, None, max_tokens)
            raise
        usage = answer.get("usage") if isinstance(answer, dict) else None
        if isinstance(usage, dict):
            self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
            self.completion_tokens += int(usage.get("completion_tokens") or 0)
        try:
            choice = answer["choices"][0]
            content = choice["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("unexpected answer shape (no choices)") from exc
        if choice.get("finish_reason") == "length":
            raise CutOff("the answer was cut off at its length limit")
        if not isinstance(content, str):
            raise LLMError("the answer had no text")
        return content

    def _ollama_chat(self, messages, schema, max_tokens) -> str:
        options = {
            "temperature": self.temperature,
            "seed": self.seed,
            "num_ctx": OLLAMA_CONTEXT,
        }
        if max_tokens:
            options["num_predict"] = max_tokens
        body = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "keep_alive": "15m",
            "format": schema if schema is not None else "json",
            "options": options,
        }
        if self._send_think:
            body["think"] = self.thinking
        try:
            answer = self._ollama("/api/chat", body, timeout=self.timeout)
        except LLMError as exc:
            # A model without thinking refuses the switch itself: once
            # without it, and not again with this client.
            if self._send_think and "think" in str(exc).lower():
                self._send_think = False
                return self._ollama_chat(messages, schema, max_tokens)
            raise
        self.prompt_tokens += int(answer.get("prompt_eval_count") or 0)
        self.completion_tokens += int(answer.get("eval_count") or 0)
        if answer.get("done_reason") == "length":
            raise CutOff("Ollama: the answer was cut off at its length limit")
        return str((answer.get("message") or {}).get("content") or "")

    # -- the model -----------------------------------------------------------------

    def offered(self) -> list[dict]:
        """What the service offers: its /models entries (id, and for an
        alias its `root`), or for Ollama the models pulled on this Mac."""
        if self.backend == "ollama":
            return [
                {"id": m.get("name"), "size": m.get("size")}
                for m in self._ollama("/api/tags").get("models") or []
            ]
        return self._model_entries()

    def _model_entries(self) -> list[dict]:
        answer = self._post(f"{self.base_url}/models", None)
        try:
            entries = [e for e in answer["data"] if isinstance(e, dict) and "id" in e]
        except (KeyError, TypeError) as exc:
            raise LLMError("unexpected model list") from exc
        return entries

    def check_model(self) -> list[str]:
        """Before any interview text is sent: the server offers the model
        (a retired model stops the work instead of being replaced
        unnoticed). For Ollama also: pulled, run on this Mac, and recorded
        exactly. Returns the models offered."""
        if self.backend != "ollama":
            entries = self._model_entries()
            listed = [str(e.get("id")) for e in entries]
            if self.model not in listed:
                # Never used in its place (the exact-model rule), only named.
                near = [m for m in listed if m.lower() == self.model.lower()]
                raise ModelMissing(
                    f"the {self.label} does not offer {self.model}"
                    + (f" (did you mean {near[0]}?)" if near else "")
                    + f" (it offers: {', '.join(listed) or 'nothing'}); choose "
                    "another model deliberately (config/services.yaml)"
                )
            entry = next(e for e in entries if str(e.get("id")) == self.model)
            root = entry.get("root")
            self.details = {
                k: v
                for k, v in {
                    "serves": root if root and root != self.model else None,
                    "max_model_len": entry.get("max_model_len"),
                }.items()
                if v
            }
            if not self.thinking and not self.extra:
                # An alias names no family: the switch of the model behind it.
                try:
                    self.extra = no_thinking(self._served())
                except LLMError:
                    self.extra = {}
            return listed
        version = self._ollama("/api/version").get("version")
        listed = self._ollama("/api/tags").get("models") or []
        names = {m.get("name"): m for m in listed} | {m.get("model"): m for m in listed}
        entry = names.get(self.model) or names.get(f"{self.model}:latest")
        if entry is None:
            raise ModelMissing(
                f"{self.model} is not in Ollama on this Mac yet. Type: ollama "
                f"pull {self.model} (on a network that allows downloads)"
            )
        shown = self._ollama("/api/show", {"model": self.model})
        if shown.get("remote_host") or shown.get("remote_model"):
            raise CloudNotAllowed(
                f"{self.model} runs in Ollama's cloud, not on this Mac: refused"
            )
        info = shown.get("details") or {}
        self.details = {
            "ollama": version,
            "digest": str(entry.get("digest") or "")[:12],
            "parameters": info.get("parameter_size"),
            "quantization": info.get("quantization_level"),
            "family": info.get("family"),
            "format": info.get("format"),
        }
        return sorted(n for n in names if n)

    # -- transports ----------------------------------------------------------------

    def _post(self, url: str, payload: dict | None, attempt: int = 0) -> dict:
        """The OpenAI-compatible API: POST a JSON payload, or GET when there
        is none. A short throttle (HTTP 429 without a reset time) is waited
        out and the request sent again."""
        if payload is None:
            request = urllib.request.Request(url, method="GET")
        else:
            data = json.dumps(payload).encode("utf-8")
            request = urllib.request.Request(url, data=data, method="POST")
            request.add_header("Content-Type", "application/json")
        if self.api_key:
            request.add_header("Authorization", f"Bearer {self.api_key}")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")[:500]
            if exc.code == 429:
                # The body names the key (hashed); only the limit is kept.
                kind = re.search(r"Limit type: (\w+)", body)
                limit = re.search(r"Current limit: (\d+)", body)
                resets = re.search(r"resets at: ([0-9: -]+UTC)", body)
                wait = (
                    _until(resets.group(1))
                    if resets
                    else _throttle_wait(exc.headers, body)
                )
                if (
                    wait is not None
                    and wait <= THROTTLE_WAIT_MAX
                    and attempt < THROTTLE_RETRIES
                ):
                    logger.info(
                        "%s: throttled (too many requests a minute); waiting %d s",
                        self.label,
                        wait,
                    )
                    time.sleep(wait)
                    return self._post(url, payload, attempt + 1)
                raise RateLimited(
                    "the server's usage limit is reached"
                    + (f" ({limit.group(1)} {kind.group(1)})" if limit and kind else "")
                    + (f"; it resets at {resets.group(1)}" if resets else "")
                    + (f"; throttled for {wait} s" if wait and not resets else "")
                ) from exc
            hint = services.field(self.backend, "key_refused")
            if exc.code in (401, 403) and hint:
                raise LLMError(
                    f"{url} answered HTTP {exc.code}: the {self.label} refuses "
                    f"this key ({hint})"
                ) from exc
            raise LLMError(f"{url} answered HTTP {exc.code}: {body}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            if isinstance(exc, TimeoutError) or isinstance(reason, TimeoutError):
                raise TimedOut(
                    f"timed out: no answer from {url} (waited up to {self.timeout} s)"
                ) from exc
            raise Unreachable(f"cannot reach {url}: {exc}") from exc
        except ValueError as exc:
            raise LLMError(f"{url} answered something that is not JSON") from exc

    def _ollama(self, path: str, body: dict | None = None, timeout: int = 60) -> dict:
        """Ollama's own API on this Mac."""
        request = urllib.request.Request(
            self.base_url + path,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
            method="GET" if body is None else "POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read() or b"{}")
        except urllib.error.HTTPError as exc:
            try:
                why = json.loads(exc.read()).get("error") or exc.reason
            except (ValueError, AttributeError):
                why = exc.reason
            raise LLMError(f"Ollama: {why}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            if isinstance(exc, TimeoutError) or isinstance(reason, TimeoutError):
                raise TimedOut(
                    f"Ollama: timed out: no answer within {timeout} s"
                ) from exc
            raise Unreachable(
                "Ollama is not running on this Mac: open the Ollama app (or "
                "type: ollama serve), then the same command again"
            ) from exc
        except ValueError as exc:
            raise LLMError("Ollama: no usable answer (not JSON)") from exc


def _until(stamp: str) -> int | None:
    """Seconds until a stated reset ("2026-11-12 10:31:00 UTC"), at least
    one; None if it cannot be read (the run then stops, as for a quota)."""
    try:
        when = datetime.strptime(
            stamp.replace("UTC", "").strip() + " +0000", "%Y-%m-%d %H:%M:%S %z"
        )
    except ValueError:
        return None
    left = (when - datetime.now(timezone.utc)).total_seconds()
    return max(1, int(left) + 1)


def _throttle_wait(headers, body: str) -> int:
    """Seconds a throttled server asks to wait: its Retry-After header, else
    a number of seconds in its answer, else a minute (Blablador's first
    block)."""
    try:
        value = headers.get("Retry-After") if headers is not None else None
        if value:
            return max(1, int(float(value)))
    except (TypeError, ValueError):
        pass
    found = re.search(r"(\d+(?:\.\d+)?)\s*(?:s\b|sec|second)", body, re.IGNORECASE)
    return max(1, int(float(found.group(1)))) if found else 60


def parse_json_object(text: str) -> dict:
    """The first JSON object in a model answer, tolerating code fences or a
    sentence around it. Raises LLMError if there is none; the error never
    quotes the answer (interview content)."""
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise LLMError("no JSON object in the answer") from None
        try:
            value = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise LLMError(
                f"invalid JSON in the answer (at character {exc.pos})"
            ) from None
    if not isinstance(value, dict):
        raise LLMError("the answer is JSON but not an object")
    return value

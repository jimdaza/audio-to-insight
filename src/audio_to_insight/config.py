"""Load and validate configuration.

Two sources, kept strictly apart:
    config/config.yaml   non-secret settings, committed as .example
    .env                 secrets, never committed

Validation happens once at startup and fails loudly. A six-hour transcription
that dies at the upload step because a path was wrong is the failure mode this
is here to prevent.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from audio_to_insight import engines as speech_engines
from audio_to_insight import layout, modelpack, platforms, services


class ConfigError(RuntimeError):
    """Configuration is wrong. The message says what and how to fix it."""


@dataclass
class Project:
    """One project folder in Nextcloud, laid out as in layout.FOLDERS."""

    remote: str
    name: str
    # Always the standard layout; a field so tests can name folders.
    folders: dict[str, str] = field(default_factory=lambda: dict(layout.FOLDERS))
    # One line about the study for the AI coding pass, from the marker.
    coding_context: str = ""
    # False (the marker's `translate_and_code: false`): transcription only;
    # no translation, no AI coding in this project (owner, 2026-11-28).
    translate_and_code: bool = True

    def path(self, role: str, *parts: str) -> str:
        """rclone path to a folder role: remote:Project/Recordings/sub/path"""
        joined = "/".join(p.strip("/") for p in (self.folders[role], *parts) if p)
        return f"{self.remote}:{self.name}/{joined}"

    @property
    def root(self) -> str:
        return f"{self.remote}:{self.name}"

    @property
    def slug(self) -> str:
        """Filesystem-safe name, used to keep local state apart per project."""
        return re.sub(r"[^A-Za-z0-9._-]+", "_", self.name).strip("_") or "project"


# Anything ffmpeg decodes works; these are the formats recorders and phones
# produce. Same list as config.example.yaml.
# The repository's config/config.yaml; scripts/native.sh also sets
# AUDIO_TO_INSIGHT_CONFIG to it.
REPO = Path(__file__).resolve().parents[2]
REPO_CONFIG = REPO / "config" / "config.yaml"

DEFAULT_AUDIO_FORMATS = [
    "wav",
    "mp3",
    "m4a",
    "flac",
    "ogg",
    "opus",
    "mp4",
    "mkv",
    "mov",
]


@dataclass
class NextcloudConfig:
    remote: str
    # Projects listed in config.yaml. Optional: with `discover` on, every
    # folder holding an audio-to-insight.project marker is added at run time.
    projects: list[Project]
    discover: bool = True
    discover_depth: int = 4


def make_project(remote: str, name: str) -> Project:
    """A project with the standard layout (layout.FOLDERS). Folder mappings
    for older layouts are gone (owner, 2026-10-26: no study uses one)."""
    return Project(remote=remote, name=str(name).strip("/"))


def parse_marker(text: str, source: str) -> dict[str, Any]:
    """Read an audio-to-insight.project marker: YAML, normally all comments
    (a project with the standard layout). Returns its settings:
    `coding_context`, one line about the study for the AI coding pass, and
    `translate_and_code` (true unless set to false: transcription only)."""
    try:
        data = yaml.safe_load(text) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"{source} is not valid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{source} must be empty or a mapping")
    if "folders" in data:
        raise ConfigError(
            f"{source}: `folders` (a mapping for an older layout) is no longer "
            "read; every project uses the standard layout. Remove those lines."
        )
    unknown = set(data) - {"coding_context", "translate_and_code"}
    if unknown:
        raise ConfigError(f"{source}: unknown key(s) {sorted(unknown)}")
    context = data.get("coding_context")
    if context is not None and not isinstance(context, str):
        raise ConfigError(f"{source}: coding_context must be one line of text")
    settings: dict[str, Any] = {}
    if context:
        settings["coding_context"] = " ".join(str(context).split())
    if "translate_and_code" in data:
        # Only true or false: a typo ("flase", "no way") must not quietly
        # leave translation on, or off.
        switch = data["translate_and_code"]
        if not isinstance(switch, bool):
            raise ConfigError(
                f"{source}: translate_and_code must be true or false, not {switch!r}"
            )
        settings["translate_and_code"] = switch
    return settings


@dataclass
class TranscriptionConfig:
    model: str = "large-v3"
    compute_type: str = "float32"
    batch_size: int = 8
    language: str | None = None
    diarize: bool = True
    min_speakers: int | None = None
    max_speakers: int | None = None
    languages_without_alignment: list[str] = field(default_factory=lambda: ["gn"])
    # None: leave it to whisperx (native Mac mode, like the predecessor script).
    threads: int | None = 4
    # Where pyannote runs diarization: "mps" (the Apple GPU) by default (set
    # by Config.load); any GPU failure falls back to the CPU.
    # Transcription itself is CPU-only (CTranslate2 has no Apple GPU backend).
    diarize_device: str = "cpu"
    # Seconds of audio per Whisper chunk (whisperx default 30). Shorter keeps
    # each chunk under Whisper's 448-token text limit, which a 30 s chunk of a
    # densely tokenized language (Georgian) exceeds.
    chunk_size: int = 30
    # The route table: detected language -> engine (engines.py). Anything not
    # listed, and an UNCERTAIN language, goes to whisper_engine.
    engines: dict[str, str] = field(
        default_factory=lambda: dict(speech_engines.DEFAULT_ROUTES)
    )
    whisper_engine: str = field(default_factory=speech_engines.default_whisper_engine)
    # whispermlx's precision: float16 by the owner's decision.
    whisper_precision: str = speech_engines.DEFAULT_WHISPER_PRECISION
    # Omnilingual, for the languages the route table sends to it: its model
    # and precision (bfloat16 on the Apple GPU by the owner's decision; float32 on
    # the CPU, platforms.py).
    omnilingual_model: str = speech_engines.DEFAULT_OMNI_MODEL
    omnilingual_precision: str = field(
        default_factory=speech_engines.default_omni_precision
    )
    # One engine forced for this run: auto (the route table), whisper or
    # omni. Set per run only (make run ENGINE=..., AUDIO_TO_INSIGHT_ENGINE),
    # never in config.yaml, so a test run cannot become the default.
    force_engine: str = "auto"


@dataclass
class CodingConfig:
    """AI coding in the run (docs/design/AI-CODING.md): every translated
    transcript (and every corrected English one) gets a first, inductive
    coding pass, and Analysis/AI_Coding/ a new .qdpx whenever one was added.
    No default model: `make coding-eval` picks it, and until one is named
    here the run report says "coding not configured"."""

    enabled: bool = True
    backend: str = "dkfz"  # or "blablador" (FZJ), or "ollama" (this Mac)
    model: str = ""
    mode: str = "chunks"  # or "whole": the interview in one call
    reviewer: str = "Reviewer"  # the first user in the .qdpx (QualCoder)
    context: str = ""  # one line about the study; a marker's coding_context wins


def _coding(raw: Any, config_path: Path) -> CodingConfig:
    from audio_to_insight import llm

    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ConfigError(f"coding in {config_path} must be a mapping")
    known = {"enabled", "backend", "model", "mode", "reviewer", "context"}
    unknown = set(raw) - known
    if unknown:
        raise ConfigError(f"coding in {config_path}: unknown key(s) {sorted(unknown)}")
    backend = str(raw.get("backend") or _chosen_backend(config_path)).lower()
    if backend not in llm.BACKENDS:
        raise ConfigError(
            f"coding.backend {backend!r} in {config_path}: use one of "
            f"{', '.join(services.names())} (config/services.yaml)"
        )
    if (
        backend == "ollama"
        and os.environ.get("AUDIO_TO_INSIGHT_RUNTIME") == "docker-linux"
    ):
        raise ConfigError(
            f"coding.backend ollama in {config_path}: the VM's container has no "
            "Ollama (a local model is for the Mac); use dkfz there"
        )
    if backend == "ollama" and not platforms.apple_gpu():
        raise ConfigError(
            f"coding.backend ollama in {config_path}: a model on this computer "
            "needs a Mac with Apple Silicon (M1 or later; Ollama on its GPU)"
        )
    mode = str(raw.get("mode") or "chunks")
    if mode not in ("whole", "chunks"):
        raise ConfigError(f"coding.mode in {config_path}: whole or chunks")
    model = str(raw.get("model") or services.coding_model(backend))
    if model:
        try:
            llm.check_name(model, backend)  # its naming rule, chat models
            if backend != "ollama" and services.strict_thinking(backend):
                llm.no_thinking(model)  # thinking can be switched off
            elif backend == "ollama":
                llm.Client(model=model, backend="ollama")  # local, not a cloud model
        except llm.LLMError as exc:
            raise ConfigError(f"coding.model in {config_path}: {exc}") from exc
    return CodingConfig(
        enabled=bool(raw.get("enabled", True)),
        backend=backend,
        model=model,
        mode=mode,
        reviewer=str(raw.get("reviewer") or "Reviewer"),
        context=" ".join(str(raw.get("context") or "").split()),
    )


@dataclass
class TranslationConfig:
    """Translation in the run (docs/design/TRANSLATION.md, step 2): every
    reviewed `_CORRECTED` file in Working_On gets its `_TRANSLATED` copy in
    Translated/, through this machine's service (DKFZ's API unless setup
    chose another). On wherever the backend's
    key is set; without it the run says "not configured" and goes on."""

    enabled: bool = True
    backend: str = "dkfz"  # or "blablador" (FZJ), or "ollama" (this Mac)
    model: str = ""  # the service's translation_model (services.yaml); Ollama: named
    prompt: str = ""  # translate.PROMPT_VERSION
    window: int | None = None  # lines per request (translate.WINDOW)


def _chosen_backend(config_path: Path) -> str:
    """This machine's backend when config.yaml names none: the one chosen
    at make setup (AUDIO_TO_INSIGHT_BACKEND in .env), else dkfz."""
    try:
        return services.default_backend()
    except services.ServicesError as exc:
        raise ConfigError(f"{exc} (read with {config_path})") from exc


def _translation(raw: Any, config_path: Path) -> TranslationConfig:
    from audio_to_insight import llm, translate

    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ConfigError(f"translation in {config_path} must be a mapping")
    unknown = set(raw) - {"enabled", "model", "prompt", "backend", "window"}
    if unknown:
        raise ConfigError(
            f"translation in {config_path}: unknown key(s) {sorted(unknown)}"
        )
    backend = str(raw.get("backend") or _chosen_backend(config_path)).lower()
    if backend not in translate.BACKENDS:
        raise ConfigError(
            f"translation.backend {backend!r} in {config_path}: use one of "
            f"{', '.join(services.names())} (config/services.yaml)"
        )
    prompt = str(raw.get("prompt") or translate.PROMPT_VERSION)
    allowed = list(translate.PROMPTS)  # the same rules for every backend
    if prompt not in allowed:
        raise ConfigError(
            f"translation.prompt {prompt!r} in {config_path}: use one of "
            f"{', '.join(sorted(allowed))}"
        )
    window = raw.get("window")
    if window is not None and (not isinstance(window, int) or not 1 <= window <= 200):
        raise ConfigError(f"translation.window in {config_path}: 1 to 200 lines")
    if (
        backend == "ollama"
        and os.environ.get("AUDIO_TO_INSIGHT_RUNTIME") == "docker-linux"
    ):
        raise ConfigError(
            f"translation.backend ollama in {config_path}: the VM's container has "
            "no Ollama (a local model is for the Mac); use dkfz there"
        )
    if backend == "ollama" and not platforms.apple_gpu():
        raise ConfigError(
            f"translation.backend ollama in {config_path}: a model on this computer "
            "needs a Mac with Apple Silicon (M1 or later; Ollama on its GPU)"
        )
    model = str(raw.get("model") or "")
    try:
        if backend in translate.REMOTE:
            # The service's own translation model unless named
            # (config/services.yaml); none at all: "not configured" in the
            # report, and transcription goes on.
            model = model or services.translation_model(backend)
            if model:
                llm.check_name(model, backend)  # its naming rule, chat models
                if services.strict_thinking(backend):
                    llm.no_thinking(model)  # thinking can be switched off
        else:
            # This Mac's local model (make setup); none named: translation
            # is "not configured" in the report, the run goes on.
            model = model or services.translation_model(backend)
            if model:
                translate.Ollama(model=model, prompt=prompt)  # local, not cloud
    except (translate.TranslationError, llm.LLMError) as exc:
        raise ConfigError(f"translation.model in {config_path}: {exc}") from exc
    return TranslationConfig(
        enabled=bool(raw.get("enabled", True)),
        backend=backend,
        model=model,
        prompt=prompt,
        window=window,
    )


def _chunk_size(tr_raw: dict[str, Any]) -> int:
    """AUDIO_TO_INSIGHT_CHUNK_SIZE wins (a one-off test run), then
    config.yaml, then whisperx's 30 s. Whisper hears at most 30 s at once."""
    raw = os.environ.get("AUDIO_TO_INSIGHT_CHUNK_SIZE") or tr_raw.get("chunk_size")
    if raw in (None, ""):
        return 30
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ConfigError(
            f"chunk_size must be a whole number of seconds: {raw!r}"
        ) from exc
    if not 5 <= value <= 30:
        raise ConfigError(f"chunk_size must be between 5 and 30 seconds, not {value}")
    return value


def _diarize_device(tr_raw: dict[str, Any]) -> str:
    """Where pyannote runs. AUDIO_TO_INSIGHT_DIARIZE_DEVICE wins, then
    config.yaml; otherwise the Apple GPU ("mps") on an Apple Silicon Mac and
    the CPU elsewhere (platforms.py). The runner falls back to the CPU if the
    GPU fails; a machine without the Apple GPU is never asked for it."""
    raw = os.environ.get("AUDIO_TO_INSIGHT_DIARIZE_DEVICE") or tr_raw.get(
        "diarize_device"
    )
    device = str(raw or platforms.device()).strip().lower()
    if device not in ("mps", "cpu"):
        raise ConfigError(f"diarize_device {raw!r}: use mps (the Apple GPU) or cpu")
    if device == "mps" and not platforms.apple_gpu():
        raise ConfigError(
            f"diarize_device mps: {platforms.machine()} has no Apple GPU. Remove "
            "the diarize_device line from config.yaml (here it runs on the CPU)."
        )
    return device


def _threads(tr_raw: dict[str, Any]) -> int | None:
    """CPU threads for whisperx. AUDIO_TO_INSIGHT_THREADS wins (scripts/native.sh
    sets it from NATIVE_THREADS in .env), then config.yaml. 0 or unset means
    whisperx's own default (None)."""
    raw = os.environ.get("AUDIO_TO_INSIGHT_THREADS")
    if raw in (None, ""):
        raw = tr_raw.get("threads") or 0
    return int(raw) or None


def top_dir() -> Path:
    """The one folder for everything (scripts/paths.sh): app/ (the program),
    system/ (what the pipeline installs and produces), workspace/ (the
    projects kept on this Mac). ~/audio-to-insight, or AUDIO_TO_INSIGHT_TOP."""
    raw = os.environ.get("AUDIO_TO_INSIGHT_TOP")
    return Path(raw).expanduser() if raw else Path.home() / "audio-to-insight"


def home_dir() -> Path:
    """The system folder: Python, models, working files, logs, timing data.
    ~/audio-to-insight/system, or AUDIO_TO_INSIGHT_HOME."""
    raw = os.environ.get("AUDIO_TO_INSIGHT_HOME")
    return Path(raw).expanduser() if raw else top_dir() / "system"


def work_dir() -> Path:
    """Where the working data lives: state/ (records, timing rows, thesis
    data), staging/ and logs/. The system folder, except for make demo
    (AUDIO_TO_INSIGHT_WORK), whose results are kept apart from the thesis
    data while it uses the same models."""
    raw = os.environ.get("AUDIO_TO_INSIGHT_WORK")
    return Path(raw).expanduser() if raw else home_dir()


def state_path() -> Path:
    """The state folder: every record and row (state/*.jsonl) goes here."""
    return work_dir() / "state"


def envs_dir() -> Path:
    """Where the Python environments are (venv, venv-lid, ...): the system
    folder on a Mac (native.sh builds them there); in the VM's image, the
    image itself (AUDIO_TO_INSIGHT_ENVS, docker/Dockerfile), so the data
    volume holds only models and working data."""
    raw = os.environ.get("AUDIO_TO_INSIGHT_ENVS")
    return Path(raw).expanduser() if raw else home_dir()


def _load_nextcloud(nc_raw: dict[str, Any], config_path: Path) -> NextcloudConfig:
    """Read the nextcloud section.

    A list of project folder names, each laid out from
    templates/Project_Template.zip (optional: discovery finds every folder
    with a marker):

        nextcloud:
          remote: nc
          projects:
            - "Example Study"
    """
    remote = nc_raw.get("remote")
    if not remote:
        raise ConfigError(f"nextcloud.remote is missing in {config_path}")

    if nc_raw.get("project_root"):
        raise ConfigError(
            f"nextcloud.project_root in {config_path} is no longer read: list "
            "the project under nextcloud.projects, or drop it (discovery finds "
            "every folder with a marker)"
        )
    entries = nc_raw.get("projects") or []
    discover = bool(nc_raw.get("discover", True))
    if not entries and not discover:
        raise ConfigError(
            f"nextcloud.projects is empty and discovery is off in {config_path}. "
            "List a project, or set nextcloud.discover: true."
        )

    projects: list[Project] = []
    for entry in entries:
        if isinstance(entry, dict) and entry.get("folders"):
            raise ConfigError(
                f"project {entry.get('name')!r} in {config_path}: `folders` (an "
                "older layout) is no longer read; every project uses the "
                "standard layout"
            )
        if isinstance(entry, dict) and entry.get("name"):
            entry = entry["name"]
        if not isinstance(entry, str) or not entry.strip("/ "):
            raise ConfigError(
                f"nextcloud.projects entry {entry!r} in {config_path} must be a "
                "folder name"
            )
        projects.append(make_project(remote, entry))

    names = [p.name for p in projects]
    slugs = [p.slug for p in projects]
    if len(set(names)) != len(names) or len(set(slugs)) != len(slugs):
        raise ConfigError(
            f"nextcloud.projects in {config_path} lists the same project twice, "
            "or two names that differ only in punctuation"
        )
    return NextcloudConfig(
        remote=remote,
        projects=projects,
        discover=discover,
        discover_depth=int(nc_raw.get("discover_depth", 4)),
    )


@dataclass
class Config:
    nextcloud: NextcloudConfig
    transcription: TranscriptionConfig
    audio_formats: list[str]
    data_dir: Path
    state_dir: Path
    bench_path: Path = Path("bench.jsonl")
    raw: dict[str, Any] = field(default_factory=dict)
    translation: TranslationConfig = field(default_factory=TranslationConfig)
    coding: CodingConfig = field(default_factory=CodingConfig)

    # -- loading --------------------------------------------------------------

    @classmethod
    def load(cls, path: str | Path | None = None) -> Config:
        config_path = Path(
            path or os.environ.get("AUDIO_TO_INSIGHT_CONFIG") or REPO_CONFIG
        )
        if not config_path.exists():
            raise ConfigError(
                f"Config file not found: {config_path}\n"
                "Copy config/config.example.yaml to config/config.yaml, "
                "or run: make setup"
            )

        try:
            raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            raise ConfigError(f"{config_path} is not valid YAML: {exc}") from exc

        nextcloud = _load_nextcloud(raw.get("nextcloud") or {}, config_path)

        tr_raw = raw.get("transcription") or {}
        try:
            routes, whisper_engine = speech_engines.check_routes(
                tr_raw.get("engines", speech_engines.DEFAULT_ROUTES),
                tr_raw.get("whisper_engine"),
            )
            whisper_precision = speech_engines.check_precision(
                tr_raw.get("whisper_precision")
            )
            force_engine = speech_engines.check_force(
                os.environ.get("AUDIO_TO_INSIGHT_ENGINE")
            )
            omnilingual_precision = speech_engines.check_omni_precision(
                tr_raw.get("omnilingual_precision")
            )
        except speech_engines.RouteError as exc:
            raise ConfigError(f"{exc} (in {config_path})") from exc
        diarize_device = _diarize_device(tr_raw)
        transcription = TranscriptionConfig(
            model=tr_raw.get("model", "large-v3"),
            compute_type=tr_raw.get("compute_type", "float32"),
            batch_size=int(tr_raw.get("batch_size", 8)),
            language=tr_raw.get("language"),
            diarize=bool(tr_raw.get("diarize", True)),
            min_speakers=tr_raw.get("min_speakers"),
            max_speakers=tr_raw.get("max_speakers"),
            languages_without_alignment=tr_raw.get(
                "languages_without_alignment", ["gn"]
            ),
            threads=_threads(tr_raw),
            diarize_device=diarize_device,
            chunk_size=_chunk_size(tr_raw),
            engines=routes,
            whisper_engine=whisper_engine,
            whisper_precision=whisper_precision,
            omnilingual_model=str(
                tr_raw.get("omnilingual_model") or speech_engines.DEFAULT_OMNI_MODEL
            ),
            omnilingual_precision=omnilingual_precision,
            force_engine=force_engine,
        )

        data_dir = work_dir()
        state_dir = state_path()
        bench_out = Path((raw.get("benchmark") or {}).get("output", "bench.jsonl"))
        if not bench_out.is_absolute():
            bench_out = state_dir / bench_out
        elif bench_out.parts[:2] == ("/", "state"):
            # "/state/..." is what config.yaml files copied from an older
            # example say (the retired Docker setup); it means this state folder.
            bench_out = state_dir.joinpath(*bench_out.parts[2:])

        config = cls(
            nextcloud=nextcloud,
            transcription=transcription,
            audio_formats=[
                fmt.lower() for fmt in raw.get("audio_formats", DEFAULT_AUDIO_FORMATS)
            ],
            data_dir=data_dir,
            state_dir=state_dir,
            bench_path=bench_out,
            raw=raw,
            translation=_translation(raw.get("translation"), config_path),
            coding=_coding(raw.get("coding"), config_path),
        )
        config.validate()
        return config

    # -- validation -----------------------------------------------------------

    def validate(self) -> None:
        problems: list[str] = []

        if self.transcription.compute_type != "float32":
            problems.append(
                f"transcription.compute_type={self.transcription.compute_type!r}: "
                "this project uses float32 everywhere (more accurate, and what "
                "every earlier transcript used). See CLAUDE.md."
            )

        if (
            self.transcription.diarize
            and not os.environ.get("HF_TOKEN")
            and not modelpack.installed()
        ):
            problems.append(
                "transcription.diarize is true, but there is neither the speaker "
                "model pack nor HF_TOKEN. Put the model-pack folder into the code "
                "folder and type: make update. Or type: make setup (token)."
            )

        for directory in (self.data_dir, self.state_dir):
            if not directory.exists():
                problems.append(f"{directory} does not exist. Type: make update")

        if problems:
            raise ConfigError("Configuration problems:\n  - " + "\n  - ".join(problems))

    # -- derived paths --------------------------------------------------------

    @property
    def staging_dir(self) -> Path:
        path = self.data_dir / "staging"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def log_path(self) -> Path:
        path = self.data_dir / "logs"
        path.mkdir(parents=True, exist_ok=True)
        return path / "pipeline.log"

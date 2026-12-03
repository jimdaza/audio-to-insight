"""Which speech engine transcribes a recording, and how it is described.

Owner's decisions (2026-10-09, docs/design/GPU-ENGINES.md): the engine is
chosen by the detected language from a small route table in config.yaml,
Whisper the default:

    transcription:
      engines:            # language -> engine; anything not listed: whisper
        ka: omnilingual
      whisper_engine: whispermlx

An UNCERTAIN language goes to Whisper. The table is the only place a
language is named; no marker or project setting chooses an engine.

Built (steps 1 to 3 of the design): Whisper runs as whispermlx on the Apple
GPU in float16 (whisper_precision); Omnilingual (omniASR_CTC_1B_v2) on the
Apple GPU in bfloat16 (omnilingual_precision) for the languages the table
sends to it. When a GPU engine fails, the next takes over (transcribe.run):
omnilingual -> whispermlx -> WhisperX on the CPU in float32. `planned` records
what the table chose, `fallback` why another engine ran.

On a machine without the Apple GPU (the Linux VM, an Intel Mac; owner's
decision, 2026-10-26) the same table applies with the CPU engines: Whisper is
WhisperX in float32 and Omnilingual runs on the CPU in float32
(platforms.py); its fallback is WhisperX.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from audio_to_insight import platforms

WHISPERX = "whisperx"
WHISPERMLX = "whispermlx"
OMNILINGUAL = "omnilingual"
WHISPER = "whisper"  # in the route table: whichever Whisper engine is set

WHISPER_ENGINES = (WHISPERMLX, WHISPERX)
ROUTE_VALUES = (WHISPER, OMNILINGUAL)
IMPLEMENTED = (WHISPERX, WHISPERMLX, OMNILINGUAL)

DEFAULT_ROUTES = {"ka": OMNILINGUAL}
# The Mac's; default_whisper_engine() is this machine's.
DEFAULT_WHISPER_ENGINE = WHISPERMLX
# Owner's decision: the GPU Whisper in float16, the one exception to float32
# for Whisper. float32 is allowed for a comparison run.
WHISPER_PRECISIONS = ("float16", "float32")
DEFAULT_WHISPER_PRECISION = "float16"
# Owner's decision: Omnilingual in bfloat16, the library's default, in which
# all its measurements were made. float32 is allowed for a comparison run.
DEFAULT_OMNI_MODEL = "omniASR_CTC_1B_v2"
OMNI_PRECISIONS = ("bfloat16", "float32")
DEFAULT_OMNI_PRECISION = "bfloat16"

_LANGUAGE_CODE = re.compile(r"^[a-z]{2,3}$")


def default_whisper_engine() -> str:
    """whispermlx on an Apple Silicon Mac, WhisperX on the CPU elsewhere."""
    return WHISPERMLX if platforms.apple_gpu() else WHISPERX


def default_omni_precision() -> str:
    """bfloat16 on the Apple GPU (as measured); float32 on the CPU (owner,
    2026-10-26: float32 everywhere but the GPU engines)."""
    return DEFAULT_OMNI_PRECISION if platforms.apple_gpu() else "float32"


# Output families (owner's decision, 2026-10-09): the files in AI_Backup and
# the completion marker carry the family of the engine that made them, so a
# recording can be transcribed once per family and nothing overwrites the
# other: REC001_transcript.w.docx, REC001.om.txt, .complete.w.json. Whisper's
# engines (whispermlx and the WhisperX fallback: the same model) are one
# family.
FAMILIES = {WHISPERMLX: "w", WHISPERX: "w", OMNILINGUAL: "om"}

# Forcing one engine for a whole run (make run ENGINE=omni / ENGINE=whisper);
# "auto" is the route table. Accepted spellings -> the canonical name.
FORCE = {
    "auto": "auto",
    "": "auto",
    "whisper": "whisper",
    "w": "whisper",
    "omni": "omni",
    "om": "omni",
    "omnilingual": "omni",
}
FORCED_FAMILY = {"whisper": "w", "omni": "om"}


def family(engine: str) -> str:
    """The output family of an engine: "w" (Whisper) or "om" (Omnilingual)."""
    return FAMILIES[engine]


def check_force(value: object) -> str:
    """auto, whisper or omni; a forced engine applies to the whole run."""
    key = str(value if value is not None else "auto").strip().lower()
    if key not in FORCE:
        raise RouteError(
            f"engine {value!r}: use auto (the route table), whisper or omni"
        )
    return FORCE[key]


class RouteError(ValueError):
    pass


def check_routes(routes: object, whisper_engine: object) -> tuple[dict, str]:
    """Validate the route table and the Whisper engine from config.yaml.
    Returns them normalised (lower case)."""
    if routes is None:
        routes = {}
    if not isinstance(routes, dict):
        raise RouteError(
            "transcription.engines must map language codes to engines, "
            "e.g. {ka: omnilingual}"
        )
    clean: dict[str, str] = {}
    for language, engine in routes.items():
        code, value = str(language).strip().lower(), str(engine).strip().lower()
        if not _LANGUAGE_CODE.match(code):
            raise RouteError(
                f"transcription.engines: {language!r} is not a language code "
                "(two or three letters, as Whisper writes them: ka, ar, de)"
            )
        if value not in ROUTE_VALUES:
            raise RouteError(
                f"transcription.engines: {code}: {engine!r} must be one of "
                f"{', '.join(ROUTE_VALUES)}"
            )
        clean[code] = value
    whisper = str(whisper_engine or default_whisper_engine()).strip().lower()
    if whisper not in WHISPER_ENGINES:
        raise RouteError(
            f"transcription.whisper_engine: {whisper_engine!r} must be one of "
            f"{', '.join(WHISPER_ENGINES)}"
        )
    if whisper == WHISPERMLX and not platforms.apple_gpu():
        raise RouteError(
            f"transcription.whisper_engine: whispermlx needs an Apple Silicon "
            f"Mac; {platforms.machine()} runs Whisper as whisperx on the CPU. "
            "Remove the whisper_engine line"
        )
    return clean, whisper


def check_precision(
    value: object,
    allowed: tuple[str, ...] = WHISPER_PRECISIONS,
    default: str = DEFAULT_WHISPER_PRECISION,
    setting: str = "whisper_precision",
) -> str:
    precision = str(value or default).strip().lower()
    if precision not in allowed:
        raise RouteError(
            f"transcription.{setting}: {value!r} must be one of {', '.join(allowed)}"
        )
    return precision


def check_omni_precision(value: object) -> str:
    """Omnilingual's precision: bfloat16 on the Apple GPU by default, float32
    on the CPU, the only one allowed there."""
    precision = check_precision(
        value, OMNI_PRECISIONS, default_omni_precision(), "omnilingual_precision"
    )
    if precision != "float32" and not platforms.apple_gpu():
        raise RouteError(
            f"transcription.omnilingual_precision: {precision} is for the Apple "
            f"GPU; on {platforms.machine()} Omnilingual runs on the CPU in "
            "float32. Remove the omnilingual_precision line"
        )
    return precision


def plan(
    language: str | None,
    routes: dict[str, str],
    whisper_engine: str,
    force: str = "auto",
) -> str:
    """The engine for a recording. Forced for the whole run (whisper, omni),
    or the route table's choice; an UNCERTAIN language (None) -> Whisper."""
    if force == "omni":
        return OMNILINGUAL
    if force == "whisper":
        return whisper_engine
    choice = routes.get(language or "", WHISPER)
    return whisper_engine if choice == WHISPER else choice


@dataclass
class Engine:
    """What actually transcribed a recording: for the bench row and the DOCX."""

    name: str
    model: str
    precision: str
    decoding: str
    device: str
    planned: str  # what the route table chose
    word_timing: str = "wav2vec2"
    fallback: str | None = None  # why the planned GPU engine did not run

    @property
    def substituted(self) -> bool:
        return self.planned != self.name

    def label(self) -> str:
        """The DOCX header line."""
        device = {"cpu": "CPU", "mps": "Apple GPU"}.get(self.device, self.device)
        names = {
            WHISPERX: "WhisperX",
            WHISPERMLX: "whispermlx",
            OMNILINGUAL: "Omnilingual",
        }
        model = f"Whisper {self.model}" if self.name in WHISPER_ENGINES else self.model
        label = (
            f"{names.get(self.name, self.name)}, {model}, "
            f"{self.precision}, {self.decoding}, {device}"
        )
        if self.fallback:
            label += f" (fallback: {self.fallback})"
        return label

    def row(self) -> dict[str, str]:
        return {
            "engine": self.name,
            "engine_model": self.model,
            "precision": self.precision,
            "decoding": self.decoding,
            "engine_device": self.device,
            "engine_planned": self.planned,
            "word_timing": self.word_timing,
            "engine_fallback": self.fallback,
        }


def choose(
    planned: str,
    model: str,
    compute_type: str,
    whisper_engine: str = DEFAULT_WHISPER_ENGINE,
    whisper_precision: str = DEFAULT_WHISPER_PRECISION,
    omni_model: str = DEFAULT_OMNI_MODEL,
    omni_precision: str = DEFAULT_OMNI_PRECISION,
) -> Engine:
    """The engine that is to run. Whether it actually ran is known only
    afterwards: see `fell_back`."""
    runs = planned if planned in IMPLEMENTED else whisper_engine
    if runs == OMNILINGUAL:
        return Engine(
            name=OMNILINGUAL,
            model=omni_model,
            precision=omni_precision,
            decoding="greedy (CTC)",
            device=platforms.device(),
            planned=planned,
        )
    if runs == WHISPERMLX:
        return gpu_whisper(model, whisper_precision, planned)
    return cpu_whisperx(model, compute_type, planned)


def gpu_whisper(model: str, precision: str, planned: str) -> Engine:
    """whispermlx on the Apple GPU: greedy decoding (mlx-whisper has no beam
    search), in float16 by the owner's decision."""
    return Engine(
        name=WHISPERMLX,
        model=model,
        precision=precision,
        decoding="greedy",
        device="mps",
        planned=planned,
    )


def cpu_whisperx(model: str, compute_type: str, planned: str) -> Engine:
    """WhisperX on the CPU in float32 with whisperx's default beam search
    (beam size 5): today's pipeline, and the GPU engines' last fallback."""
    return Engine(
        name=WHISPERX,
        model=model,
        precision=compute_type,
        decoding="beam 5",
        device="cpu",
        planned=planned,
    )


def fell_back(
    engine: Engine,
    ran: str,
    device: str,
    reason: str | None,
    whisper_model: str = "large-v3",
    whisper_precision: str = DEFAULT_WHISPER_PRECISION,
) -> Engine:
    """The engine record after transcription: the engine that took over, if
    the chosen one failed, with the reason; else the device used."""
    if ran == engine.name:
        engine.device = device or engine.device
        return engine
    if ran == WHISPERMLX:
        replaced = gpu_whisper(whisper_model, whisper_precision, engine.planned)
    else:
        replaced = cpu_whisperx(whisper_model, "float32", engine.planned)
    replaced.fallback = reason or f"{engine.name} did not run"
    return replaced

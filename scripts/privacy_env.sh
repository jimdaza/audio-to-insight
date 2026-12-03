# shellcheck shell=bash
# =============================================================================
#  No usage reports, ever (CLAUDE.md, hard rule 7; docs/EGRESS-AUDIT.md).
#  Sourced by scripts/native.sh, lab/asr_trial.sh and install.sh; the
#  runners set the same list themselves (PRIVACY_ENV), so a process started
#  any other way is covered too. tests/test_no_telemetry.py keeps both equal.
# =============================================================================
export PYANNOTE_METRICS_ENABLED=false     # pyannote.audio 4: otel.pyannote.ai, on by default
export OTEL_SDK_DISABLED=true             # any OpenTelemetry sender: off
export HF_HUB_DISABLE_TELEMETRY=1         # huggingface_hub: library details in requests
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1    # the HF token only where code passes it
export DO_NOT_TRACK=1                     # the common opt-out many tools honor
export WANDB_MODE=disabled                # Weights & Biases (NeMo try-out): never
export DISABLE_SAFETENSORS_CONVERSION=true  # transformers: no background request for a
                                          # converted copy of a model just downloaded
                                          # (it fetched a second 1.26 GB copy of the
                                          # Arabic and Georgian alignment models)
export HOMEBREW_NO_ANALYTICS=1            # Homebrew's install analytics
unset PYANNOTEAI_API_KEY                  # pyannote's paid cloud service: never

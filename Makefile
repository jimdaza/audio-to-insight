# =============================================================================
#  audio-to-insight
#
#  Runs on a Mac (Apple Silicon), directly on macOS (scripts/native.sh):
#    bash install.sh   once per Mac (docs/INSTALL.md)
#    make menu         the everyday commands by number (no typing)
#    make doctor       is everything ready?
#    make dry-run      what would happen (writes nothing)
#    make run          process what is waiting
#    make update       get the latest version
#
#  Type `make help` for the rest. Using it: docs/MANUAL.md.
# =============================================================================

SHELL      := /bin/bash
.DEFAULT_GOAL := help

# No usage reports: Homebrew's analytics off for every brew this Makefile
# runs (make hooks); the full list is scripts/privacy_env.sh.
export HOMEBREW_NO_ANALYTICS := 1

# A copy made by `make bundle` has no git; its VERSION file names the commit.
GIT_SHA    := $(shell git rev-parse --short HEAD 2>/dev/null || awk 'NR==1 {print $$1}' VERSION 2>/dev/null || echo unknown)
GIT_TAG    := $(shell git describe --tags --exact-match 2>/dev/null || echo dev)

export GIT_SHA
export GIT_TAG

# Every pipeline command runs through scripts/native.sh, which refuses to
# start anywhere but macOS.
NATIVE     := bash scripts/native.sh

.PHONY: menu
menu:  ## The everyday commands by number (or double-click audio-to-insight.command in ~/audio-to-insight)
	@bash scripts/menu.sh

.PHONY: help
help:  ## Show this help
	@echo "audio-to-insight (macOS, Apple Silicon)"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' Makefile \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'
	@echo ""
	@echo "  The speech-engine try-outs and scoring: make lab"
	@echo "  Current: sha=$(GIT_SHA) tag=$(GIT_TAG)"

# --- First-time setup --------------------------------------------------------

.PHONY: hooks
hooks:  ## Install the pre-commit secret guard (needs a git repo)
	@test -d .git || { \
		echo "Not a git repository yet. The secret guard installs into git,"; \
		echo "so run this first:"; echo; echo "    git init"; echo; exit 1; }
	@command -v pre-commit >/dev/null 2>&1 || { \
		echo "Installing pre-commit..."; brew install -q pre-commit || exit 1; }
	pre-commit install
	@echo
	@echo "Note: the first commit may fail once while the hooks reformat files."
	@echo "That is them working. Re-stage with 'git add -A' and commit again."
	@echo "Hooks installed. Secrets and participant data are now blocked at commit time."

.PHONY: setup
setup:  ## Prompt for credentials, validate each, then write .env
	@bash scripts/setup.sh

.PHONY: service
service:  ## Choose this computer's translation and coding service again (DKFZ API, Blablador, a model on this Mac), nothing else
	@bash scripts/service.sh

.PHONY: doctor
doctor:  ## Check this Mac is ready, read only
	@bash scripts/doctor.sh

# --- Everyday ------------------------------------------------------------------

.PHONY: dry-run
dry-run:  ## Show what a run would do; writes nothing, uploads nothing [ENGINE=whisper|omni]
	@$(NATIVE) dry-run $(if $(ENGINE),--engine $(ENGINE))

.PHONY: run
run:  ## Process everything waiting, then stop (V=1 for more detail) [ENGINE=whisper|omni to force one]
	@$(NATIVE) run $(if $(V),-v) $(if $(ENGINE),--engine $(ENGINE))

.PHONY: schedule
schedule:  ## Run automatically every hour [EVERY=minutes] [BATTERY=1]; nothing keeps running in between
	@BATTERY=$(BATTERY) bash scripts/schedule.sh install $(EVERY)

.PHONY: unschedule
unschedule:  ## Stop the automatic runs
	@bash scripts/schedule.sh remove

.PHONY: schedule-status
schedule-status:  ## Whether runs are scheduled, and the last scheduled runs
	@bash scripts/schedule.sh status

.PHONY: logs
logs:  ## Follow the pipeline log
	@$(NATIVE) logs

.PHONY: bench
bench:  ## Timing and memory per stage, per runtime (thesis data)
	@$(NATIVE) bench

.PHONY: services
services:  ## The translation and coding services (config/services.yaml): what the pipeline uses, and whether each still offers it [LIVE=1: also one short public text through translation and coding]
	@$(NATIVE) services $(if $(LIVE),--live)

.PHONY: models
models:  ## Every model this computer's service offers, and what the pipeline makes of it [BACKEND=dkfz|blablador|ollama|...]
	@$(NATIVE) models $(if $(BACKEND),--only "$(BACKEND)")

.PHONY: warmup
warmup:  ## The speech test: English and German through every step once, which downloads their models (FORCE=1 runs it again)
	@$(NATIVE) warmup $(if $(FORCE),--force)

.PHONY: translate-file
TRANSLATE_OPTS = $(if $(BACKEND),--backend "$(BACKEND)") $(if $(MODEL),--model "$(MODEL)") $(if $(filter on,$(THINKING)),--thinking) $(if $(PROMPT),--prompt "$(PROMPT)") $(if $(WINDOW),--window "$(WINDOW)") $(if $(OUT),--out-dir "$(OUT)")

translate-file:  ## Translate one reviewed file into English (the service chosen at setup, its model in config/services.yaml): FILE="..._CORRECTED.docx" [BACKEND=ollama|blablador MODEL=...] [THINKING=on] [PROMPT=...] [WINDOW=20] [OUT=folder]
	@test -n "$(FILE)" || { echo 'Usage: make translate-file FILE="REC001_transcript_CORRECTED.docx"'; exit 1; }
	@$(NATIVE) translate-file "$(FILE)" $(TRANSLATE_OPTS)

.PHONY: translate-folder
translate-folder:  ## Translate every ..._CORRECTED.docx in a folder (finished ones are skipped): DIR="..." [BACKEND=ollama|blablador MODEL=...] [PROMPT=...] [WINDOW=...] [OUT=...]
	@test -n "$(DIR)" || { echo 'Usage: make translate-folder DIR="folder with the _CORRECTED files"'; exit 1; }
	@$(NATIVE) translate-file "$(DIR)" $(TRANSLATE_OPTS)

.PHONY: translate-compare
translate-compare:  ## Models side by side, kept awake (Ollama by default; docs/LOCAL-MODELS.md): DIR="..." MODELS="gemma4:e4b qwen3.5:9b" [BACKEND=blablador] [WINDOW=...]
	@test -n "$(DIR)" -a -n "$(MODELS)" || { echo 'Usage: make translate-compare DIR="folder with the _CORRECTED files" MODELS="gemma4:e4b qwen3.5:9b"'; exit 1; }
	@$(NATIVE) translate-compare "$(DIR)" "$(MODELS)" $(if $(BACKEND),--backend "$(BACKEND)") $(if $(PROMPT),--prompt "$(PROMPT)") $(if $(WINDOW),--window "$(WINDOW)")

.PHONY: translate
translate:  ## Translate the reviewed transcripts waiting in every project (no transcription; also part of every make run)
	@$(NATIVE) run --translate-only

.PHONY: demo
demo:  ## The whole pipeline on two public-domain readings, kept apart from thesis data: [BACKEND=dkfz|blablador|ollama] [MODEL=...] [CODING_MODEL=...] (ollama: fully local)
	@$(NATIVE) demo $(if $(BACKEND),--backend "$(BACKEND)") $(if $(MODEL),--model "$(MODEL)") $(if $(CODING_MODEL),--coding-model "$(CODING_MODEL)")

.PHONY: code
code:  ## AI-code the translated transcripts waiting in every project (config.yaml coding: model; also part of every make run)
	@$(NATIVE) run --code-only

.PHONY: coding-eval
coding-eval:  ## Compare coding models, whole vs chunks, original vs English (DKFZ API, kept awake): DIR="..." MODELS="..." [CONTEXT="research question"] [MODES="whole chunks"] [REVIEWER="name"] [OUT=...] [BACKEND=blablador]
	@test -n "$(DIR)" -a -n "$(MODELS)" || { echo 'Usage: make coding-eval DIR="folder with _CORRECTED and _TRANSLATED files" MODELS="model1 model2" CONTEXT="the research question"'; exit 1; }
	@$(NATIVE) coding-eval "$(DIR)" --models "$(MODELS)" $(if $(CONTEXT),--context "$(CONTEXT)") $(if $(MODES),--modes "$(MODES)") $(if $(REVIEWER),--reviewer "$(REVIEWER)") $(if $(OUT),--out "$(OUT)") $(if $(BACKEND),--backend "$(BACKEND)")

.PHONY: wer
wer:  ## Word error rate: machine vs the reviewers' _CORRECTED files (read only)
	@$(NATIVE) wer

.PHONY: env-locks
env-locks:  # Re-lock the pipeline's own side environments: language ID, GPU Whisper, Omnilingual (Apple Silicon, Python 3.12)
	@for e in lid whispermlx omnilingual; do \
		MACOSX_DEPLOYMENT_TARGET=15.0 uv pip compile -q --python-platform aarch64-apple-darwin \
		  --python-version 3.12 --custom-compile-command "make env-locks" \
		  requirements/$$e.in -o requirements/$$e.lock.txt || exit 1; \
	done

# The Linux VM's locks (docs/design/LINUX-VM.md): the same versions as the
# Mac's (each Mac lock is a constraint), for Debian x86_64 with torch's CPU
# build, every file with its hash. Linux-only additions: triton (whisperx
# asks for it on Linux; unused on the CPU), tbb and tcmlib (fairseq2n).
# fairseq2n's Linux build on PyPI needs CUDA's torch: its CPU build
# (0.6+cpu) comes from fairseq2's own index, by its exact file
# (requirements/omnilingual.linux.overrides.txt).
LINUX_LOCK = uv pip compile -q --python-platform x86_64-manylinux_2_28 \
	--torch-backend cpu --generate-hashes --emit-index-url \
	--custom-compile-command "make linux-locks"
.PHONY: linux-locks
linux-locks:  # Re-lock the Linux VM's environments from the Mac's locks (needs uv)
	$(LINUX_LOCK) --python-version 3.11 --only-binary :all: \
	  --no-binary antlr4-python3-runtime --no-binary docopt --no-binary julius \
	  --no-binary primepy -c requirements/pipeline.lock.txt \
	  requirements/pipeline.in -o requirements/pipeline.linux.lock.txt
	$(LINUX_LOCK) --python-version 3.12 --only-binary :all: \
	  requirements/build.in -o requirements/build.linux.lock.txt
	$(LINUX_LOCK) --python-version 3.12 --only-binary :all: \
	  -c requirements/lid.lock.txt requirements/lid.in \
	  -o requirements/lid.linux.lock.txt
	$(LINUX_LOCK) --python-version 3.12 --only-binary :all: --no-binary kenlm \
	  --override requirements/omnilingual.linux.overrides.txt \
	  -c requirements/omnilingual.lock.txt requirements/omnilingual.in \
	  -o requirements/omnilingual.linux.lock.txt
	$(LINUX_LOCK) --python-version 3.11 --only-binary :all: \
	  -c requirements/pipeline.lock.txt requirements/test.in \
	  -o requirements/test.linux.lock.txt

.PHONY: update
update:  ## Get the latest version (the Python environment is rebuilt only if the pins changed)
	@if [ ! -d .git ]; then \
		echo "This copy came as a zip (make bundle): it is updated with a new zip,"; \
		echo "not by make update (docs/INSTALL.md, Part D). Nothing changed."; \
		exit 0; fi
	@if ! git symbolic-ref -q HEAD >/dev/null; then \
		echo "On an older version (make rollback): back to the latest."; \
		b=$$(git rev-parse --abbrev-ref origin/HEAD 2>/dev/null); b=$${b#origin/}; \
		git checkout -q "$${b:-main}" || exit 1; \
	fi
	@before=$$(git rev-parse HEAD); \
	git pull --ff-only || exit 1; \
	$(MAKE) --no-print-directory _after-update BEFORE=$$before

# A second make, started after the pull, so the refresh always follows the
# freshly pulled Makefile, never the one that was loaded before it.
.PHONY: _after-update
_after-update:
	@test -n "$(BEFORE)" || { echo "Type: make update"; exit 1; }
	@$(NATIVE) setup
	@# The speech test skips itself unless what it depends on changed; when it
	@# did, the new models come now, not at the next interview.
	@$(NATIVE) warmup || echo "  The speech test did not pass (see above). On a network that allows downloads: make warmup"
	@if [ "$(BEFORE)" != "$$(git rev-parse HEAD)" ]; then \
		echo; echo "  What changed:"; \
		git log --no-merges --format='    %s' $(BEFORE)..HEAD | head -20; \
	else echo "  Already the latest version."; fi

.PHONY: public-copy
public-copy:  ## The clean public copy, without internal notes: REF=v1.0.0 (a release), or REF=main PUBLISHED=vX.Y.Z (a push without a release) [OUT=folder]
	@test -n "$(REF)" || { echo 'Usage: make public-copy REF=v1.0.0, or REF=main PUBLISHED=v0.9.2 [OUT=folder]'; exit 1; }
	python3 scripts/public_copy.py "$(REF)" "$(or $(OUT),$(HOME)/Desktop/audio-to-insight-$(REF)-public)" $(if $(PUBLISHED),--published "$(PUBLISHED)")

.PHONY: bundle
bundle:  ## Zip this version for a colleague's Mac: code only, no secrets, no history (to ~/Desktop)
	@test -d .git || { echo "make bundle needs the git copy of the code."; exit 1; }
	@git diff --quiet HEAD -- || { \
		echo "Uncommitted changes to the code: the zip would not match its"; \
		echo "version. Commit them, or undo them (git stash), first."; exit 1; }
	@sha=$$(git rev-parse --short HEAD); \
	tag=$$(git describe --tags --exact-match 2>/dev/null || echo dev); \
	out="$${BUNDLE_DIR:-$$HOME/Desktop}/audio-to-insight-Mac-$$sha.zip"; \
	tmp=$$(mktemp -d); \
	printf '%s %s %s\n' "$$sha" "$$tag" "$$(date -u +%Y-%m-%d)" > "$$tmp/VERSION"; \
	git archive --format=zip --prefix=audio-to-insight-Mac/ \
	  --add-file="$$tmp/VERSION" -o "$$out" HEAD || { rm -rf "$$tmp"; exit 1; }; \
	mkdir -p "$$tmp/audio-to-insight-Mac/config"; \
	if git ls-files --error-unmatch model-pack/speaker-diarization-community-1/PACK.json >/dev/null 2>&1; then \
	  echo "With the speaker model pack (in git): no Hugging Face token needed."; \
	else \
	  echo "The speaker model pack is not in git (make model-pack, then commit it): the colleague needs a Hugging Face token."; \
	fi; \
	server=$$(bash scripts/nextcloud_server.sh "$(CURDIR)"); \
	if [ -n "$$server" ]; then \
	  printf '%s\n' "$$server" > "$$tmp/audio-to-insight-Mac/config/nextcloud-server" && \
	  (cd "$$tmp" && zip -q "$$out" audio-to-insight-Mac/config/nextcloud-server) || { rm -rf "$$tmp"; exit 1; }; \
	  echo "With the Nextcloud address $$server: the colleague only presses Return."; \
	fi; \
	rm -rf "$$tmp"; \
	echo "Wrote $$out (version $$sha, $$tag)."; \
	echo "In it: the files tracked by git, the model pack and the Nextcloud address."; \
	echo "No .env, no password, no settings, no data."; \
	echo "Give it with docs/INSTALL.md; it unpacks to audio-to-insight-Mac/."

.PHONY: model-pack
model-pack:  ## Pack the speaker model once into model-pack/, to commit, so nobody needs a Hugging Face token
	@$(NATIVE) model-pack

.PHONY: new-project
new-project:  ## Create a ready-to-use project (in Nextcloud, or the projects folder on the Mac): NAME="Study name"
	@test -n "$(NAME)" || { echo 'Usage: make new-project NAME="Study name"'; exit 1; }
	@$(NATIVE) new-project "$(NAME)"

.PHONY: move-workspace
move-workspace:  ## Move this Mac's projects folder (setup option 2) into ~/audio-to-insight/workspace
	@bash scripts/move_workspace.sh

.PHONY: forget-project
forget-project:  ## Remove this machine's records of a finished project: NAME="..." [DROP_BENCH=1] [CONFIRM=1]
	@test -n "$(NAME)" || { echo 'Usage: make forget-project NAME="Project name" [DROP_BENCH=1] [CONFIRM=1]'; exit 1; }
	@$(NATIVE) forget-project "$(NAME)" $(if $(DROP_BENCH),--drop-bench) $(if $(CONFIRM),--confirm)

# The system folder (scripts/paths.sh), for DEV_PY and lab/lab.mk.
NATIVE_HOME   ?= $(or $(AUDIO_TO_INSIGHT_HOME),$(or $(AUDIO_TO_INSIGHT_TOP),$(HOME)/audio-to-insight)/system)

.PHONY: rollback
rollback:  ## Go back to a released version: make rollback TAG=v0.1.0
	@test -n "$(TAG)" || { echo "Usage: make rollback TAG=v0.1.0"; exit 1; }
	@test -d .git || { echo "A zip copy (make bundle) cannot roll back: ask for the zip of $(TAG)."; exit 1; }
	git checkout -q $(TAG)
	@$(NATIVE) setup
	@echo ">> Rolled back to $(TAG). Your data was not touched."
	@echo ">> Back to the latest version later: make update"

# --- Quality -----------------------------------------------------------------

.PHONY: project-template
project-template:  ## Rebuild templates/Project_Template.zip from layout.py
	python3 scripts/make_project_template.py

.PHONY: test
# The pipeline's own Python, where pytest and ruff are installed.
DEV_PY := $(shell p="$(NATIVE_HOME)/venv/bin/python"; [ -x "$$p" ] && echo "$$p" || echo python3)

test:  ## Run unit tests (no network needed); no Mac notifications, no browser windows
	AUDIO_TO_INSIGHT_NO_BROWSER=1 AUDIO_TO_INSIGHT_NOTIFY=0 $(DEV_PY) -m pytest tests/ -v

.PHONY: lint
lint:  ## Lint and format
	$(DEV_PY) -m ruff check --fix src/ tests/ scripts/
	$(DEV_PY) -m ruff format src/ tests/ scripts/

.PHONY: check-secrets
check-secrets:  ## Prove no secret or participant file is staged
	@bash scripts/check_staged.sh

# --- The lab ------------------------------------------------------------------

.PHONY: lab
lab:  ## The speech-engine try-outs and scoring (thesis tools): their commands
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' lab/lab.mk \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

include lab/lab.mk

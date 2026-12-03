# =============================================================================
#  The lab: the speech-engine try-outs and scoring (owner's thesis tools), not
#  the pipeline. Included by the Makefile; `make lab` lists these targets.
#  Results stay in ~/audio-to-insight/system/experiments/ (participant data).
# =============================================================================

.PHONY: score
score:  ## Score transcripts against a corrected one: REF= HYP= [HYP2= HYP3= HYP4=] LANGUAGE=ka|ar [FROM= TO=]
	@test -n "$(REF)" -a -n "$(HYP)" || { echo 'Usage: make score REF="corrected.docx" HYP="machine.docx or .txt" [HYP2=...] [HYP3=...] [HYP4=...] LANGUAGE=ka [FROM=0] [TO=13:57]'; exit 1; }
	@$(NATIVE) score --ref "$(REF)" --hyp "$(HYP)" $(if $(HYP2),--hyp "$(HYP2)") $(if $(HYP3),--hyp "$(HYP3)") $(if $(HYP4),--hyp "$(HYP4)") $(if $(LANGUAGE),--lang $(LANGUAGE)) $(if $(FROM),--from $(FROM)) $(if $(TO),--to $(TO)) $(if $(LAYOUT),--show-layout)

.PHONY: asr-trial
asr-trial:  ## Try a speech engine on a local copy or a folder: ENGINE=whisperx|whispermlx|fastconformer|omnilingual|cohere AUDIO= LANGUAGE= [FROM= TO=]
	@test -n "$(ENGINE)" -a -n "$(AUDIO)" -a -n "$(LANGUAGE)" || { echo 'Usage: make asr-trial ENGINE=fastconformer AUDIO="local copy.m4a" LANGUAGE=ka [FROM=0] [TO=13:57]'; exit 1; }
	@bash lab/asr_trial.sh "$(ENGINE)" "$(AUDIO)" "$(LANGUAGE)" "$(FROM)" "$(TO)"

.PHONY: lid
lid:  ## Detect the language of a local copy or folder: AUDIO= ; VoxLingua107 and Whisper, no transcript
	@test -n "$(AUDIO)" || { echo 'Usage: make lid AUDIO="local copy or folder"'; exit 1; }
	@bash lab/asr_trial.sh lid "$(AUDIO)" auto "$(FROM)" "$(TO)"

.PHONY: asr-summary
asr-summary:  ## Speed of every try-out run: time taken and real-time factor per file and engine
	@py="$(NATIVE_HOME)/venv/bin/python"; [ -x "$$py" ] || py=python3; \
	"$$py" -I lab/asr_trial/summary.py "$(NATIVE_HOME)/experiments/results"

.PHONY: asr-results
asr-results:  ## Open the try-out's results folder (transcripts and timings) in Finder
	@dir="$(NATIVE_HOME)/experiments/results"; \
	[ -d "$$dir" ] || { echo "No try-out results yet: $$dir"; exit 1; }; \
	echo "$$dir"; open "$$dir"

.PHONY: asr-trial-lock
asr-trial-lock:  # Re-lock the try-out environments (Apple Silicon, Python 3.12)
	@for e in fastconformer cohere; do \
		MACOSX_DEPLOYMENT_TARGET=15.0 uv pip compile -q --python-platform aarch64-apple-darwin \
		  --python-version 3.12 --custom-compile-command "make asr-trial-lock" \
		  lab/asr_trial/$$e.in -o lab/asr_trial/$$e.lock.txt || exit 1; \
	done; \
	cd lab/asr_trial && MACOSX_DEPLOYMENT_TARGET=15.0 uv pip compile -q \
	  --python-platform aarch64-apple-darwin --python-version 3.11 \
	  --override combined.override.txt --custom-compile-command "make asr-trial-lock" \
	  combined.in -o combined.lock.txt

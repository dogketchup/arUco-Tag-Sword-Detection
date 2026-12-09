# Shinai tracker: one-command launch with tmux.
#
#   make up                 live camera: tracker + MuJoCo viewer + status pane in tmux session "shinai"
#   make up ROS=1           ... plus the ROS 2 bridge (Docker) -> /shinai/* topics, my_sword / their_sword
#                           (ROS is off by default: no bridge, and no pose stream to its UDP port 5006)
#   make up REPLAY=recordings/<take>/video.avi      same pipeline on a recorded take instead of the camera
#   make fpv                first-person mode: head/chest-mounted MONO camera(s), one tracker per fencer -> one viewer
#                           (default FPV1 = the stereo camera, worn; FPV1=mono:0 CALIB1=... a webcam, FPV2=... a second
#                           fencer; FPV1=video:clip.mov replays; see `make help`)
#   make calibrate-fpv      self-calibrate an FPV camera from the sword's base cube (CAM=0 OUT=calibration/fpv1.json)
#   make demo               MuJoCo viewer with two synthetic swords (no camera)
#   make record-all         same as `make up`, but records every feed: raw.avi + combined.avi (annotated camera +
#                           MuJoCo from the camera's own viewpoint + orbit view, with axes) + stream.jsonl
#   make calibrate          automatic stereo calibration: move the rig around, pairs are captured on their own
#   make webserver          web UI server only (tracker + http://localhost:8080, no tmux / viewer); OPEN=0 no browser
#   make tunnel             Cloudflare Zero Trust tunnel for the web UI (token in .env); make tunnel-down stops it
#   make down               stop everything (tmux session + ROS bridge container)
#   make attach             re-attach to the running session
#   make help               all targets and variables, plus the filter flags and which ones to use
#
# Filters default to RIGID=1 ROI=1 LINES=1 (blur off); turn one off with e.g. `make up ROI=0`.
#
# Inside the session: Ctrl-b + arrow keys = move between panes, Ctrl-b d = detach (keeps running),
# `make down` (from any shell) = stop. Keep the calibration rig in view for ~2 s when the tracker starts.

SHELL      := /bin/bash
comma      := ,
PY         ?= .venv/bin/python
SESSION    ?= shinai
SOURCE     ?= sbs:auto
SIZE       ?= 3200x1200
WEB        ?= 8080
MY_SWORD   ?= sword_1
ROS        ?= 0
# pose stream: the MuJoCo viewer (5005), plus the ROS 2 bridge's port (5006) only when ROS=1
UDP        ?= 127.0.0.1:5005$(if $(filter 1,$(ROS)),$(comma)127.0.0.1:5006,)$(if $(filter 1,$(SVM)),$(comma)127.0.0.1:5007,)
# SVM training capture (make capture-svm): the guard prompter listens on 5007
SVM        ?= 0
SVM_REPS   ?= 3
SVM_HOLD   ?= 3
SVM_GUARDS ?=
SVM_CUTS   ?=
DATASET_VIDEO ?= h264
RAW_FPS    ?= 120
RAW_MODE   ?= auto
RAW_MODE_ARGS = $(if $(filter full,$(RAW_MODE)),--size 3200x1200 --fps 60,$(if $(filter fast,$(RAW_MODE)),--size auto,--size probe) --fps $(RAW_FPS))
DURATION   ?=
DATASET_SPLIT_MB ?=
DATASET    ?=
DATASET_DEST ?= data/datasets
FIGHT_DATASET ?= data/datasets/shinai_takes_20261129
FIGHT_TAKES ?= 132904,133104,133136,133155,133231,133809
# the 11-29 takes were shot with the unit stereo.json now describes (the dataset ships the other unit's calibration)
FIGHT_CALIB ?= calibration/stereo.json
SEND_VIA     ?= git
REPO       ?=
FORCE      ?= 0
SVM_CSV    ?=
RECORD_DIR ?=
WORLD      ?=
REPLAY     ?=
RELOCATE   ?= 1
SHOW       ?= 1
OPEN       ?= 1
# simulated demo (shinai/sim.py) while the camera is off or missing: on for `make webserver`, opt-in elsewhere
# (never on for SVM capture / recording: their data must be real). SOURCE=sim = simulation only.
SIM_DEMO   ?= 0
WEB_SIM    ?= 1
OPENCL     ?= 0
ATTACH     ?= 1
TRACK_ARGS ?=
ARGS       ?=
RECORD     ?= 0
UNDISTORT  ?= 0
KALMAN     ?= 1
CONTOURS   ?= 1
# filter defaults = the best benchmarked combination (benchmarks/BENCHMARK_837d00db00.md); see `make help`
LINES      ?= 1
RIGID      ?= 1
BLUR       ?= 0
ROI        ?= 1
TEXTURE    ?= 0
EXPOSURE_MS ?=
NOISE      ?= adaptive
CAL_PAIRS  ?= 25
# FPV mode (make fpv): one mono camera per fencer, worn on the head/chest, each tracking its own sword
# the camera worn by fencer 1: by default the 3D USB stereo camera itself (found by USB id, its stereo calibration)
FPV1       ?= sbs:auto
FPV2       ?=
CALIB1     ?= calibration/stereo.json
CALIB2     ?= calibration/fpv2.json
SWORD1     ?= sword_1
SWORD2     ?= sword_2
FPV_SIZE   ?= 3200x1200
FPV_GAP    ?= 2.5
FPV_HEIGHT ?= 1.5
FPV_LINES  ?= 1
WEB2       ?= 8090
CAM        ?= 0
OUT        ?= calibration/fpv1.json
CAL_SECS   ?= 25
SWORD      ?= sword_1
VIDEO      ?=
CAL        ?= calibration/stereo.json
WRITE      ?= 0
BENCH_FRAMES ?= 900
BENCH_JOBS ?= $(shell nproc)
BENCH_CONFIGS ?= all
BENCH_VIDEOS ?= all

# filter flags shared by every tracker launch (BLUR needs RIGID=1)
FLAG_ARGS := $(if $(filter 1,$(OPENCL)),--opencl,) $(if $(filter 1,$(TEXTURE)),--texture,) $(if $(filter 1,$(ROI)),--roi,) $(if $(filter 1,$(BLUR)),--blur,) $(if $(EXPOSURE_MS),--exposure-ms $(EXPOSURE_MS),) \
             $(if $(filter fixed,$(NOISE)),--fixed-noise,)

ifneq ($(REPLAY),)
  SRC_ARG := --source "video:$(REPLAY),sbs"
else
  SRC_ARG := --source $(SOURCE) --size $(SIZE)
endif
TRACK_CMD := $(PY) -m shinai track $(SRC_ARG) --udp $(UDP) --web $(WEB) --print \
             $(if $(filter 1,$(RELOCATE)),--relocate,) $(if $(filter 1,$(SHOW)),--show,) \
             $(if $(RECORD_DIR),--record $(RECORD_DIR),$(if $(filter 1,$(RECORD)),--record,)) $(if $(WORLD),--world $(WORLD),) \
             $(if $(filter 1,$(UNDISTORT)),--undistort,) $(if $(filter 1,$(SIM_DEMO)),--sim-fallback,) \
             $(if $(filter 0,$(KALMAN)),--no-kalman,) $(if $(filter 0,$(CONTOURS)),--no-contours,) \
             $(if $(filter 1,$(LINES)),--shaft-lines,) $(if $(filter 1,$(RIGID)),--rigid,) $(FLAG_ARGS) $(TRACK_ARGS)
VIEW_CMD  := $(PY) viz/mujoco_viewer.py --port 5005
SVM_CMD   := $(PY) capture/svm_guards.py --port 5007 --reps $(SVM_REPS) --hold $(SVM_HOLD) \
             $(if $(SVM_GUARDS),--guards $(SVM_GUARDS),) $(if $(SVM_CUTS),--cuts $(SVM_CUTS),) \
             $(if $(RECORD_DIR),--session-dir $(RECORD_DIR),)
BRIDGE_CMD := docker compose --profile ros2 run --rm --name shinai-ros2-bridge ros2-bridge \
              python3 -m shinai.ros2_bridge --port 5006 --my-sword $(MY_SWORD)
# FPV: the camera moves with the fencer, so each tracker works in its own upright camera frame (--world camera)
# and --place puts that frame where the fencer's head is: fencer 1 at the origin facing +y, fencer 2 FPV_GAP m
# away facing back (yaw 180). Shaft lines are on by default (they raised coverage on the iPhone FPV clips).
FPV_COMMON = --udp $(UDP) --world camera --print --size $(FPV_SIZE) \
             $(if $(filter 1,$(SHOW)),--show,) \
             $(if $(filter 0,$(KALMAN)),--no-kalman,) $(if $(filter 0,$(CONTOURS)),--no-contours,) \
             $(if $(filter 1,$(FPV_LINES)),--shaft-lines,) $(if $(filter 1,$(RIGID)),--rigid,) $(FLAG_ARGS) $(TRACK_ARGS)
FPV1_CMD := $(PY) -m shinai track --source $(FPV1) --calib $(CALIB1) --web $(WEB) --place 0,0,$(FPV_HEIGHT),0 \
            $(if $(FPV2),--only $(SWORD1),) $(FPV_COMMON) \
            $(if $(RECORD_DIR),--record $(RECORD_DIR),$(if $(filter 1,$(RECORD)),--record,))
FPV2_CMD := $(PY) -m shinai track --source $(FPV2) --calib $(CALIB2) --web $(WEB2) \
            --place 0,$(FPV_GAP),$(FPV_HEIGHT),180 --only $(SWORD2) $(FPV_COMMON) \
            $(if $(RECORD_DIR),--record $(RECORD_DIR)_fpv2,$(if $(filter 1,$(RECORD)),--record,))

.PHONY: play-synth play-exchanges play-vendor play-analyse play-jitter play-hits fights-guards policy-duel policy-devices policy-train policy-bench policy-replay policy-serve policy-bundle check-calib selfcal bench-opponent fights fights-synth fights-pose fights-pose-overlay fights-stick fights-parry fights-hands fights-wearer-blade tools-venv gallery gdrive-push send-data tunnel tunnel-down tunnel-logs webserver dataset-takes setup-dataset record-fast capture-svm capture-svm-fpv train-svm svm-snapshots dataset svm-intro bench measure-sword fpv calibrate-fpv find4export record-all calibrate-manual help up down attach status demo tracker viewer bridge rviz web test setup cpp docker record calibrate

help:            ## show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'
	@echo ""
	@echo "  variables: SOURCE=$(SOURCE) SIZE=$(SIZE) WEB=$(WEB) UDP=$(UDP) ROS=$(ROS) MY_SWORD=$(MY_SWORD)"
	@echo "             REPLAY=<video.avi> RELOCATE=$(RELOCATE) SHOW=$(SHOW) ATTACH=$(ATTACH) RECORD=$(RECORD) UNDISTORT=$(UNDISTORT) TRACK_ARGS='...'"
	@echo "             pose-source toggles: KALMAN=$(KALMAN) CONTOURS=$(CONTOURS) LINES=$(LINES) RIGID=$(RIGID) ROI=$(ROI) TEXTURE=$(TEXTURE) BLUR=$(BLUR) EXPOSURE_MS=$(EXPOSURE_MS) NOISE=$(NOISE)"
	@echo ""
	@echo "  filter flags (for up, record-all, tracker, fpv; set on the command line, e.g. make up ROI=0 LINES=0):"
	@echo "    flag            default what it does                                             recommendation"
	@echo "    KALMAN=1        on      fuse over time: coverage 61 -> 73%, jitter ~halved      keep on"
	@echo "    CONTOURS=1      on      pose from box outlines when tags don't decode            keep on (off costs coverage)"
	@echo "    RIGID=1         on      one rigid-body filter per sword: exact length,           keep on (best p90 tip error);"
	@echo "                            arc-shaped gaps, ghost prediction while lost             needed for BLUR"
	@echo "    NOISE=adaptive  on      confidences from distance / reprojection / tag count     keep (NOISE=fixed only for A/B)"
	@echo "    ROI=1           on      re-detect in an upscaled window aimed by the prediction  keep on: +1-5 pts on far swords,"
	@echo "                                                                                     ~free on near ones"
	@echo "    LINES=1         on      shaft-edge lines constrain the blade direction           on for far / side-on blades (+2-3 pts);"
	@echo "                                                                                     LINES=0 for less jitter"
	@echo "    TEXTURE=0       off     undecoded cubes found by black/white texture (gaps only) on for far / gappy swords: +6.5 pts"
	@echo "                                                                                     coverage, but jumps 0.53 -> 0.72 /100"
	@echo "    BLUR=0          off     blade velocity from motion-blur width (needs RIGID=1)    leave off: currently worse"
	@echo "    EXPOSURE_MS=    learnt  exposure for BLUR (learnt from tracked frames if empty)  only with BLUR=1"
	@echo "    recommended:  make up   (= RIGID=1 ROI=1 LINES=1, blur off)    near-only / lowest jitter: make up LINES=0"
	@echo "    fpv uses FPV_LINES (default 1) instead of LINES.   numbers: benchmarks/BENCHMARK_837d00db00.md, make bench"
	@echo ""
	@echo "  fpv:       FPV1=$(FPV1) CALIB1=$(CALIB1) SWORD1=$(SWORD1)   FPV2=$(FPV2) CALIB2=$(CALIB2) SWORD2=$(SWORD2)"
	@echo "             FPV_SIZE=$(FPV_SIZE) FPV_GAP=$(FPV_GAP) m FPV_HEIGHT=$(FPV_HEIGHT) m FPV_LINES=$(FPV_LINES) WEB2=$(WEB2)"
	@echo "             calibrate-fpv: CAM=$(CAM) OUT=$(OUT) SWORD1=$(SWORD1) CAL_SECS=$(CAL_SECS)"

up:              ## start the full pipeline in tmux (ROS=1 adds the ROS 2 bridge, REPLAY=... uses a recording)
	@command -v tmux >/dev/null || { echo "tmux not installed: sudo apt install tmux"; exit 1; }
	@test -x $(PY) || { echo "$(PY) missing: run 'make setup' first"; exit 1; }
	@if tmux has-session -t $(SESSION) 2>/dev/null; then echo "session '$(SESSION)' already running: 'make attach' or 'make down'"; exit 1; fi
	@# every pane gets its command at creation (no typing into a starting shell) and is addressed by its
	@# unique pane id (pane numbers shift when panes are split); `exec bash` keeps a pane open after its
	@# program exits, so errors stay readable and the command can be re-run with the up arrow
	@set -e; \
	VIEW=$$(tmux new-session -d -P -F '#{pane_id}' -s $(SESSION) -n pipeline -x 220 -y 55 \
	        bash -c '$(VIEW_CMD); echo "[viewer exited]"; exec bash'); \
	TRACK=$$(tmux split-window -h -P -F '#{pane_id}' -t $$VIEW \
	        bash -c 'sleep 2; $(TRACK_CMD); echo "[tracker exited]"; exec bash'); \
	if [ "$(ROS)" = "1" ]; then \
	  BRIDGE=$$(tmux split-window -v -P -F '#{pane_id}' -t $$VIEW \
	        bash -c '$(BRIDGE_CMD); echo "[bridge exited]"; exec bash'); \
	  tmux select-pane -t $$BRIDGE -T 'ROS 2 bridge: UDP 5006 -> /shinai/*  (my_sword=$(MY_SWORD))'; \
	else \
	  BRIDGE=$$(tmux split-window -v -P -F '#{pane_id}' -t $$VIEW \
	        bash -c 'echo "ROS 2 bridge off (make up ROS=1)."; echo "web UI: http://localhost:$(WEB)   math: http://localhost:$(WEB)/tutorial"; exec bash'); \
	  tmux select-pane -t $$BRIDGE -T 'shell'; \
	fi; \
	STATUS=$$(tmux split-window -v -P -F '#{pane_id}' -t $$TRACK \
	        bash -c 'watch -t -n 2 "echo web: http://localhost:$(WEB)   detach: Ctrl-b d   stop: make down; echo; echo world frame:; head -3 calibration/world.json 2>/dev/null || echo \"  not locked yet (show the rig)\"; echo; echo latest SVM CSVs:; ls -t data/svm 2>/dev/null | head -3; echo; echo judge episodes:; tail -n 4 data/imitation/index.csv 2>/dev/null"; exec bash'); \
	if [ "$(SVM)" = "1" ]; then \
	  SVMP=$$(tmux split-window -v -P -F '#{pane_id}' -t $$TRACK \
	        bash -c 'sleep 3; $(SVM_CMD); echo "[svm capture exited]"; exec bash'); \
	  tmux select-pane -t $$SVMP -T 'SVM TRAINING CAPTURE: guard prompter (UDP 5007) -> data/svm/guards_*.csv'; \
	fi; \
	tmux select-pane -t $$VIEW -T 'MuJoCo viewer (UDP 5005)'; \
	tmux select-pane -t $$TRACK -T 'tracker: $(if $(REPLAY),replay $(notdir $(REPLAY)),$(SOURCE)) -> UDP $(UDP), web :$(WEB)'; \
	tmux select-pane -t $$STATUS -T 'status'; \
	tmux set-option -t $(SESSION) mouse on >/dev/null; \
	tmux set-option -t $(SESSION) pane-border-status top >/dev/null; \
	tmux set-option -t $(SESSION) pane-border-format ' #{pane_title} ' >/dev/null; \
	tmux select-pane -t $$TRACK; \
	echo "started tmux session '$(SESSION)': viewer $$VIEW, tracker $$TRACK, $$( [ "$(ROS)" = 1 ] && echo "ROS bridge" || echo shell) $$BRIDGE, status $$STATUS"; \
	echo "Keep the calibration rig in view ~2 s so the world frame locks."
	@if [ "$(ATTACH)" = "1" ]; then \
	  if [ -n "$$TMUX" ]; then tmux switch-client -t $(SESSION); else tmux attach -t $(SESSION); fi; \
	fi

fpv:             ## FPV mode: head/chest camera per fencer -> MuJoCo (default FPV1 = the stereo camera, worn; FPV1=mono:0 CALIB1=...)
	@command -v tmux >/dev/null || { echo "tmux not installed: sudo apt install tmux"; exit 1; }
	@test -x $(PY) || { echo "$(PY) missing: run 'make setup' first"; exit 1; }
	@if tmux has-session -t $(SESSION) 2>/dev/null; then echo "session '$(SESSION)' already running: 'make attach' or 'make down'"; exit 1; fi
	@for c in $(CALIB1) $(if $(FPV2),$(CALIB2),); do test -f $$c || { echo "missing camera calibration $$c"; \
	  echo "  make calibrate-fpv CAM=<N> OUT=$$c   (film the sword's base cube ~25 s), or e.g. CALIB1=calibration/iphone15pro_landscape.json"; exit 1; }; done
	@set -e; \
	VIEW=$$(tmux new-session -d -P -F '#{pane_id}' -s $(SESSION) -n fpv -x 220 -y 55 \
	        bash -c '$(VIEW_CMD); echo "[viewer exited]"; exec bash'); \
	T1=$$(tmux split-window -h -P -F '#{pane_id}' -t $$VIEW \
	        bash -c 'sleep 2; $(FPV1_CMD); echo "[tracker exited]"; exec bash'); \
	tmux select-pane -t $$VIEW -T 'MuJoCo viewer (UDP 5005)'; \
	tmux select-pane -t $$T1 -T 'FPV 1: $(FPV1) -> $(if $(FPV2),$(SWORD1),all swords), web :$(WEB)'; \
	if [ -n "$(FPV2)" ]; then \
	  T2=$$(tmux split-window -v -P -F '#{pane_id}' -t $$T1 \
	        bash -c 'sleep 3; $(FPV2_CMD); echo "[tracker exited]"; exec bash'); \
	  tmux select-pane -t $$T2 -T 'FPV 2: $(FPV2) -> $(SWORD2), web :$(WEB2)'; \
	fi; \
	if [ "$(SVM)" = "1" ]; then \
	  SVMP=$$(tmux split-window -v -P -F '#{pane_id}' -t $$VIEW \
	        bash -c 'sleep 3; $(SVM_CMD); echo "[svm capture exited]"; exec bash'); \
	  tmux select-pane -t $$SVMP -T 'SVM TRAINING CAPTURE (fpv): guard prompter (UDP 5007) -> data/svm/guards_*.csv'; \
	fi; \
	tmux set-option -t $(SESSION) mouse on >/dev/null; \
	tmux set-option -t $(SESSION) pane-border-status top >/dev/null; \
	tmux set-option -t $(SESSION) pane-border-format ' #{pane_title} ' >/dev/null; \
	tmux select-pane -t $$T1; \
	echo "started FPV session '$(SESSION)': $(FPV1)$(if $(FPV2), + $(FPV2),) -> MuJoCo (stop: make down)"
	@if [ "$(ATTACH)" = "1" ]; then \
	  if [ -n "$$TMUX" ]; then tmux switch-client -t $(SESSION); else tmux attach -t $(SESSION); fi; \
	fi

calibrate-fpv:   ## self-calibrate an FPV camera from the sword's base cube (CAM=0 OUT=calibration/fpv1.json)
	@mkdir -p recordings
	@V=recordings/fpvcal_video$(CAM)_$$(date +%Y%m%d_%H%M%S).mkv; \
	echo "Recording $(CAL_SECS) s from /dev/video$(CAM) at $(FPV_SIZE): hold the $(SWORD1) BASE cube 20-60 cm away,"; \
	echo "turn it so 2-3 faces show, and move it into every corner of the picture."; \
	ffmpeg -v error -f v4l2 -input_format mjpeg -video_size $(FPV_SIZE) -i /dev/video$(CAM) -t $(CAL_SECS) -c copy -y $$V && \
	$(PY) calibration/calibrate_from_sword.py $$V --sword $(SWORD1) --out $(OUT)

bench:           ## benchmark every recording x filter config -> benchmarks/BENCHMARK_<commit>.md (BENCH_FRAMES/JOBS/CONFIGS/VIDEOS)
	$(PY) analysis/bench.py --frames $(BENCH_FRAMES) --jobs $(BENCH_JOBS) --configs $(BENCH_CONFIGS) --videos $(BENCH_VIDEOS)

measure-sword:   ## base->tip cube distance + twist from video with BOTH cubes in view (SWORD=sword_1 VIDEO=... CAL=...; WRITE=1 saves)
	$(PY) calibration/measure_sword.py $(VIDEO) --sword $(SWORD) --calib $(CAL) $(if $(filter 1,$(WRITE)),--write,)

svm-intro:
	@echo ""
	@echo "  ================  SVM TRAINING CAPTURE: German Messer guards  ================"
	@echo "   $(VIEW_NAME)"
	@echo "   GUARDS, $(SVM_REPS) reps each: MOVE INTO the guard, then hold it still for $(SVM_HOLD) s:"
	@echo "        LANGORT                (long point) - FIRST: it sets the reference that makes fpv and opponent data match"
	@echo "        VOM TAG right / left   (roof, thumb grip)"
	@echo "        ALBER                  (fool)"
	@echo "        PFLUG   right / left   (plow)"
	@echo "        OCHS    right / left   (ox)"
	@echo "      left / right = the side of YOUR body the hilt is on."
	@echo "      opponent view: face the camera, as close as the guard allows.   fpv: wear the camera, sword in view."
	@echo "      If the sword drops out, keep holding: missing frames pause the timer, only real movement resets it."
	@echo "   The big see-through prompt window names each guard (and says it out loud); labels are automatic."
	@echo "   Keys there: SPACE skip  R redo  B back  F fullscreen  +/- opacity  Q save.   Stop everything: make down"
	@echo "   Then: make down, make svm-snapshots (pictures of each hold), make train-svm"
	@echo "  ============================================================================="
	@echo ""

capture-svm:     ## SVM TRAINING capture, camera FACING you (opponent view): Messer guards, prompted big, auto-labelled, recorded
	@$(MAKE) --no-print-directory svm-intro VIEW_NAME="opponent view: the stereo camera faces you"
	$(MAKE) up SIM_DEMO=0 SVM=1 WORLD=camera RELOCATE=0 RECORD_DIR=recordings/svm_guards_$$(date +%Y%m%d_%H%M%S)

capture-svm-fpv: ## SVM TRAINING capture, first-person camera ON you (FPV1=..., fpv view): same prompts and labels
	@$(MAKE) --no-print-directory svm-intro VIEW_NAME="fpv view: the camera is worn by you (FPV1=$(FPV1))"
	$(MAKE) fpv SVM=1 RECORD_DIR=recordings/svm_guards_fpv_$$(date +%Y%m%d_%H%M%S)

dataset:         ## zip all SVM captures + recordings for sharing (export/dataset/; DATASET_VIDEO=h264|raw|none DATASET_SPLIT_MB=95)
	$(PY) analysis/package_dataset.py --video $(DATASET_VIDEO) $(if $(DATASET_SPLIT_MB),--split-mb $(DATASET_SPLIT_MB),)

dataset-takes:   ## zip raw record / record-fast takes for annotating later (TAKES="recordings/raw125_*" DATASET_SPLIT_MB=95)
	@test -n "$(TAKES)" || { echo 'usage: make dataset-takes TAKES="recordings/raw125_*" [DATASET_SPLIT_MB=95]'; exit 1; }
	$(PY) analysis/package_dataset.py --takes $(TAKES) $(if $(DATASET_SPLIT_MB),--split-mb $(DATASET_SPLIT_MB),)

send-data:       ## send every dataset in export/dataset/ to GitHub with your SSH key (refs/datasets/<name>; SEND_BUILD=1 rebuilds first, SEND_VIA=release uses a token)
ifeq ($(SEND_BUILD),1)
	$(PY) analysis/package_dataset.py --video $(DATASET_VIDEO) --split-mb 95
	$(PY) analysis/package_dataset.py --takes $(or $(TAKES),$(wildcard recordings/raw*)) --split-mb 95
endif
	$(PY) analysis/publish_dataset.py --via $(SEND_VIA) $(if $(SEND_TAG),--tag $(SEND_TAG),) $(if $(filter 1,$(SEND_PUBLISH)),--publish,)

setup-dataset:   ## download + verify the NEWEST release dataset into data/datasets/<name>/ (or DATASET=git for everything sent by send-data, DATASET=<zip/URL>, REPO=owner/repo, FORCE=1)
	$(PY) analysis/setup_dataset.py $(if $(DATASET),"$(DATASET)",) --dest $(DATASET_DEST) \
	    $(if $(REPO),--repo $(REPO),) $(if $(filter 1,$(FORCE)),--force,)

fights:          ## sparring takes -> keyframes, interpolated trajectories, interaction dataset, hit/win labels, MuJoCo videos (FIGHT_DATASET=data/datasets/shinai_takes_20261129 FIGHT_TAKES=133136,... NO_RENDER=1)
	$(PY) analysis/fight_track.py $(FIGHT_DATASET) $(if $(FIGHT_TAKES),--takes $(FIGHT_TAKES),) $(if $(FIGHT_CALIB),--calib $(FIGHT_CALIB),)
	$(PY) analysis/fight_keyframes.py data/fights/$(notdir $(FIGHT_DATASET)) $(if $(FIGHT_TAKES),--takes $(FIGHT_TAKES),) \
	    $(if $(filter 1,$(NO_RENDER)),--no-render,) $(if $(FIGHT_CALIB),--calib $(FIGHT_CALIB),)

fights-synth:    ## + a SYNTHETIC opponent sword from the wearer's parries (covered guards only, two-tempo rules), validated where it was seen (after make fights; NO_RENDER=1, NO_GATE=1)
	$(PY) analysis/fight_synth.py data/fights/$(notdir $(FIGHT_DATASET)) $(if $(FIGHT_TAKES),--takes $(FIGHT_TAKES),) \
	    $(if $(filter 1,$(NO_RENDER)),--no-render,) $(if $(filter 1,$(NO_GATE)),--no-gate,) $(if $(FIGHT_CALIB),--calib $(FIGHT_CALIB),)

fights-pose:     ## the opponent's body pose (YOLOv8-pose, both eyes, offline) for the fight takes -> opponent_pose.csv (first run: DOWNLOAD=1 fetches the 13 MB model)
	$(PY) analysis/fight_pose.py $(FIGHT_DATASET) $(if $(FIGHT_TAKES),--takes $(FIGHT_TAKES),) $(if $(filter 1,$(DOWNLOAD)),--download,) $(if $(FIGHT_CALIB),--calib $(FIGHT_CALIB),)

fights-pose-overlay: ## the opponent's skeleton drawn on the footage -> pose_overlay.mp4 + review_pose.jpg per take (after fights-pose; no model)
	$(PY) analysis/fight_pose.py $(FIGHT_DATASET) --overlay $(if $(FIGHT_TAKES),--takes $(FIGHT_TAKES),) $(if $(filter 1,$(FORCE)),--force,)

fights-hands:    ## the WEARER's own hands (MediaPipe hand landmarker, both eyes, tools venv) -> wearer_hands.csv; + the grip model and the hold-out vs the Kalman ghost -> wearer_hands_assess.json (then make fights / fights-synth fuse them)
	$(TOOLS_PY) analysis/fight_hands_detect.py $(FIGHT_DATASET) $(if $(FIGHT_TAKES),--takes $(FIGHT_TAKES),) $(if $(filter 1,$(FORCE)),--force,)
	$(PY) analysis/fight_wearer_hands.py data/fights/$(notdir $(FIGHT_DATASET)) --dataset $(FIGHT_DATASET) $(if $(FIGHT_CALIB),--calib $(FIGHT_CALIB),)

fights-wearer-blade: ## the WEARER's blade where its tags were lost: ghost-prompted MobileSAM (tools venv) + stereo depth along the blade -> wearer_blade_3d.csv, wearer_blade_assess.json (then make fights / fights-synth fuse it)
	$(PY) analysis/fight_wearer_blade.py data/fights/$(notdir $(FIGHT_DATASET)) --dataset $(FIGHT_DATASET) --prompts $(if $(FIGHT_CALIB),--calib $(FIGHT_CALIB),)
	$(TOOLS_PY) analysis/fight_wearer_blade_detect.py $(FIGHT_DATASET) $(if $(FIGHT_TAKES),--takes $(FIGHT_TAKES),) --force
	$(PY) analysis/fight_wearer_blade.py data/fights/$(notdir $(FIGHT_DATASET)) --dataset $(FIGHT_DATASET) $(if $(FIGHT_CALIB),--calib $(FIGHT_CALIB),)
play-vendor:     ## cache OpenCV.js 4.10.0 on the server for the play sandbox (/play-sandbox loads it from here, else from the CDN)
	mkdir -p data/vendor && curl -fsSL -o data/vendor/opencv-4.10.0.js https://docs.opencv.org/4.10.0/opencv.js && ls -lh data/vendor/opencv-4.10.0.js

play-analyse:    ## offline analysis of uploaded /play-sandbox sessions with a camera feed: re-detect, align, fit the webcam's intrinsics, check the browser's poses -> data/game/sessions/<id>/analysis/ (SESSION=<id>, default: every new one)
	$(PY) analysis/play_session.py $(if $(SESSION),$(SESSION),--all)

play-hits:       ## every labelled hit of the sandbox sessions + recorded exchanges (kind strike / thrust, name, rating weak / sufficient / strong, peak speed) -> data/game/hits.csv
	$(PY) analysis/play_hits.py

play-jitter:     ## what makes a /play-sandbox session jitter: per-frame noise of the raw pose vs tag size, tag-set changes, lighting (from the feed) -> <session>/analysis/jitter.json (SESSION=<id>)
	$(PY) analysis/play_jitter.py $(SESSION)

play-synth:      ## synthetic exchanges (scripted techniques through the real engine, headless Chromium; tools venv) -> data/game/exchanges_synth/ + synth_report.json, then their training rows -> data/game/synth/ (N=300 SEED=0; needs the web UI on :8080)
	PLAYWRIGHT_BROWSERS_PATH=$(TOOLS)/ms-playwright $(TOOLS_PY) analysis/synth_exchanges.py --n $(or $(N),300) --seed $(or $(SEED),0)
	mkdir -p data/game/synth && $(PY) analysis/play_exchanges.py --exchanges data/game/exchanges_synth --out data/game/synth

play-exchanges:  ## recorded exchanges (/play-record-data) -> data/game/exchanges_dataset.csv (imitation rows, both perspectives, fight_dataset columns + labels) + exchanges_rl.jsonl (events, rewards)
	$(PY) analysis/play_exchanges.py

fights-guards:   ## discrete guards: guard SVM + speed gate per step -> holds, transitions, next-guard policy (leave-one-take-out vs stay / prior), primitives, review_guard_*.jpg (GATE=3.0 m/s)
	$(PY) analysis/fight_guards.py data/fights/$(notdir $(FIGHT_DATASET)) $(if $(GATE),--gate $(GATE),)

POLICY        ?= data/models/policy
POLICY_PY     ?= $(TOOLS_PY)
POLICY_DEVICE ?= ask
policy-train:    ## imitation policy (behaviour cloning of the wearer's sword) on fight_dataset_synth.csv, leave-one-take-out + final -> $(POLICY)/ (POLICY_DEVICE=ask|auto|cuda:0|xpu:0|cpu; ask lists the GPUs and prompts)
	$(POLICY_PY) -m policy.train --cv --device $(POLICY_DEVICE) --out $(POLICY)
policy-bench:    ## time one policy step on the chosen backend (BACKEND=torch|onnx|openvino, POLICY_DEVICE=...)
	$(POLICY_PY) -m policy.serve --bundle $(POLICY) --backend $(or $(BACKEND),torch) --device $(POLICY_DEVICE) --bench 2000
policy-replay:   ## dry run without a camera: a recorded take's opponent replays, the policy answers, both go to the viewer on $(UDP)
	$(POLICY_PY) -m policy.serve --bundle $(POLICY) --device $(POLICY_DEVICE) --send $(UDP) --replay $(or $(TRAJ),data/fights/shinai_takes_20261129/raw125_20261129_133809/trajectory_synth.csv)
policy-serve:    ## live: the policy fences the tracked human (tracker --udp ...,127.0.0.1:5008), sends its sword to $(UDP)
	$(POLICY_PY) -m policy.serve --bundle $(POLICY) --backend $(or $(BACKEND),torch) --device $(POLICY_DEVICE) --listen 5008 --send $(UDP)
policy-devices:  ## list the GPUs / devices the policy can use (torch CUDA + XPU, ONNX Runtime, OpenVINO)
	$(POLICY_PY) -m policy.devices
policy-duel:     ## two imitation policies fence each other in MuJoCo -> data/fights/<dataset>/policy_duel/ (video, CSV, JSON; REPLAN=0 shows the unstable ensembling; needs torch + mujoco: POLICY_PY)
	MUJOCO_GL=egl $(POLICY_PY) -m policy.duel --seconds $(or $(SECONDS),30) --runs $(or $(RUNS),5) $(if $(REPLAN),--replan $(REPLAN),)
policy-bundle:   ## pack $(POLICY) for the GPU box -> data/models/policy_bundle.tgz (untar into data/models/ there)
	tar -C $(dir $(POLICY)) -czf data/models/policy_bundle.tgz $(notdir $(POLICY))
	@ls -lh data/models/policy_bundle.tgz

fights-parry:    ## PARRIES: where the opponent's stick crosses the wearer's blade, both blades' depth there by stereo -> opponent_crossings.csv, review_parry.jpg (after fights-stick + fights-synth)
	$(PY) analysis/fight_parry.py data/fights/$(notdir $(FIGHT_DATASET)) --dataset $(FIGHT_DATASET) $(if $(FIGHT_TAKES),--takes $(FIGHT_TAKES),) $(if $(FIGHT_CALIB),--calib $(FIGHT_CALIB),)

TOOLS      ?= /mnt/shared/shinai-data/tools
TOOLS_PY   ?= $(TOOLS)/venv/bin/python
tools-venv:      ## the torch / Ultralytics venv for the offline detectors (YOLO-World, MobileSAM), on the big volume ($(TOOLS)), + bake the stick prompts
	UV_CACHE_DIR=$(TOOLS)/uv-cache UV_PYTHON_INSTALL_DIR=$(TOOLS)/python UV_LINK_MODE=copy uv venv --python 3.12 $(TOOLS)/venv
	UV_CACHE_DIR=$(TOOLS)/uv-cache UV_LINK_MODE=copy uv pip install --python $(TOOLS_PY) --index-url https://download.pytorch.org/whl/cpu torch torchvision
	UV_CACHE_DIR=$(TOOLS)/uv-cache UV_LINK_MODE=copy uv pip install --python $(TOOLS_PY) ultralytics "git+https://github.com/ultralytics/CLIP.git"
	UV_CACHE_DIR=$(TOOLS)/uv-cache UV_LINK_MODE=copy uv pip install --python $(TOOLS_PY) mediapipe
	test -f data/models/hand_landmarker.task || curl -sSL -o data/models/hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
	cd $(abspath data/models) && $(TOOLS_PY) $(abspath analysis/fight_stick_detect.py) --setup

fights-stick:    ## the opponent's SHINAI: YOLO-World box near the hands + MobileSAM mask + line (left eye, 10 Hz, offline, tools venv) -> opponent_stick.csv, review_stick.jpg (after fights-pose; then fights-synth fuses it)
	$(TOOLS_PY) analysis/fight_stick_detect.py $(FIGHT_DATASET) $(if $(FIGHT_TAKES),--takes $(FIGHT_TAKES),) $(if $(filter 1,$(FORCE)),--force,)

bench-opponent:  ## benchmark: OpenCV ArUco vs YOLO pose for locating the opponent (coverage, agreement, stereo, speed) -> docs/BENCH_OPENCV_VS_YOLO.md (BASELINE=<fights dir tracked with another calibration>)
	$(PY) analysis/bench_opencv_yolo.py data/fights/$(notdir $(FIGHT_DATASET)) $(if $(BASELINE),--baseline $(BASELINE),)

gallery:         ## build the web UI's /gallery (previews + posters + progress) from the fight renders, demo videos and captures
	$(PY) analysis/gallery_build.py

gdrive-push:     ## upload the fight videos + review sheets to the Google Drive folder (scripts/gdrive_sync.sh; first: scripts/gdrive_sync.sh install / setup; WITH_DATA=1 adds CSV/JSON)
	scripts/gdrive_sync.sh push $(notdir $(FIGHT_DATASET))

svm-snapshots:   ## pictures of the captured poses: one still per hold + contact sheet (latest capture, or CSV=...)
	$(PY) analysis/svm_snapshots.py $(CSV)

train-svm:       ## train the guard SVM on every data/svm/guards_*.csv, or SVM_CSV="..." (e.g. a dataset's labels_retracked.csv)
	$(PY) analysis/train_guard_svm.py $(SVM_CSV)

record-all:      ## make up + record every feed to recordings/session_<time>/ (stop with make down to finalise the files)
	$(MAKE) up SIM_DEMO=0 RECORD=1

down:            ## stop the session and the ROS bridge container
	-@for p in $$(tmux list-panes -s -t $(SESSION) -F '#{pane_id}' 2>/dev/null); do tmux send-keys -t $$p C-c 2>/dev/null; done
	-@# give the tracker time to finish writing a recording (it prints [tracker exited] when done)
	-@for i in $$(seq 1 60); do \
	  tmux has-session -t $(SESSION) 2>/dev/null || break; \
	  for p in $$(tmux list-panes -s -t $(SESSION) -F '#{pane_id}'); do tmux capture-pane -p -t $$p -S -200; done | grep -q 'tracker exited' && break; \
	  sleep 0.5; done
	-@for p in $$(tmux list-panes -s -t $(SESSION) -F '#{pane_id}' 2>/dev/null); do tmux capture-pane -p -t $$p -S -200; done | grep -m1 'recorded .* frames' || true
	-@tmux kill-session -t $(SESSION) 2>/dev/null && echo "stopped tmux session '$(SESSION)'" || echo "no session '$(SESSION)'"
	-@docker rm -f shinai-ros2-bridge >/dev/null 2>&1 && echo "stopped ROS 2 bridge" || true

attach:          ## attach to the running session
	@if [ -n "$$TMUX" ]; then tmux switch-client -t $(SESSION); else tmux attach -t $(SESSION); fi

status:          ## show what each pane is printing
	@for p in $$(tmux list-panes -t $(SESSION):pipeline -F '#{pane_id}' 2>/dev/null); do \
	  echo "== $$(tmux display -p -t $$p '#{pane_title}')"; tmux capture-pane -p -t $$p | grep -v '^$$' | tail -4; done

demo:            ## MuJoCo viewer with synthetic sparring swords (no camera)
	$(PY) viz/mujoco_viewer.py --demo

tracker:         ## tracker only, in this terminal
	$(TRACK_CMD)

viewer:          ## MuJoCo viewer only
	$(VIEW_CMD)

bridge:          ## ROS 2 bridge only (Docker); the tracker must send to 5006 too: make up ROS=1, or make tracker ROS=1
	$(BRIDGE_CMD)

rviz:            ## RViz with the shinai config (needs ROS 2 Jazzy on the host)
	source /opt/ros/jazzy/setup.bash && rviz2 -d ros2/shinai.rviz

# compose through podman (rootless: needs its API socket) or docker; the tunnel token never reaches the terminal
COMPOSE_SH = if command -v podman >/dev/null 2>&1; then \
	  systemctl --user start podman.socket 2>/dev/null || true; \
	  export DOCKER_HOST=unix://$${XDG_RUNTIME_DIR:-/run/user/$$(id -u)}/podman/podman.sock PODMAN_COMPOSE_WARNING_LOGS=false; \
	  C="podman compose"; else C="docker compose"; fi
MASK_TOKEN = sed -E 's/eyJ[A-Za-z0-9_=-]{20,}/<token>/g'

tunnel:          ## Cloudflare Zero Trust tunnel up (cloudflared only, token from .env), waits for its connections
	@test -f .env || { echo "no .env: cp .env.example .env and set CLOUDFLARE_TUNNEL_TOKEN=<token>"; exit 1; }
	@grep -qE '^CLOUDFLARE_TUNNEL_TOKEN=[^[:space:]]+' .env || { echo ".env needs a line CLOUDFLARE_TUNNEL_TOKEN=<token> (Zero Trust -> Networks -> Tunnels -> your tunnel)"; exit 1; }
	@$(COMPOSE_SH); \
	$$C --profile tunnel up -d --no-deps cloudflared 2>&1 | $(MASK_TOKEN) | grep -vE '^\s*$$|Executing external' ; \
	for i in $$(seq 30); do \
	  n=$$($$C --profile tunnel logs cloudflared 2>/dev/null | grep -c 'Registered tunnel connection'); \
	  [ "$$n" -ge 4 ] && break; sleep 1; done; \
	if [ "$${n:-0}" -ge 1 ]; then echo "tunnel up: $$n connection(s) registered with Cloudflare"; \
	else echo "tunnel did not connect - last log lines:"; $$C --profile tunnel logs --tail 15 cloudflared 2>&1 | $(MASK_TOKEN); exit 1; fi; \
	curl -s -o /dev/null --max-time 2 http://localhost:$(WEB)/ || \
	  echo "note: nothing serves http://localhost:$(WEB) yet - start the web UI (make webserver / make up)"; \
	echo "public URL: the hostname set on this tunnel in Zero Trust (keep a Cloudflare Access policy on it). Stop: make tunnel-down"

tunnel-down:     ## stop + remove the Cloudflare tunnel container (leaves the tracker alone)
	@$(COMPOSE_SH); $$C --profile tunnel rm -sf cloudflared 2>&1 | $(MASK_TOKEN) | grep -vE '^\s*$$|Executing external'

tunnel-logs:     ## follow the Cloudflare tunnel's log (Ctrl-C stops following, not the tunnel)
	@$(COMPOSE_SH); $$C --profile tunnel logs -f --tail 30 cloudflared 2>&1 | $(MASK_TOKEN)

webserver:       ## start the web UI server alone: tracker + web UI on :8080 (no tmux/viewer/window; simulated demo while the camera is off/missing: WEB_SIM=0 disables; SOURCE=sim; WEB=, OPEN=0, OPENCL=1, REPLAY=...)
	@test -x $(PY) || { echo "$(PY) missing: run 'make setup' first"; exit 1; }
	@if curl -s -o /dev/null http://localhost:$(WEB)/api/status; then echo "port $(WEB) already serves the web UI (make down, or WEB=8081)"; exit 1; fi
	@echo "web UI: http://localhost:$(WEB)   tutorial: http://localhost:$(WEB)/tutorial   stop: Ctrl-C"
	@if [ "$(OPEN)" = "1" ]; then ( for i in $$(seq 60); do 	  curl -s -o /dev/null http://localhost:$(WEB)/api/status && { xdg-open http://localhost:$(WEB) >/dev/null 2>&1 || true; break; }; 	  sleep 0.5; done ) & fi; 	$(MAKE) --no-print-directory tracker SHOW=0 SIM_DEMO=$(WEB_SIM)

web:             ## open the web UI in the browser
	xdg-open http://localhost:$(WEB) >/dev/null 2>&1 || echo "open http://localhost:$(WEB)"

record-fast:     ## RAW take for annotating later (no detection/annotation); RAW_MODE=auto picks 120 fps or full res from the tags it sees (fast|full force; NAME=... DURATION=s)
	$(PY) capture/record.py --raw $(RAW_MODE_ARGS) $(if $(NAME),--name $(NAME),) \
	    $(if $(DURATION),--duration $(DURATION),)

record:          ## record a stereo take (NAME=sword1_tipcube)
	$(PY) capture/record.py $(if $(NAME),--name $(NAME),)

calibrate:       ## AUTOMATIC stereo calibration: move the rig around; pairs are captured on their own, then solved
	$(PY) calibration/auto_calibrate.py --device $(patsubst sbs:%,%,$(SOURCE)) --size $(SIZE) --pairs $(CAL_PAIRS)

check-calib:     ## which stereo calibration fits a recording? (VIDEO=recordings/<take>/raw.avi CALIBS="calibration/stereo*.json")
	@test -n "$(VIDEO)" || { echo 'usage: make check-calib VIDEO=recordings/<take>/raw.avi [CALIBS="a.json b.json"]'; exit 1; }
	$(PY) calibration/selfcal_stereo.py --check $(or $(CALIBS),calibration/stereo.json calibration/stereo_v2.json calibration/stereo_unitB_20261127.json) --val $(VIDEO)

selfcal:         ## refine calibration/stereo.json from recordings (tags in both eyes): SELFCAL_TRAIN="recordings/a/raw.avi ..." [SELFCAL_VAL=...]
	@test -n "$(SELFCAL_TRAIN)" || { echo 'usage: make selfcal SELFCAL_TRAIN="recordings/<take>/raw.avi ..." [SELFCAL_VAL="..."]'; exit 1; }
	$(PY) calibration/selfcal_stereo.py --init calibration/stereo.json --train $(SELFCAL_TRAIN) $(if $(SELFCAL_VAL),--val $(SELFCAL_VAL),)

calibrate-manual: ## manual: SPACE keeps a pair, then the robust stereo calibration
	$(PY) calibration/capture_sbs_pairs.py --device $(patsubst sbs:%,%,$(SOURCE)) --size $(SIZE) --out calibration/stereo_frames
	$(PY) calibration/stereo_refine.py --left 'calibration/stereo_frames/left_*.png' --right 'calibration/stereo_frames/right_*.png' \
	    --out calibration/stereo.json --yaml calibration/stereo.yaml

find4export:     ## score demo videos by pose stability, export the best as small MP4s to export/preview_<date>/ (ARGS=--dry-run)
	$(PY) analysis/find4export.py $(ARGS)

test:            ## run the test suite
	$(PY) -m pytest tests -q

setup:           ## create .venv and install requirements
	uv venv .venv && uv pip install --python $(PY) -r requirements.txt

cpp:             ## build the C++ tracker
	$(PY) -m shinai export-model
	cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release && cmake --build cpp/build -j

docker:          ## build the Docker images (tracker, C++, ROS 2 bridge)
	docker compose --profile cpp --profile ros2 build

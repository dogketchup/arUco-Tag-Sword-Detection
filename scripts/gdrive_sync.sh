#!/usr/bin/env bash
# Upload the exported fight videos (and review sheets) to the project's Google Drive folder with rclone.
#
#   scripts/gdrive_sync.sh install            # rclone -> ~/.local/bin (official binary, no sudo) if missing
#   scripts/gdrive_sync.sh setup              # one-time: create the rclone remote (opens a browser to sign in)
#   scripts/gdrive_sync.sh push   [dataset]   # COPY new / changed exports up (never deletes anything)
#   scripts/gdrive_sync.sh sync   [dataset]   # make Drive's exports/<dataset>/ match exactly (DELETES extras there)
#   scripts/gdrive_sync.sh check  [dataset]   # dry run: what push would upload
#   scripts/gdrive_sync.sh ls                 # list what is in Drive's exports/
#
# Source: data/fights/<dataset>/ (default shinai_takes_20261129): every take's mujoco*.mp4 and review_*.jpg
# (WITH_DATA=1 also the CSV / JSON outputs). Destination: <Drive folder>/exports/<dataset>/<take>/...
#
# Settings (environment):
#   GDRIVE_REMOTE   rclone remote name                 (default shinai_gdrive)
#   GDRIVE_FOLDER   Drive folder id (the shared link)  (default 1pDtu5Kbmbdr7KM6uYzYCv52mY8XQRPFr)
#   GDRIVE_SUBDIR   folder inside it                   (default exports)
#   WITH_DATA=1     include trajectory / keyframe CSVs and JSON summaries
#   EXTRA="..."     extra rclone flags, e.g. EXTRA="--bwlimit 2M"
#
# The remote is scoped to that one folder (root_folder_id), so nothing outside it is touched. Your Google
# account must be able to edit the folder. Videos show the people sparring: the folder's sharing settings decide
# who can see them.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REMOTE="${GDRIVE_REMOTE:-shinai_gdrive}"
FOLDER="${GDRIVE_FOLDER:-1pDtu5Kbmbdr7KM6uYzYCv52mY8XQRPFr}"
SUBDIR="${GDRIVE_SUBDIR:-exports}"
DATASET="${2:-shinai_takes_20261129}"
SRC="$ROOT/data/fights/$DATASET"
DST="$REMOTE:$SUBDIR/$DATASET"
export PATH="$HOME/.local/bin:$PATH"

die() { echo "error: $*" >&2; exit 1; }

need_rclone() {
  command -v rclone >/dev/null || die "rclone not found: run  scripts/gdrive_sync.sh install"
}

need_remote() {
  need_rclone
  rclone listremotes | grep -qx "$REMOTE:" || die "no rclone remote '$REMOTE': run  scripts/gdrive_sync.sh setup"
}

filters() {
  local f=(--include "*/mujoco*.mp4" --include "*/review_*.jpg")
  if [[ "${WITH_DATA:-0}" == 1 ]]; then
    f+=(--include "*.csv" --include "*.json")
  fi
  f+=(--exclude "*")
  printf '%s\n' "${f[@]}"
}

run_rclone() {   # run_rclone <copy|sync> [--dry-run]
  local mode="$1"; shift
  [[ -d "$SRC" ]] || die "$SRC does not exist (make fights / make fights-synth first)"
  mapfile -t F < <(filters)
  echo "rclone $mode  $SRC  ->  $DST  (Drive folder $FOLDER)"
  # shellcheck disable=SC2086
  rclone "$mode" "$SRC" "$DST" "${F[@]}" --progress --transfers 4 --drive-chunk-size 32M "$@" ${EXTRA:-}
}

case "${1:-help}" in
  install)
    if command -v rclone >/dev/null; then rclone version | head -1; exit 0; fi
    tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
    arch="$(uname -m)"; case "$arch" in x86_64) arch=amd64;; aarch64|arm64) arch=arm64;; esac
    ver="$(curl -fsSL https://downloads.rclone.org/version.txt | awk '{print $2}')"     # e.g. v1.76.0
    [[ "$ver" == v* ]] || die "could not read the current rclone version"
    zipname="rclone-$ver-linux-$arch.zip"
    echo "downloading rclone $ver ($zipname)"
    curl -fsSL -o "$tmp/rclone.zip" "https://downloads.rclone.org/$ver/$zipname"
    curl -fsSL -o "$tmp/SHA256SUMS" "https://downloads.rclone.org/$ver/SHA256SUMS"
    want="$(grep -E " \*?$zipname\$" "$tmp/SHA256SUMS" | cut -d' ' -f1)"
    got="$(sha256sum "$tmp/rclone.zip" | cut -d' ' -f1)"
    [[ -n "$want" && "$want" == "$got" ]] || die "rclone checksum mismatch or missing ($got vs '$want')"
    echo "sha256 ok"
    python3 -c "import sys,zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$tmp/rclone.zip" "$tmp"
    mkdir -p "$HOME/.local/bin"
    install -m 755 "$tmp"/rclone-*/rclone "$HOME/.local/bin/rclone"
    rclone version | head -1
    echo "installed to ~/.local/bin/rclone"
    ;;
  setup)
    need_rclone
    if rclone listremotes | grep -qx "$REMOTE:"; then
      echo "remote '$REMOTE' exists; reconnecting (sign in again)"
      rclone config reconnect "$REMOTE:"
    else
      echo "creating remote '$REMOTE' (Google Drive, scoped to folder $FOLDER): a browser opens to sign in"
      rclone config create "$REMOTE" drive scope=drive root_folder_id="$FOLDER"
    fi
    rclone lsd "$REMOTE:" | head
    ;;
  push)  need_remote; run_rclone copy ;;
  check) need_remote; run_rclone copy --dry-run ;;
  sync)
    need_remote
    echo "sync DELETES files in $DST that are not in $SRC (only that folder)."
    read -r -p "continue? [y/N] " ok; [[ "$ok" == y || "$ok" == Y ]] || exit 1
    run_rclone sync
    ;;
  ls) need_remote; rclone lsl "$REMOTE:$SUBDIR" ;;
  *) sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
esac

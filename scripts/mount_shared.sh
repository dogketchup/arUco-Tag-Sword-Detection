#!/usr/bin/env bash
# Mount the SSD's 204 GB NTFS partition "shared" (/dev/sda4) at /mnt/shared on every boot, and keep the
# project's big data there (the 15 GB root partition is nearly full).
#
#   sudo scripts/mount_shared.sh fstab        # once: back up /etc/fstab, add the entry, verify, mount
#   scripts/mount_shared.sh move-data [dir..] # move data/{datasets,fights,gallery,models,svm} to the volume + symlink
#   scripts/mount_shared.sh status
#
# fstab line (by UUID, ntfs-3g, owned by the user, nofail = a missing / dirty volume never blocks boot):
#   UUID=554FEF8F4CAADA87 /mnt/shared ntfs-3g uid=1000,gid=1000,umask=022,windows_names,nofail,x-systemd.device-timeout=10s 0 0
# (the kernel ntfs3 driver refused this volume with "mount(): No such file or directory"; SHARED_FSTYPE=ntfs3 to try
# it again). Re-running `fstab` replaces an older entry for the same UUID (backup next to /etc/fstab).
# If the volume is hibernated / unclean (Windows Fast Startup): sudo ntfsfix -d /dev/sda4, then sudo mount /mnt/shared
set -euo pipefail

UUID="${SHARED_UUID:-554FEF8F4CAADA87}"
MNT="${SHARED_MNT:-/mnt/shared}"
OWNER_UID="${SUDO_UID:-$(id -u)}"
OWNER_GID="${SUDO_GID:-$(id -g)}"
FSTYPE="${SHARED_FSTYPE:-ntfs-3g}"     # ntfs-3g (FUSE): kernel ntfs3 refused this volume ("mount(): No such file")
LINE="UUID=$UUID $MNT $FSTYPE uid=$OWNER_UID,gid=$OWNER_GID,umask=022,windows_names,nofail,x-systemd.device-timeout=10s 0 0"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${SHARED_DATA:-$MNT/shinai-data}"
DIRS=(datasets fights gallery models svm)

die() { echo "error: $*" >&2; exit 1; }

if [[ $# -eq 0 && $EUID -eq 0 ]]; then
  echo "as root, say what to do:  sudo $0 fstab      (no argument = status only)" >&2
fi
case "${1:-status}" in
  fstab)
    [[ $EUID -eq 0 ]] || die "run with sudo:  sudo $0 fstab"
    blkid -U "$UUID" >/dev/null || die "no partition with UUID $UUID (lsblk -f)"
    mkdir -p "$MNT"
    if grep -qxF "$LINE" /etc/fstab; then
      echo "/etc/fstab already has: $LINE"
    elif grep -q "^UUID=$UUID " /etc/fstab; then
      cp -a /etc/fstab "/etc/fstab.bak.$(date +%Y%m%d_%H%M%S)"
      sed -i "s|^UUID=$UUID .*|$LINE|" /etc/fstab
      echo "replaced the entry: $LINE"
    else
      cp -a /etc/fstab "/etc/fstab.bak.$(date +%Y%m%d_%H%M%S)"
      printf '# shared NTFS data volume (scripts/mount_shared.sh)\n%s\n' "$LINE" >> /etc/fstab
      echo "added: $LINE"
    fi
    findmnt --verify --tab-file /etc/fstab || die "findmnt --verify complains: fix /etc/fstab (backup next to it)"
    systemctl daemon-reload || true
    if ! mountpoint -q "$MNT" && ! mount "$MNT"; then
      echo "mount failed. If ntfs-3g says the volume is hibernated / unclean (Windows Fast Startup):" >&2
      echo "  sudo ntfsfix -d /dev/disk/by-uuid/$UUID   (clears the dirty flag; or shut Windows down fully)" >&2
      echo "then: sudo mount $MNT" >&2
      exit 1
    fi
    findmnt "$MNT"
    df -h "$MNT"
    ;;
  move-data)
    mountpoint -q "$MNT" || die "$MNT is not mounted (sudo $0 fstab)"
    mkdir -p "$DEST"
    shift
    (( $# )) && DIRS=("$@")                                   # move-data [dir ...]: only these
    for d in "${DIRS[@]}"; do
      src="$ROOT/data/$d"
      if [[ -L "$src" ]]; then echo "data/$d -> $(readlink "$src") (already moved)"; continue; fi
      [[ -e "$src" ]] || { mkdir -p "$DEST/$d"; ln -s "$DEST/$d" "$src"; echo "data/$d -> $DEST/$d (new)"; continue; }
      [[ -e "$DEST/$d" ]] && die "$DEST/$d exists already: merge it by hand"
      echo "moving data/$d ($(du -sh "$src" | cut -f1)) -> $DEST/$d"
      # NTFS keeps no unix modes / owners: copy without them, then remove the original
      rsync -rt --info=progress2 "$src/" "$DEST/$d/"
      rm -rf "$src"
      ln -s "$DEST/$d" "$src"
    done
    df -h / "$MNT"
    ;;
  status)
    lsblk -f "$(blkid -U "$UUID" 2>/dev/null || echo /dev/sda4)" || true
    grep -n "$UUID" /etc/fstab || echo "not in /etc/fstab (sudo $0 fstab)"
    findmnt "$MNT" || echo "$MNT not mounted"
    for d in "${DIRS[@]}"; do [[ -L "$ROOT/data/$d" ]] && echo "data/$d -> $(readlink "$ROOT/data/$d")"; done
    ;;
  *) sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//' ;;
esac

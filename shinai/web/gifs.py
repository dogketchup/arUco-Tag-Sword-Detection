"""GIF downloads for the tracking gallery (/gallery): any video the gallery manifest lists can be fetched as a GIF from
/gif/<repo-relative video path>. The GIF is made on first request (OpenCV decode + Pillow palette, 480 px wide, 6 fps, 96-colour fast-octree palette,
at most MAX_S seconds from the start, shortened further so the file stays under MAX_BYTES = 4 MB) and cached in data/gallery/gif_cache/, so later downloads are instant.
"""
import hashlib
import os
import re
import threading

import cv2

WIDTH, FPS, COLORS, MAX_S = 480, 6, 96, 60.
MAX_BYTES = 4096 * 1024                      # a GIF over 4 MB is cut shorter (fewer seconds from the start)
_locks, _locks_guard = {}, threading.Lock()


def cache_path(root, rel):
    """Cache file for one video: named after the video plus a hash of its path, size and mtime (a rebuilt video
    gets a new GIF)."""
    src = os.path.join(root, rel)
    st = os.stat(src)
    key = hashlib.sha1(f'{rel}|{st.st_size}|{st.st_mtime_ns}|{WIDTH}|{FPS}|{COLORS}|{MAX_S}|{MAX_BYTES}'.encode()).hexdigest()[:10]
    base = os.path.splitext(os.path.basename(rel))[0]
    return os.path.join(root, 'data', 'gallery', 'gif_cache', f'{base}_{key}.gif')


def gif_name(rel):
    """Download filename (safe for a Content-Disposition header)."""
    return re.sub(r'[^A-Za-z0-9._-]+', '_', os.path.splitext(os.path.basename(rel))[0]) + '.gif'


def make_gif(src, out, width=WIDTH, fps=FPS, max_s=MAX_S, max_bytes=MAX_BYTES):
    """Video -> GIF (first max_s seconds, cut shorter if over max_bytes). Written to a temp file and renamed, so a half-written GIF is never served."""
    from PIL import Image
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise IOError(f'cannot open {src}')
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30.
    step = max(1, round(vfps / fps))
    frames, i = [], 0
    while i < max_s * vfps:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            h = round(f.shape[0] * width / f.shape[1] / 2) * 2
            f = cv2.resize(f, (width, h), interpolation=cv2.INTER_AREA)
            frames.append(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).quantize(colors=COLORS, method=Image.Quantize.FASTOCTREE))
        i += 1
    cap.release()
    if not frames:
        raise IOError(f'no frames in {src}')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + f'.{os.getpid()}.{threading.get_ident()}.tmp'
    n = len(frames)
    while True:
        frames[0].save(tmp, format='GIF', save_all=True, append_images=frames[1:n], duration=round(1000 * step / vfps),
                       loop=0, optimize=False)    # optimize=True is ~10x slower for little gain
        size = os.path.getsize(tmp)
        if size <= max_bytes or n <= 1:
            break
        n = max(1, min(n - 1, int(n * max_bytes * .97 / size)))   # cut to the frames that fit, from the start
    os.replace(tmp, out)
    return out


def get_gif(root, rel):
    """Cached GIF path for a repo-relative video path (made on first call; one build per video at a time)."""
    out = cache_path(root, rel)
    if os.path.isfile(out):
        return out
    with _locks_guard:
        lock = _locks.setdefault(out, threading.Lock())
    with lock:
        if not os.path.isfile(out):
            make_gif(os.path.join(root, rel), out)
    return out

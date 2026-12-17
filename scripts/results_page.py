#!/usr/bin/env python3
"""The results page has ONE durable source: shinai/web/static/play_results.html (served at /play-results, GIFs next to it
in shinai/web/static/play_results_*.gif). The claude.ai artifact copy is generated from it, never edited by hand:

    python scripts/results_page.py artifact OUT.html     # artifact copy: no document skeleton, GIF paths relative
    python scripts/results_page.py gifs                  # the GIFs the page uses (paths for the artifact's `files`)
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'shinai/web/static/play_results.html'
STATIC = ROOT / 'shinai/web/static'
BASE = '<style>*,*::before,*::after{box-sizing:border-box} body{margin:0} code{font-family:var(--mono);font-size:.92em}</style>\n'


def artifact(src=SRC):
    s = src.read_text()
    s = s[s.index('<title>'):]                                   # drop <!doctype> / <html> / <head> / metas
    s = s.replace('<title>', '', 1)
    title, s = s.split('</title>\n', 1)
    s = f'<title>{title}</title>\n<meta name="claude:viewport-fit-sides" content="cover">\n' + s
    s = s.replace(BASE, '').replace('</head>\n<body>\n', '')
    s = re.sub(r'</body>\s*</html>\s*$', '', s)
    s = s.replace('src="/static/play_results_', 'src="play_results_')
    s = s.replace('<a href="/play" style="color:inherit">/play</a> · ', '')
    return s


def gifs(src=SRC):
    return sorted(set(re.findall(r'src="/static/(play_results_[^"]+\.gif)"', src.read_text())))


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == 'artifact':
        Path(sys.argv[2]).write_text(artifact())
        print(f'wrote {sys.argv[2]} from {SRC.relative_to(ROOT)}')
    elif len(sys.argv) == 2 and sys.argv[1] == 'gifs':
        print('\n'.join(str(STATIC / g) for g in gifs()))
    else:
        print(__doc__)
        sys.exit(1)

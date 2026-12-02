"""shinai/web/server.py Gallery: only the media files listed in the manifest are served."""
import json
import os

from shinai.web.server import ROOT, Gallery


def test_only_listed_media_is_served(tmp_path):
    listed = 'README.md'                                       # an existing repo file, listed
    m = tmp_path / 'manifest.json'
    m.write_text(json.dumps({'built': 'x', 'sections': [], 'media': [listed]}))
    g = Gallery(str(m))
    assert g.file(listed) == os.path.join(ROOT, listed)
    assert g.file('./README.md') == os.path.join(ROOT, listed)                   # normalised
    assert g.file('Makefile') is None                                            # exists, not listed
    assert g.file('../README.md') is None and g.file('/etc/passwd') is None
    assert g.file('data/../README.md') == os.path.join(ROOT, listed)             # same file after normpath


def test_missing_manifest_is_empty(tmp_path):
    g = Gallery(str(tmp_path / 'none.json'))
    assert g.load() is None and g.file('README.md') is None

"""sbs:auto / VID:PID device lookup (shinai.camera.resolve_device), with a faked device list."""
import pytest

import shinai.camera as cam


def test_resolve(monkeypatch):
    monkeypatch.setattr(cam, 'usb_video_devices', lambda: [(0, '3277:0034', 'webcam'), (4, '32e4:2b10', '3D USB Camera')])
    assert cam.resolve_device('auto', 'sbs') == 4            # stereo camera wherever it enumerated
    assert cam.resolve_device('32E4:2B10', 'sbs') == 4       # case-insensitive vid:pid
    assert cam.resolve_device('3277:0034', 'mono') == 0
    assert cam.resolve_device('2', 'sbs') == 2               # plain number untouched
    with pytest.raises(ValueError):
        cam.resolve_device('auto', 'mono')                   # auto only means the stereo camera


def test_missing(monkeypatch):
    monkeypatch.setattr(cam, 'usb_video_devices', lambda: [(0, '3277:0034', 'webcam')])
    with pytest.raises(SystemExit, match='32e4:2b10'):
        cam.resolve_device('auto', 'sbs')

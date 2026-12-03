"""Player-controller server side (shinai/web/play.py): tags, tag photos, sessions; /play not linked from /."""
import base64
import gzip
import json
import os

import cv2
import numpy as np
import pytest

from shinai.web import play

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _detect(img, name):
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name)), cv2.aruco.DetectorParameters())
    _, ids, _ = det.detectMarkers(img)
    return [] if ids is None else ids.ravel().tolist()


def test_tag_png_decodes_to_the_requested_tag():
    for name, i in (('DICT_ARUCO_ORIGINAL', 7), ('DICT_4X4_50', 3), ('DICT_APRILTAG_36h11', 12)):
        img = cv2.imdecode(np.frombuffer(play.tag_png(i, name, 400), np.uint8), cv2.IMREAD_GRAYSCALE)
        assert img.shape == (400, 400) and _detect(img, name) == [i]
    with pytest.raises(ValueError):
        play.tag_png(1024, 'DICT_ARUCO_ORIGINAL')
    with pytest.raises(ValueError):
        play.tag_png(0, 'DICT_NOPE')


def test_detect_in_a_photo_with_two_dictionaries():
    canvas = np.full((900, 1200), 200, np.uint8)
    for (name, i, x0) in (('DICT_ARUCO_ORIGINAL', 7, 100), ('DICT_4X4_50', 3, 700)):
        t = cv2.imdecode(np.frombuffer(play.tag_png(i, name, 300), np.uint8), cv2.IMREAD_GRAYSCALE)
        src = np.float32([[0, 0], [300, 0], [300, 300], [0, 300]])
        dst = np.float32([[x0, 250], [x0 + 330, 290], [x0 + 300, 600], [x0 - 20, 560]])   # a tilted photo
        w = cv2.warpPerspective(t, cv2.getPerspectiveTransform(src, dst), (1200, 900), borderValue=0)
        m = cv2.warpPerspective(np.full((300, 300), 255, np.uint8), cv2.getPerspectiveTransform(src, dst), (1200, 900))
        canvas[m > 0] = w[m > 0]
    ok, buf = cv2.imencode('.jpg', canvas)
    r = play.detect_in_image('data:image/jpeg;base64,' + base64.b64encode(buf.tobytes()).decode())
    got = {(t['dict'], t['id']) for t in r['tags']}
    assert ('DICT_ARUCO_ORIGINAL', 7) in got and ('DICT_4X4_50', 3) in got
    assert r['tags'][0]['dict'] == 'DICT_ARUCO_ORIGINAL'          # the project's dictionary first
    with pytest.raises(ValueError):
        play.detect_in_image('data:image/png;base64,' + base64.b64encode(b'not an image').decode())


def _session(sid='20261203120000_abcdef', n=5):
    return {'meta': {'session_id': sid, 'camera': {'mode': 'mono'}, 'tag': {'dict': 'DICT_ARUCO_ORIGINAL', 'id': 7}},
            'frames': [{'t': k / 30, 'seen': k % 2 == 0} for k in range(n)]}


def test_save_session_gzip_token_and_validation(tmp_path, monkeypatch):
    monkeypatch.setattr(play, 'SESSIONS', str(tmp_path))
    monkeypatch.delenv('PLAY_UPLOAD_TOKEN', raising=False)
    row = play.save_session(gzip.compress(json.dumps(_session()).encode()), 'gzip')
    assert row['frames'] == 5 and row['seen_share'] == 0.6 and row['tag'] == 'DICT_ARUCO_ORIGINAL:7'
    saved = json.load(open(tmp_path / '20261203120000_abcdef' / 'session.json'))
    assert saved['meta']['synthetic_opponent'] is False and 'received' in saved['meta']
    assert len(play.list_sessions()) == 1
    for bad in ('../../etc', 'a b', 'x'):
        with pytest.raises(ValueError):
            play.save_session(json.dumps(_session(bad)).encode())
    monkeypatch.setenv('PLAY_UPLOAD_TOKEN', 'sekret')
    with pytest.raises(PermissionError):
        play.save_session(json.dumps(_session('20261203120000_zzzzzz')).encode(), '', 'wrong')
    assert play.save_session(json.dumps(_session('20261203120000_zzzzzz')).encode(), '', 'sekret')['frames'] == 5


def test_calibration_and_not_linked():
    c = play.calibration()
    assert len(c['K1']) == 3 and len(c['T']) == 3 and len(c['size']) == 2
    html = open(os.path.join(ROOT, 'shinai', 'web', 'static', 'index.html')).read()
    js = open(os.path.join(ROOT, 'shinai', 'web', 'static', 'app.js')).read()
    assert '/play' not in html and '/play' not in js          # neither /play nor /play-sandbox


def test_feed_pieces_resume_and_complete(tmp_path, monkeypatch):
    import io
    monkeypatch.setattr(play, 'SESSIONS', str(tmp_path))
    monkeypatch.delenv('PLAY_UPLOAD_TOKEN', raising=False)
    sid, data = '20261203120000_feed01', bytes(range(256)) * 100
    assert play.video_status(sid)['size'] == 0
    assert play.video_piece(sid, 0, io.BytesIO(data[:10000]), 10000) == {'size': 10000}
    r = play.video_piece(sid, 0, io.BytesIO(data[:10]), 10)               # stale offset: the server's size comes back
    assert r == {'size': 10000, 'conflict': True}
    with pytest.raises(ValueError):                                        # a short body rolls back
        play.video_piece(sid, 10000, io.BytesIO(data[10000:10005]), 50)
    assert play.video_status(sid)['size'] == 10000
    play.video_piece(sid, 10000, io.BytesIO(data[10000:]), len(data) - 10000)
    assert play.video_done(sid, {'size': 5, 'mime': 'video/webm'})['conflict']
    done = play.video_done(sid, {'size': len(data), 'mime': 'video/webm;codecs=vp9'})
    assert done['file'] == 'feed.webm' and open(tmp_path / sid / 'feed.webm', 'rb').read() == data
    assert play.video_status(sid)['complete']
    with pytest.raises(FileExistsError):
        play.video_piece(sid, len(data), io.BytesIO(b'x'), 1)
    with pytest.raises(ValueError):
        play.video_piece('../x', 0, io.BytesIO(b'x'), 1)
    monkeypatch.setenv('PLAY_UPLOAD_TOKEN', 't')
    with pytest.raises(PermissionError):
        play.video_piece('20261203120000_feed02', 0, io.BytesIO(b'x'), 1, 'no')


def test_tag_view_calibration_recovers_the_camera():
    import sys
    sys.path.insert(0, os.path.join(ROOT, 'analysis'))
    import play_session as ps
    K = np.array([[900.0, 0, 640], [0, 900.0, 360], [0, 0, 1]])
    rng = np.random.default_rng(0)
    views = []
    for _ in range(60):
        rv = np.array([np.pi, 0, 0]) + rng.normal(0, 0.45, 3)
        t = np.array([rng.uniform(-0.15, 0.15), rng.uniform(-0.1, 0.1), rng.uniform(0.35, 0.8)])
        p, _ = cv2.projectPoints(ps.obj_points(0.05), rv, t, K, np.array([0.05, -0.1, 0, 0, 0]))
        views.append(p.reshape(4, 2) + rng.normal(0, 0.15, (4, 2)))
    fit = ps.calibrate(views, (1280, 720), np.array([[760.0, 0, 640], [0, 760.0, 360], [0, 0, 1]]), 0.05)
    assert abs(fit['fx'] - 900) < 25 and abs(fit['fy'] - 900) < 25 and not fit['weak']


def test_exchange_upload_and_dataset(tmp_path, monkeypatch):
    import sys
    sys.path.insert(0, os.path.join(ROOT, 'analysis'))
    import play_exchanges as pe
    monkeypatch.setattr(play, 'EXCHANGES', str(tmp_path))
    monkeypatch.delenv('PLAY_UPLOAD_TOKEN', raising=False)
    D = 1.8
    key = lambda t, hand, tip: {'t': t, 'hand': hand, 'q': [0, 0, 0, 1], 'tip': tip, 'th': hand, 'tq': [0, 0, 0, 1], 'stuck': 0}
    x = {'format': 'shinai-exchange-v1', 'app_version': 'test',
         'meta': {'exchange_id': '20261203120000_exch01', 'created': '', 'fencers': {'A': {'origin': [0, 0, 0]}, 'B': {'origin': [0, 0, -D]}}},
         'tracks': {'A': [key(0, [0.1, 1.2, -0.3], [0.1, 1.5, -1.3]), key(1, [0.1, 1.2, -0.5], [0.1, 1.5, -1.5])],
                    'B': [key(0, [-0.1, 1.2, -1.5], [-0.1, 1.5, -0.5]), key(1, [-0.1, 1.2, -1.5], [-0.1, 1.5, -0.5])]},
         'tempos': [{'k': 1, 'active': 'A', 't_start': 0, 't_end': 1, 'action': 'attack', 'label': 'attack:thrust', 'cut': {'cut': 'thrust'}}],
         'events': [{'type': 'hit', 't': 1.0, 'by': 'B', 'on': 'A', 'part': 'head', 'final': True}],
         'outcome': {'type': 'hit', 'by': 'B', 'on': 'A'}, 'labels': {}}
    row = play.save_exchange(json.dumps(x).encode())
    assert row['outcome'] == 'hit' and row['winner'] == 'B' and os.path.exists(tmp_path / '20261203120000_exch01.json')
    with pytest.raises(ValueError):
        play.save_exchange(json.dumps({**x, 'format': 'nope'}).encode())
    # each fencer's own frame: head at the origin, the opponent D ahead; A and B mirror each other
    a, b = pe.rows_for(x, 'A'), pe.rows_for(x, 'B')
    assert len(a) == len(b) == 61
    assert a[0]['sword_1_p1_x'] == 0.1 and abs(a[0]['sword_1_p1_y'] - 0.3) < 1e-9 and abs(a[0]['sword_1_p1_z'] + 0.42) < 1e-9
    assert abs(b[0]['sword_1_p1_x'] - 0.1) < 1e-9 and abs(b[0]['sword_1_p1_y'] - 0.3) < 1e-9      # B's hilt in B's frame
    assert 'reward' not in a[-1]                                         # flags only, no reward values
    assert (a[-1]['loss'], a[-1]['win'], b[-1]['win'], a[-1]['ev_hit_taken'], b[-1]['ev_hit_given']) == (1, 0, 1, 1, 1)
    assert pe.rl_record(x, 'B')['events'] == [{'t': 1.0, 'flag': 'hit_given', 'part': 'head'}]

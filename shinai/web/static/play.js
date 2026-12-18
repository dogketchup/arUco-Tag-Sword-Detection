// Play sandbox (player controller): webcam -> ArUco tags (OpenCV.js, in this browser) -> pose -> avatar sword (three.js).
// Records sessions locally (IndexedDB) and uploads them to the server (/api/play/sessions).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const VERSION = 'play-sandbox-0.3';
const CV_URLS = ['/play-sandbox/opencv.js', 'https://docs.opencv.org/4.10.0/opencv.js'];
const DICTS = ['DICT_ARUCO_ORIGINAL', 'DICT_4X4_50', 'DICT_4X4_100', 'DICT_4X4_250', 'DICT_4X4_1000', 'DICT_5X5_50',
  'DICT_5X5_100', 'DICT_5X5_250', 'DICT_5X5_1000', 'DICT_6X6_50', 'DICT_6X6_100', 'DICT_6X6_250', 'DICT_6X6_1000',
  'DICT_7X7_50', 'DICT_7X7_100', 'DICT_7X7_250', 'DICT_7X7_1000', 'DICT_ARUCO_MIP_36h12', 'DICT_APRILTAG_16h5',
  'DICT_APRILTAG_25h9', 'DICT_APRILTAG_36h10', 'DICT_APRILTAG_36h11'];
const $ = (id) => document.getElementById(id);

// ------------------------------------------------------------------------------------------------ state
const S = {
  cv: null, ready: false, stream: null, running: false, busy: false,
  mode: 'mono', eyeW: 0, vh: 0, procW: 960, scale: 1,
  calib: null,                  // stereo calibration from the server
  detector: null, dictName: '', tagIds: new Set([0]), tagIdsText: '0', tagM: 0.05,
  layout: { ref: null, rel: {} },  // plate of several tags: each tag's pose in the reference tag's frame
  visibleIds: [],
  last: null,                   // last measurement {seen, src, p, q, eyes, detMs}
  filt: { p: null, q: null, tPrev: 0, dp: null },
  neutral: null,                // {p, q} in camera frame
  recording: null,              // {meta, frames, t0}
  fps: 0, frameTimes: [], detMs: 0,
  tipTrail: [],
};
window.__play = S;              // for tests / the console

// ------------------------------------------------------------------------------------------------ settings
const SETTINGS = ['modeSel', 'resSel', 'fov', 'procW', 'dictSel', 'tagId', 'tagMm', 'gain', 'rotGain', 'filterSel', 'plateModel', 'smooth', 'ease', 'oppDist', 'neutralMode', 'player', 'feedSel', 'avOpacity', 'armSel', 'meyerSize', 'mobScale', 'mobArm', 'mobRelease', 'mobRotGain'];
function loadSettings() {
  try {
    const s = JSON.parse(localStorage.getItem('play.settings') || '{}');
    for (const k of SETTINGS) if (s[k] !== undefined && $(k)) $(k).value = s[k];
    $('token').value = localStorage.getItem('play.token') || '';
  } catch (e) { /* private mode */ }
}
function saveSettings() {
  try {
    const s = {}; for (const k of SETTINGS) s[k] = $(k).value;
    localStorage.setItem('play.settings', JSON.stringify(s));
    localStorage.setItem('play.token', $('token').value);
  } catch (e) { /* ignore */ }
}
function msg(id, text, cls = '') { const el = $(id); el.textContent = text; el.className = 'msg ' + cls; }

// ------------------------------------------------------------------------------------------------ OpenCV.js
function loadScript(url) {
  return new Promise((res, rej) => {
    const s = document.createElement('script'); s.src = url; s.async = true;
    s.onload = () => res(url); s.onerror = () => { s.remove(); rej(new Error('failed: ' + url)); };
    document.head.appendChild(s);
  });
}
async function loadCV() {
  for (const u of CV_URLS) {
    try {
      await loadScript(u);                     // the local copy 404s unless `make play-vendor` fetched it
      const c = window.cv;
      // The module is a thenable: resolving a promise WITH it makes the promise adopt it again and again (the page
      // freezes), so resolve with a wrapper.
      const box = c.Mat ? { cv: c } : await new Promise((res) => {
        if (typeof c.then === 'function') c.then((m) => res({ cv: m }));
        else c.onRuntimeInitialized = () => res({ cv: c });
      });
      S.cvSource = u;
      return box;                              // never return the module itself from an async function (same trap)
    } catch (e) { console.warn(e); }
  }
  throw new Error('could not load OpenCV.js');
}
function makeDetector() {
  const cv = S.cv;
  if (S.detector) { S.detector.delete(); S.detector = null; }
  S.dictName = $('dictSel').value;
  const dict = cv.getPredefinedDictionary(cv[S.dictName]);
  const params = new cv.aruco_DetectorParameters();
  if (cv.CORNER_REFINE_SUBPIX !== undefined) params.cornerRefinementMethod = cv.CORNER_REFINE_SUBPIX;
  params.perspectiveRemoveIgnoredMarginPerCell = CELL_MARGIN;
  const refine = new cv.aruco_RefineParameters(10, 3, true);
  S.detector = new cv.aruco_ArucoDetector(dict, params, refine);
  if (S.dw) setTimeout(workerConfig, 0);                // the workers build the same detector (S.dictName is set below)
  const txt = String($('tagId').value || '0').trim();
  if (txt !== S.tagIdsText || S.dictName !== S.layoutDict) resetLayout();
  S.tagIdsText = txt; S.tagIds = parseIds(txt); S.layoutDict = S.dictName;
  S.tagM = parseFloat($('tagMm').value || '50') / 1000;
}
function parseIds(txt) {          // '0' | '100-106' | '3, 5, 9' | 'any' -> Set (null = any id)
  txt = String(txt || '').trim().toLowerCase();
  if (!txt || txt === 'any' || txt === '*') return null;
  const set = new Set();
  for (const part of txt.split(/[,\s]+/)) {
    const m = part.match(/^(\d+)(?:-(\d+))?$/);
    if (!m) continue;
    const a = +m[1], b = m[2] !== undefined ? +m[2] : a;
    for (let i = Math.min(a, b); i <= Math.max(a, b) && set.size < 1100; i++) set.add(i);
  }
  return set.size ? set : null;
}
function idsText(ids) {           // [100,101,102,105] -> '100-102,105'
  const a = [...new Set(ids)].sort((x, y) => x - y), out = [];
  for (let i = 0; i < a.length; i++) {
    let j = i; while (j + 1 < a.length && a[j + 1] === a[j] + 1) j++;
    out.push(j > i ? `${a[i]}-${a[j]}` : `${a[i]}`); i = j;
  }
  return out.join(',');
}
// Auto-detect: every dictionary on the current frame; the one with the most tags wins; its tags in view become the
// tracked plate with the layout taken from THIS frame (then refined as the plate moves); this position = neutral.
// read each cell's bit from its middle 40 % (default 13 %): an over-exposed phone screen / a bright print glows into the
// black cells' edges. Session 20261206111856 (phone tag, auto exposure): 24 % -> 89 % of frames detected; panels
// unchanged (analysis in PROMPT_LOG, prompt 197)
const CELL_MARGIN = 0.3;
const dictCache = {};
function detectorFor(name) {
  if (!dictCache[name]) {
    const cv = S.cv, params = new cv.aruco_DetectorParameters();
    if (cv.CORNER_REFINE_SUBPIX !== undefined) params.cornerRefinementMethod = cv.CORNER_REFINE_SUBPIX;
    params.perspectiveRemoveIgnoredMarginPerCell = CELL_MARGIN;
    dictCache[name] = new cv.aruco_ArucoDetector(cv.getPredefinedDictionary(cv[name]), params, new cv.aruco_RefineParameters(10, 3, true));
  }
  return dictCache[name];
}
function autoDetect() {
  if (!S.running) { msg('tagMsg', 'start the camera first', 'err'); return; }
  const cv = S.cv, v = $('video');
  const pw = S.procW, ph = Math.round(S.vh * S.scale);
  work.width = pw; work.height = ph;
  wctx.drawImage(v, 0, 0, S.eyeW, S.vh, 0, 0, pw, ph);
  const src = cv.matFromImageData(wctx.getImageData(0, 0, pw, ph)), gray = new cv.Mat();
  cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);
  let best = null; const allFound = {};
  try {
    for (const name of DICTS) {
      const corners = new cv.MatVector(), ids = new cv.Mat(), rej = new cv.MatVector();
      try {
        detectorFor(name).detectMarkers(gray, corners, ids, rej);
        const found = [];
        for (let i = 0; i < ids.rows; i++) {
          const c = corners.get(i), d = c.data32F;
          found.push({ id: ids.data32S[i], pts: [[d[0], d[1]], [d[2], d[3]], [d[4], d[5]], [d[6], d[7]]] });
          c.delete();
        }
        // families nest (4X4_50 inside 4X4_1000): the first, smallest dictionary with the most tags wins
        if (found.length && (!best || found.length > best.found.length)) best = { name, found };
        if (found.length) allFound[name] = found;
      } finally { [corners, ids, rej].forEach((m) => m.delete()); }
    }
  } finally { src.delete(); gray.delete(); }
  if (!best) { msg('tagMsg', 'auto-detect: no tag of any dictionary in view', 'err'); return; }
  // a phone showing its /play-phone tag wins over a panel: that tag alone, the phone's size, its IMU fused
  const phoneHit = (S.phones || []).find((p) => (allFound[p.dict] || []).some((f) => f.id === p.tag_id));
  if (phoneHit) {
    best = { name: phoneHit.dict, found: allFound[phoneHit.dict].filter((f) => f.id === phoneHit.tag_id) };
    $('tagMm').value = phoneHit.size_mm;
    connectPhone(phoneHit);
  } else disconnectPhone();
  // (prompt 258) the tags in view belong to a measured sword: load its profile (fixed 3-D layout) instead of seeding a
  // plate from this frame (a flat plate at the default size: the shoto's two cubes came out 0.75 m apart)
  const gotIds = [...new Set(best.found.map((f) => f.id))];
  const prof = !phoneHit && S.profiles.find((p) => p.dictionary === best.name && gotIds.filter((i) => p.ids.includes(i)).length >= Math.max(1, Math.ceil(gotIds.length / 2)));
  if (prof) {
    applyProfile(prof.name);
    S.pendingNeutral = true;
    S.autoInfo = { at: new Date().toISOString(), dict: best.name, ids: idsText(prof.ids), seen: idsText(gotIds), profile: prof.name };
    msg('tagMsg', `auto-detect: the ${prof.name} (tags ${idsText(gotIds)} in view): its measured layout is loaded; ${neutralNote()}`, 'ok');
    return;
  }
  // a tag hidden at this moment (a finger, the frame edge) is still part of the plate: fill gaps of up to 2 ids
  const got = [...new Set(best.found.map((f) => f.id))].sort((a, b) => a - b), want = phoneHit ? got : fillGaps(got);
  $('dictSel').value = best.name; $('tagId').value = idsText(want); saveSettings();
  makeDetector();                                    // new ids / dictionary: the layout starts empty
  const { K, D } = intrinsics(0);
  const ms = best.found.map((f) => ({ ...f, side: sideOf(f.pts), ...(ippe(f.pts, K, D) || {}) })).filter((m) => m.R);
  seedLayout(ms, K, D);
  S.pendingNeutral = true;
  S.autoInfo = { at: new Date().toISOString(), dict: best.name, ids: idsText(want), seen: idsText(got), seeded: ms.length };
  if (phoneHit) { msg('tagMsg', `auto-detect: PHONE ${phoneHit.name ? '"' + phoneHit.name + '" ' : ''}tag ${phoneHit.tag_id} (${phoneHit.size_mm} mm), its gyro is fused; ${neutralNote()}`, 'ok'); return; }
  msg('tagMsg', `auto-detect: ${best.name.replace('DICT_', '')} ${S.autoInfo.ids} (${ms.length} in view${want.length > got.length ? ', gaps filled' : ''}${ms.length > 1 ? ', one plate' : ''}); ` +
      'layout from this frame, refined as you move; ' + neutralNote(), 'ok');
}
function fillGaps(ids) {                           // [100,102,103] -> [100,101,102,103]: gaps of up to 2 ids
  const got = [...new Set(ids)].sort((a, b) => a - b), want = [];
  got.forEach((id, i) => { want.push(id); if (i + 1 < got.length && got[i + 1] - id <= 3) for (let j = id + 1; j < got[i + 1]; j++) want.push(j); });
  return want;
}
function seedLayout(ms, K, D) {                     // layout straight from one frame (usable at once, refined later)
  if (!ms.length) return;
  const L = S.layout, r = ms.reduce((x, y) => (x.side > y.side ? x : y));
  L.ref = r.id; L.rel = { [r.id]: { q: new THREE.Quaternion(), t: [0, 0, 0], n: LOCK, locked: true, samples: [] } };
  if (flatPlate() && K) {                            // flat: the other tags placed through the reference tag's homography
    for (const m of ms) {
      if (m.id === r.id) continue;
      const smp = flatSample(m, [r], K, D);
      if (smp) L.rel[m.id] = { q: smp.q, t: smp.t, n: LEARNED, seeded: true, samples: [smp] };
    }
    return;
  }
  const qInv = matToQuat(r.R).invert();
  for (const m of ms) {
    if (m.id === r.id) continue;
    const q = qInv.clone().multiply(matToQuat(m.R)), t = new THREE.Vector3(...sub(m.t, r.t)).applyQuaternion(qInv).toArray();
    L.rel[m.id] = { q, t, n: LEARNED, seeded: true, samples: [{ q: q.clone(), t: t.slice() }] };
  }
}
function resetLayout() { for (const k in lastPlate) delete lastPlate[k]; S.layout = { ref: null, rel: {} }; S.profile = null; S.tagSize = {}; if ($('swordProfile')) $('swordProfile').value = ''; S.neutral = null; S.filt = { p: null, q: null, tPrev: 0, dp: null }; }

// ------------------------------------------------------------------------------------------------ math
const M3 = {
  mulv: (A, v) => [A[0] * v[0] + A[1] * v[1] + A[2] * v[2], A[3] * v[0] + A[4] * v[1] + A[5] * v[2], A[6] * v[0] + A[7] * v[1] + A[8] * v[2]],
  T: (A) => [A[0], A[3], A[6], A[1], A[4], A[7], A[2], A[5], A[8]],
  mul: (A, B) => { const C = new Array(9); for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) C[3 * i + j] = A[3 * i] * B[j] + A[3 * i + 1] * B[3 + j] + A[3 * i + 2] * B[6 + j]; return C; },
};
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const scl = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a) => Math.hypot(a[0], a[1], a[2]);
const unit = (a) => scl(a, 1 / (norm(a) || 1));

function matToQuat(R) {            // row-major 3x3 -> THREE.Quaternion
  const m = new THREE.Matrix4().set(R[0], R[1], R[2], 0, R[3], R[4], R[5], 0, R[6], R[7], R[8], 0, 0, 0, 0, 1);
  return new THREE.Quaternion().setFromRotationMatrix(m);
}
function undistortPt(u, v, K, D) {  // pixel -> normalised (x, y), radial-tangential, iterative
  const fx = K[0], fy = K[4], cx = K[2], cy = K[5];
  let x = (u - cx) / fx, y = (v - cy) / fy;
  if (!D || !D.some((d) => d)) return [x, y];
  const [k1, k2, p1, p2, k3 = 0] = D; const x0 = x, y0 = y;
  for (let i = 0; i < 8; i++) {
    const r2 = x * x + y * y, rad = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2;
    const dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x), dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y;
    x = (x0 - dx) / rad; y = (y0 - dy) / rad;
  }
  return [x, y];
}
function midpoint(o1, d1, o2, d2) { // closest point between two rays
  const w = sub(o1, o2), a = dot(d1, d1), b = dot(d1, d2), c = dot(d2, d2), d = dot(d1, w), e = dot(d2, w);
  const den = a * c - b * b; if (Math.abs(den) < 1e-12) return null;
  const s = (b * e - c * d) / den, t = (a * e - b * d) / den;
  return scl(add(add(o1, scl(d1, s)), add(o2, scl(d2, t))), 0.5);
}

// ------------------------------------------------------------------------------------------------ intrinsics
function intrinsics(eye) {
  // per processing image (procW x procH): K (row-major), D
  const pw = S.procW, ph = Math.round(S.vh * S.scale);
  if (S.mode === 'sbs' && S.calib) {
    const c = S.calib, [cw, ch] = c.size;
    // (prompt 271) a mode with another aspect than the calibration is a CENTRED CROP of the sensor, not a squash:
    // 3D USB Camera 2560x720 (1280x720 per eye) vs the 1600x1200 calibration, session 20261209212553_7qb9ba:
    // multi-tag solves fit at 1.11 px rms as a crop vs 3.74 px squashed (the squash put the pose 13 cm off)
    const s = Math.max(pw / cw, ph / ch), ox = (cw * s - pw) / 2, oy = (ch * s - ph) / 2;
    const K0 = (eye === 0 ? c.K1 : c.K2).flat();
    return { K: [K0[0] * s, 0, K0[2] * s - ox, 0, K0[4] * s, K0[5] * s - oy, 0, 0, 1], D: (eye === 0 ? c.D1 : c.D2).flat() };
  }
  const fov = parseFloat($('fov').value) * Math.PI / 180;
  const f = (pw / 2) / Math.tan(fov / 2);
  return { K: [f, 0, pw / 2, 0, f, ph / 2, 0, 0, 1], D: [0, 0, 0, 0, 0] };
}

// ------------------------------------------------------------------------------------------------ detection
const work = document.createElement('canvas');
const wctx = work.getContext('2d', { willReadFrequently: true });

// ---- SWORD PROFILES (prompt 258): a measured sword (shinai/config/*.json, served by /api/play/profiles: e.g. the
// shoto from calibration/auto_sword.py, sword_1 / sword_2) gives a FIXED 3-D layout of all its tags (each with its
// own size), in a plate frame chosen so that the sword held in the middle guard facing the camera is the game's middle
// guard (neutral orientation 'upright'). Nothing is learned; Auto-detect loads it when the tags in view belong to it.
S.profiles = []; S.profile = null; S.tagSize = {};
const tagSizeOf = (id) => (id !== undefined && id !== null && S.tagSize[id]) || S.tagM;
async function loadProfiles() {
  try { const r = await fetch('/api/play/profiles'); S.profiles = (await r.json()).profiles || []; } catch (e) { S.profiles = []; }
  const sel = $('swordProfile'); if (!sel) return;
  for (const p of S.profiles) {
    const o = document.createElement('option'); o.value = p.name;
    o.textContent = `${p.name}: ${p.dictionary.replace('DICT_', '')} ${idsText(p.ids)}, ${p.tag_mm} mm tags, ${(p.length_m * 100).toFixed(0)} cm`;
    sel.appendChild(o);
  }
  let saved = ''; try { saved = localStorage.getItem('play.profile') || ''; } catch (e) { /* no storage */ }
  if (saved && S.profiles.some((p) => p.name === saved)) { sel.value = saved; if (S.cv && S.running) applyProfile(saved); else S.pendingProfile = saved; }
}
function applyProfile(name) {
  const p = S.profiles.find((x) => x.name === name);
  try { localStorage.setItem('play.profile', p ? name : ''); } catch (e) { /* no storage */ }
  if (!p) { S.profile = null; S.tagSize = {}; if ($('profileNote')) $('profileNote').textContent = ''; return false; }
  $('dictSel').value = p.dictionary; $('tagId').value = idsText(p.ids); $('tagMm').value = p.tag_mm;
  $('plateModel').value = '3d'; $('neutralMode').value = 'upright';
  // the true pose: turns 1:1 (the rotation gain helps a single flat tag that faces away in a wind-up; a measured sword
  // has tags on every face). The slider stays free to raise again
  $('rotGain').value = 1; $('rotGain').dispatchEvent(new Event('input'));
  saveSettings();
  if (!S.cv) { S.pendingProfile = name; return true; }
  makeDetector(); resetLayout();
  S.layout = { ref: p.ref, rel: {} };
  for (const [id, r] of Object.entries(p.rel)) {
    S.layout.rel[id] = { q: new THREE.Quaternion(...r.q), t: r.t.slice(), n: LOCK, locked: true, samples: [], profile: true };
    S.tagSize[id] = r.size_m;
  }
  S.profile = p.name; S.pendingProfile = null;
  $('swordProfile').value = name;
  $('profileNote').textContent = `${p.name}: ${p.ids.length} tags on a fixed 3-D layout (${p.file}); hold it in the middle guard ` +
    'facing the camera and press N for the hand position; rotation gain set to 1x (true turns)' + (p.tag_mm_measured === false ? '. Tag size not measured: set it in the profile' : '');
  return true;
}
function ippe(pts, K, D, size) {      // one square tag -> {R (row-major), t} or null
  const cv = S.cv, h = (size || S.tagM) / 2;
  const obj = cv.matFromArray(4, 3, cv.CV_64F, [-h, h, 0, h, h, 0, h, -h, 0, -h, -h, 0]);
  const imgp = cv.matFromArray(4, 2, cv.CV_64F, pts.flat());
  const Km = cv.matFromArray(3, 3, cv.CV_64F, K), Dm = cv.matFromArray(1, 5, cv.CV_64F, D.slice(0, 5).concat([0, 0, 0, 0, 0]).slice(0, 5));
  const rvec = new cv.Mat(), tvec = new cv.Mat(), Rm = new cv.Mat();
  let out = null;
  try {
    if (cv.solvePnP(obj, imgp, Km, Dm, rvec, tvec, false, cv.SOLVEPNP_IPPE_SQUARE)) {
      cv.Rodrigues(rvec, Rm); out = { R: Array.from(Rm.data64F), t: Array.from(tvec.data64F) };
    }
  } finally { [obj, imgp, Km, Dm, rvec, tvec, Rm].forEach((m) => m.delete()); }
  return out;
}
const sideOf = (pts) => pts.reduce((s, p, k) => s + Math.hypot(p[0] - pts[(k + 1) % 4][0], p[1] - pts[(k + 1) % 4][1]), 0) / 4;
const cornerLocal = (id) => { const h = tagSizeOf(id) / 2; return [[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]]; };

// ---- a plate of several tags: the layout (each tag's pose in the reference tag's frame) is learned from frames that
// show several tags at once, then all visible tags are solved together (more corners: steadier, no single-tag flips).
const LEARNED = 3, LOCK = 25;
function plateFrom(m) {                 // camera<-plate from one tag whose layout is known: Tm = Tp * rel
  const r = S.layout.rel[m.id];
  const qp = matToQuat(m.R).multiply(r.q.clone().invert());
  return { q: qp, t: sub(m.t, new THREE.Vector3(...r.t).applyQuaternion(qp).toArray()) };
}
function robustRel(samples) {           // medoid by angle, then the mean of the samples within 20 deg of it
  const ang = (a, b) => 2 * Math.acos(Math.min(1, Math.abs(a.dot(b))));
  let best = 0, bestSum = Infinity;
  samples.forEach((s, i) => { const sm = samples.reduce((acc, o) => acc + ang(s.q, o.q), 0); if (sm < bestSum) { bestSum = sm; best = i; } });
  const med = samples[best].q;
  const inl = samples.filter((s) => ang(s.q, med) < 0.35);
  const q = new THREE.Quaternion(0, 0, 0, 0);
  for (const s of inl) { const w = s.q.dot(med) < 0 ? -1 : 1; q.x += w * s.q.x; q.y += w * s.q.y; q.z += w * s.q.z; q.w += w * s.q.w; }
  q.normalize();
  const t = [0, 1, 2].map((k) => { const v = inl.map((s) => s.t[k]).sort((x, y) => x - y); return v[Math.floor(v.length / 2)]; });
  return { q, t, inliers: inl.length };
}
// Flat plate (default): every tag lies in the reference tag's plane, so a tag's place is only an in-plane offset and a
// turn about the plate normal. It is measured through the homography image -> plate plane fitted to the corners of
// the tags already known: no single-tag 3D pose (whose tilt is noisy by 10-20 deg on a webcam) goes into the layout.
// Session 20261206105041: the 3D-learned layout had the bottom row tilted 23-26 deg on a flat card; flat layouts cut
// the angle jitter p90 from 9.8 to 4.2-4.7 deg and the jumps when a tag enters / leaves the solve 3x
// (analysis/play_jitter.py).
const flatPlate = () => !$('plateModel') || $('plateModel').value !== '3d';
function homography(src, dst) {          // DLT, >= 4 point pairs [x, y] -> 3x3 row-major (h33 = 1), least squares
  const n = src.length, A = [], b = [];
  for (let i = 0; i < n; i++) {
    const [x, y] = src[i], [u, v] = dst[i];
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.push(u);
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y]); b.push(v);
  }
  const M = Array.from({ length: 8 }, (_, i) => Array.from({ length: 9 }, (_, j) =>
    j < 8 ? A.reduce((s_, row) => s_ + row[i] * row[j], 0) : A.reduce((s_, row, k) => s_ + row[i] * b[k], 0)));
  for (let c = 0; c < 8; c++) {                       // Gauss-Jordan with partial pivoting on the normal equations
    let p = c; for (let r = c + 1; r < 8; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    if (Math.abs(M[p][c]) < 1e-14) return null;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = 0; r < 8; r++) if (r !== c) { const f = M[r][c] / M[c][c]; for (let j = c; j < 9; j++) M[r][j] -= f * M[c][j]; }
  }
  return [...Array.from({ length: 8 }, (_, i) => M[i][8] / M[i][i]), 1];
}
const applyH = (H, [x, y]) => { const w = H[6] * x + H[7] * y + H[8]; return [(H[0] * x + H[1] * y + H[2]) / w, (H[3] * x + H[4] * y + H[5]) / w]; };
function flatSample(m, known, K, D) {     // tag m's in-plane pose from the known tags' homography, or null
  const L = S.layout, src = [], dst = [];
  for (const k of known) {
    const r = L.rel[k.id]; if (!r) continue;
    cornerLocal(k.id).forEach((c, i) => {
      const pp = new THREE.Vector3(...c).applyQuaternion(r.q).add(new THREE.Vector3(...r.t));
      src.push(undistortPt(k.pts[i][0], k.pts[i][1], K, D)); dst.push([pp.x, pp.y]);
    });
  }
  if (src.length < 4) return null;
  const H = homography(src, dst); if (!H) return null;
  const c = m.pts.map(([u, v]) => applyH(H, undistortPt(u, v, K, D)));
  const cx = (c[0][0] + c[1][0] + c[2][0] + c[3][0]) / 4, cy = (c[0][1] + c[1][1] + c[2][1] + c[3][1]) / 4;
  // the tag's +x: its top edge (corner 0 -> 1) and bottom edge (3 -> 2) averaged
  const yaw = Math.atan2(c[1][1] - c[0][1] + c[2][1] - c[3][1], c[1][0] - c[0][0] + c[2][0] - c[3][0]);
  const side = (Math.hypot(c[1][0] - c[0][0], c[1][1] - c[0][1]) + Math.hypot(c[2][0] - c[3][0], c[2][1] - c[3][1])) / 2;
  if (!(Math.abs(side / tagSizeOf(m.id) - 1) < 0.25)) return null;   // a bad fit (or a tag not in this plane): skip
  return { q: new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), yaw), t: [cx, cy, 0] };
}
function learnLayout(ms, K, D) {
  const L = S.layout;
  if (!ms.length) return;
  if (L.ref === null) {                 // the largest tag in the first frame becomes the plate's origin
    const r = ms.reduce((x, y) => (x.side > y.side ? x : y));
    L.ref = r.id; L.rel[r.id] = { q: new THREE.Quaternion(), t: [0, 0, 0], n: LOCK, locked: true, samples: [] };
  }
  const known = ms.filter((m) => L.rel[m.id] && L.rel[m.id].n >= LEARNED);
  if (!known.length) return;
  if (flatPlate() && K) {
    const anchor = known.filter((m) => L.rel[m.id].locked).length ? known.filter((m) => L.rel[m.id].locked) : known;
    for (const m of ms) {
      const e = L.rel[m.id] || (L.rel[m.id] = { samples: [], n: 0 });
      if (e.locked) continue;
      const smp = flatSample(m, anchor.filter((k) => k.id !== m.id), K, D);
      if (!smp) continue;
      e.samples.push(smp);
      if (e.samples.length > 40) e.samples.shift();
      const r = robustRel(e.samples);
      e.q = r.q; e.t = r.t; e.n = Math.max(r.inliers, e.seeded ? LEARNED : 0);
      if (e.n >= LOCK) e.locked = true;
    }
    return;
  }
  const Tp = plateFrom(known.reduce((x, y) => (x.side > y.side ? x : y)));
  const qpInv = Tp.q.clone().invert();
  for (const m of ms) {
    const e = L.rel[m.id] || (L.rel[m.id] = { samples: [], n: 0 });
    if (e.locked) continue;
    e.samples.push({ q: qpInv.clone().multiply(matToQuat(m.R)), t: new THREE.Vector3(...sub(m.t, Tp.t)).applyQuaternion(qpInv).toArray() });
    if (e.samples.length > 40) e.samples.shift();
    const r = robustRel(e.samples);
    e.q = r.q; e.t = r.t; e.n = Math.max(r.inliers, e.seeded ? LEARNED : 0);
    if (e.n >= LOCK) e.locked = true;
  }
}
function reprojRms(objFlat, imgFlat, R, t, K, D) {   // RMS pixel error of a pose (radial-tangential distortion)
  const [k1 = 0, k2 = 0, p1 = 0, p2 = 0, k3 = 0] = D || [];
  let se = 0; const n = objFlat.length / 3;
  for (let i = 0; i < n; i++) {
    const c = add(M3.mulv(R, [objFlat[3 * i], objFlat[3 * i + 1], objFlat[3 * i + 2]]), t);
    const x = c[0] / c[2], y = c[1] / c[2], r2 = x * x + y * y, rad = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2;
    const xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x), yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y;
    const u = K[0] * xd + K[2], v = K[4] * yd + K[5];
    se += (u - imgFlat[2 * i]) ** 2 + (v - imgFlat[2 * i + 1]) ** 2;
  }
  return Math.sqrt(se / n);
}
const rvecOf = (q) => { const w = Math.min(1, Math.abs(q.w)), s = q.w < 0 ? -1 : 1, a = 2 * Math.acos(w), k = Math.sin(a / 2) > 1e-9 ? a / Math.sin(a / 2) : 2;
  return [s * q.x * k, s * q.y * k, s * q.z * k]; };   // quaternion -> Rodrigues vector (a warm start for solvePnP)
const lastPlate = {};                                // per eye: the previous plate pose (rvec, tvec) for a warm start
function solvePlate(ms, K, D, eye) {   // all tags with a known layout together, else the best single tag
  const cv = S.cv, L = S.layout;
  const use = ms.filter((m) => L.rel[m.id] && L.rel[m.id].n >= LEARNED);
  if (!use.length) return null;
  const last = lastPlate[eye] && performance.now() - lastPlate[eye].at < 300 ? lastPlate[eye] : null;
  if (use.length === 1 && !last) { const p = plateFrom(use[0]); return { q: p.q, t: p.t, n: 1 }; }
  const obj = [], img = [];
  for (const m of use) {
    const r = L.rel[m.id];
    cornerLocal(m.id).forEach((c, k) => { obj.push(...new THREE.Vector3(...c).applyQuaternion(r.q).add(new THREE.Vector3(...r.t)).toArray()); img.push(...m.pts[k]); });
  }
  const om = cv.matFromArray(obj.length / 3, 3, cv.CV_64F, obj), im = cv.matFromArray(img.length / 2, 2, cv.CV_64F, img);
  const Km = cv.matFromArray(3, 3, cv.CV_64F, K), Dm = cv.matFromArray(1, 5, cv.CV_64F, D.slice(0, 5).concat([0, 0, 0, 0, 0]).slice(0, 5));
  const cands = [];
  const tryPnP = (method, guess) => {
    const rvec = guess ? cv.matFromArray(3, 1, cv.CV_64F, guess.r) : new cv.Mat();
    const tvec = guess ? cv.matFromArray(3, 1, cv.CV_64F, guess.t) : new cv.Mat();
    const Rm = new cv.Mat();
    try {
      if (cv.solvePnP(om, im, Km, Dm, rvec, tvec, !!guess, method)) {
        cv.Rodrigues(rvec, Rm);
        const R = Array.from(Rm.data64F), t = Array.from(tvec.data64F);
        if (t[2] > 0) cands.push({ R, t, r: Array.from(rvec.data64F), err: reprojRms(obj, img, R, t, K, D) });
      }
    } catch (e) { /* a solver can throw on degenerate input: the other candidates remain */ }
    finally { [rvec, tvec, Rm].forEach((m) => m.delete()); }
  };
  // The global SQPnP solution and a refinement from the previous frame's pose: a planar plate seen at an angle has a
  // second, mirrored minimum (one-frame 80 deg flips on real footage); keep whichever fits the corners better.
  tryPnP(cv.SOLVEPNP_SQPNP);
  if (last) tryPnP(cv.SOLVEPNP_ITERATIVE, last);
  [om, im, Km, Dm].forEach((m) => m.delete());
  if (use.length === 1) {                            // the single tag's IPPE pose is a candidate too
    const p = plateFrom(use[0]), m4 = new THREE.Matrix4().makeRotationFromQuaternion(p.q).elements;
    const R = [m4[0], m4[4], m4[8], m4[1], m4[5], m4[9], m4[2], m4[6], m4[10]];
    cands.push({ R, t: p.t, r: null, err: reprojRms(obj, img, R, p.t, K, D), q: p.q });
  }
  if (!cands.length) { const p = plateFrom(use.reduce((x, y) => (x.side > y.side ? x : y))); return { q: p.q, t: p.t, n: 1 }; }
  let best = cands.reduce((a, b) => (a.err <= b.err ? a : b));
  // (prompt 259) CONTINUITY: one small tag (a cube's single face) has a MIRROR pose that fits its corners almost as
  // well; of the candidates that fit about as well as the best, keep the one nearest the last pose (the shoto in the
  // browser: 18 of 20 blade jumps > 30 deg were one-tag frames taking the mirror)
  if (last && last.q && !S.noContinuity) {           // (S.noContinuity: an A/B switch for tests)
    const near = (c) => { const q = c.q || matToQuat(c.R); return 2 * Math.acos(Math.min(1, Math.abs(q.dot(last.q)))); };
    const ok = cands.filter((c) => c.err <= best.err * 1.5 + 0.5);
    best = ok.reduce((a, b) => (near(a) <= near(b) ? a : b));
  }
  const qb = best.q || matToQuat(best.R);
  lastPlate[eye] = { r: best.r || rvecOf(qb), t: best.t, q: qb, at: performance.now() };
  return { q: qb, t: best.t, n: use.length, err: best.err };
}

// REGION OF INTEREST: once the tag is found, the next frames search only a box around it (the tags' bounding box + a
// motion margin, in full-resolution pixels, processed at the processing scale): a fraction of the frame's pixels.
// (At full resolution the box had as many pixels as the frame at 640 px: no faster; headless 16.7 vs 18.9 ms.) A full-frame scan every ROI_FULL_EVERY frames and whenever the box comes up empty
// finds new / re-entering tags. Corners are mapped back to processing-image coordinates, so the rest is unchanged.
// (prompt 287) the FULL-image scans were the CPU spikes: 68-70 ms at 1280 px (both eyes) vs 12-13 ms for the ROI
// (sessions s2ywij, zt83ne, ibq181), every ROI_FULL_EVERY = 10 frames for both eyes at once (3 hitches a second) and
// on EVERY frame while the tag was lost (halving the frame rate exactly when it was needed). Now: the periodic scan
// every 30 frames, one eye at a time; lost: a box growing around where the tag was (ROI_MAX keeps it cheap) for
// ROI_LOST_S, a full scan only every ROI_LOST_FULL-th frame; stereo: an eye without a box searches near the other
// eye's find; lost longer: full scans alternate between the eyes. Replay of s2ywij (page clock at the playback rate),
// old vs new: detection p90 34.6 -> 23.2 ms, frames > 50 ms 1 -> 0, frames processed 1220 -> 1389 (posed ~1070 -> ~1180),
// rendered steps > 20 cm 50 -> 28, tip hops > 30 cm 26 -> 11 (ROI_LOST_FULL 3: posed share 83 %, so 2).
const ROI_FULL_EVERY = 30, ROI_MAX = 640, ROI_LOST_S = 0.5, ROI_LOST_FULL = 2, ROI_GROW = 1.5, ROI_STEREO_PAD = 0.15;
S.roi = [null, null]; S.roiLost = [null, null]; S.frameNo = 0; S.roiUsed = 0;
function scanPlan(eye, t) {                            // -> { R: box (full-res eye px) | null, kind }
  const roiOn = !$('roiOn') || $('roiOn').checked;
  if (!roiOn) return { R: null, kind: 'full' };
  if (S.roi[eye]) return { R: S.roi[eye], kind: 'roi' };   // (prompt 290) the periodic full scan is now discovery()
  const L = S.roiLost[eye];
  if (L && t - L.t < ROI_LOST_S) {
    if ((S.frameNo + eye) % ((S.kfTune || {}).lostFull || ROI_LOST_FULL) === 0) return { R: null, kind: 'full' };
    const b = L.box, cx = b.x + b.w / 2, cy = b.y + b.h / 2, w = Math.min(S.eyeW, b.w * ROI_GROW), h = Math.min(S.vh, b.h * ROI_GROW);
    const x = Math.max(0, Math.min(S.eyeW - w, cx - w / 2)), y = Math.max(0, Math.min(S.vh - h, cy - h / 2));
    L.box = { x: Math.floor(x), y: Math.floor(y), w: Math.ceil(w), h: Math.ceil(h) };
    return { R: L.box, kind: 'lostbox' };
  }
  const o = S.mode === 'sbs' ? S.roi[1 - eye] : null;   // the other eye found it (this frame or the last)
  if (o) {
    const pad = ROI_STEREO_PAD * S.eyeW, x = Math.max(0, Math.floor(o.x - pad));
    return { R: { x, y: o.y, w: Math.min(S.eyeW, Math.ceil(o.x + o.w + pad)) - x, h: o.h }, kind: 'seed' };
  }
  if (S.mode === 'sbs' && (S.frameNo + eye) % 2 === 1) return { R: null, kind: 'skip' };   // lost long: eyes alternate
  return { R: null, kind: 'full' };
}
// ------------------------------------------------------------------------------------------------ KLT gap filler
// (prompt 285) when an eye finds NO tag (fast cuts blur them out for ~0.2 s), the corners of the tags it saw last are
// followed into this frame by pyramidal Lucas-Kanade optical flow (cv.calcOpticalFlowPyrLK) on a small crop around
// them, checked forward-backward, and handed to the normal plate solver as markers (marked klt). Both eyes do it, so
// in stereo the depth comes from the same two-eye fusion. Only for KLT_MAX_S after the last real detection; the Kalman
// filter trusts these KLT_R x less. Cost: one crop per eye per detected frame (kept for the next frame) + the flow on
// dropout frames only. OFF by default: S.kfTune.klt = true turns it on (hooks kltR, kltMax, kltFB).
// A/B on session s2ywij (feed replay, page clock at the playback rate): KLT filled 81-110 dropout frames (pose
// coverage 85.3 -> 87-88 %) for ~2 ms more per frame, but the followed corners drift in the blur: the pose the
// tag came back at was further from the rendered blade (median 46 cm off -> 64-75 cm on), and hops / turns were
// no better (rendered steps > 20 cm 32 -> 32-42, tip hops > 30 cm 21 -> 21-26).
const KLT_MAX_S = 0.3, KLT_PX = 320, KLT_FB = 1.0, KLT_R = 4;
const kltCanvas = document.createElement('canvas'), kltCtx = kltCanvas.getContext('2d', { willReadFrequently: true });
S.klt = [null, null];
function kltGray(video, eye, box, s) {
  const w = Math.max(16, Math.round(box.w * s)), h = Math.max(16, Math.round(box.h * s));
  kltCanvas.width = w; kltCanvas.height = h;
  kltCtx.drawImage(video, eye * S.eyeW + box.x, box.y, box.w, box.h, 0, 0, w, h);
  const src = S.cv.matFromImageData(kltCtx.getImageData(0, 0, w, h)), g = new S.cv.Mat();
  S.cv.cvtColor(src, g, S.cv.COLOR_RGBA2GRAY); src.delete();
  return g;
}
function kltDrop(eye) { const k = S.klt[eye]; if (k && k.gray) k.gray.delete(); S.klt[eye] = null; }
// a real detection: keep this eye's crop + tag corners (full-resolution eye pixels) for the next frame
function kltStore(video, eye, markers, t) {
  if ((S.kfTune || {}).klt !== true || !S.cv.calcOpticalFlowPyrLK) return;   // off by default (see the A/B above)
  const full = markers.map((m) => ({ id: m.id, c: m.pts.map(([x, y]) => [x / S.scale, y / S.scale]) }));
  const xs = full.flatMap((m) => m.c.map((p) => p[0])), ys = full.flatMap((m) => m.c.map((p) => p[1]));
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const mg = Math.max(60, 0.8 * Math.max(x1 - x0, y1 - y0));     // room for the next frames' motion
  const bx = Math.max(0, Math.floor(x0 - mg)), by = Math.max(0, Math.floor(y0 - mg));
  const box = { x: bx, y: by, w: Math.min(S.eyeW, Math.ceil(x1 + mg)) - bx, h: Math.min(S.vh, Math.ceil(y1 + mg)) - by };
  if (box.w < 8 || box.h < 8) return;
  const s = Math.min(1, KLT_PX / Math.max(box.w, box.h));
  kltDrop(eye);
  S.klt[eye] = { gray: kltGray(video, eye, box, s), box, s, tags: full, t };
}
// a dropout: the stored corners followed into this frame -> markers (processing pixels) for the plate solver, or null
function kltTrack(video, eye, K, D, t) {
  const k = S.klt[eye], cv = S.cv;
  const tk = S.kfTune || {};
  if (!k || tk.klt !== true || t - k.t > (tk.kltMax || KLT_MAX_S)) { if (k) kltDrop(eye); return null; }
  const cur = kltGray(video, eye, k.box, k.s);
  const flat = k.tags.flatMap((m) => m.c.flatMap(([x, y]) => [(x - k.box.x) * k.s, (y - k.box.y) * k.s]));
  const p0 = cv.matFromArray(flat.length / 2, 1, cv.CV_32FC2, flat), p1 = new cv.Mat(), pb = new cv.Mat();
  const st = new cv.Mat(), sb = new cv.Mat(), err = new cv.Mat(), eb = new cv.Mat();
  const win = new cv.Size(21, 21), crit = new cv.TermCriteria(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 20, 0.03);
  const markers = [], kept = [];
  try {
    cv.calcOpticalFlowPyrLK(k.gray, cur, p0, p1, st, err, win, 3, crit);
    cv.calcOpticalFlowPyrLK(cur, k.gray, p1, pb, sb, eb, win, 3, crit);   // forward-backward check
    const a = p0.data32F, b = p1.data32F, c = pb.data32F;
    k.tags.forEach((m, ti) => {
      const pts = [];
      for (let j = 0; j < 4; j++) {
        const i = ti * 4 + j;
        if (!st.data[i] || !sb.data[i] || Math.hypot(c[2 * i] - a[2 * i], c[2 * i + 1] - a[2 * i + 1]) > (tk.kltFB || KLT_FB)) return;
        pts.push([b[2 * i] / k.s + k.box.x, b[2 * i + 1] / k.s + k.box.y]);
      }
      const area = (q) => Math.abs(q.reduce((s_, p, i) => s_ + p[0] * q[(i + 1) % 4][1] - q[(i + 1) % 4][0] * p[1], 0)) / 2;
      const r = area(pts) / Math.max(1e-6, area(m.c));
      if (!(r > 0.6 && r < 1.6)) return;                    // the quad must stay a tag-sized quad
      kept.push({ id: m.id, c: pts });
      const pp = pts.map(([x, y]) => [x * S.scale, y * S.scale]);
      const pose = ippe(pp, K, D, tagSizeOf(m.id));
      if (pose) markers.push({ id: m.id, pts: pp, raw: pp, side: sideOf(pp), klt: true, ...pose });
    });
  } finally { [p0, p1, pb, st, sb, err, eb].forEach((x) => x.delete()); }
  if (!kept.length) { cur.delete(); kltDrop(eye); return null; }
  k.gray.delete(); k.gray = cur; k.tags = kept;             // chain: the next dropout frame starts from here (k.t stays)
  S.kltFrames = (S.kltFrames || 0) + 1;
  return markers;
}

// ---- detection in three steps (prompt 288): eyePlan (which crop, at what scale) -> raw corners (detectRaw on this
// thread, or a Web Worker per eye: detectRawAsync) -> finishEye (poses, ROI, KLT, layout, plate: always this thread)
// (prompt 290) DISCOVERY: the periodic full-image scan only has to find tags OUTSIDE the search box, so it no longer
// runs inside the frame (session 4m6vw3: the frame after a full scan came 40 ms later at the median, p90 71 ms vs 30 /
// 48 ms, and 5 of the 6 repeated frames of the recorded feed were next to one). Every ROI_FULL_EVERY frames, one eye
// at a time, a low-resolution (DISC_W) scan of the whole eye widens that eye's box to the wanted tags it finds (or
// gives a lost eye a box). With the workers it runs in a third worker and never holds up a frame; without them it is a
// cheap pass on this thread.
const DISC_W = 640;
function discovery(video) {
  if (!(!$('roiOn') || $('roiOn').checked) || S.frameNo % (ROI_FULL_EVERY >> 1) !== 0) return;
  const eye = S.mode === 'sbs' ? (S.frameNo / (ROI_FULL_EVERY >> 1)) % 2 : 0;
  if (!S.roi[eye]) return;                              // lost eyes get full scans in the frame (scanPlan)
  const pw = Math.min(DISC_W, S.eyeW), sc = pw / S.eyeW, ph = Math.round(S.vh * sc);
  const ep = { eye, pw, ph, src: [eye * S.eyeW, 0, S.eyeW, S.vh] };
  const apply = (raw) => {
    if (!raw || !raw.markers) return;
    const want = raw.markers.filter((m) => !S.tagIds || S.tagIds.has(m.id));
    if (!want.length || !S.roi[eye]) return;
    const xs = [], ys = [];
    for (const m of want) for (let j = 0; j < 4; j++) { xs.push(m.q[2 * j] / sc); ys.push(m.q[2 * j + 1] / sc); }
    const r = S.roi[eye], x0 = Math.min(r.x, ...xs.map((x) => x - 60)), y0 = Math.min(r.y, ...ys.map((y) => y - 60));
    const x1 = Math.max(r.x + r.w, ...xs.map((x) => x + 60)), y1 = Math.max(r.y + r.h, ...ys.map((y) => y + 60));
    const bx = Math.max(0, Math.floor(x0)), by = Math.max(0, Math.floor(y0));
    S.roi[eye] = { x: bx, y: by, w: Math.min(S.eyeW, Math.ceil(x1)) - bx, h: Math.min(S.vh, Math.ceil(y1)) - by };
    S.discFound = (S.discFound || 0) + 1;
  };
  S.discRuns = (S.discRuns || 0) + 1;
  if (workersWanted() && S.dw.ready[2] && !S.dw.discBusy) {
    S.dw.discBusy = true;
    detectRawAsync(video, ep, 2).then(apply).catch(() => {}).finally(() => { S.dw.discBusy = false; });
  } else if (!workersWanted() || !S.dw.list[2]) apply(detectRaw(video, ep));
}

function eyePlan(eye) {
  // (prompt 289: session 4m6vw3 lost frames ran a full scan AND a lost box, 44-48 ms vs 17 ms tracking, so the frame
  // rate dropped in fast motion; onFrame now keeps one of them per frame on this thread, the workers run both at once)
  const plan = scanPlan(eye, performance.now() / 1000);
  const R = plan.R, { K, D } = intrinsics(eye);
  let pw, ph, rs = 1;
  if (R) { rs = Math.min(S.scale, ROI_MAX / Math.max(R.w, R.h)); pw = Math.max(16, Math.round(R.w * rs)); ph = Math.max(16, Math.round(R.h * rs)); }
  else { pw = S.procW; ph = Math.round(S.vh * S.scale); }
  const src = R ? [eye * S.eyeW + R.x, R.y, R.w, R.h] : [eye * S.eyeW, 0, S.eyeW, S.vh];   // video pixels
  return { eye, plan, R, rs, pw, ph, src, K, D, skip: plan.kind === 'skip' };
}
function detectRaw(video, ep) {                         // this thread: -> { markers: [{id, q[8]}], light }
  const cv = S.cv;
  work.width = ep.pw; work.height = ep.ph;
  wctx.drawImage(video, ...ep.src, 0, 0, ep.pw, ep.ph);
  const img = wctx.getImageData(0, 0, ep.pw, ep.ph);
  const src = cv.matFromImageData(img), gray = new cv.Mat();
  cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);
  const corners = new cv.MatVector(), ids = new cv.Mat(), rej = new cv.MatVector();
  const out = { markers: [], light: null };
  try {
    S.detector.detectMarkers(gray, corners, ids, rej);
    for (let i = 0; i < ids.rows; i++) { const c = corners.get(i); out.markers.push({ id: ids.data32S[i], q: Array.from(c.data32F.slice(0, 8)) }); c.delete(); }
    if (ep.eye === 0) {                                 // exposure feedback from the largest wanted tag
      const cand = out.markers.filter((m) => !S.tagIds || S.tagIds.has(m.id));
      const side = (q) => Math.hypot(q[2] - q[0], q[3] - q[1]);
      if (cand.length) {
        const q = cand.reduce((a, b) => (side(a.q) > side(b.q) ? a : b)).q;
        out.light = tagLight(gray, [[q[0], q[1]], [q[2], q[3]], [q[4], q[5]], [q[6], q[7]]], 0);
      }
    }
  } finally { [src, gray, corners, ids, rej].forEach((m) => m.delete()); }
  return out;
}
function finishEye(video, ep, raw) {
  const { eye, plan, R, rs, K, D } = ep;
  if (ep.skip || !raw) return { seen: false, eye, K, D, markers: [], visible: [], scan: plan.kind };
  // detected pixel -> processing-image pixel (the coordinates K belongs to)
  const toProc = R ? ([x, y]) => [(x / rs + R.x) * S.scale, (y / rs + R.y) * S.scale] : (p) => p;
  const out = { seen: false, eye, K, D, markers: [], visible: [], scan: plan.kind, worker: !!raw.worker };
  for (const mk of raw.markers) {
    out.visible.push(mk.id);
    if (S.tagIds && !S.tagIds.has(mk.id)) continue;
    const d = mk.q, rawPts = [[d[0], d[1]], [d[2], d[3]], [d[4], d[5]], [d[6], d[7]]];
    const pts = rawPts.map(toProc);
    const pose = ippe(pts, K, D, tagSizeOf(mk.id));
    if (pose) out.markers.push({ id: mk.id, pts, raw: rawPts, side: sideOf(pts), ...pose });
  }
  if (eye === 0 && raw.light) S.tagLight = { ...raw.light, t: performance.now() / 1000 };
  out.roi = !!R;
  // the next frame's box: all the tags found + a margin of one box size (fast cuts), full-resolution pixels
  if (out.markers.length) {
    const xs = out.markers.flatMap((m) => m.pts.map((p) => p[0] / S.scale)), ys = out.markers.flatMap((m) => m.pts.map((p) => p[1] / S.scale));
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const mg = Math.max(80, Math.max(x1 - x0, y1 - y0));
    const bx = Math.max(0, Math.floor(x0 - mg)), by = Math.max(0, Math.floor(y0 - mg));
    S.roi[eye] = { x: bx, y: by, w: Math.min(S.eyeW, Math.ceil(x1 + mg)) - bx, h: Math.min(S.vh, Math.ceil(y1 + mg)) - by };
    S.roiLost[eye] = null;
  } else {                                              // lost: remember where (scanPlan grows a box around it)
    if (S.roi[eye]) S.roiLost[eye] = { box: { ...S.roi[eye] }, t: performance.now() / 1000 };
    S.roi[eye] = null;
  }
  if (R) S.roiUsed++;
  const tNow = performance.now() / 1000;
  if (!out.markers.length) {                              // a dropout: the KLT gap filler (prompt 285)
    const km = kltTrack(video, eye, K, D, tNow);
    if (!km || !km.length) return out;
    out.markers = km; out.klt = true;
  }
  // Several printed copies of one id cannot be told apart: keep the largest copy of each id (else the copies would
  // be mixed into one plate position and corrupt the layout).
  const byId = new Map();
  for (const m of out.markers) if (!byId.has(m.id) || byId.get(m.id).side < m.side) byId.set(m.id, m);
  out.duplicates = out.markers.length - byId.size;
  out.markers = [...byId.values()];
  if (!out.klt) kltStore(video, eye, out.markers, tNow);   // a real detection: keep it for the KLT gap filler
  if (eye === 0 && !out.klt) learnLayout(out.markers, K, D);   // the layout is learned in the left / mono eye
  const pl = solvePlate(out.markers, K, D, eye);
  if (!pl) return out;
  const m4 = new THREE.Matrix4().makeRotationFromQuaternion(pl.q).elements;
  out.seen = true; out.R = [m4[0], m4[4], m4[8], m4[1], m4[5], m4[9], m4[2], m4[6], m4[10]]; out.t = pl.t;
  out.nUsed = pl.n; out.err = pl.err; out.ids = out.markers.map((m) => m.id).sort((a, b) => a - b).join(','); out.side = Math.max(...out.markers.map((m) => m.side));
  const ref = out.markers.find((m) => m.id === S.layout.ref);
  out.pts = ref ? ref.pts : out.markers[0].pts;
  return out;
}
function detectEye(video, eye) { const ep = eyePlan(eye); return finishEye(video, ep, ep.skip ? null : detectRaw(video, ep)); }

// ---- the detector WORKERS (prompt 288): one per eye (play_detect_worker.js, each with its own OpenCV.js). The frame's
// crops go over as ImageBitmaps (createImageBitmap: cropped + scaled off this thread, transferred, no copy); both eyes
// run at once and this thread stays free while they work. Off: the "Detect in worker threads" box, S.kfTune.workers =
// false, or no Worker / OffscreenCanvas / createImageBitmap (then the same detection runs here, as before).
const W_TIMEOUT_MS = 400;
S.dw = { list: [null, null, null], ready: [false, false, false], seq: 0, pending: new Map(), failed: false, ms: [0, 0, 0] };   // [eye 0, eye 1, discovery]
function workersWanted() {
  return !S.dw.failed && (S.kfTune || {}).workers !== false && (!$('workersOn') || $('workersOn').checked) &&
    typeof Worker !== 'undefined' && typeof OffscreenCanvas !== 'undefined' && typeof createImageBitmap === 'function';
}
function startWorkers() {
  if (!workersWanted() || !S.cvSource) return;
  for (let e = 0; e < 3; e++) {
    if (S.dw.list[e]) continue;
    let w;
    try { w = new Worker('/static/play_detect_worker.js'); } catch (err) { S.dw.failed = true; console.warn('detector worker:', err); return; }
    S.dw.list[e] = w;
    w.onmessage = (ev) => {
      const m = ev.data;
      if (m.type === 'ready') { S.dw.ready[e] = true; workerConfig(); }
      else if (m.type === 'error') { console.warn('detector worker:', m.error); S.dw.failed = true; }
      else if (m.type === 'det') {
        const p = S.dw.pending.get(m.id); if (!p) return;
        S.dw.pending.delete(m.id); clearTimeout(p.timer);
        S.dw.ms[e] = S.dw.ms[e] ? 0.9 * S.dw.ms[e] + 0.1 * m.ms : m.ms;
        S.dw.msRead = S.dw.msRead || [0, 0, 0]; S.dw.msRead[e] = S.dw.msRead[e] ? 0.9 * S.dw.msRead[e] + 0.1 * (m.msRead || 0) : (m.msRead || 0);
        if (m.error) p.res(null); else p.res({ markers: m.markers, light: m.light, worker: true, ms: m.ms });
      }
    };
    w.onerror = (err) => { console.warn('detector worker crashed:', err.message); S.dw.failed = true; };
    w.postMessage({ type: 'init', url: new URL(S.cvSource, location.href).href });
  }
}
function workerConfig() {
  for (let e = 0; e < 3; e++) if (S.dw.list[e] && S.dw.ready[e]) S.dw.list[e].postMessage({ type: 'config', dict: S.dictName, cellMargin: CELL_MARGIN, subpix: true });
}
function workersReady(nEyes) { return workersWanted() && S.dw.ready[0] && (nEyes < 2 || S.dw.ready[1]); }
async function detectRawAsync(video, ep, wi = ep.eye) {   // -> the same as detectRaw, or null on a timeout / error
  // the crop's pixels: 'pixels' = drawn + read here (a CPU copy, transferred), 'bitmap' = an ImageBitmap read back in
  // the worker (S.kfTune.wPixels false); headless Chromium: the bitmap readback was the slow part (prompt 288)
  let bmp = null, pixels = null;
  if ((S.kfTune || {}).wPixels !== false) {
    const c = S.dw.canvas || (S.dw.canvas = document.createElement('canvas')), g = S.dw.ctx || (S.dw.ctx = c.getContext('2d', { willReadFrequently: true }));
    c.width = ep.pw; c.height = ep.ph; g.drawImage(video, ...ep.src, 0, 0, ep.pw, ep.ph);
    pixels = g.getImageData(0, 0, ep.pw, ep.ph).data.buffer;
  } else bmp = await createImageBitmap(video, ...ep.src, { resizeWidth: ep.pw, resizeHeight: ep.ph, resizeQuality: 'medium' });
  const id = ++S.dw.seq;
  return new Promise((res) => {
    const timer = setTimeout(() => { S.dw.pending.delete(id); S.dw.timeouts = (S.dw.timeouts || 0) + 1; res(null); }, W_TIMEOUT_MS);
    S.dw.pending.set(id, { res, timer });
    S.dw.list[wi].postMessage({ type: 'detect', id, bitmap: bmp, pixels, w: ep.pw, h: ep.ph, light: wi === 0,
                                    allow: S.tagIds ? [...S.tagIds] : null }, [pixels || bmp]);
  });
}

function fuse(eyes) {
  // -> {p (m, left-camera frame), R (row-major), src}
  const L = eyes[0], Rr = eyes[1];
  if (L && L.seen && Rr && Rr.seen && S.calib) {
    // Both eyes: average the two square-tag (IPPE) poses, the right one moved into the left camera frame.
    // Triangulating the corners is NOT used for the pose: with a 6 cm baseline a tag at 60 cm has ~35 px of
    // disparity, so sub-pixel corner noise becomes cm of depth per corner and tens of degrees of tilt (tested:
    // 18 mm / 17 deg vs 2 mm / 0.3 deg for IPPE). The triangulated centre is kept as a cross-check (p_tri).
    const R = S.calib.R.flat(), T = S.calib.T.flat(), Rt = M3.T(R);
    const pR = M3.mulv(Rt, sub(Rr.t, T)), RR = M3.mul(Rt, Rr.R);
    const qL = matToQuat(L.R), qR = matToQuat(RR);
    if (qL.dot(qR) < 0) qR.set(-qR.x, -qR.y, -qR.z, -qR.w);
    const ang = 2 * Math.acos(Math.min(1, Math.abs(qL.dot(qR))));
    let q = qL.clone().slerp(qR, 0.5), p = scl(add(L.t, pR), 0.5), src = 'LR';
    if (ang > 0.5) {                       // the eyes disagree by > 30 deg: one has the IPPE flip; trust the larger view
      const useL = L.side >= Rr.side;
      q = useL ? qL : qR; p = useL ? L.t : pR; src = useL ? 'L*' : 'R*';
    }
    const m = new THREE.Matrix4().makeRotationFromQuaternion(q).elements;   // column-major
    const Rm = [m[0], m[4], m[8], m[1], m[5], m[9], m[2], m[6], m[10]];
    const c2 = scl(M3.mulv(Rt, T), -1);
    const mL = L.markers.find((m) => m.id === S.layout.ref), mR = Rr.markers.find((m) => m.id === S.layout.ref);
    let pTri = null;
    if (mL && mR) {
      const a = undistortPt(mL.pts.reduce((s, v) => s + v[0], 0) / 4, mL.pts.reduce((s, v) => s + v[1], 0) / 4, L.K, L.D);
      const b = undistortPt(mR.pts.reduce((s, v) => s + v[0], 0) / 4, mR.pts.reduce((s, v) => s + v[1], 0) / 4, Rr.K, Rr.D);
      pTri = midpoint([0, 0, 0], [a[0], a[1], 1], c2, M3.mulv(Rt, [b[0], b[1], 1]));
    }
    return { p, R: Rm, src, pTri, eyeAngleDeg: ang * 180 / Math.PI, err: L.err, ids: L.ids, side: Math.max(L.side, Rr.side) / S.scale, klt: !!(L.klt || Rr.klt) };
  }
  if (L && L.seen) return { p: L.t, R: L.R, src: 'L', err: L.err, ids: L.ids, side: L.side / S.scale, klt: !!L.klt };
  if (Rr && Rr.seen && S.calib) {          // right eye only: into the left camera frame
    const R = S.calib.R.flat(), T = S.calib.T.flat(), Rt = M3.T(R);
    return { p: M3.mulv(Rt, sub(Rr.t, T)), R: M3.mul(Rt, Rr.R), src: 'R', err: Rr.err, ids: Rr.ids, side: Rr.side / S.scale, klt: !!Rr.klt };
  }
  return null;
}

// ------------------------------------------------------------------------------------------------ filter
// One-Euro filter on position, slerp on orientation; flips of the planar pose (IPPE ambiguity) are held back.
function oneEuro(prev, x, dxPrev, dt, minCut, beta) {
  const alpha = (cut) => { const tau = 1 / (2 * Math.PI * cut); return 1 / (1 + tau / dt); };
  const dx = scl(sub(x, prev), 1 / dt);
  const ad = alpha(1.0);
  const dxf = dxPrev ? add(scl(dx, ad), scl(dxPrev, 1 - ad)) : dx;
  const a = alpha(minCut + beta * norm(dxf));
  return { x: add(scl(x, a), scl(prev, 1 - a)), dx: dxf };
}
// ---- phone as a tag (/play-phone, shinai/web/phone.py): the server's list of streaming phones, and the IMU of the one
// in use relayed over a WebSocket. The gyro (rad/s, in the shown tag's frame = the plate frame) is a measurement of
// the Kalman filter's angular velocity, and it carries the orientation through up to IMU_COAST s without the tag.
const IMU_FRESH = 0.25, IMU_COAST = 2.0, IMU_R_W = 0.05;   // s, s, rad/s 1-sigma (gyro noise + relay latency)
async function pollPhones() {
  try {
    const r = await fetch('/api/play/phones'); if (!r.ok) return;
    S.phones = ((await r.json()).phones || []).filter((p) => p.streaming);
    // a phone's tag typed in by hand (not via Auto-detect): subscribe to its IMU all the same
    const mine = !S.phone && S.tagIds && S.tagIds.size === 1 && S.phones.find((p) => S.tagIds.has(p.tag_id) && p.dict === S.dictName);
    if (mine) connectPhone(mine);
    const box = $('phoneList');
    if (box) box.innerHTML = S.phones.length
      ? 'Phones streaming: ' + S.phones.map((p) => `<b>${p.name || 'phone'}</b> tag ${p.tag_id} (${p.rate_hz} Hz)` +
          (S.phone && S.phone.phone_id === p.phone_id ? ' <b>in use</b>' : '')).join(', ') + ' - Auto-detect picks one up'
      : 'Phones: open <b>/play-phone</b> on a phone to use it as a tag with its gyro; Auto-detect recognises it.';
  } catch (e) { /* offline: keep the last list */ }
}
function connectPhone(ph) {
  if (S.phone && S.phone.phone_id === ph.phone_id && S.phone.ws && S.phone.ws.readyState <= 1) { Object.assign(S.phone, ph); return; }
  disconnectPhone();
  S.phone = { ...ph }; S.imu = null;
  S.link = { rtts: [], gaps: [], ok: true, id: 0, state: 'testing' };
  const open = () => {
    if (!S.phone || S.phone.phone_id !== ph.phone_id) return;
    const ws = new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + `/api/play/phones/${ph.phone_id}/sub`);
    S.phone.ws = ws;
    ws.onmessage = (ev) => { let d; try { d = JSON.parse(ev.data); } catch (e) { return; } handlePhoneMsg(d, 'ws'); };
    ws.onopen = () => setTimeout(startRtc, 300);         // try the direct link once the relay is up
    ws.onclose = () => { if (S.phone && S.phone.phone_id === ph.phone_id) setTimeout(open, 1000); };
  };
  open();
}
// A message from the phone, relayed by the server ('ws') or straight over the WebRTC data channel ('rtc'). Once the
// direct link is open, the relayed copies of the IMU stream are ignored (the direct ones are ~the network hop older).
function handlePhoneMsg(d, via) {
  if (d.rtc) { rtcFromPhone(d); return; }
  if (d.cmd === 'neutral') { setNeutral(); S.neutralFromPhone = performance.now() / 1000; return; }   // tapped on the phone
  if (typeof d.dim === 'number') S.phoneDim = d.dim;      // the phone's current tag brightness (%)
  if (d.pong !== undefined && typeof d.t === 'number') { linkPong(performance.now() - d.t, d.phone_rtt_ms); return; }
  if (!d.s || !d.s.length) return;
  if (via === 'ws' && rtcOpen()) return;
  const w = [0, 0, 0]; for (const s_ of d.s) for (let i = 0; i < 3; i++) w[i] += s_.w[i] / d.s.length;   // mean of the batch
  const last = d.s[d.s.length - 1], now = performance.now() / 1000, im = S.imu || { n: 0, t0: now };
  if (S.imu) linkGap(now - S.imu.tRecv);
  S.imu = { w, q: last.q || null, a: last.a || null, tRecv: now, n: im.n + d.s.length, t0: im.t0,
            rate: (im.n + d.s.length) / Math.max(1e-3, now - im.t0), via };
}
// commands to the phone: over the direct channel when open, else the relay
function sendPhone(obj) {
  const m = JSON.stringify(obj);
  if (rtcOpen()) { S.rtc.dc.send(m); return true; }
  if (S.phone && S.phone.ws && S.phone.ws.readyState === 1) { S.phone.ws.send(m); return true; }
  return false;
}
// ---- WebRTC DIRECT LINK (prompt 211): this page offers a data channel (unordered, no retransmits: UDP-like) to the
// phone, signalled through the relay ({cmd: 'rtc'} -> the phone answers {rtc: 'answer' | 'ice'}). Host candidates
// only, no STUN / TURN: it connects when both are on the same network. Through the tunnel the relay delivered the
// gyro ~220 ms late (session 20261206123230), too late to fuse; direct on a LAN it should be a few ms. Not open after
// RTC_TIMEOUT s: stays on the relay, tried again every RTC_RETRY s.
const RTC_TIMEOUT = 8, RTC_RETRY = 30;
// a candidate's kind for diagnosis, no address: 'host/mdns' (an obfuscated *.local name: needs multicast DNS on the
// network), 'host/ipv4', 'host/ipv6', 'srflx/...', 'prflx/...'
function candKind(c) {
  const p = String(c || '').split(' '), i = p.indexOf('typ'), typ = i >= 0 ? p[i + 1] : '?', a = p[4] || '';
  return `${typ}/${a.endsWith('.local') ? 'mdns' : a.includes(':') ? 'ipv6' : 'ipv4'}`;
}
const rtcOpen = () => !!(S.rtc && S.rtc.dc && S.rtc.dc.readyState === 'open');
function closeRtc() { if (S.rtc) { try { S.rtc.pc.close(); } catch (e) { /* ignore */ } } S.rtc = null; }
async function startRtc() {
  if (!window.RTCPeerConnection || !S.phone || !S.phone.ws || S.phone.ws.readyState !== 1 || rtcOpen()) return;
  closeRtc();
  const pc = new RTCPeerConnection({ iceServers: [] });
  const dc = pc.createDataChannel('imu', { ordered: false, maxRetransmits: 0 });
  const R = S.rtc = { pc, dc, state: 'connecting', t0: performance.now() / 1000, iceQ: [], local: {}, remote: {}, ice: [] };
  pc.oniceconnectionstatechange = () => { R.ice.push(pc.iceConnectionState); if (R.ice.length > 12) R.ice.shift(); };
  dc.onopen = () => { R.state = 'direct'; R.tOpen = performance.now() / 1000; S.link = { rtts: [], gaps: [], ok: true, id: S.link.id, state: 'testing' }; };
  dc.onclose = () => { if (S.rtc === R && R.state === 'direct') { R.state = 'closed'; S.link = { rtts: [], gaps: [], ok: true, id: S.link.id, state: 'testing' }; } };
  dc.onmessage = (ev) => { let d; try { d = JSON.parse(ev.data); } catch (e) { return; } handlePhoneMsg(d, 'rtc'); };
  pc.onicecandidate = (e) => {
    if (!e.candidate) return;
    const k = candKind(e.candidate.candidate); R.local[k] = (R.local[k] || 0) + 1;
    if (S.phone && S.phone.ws && S.phone.ws.readyState === 1) S.phone.ws.send(JSON.stringify({ cmd: 'rtc', type: 'ice', cand: e.candidate.toJSON() }));
  };
  try {
    const offer = await pc.createOffer(); await pc.setLocalDescription(offer);
    S.phone.ws.send(JSON.stringify({ cmd: 'rtc', type: 'offer', sdp: pc.localDescription.sdp }));
  } catch (e) { R.state = 'failed'; return; }
  setTimeout(() => { if (S.rtc === R && R.state !== 'direct') { R.state = 'failed'; try { pc.close(); } catch (x) { /* ignore */ } } }, RTC_TIMEOUT * 1000);
}
async function rtcFromPhone(d) {
  const R = S.rtc; if (!R) return;
  try {
    if (d.rtc === 'answer' && d.sdp) { await R.pc.setRemoteDescription({ type: 'answer', sdp: d.sdp }); for (const c of R.iceQ) await R.pc.addIceCandidate(c); R.iceQ = []; }
    else if (d.rtc === 'ice' && d.cand) { const k = candKind(d.cand.candidate || ''); R.remote[k] = (R.remote[k] || 0) + 1;
      if (R.pc.remoteDescription) await R.pc.addIceCandidate(d.cand); else R.iceQ.push(d.cand); }
  } catch (e) { /* a bad candidate: the others may still connect */ }
}
// the direct link's own network numbers (browser stats): the selected candidate pair's types (host = straight on a
// local network, prflx / srflx = through an address mapping such as a VPN or NAT) and its network round trip. Types
// only, no addresses. Session 20261206124102: the link opened over the user's VPN but stayed ~200 ms one way.
setInterval(async () => {
  if (!rtcOpen()) return;
  try {
    const st = await S.rtc.pc.getStats(); let pair = null; const c = {};
    st.forEach((r) => { if (r.type === 'local-candidate' || r.type === 'remote-candidate') c[r.id] = r; });
    st.forEach((r) => { if (r.type === 'candidate-pair' && r.state === 'succeeded' && (r.nominated || r.selected) && (!pair || (r.bytesReceived || 0) > (pair.bytesReceived || 0))) pair = r; });
    if (pair) S.rtc.stats = { local: (c[pair.localCandidateId] || {}).candidateType, remote: (c[pair.remoteCandidateId] || {}).candidateType,
                              proto: (c[pair.localCandidateId] || {}).protocol,
                              rtt_ms: typeof pair.currentRoundTripTime === 'number' ? Math.round(pair.currentRoundTripTime * 1000) : null };
  } catch (e) { /* stats unavailable */ }
}, 2000);
setInterval(() => {                                      // retry a failed / closed direct link
  if (S.phone && S.phone.ws && S.phone.ws.readyState === 1 && !rtcOpen() && (!S.rtc || (S.rtc.state !== 'connecting' && performance.now() / 1000 - S.rtc.t0 > RTC_RETRY))) startRtc();
}, 5000);
function disconnectPhone() {
  closeRtc();
  const p = S.phone; S.phone = null; S.imu = null;
  if (p && p.ws) try { p.ws.close(); } catch (e) { /* ignore */ }
}
// Tag brightness, closed loop: the camera's view of the phone tag (S.tagLight: its darkest / brightest 5 %) steers the
// phone page's tag brightness. Session 20261206120545: the white clipped at 255 in every frame, the black was lifted to
// 53 (64 just before a loss) as the screen's glow bled in under auto exposure. Web pages cannot read or set the phone's
// screen brightness; the page's own tag brightness is what is steered. Target: white 200-245 (not clipped).
setInterval(() => {
  if (!S.phone || !S.phone.ws || S.phone.ws.readyState !== 1 || !$('phoneAutoDim') || !$('phoneAutoDim').checked) return;
  if (!S.tagLight || performance.now() / 1000 - S.tagLight.t > 0.4 || typeof S.phoneDim !== 'number') return;
  const { p5, p95 } = S.tagLight;
  let lvl = S.phoneDim;
  if (p95 >= 250 || p5 > 70) lvl -= 8;                   // clipped / glowing: dimmer
  else if (p95 < 200) lvl += 6;                         // dull: brighter
  else return;
  lvl = Math.max(25, Math.min(100, Math.round(lvl)));
  if (lvl !== S.phoneDim && sendPhone({ cmd: 'dim', level: lvl })) S.phoneDim = lvl;
}, 700);
// ---- LINK TEST: can the gyro be fused, or should the pose come from the tag only? Every second the play page pings the
// phone through the server ({cmd: 'ping'} -> the phone echoes {pong} on its IMU socket -> relayed back): the round
// trip covers the phone, the network (tunnel), the server relay and this page's own message handling, which is what
// a gyro sample goes through. Plus the gaps between IMU messages as they arrive here. The gyro is FUSED while the
// one-way delay (RTT / 2) p90 over the last 10 pings < LINK_OK ms and no gap > LINK_GAP ms in the last 3 s; it is
// switched OFF at > LINK_BAD ms or a gap, back ON only after it is good again (hysteresis). A late gyro sample
// describes motion that already happened: fused, it drags the sword behind the tag. (Stream timing in session
// 20261206122152: server 35 ms between messages, never > 61 ms; the 1 s gaps seen here were this page freezing.)
const LINK_OK = 60, LINK_BAD = 120, LINK_GAP = 300;
S.link = { rtts: [], gaps: [], ok: true, id: 0, state: 'testing' };
function linkPong(rtt, phoneRtt) {
  const L = S.link; L.rtts.push(rtt); if (L.rtts.length > 10) L.rtts.shift();
  if (typeof phoneRtt === 'number') { L.phone = (L.phone || []).concat([phoneRtt]).slice(-10); }
  linkDecide();
}
function linkGap(g) { const L = S.link, now = performance.now() / 1000; L.gaps.push([now, g * 1000]); while (L.gaps.length && now - L.gaps[0][0] > 3) L.gaps.shift(); }
function linkDecide() {
  const L = S.link; if (L.rtts.length < 4) { L.state = 'testing'; return; }
  const one = L.rtts.map((r) => r / 2).sort((a, b) => a - b), p90 = one[Math.min(one.length - 1, Math.floor(one.length * 0.9))];
  const gap = Math.max(0, ...L.gaps.map((g) => g[1]));
  L.p90 = p90; L.median = one[Math.floor(one.length / 2)]; L.maxGap = gap;
  if (L.phone && L.phone.length) { const ph = L.phone.slice().sort((a, b) => a - b); L.phoneMedian = ph[Math.floor(ph.length / 2)]; }
  if (L.ok && (p90 > LINK_BAD || gap > LINK_GAP)) L.ok = false;
  else if (!L.ok && p90 < LINK_OK && gap < LINK_GAP / 2) L.ok = true;
  L.state = L.ok ? 'fused' : 'tag only';
}
setInterval(() => {
  if (!S.phone || !S.phone.ws || S.phone.ws.readyState !== 1) return;
  sendPhone({ cmd: 'ping', id: ++S.link.id, t: performance.now() });
  if (S.imu && performance.now() / 1000 - S.imu.tRecv > LINK_GAP / 1000) linkGap(performance.now() / 1000 - S.imu.tRecv);
  linkDecide();
}, 1000);
const imuFresh = (t) => !!(S.phone && S.imu && S.link.ok && performance.now() / 1000 - S.imu.tRecv < IMU_FRESH);
function kfAxisV(st, z, r2) {                         // update with a measurement of the RATE (H = [0 1])
  const S_ = st.P[2] + r2, y = z - st.v;
  const k0 = st.P[1] / S_, k1 = st.P[2] / S_;
  st.x += k0 * y; st.v += k1 * y;
  const [a, b, c] = st.P;
  st.P = [a - k0 * b, b - k0 * c, (1 - k1) * c];
}
function imuCoast(t) {                                // the tag is not seen: carry the orientation on the gyro
  const f = S.filt;
  if ($('filterSel').value === 'euro' || !f.kp || !imuFresh(t) || t - f.tPrev > IMU_COAST) { f.coasting = false; return false; }
  const dt = Math.max(1e-3, t - f.tKf); f.tKf = t;
  for (const st of f.kp) { st.v *= 0.8; kfPredict(st, dt, 0); }        // position: hold, with the motion dying out
  // orientation: integrate the gyro (the camera has nothing to add); the rate state follows it for the re-lock
  f.qBase.multiply(quatExp(S.imu.w.map((w) => w * dt))).normalize();
  f.kr.forEach((st, i) => { st.x = 0; st.v = S.imu.w[i]; st.P = [st.P[0] + IMU_R_W ** 2 * dt * dt, 0, IMU_R_W ** 2]; });
  f.p = f.kp.map((st) => st.x); f.q = f.qBase.clone(); f.coasting = true;
  return true;
}

// Kalman (default): constant velocity per axis, like shinai/kalman.py PointKF. Position in the camera frame with depth
// (z) trusted less than x / y in mono; orientation as an error-state filter (rotation-vector residual + angular
// velocity, per local axis). Smoothing sets the baseline process noise; it is ADAPTIVE: when the innovations grow
// (a real cut, not jitter) the process noise is raised for those frames, so a still hand is smoothed hard and a cut
// is followed without lag (the Kalman counterpart of One-Euro's speed-dependent cutoff). A measurement whose
// innovation fails the chi-square gate (a lighting glitch, an IPPE flip) is held back one frame: if the next one is
// back on track it was a glitch and is dropped; if the next one fails too, the hand really moved (a fast cut) and the
// filter re-locks on it at once, with the velocity of those two frames.
const KF_GATE = 16, KF_VMAX = 8, KF_ERR0 = 1.0, KF_SET_CHANGE = 2, KF_QUAL_CAP = 4, KF_SIDE0 = 70, KF_SIDE_CAP = 15;   // (prompt 277) see kalmanPose   // ERR0: typical plate reprojection RMS (processing px)                  // gate: chi-square per dof; max hand speed (m/s)
function kfAxis(st, z, r2) {                          // one axis [x, v], P = [a, b; b, c]: update with z (variance r2)
  const S_ = st.P[0] + r2, y = z - st.x;
  const k0 = st.P[0] / S_, k1 = st.P[1] / S_;
  st.x += k0 * y; st.v += k1 * y;
  const [a, b, c] = st.P;
  st.P = [(1 - k0) * a, (1 - k0) * b, c - k1 * b];
}
function kfPredict(st, dt, q) {
  const [a, b, c] = st.P;
  st.x += st.v * dt;
  st.P = [a + 2 * dt * b + dt * dt * c + q * dt ** 3 / 3, b + dt * c + q * dt * dt / 2, c + q * dt];
}
function kfInit(z, r2, v2) { return z.map((zi, i) => ({ x: zi, v: 0, P: [r2[i], 0, v2] })); }
function quatExp(w) {                                   // rotation vector -> quaternion
  const th = Math.hypot(w[0], w[1], w[2]);
  if (th < 1e-9) return new THREE.Quaternion();
  const s_ = Math.sin(th / 2) / th;
  return new THREE.Quaternion(w[0] * s_, w[1] * s_, w[2] * s_, Math.cos(th / 2));
}
function quatLog(q) {                                   // quaternion -> rotation vector (shortest)
  let { x, y, z, w } = q; if (w < 0) { x = -x; y = -y; z = -z; w = -w; }
  const sn = Math.hypot(x, y, z); if (sn < 1e-9) return [2 * x, 2 * y, 2 * z];
  const th = 2 * Math.atan2(sn, w); return [x / sn * th, y / sn * th, z / sn * th];
}
function kalmanPose(meas, t) {
  const f = S.filt, sm = parseFloat($('smooth').value);
  const stereo = S.mode === 'sbs' && meas.src !== 'L' && meas.src !== 'R';
  const rP = stereo ? [0.002, 0.002, 0.004] : [0.003, 0.003, 0.012];      // m, 1-sigma (camera x, y, depth)
  // frame quality (session 20261206105041: dark / blurred tags and frames where the tag set changed jitter 1.5-2.5x
  // more): the plate's reprojection error and a change of the tags in the solve widen the measurement noise
  let qual = 1;
  if ((S.kfTune || {}).noQual) meas = { ...meas, err: undefined, ids: undefined };
  const tq = S.kfTune || {};
  if (Number.isFinite(meas.err)) qual *= Math.max(1, meas.err / KF_ERR0) ** 2;
  if (meas.ids !== undefined && f.lastIds !== undefined && meas.ids !== f.lastIds) qual *= tq.setChange || KF_SET_CHANGE;
  qual = Math.min(qual, tq.qualCap || KF_QUAL_CAP);
  // (prompt 277) a SMALL tag is noisy even when it fits well (session rznv3y, stereo shoto: tags < 41 px full-res
  // jittered 8-10 deg median per frame, > 41 px 1-1.5 deg; the plate error did not see it, so the filter passed the
  // noise straight through: the hand wobbled MORE than the raw plate x the gain). R grows as (KF_SIDE0 / side)^2,
  // at most KF_SIDE_CAP x. Replay of rznv3y through the page: blade-direction wobble 100 -> 70 mm at 1 m (median),
  // position 21 -> 14 mm (with the full-width processing below); 45 px / 6x gave 83 / 16; a softer maneuver boost
  // (tune.nisPow 1 instead of 3) did not help.
  if (Number.isFinite(meas.side) && meas.side > 0) qual *= Math.min(tq.sideCap || KF_SIDE_CAP, Math.max(1, ((tq.side0 || KF_SIDE0) / meas.side) ** 2));
  if (meas.klt) qual *= tq.kltR || KLT_R;                 // (prompt 285) KLT-followed corners: trusted less
  f.lastIds = meas.ids; f.qual = qual;
  const r2P = rP.map((r) => r * r * qual), r2R = (stereo ? 0.02 : 0.035) ** 2 * qual;   // m^2, rad^2
  const tune = S.kfTune || {};                          // offline tuning hook (analysis replays): scale factors
  // smoothing 0.5: 0.05 m^2/s^3, 1.6 rad^2/s^3 (rotation tuned on the real session 20261206105041, analysis/play_jitter.py)
  const qP0 = 10 ** (0.7 - 4 * sm) * (tune.qP || 1), qR0 = 10 ** (2.2 - 4 * sm) * (tune.qR || 1);
  const q = matToQuat(meas.R);
  const init = (h) => {                                 // h: the held frame before a real fast move (gives the velocity)
    f.kp = kfInit(meas.p, r2P, h ? 1 : 4); f.kr = kfInit([0, 0, 0], [r2R, r2R, r2R], h ? 25 : 100);
    f.qBase = q.clone(); f.nisP = f.nisR = h ? 10 : 1;
    if (h) {
      const dt = Math.max(1e-3, t - h.t), v = sub(meas.p, h.p).map((d) => d / dt), vn = norm(v);
      f.kp.forEach((st, i) => { st.v = v[i] * Math.min(1, KF_VMAX / Math.max(vn, 1e-9)); });
      const w = quatLog(h.q.clone().invert().multiply(q)), wn = Math.hypot(...w) / dt;
      f.kr.forEach((st, i) => { st.v = w[i] / dt * Math.min(1, 40 / Math.max(wn, 1e-9)); });
    }
    f.held = null; f.reject = 0; f.p = meas.p.slice(); f.q = q.clone(); f.tKf = f.tPrev = t;
  };
  if (!f.kp || t - f.tPrev > 0.5) return init(null);
  const dt = Math.max(1e-3, t - f.tKf); f.tKf = t;
  // maneuver: the normalised innovation (1 = noise only) of the last frames scales the process noise, up to 1e4 x
  const np_ = tune.nisPow || 3, qP = qP0 * Math.min(1e4, Math.max(1, f.nisP) ** np_), qR = qR0 * Math.min(1e4, Math.max(1, f.nisR) ** np_);
  for (const st of f.kp) kfPredict(st, dt, qP);
  for (const st of f.kr) kfPredict(st, dt, qR);
  const wn = Math.hypot(...f.kr.map((st) => st.v));
  if (wn > 40) for (const st of f.kr) st.v *= 40 / wn;                    // no runaway spin (40 rad/s is a fast cut)
  if (imuFresh(t)) f.kr.forEach((st, i) => kfAxisV(st, S.imu.w[i], IMU_R_W ** 2));   // the phone's gyro
  f.coasting = false;
  // fold the predicted rotation into the base quaternion: the error state starts at 0 again
  f.qBase.multiply(quatExp(f.kr.map((st) => st.x))); for (const st of f.kr) st.x = 0;
  const rv = quatLog(f.qBase.clone().invert().multiply(q));               // residual in the body frame
  const d2P = f.kp.reduce((s_, st, i) => s_ + (meas.p[i] - st.x) ** 2 / (st.P[0] + r2P[i]), 0);
  const d2R = f.kr.reduce((s_, st, i) => s_ + rv[i] ** 2 / (st.P[0] + r2R), 0);
  if (d2P + d2R > KF_GATE * 2) {                        // 6 dof gate failed
    S.kfRejects = (S.kfRejects || 0) + 1;
    if (f.held && t - f.held.t < 0.2) { S.kfRelocks = (S.kfRelocks || 0) + 1; return init(f.held); }   // twice: real
    f.held = { p: meas.p.slice(), q: q.clone(), t };    // once: hold back (a glitch snaps back next frame)
  } else {
    f.held = null;
    f.nisP = 0.6 * f.nisP + 0.4 * d2P / 3; f.nisR = 0.6 * f.nisR + 0.4 * d2R / 3;
    f.kp.forEach((st, i) => kfAxis(st, meas.p[i], r2P[i]));
    f.kr.forEach((st, i) => kfAxis(st, rv[i], r2R));
    f.qBase.multiply(quatExp(f.kr.map((st) => st.x))).normalize(); for (const st of f.kr) st.x = 0;
    f.tPrev = t;                                        // the last accepted measurement
  }
  const vn = norm(f.kp.map((st) => st.v));
  if (vn > KF_VMAX) for (const st of f.kp) st.v *= KF_VMAX / vn;
  f.p = f.kp.map((st) => st.x); f.q = f.qBase.clone();
}
// (prompt 282) VELOCITY COASTING: through a dropout (fast cuts blur the tags out for ~0.2 s), the shown pose goes on
// with the Kalman filter's last linear / angular velocity instead of freezing, fading with COAST_TAU (so it travels at
// most v x COAST_TAU), for at most COAST_MAX s; after that it holds where it got to until the 0.5 s timeout. Only the
// OUTPUT (S.filt.p / q) moves: the filter's state is untouched, so the next measurement updates it as before (and the
// re-acquisition catch-up in easePose starts from the coasted pose, closer to the real one).
// OFF by default (S.kfTune.coast = true turns it on): on session s2ywij (feed replay, page clock at the playback rate)
// it brought the shown blade closer to where the tag came back (51 -> 41 cm median) but the filter's velocity is too
// noisy to extrapolate: tip hops > 30 cm 13 -> 21, turns > 20 deg/frame 13 -> 29, tip lag p90 11 -> 17 cm;
// position only (coastRot false) 17 / 21 / 14, COAST_TAU 0.05 15 / 20 / 13: none better than not coasting.
const COAST_TAU = 0.1, COAST_MAX = 0.3;
function velCoast(t) {
  const f = S.filt, tu = S.kfTune || {};
  if (!tu.coast || $('filterSel').value === 'euro' || !f.kp || !f.kr || !f.qBase) { f.velCoast = false; return false; }
  const gap = t - f.tPrev;
  if (!(gap > 0) || gap > 0.5) { f.velCoast = false; return false; }
  const tau = tu.coastTau || COAST_TAU, g = Math.min(gap, tu.coastMax || COAST_MAX);
  const d = tau * (1 - Math.exp(-g / tau));            // integral of the fading velocity
  f.p = f.kp.map((st) => st.x + st.v * d);
  f.q = tu.coastRot === false ? f.qBase.clone() : f.qBase.clone().multiply(quatExp(f.kr.map((st) => st.v * (tu.coastRotTau ? (tu.coastRotTau * (1 - Math.exp(-g / tu.coastRotTau))) : d))));
  f.velCoast = true;
  return true;
}
function filterPose(meas, t) {
  if ($('filterSel').value !== 'euro') return kalmanPose(meas, t);
  const f = S.filt, sm = parseFloat($('smooth').value);
  const q = matToQuat(meas.R);
  if (!f.p || t - f.tPrev > 0.5) { f.p = meas.p; f.q = q; f.dp = null; f.flip = 0; f.tPrev = t; return; }
  const dt = Math.max(1e-3, t - f.tPrev);
  const ang = 2 * Math.acos(Math.min(1, Math.abs(f.q.dot(q))));
  if (ang > 1.4 && f.flip < 4) { f.flip++; }               // >80 deg in one frame: likely an IPPE flip, hold
  else { f.flip = 0; f.q.slerp(q, 1 - sm * 0.9); }
  const minCut = 0.3 + (1 - sm) * 6;
  const r = oneEuro(f.p, meas.p, f.dp, dt, minCut, 0.6);
  f.p = r.x; f.dp = r.dx; f.tPrev = t;
}

// ------------------------------------------------------------------------------------------------ three.js scene
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x1b1e22);
scene.fog = new THREE.Fog(0x1b1e22, 8, 18);
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(1.5, window.devicePixelRatio));   // 2x on a HiDPI laptop = 4x the pixels to shade
$('scene').appendChild(renderer.domElement);
const camera = new THREE.PerspectiveCamera(50, 1, 0.05, 50);
const VIEW0 = { pos: new THREE.Vector3(1.15, 1.85, 1.75), target: new THREE.Vector3(0, 1.25, -0.7) };
camera.position.copy(VIEW0.pos);
const orbit = new OrbitControls(camera, renderer.domElement);   // drag = orbit, right-drag = pan, wheel = zoom
orbit.target.copy(VIEW0.target); orbit.enableDamping = true; orbit.dampingFactor = 0.08;
orbit.minDistance = 0.6; orbit.maxDistance = 12; orbit.maxPolarAngle = Math.PI * 0.495;
orbit.update();
function resetView() { camera.position.copy(VIEW0.pos); orbit.target.copy(VIEW0.target); orbit.update(); }
// first-person view: the camera just in front of the fencer's face (outside the head sphere), looking at the
// opponent's chest; the record modes point fpv.owner at the fencer in focus and fpv.exit at their orbit view
const FPV = { on: true, fov: 78, eye: new THREE.Vector3(0, 1.64, 0.02), look: new THREE.Vector3(0, 1.0, -1.8),
              owner: () => ({ group: avatar, body }), exit: () => resetView(), hidden: [] };
function fpvHide(meshes) {                             // the viewer's own head + eyes (the camera sits inside them)
  if (meshes.length === FPV.hidden.length && meshes.every((m, i) => m === FPV.hidden[i])) return;
  for (const m of FPV.hidden) m.visible = true;
  for (const m of meshes) m.visible = false;
  FPV.hidden = meshes;
}
function applyFpv() {
  const o = FPV.owner();                               // fixed eye height: the body's bob does not move the camera
  fpvHide(o.body ? o.body.children.filter((m) => m.isMesh && m.position.y > 1.5) : []);
  o.group.updateMatrixWorld(true);
  camera.position.copy(o.group.localToWorld(FPV.eye.clone()));
  camera.lookAt(o.group.localToWorld(FPV.look.clone()));
}
function setFpv(on) {
  FPV.on = on; orbit.enabled = !on && !MOBILE;
  camera.fov = on ? FPV.fov : 50; camera.updateProjectionMatrix();
  $('fpvBtn').textContent = on ? 'FPV: ON' : 'FPV: OFF'; $('fpvBtn').classList.toggle('on', on);
  if (!on) { fpvHide([]); FPV.exit(); }
  try { localStorage.setItem('play.fpv', on ? '1' : '0'); } catch (e) { /* ignore */ }
}
scene.add(new THREE.HemisphereLight(0xffffff, 0x404850, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 1.4); sun.position.set(2, 5, 3); scene.add(sun);

const ground = new THREE.Mesh(new THREE.CircleGeometry(6, 64), new THREE.MeshStandardMaterial({ color: 0x2c3036, roughness: 1 }));
ground.rotation.x = -Math.PI / 2; scene.add(ground);
const grid = new THREE.PolarGridHelper(6, 12, 8, 64, 0x3a3f46, 0x3a3f46); scene.add(grid);
const POST = { x: 0, z: -1.5, r: 0.13, h: 1.7 };      // the training post: the target
const postMat = new THREE.MeshStandardMaterial({ color: 0x8a6a45, emissive: 0x20ff50, emissiveIntensity: 0 });   // glows green on a hit
const post = new THREE.Mesh(new THREE.CylinderGeometry(0.12, 0.14, POST.h, 24), postMat);
post.position.set(POST.x, POST.h / 2, POST.z); scene.add(post);

// avatar: an original, rounded, toy-like figure (head, torso, limbs; no face details beyond two eyes)
const AV = { transparent: true, opacity: 0.45, depthWrite: false };   // translucent: the sword stays visible through the body
const skin = new THREE.MeshStandardMaterial({ color: 0xf0c8a0, roughness: 0.7, ...AV });
const shirt = new THREE.MeshStandardMaterial({ color: 0x3f7fd8, roughness: 0.8, ...AV });
const eyeMat = new THREE.MeshStandardMaterial({ color: 0x222222, ...AV });
const AVATAR_MATS = [skin, shirt, eyeMat];
const avatar = new THREE.Group(); scene.add(avatar);
const body = new THREE.Group(); avatar.add(body);     // head + torso: bobs while tracking is active
const head = new THREE.Mesh(new THREE.SphereGeometry(0.17, 32, 24), skin); head.position.set(0, 1.62, 0); body.add(head);
for (const sx of [-0.06, 0.06]) {
  const eye = new THREE.Mesh(new THREE.SphereGeometry(0.018, 12, 8), eyeMat);
  eye.position.set(sx, 1.65, -0.155); body.add(eye);
}
const torso = new THREE.Mesh(new THREE.CapsuleGeometry(0.17, 0.32, 8, 16), shirt); torso.position.set(0, 1.18, 0); body.add(torso);
const BOB_HZ = 0.7, BOB_M = 0.025;                     // a slow, light idle bounce (head + torso only)
let bobAmp = 0;
function bob(t, active) {                             // amplitude eases in / out over ~0.4 s
  bobAmp += ((active ? 1 : 0) - bobAmp) * 0.08;
  body.position.y = bobAmp * BOB_M * Math.sin(2 * Math.PI * BOB_HZ * t);
  shadow.scale.setScalar(1 - 0.15 * bobAmp * Math.max(0, Math.sin(2 * Math.PI * BOB_HZ * t)));
}
// no legs: an upper body floating above its shadow (the tracker only knows the hands)
const shadow = new THREE.Mesh(new THREE.CircleGeometry(0.28, 32), new THREE.MeshBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.25, depthWrite: false }));
shadow.rotation.x = -Math.PI / 2; shadow.position.y = 0.005; avatar.add(shadow);
function limb(mat, r) { const m = new THREE.Mesh(new THREE.CapsuleGeometry(r, 1, 6, 12), mat); avatar.add(m); return m; }
function placeLimb(m, a, b) {
  const d = new THREE.Vector3().subVectors(b, a), L = d.length();
  m.position.copy(a).addScaledVector(d, 0.5);
  m.scale.set(1, Math.max(L, 0.01) / 1.0, 1);
  m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.normalize());
}
const arms = { R: [limb(shirt, 0.055), limb(skin, 0.045)], L: [limb(shirt, 0.055), limb(skin, 0.045)] };
const ARM_MESHES = [...arms.R, ...arms.L];
function armsMode() { return ($('armSel') || {}).value || 'hands'; }   // 'hands' (no IK) | 'ik' (two-bone arms)
const hands = { R: new THREE.Mesh(new THREE.SphereGeometry(0.05, 16, 12), skin), L: new THREE.Mesh(new THREE.SphereGeometry(0.05, 16, 12), skin) };
avatar.add(hands.R, hands.L);
const SHOULDER = { R: new THREE.Vector3(0.2, 1.42, 0), L: new THREE.Vector3(-0.2, 1.42, 0) };
const UPPER = 0.3, FORE = 0.29;
function ik(shoulder, target, side) {   // two-bone IK, elbow bent down and outward
  const d = new THREE.Vector3().subVectors(target, shoulder);
  const L = Math.min(d.length(), UPPER + FORE - 1e-3);
  d.setLength(L);
  const a = (UPPER * UPPER - FORE * FORE + L * L) / (2 * L), h = Math.sqrt(Math.max(0, UPPER * UPPER - a * a));
  const dir = d.clone().normalize();
  const pole = new THREE.Vector3(side * 0.6, -1, 0.3);
  const perp = pole.sub(dir.clone().multiplyScalar(pole.dot(dir))).normalize();
  const elbow = shoulder.clone().addScaledVector(dir, a).addScaledVector(perp, h);
  return { elbow, hand: shoulder.clone().add(d) };
}

// the shinai: handle, guard, bamboo blade, tip leather; built along +Y from the right hand
const sword = new THREE.Group(); avatar.add(sword);
const HANDLE = 0.27, BLADE = 0.83;
const handleM = new THREE.Mesh(new THREE.CylinderGeometry(0.018, 0.018, HANDLE, 16), new THREE.MeshStandardMaterial({ color: 0xf4f1e8 }));
handleM.position.y = HANDLE / 2 - 0.05; sword.add(handleM);
const tsuba = new THREE.Mesh(new THREE.CylinderGeometry(0.055, 0.055, 0.012, 24), new THREE.MeshStandardMaterial({ color: 0x222222 }));
tsuba.position.y = HANDLE - 0.05; sword.add(tsuba);
const blade = new THREE.Mesh(new THREE.CylinderGeometry(0.014, 0.019, BLADE, 16), new THREE.MeshStandardMaterial({ color: 0xd9b56a, roughness: 0.6 }));
blade.position.y = HANDLE - 0.05 + BLADE / 2; sword.add(blade);
const tipM = new THREE.Mesh(new THREE.SphereGeometry(0.02, 12, 8), new THREE.MeshStandardMaterial({ color: 0xf4f1e8 }));
tipM.position.y = HANDLE - 0.05 + BLADE; sword.add(tipM);
const TIP_LOCAL = new THREE.Vector3(0, HANDLE - 0.05 + BLADE, 0);
const ghost = sword.clone(true);                       // where the tracked hands really put the sword
ghost.traverse((o) => { if (o.isMesh) o.material = new THREE.MeshBasicMaterial({ color: 0x5fe0ff, transparent: true, opacity: 0.45, depthWrite: false, depthTest: false }); });
ghost.visible = false; avatar.add(ghost);
const trailGeo = new THREE.BufferGeometry(); const TRAIL_N = 24;
trailGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(TRAIL_N * 3), 3));
const trail = new THREE.Line(trailGeo, new THREE.LineBasicMaterial({ color: 0xffd060, transparent: true, opacity: 0.7 }));
avatar.add(trail);

const HAND_REST = new THREE.Vector3(0.06, 1.12, -0.24);                 // hands in the middle guard, close to the body
const Q_NEUTRAL = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0.6, -1).normalize());
const Q_M = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), Math.PI);  // camera -> avatar: 180 deg about z
const M_CAM_TO_AV = (v) => new THREE.Vector3(-v[0], -v[1], v[2]);

// The shown sword eases toward each new controller pose: lerp of the hand, slerp of the orientation, with time constant
// `ease` (s). The step is capped (EASE_V m/s, EASE_W rad/s), so a jump of the tracked pose (a re-lock, a wrong
// solve) becomes a quick glide instead of a teleport. 0 = off.
// (prompt 278) 4 m/s and 10 rad/s per frame (were 6 / 25: a 48 deg turn per frame passed; replay of s2ywij with
// 8 rad/s: turns > 20 deg/frame 48 -> 14, tip hops > 30 cm 41 -> 26, tip lag median 2.2 -> 2.3 cm; 10 keeps a fast
// real shoto cut (~13 rad/s) closer)
const EASE_V = 4, EASE_W = 10;
// (prompt 278) RE-ACQUISITION: after a dropout of REACQ_GAP s (fast cuts blur the tags out for ~0.2 s: session s2ywij,
// 35 dropouts), the shown sword was frozen and then jumped to the new pose in one frame (55-58 deg, tip 0.3-1.1 m).
// For REACQ_S s after the tag comes back it catches up at most REACQ_W rad/s and REACQ_V m/s: a fast swing over 3-4
// frames instead of a teleport; normal tracking keeps EASE_V / EASE_W. The easing keeps its last pose through a loss of
// up to EASE_KEEP s (it was dropped at once / after 0.5 s, and the sword then appeared at the new pose: up to 2 m hops).
const REACQ_GAP = 0.1, REACQ_S = 0.4, REACQ_V = 2, REACQ_W = 5, EASE_KEEP = 1.5;   // REACQ_S: at most; ends once caught up
function easePose(pose, t) {
  if (!pose) return null;                               // keep S.ease: the sword comes back from where it was shown
  const tau = parseFloat($('ease').value), e = S.ease;
  if (!e || t - e.t > EASE_KEEP || !(tau > 0)) { S.ease = { hand: pose.hand.clone(), q: pose.q.clone(), t }; return pose; }
  if (t - e.t > REACQ_GAP && !(S.reacqUntil > t)) S.reacqUntil = t + REACQ_S;   // back from a loss: catch up
  const tk = S.kfTune || {}, re = S.reacqUntil && t < S.reacqUntil;
  const VMAX = re ? (tk.reacqV || REACQ_V) : (tk.easeV || EASE_V), WMAX = re ? (tk.reacqW || REACQ_W) : (tk.easeW || EASE_W);
  const dt = Math.max(1e-3, t - e.t), a = re ? 1 : 1 - Math.exp(-dt / tau); e.t = t;   // re-acquiring: the caps decide
  const d = pose.hand.clone().sub(e.hand).multiplyScalar(a);
  if (d.length() > VMAX * dt) { d.setLength(VMAX * dt); S.easeCapped = (S.easeCapped || 0) + 1; }
  e.hand.add(d);
  const ang = e.q.angleTo(pose.q);
  let f = a;
  if (ang * a > WMAX * dt) { f = WMAX * dt / ang; S.easeCapped = (S.easeCapped || 0) + 1; }
  e.q.slerp(pose.q, Math.min(1, f));
  if (re && e.q.angleTo(pose.q) < 0.03 && e.hand.distanceTo(pose.hand) < 0.01) S.reacqUntil = 0;   // caught up
  return { ...pose, hand: e.hand.clone(), q: e.q.clone() };
}
// The neutral ORIENTATION (= the avatar's middle guard): by default fixed at "tag upright, facing the camera squarely"
// (OpenCV camera frame: tag x = camera x, tag y up = -camera y, tag z toward the camera = -camera z: 180 deg about x),
// so the start pose does not depend on how the tag / phone happened to be held when Auto-detect or N was pressed
// (session 20261206113437 was played 90 deg from such a neutral). N / Set neutral then set only the hand position.
// "As held" keeps the old behaviour. The IMU adds no offset (fused vs camera: 0.1 deg mean, gyro bias 0.4 deg/s).
const Q_UPRIGHT = new THREE.Quaternion(1, 0, 0, 0);
function scaleTurn(qRel, rg) {                          // the same axis, the angle x rg (capped at 175 deg); in place
  if (rg === 1) return qRel;
  if (qRel.w < 0) qRel.set(-qRel.x, -qRel.y, -qRel.z, -qRel.w);
  const half = Math.acos(Math.min(1, qRel.w)), sn = Math.sin(half);
  if (sn > 1e-6) {
    const ang = Math.min(2 * half * rg, 175 * Math.PI / 180), k = Math.sin(ang / 2) / sn;
    qRel.set(qRel.x * k, qRel.y * k, qRel.z * k, Math.cos(ang / 2));
  }
  return qRel;
}
const neutralNote = () => ($('neutralMode') && $('neutralMode').value === 'held' ? 'this pose = neutral'
  : S.profile ? `this position = neutral (N to set it again), the guard = the ${S.profile} held in the middle guard, pointing at the camera`
  : 'this position = neutral, the guard = tag upright facing the camera');
const neutralQ = () => (!$('neutralMode') || $('neutralMode').value !== 'held' || !S.neutral ? Q_UPRIGHT : S.neutral.q);
function controllerPose() {
  // camera-frame filtered pose -> avatar hand position + sword orientation, relative to the neutral pose
  const f = S.filt;
  if (!f.p) return null;
  if (!S.neutral) S.neutral = { p: f.p.slice(), q: f.q.clone(), auto: true };
  const gain = parseFloat($('gain').value);
  const dp = M_CAM_TO_AV(sub(f.p, S.neutral.p)).multiplyScalar(gain);
  const hand = HAND_REST.clone().add(dp);
  const qRel = f.q.clone().multiply(neutralQ().clone().invert());         // rotation since neutral, camera frame
  // ROTATION GAIN: the turn since neutral, scaled (same axis, angle x gain, capped at 175 deg). A cut's wind-up (the
  // blade up and back over the shoulder) needs the hilt turned 60-100 deg from the middle guard; turned that far, a
  // tag faces away from the camera and is lost (session 20261206115930: cuts from the right never got the blade behind
  // the shoulder, the gyro carried 45 % of those strokes and the sword snapped up to 32 deg on re-acquisition).
  scaleTurn(qRel, parseFloat($('rotGain') ? $('rotGain').value : 1) || 1);
  const qAv = Q_M.clone().multiply(qRel).multiply(Q_M.clone().invert()); // the same rotation in avatar axes
  const qSword = qAv.multiply(Q_NEUTRAL);
  return { hand, q: qSword };
}

// ---- colliders, the opponent and the event system
// (prompt 276) 0.6 m/s (was 1.0): a desk thrust's contact with the post is slow (session 8qa18o: 1 of 3 contacts
// missed the 1 m/s line on the page's smoothed tip speed); the record pages keep their own 1 m/s (play_record.js)
const HIT_SPEED = 0.6, DEBOUNCE = 0.4, BLADE_R = 0.019, CONTACT_TOL = 0.012;
function segSegDist(p1, p2, q1, q2) {           // closest distance between two 3-D segments (THREE.Vector3)
  const d1 = p2.clone().sub(p1), d2 = q2.clone().sub(q1), r = p1.clone().sub(q1);
  const a = d1.dot(d1), e = d2.dot(d2), f = d2.dot(r);
  let sP, tQ;
  if (a < 1e-12 && e < 1e-12) return { d: r.length(), at: p1.clone(), on: q1.clone() };
  if (a < 1e-12) { sP = 0; tQ = Math.min(1, Math.max(0, f / e)); }
  else {
    const c = d1.dot(r);
    if (e < 1e-12) { tQ = 0; sP = Math.min(1, Math.max(0, -c / a)); }
    else {
      const b = d1.dot(d2), den = a * e - b * b;
      sP = den > 1e-12 ? Math.min(1, Math.max(0, (b * f - c * e) / den)) : 0;
      tQ = (b * sP + f) / e;
      if (tQ < 0) { tQ = 0; sP = Math.min(1, Math.max(0, -c / a)); } else if (tQ > 1) { tQ = 1; sP = Math.min(1, Math.max(0, (b - c) / a)); }
    }
  }
  const cp = p1.clone().addScaledVector(d1, sP), cq = q1.clone().addScaledVector(d2, tQ);
  return { d: cp.distanceTo(cq), at: cp, on: cq };
}
function bladeOf(hand, q) {                     // the striking blade: tsuba -> tip
  const along = new THREE.Vector3(0, 1, 0).applyQuaternion(q);
  return { guard: hand.clone().addScaledVector(along, HANDLE - 0.05), tip: TIP_LOCAL.clone().applyQuaternion(q).add(hand) };
}

// The opponent: a red, translucent mirror of the avatar facing it OPP_D m away, standing still in the same middle guard.
// OPP_D (and the post) follow Controller > "Opponent / target distance": 1.55 m by default = EXTENSION distance (from
// the middle guard a thrust reaches the head with ~0.3 m of avatar hand travel = ~0.2 m of the real hand at gain 1.5,
// and the guard tip stays ~0.3 m short at rest); 1.8 m = the old LUNGE distance (the scripted demo / synthetic
// exchanges were made there and set it themselves).
let OPP_D = 1.55;
function setOppDistance(d) {
  if (!(d > 0.5 && d < 5)) return;
  OPP_D = d; opp.position.z = -d;
  POST.z = -d; post.position.z = -d;                    // (prompt 280) the post stands where the opponent stands
  if ($('oppDistVal')) $('oppDistVal').textContent = d.toFixed(2);
}
// (prompt 274 -> 280) the post and the opponent share ONE distance again (#oppDist). Its default is 1.35 m: from the
// guard a level blade reaches 1.29 m, so at 1.55 m (front face 1.42 m) a desk player needed a step (sessions 5nj7zp /
// xbwrby); 1.35 m puts the post's face at 1.22 m. Exchanges store their distance (meta.fencers.B.origin).
const POST_D_DEFAULT = 1.35;
const setPostDistance = (d) => { $('oppDist').value = d; setOppDistance(d); };
const opp = new THREE.Group(); opp.position.set(0, 0, -OPP_D); opp.rotation.y = Math.PI; opp.visible = false; scene.add(opp);
const oppMat = new THREE.MeshStandardMaterial({ color: 0xd83a3a, roughness: 0.7, transparent: true, opacity: 0.45, depthWrite: false,
                                               emissive: 0x20ff50, emissiveIntensity: 0 });
const oppBody = body.clone(true); oppBody.traverse((o) => { if (o.isMesh) o.material = oppMat; }); opp.add(oppBody);
const oppSword = sword.clone(true); opp.add(oppSword);
oppSword.traverse((o) => { if (o.isMesh && o.material.color && o.material.color.getHex() === 0xd9b56a) o.material = new THREE.MeshStandardMaterial({ color: 0xc8503c, roughness: 0.6 }); });
oppSword.position.copy(HAND_REST); oppSword.quaternion.copy(Q_NEUTRAL);
const oppHands = [];
for (const off of [HANDLE - 0.05 - 0.06, 0]) {
  const hnd = new THREE.Mesh(new THREE.SphereGeometry(0.05, 16, 12), oppMat);
  hnd.position.copy(HAND_REST).addScaledVector(new THREE.Vector3(0, 1, 0).applyQuaternion(Q_NEUTRAL), off); opp.add(hnd);
  oppHands.push(hnd);
}
function oppColliders() {
  opp.updateMatrixWorld(true);
  const W = (v) => opp.localToWorld(v.clone());
  const along = new THREE.Vector3(0, 1, 0).applyQuaternion(oppSword.quaternion);
  const guard = oppSword.position.clone().addScaledVector(along, HANDLE - 0.05);
  const tip = TIP_LOCAL.clone().applyQuaternion(oppSword.quaternion).add(oppSword.position);
  const hy = 0;                                  // the opponent stands still (no bob)
  return [
    { name: 'opponent_blade', kind: 'blade', a: W(guard), b: W(tip), r: BLADE_R },
    { name: 'opponent_head', kind: 'target', owner: 'opponent', part: 'head', a: W(new THREE.Vector3(0, 1.62 + hy, 0)), b: W(new THREE.Vector3(0, 1.62 + hy, 0)), r: 0.17 },
    { name: 'opponent_torso', kind: 'body', owner: 'opponent', part: 'torso', a: W(new THREE.Vector3(0, 1.02, 0)), b: W(new THREE.Vector3(0, 1.34, 0)), r: 0.17 },
  ];
}
// ---- blade momentum (prompt 238): both swords weigh SWORD_KG. At a blade-on-blade contact the impulse comes from the
// closing speed of the two contact points along the contact normal and each blade's EFFECTIVE mass there (a sword
// turning about the hands: I / r^2, light near the tip, heavy near the hilt; capped at 4 x m for the hands' hold),
// restitution KNOCK_E. Each blade is knocked by its velocity change: displacement dv * KNOCK_T, rising over
// KNOCK_TAU and coming back over its holder's recovery time (KNOCK_REC; a beaten blade is held aside instead).
// The grip soaks up V_GRIP of each blade's velocity change (light touches move nothing). A BLOCK stops an attack only
// if the attack's momentum toward it (m_eff x speed) is at most the block's: m_eff x (V_BRACE + its own speed into the
// attack): a fast cut breaks a still blade's weak (tip) part, the same block near the hilt or a parry moving into the
// cut stops it (prompt 240: a faster blade needs more momentum to be stopped).
const SWORD_KG = 1.4, SWORD_L = HANDLE - 0.05 + BLADE, KNOCK_E = 0.3, KNOCK_T = 0.12, KNOCK_TAU = 0.05, KNOCK_REC = 0.35, KNOCK_MAX = 0.3;
const V_GRIP = 0.5, V_BRACE = 1.5;
function effMass(r) { return Math.min(4 * SWORD_KG, SWORD_KG * SWORD_L * SWORD_L / 3 / Math.max(0.15, r) ** 2); }
function bladePoint(hand, q, s) {                      // the point at fraction s (0 = tsuba, 1 = tip) of the blade
  const bl = bladeOf(hand, q); return bl.guard.clone().lerp(bl.tip, s);
}
// v1 / v2: the contact points' velocities (m/s), r1 / r2: their distance from the hands (m), n: unit normal from 1 to 2
function bladeImpulse(v1, r1, v2, r2, n) {
  const vrel = v1.clone().sub(v2).dot(n);
  if (!(vrel > 0)) return null;                         // not closing: no impulse
  const m1 = effMass(r1), m2 = effMass(r2), J = (1 + KNOCK_E) * vrel / (1 / m1 + 1 / m2);
  const cap = (v) => (v.length() * KNOCK_T > KNOCK_MAX ? v.setLength(KNOCK_MAX / KNOCK_T) : v);
  return { J, vrel, m1, m2, dv1: cap(n.clone().multiplyScalar(-Math.max(0, J / m1 - V_GRIP))),
           dv2: cap(n.clone().multiplyScalar(Math.max(0, J / m2 - V_GRIP))) };
}
// does a block hold? vAtt / vDef: the attack's and the block's speeds toward each other along the normal (m/s)
function blockHolds(vAtt, rAtt, vDef, rDef) {
  const mA = effMass(rAtt), mD = effMass(rDef), pAtt = mA * Math.max(0, vAtt), cap = mD * (V_BRACE + Math.max(0, vDef));
  return { holds: pAtt <= cap, pAtt, cap, mA, mD };
}
function knockOf(dv, t0, rec = KNOCK_REC, hold = false) { return { d: dv.clone().multiplyScalar(KNOCK_T), t0, rec, hold }; }
function knockAt(k, t) {                               // the knock's displacement at time t (null when over)
  if (!k) return null;
  const dt = t - k.t0;
  if (dt < 0 || (!k.hold && dt > 6 * k.rec)) return null;
  return k.d.clone().multiplyScalar((1 - Math.exp(-dt / KNOCK_TAU)) * (k.hold ? 1 : Math.exp(-dt / k.rec)));
}
// ---- the shown sword (prompts 243-245): (1) the SPEED LIMITER: the wanted pose (tag / phone) is followed with the tip
// moving at most SWING_MAX (a faster swing lags behind it: `limited`); (2) that pose is collided (blades: a wall,
// bodies: swept) - so a cut meets a head at its full (capped) speed and scores; (3) after a block, the shown sword
// is pulled back toward where it may go by a critically damped SPRING (SPRING_W rad/s, tip <= SWING_MAX):
// `releasing` (the exchange engine scores nothing then: a snapped blade read as a 42 m/s hit). A ghost shows the
// real pose while limited / held / releasing. (Prompt 245: the spring had slowed a cut before the head, so it
// touched at < 1 m/s and scored nothing.)
const SPRING_W = 28, SWING_MAX = 12, RELEASE_V = 4;
const rotVecOf = (q) => { const w = Math.min(1, Math.abs(q.w)), s = Math.sqrt(1 - w * w), a = 2 * Math.acos(w), sg = q.w < 0 ? -1 : 1;
  return s < 1e-6 ? new THREE.Vector3() : new THREE.Vector3(q.x, q.y, q.z).multiplyScalar(sg * a / s); };
const quatOfVec = (v) => { const a = v.length(); return a < 1e-9 ? new THREE.Quaternion() : new THREE.Quaternion().setFromAxisAngle(v.clone().divideScalar(a), a); };
const tipOf = (p) => TIP_LOCAL.clone().applyQuaternion(p.q).add(p.hand);
const lerpP = (a, b, m) => ({ hand: a.hand.clone().lerp(b.hand, m), q: a.q.clone().slerp(b.q, m) });
// st: per-sword state; want: the wanted pose; collideFn(pose) -> the collided pose {hand, q, stuck}
function swordFollow(st, want, t, collideFn, penFn) {
  // (1) speed limiter
  const ll = st.limLast, dtl = ll ? t - ll.t : 0;
  let lim = { hand: want.hand.clone(), q: want.q.clone() }, limited = false;
  if (ll && dtl > 0 && dtl < 0.5) {
    const d = tipOf(ll).distanceTo(tipOf(want)), cap = SWING_MAX * dtl;
    if (d > cap) { lim = lerpP(ll, want, cap / d); limited = true; }
  }
  st.limLast = { hand: lim.hand.clone(), q: lim.q.clone(), t };
  // (2) collision
  let raw = collideFn(lim);
  // (3) the spring after a block
  const last = st.lastOut, dt = last ? Math.min(0.05, t - last.t) : 0;
  // (prompt 254) a HELD blade moves at most SWING_MAX too: when the hold lets part of the wanted motion through (the
  // other blade slid away, a contact ended) the held pose jumped in one frame (session 20261209024934_r9lyaw, 17.62 s:
  // the tip 45 cm = 32 m/s). It catches up at the limit, along a path that does not pass through anything (else it waits)
  if (raw.stuck && last && dt > 0) {
    const step = Math.max(tipOf(raw).distanceTo(tipOf(last)), raw.hand.distanceTo(last.hand)), cap = SWING_MAX * dt;
    if (step > cap) {
      const p = lerpP(last, raw, cap / step), still = { hand: last.hand.clone(), q: last.q.clone() };
      if (!penFn || !penFn(p)) { raw = { ...raw, ...p }; limited = true; }
      else if (!penFn(still)) { raw = { ...raw, ...still }; limited = true; }
    }
  }
  const fresh = () => { st.lastOut = { hand: raw.hand.clone(), q: raw.q.clone(), t, v: new THREE.Vector3(), w: new THREE.Vector3(), stuck: !!raw.stuck }; };
  const out = (p, extra) => ({ ...p, stuck: !!raw.stuck, limited, ...extra });
  if (raw.stuck || !last || dt <= 0) { st.springOn = !!raw.stuck; fresh(); return out(raw, {}); }
  if (last.stuck) st.springOn = true;                  // just let go of a block: spring toward the free pose
  if (!st.springOn) { fresh(); return out(raw, {}); }
  // (prompt 284) SUB-STEPPED: one explicit step per frame is unstable once SPRING_W x dt > ~1 (a 50 ms frame: 1.4).
  // The spring then overshot every frame, a limit cycle held at the SWING_MAX cap (exchange nf3htx, tempo 5, 29.3-30.5 s:
  // the shown tip swung +-30 cm about a still tracked blade, 41 steps > 30 cm). Steps of SPRING_W x h <= 0.25 are stable.
  const W = SPRING_W, v = last.v.clone(), w = last.w.clone();
  let hand = last.hand.clone(), q = last.q.clone();
  const nSub = Math.max(1, Math.ceil(W * dt / 0.25)), h = dt / nSub;
  for (let i = 0; i < nSub; i++) {
    v.add(raw.hand.clone().sub(hand).multiplyScalar(W * W).sub(v.clone().multiplyScalar(2 * W)).multiplyScalar(h));
    w.add(rotVecOf(raw.q.clone().multiply(q.clone().invert())).multiplyScalar(W * W).sub(w.clone().multiplyScalar(2 * W)).multiplyScalar(h));
    hand.addScaledVector(v, h); q = quatOfVec(w.clone().multiplyScalar(h)).multiply(q).normalize();
  }
  // (prompt 279) the way back after a release moves the tip at most RELEASE_V (was SWING_MAX 12 m/s: ~50 cm per frame,
  // a snap); the exchange engine scores nothing while releasing, so this only changes how it looks
  const step = tipOf({ hand, q }).distanceTo(tipOf(last)), cap = ((S.kfTune && S.kfTune.releaseV) || st.releaseV || SWING_MAX) * dt;   // sandbox: RELEASE_V; record page: SWING_MAX (prompt 245)
  if (step > cap) { const k = cap / step; hand = last.hand.clone().lerp(hand, k); q = last.q.clone().slerp(q, k); v.multiplyScalar(k); w.multiplyScalar(k); }
  if (tipOf({ hand, q }).distanceTo(tipOf(raw)) < 0.01 && hand.distanceTo(raw.hand) < 0.01) { st.springOn = false; fresh(); return out(raw, {}); }
  // (prompt 279) the way back would cut THROUGH a body / the post (the hands swept past it, the tracked sword is on
  // the far side): go straight to the tracked pose instead of drawing the blade inside it
  if (penFn && penFn({ hand, q })) { st.springOn = false; fresh(); return out(raw, {}); }
  st.lastOut = { hand, q, t, v, w, stuck: false };
  return { hand: hand.clone(), q: q.clone(), stuck: false, releasing: true, limited };
}
function colliders() {
  if (opp.visible) return oppColliders();              // the mirror opponent, or the robot (the same opponent, prompt 300)
  return [{ name: 'post', kind: 'target', owner: 'post', part: 'post', a: new THREE.Vector3(POST.x, 0, POST.z),
            b: new THREE.Vector3(POST.x, POST.h, POST.z), r: POST.r, hands: true }];
}
function contactOf(hand, q, cols, tol = 0) {      // the collider the blade touches (closest), or null
  const bl = bladeOf(hand, q);
  let best = null;
  for (const c of cols) {
    const d = segSegDist(bl.guard, bl.tip, c.a, c.b);
    const gap = d.d - c.r - BLADE_R;
    const handsIn = c.hands && hand.y < POST.h && Math.hypot(hand.x - POST.x, hand.z - POST.z) < POST.r + 0.05;
    if ((gap < tol || handsIn) && (!best || gap < best.gap)) best = { c, gap, at: d.at, on: d.on };
  }
  return best;
}

// Events: {type: 'parry' | 'hit', t, ...}. Listeners give the feedback; the recording stores every frame's events.
const bus = { listeners: {}, on(type, fn) { (this.listeners[type] = this.listeners[type] || []).push(fn); },
              emit(ev) { S.events.push(ev); S.frameEvents.push(ev); (this.listeners[ev.type] || []).forEach((f) => f(ev)); (this.listeners['*'] || []).forEach((f) => f(ev)); } };
S.events = []; S.frameEvents = []; S.hits = 0; S.parries = 0;
const touching = {}, lastEvent = {};
function tipSpeed() {
  const n = S.tipTrail.length;
  return n > 2 ? S.tipTrail[n - 1].p.distanceTo(S.tipTrail[n - 3].p) / Math.max(1e-3, S.tipTrail[n - 1].t - S.tipTrail[n - 3].t) : 0;
}
// A THRUST lands when the blade touches tip-first (the contact within THRUST_TIP of the tip) and the tracked tip
// pushes on through the target along the blade by THRUST_PUSH: the player drives the point in. A thrust is slow at
// the tip (it moves only as fast as the hands, a cut swings it on the blade's lever), so the speed rule missed it:
// session 20261206114108 had 18 contacts with the post and 4 hits; the thrust rule makes it 13 (the other 5 grazes).
// It can land a few frames after the first touch, once per contact.
const THRUST_TIP = 0.12, THRUST_PUSH = 0.04;
function thrustLands(shown, tracked, ct) {
  if (!tracked) return null;
  const bl = bladeOf(shown.hand, shown.q), dir = bl.tip.clone().sub(bl.guard).normalize();
  if (ct.at.distanceTo(bl.tip) > THRUST_TIP) return null;
  const push = TIP_LOCAL.clone().applyQuaternion(tracked.q).add(tracked.hand).sub(bl.tip).dot(dir);
  return push >= THRUST_PUSH ? push : null;
}
const scored = {};
// What kind of hit, and how hard: a thrust (the thrust rule), else a cut named by the tip's direction in the
// frontal plane (avatar frame: x right, y up) over the last 0.15 s. The rating uses the PEAK tip speed of the last
// 0.3 s (the approach; a blade at the surface has already slowed), on separate scales: a thrust's tip moves as fast
// as the hands, a cut's on the blade's lever.
const RATE = { thrust: [0.6, 1.4], cut: [2.0, 4.5] };              // m/s: below [0] weak, from [1] strong
function recentTip(win) {
  const tr = S.tipTrail, n = tr.length; if (n < 2) return { peak: 0, dir: null };
  const tEnd = tr[n - 1].t; let peak = 0, i0 = n - 1;
  for (let i = n - 1; i > 0 && tEnd - tr[i].t < win; i--) {
    peak = Math.max(peak, tr[i].p.distanceTo(tr[i - 1].p) / Math.max(1e-3, tr[i].t - tr[i - 1].t)); i0 = i - 1;
  }
  let j = n - 1; while (j > 0 && tEnd - tr[j - 1].t < 0.15) j--;
  const k = Math.min(j, n - 2), turn = tr[k].q && tr[n - 1].q ? 2 * Math.acos(Math.min(1, Math.abs(tr[n - 1].q.dot(tr[k].q)))) * 180 / Math.PI : 180;
  return { peak: Math.min(SWING_MAX, peak), dir: tr[n - 1].p.clone().sub(tr[k].p), turn };   // capped (prompt 244)
}
function hitKind(isThrust, shown) {
  if (isThrust) return 'thrust';
  const { dir: d, turn } = recentTip(0.3);
  if (!d || d.length() < 1e-4) return 'cut';
  if (shown && turn < 20) {                             // the blade barely turning, the tip going along it: a (fast) thrust
    const bl = bladeOf(shown.hand, shown.q);
    if (Math.abs(d.clone().normalize().dot(bl.tip.clone().sub(bl.guard).normalize())) > 0.6) return 'thrust';
  }
  const down = -d.y, side = Math.abs(d.x), th = Math.atan2(down, side) * 180 / Math.PI;
  if (th > 60) return 'vertical cut';
  if (th > 20) return 'diagonal cut';
  if (th > -20) return 'horizontal cut';
  return 'rising cut';
}
function hitRating(kind, speed) {
  const [lo, hi] = RATE[kind === 'thrust' ? 'thrust' : 'cut'];
  return speed >= hi ? 'strong' : speed >= lo ? 'sufficient' : 'weak';
}
function detectEvents(shown, t, tracked) {
  // judged on the SHOWN sword: a strike stopped by the opponent's shinai cannot reach the body behind it
  const cols = colliders(), speed = Math.min(SWING_MAX, tipSpeed()), now = {};   // the speed limiter caps it (prompt 244)
  for (const c of cols) {
    const ct = contactOf(shown.hand, shown.q, [c], CONTACT_TOL);
    if (!ct) continue;
    now[c.name] = true;
    const fresh = !touching[c.name];
    if (fresh) scored[c.name] = false;
    const at = ct.at.toArray().map((v) => Math.round(v * 1000) / 1000);
    if (c.kind === 'blade') {
      if (fresh && t - (lastEvent[c.name] || -1e9) >= DEBOUNCE) {
        // the still mirror opponent never attacks: a fast SIDEWAYS knock on its blade is a BEAT, any other touch a BUMP
        // (the same rule as the exchange recorder, play_record.js)
        const tr = S.tipTrail, n = tr.length;
        const dv = n > 2 ? tr[n - 1].p.clone().sub(tr[n - 3].p) : null;
        const lateral = dv && dv.length() > 1e-6 ? Math.abs(dv.x) / dv.length() : 0;
        const kind = speed >= 1.0 && lateral >= 0.6 ? 'beat' : 'bump';
        // momentum: the player's contact point (its velocity from the tip's, scaled along the blade) against the still
        // opponent blade
        const bl = bladeOf(shown.hand, shown.q), len = bl.tip.distanceTo(bl.guard);
        const s1 = Math.min(1, Math.max(0, ct.at.distanceTo(bl.guard) / len)), r1 = shown.hand.distanceTo(ct.at);
        const vTip = n > 2 ? tr[n - 1].p.clone().sub(tr[n - 3].p).divideScalar(Math.max(1e-3, tr[n - 1].t - tr[n - 3].t)) : new THREE.Vector3();
        const rTip = shown.hand.distanceTo(bl.tip), v1 = vTip.multiplyScalar(Math.min(1, r1 / Math.max(0.1, rTip)));
        const nrm = ct.on.clone().sub(ct.at); if (nrm.lengthSq() < 1e-10) nrm.copy(v1); nrm.normalize();
        const r2 = Math.min(SWORD_L, ct.on.distanceTo(c.a) + HANDLE - 0.05);   // the opponent blade: from its hands to the contact
        const imp = bladeImpulse(v1, r1, new THREE.Vector3(), r2, nrm);
        let knock = null;
        if (imp) {
          S.knock = knockOf(imp.dv1, t);                                   // the player's shown sword bounces
          S.oppKnock = knockOf(imp.dv2, t, kind === 'beat' ? 0.6 : KNOCK_REC);   // the opponent's blade is knocked
          knock = { impulse_Ns: Math.round(imp.J * 100) / 100, own_cm: Math.round(imp.dv1.length() * KNOCK_T * 1000) / 10, other_cm: Math.round(imp.dv2.length() * KNOCK_T * 1000) / 10 };
        }
        lastEvent[c.name] = t; bus.emit({ type: 'parry', kind, t, with: c.name, speed_mps: Math.round(speed * 100) / 100, lateral: Math.round(lateral * 100) / 100, at, ...(knock ? { knock } : {}) });
      }
      continue;
    }
    if (c.kind !== 'target') continue;                   // the opponent's torso stops the blade but does not score: only the head (and the post)
    if (scored[c.name] || t - (lastEvent[c.name] || -1e9) < DEBOUNCE) continue;
    const push = fresh && speed > HIT_SPEED ? null : thrustLands(shown, tracked, ct);
    if ((fresh && speed > HIT_SPEED) || push !== null) {
      scored[c.name] = true; lastEvent[c.name] = t;
      const peak = recentTip(0.3).peak, name = hitKind(push !== null, shown);
      bus.emit({ type: 'hit', t, target: c.owner, part: c.part, kind: push !== null ? 'thrust' : 'strike', name,
                 rating: hitRating(name, peak), peak_mps: Math.round(peak * 100) / 100,
                 speed_mps: Math.round(speed * 100) / 100, ...(push !== null ? { push_m: Math.round(push * 1000) / 1000 } : {}), at });
    }
  }
  for (const k of Object.keys(touching)) touching[k] = !!now[k];
  for (const k of Object.keys(now)) touching[k] = true;
}

// feedback
let glowUntil = 0, sparkUntil = 0;
const spark = new THREE.Mesh(new THREE.SphereGeometry(0.06, 16, 12), new THREE.MeshBasicMaterial({ color: 0xffe066, transparent: true, opacity: 0, depthTest: false }));
scene.add(spark);
function vignette(cls) {                              // 'on hit' / 'on parry': fade that layer's opacity (compositor only)
  const el = $(/hit/.test(cls) ? 'flashHit' : 'flashParry');
  if (el && el.animate) el.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 250, easing: 'ease-out' });
}
bus.on('hit', (ev) => { S.hits++; glowUntil = ev.t + 0.25; vignette('on hit'); hitPopup(ev); });
const popups = [];
function hitPopup(ev) {
  if (S.modeHook) return;                                // the sandbox only (the exchange modes have their own events)
  const el = document.createElement('div');
  el.className = 'hitPop ' + (ev.rating || 'sufficient');
  const what = ev.name ? ev.name[0].toUpperCase() + ev.name.slice(1) : 'Hit';
  el.innerHTML = `${what} &middot; ${ev.part}<small>${ev.rating || ''} &middot; ${(ev.peak_mps ?? ev.speed_mps).toFixed(1)} m/s</small>`;
  $('main').appendChild(el);
  popups.push({ el, at: new THREE.Vector3(...ev.at), t0: performance.now() / 1000 });
  while (popups.length > 4) popups.shift().el.remove();
}
function updatePopups(now) {
  const W = $('scene').clientWidth, H = $('scene').clientHeight;
  for (let i = popups.length - 1; i >= 0; i--) {
    const p = popups[i], age = now - p.t0;
    if (age > 2.2) { p.el.remove(); popups.splice(i, 1); continue; }
    const v = p.at.clone().project(camera);
    if (v.z > 1) { p.el.style.display = 'none'; continue; }              // behind the camera
    p.el.style.display = '';                          // transform only: no layout per frame
    p.el.style.transform = `translate(${((v.x + 1) / 2 * W).toFixed(1)}px, ${((1 - v.y) / 2 * H - 8 - age * 30).toFixed(1)}px) translate(-50%, -100%)`;
    p.el.style.opacity = String(Math.min(1, 2.5 * (2.2 - age)));
  }
}
bus.on('parry', (ev) => {                              // blade on blade: a beat flashes + names itself, a bump only sparks
  sparkUntil = ev.t + 0.3; spark.position.fromArray(ev.at);
  if (ev.kind === 'beat') { S.beats = (S.beats || 0) + 1; vignette('on parry'); hitPopup({ ...ev, name: 'beat', part: 'blade', rating: ev.speed_mps >= 3 ? 'strong' : 'sufficient', peak_mps: ev.speed_mps }); }
  else S.bumps = (S.bumps || 0) + 1;
  S.parries++;
});
S.bus = bus;
function updateFlash(now) {
  const g = Math.max(0, (glowUntil - now) / 0.25) * 0.9;
  postMat.emissiveIntensity = g; oppMat.emissiveIntensity = g;
  const k = Math.max(0, (sparkUntil - now) / 0.3);
  spark.material.opacity = k; spark.scale.setScalar(1 + 2 * (1 - k));
}
function checkHit() { /* replaced by detectEvents (kept for old test hooks) */ }
S.debug = { checkHit, THREE, get collide() { return collide; }, get updateAvatar() { return updateAvatar; },
            get penetrates() { return penetrates; }, get detectEvents() { return detectEvents; }, opp };   // for tests

// ---- collision: the shown sword stops at any collider (post, the opponent's shinai, head, torso) and slides along it;
// a ghost shows the tracked pose. Between the last free pose and the tracked one, the furthest point without
// penetration is kept (bisection).
let freePose = null;
function penetrates(hand, q) { return !!contactOf(hand, q, colliders()); }
const SWEEP_N = 12, RELEASE_S = 0.5;          // a held sword lets go once the tracked one has been clear this long
// (prompt 279) the training post lets go sooner: held 0.46-0.85 s in session zt83ne while the ghost (the tracked
// sword) moved on, 5-159 cm away at the release, which then snapped back (the rendered blade looked less stable than
// the ghost). The mirror opponent's body keeps RELEASE_S.
const RELEASE_POST_S = 0.25;
let clearSince = null;
function firstBlocked(from, to) {                 // the first sample along from -> to that penetrates (fraction), or null
  for (let k = 1; k <= SWEEP_N; k++) {
    const m = k / SWEEP_N;
    if (penetrates(from.hand.clone().lerp(to.hand, m), from.q.clone().slerp(to.q, m))) return m;
  }
  return null;
}
const wall = { crossed: false, sep: null, inside: false, last: null };
function sandboxWall(pose) {                          // which side of the opponent's blade the TRACKED blade is on
  const c = opp.visible ? oppColliders().find((x) => x.kind === 'blade') : null;
  if (!c) { wall.crossed = false; wall.sep = null; return; }
  const bl = bladeOf(pose.hand, pose.q), d = segSegDist(bl.guard, bl.tip, c.a, c.b), sep = d.at.clone().sub(d.on);
  if (d.d - c.r - BLADE_R >= 0) {
    if (wall.sep && sep.dot(wall.sep) < 0) {
      let through = wall.inside;
      if (!through && wall.last) for (let k = 1; k < SWEEP_N && !through; k++) {
        const u = k / SWEEP_N; through = !!contactOf(wall.last.hand.clone().lerp(pose.hand, u), wall.last.q.clone().slerp(pose.q, u), [c]);
      }
      if (through) wall.crossed = !wall.crossed;
    }
    wall.sep = sep; wall.inside = false;
  } else wall.inside = true;
  wall.last = { hand: pose.hand.clone(), q: pose.q.clone() };
}
const sandboxSpring = { releaseV: RELEASE_V };   // (prompt 279) the sandbox's way back after a release
function pushOutPose(p0) {                                // the smallest move of the hands that clears the colliders
  const hand = p0.hand.clone(), q = p0.q.clone();
  for (let k = 0; k < 8; k++) {
    const ct = contactOf(hand, q, colliders()); if (!ct) return { hand, q };
    const n = ct.at.clone().sub(ct.on);
    if (n.lengthSq() < 1e-10) n.set(0, 0, 1);
    hand.addScaledVector(n.normalize(), Math.max(0.005, -ct.gap + 0.003));   // the post's hands rule: gap may be > 0
  }
  const out = new THREE.Vector3(0, 0, 1);                  // last resort: the hands back toward the player
  for (let k = 0; k < 60 && penetrates(hand, q); k++) hand.addScaledVector(out, 0.02);
  return { hand, q };
}
function collide(pose, t = performance.now() / 1000) {
  // Fast swings cross a thin shinai between two frames: the MOTION from the last shown pose is checked too, so a
  // blade that ends up beyond the opponent's shinai (touching nothing) is still stopped at it. Once the tracked blade
  // has been clear of everything for RELEASE_S, the held sword snaps back to it (the player has gone round).
  // (prompt 242) the opponent's blade is a WALL: no timed release; the shown sword stays on its side while the tracked
  // one went THROUGH the blade (wall.crossed), it goes on only around it (past its tip / hilt)
  sandboxWall(pose);
  // (prompt 249) the opponent's blade moved INTO the held pose (a knock): it pushes it aside by the overlap
  if (freePose && penetrates(freePose.hand, freePose.q)) freePose = pushOutPose(freePose);
  if (!penetrates(pose.hand, pose.q)) {
    if (clearSince === null) clearSince = t;
    const relS = opp.visible ? RELEASE_S : RELEASE_POST_S;
    const m = freePose && (t - clearSince < relS || wall.crossed) ? firstBlocked(freePose, pose) : null;   // the sweep (bodies / post: timed release; the blade: the wall)
    if (m === null) { wall.crossed = false; freePose = { hand: pose.hand.clone(), q: pose.q.clone() }; return { ...pose, stuck: false }; }
    let lo = m - 1 / SWEEP_N, hi = m;
    for (let k = 0; k < 10; k++) {
      const mid = (lo + hi) / 2;
      if (penetrates(freePose.hand.clone().lerp(pose.hand, mid), freePose.q.clone().slerp(pose.q, mid))) hi = mid; else lo = mid;
    }
    const shown = { hand: freePose.hand.clone().lerp(pose.hand, lo), q: freePose.q.clone().slerp(pose.q, lo), stuck: true };
    const ct = contactOf(freePose.hand.clone().lerp(pose.hand, hi), freePose.q.clone().slerp(pose.q, hi), colliders());
    if (!(ct && ct.c.kind === 'blade')) freePose = { hand: shown.hand.clone(), q: shown.q.clone() };
    return shown;
  }
  clearSince = null;
  if (!freePose) { freePose = pushOutPose(pose); return { hand: freePose.hand.clone(), q: freePose.q.clone(), stuck: true }; }
  let lo = 0, hi = 1;                                               // lo = free, hi = penetrating
  for (let k = 0; k < 12; k++) {
    const m = (lo + hi) / 2;
    const hnd = freePose.hand.clone().lerp(pose.hand, m), q = freePose.q.clone().slerp(pose.q, m);
    if (penetrates(hnd, q)) hi = m; else lo = m;
  }
  const shown = { hand: freePose.hand.clone().lerp(pose.hand, lo), q: freePose.q.clone().slerp(pose.q, lo), stuck: true };
  // Bodies and the post: the next frame starts from here, so the blade slides along the surface. The opponent's
  // shinai BINDS: the anchor stays at the last pose before contact, so the blade cannot slide off past its tip
  // while the tracked blade is still through it.
  const ct = contactOf(pose.hand, pose.q, colliders());
  if (!(ct && ct.c.kind === 'blade')) freePose = { hand: shown.hand.clone(), q: shown.q.clone() };
  return shown;
}
function updateAvatar(tracked, t) {
  if (!tracked) return;
  const pose = swordFollow(sandboxSpring, tracked, t, (p) => collide(p, t), (p) => penetrates(p.hand, p.q));
  const kn = knockAt(S.knock, t);                     // momentum: a knock from the last blade contact (prompt 238)
  if (kn) pose.hand = pose.hand.clone().add(kn);
  S.stuck = pose.stuck;
  // the ghost: the real (tracked) sword while the shown one is held by a blade / body, springs after it, or is
  // speed-limited (prompts 243, 244)
  const away = tipOf(tracked).distanceTo(tipOf(pose)) > 0.02;
  ghost.visible = away && !!(pose.stuck || pose.releasing || pose.limited);
  if (ghost.visible) { ghost.position.copy(tracked.hand); ghost.quaternion.copy(tracked.q); }
  sword.position.copy(pose.hand);
  sword.quaternion.copy(pose.q);
  // both hands on the handle (it runs from -0.05 to HANDLE - 0.05 along the sword): the right (lead) hand just below
  // the tsuba, the left near the pommel
  const along = new THREE.Vector3(0, 1, 0).applyQuaternion(pose.q);
  const handR = pose.hand.clone().addScaledVector(along, HANDLE - 0.05 - 0.06);
  const handL = pose.hand.clone().addScaledVector(along, 0.0);
  const withArms = armsMode() === 'ik';
  for (const m of ARM_MESHES) m.visible = withArms;
  for (const [side, target, s] of [['R', handR, 1], ['L', handL, -1]]) {
    if (!withArms) { hands[side].position.copy(target); continue; }     // hands only: on the hilt, no IK
    const sh = SHOULDER[side].clone();                                 // fixed shoulders: the arms do not bob
    const r = ik(sh, target, s);
    placeLimb(arms[side][0], sh, r.elbow);
    placeLimb(arms[side][1], r.elbow, r.hand);
    hands[side].position.copy(r.hand);
  }
  const tip = TIP_LOCAL.clone().applyQuaternion(tracked.q).add(tracked.hand);   // the real (tracked) tip
  S.tipShown = TIP_LOCAL.clone().applyQuaternion(pose.q).add(pose.hand);
  S.tipTrail.push({ t, p: tip, q: tracked.q.clone() });
  detectEvents(pose, t, tracked);
  while (S.tipTrail.length > TRAIL_N) S.tipTrail.shift();
  const arr = trailGeo.attributes.position.array;
  for (let i = 0; i < TRAIL_N; i++) {
    const e = S.tipTrail[Math.max(0, S.tipTrail.length - TRAIL_N + i)] || S.tipTrail[0];
    arr[3 * i] = e.p.x; arr[3 * i + 1] = e.p.y; arr[3 * i + 2] = e.p.z;
  }
  trailGeo.attributes.position.needsUpdate = true;
  return tip;
}

function resize() {
  const w = $('main').clientWidth, h = $('main').clientHeight;
  renderer.setSize(w, h); camera.aspect = w / h; camera.updateProjectionMatrix();
}
window.addEventListener('resize', resize); resize();

// ------------------------------------------------------------------------------------------------ camera
// (prompt 262) the camera list: a Rescan button (asks for camera access once so the browser gives every device's
// name: Firefox lists one nameless placeholder before that), a name search ("3D", "stereo", "HD"...), re-listing when
// a camera is plugged in or out, and picking stereo side-by-side mode + a full-frame resolution for the stereo camera
const STEREO_RE = /3D USB|stereo|sbs|side.?by.?side|ELP|dual/i;
const isStereoLabel = (lab) => STEREO_RE.test(lab || '');
async function listCameras(probe = false) {
  if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) {
    msg('camMsg', 'this browser has no camera API (use https or localhost)', 'err'); return [];
  }
  let devs = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput');
  // no names / ids yet = no permission: open any camera for a moment to unlock the full list
  if (probe && !S.stream && devs.every((d) => !d.label || !d.deviceId)) {
    try {
      const st = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      st.getTracks().forEach((t) => t.stop());
      devs = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput');
    } catch (e) { msg('camMsg', `camera access: ${e.name}: ${e.message}`, 'err'); }
  }
  S.camDevs = devs;
  const sel = $('camSel'), prev = sel.value || localStorage.getItem('play.cam') || '';
  const q = ($('camFind') && $('camFind').value.trim()) || '';
  const shown = q ? devs.filter((d) => (d.label || '').toLowerCase().includes(q.toLowerCase())) : devs;
  sel.innerHTML = '';
  (shown.length ? shown : devs).forEach((d) => {
    const o = document.createElement('option'); o.value = d.deviceId;
    o.textContent = (d.label || `camera ${devs.indexOf(d) + 1}`) + (isStereoLabel(d.label) ? '  [stereo]' : '');
    sel.appendChild(o);
  });
  if (!devs.length) {
    const o = document.createElement('option'); o.value = ''; o.textContent = '(no camera found: plug it in, then Rescan)'; sel.appendChild(o);
  }
  if (q && shown.length) sel.value = shown[0].deviceId;
  else if (devs.some((d) => d.deviceId === prev)) sel.value = prev;
  const named = devs.filter((d) => d.label).length;
  if ($('camCount')) $('camCount').textContent = !devs.length ? 'no cameras' : named ? `${devs.length} camera${devs.length > 1 ? 's' : ''}`
    + (devs.some((d) => isStereoLabel(d.label)) ? ' (stereo found)' : '') + (q && !shown.length ? `, none named "${q}"` : '')
    : `${devs.length} (names hidden until camera access: press Rescan)`;
  camPicked(false);
  return devs;
}
// a camera was chosen: stereo by its name -> side-by-side mode and a full-frame size (a 16:9 request on the 8:3
// stereo frame is cropped by the browser, cutting off half of each eye); remembers the mode per device
function camPicked(user) {
  const sel = $('camSel'), id = sel.value, lab = (sel.selectedOptions[0] || {}).textContent || '';
  let mode = null;
  try { mode = localStorage.getItem('play.camMode.' + id); } catch (e) { /* ignore */ }
  if (!mode && isStereoLabel(lab)) mode = 'sbs';
  if (!mode && user) mode = 'mono';
  if (!mode) return;
  const was = $('modeSel').value;
  $('modeSel').value = mode;
  const sbsRes = ['1280x480', '1600x600', '2560x720', '3200x1200'];
  if (mode === 'sbs' && !sbsRes.includes($('resSel').value)) $('resSel').value = '2560x720';
  if (mode === 'mono' && sbsRes.includes($('resSel').value)) $('resSel').value = '1280x720';
  if (was !== mode) $('modeSel').dispatchEvent(new Event('change'));
  saveSettings();
}
if (navigator.mediaDevices && 'ondevicechange' in navigator.mediaDevices) {
  navigator.mediaDevices.addEventListener('devicechange', () => listCameras().catch(() => {}));
}

// ---- camera exposure: the MediaStream track's exposure controls where the browser exposes them (Chrome / Edge / Android:
// exposureMode, exposureTime or exposureCompensation; Firefox has none). "Expose for the tag" steers the exposure
// from the tag's own brightness (S.tagLight: its darkest and brightest 5 %): an emissive phone screen or a lamp-lit
// print in a dark room is otherwise over-exposed by the camera's auto exposure, which meters the whole dark frame.
function setupExposure() {
  const tr = S.stream && S.stream.getVideoTracks()[0];
  const caps = tr && tr.getCapabilities ? tr.getCapabilities() : {};
  const modes = caps.exposureMode || [], kind = caps.exposureTime && modes.includes('manual') ? 'exposureTime'
    : caps.exposureCompensation ? 'exposureCompensation' : null;
  S.exp = kind ? { tr, kind, range: caps[kind], manual: modes.includes('manual') } : null;
  $('expBox').style.display = kind ? '' : 'none';
  $('expNote').innerHTML = kind ? '' : 'This browser does not expose the camera\'s exposure (Firefox); Chrome / Edge show the controls ' +
    'here. On Linux: <code>v4l2-ctl -d /dev/video0 -c auto_exposure=1 -c exposure_time_absolute=80</code>. With a phone tag: ' +
    'dim the phone page (its gear menu).';
  if (!kind) return;
  const r = S.exp.range, el = $('expVal'), cur = tr.getSettings()[kind];
  el.min = r.min; el.max = r.max; el.step = r.step || (r.max - r.min) / 100; el.value = cur !== undefined ? cur : (r.min + r.max) / 2;
  $('expValTxt').textContent = el.value;
  try { $('expMode').value = localStorage.getItem('play.expMode') || 'auto'; } catch (e) { /* ignore */ }
  applyExposure();
}
async function applyExposure() {
  if (!S.exp) return;
  const mode = $('expMode').value, c = {};
  // LOCK: take the value the camera's auto exposure is using right now and hold it (no more hunting as the tag,
  // the screen glow or the room changes the metering)
  if (mode === 'lock' && !S.exp.locked) {
    const cur = S.exp.tr.getSettings()[S.exp.kind];
    if (typeof cur === 'number') $('expVal').value = cur;
    S.exp.locked = true;
  }
  if (mode !== 'lock') S.exp.locked = false;
  const v = parseFloat($('expVal').value);
  try { localStorage.setItem('play.expMode', mode); } catch (e) { /* ignore */ }
  if (S.exp.kind === 'exposureTime') {
    c.exposureMode = mode === 'auto' ? 'continuous' : 'manual';
    if (mode !== 'auto') c.exposureTime = v;
  } else c.exposureCompensation = mode === 'auto' ? 0 : v;
  try { await S.exp.tr.applyConstraints({ advanced: [c] }); $('expValTxt').textContent = mode === 'auto' ? 'auto' : v; }
  catch (e) { $('expNote').textContent = 'exposure: ' + e.message; }
}
setInterval(() => {                                    // "Expose for the tag": black cells < 60, whites not clipped
  if (!S.exp || $('expMode').value !== 'tag' || !S.tagLight || performance.now() / 1000 - S.tagLight.t > 0.5) return;
  const { p5, p95 } = S.tagLight, el = $('expVal'), r = S.exp.range;
  let v = parseFloat(el.value);
  const span = r.max - r.min, mult = S.exp.kind === 'exposureTime';
  if (p95 >= 250 || p5 > 70) v = mult ? v * 0.8 : v - span * 0.05;          // washed out: darker
  else if (p95 < 170) v = mult ? v * 1.2 : v + span * 0.05;                 // dim: brighter
  else return;
  el.value = Math.min(r.max, Math.max(r.min, v)); applyExposure();
}, 400);
function tagLight(gray, pts, t) {                      // the tag's darkest / brightest 5 % (processing image)
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  const x0 = Math.max(0, Math.floor(Math.min(...xs))), x1 = Math.min(gray.cols - 1, Math.ceil(Math.max(...xs)));
  const y0 = Math.max(0, Math.floor(Math.min(...ys))), y1 = Math.min(gray.rows - 1, Math.ceil(Math.max(...ys)));
  const hist = new Uint32Array(256), d = gray.data, W = gray.cols, step = Math.max(1, Math.floor((x1 - x0) / 60));
  let n = 0;
  for (let y = y0; y <= y1; y += step) for (let x = x0; x <= x1; x += step) { hist[d[y * W + x]]++; n++; }
  if (n < 20) return null;
  const pct = (q) => { let c = 0; for (let i = 0; i < 256; i++) { c += hist[i]; if (c >= q * n) return i; } return 255; };
  return { p5: pct(0.05), p95: pct(0.95), t };
}

// the stereo camera's side-by-side modes (MJPG), asked for one at a time with exact sizes until one comes back as
// two eyes (wider than 2.4:1); every try is listed in the camera report
const SBS_SIZES = [[2560, 720], [3200, 1200], [1600, 600], [1280, 480]];
async function openStereo(id, w, h) {
  const sizes = [[w, h], ...SBS_SIZES.filter(([a, b]) => a !== w || b !== h)].filter(([a, b]) => a / b > 2.4);
  for (const [W, H] of sizes) {
    const c = { video: { width: { exact: W }, height: { exact: H }, resizeMode: 'none' }, audio: false };
    if (id) c.video.deviceId = { exact: id };
    try {
      const st = await navigator.mediaDevices.getUserMedia(c);
      const g = st.getVideoTracks()[0].getSettings();
      S.camTried.push(`${W}x${H} -> ${g.width}x${g.height}`);
      if (g.width / g.height > 2.4) { $('resSel').value = `${g.width}x${g.height}`; return st; }
      st.getTracks().forEach((t) => t.stop());
    } catch (e) {
      S.camTried.push(`${W}x${H}: ${e.name}`);
      if (/NotAllowed|NotReadable|Security/.test(e.name)) throw e;     // no access at all: no point trying more sizes
    }
  }
  return null;
}
// what the browser reports for the camera: its name, the size it delivers, the sizes it offers, and what was tried
function camReport() {
  const tr = S.stream && S.stream.getVideoTracks()[0];
  const g = tr ? tr.getSettings() : {}, c = tr && tr.getCapabilities ? tr.getCapabilities() : {};
  const rng = (r) => (r && r.max ? `${r.min || 0}-${r.max}` : '?');
  const devs = (S.camDevs || []).map((d) => d.label || '(no name)').join(', ') || 'none';
  S.camInfo = { label: tr ? tr.label : '', width: g.width, height: g.height, fps: g.frameRate, offers_w: rng(c.width),
                offers_h: rng(c.height), tried: S.camTried || [], devices: devs };
  if ($('camDiag')) $('camDiag').textContent = (tr ? `${tr.label}: ${g.width}x${g.height}` + (g.frameRate ? ` @ ${Math.round(g.frameRate)} fps` : '')
    + ` | offers ${rng(c.width)} x ${rng(c.height)}` : 'no camera open')
    + (S.camTried && S.camTried.length ? ` | tried ${S.camTried.join(', ')}` : '') + ` | cameras seen: ${devs}`;
}

async function startCamera() {
  stopCamera();
  saveSettings();
  const [w, h] = $('resSel').value.split('x').map(Number);
  const id = $('camSel').value;
  const cons = { video: { width: { ideal: w }, height: { ideal: h }, frameRate: { ideal: 60 } }, audio: false };
  if (id) cons.video.deviceId = { exact: id };
  S.camTried = [];
  const lab = ($('camSel').selectedOptions[0] || {}).textContent || '';
  try {
    // stereo (prompt 264): ask for the camera's own side-by-side sizes exactly, without the browser's crop / rescale
    // ("ideal" sizes let Firefox / Chrome hand back a 16:9 crop of the 8:3 frame, cutting each eye in half)
    if ($('modeSel').value === 'sbs' || isStereoLabel(lab)) S.stream = await openStereo(id, w, h);
    if (!S.stream) {
      try { S.stream = await navigator.mediaDevices.getUserMedia(cons); }
      catch (e) {                   // the chosen camera is gone (unplugged / renumbered): re-list and take the default
        if (!id || !/NotFound|Overconstrained|NotReadable/.test(e.name)) throw e;
        delete cons.video.deviceId; S.stream = await navigator.mediaDevices.getUserMedia(cons);
        msg('camMsg', 'the chosen camera was not found: using the default one', '');
      }
    }
  } catch (e) {
    msg('camMsg', `camera: ${e.name}: ${e.message}` + (location.protocol === 'http:' && location.hostname !== 'localhost'
      ? ' (browsers allow cameras only on https or localhost)' : '')
      + (/NotReadable/.test(e.name) ? ' (another program is using this camera: close it, e.g. a tracker or a video call)' : ''), 'err');
    camReport();
    return;
  }
  await listCameras();
  const got = (S.stream.getVideoTracks()[0].getSettings() || {}).deviceId || id;
  if (got && [...$('camSel').options].some((o) => o.value === got)) $('camSel').value = got;
  try { localStorage.setItem('play.cam', $('camSel').value); } catch (e) { /* ignore */ }
  const v = $('video'); v.srcObject = S.stream; await v.play();
  // a side-by-side stereo frame is about 8:3 (2 x 4:3); a mono 16:9 / 4:3 frame is not
  const ar = v.videoWidth / v.videoHeight;
  if ($('modeSel').value === 'mono' && ar > 2.4) {
    $('modeSel').value = 'sbs'; $('modeSel').dispatchEvent(new Event('change'));
    S.sbsAuto = ' | the frame is ' + v.videoWidth + 'x' + v.videoHeight + ': two eyes side by side, switched to stereo';
  } else S.sbsAuto = '';
  if ($('modeSel').value === 'sbs' && ar < 2.4) S.sbsAuto = ` | stereo mode but the frame is ${v.videoWidth}x${v.videoHeight} (not two eyes side by side): pick the stereo camera or mono`;
  try { localStorage.setItem('play.camMode.' + $('camSel').value, $('modeSel').value); } catch (e) { /* ignore */ }
  camReport();
  setupExposure();
  S.mode = $('modeSel').value;
  S.vh = v.videoHeight; S.eyeW = S.mode === 'sbs' ? v.videoWidth / 2 : v.videoWidth;
  S.procAuto = $('procW').value === 'auto';
  S.procW = Math.min(S.procAuto ? 960 : parseInt($('procW').value, 10), S.eyeW);
  S.scale = S.procW / S.eyeW;
  applyDepthCal();
  applyKfTune();
  let note = '';
  if (S.mode === 'sbs') {
    try { S.calib = await (await fetch('/api/play/calibration')).json(); if (S.calib.error) throw new Error(S.calib.error); }
    catch (e) { S.calib = null; note = ' | no stereo calibration on the server: using the left eye only'; }
    if (S.calib) {
      const [cw, ch] = S.calib.size, ax = S.eyeW / cw, ay = S.vh / ch;
      if (Math.abs(ax - ay) / ax > 0.02) note = ` | ${S.eyeW}x${S.vh} per eye has another aspect than the calibration (${cw}x${ch}): treated as a centred crop of it (fine for the 3D USB Camera; recalibrate at this size if poses look off)`;
    }
  } else S.calib = null;
  makeDetector();
  startWorkers();                                       // (prompt 288) the detector workers (no-op if off / unsupported)
  if (S.pendingProfile || S.profile) applyProfile(S.pendingProfile || S.profile);   // a sword profile chosen earlier
  sizeOverlay();
  note += S.sbsAuto || '';
  msg('camMsg', `${v.videoWidth}x${v.videoHeight} ${S.mode === 'sbs' ? '(2 eyes)' : ''}${note}`, note ? '' : 'ok');
  $('stopCam').disabled = false; $('recBtn').disabled = false;
  S.running = true;
  S.filt = { p: null, q: null, tPrev: 0, dp: null };
  scheduleFrame();
}
function stopCamera() {
  S.running = false;
  if (S.stream) S.stream.getTracks().forEach((t) => t.stop());
  S.stream = null; $('stopCam').disabled = true;
  if (S.recording) stopRecording();
  $('recBtn').disabled = true;
}
function scheduleFrame() {
  const v = $('video');
  if (!S.running) return;
  if (v.requestVideoFrameCallback) v.requestVideoFrameCallback((now, meta) => onFrame(meta.mediaTime, meta.expectedDisplayTime));
  else requestAnimationFrame(() => onFrame(v.currentTime, performance.now()));
}

// ------------------------------------------------------------------------------------------------ per frame
// Processing width "auto": detection time grows with the pixels (OpenCV.js, headless: 960 px 29 ms, 640 px 18 ms,
// 480 px 13 ms per frame; the camera gives 33 ms per frame at 30 fps, and the sessions processed only 21-23 fps at 960).
// A big tag (a phone close by: 150-260 px) does not need 960 px; small printed tags do. The width follows the largest
// tag's FULL-resolution size with hysteresis: >= 220 px -> 480, >= 110 -> 640, else 960 (lost: back to 960).
function autoProcWidth(e) {
  if (!S.procAuto || (S.mode !== 'mono' && S.mode !== 'sbs')) return;
  const side = e && e.seen ? e.side / S.scale : 0, now = performance.now() / 1000;
  // (prompt 277) small tags (< 50 px full-res: the shoto's 18.5 mm tags beyond ~0.5 m) get the FULL eye width:
  // at 960 of 1280 they lost a quarter of their pixels, and size is what drives the jitter (session rznv3y); stereo too
  // (prompt 283) stereo uses the full width too (prompt 281 had capped it at 960: frames > 66 ms apart 4-7 % ->
  // 16-22 %, 24-27 -> 20-24 fps). The user prefers the resolution: the tag is found in 86-93 % of frames at full width
  // (hi5w9b, s2ywij, zt83ne, ibq181) vs 79 % at 960 (rznv3y). Processing width 960 in the Camera panel caps it.
  const full = S.eyeW;
  let want = side >= 220 ? 480 : side >= 110 ? 640 : side >= 50 ? 960 : full;
  if (want > S.procW && side > 0 && side >= (S.procW === 480 ? 198 : S.procW === 640 ? 99 : 45)) want = S.procW;    // hysteresis (10 %)
  if (!e || !e.seen) want = now - (S.lastSeenT || 0) > 0.5 ? 960 : S.procW;
  else S.lastSeenT = now;
  want = Math.min(want, S.eyeW);
  if (want !== S.procW) { S.procW = want; S.scale = S.procW / S.eyeW; }
}
// ONE step from a controller pose to the scene, shared by every input (the camera / tag pipeline in onFrame, the
// phone's gyro + fingers in mobFrame) and every page (sandbox, record, their /-mobile versions): easing, then the
// exchange engine (S.modeHook, play_record.js) or the sandbox (updateAvatar: collisions, hits, popups). A fix here or
// below reaches all of them; an input only has to produce {hand, q} in the avatar frame.
function stepSword(raw, t, meas) {
  S.frameEvents = [];
  const pose = easePose(raw, t);
  const tip = S.modeHook ? S.modeHook(pose, t, meas) : updateAvatar(pose, t);
  return { pose, tip };
}
function onFrame(mediaTime) {
  if (!S.running) return;
  S.frameNo++;
  const t = performance.now() / 1000;
  const v = $('video');
  const t0 = performance.now();
  const nEyes = S.mode === 'sbs' ? 2 : 1;
  // (prompt 288) both eyes in parallel, off this thread; STEREO only (prompt 290: mono has nothing to run in parallel and
  // only paid the copy + messages: 8 vs 11 fps headless); the discovery worker is used in both modes
  if (nEyes === 2 && workersReady(nEyes)) {
    const eps = [0, 1].slice(0, nEyes).map((e) => eyePlan(e));
    Promise.all(eps.map((ep) => (ep.skip ? null : detectRawAsync(v, ep).catch(() => null))))
      .then((raws) => {
        if (!S.running) return;
        // a worker that missed its deadline: that eye is done here this frame (it is never left out)
        const eyes = eps.map((ep, i) => finishEye(v, ep, raws[i] || (ep.skip ? null : detectRaw(v, ep))));
        frameRest(mediaTime, t, v, eyes, performance.now() - t0, true);
      });
    return;
  }
  // (prompt 289) on this thread at most ONE expensive search per frame: both eyes lost -> the eye whose turn it is for
  // a full scan does it, the other waits (else eye 0's lost box always went first and eye 1 never got its full scan)
  let eps = [eyePlan(0)].concat(S.mode === 'sbs' ? [eyePlan(1)] : []);
  const heavy = (ep) => ep.plan.kind === 'full' || ep.plan.kind === 'lostbox';
  if (eps.length === 2 && heavy(eps[0]) && heavy(eps[1])) {
    const drop = eps[1].plan.kind === 'full' && eps[0].plan.kind !== 'full' ? 0 : 1;
    eps[drop] = { ...eps[drop], skip: true, plan: { R: null, kind: 'skip' } };
  }
  const eyes = eps.map((ep) => finishEye(v, ep, ep.skip ? null : detectRaw(v, ep)));
  frameRest(mediaTime, t, v, eyes, performance.now() - t0, false);
}
function frameRest(mediaTime, t, v, eyes, det, inWorkers) {
  S.detInWorkers = inWorkers;
  discovery(v);                                         // (prompt 290) the background full scan
  S.detMs = S.detMs ? 0.9 * S.detMs + 0.1 * det : det;
  autoProcWidth(eyes[0]);
  S.visibleIds = [...new Set(eyes.flatMap((e) => e.visible || []))];
  const meas = fuse(eyes);
  if (meas) {                                           // back after a dropout: the shown sword catches up (easePose)
    if (S.lastMeasT && t - S.lastMeasT > REACQ_GAP && t - S.lastMeasT < EASE_KEEP) S.reacqUntil = t + REACQ_S;
    S.lastMeasT = t;
  }
  if (meas) filterPose(meas, t);
  else if (imuCoast(t)) { /* the phone's gyro carries the orientation */ }
  else if (velCoast(t)) { /* the filter's last velocity carries the shown pose through a short dropout */ }
  else if (S.filt.p && t - S.filt.tPrev > 0.5) S.filt.p = null;
  S.last = { t, mediaTime, eyes, meas, detMs: det };
  S.frameTimes.push(t); while (S.frameTimes.length > 30) S.frameTimes.shift();
  if (S.frameTimes.length > 1) S.fps = (S.frameTimes.length - 1) / (S.frameTimes[S.frameTimes.length - 1] - S.frameTimes[0]);
  const o0 = performance.now(); drawOverlay(v, eyes);
  S.overlayMs = S.overlayMs ? 0.9 * S.overlayMs + 0.1 * (performance.now() - o0) : performance.now() - o0;
  if (S.pendingNeutral && S.filt.p && meas) { S.neutral = { p: S.filt.p.slice(), q: S.filt.q.clone(), auto: false }; S.pendingNeutral = false; S.backAvg = undefined; }
  const { pose, tip } = stepSword((S.filt.p && t - S.filt.tPrev < (S.filt.coasting ? IMU_COAST : 0.5)) ? controllerPose() : null, t, meas);
  if (S.recording) record(t, mediaTime, eyes, meas, tip ? pose : null, tip, det);   // EVERY processed frame (no pose: no hand / tip)
  hud(meas, pose);
  notice(t, meas);
  scheduleFrame();
}

// Meyer's square (Joachim Meyer, 1570): the cutting diagram - a square with its diagonals (Oberhau / Unterhau), the
// vertical (Scheitelhau) and the horizontal (Mittelhau / Zwerch). One scaling for both views: the avatar's square
// (size S m, in front of its torso at the hands' depth, centred MEYER_UP above the hands' middle guard) and, on the
// webcam, the square the player's hands must sweep to fill it: S / gain m at the neutral pose's depth, centred in the
// camera image.
const MEYER_UP = 0.2;                                   // m (avatar) above the hands' rest point
function meyerSize() { return parseFloat($('meyerSize').value); }
function drawMeyer(g, eye0) {
  if (!$('meyerOn').checked || !eye0 || !eye0.K) return;
  const gain = parseFloat($('gain').value), side = meyerSize() / gain, h = side / 2;
  const base = S.neutral ? S.neutral.p : (S.filt.p || [0, 0, 0.6]);
  const K = eye0.K, s = 1 / S.scale, Z = base[2];
  // centred in the camera image (the ray through the image centre) at the neutral pose's depth: the size still
  // matches the avatar's square (size / gain), the position is the frame's centre, not the hands'
  const pw = S.procW, ph = Math.round(S.vh * S.scale);
  const C = [(pw / 2 - K[2]) / K[0] * Z, (ph / 2 - K[5]) / K[4] * Z, Z];
  const P = (dx, dy) => { const X = [C[0] + dx, C[1] + dy, C[2]]; return [(K[0] * X[0] / X[2] + K[2]) * s, (K[4] * X[1] / X[2] + K[5]) * s]; };
  const tl = P(-h, -h), tr = P(h, -h), br = P(h, h), bl = P(-h, h), top = P(0, -h), bot = P(0, h), lft = P(-h, 0), rgt = P(h, 0);
  g.save();
  g.fillStyle = 'rgba(242, 165, 22, 0.10)';
  g.beginPath(); g.moveTo(...tl); g.lineTo(...tr); g.lineTo(...br); g.lineTo(...bl); g.closePath(); g.fill();
  const VW = $('video').videoWidth || g.canvas.width;
  g.lineWidth = VW / 450; g.strokeStyle = 'rgba(242, 165, 22, 0.6)';
  for (const [a, b] of [[tl, tr], [tr, br], [br, bl], [bl, tl], [tl, br], [tr, bl], [top, bot], [lft, rgt]]) {
    g.beginPath(); g.moveTo(...a); g.lineTo(...b); g.stroke();
  }
  const pxcm = Math.hypot(tr[0] - tl[0], tr[1] - tl[1]) / side / 100;
  g.fillStyle = 'rgba(242, 165, 22, 0.9)'; g.font = `${Math.max(10, Math.round(g.canvas.width / 60))}px monospace`;
  g.save(); g.setTransform(1, 0, 0, 1, 0, 0);       // the label in screen space, top-left (the square is centred)
  g.fillText(`Meyer square: ${(side * 100).toFixed(0)} cm of hand motion at ${(C[2] * 100).toFixed(0)} cm ` +
             `= ${meyerSize().toFixed(2)} m on the avatar  (${pxcm.toFixed(1)} px/cm)`, 10, Math.round(g.canvas.width / 60) + 8);
  g.restore();
  g.restore();
}
// the avatar's square, in front of the torso
const meyer3d = new THREE.Group(); avatar.add(meyer3d);
{
  const lines = [[-1, -1, 1, -1], [1, -1, 1, 1], [1, 1, -1, 1], [-1, 1, -1, -1], [-1, -1, 1, 1], [1, -1, -1, 1], [0, -1, 0, 1], [-1, 0, 1, 0]];
  const pos = new Float32Array(lines.length * 6);
  lines.forEach(([x0, y0, x1, y1], i) => pos.set([x0 * 0.5, y0 * 0.5, 0, x1 * 0.5, y1 * 0.5, 0], i * 6));
  const geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  meyer3d.add(new THREE.LineSegments(geo, new THREE.LineBasicMaterial({ color: 0xf2a516, transparent: true, opacity: 0.65, depthWrite: false })));
  meyer3d.add(new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial({ color: 0xf2a516, transparent: true, opacity: 0.07, side: THREE.DoubleSide, depthWrite: false })));
}
function updateMeyer3d() {
  meyer3d.visible = $('meyerOn').checked && !(FPV.on && FPV.owner().group === avatar);   // not around your own eyes
  meyer3d.scale.setScalar(meyerSize());
  meyer3d.position.set(HAND_REST.x, HAND_REST.y + MEYER_UP, HAND_REST.z);   // hands' depth, facing the view camera
}
// The camera view is shown MIRRORED by default (like a selfie camera: moving right moves right on screen). The image
// and the geometry are flipped with the canvas transform; text is drawn unflipped at the mirrored spot (label()).
const mirrored = () => $('mirrorCam').checked;
function label(g, txt, x, y) {
  if (!mirrored()) { g.fillText(txt, x, y); return; }
  const m = g.getTransform();
  const X = m.a * x + m.c * y + m.e, Y = m.b * x + m.d * y + m.f;      // where (x, y) lands on the canvas
  const K = Math.abs(m.d) || 1;                                           // keep the scale, drop the mirror
  g.save(); g.setTransform(K, 0, 0, K, X, Y); g.fillText(txt, 0, 0); g.restore();
}
// The camera view is drawn at its DISPLAYED size (x devicePixelRatio), not the video's: a 1280x720 canvas redrawn
// every frame and shown 480 px wide cost ~7x the pixels for nothing. Everything is still drawn in video-pixel
// coordinates, through a scale k = canvas width / video width.
function sizeOverlay() {
  const ov = $('overlay'), v = $('video'); if (!v.videoWidth) return;
  const css = ov.clientWidth || 480, dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.max(160, Math.min(v.videoWidth, Math.round(css * dpr)));
  if (ov.width !== w) { ov.width = w; ov.height = Math.round(w * v.videoHeight / v.videoWidth); }
}
window.addEventListener('resize', sizeOverlay);
function drawOverlay(v, eyes) {
  const ov = $('overlay'), g = ov.getContext('2d'), VW = v.videoWidth || ov.width, k = ov.width / VW;
  if (S.frameNo % 30 === 0) sizeOverlay();
  g.setTransform(k, 0, 0, k, 0, 0);
  if (mirrored()) g.setTransform(-k, 0, 0, k, ov.width, 0);
  g.drawImage(v, 0, 0, VW, v.videoHeight);
  drawMeyer(g, eyes[0]);
  const lw = Math.max(1.5 / k, VW / 400);
  for (const e of eyes) {
    const ox = e.eye * S.eyeW, s = 1 / S.scale;
    for (const m of e.markers || []) {
      const r = S.layout.rel[m.id], learned = r && r.n >= LEARNED;
      const P = m.pts.map(([x, y]) => [ox + x * s, y * s]);
      g.lineWidth = lw; g.strokeStyle = m.klt ? '#c080ff' : learned ? '#4caf50' : '#f2c94c';   // purple: KLT-followed (prompt 285)
      g.beginPath(); P.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y))); g.closePath(); g.stroke();
      g.fillStyle = '#e05252'; g.beginPath(); g.arc(P[0][0], P[0][1], lw * 1.6, 0, 7); g.fill();
      g.font = `${Math.round(lw * 7)}px monospace`; g.fillStyle = learned ? '#4caf50' : '#f2c94c';
      label(g, String(m.id) + (m.id === S.layout.ref ? '*' : ''), P[0][0] + lw * 2, P[0][1] - lw * 2);
    }
    if (!e.seen) continue;
    const L = S.tagM * 1.5, K = e.K;                  // axes of the plate (x red, y green, z blue)
    const proj = (X) => { const c = add(M3.mulv(e.R, X), e.t); return [ox + (K[0] * c[0] / c[2] + K[2]) * s, (K[4] * c[1] / c[2] + K[5]) * s]; };
    const o = proj([0, 0, 0]);
    g.lineWidth = lw * 1.5;
    for (const [ax, col] of [[[L, 0, 0], '#ff4040'], [[0, L, 0], '#40ff40'], [[0, 0, -L], '#4080ff']]) {
      const p = proj(ax); g.strokeStyle = col; g.beginPath(); g.moveTo(o[0], o[1]); g.lineTo(p[0], p[1]); g.stroke();
    }
  }
}

// A banner when tags are in view but none of them is tracked (wrong id / dictionary), with the fix one click away.
const NOTICE_AFTER = 1.2;                        // s of "in view but not tracked" before the banner shows
let mismatchSince = null, noticeMutedUntil = 0;
function notice(t, meas) {
  const el = $('notice');
  const tracked = S.last && S.last.eyes.some((e) => e.markers && e.markers.length);
  const mismatch = !meas && !tracked && S.visibleIds.length > 0;
  if (!mismatch) { mismatchSince = null; el.classList.remove('show'); return; }
  if (mismatchSince === null) mismatchSince = t;
  if (t - mismatchSince < NOTICE_AFTER || t < noticeMutedUntil) return;
  const vis = idsText(S.visibleIds), n = S.visibleIds.length;
  $('noticeText').textContent = `${n} tag${n > 1 ? 's' : ''} in view (${S.dictName.replace('DICT_', '')} ${vis}), but you are tracking ` +
    `${S.tagIdsText || 'any'}. Press "Use visible tags" to track ${n > 1 ? 'them as one plate' : 'it'}.`;
  el.classList.add('show');
}
function eventText(ev) { return ev.type === 'hit' ? `HIT ${ev.target} ${ev.part} ${ev.speed_mps} m/s` : `${(ev.kind || 'parry').toUpperCase()} ${ev.speed_mps} m/s`; }
function layoutLine() {
  const L = S.layout, ids = Object.keys(L.rel);
  if (ids.length < 2) return '';
  const locked = ids.filter((i) => L.rel[i].locked).length, learning = ids.filter((i) => !L.rel[i].locked);
  return `plate: ${locked}/${ids.length} tags locked (origin ${L.ref})` + (learning.length ? `, learning ${learning.join(',')}` : '');
}
// hints for the feel of the control (session 20261206113437: played 90 deg from the neutral, 22-43 cm from the camera)
function gripHint() {
  const f = S.filt, now = performance.now() / 1000;
  if (!f.p || !f.q || !S.neutral || now - f.tPrev > 0.3) { S.farSince = null; return ''; }
  const off = 2 * Math.acos(Math.min(1, Math.abs(f.q.dot(neutralQ())))) * 180 / Math.PI;
  S.farSince = off > 60 ? (S.farSince || now) : null;
  S.depthAvg = S.depthAvg ? 0.97 * S.depthAvg + 0.03 * f.p[2] : f.p[2];
  const tips = [];
  if (S.farSince && now - S.farSince > 3) tips.push($('neutralMode').value === 'held'
    ? `${off.toFixed(0)} deg from neutral for a while: hold your guard and press N` + (S.phone ? ' (or tap Set neutral on the phone)' : '')
    : S.profile ? `the ${S.profile} is ${off.toFixed(0)} deg from the middle guard for a while (fine in a guard; the hands' place: N)`
    : `the tag is ${off.toFixed(0)} deg from upright-facing-the-camera: hold it upright and flush, or set Neutral orientation to "as held"`);
  // hands mostly BEHIND the neutral (further from the camera than at N): it was set with the hands pushed forward,
  // so the avatar can hardly reach (session 20261206115046: neutral at 30 cm, played at 34 cm; 20261206115930: neutral
  // at 36 cm, played 33 cm: 10 hits)
  const back = f.p[2] - S.neutral.p[2];
  S.backAvg = S.backAvg === undefined ? back : 0.98 * S.backAvg + 0.02 * back;
  if (S.backAvg > 0.06 && !S.neutral.auto) tips.push(`you play ${(S.backAvg * 100).toFixed(0)} cm behind your neutral: set it again with the hands drawn back (N)`);
  if (S.depthAvg < 0.4) tips.push(`tag ${(S.depthAvg * 100).toFixed(0)} cm from the camera: hold it 50-70 cm away for room to move`);
  if (S.neutralFromPhone && now - S.neutralFromPhone < 2) tips.push('neutral set from the phone');
  return tips.join('\n');
}
function hud(meas, pose) {
  const f = S.filt;
  let speed = 0;
  const n = S.tipTrail.length;
  if (n > 2) { const a = S.tipTrail[n - 3], b = S.tipTrail[n - 1]; speed = a.p.distanceTo(b.p) / Math.max(1e-3, b.t - a.t); }
  const lines = [
    `fps ${S.fps.toFixed(0)}   detect ${S.detMs.toFixed(1)} ms   OpenCV.js ${S.cvSource === CV_URLS[0] ? 'local' : 'CDN'}`,
    document.body.classList.contains('simple') ? '' : `cost per frame: detect ${S.detMs.toFixed(1)} ms (${S.procW} px${S.last && S.last.eyes[0].roi ? ', box' : ''})  camera view ${(S.overlayMs || 0).toFixed(1)} ms  3D render ${(S.renderMs || 0).toFixed(1)} ms`,
    `tags ${S.dictName.replace('DICT_', '')}:${S.tagIdsText || 'any'}  ${meas ? 'SEEN (' + meas.src + (S.last.eyes[0].nUsed > 1 ? `, ${S.last.eyes[0].nUsed} tags` : '') + ')' : 'not seen'}`,
    S.visibleIds.length ? `in view: ${idsText(S.visibleIds)}` + (meas ? '' : '   -> "Use visible tags"') +
      (S.last && S.last.eyes[0].duplicates ? `   (${S.last.eyes[0].duplicates} repeated-id cop${S.last.eyes[0].duplicates > 1 ? 'ies' : 'y'} ignored)` : '') : '',
    layoutLine(),
    f.p ? `hilt ${f.p.map((x) => (x * 100).toFixed(0)).join(' ')} cm (camera)   ` +
          ($('filterSel').value === 'euro' ? 'One-Euro' : `Kalman, ${S.kfRejects || 0} glitches skipped`) : '',
    S.tagLight && performance.now() / 1000 - S.tagLight.t < 0.5 ? `tag light: black ${S.tagLight.p5} / white ${S.tagLight.p95}` +
      (S.tagLight.p95 >= 250 && S.tagLight.p5 > 70 ? '  OVER-EXPOSED (dim the phone / lower the exposure)' : S.tagLight.p95 < 150 ? '  DARK (more light)' : '') : '',
    gripHint(),
    S.phone && S.rtc && S.rtc.state === 'failed' && Object.keys(S.rtc.remote).every((k) => k.endsWith('mdns'))
      ? 'direct link failed: the phone offers only hidden .local addresses and this Wi-Fi seems to block device-to-device traffic: try the phone\'s hotspot (laptop on it)' : '',
    S.phone ? `phone link: ${S.link.state} via ${rtcOpen() ? 'DIRECT (WebRTC' + (S.rtc.stats ? `: ${S.rtc.stats.local}->${S.rtc.stats.remote}, network round trip ${S.rtc.stats.rtt_ms ?? '?'} ms` : '') + ')' : 'server relay' + (S.rtc ? ' (direct: ' + S.rtc.state + ')' : '')}` + (S.link.median !== undefined ? ` (delay ${S.link.median.toFixed(0)} ms, p90 ${S.link.p90.toFixed(0)}` +
      (S.link.phoneMedian !== undefined ? `; phone<->server round trip ${S.link.phoneMedian.toFixed(0)} ms` : '') + `, longest gap ${S.link.maxGap.toFixed(0)} ms)` : '') : '',
    S.phone ? `phone tag ${S.phone.tag_id}: ` + (S.imu ? `IMU ${S.imu.rate.toFixed(0)} Hz, ` +
      (imuFresh() ? (S.filt.coasting ? 'tag lost: GYRO ONLY' : 'gyro fused') : 'stale') : 'waiting for IMU') : '',
    pose ? `tip speed ${speed.toFixed(1)} m/s${S.neutral && S.neutral.auto ? '   press N to set neutral' : ''}` : '',
    (S.hits || S.parries) ? `hits: ${S.hits}   beats: ${S.beats || 0}   bumps: ${S.bumps || 0}` + (S.events.length ? `   last: ${eventText(S.events[S.events.length - 1])}` : '') : '',
    S.recording ? `REC ${S.recording.frames.length} frames  ${(S.last.t - S.recording.t0).toFixed(1)} s` : '',
  ];
  $('hud').textContent = lines.filter(Boolean).join('\n');
}

// ------------------------------------------------------------------------------------------------ recording
const r6 = (x) => Math.round(x * 1e6) / 1e6, r2 = (x) => Math.round(x * 100) / 100;
function startRecording() {
  const id = new Date().toISOString().replace(/[-:T.]/g, '').slice(0, 14) + '_' + Math.random().toString(36).slice(2, 8);
  const v = $('video');
  S.recording = {
    t0: performance.now() / 1000, frames: [],
    meta: {
      session_id: id, app_version: VERSION, created: new Date().toISOString(), player: $('player').value.trim(),
      user_agent: navigator.userAgent, synthetic_opponent: opp.visible, opponent: opp.visible ? 'mirror avatar (still)' : 'post',
      camera: { label: ($('camSel').selectedOptions[0] || {}).textContent || '', mode: S.mode,
                width: v.videoWidth, height: v.videoHeight, proc_width: S.procW,
                fov_deg: S.mode === 'mono' ? parseFloat($('fov').value) : null,
                calibration: S.calib ? S.calib.file : null, intrinsics_eye0: intrinsics(0).K,
                intrinsics_eye1: S.mode === 'sbs' ? intrinsics(1).K : null,
                track_settings: S.stream ? S.stream.getVideoTracks()[0].getSettings() : null, open: S.camInfo || null },
      phone: S.phone ? { phone_id: S.phone.phone_id, tag_id: S.phone.tag_id, name: S.phone.name, size_mm: S.phone.size_mm,
                         doc: 'frames[].imu = the phone gyro (rad/s, tag frame) fused into the Kalman filter; imu_coast = 1: tag not seen, orientation from the gyro' } : null,
      tag: { dict: S.dictName, ids: S.tagIdsText, profile: S.profile, auto_detect: S.autoInfo || null, id: S.tagIds && S.tagIds.size === 1 ? [...S.tagIds][0] : null, size_m: S.tagM,
             layout: null },
      controller: { gain: parseFloat($('gain').value), smoothing: parseFloat($('smooth').value), filter: $('filterSel').value,
                    neutral: S.neutral ? { p: S.neutral.p, q: S.neutral.q.toArray() } : null,
                    neutral_orientation: $('neutralMode').value, neutral_q_used: neutralQ().toArray() },
      video: null,
      opponent_mirror: { distance_m: OPP_D, pose: 'still, middle guard (mirror of the avatar)', shown_at_start: opp.visible },
      events_doc: 'frames[].events: {type: parry | hit, t (s), with / target + part, speed_mps (tracked tip), at (avatar ' +
                  'frame contact point)}; judged on the SHOWN sword (stopped by colliders). frames[].opponent = 1 while the ' +
                  'mirror opponent is shown (simulated: then meta.synthetic_opponent = true)',
      target: { type: 'post', x: POST.x, z: POST.z, radius_m: POST.r, height_m: POST.h, hit_min_tip_speed_mps: HIT_SPEED,
                doc: 'frames[].hit = {speed_mps, at (avatar frame)} when the blade touched the post; frames[].stuck = 1 when ' +
                     'the shown sword was held at the post surface (hand / q_sword / tip stay the TRACKED pose, tip_shown = shown tip)' },
      frames_doc: 't s since start; mt video media time; seen; src L|R|LR; px corners per eye (full-res pixels, eye-local); ' +
                  'p_cam m and q_cam xyzw = fused tag pose in the left camera frame (OpenCV axes; stereo: the two eyes\' IPPE poses averaged, src L*/R* = one eye kept because they disagreed); p_tri = stereo-triangulated tag centre (check); hand / q_sword / tip = ' +
                  'avatar frame (three.js: x right, y up, -z forward, m; absent with no_pose = 1: every processed frame is recorded, fn = the page\'s frame counter); det_ms; n_tags = tags in the plate solve. px = per eye a list of {id, c: 4 corners}; ' +
                  'the pose is that of the plate (the reference tag meta.tag.layout.ref, with the other tags placed by meta.tag.layout). intrinsics_eye* are for the PROCESSING image ' +
                  '(proc_width wide); multiply by width_per_eye / proc_width for full-resolution pixels.',
    },
  };
  startFeed(S.recording);
  $('rec').classList.add('on'); $('recBtn').textContent = 'Stop recording (R)';
  autosaveTimer = setInterval(() => saveSession(S.recording, true), 5000);
}

// The camera FEED (MediaRecorder, 1 s pieces into IndexedDB), so the footage can be re-analysed offline
// (analysis/play_session.py: re-detection, intrinsics fit from the tag views, pose check).
function feedMime() {
  for (const m of ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm', 'video/mp4'])
    if (window.MediaRecorder && MediaRecorder.isTypeSupported(m)) return m;
  return '';
}
function startFeed(rec) {
  const bps = parseInt($('feedSel').value, 10);
  if (!bps || !S.stream || !window.MediaRecorder) return;
  const mime = feedMime();
  let mr;
  try { mr = new MediaRecorder(S.stream, { mimeType: mime, videoBitsPerSecond: bps }); }
  catch (e) { msg('recMsg', 'feed not recorded: ' + e.message, 'err'); return; }
  const sid = rec.meta.session_id;
  rec.feed = { mr, seq: 0, bytes: 0, pending: [] };
  mr.ondataavailable = (ev) => {
    if (!ev.data || !ev.data.size) return;
    const seq = rec.feed.seq++;
    rec.feed.bytes += ev.data.size;
    rec.feed.pending.push(tx('readwrite', (st) => st.put({ sid, seq, blob: ev.data }), 'chunks')
      .catch((e) => msg('recMsg', 'feed piece not saved: ' + e.message, 'err')));
  };
  mr.onstart = () => {
    rec.meta.video = { mime: mr.mimeType || mime, bits_per_second: bps, start_t: r6(performance.now() / 1000 - rec.t0),
                       width: $('video').videoWidth, height: $('video').videoHeight,
                       doc: 'start_t = session t (s) at which the feed starts: feed time = frame t - start_t (approx.; ' +
                            'analysis/play_session.py refines it from the tag track)' };
  };
  mr.start(1000);
}
function stopFeed(rec) {
  return new Promise((res) => {
    if (!rec || !rec.feed || rec.feed.mr.state === 'inactive') return res();
    rec.feed.mr.onstop = async () => {
      await Promise.all(rec.feed.pending);
      rec.meta.video = rec.meta.video || { mime: rec.feed.mr.mimeType || feedMime(), start_t: null };
      rec.meta.video.pieces = rec.feed.seq; rec.meta.video.bytes = rec.feed.bytes;
      res();
    };
    rec.feed.mr.stop();
  });
}
function record(t, mt, eyes, meas, pose, tip, det) {
  const f = { t: r6(t - S.recording.t0), mt: mt !== undefined ? r6(mt) : null, seen: !!meas, src: meas ? meas.src : '',
              det_ms: r2(det), fn: S.frameNo };              // fn: the page's frame counter (a gap in fn = frames processed but not recorded)
  f.px = eyes.map((e) => (e.markers && e.markers.length
    ? e.markers.map((m) => ({ id: m.id, c: m.pts.map(([x, y]) => [r2(x / S.scale), r2(y / S.scale)]) })) : null));
  f.n_tags = eyes[0].nUsed || 0;
  // (prompt 259) the tag setup changed during the recording (Auto-detect, a sword profile, new ids / size): marked on
  // the frame where it happened; meta.tag holds the final setup and meta.tag.at_start the first one
  const cfg = `${S.dictName}|${S.tagIdsText}|${S.tagM}|${S.profile || ''}`;
  if (S.recording.cfg !== undefined && S.recording.cfg !== cfg) f.tag_cfg = { dict: S.dictName, ids: S.tagIdsText, size_m: S.tagM, profile: S.profile };
  S.recording.cfg = cfg;
  if (eyes[0].err !== undefined) f.plate_err_px = r2(eyes[0].err);      // processing-image px
  if (meas && S.tagLight && performance.now() / 1000 - S.tagLight.t < 0.2) f.tag_light = [S.tagLight.p5, S.tagLight.p95];   // black / white level
  f.proc_w = S.procW;
  if (eyes[0] && eyes[0].roi) f.roi = 1;
  f.scan = eyes.map((e) => e.scan || '');
  if (S.detInWorkers) f.workers = 1;                           // (prompt 288) detection ran in the worker threads                    // (prompt 287) roi | full | lostbox | seed | skip per eye
  if (S.phone && typeof S.phoneDim === 'number') f.phone_dim = S.phoneDim;
  if (S.imu && S.phone) { f.imu = { w: S.imu.w.map(r6), age_ms: Math.round((performance.now() / 1000 - S.imu.tRecv) * 1000), fused: S.link.ok ? 1 : 0 }; if (S.filt.coasting) f.imu_coast = 1; }
  if (S.phone) f.link_via = rtcOpen() ? 'direct' : 'relay';
  if (rtcOpen() && S.rtc.stats) f.rtc = S.rtc.stats;
  else if (S.rtc && S.frameNo % 30 === 0) f.rtc_try = { state: S.rtc.state, ice: S.rtc.ice.slice(), local: S.rtc.local, remote: S.rtc.remote };
  if (S.phone && S.link.median !== undefined) f.link_ms = [Math.round(S.link.median), Math.round(S.link.p90), S.link.phoneMedian !== undefined ? Math.round(S.link.phoneMedian) : null];
  if (S.filt.qual !== undefined && $('filterSel').value !== 'euro') f.kf_quality = r2(S.filt.qual);
  if (!meas && S.filt.velCoast) f.vel_coast = 1;              // (prompt 282) the shown pose is coasting on the filter's velocity
  if (meas && meas.klt) f.klt = 1;                           // (prompt 285) the pose came from KLT-followed corners
  if (meas) { f.p_cam = meas.p.map(r6); f.q_cam = matToQuat(meas.R).toArray().map(r6); if (meas.pTri) f.p_tri = meas.pTri.map(r6); }
  if (pose && tip) { f.hand = pose.hand.toArray().map(r6); f.q_sword = pose.q.toArray().map(r6); f.tip = tip.toArray().map(r6); }
  else f.no_pose = 1;                                   // the tag lost longer than the filter / gyro can carry
  if (pose && S.stuck) { f.stuck = 1; f.tip_shown = S.tipShown.toArray().map(r6); }
  if (S.frameEvents.length) f.events = S.frameEvents.map((e) => ({ ...e, t: r6(e.t - S.recording.t0) }));
  if (opp.visible) f.opponent = 1;
  S.recording.frames.push(f);
}
let autosaveTimer = null;
async function stopRecording() {
  clearInterval(autosaveTimer);
  const rec = S.recording; S.recording = null;
  $('rec').classList.remove('on'); $('recBtn').textContent = 'Record (R)';
  await stopFeed(rec);
  if (rec && rec.frames.length) {
    await saveSession(rec, false);
    msg('recMsg', `saved ${rec.frames.length} frames` + (rec.meta.video ? ` + ${(rec.meta.video.bytes / 1e6).toFixed(1)} MB of feed` : '') + ' locally', 'ok');
  }
  renderSessions();
}

// IndexedDB: 'sessions' {meta, frames, partial, uploaded}; 'chunks' {sid, seq, blob} = the feed in 1 s pieces
let dbp = null;
function db() {
  if (!dbp) dbp = new Promise((res, rej) => {
    const r = indexedDB.open('play-sessions', 2);
    r.onupgradeneeded = (ev) => {
      const d = r.result;
      if (!d.objectStoreNames.contains('sessions')) d.createObjectStore('sessions', { keyPath: 'meta.session_id' });
      if (!d.objectStoreNames.contains('chunks')) d.createObjectStore('chunks', { keyPath: ['sid', 'seq'] });
    };
    r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error);
  });
  return dbp;
}
async function tx(mode, fn, store = 'sessions') {
  const d = await db();
  return new Promise((res, rej) => {
    const t = d.transaction(store, mode); const st = t.objectStore(store);
    const out = fn(st); t.oncomplete = () => res(out && out.result !== undefined ? out.result : out); t.onerror = () => rej(t.error);
  });
}
const feedRange = (sid) => IDBKeyRange.bound([sid, 0], [sid, Infinity]);
async function feedBlob(s) {
  if (!s.meta.video) return null;
  const parts = (await tx('readonly', (st) => st.getAll(feedRange(s.meta.session_id)), 'chunks')) || [];
  parts.sort((a, b) => a.seq - b.seq);
  return parts.length ? new Blob(parts.map((p) => p.blob), { type: s.meta.video.mime }) : null;
}
function layoutJson() {
  const L = S.layout;
  if (L.ref === null) return null;
  const rel = {};
  for (const [id, r] of Object.entries(L.rel)) if (r.q) rel[id] = { q: r.q.toArray().map(r6), t: r.t.map(r6), n: r.n, locked: !!r.locked };
  return { ref: L.ref, frame: 'pose of each tag in the reference tag frame (x right, y up, z out of the tag), m', rel };
}
async function saveSession(rec, partial) {
  if (!rec) return;
  rec.meta.tag.layout = layoutJson();
  const tg = rec.meta.tag, now = { dict: S.dictName, ids: S.tagIdsText, profile: S.profile, size_m: S.tagM };
  if (['dict', 'ids', 'profile', 'size_m'].some((k) => tg[k] !== now[k])) {   // changed while recording: the final setup
    if (!tg.at_start) tg.at_start = { dict: tg.dict, ids: tg.ids, profile: tg.profile, size_m: tg.size_m };
    Object.assign(tg, now);
  }
  try { await tx('readwrite', (st) => st.put({ meta: rec.meta, frames: rec.frames, partial, uploaded: false })); }
  catch (e) { msg('recMsg', 'could not save locally: ' + e.message, 'err'); }
}
async function allSessions() { return (await tx('readonly', (st) => st.getAll())) || []; }
async function getSession(id) { return tx('readonly', (st) => st.get(id)); }

async function renderSessions() {
  const list = (await allSessions()).sort((a, b) => b.meta.created.localeCompare(a.meta.created));
  const box = $('sessions'); box.innerHTML = '';
  for (const s of list) {
    const fr = s.frames, dur = fr.length ? fr[fr.length - 1].t : 0;
    const seen = fr.length ? fr.filter((f) => f.seen).length / fr.length : 0;
    const vid = s.meta.video ? `, feed ${((s.meta.video.bytes || 0) / 1e6).toFixed(1)} MB` : ', no feed';
    const d = document.createElement('div');
    d.innerHTML = `<b>${s.meta.session_id}</b><br>${fr.length} frames, ${dur.toFixed(1)} s, tag seen ${(100 * seen).toFixed(0)} %${vid}` +
      `${s.partial ? ' (unfinished)' : ''} ${s.uploaded ? '<span style="color:var(--ok)">uploaded</span>' : ''}<br>`;
    const mk = (txt, fn) => { const b = document.createElement('button'); b.textContent = txt; b.onclick = fn; d.appendChild(b); };
    mk('Upload', () => upload(s.meta.session_id));
    mk('Download', () => download(s.meta.session_id));
    if (s.meta.video) mk('Feed', () => downloadFeed(s.meta.session_id));
    mk('Delete', async () => {
      if (!confirm('Delete this session (and its feed) from the browser?')) return;
      await tx('readwrite', (st) => st.delete(feedRange(s.meta.session_id)), 'chunks');
      await tx('readwrite', (st) => st.delete(s.meta.session_id)); renderSessions();
    });
    box.appendChild(d);
  }
  if (!list.length) box.textContent = 'No sessions yet.';
}
async function gzip(text) {
  if (!window.CompressionStream) return null;
  const cs = new Blob([text]).stream().pipeThrough(new CompressionStream('gzip'));
  return new Uint8Array(await new Response(cs).arrayBuffer());
}
function authHeaders(extra = {}) {
  const h = { ...extra }; const tok = $('token').value.trim(); if (tok) h['X-Play-Token'] = tok; return h;
}
const PIECE = 8 << 20;     // bytes per feed request: well under Cloudflare's 100 MB request limit
async function uploadFeed(s) {
  const blob = await feedBlob(s);
  if (!blob) return null;
  const base = `/api/play/sessions/${s.meta.session_id}/video`;
  let st = await (await fetch(base)).json();
  if (st.complete) return st;
  let off = st.size || 0;                       // resume where the server is
  while (off < blob.size) {
    const piece = blob.slice(off, off + PIECE);
    msg('recMsg', `uploading feed ${(off / 1e6).toFixed(0)} / ${(blob.size / 1e6).toFixed(0)} MB ...`);
    let r, j;
    for (let attempt = 0; attempt < 4; attempt++) {
      try {
        r = await fetch(`${base}?offset=${off}`, { method: 'POST', headers: authHeaders({ 'Content-Type': 'application/octet-stream' }), body: piece });
        j = await r.json(); break;
      } catch (e) { if (attempt === 3) throw e; await new Promise((ok) => setTimeout(ok, 1000 * (attempt + 1))); }
    }
    if (r.status === 409 && j.size !== undefined) { off = j.size; continue; }     // server has a different size: resume there
    if (!r.ok) throw new Error(j.error || r.status);
    off = j.size;
  }
  const r = await fetch(`${base}/done`, { method: 'POST', headers: authHeaders({ 'Content-Type': 'application/json' }),
                                         body: JSON.stringify({ size: blob.size, mime: s.meta.video.mime }) });
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || r.status);
  return j;
}
async function upload(id) {
  const s = await getSession(id);
  const body = JSON.stringify({ meta: s.meta, frames: s.frames });
  const gz = await gzip(body);
  const headers = authHeaders({ 'Content-Type': 'application/json' });
  if (gz) headers['Content-Encoding'] = 'gzip';
  saveSettings();
  msg('recMsg', `uploading ${id} (${((gz || body).length / 1e6).toFixed(2)} MB) ...`);
  try {
    const r = await fetch('/api/play/sessions', { method: 'POST', headers, body: gz || body });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || r.status);
    const f = await uploadFeed(s);
    s.uploaded = true; await tx('readwrite', (st) => st.put(s));
    msg('recMsg', `uploaded: ${j.saved.frames} frames, ${j.saved.seconds} s` + (f ? `, feed ${(f.size / 1e6).toFixed(1)} MB` : ''), 'ok');
  } catch (e) { msg('recMsg', 'upload failed (press Upload again to resume): ' + e.message, 'err'); }
  renderSessions();
}
// Upload / flush (prompt 234): every session saved in this browser (not the one being recorded) goes to the server,
// then the ones the server confirmed are removed here, with their feed pieces; a failed one stays for the next try
async function flushSessions() {
  const live = S.recording ? S.recording.meta.session_id : null;
  const list = (await allSessions()).filter((x) => x.meta.session_id !== live);
  if (!list.length) { msg('recMsg', 'nothing saved in this browser', 'ok'); if (MOBILE) mobNote('nothing to upload', 4); return; }
  if (MOBILE) mobNote(`uploading ${list.length} session${list.length > 1 ? 's' : ''} ...`, 60);
  for (const x of list) if (!x.uploaded) await upload(x.meta.session_id);
  const after = (await allSessions()).filter((x) => x.meta.session_id !== live);
  const done = after.filter((x) => x.uploaded), left = after.filter((x) => !x.uploaded);
  for (const x of done) {
    await tx('readwrite', (st) => st.delete(feedRange(x.meta.session_id)), 'chunks');
    await tx('readwrite', (st) => st.delete(x.meta.session_id));
  }
  const txt = `uploaded + cleared ${done.length} session${done.length === 1 ? '' : 's'} from this browser` + (left.length ? `; ${left.length} failed, kept here (try again)` : '');
  msg('recMsg', txt, left.length ? 'err' : 'ok'); if (MOBILE) mobNote(txt, 6);
  renderSessions();
}
async function download(id) {
  const s = await getSession(id);
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify({ meta: s.meta, frames: s.frames })], { type: 'application/json' }));
  a.download = `play_${id}.json`; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}
async function downloadFeed(id) {
  const s = await getSession(id);
  const b = await feedBlob(s);
  if (!b) return;
  const a = document.createElement('a'); a.href = URL.createObjectURL(b);
  a.download = `play_${id}.${s.meta.video.mime.includes('mp4') ? 'mp4' : 'webm'}`; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

// ------------------------------------------------------------------------------------------------ tag tools
function showTag() {
  saveSettings();
  window.open(`/api/play/tag.png?id=${encodeURIComponent(String($('tagId').value).split(/[^0-9]/)[0] || '0')}&dict=${encodeURIComponent($('dictSel').value)}&px=900`, '_blank');
}
async function uploadTagPhoto(file) {
  msg('tagMsg', 'reading the tag ...');
  const dataUrl = await new Promise((res, rej) => { const r = new FileReader(); r.onload = () => res(r.result); r.onerror = rej; r.readAsDataURL(file); });
  try {
    const r = await fetch('/api/play/tag-detect', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ image: dataUrl }) });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || r.status);
    if (!j.tags.length) { msg('tagMsg', 'no tag found in that image: try a sharper, flatter photo with a white border around the tag', 'err'); return; }
    const best = j.tags[0];
    const same = j.tags.filter((t) => t.dict === best.dict).map((t) => t.id);
    $('dictSel').value = best.dict; $('tagId').value = idsText(same); saveSettings();
    if (S.cv) makeDetector();
    const others = j.tags.filter((t) => t.dict !== best.dict).slice(0, 5).map((t) => `${t.dict.replace('DICT_', '')}:${t.id}`).join(', ');
    msg('tagMsg', `using ${best.dict.replace('DICT_', '')} ${same.length > 1 ? 'ids ' + idsText(same) + ' as one plate' : 'id ' + best.id}` +
        (others ? ` (also in the photo: ${others})` : ''), 'ok');
  } catch (e) { msg('tagMsg', 'tag detection failed: ' + e.message, 'err'); }
}
// ---- Calibrate depth (mono): a single camera gets distance from the tag's size in the image and the field of view,
// which is only GUESSED (65 deg); a wrong guess scales every distance and every push toward the camera. Holding the
// tag at a MEASURED distance fixes it: depth from solvePnP is proportional to the focal length, so
// f_new = f_old * d_measured / z_solved (averaged over 1 s; this works with a slightly tilted tag, unlike the tag's
// pixel size). Session 20261206115046 was calibrated with the box still at its 60 cm default while the phone was at
// ~34 cm: every distance after it was 76 % too far. So the distance has no default, the result is sanity-checked, it
// is remembered per camera, and logged as a session event.
const FOV_DEFAULT = 65;
function camKey() { const tr = S.stream && S.stream.getVideoTracks()[0]; return tr ? (tr.label || 'camera') + '|' + S.eyeW + 'x' + S.vh : null; }
// (prompt 270) the Kalman filter's tuning from /play-calibrate, per camera: process-noise scales {qP, qR} (S.kfTune)
function kfTunes() { try { return JSON.parse(localStorage.getItem('play.kfTune') || '{}'); } catch (e) { return {}; } }
function applyKfTune() {
  const c = kfTunes()[camKey()];
  S.kfTune = c ? { qP: c.qP, qR: c.qR } : null;
}
function saveKfTune(t) {
  const all = kfTunes(); if (t) all[camKey()] = { ...t, at: new Date().toISOString() }; else delete all[camKey()];
  try { localStorage.setItem('play.kfTune', JSON.stringify(all)); } catch (e) { /* ignore */ }
  applyKfTune();
}
function depthCals() { try { return JSON.parse(localStorage.getItem('play.depthCal') || '{}'); } catch (e) { return {}; } }
function applyDepthCal() {                            // on camera start: this camera's own calibration, if any
  const c = depthCals()[camKey()];
  if (S.mode === 'mono' && c) { $('fov').value = c.fov; $('fovVal').textContent = (+c.fov).toFixed(1); }
  depthStatus();
}
function depthStatus() {
  const el = $('depthStatus'); if (!el) return;
  const c = S.running ? depthCals()[camKey()] : null;
  const calibrated = !!c || S.mode === 'sbs';
  el.innerHTML = S.mode === 'sbs' ? 'Depth: from the stereo calibration.'
    : c ? `Depth: calibrated for this camera (field of view ${(+c.fov).toFixed(1)}&deg;, at ${c.dist_cm} cm).`
    : `Depth: <b>not calibrated</b> (field of view guessed ${$('fov').value}&deg;): distances and forward reach may be off.`;
  $('fovCal').classList.toggle('adv', calibrated);      // Simple mode shows the button until this camera is calibrated
}
function calibrateDepth() {
  if (S.mode !== 'mono') { msg('ctlMsg', 'stereo uses the calibration file; depth calibration is for mono', 'err'); return; }
  $('calDist').value = ''; $('calMsg').textContent = ''; $('calDlg').style.display = 'block'; $('calDist').focus();
}
async function runDepthCal() {
  const d = parseFloat($('calDist').value) / 100;
  if (!(d >= 0.15 && d <= 3)) { msg('calMsg', 'type the distance you measured (15-300 cm)', 'err'); return; }
  if (!S.running) { msg('calMsg', 'start the camera first', 'err'); return; }
  msg('calMsg', 'hold still ...', '');
  const zs = [], t0 = performance.now();
  while (performance.now() - t0 < 1000) {               // the raw solved depth of the tag, 1 s
    await new Promise((r) => setTimeout(r, 40));
    const m = S.last && S.last.meas; if (m) zs.push(m.p[2]);
  }
  if (zs.length < 8) { msg('calMsg', 'the tag was not seen steadily: hold it in view, facing the camera', 'err'); return; }
  zs.sort((a, b) => a - b);
  const z = zs[Math.floor(zs.length / 2)], spread = zs[Math.floor(zs.length * 0.9)] - zs[Math.floor(zs.length * 0.1)];
  if (spread > 0.1 * z) { msg('calMsg', `the tag moved (${(spread * 100).toFixed(0)} cm over the second): hold it still and retry`, 'err'); return; }
  const fovOld = parseFloat($('fov').value) * Math.PI / 180, fOld = (S.procW / 2) / Math.tan(fovOld / 2);
  const f = fOld * d / z, fov = 2 * Math.atan((S.procW / 2) / f) * 180 / Math.PI;
  if (!(fov >= 35 && fov <= 100)) {
    msg('calMsg', `that gives a field of view of ${fov.toFixed(0)} deg, which no webcam has: check the distance (the tag was solved at ${(z * 100).toFixed(0)} cm with the current setting) and the tag size`, 'err');
    return;
  }
  $('fov').value = fov.toFixed(1); $('fovVal').textContent = fov.toFixed(1); saveSettings();
  const all = depthCals(); all[camKey()] = { fov: +fov.toFixed(2), dist_cm: Math.round(d * 100), tag_m: S.tagM, at: new Date().toISOString() };
  try { localStorage.setItem('play.depthCal', JSON.stringify(all)); } catch (e) { /* ignore */ }
  const ev = { type: 'calibrate_depth', t: performance.now() / 1000, fov_before: +(fovOld * 180 / Math.PI).toFixed(2), fov: +fov.toFixed(2),
               dist_m: d, solved_before_m: +z.toFixed(3), tag_m: S.tagM };
  S.events.push(ev); S.frameEvents.push(ev);
  if (S.recording) S.recording.meta.depth_calibration = ev;
  msg('calMsg', `done: field of view ${fov.toFixed(1)} deg (was ${(fovOld * 180 / Math.PI).toFixed(1)}); the tag was at ${(z * 100).toFixed(0)} cm before, now ${(d * 100).toFixed(0)} cm`, 'ok');
  depthStatus();
}
function resetDepthCal() {
  $('fov').value = FOV_DEFAULT; $('fovVal').textContent = FOV_DEFAULT; saveSettings();
  const all = depthCals(); delete all[camKey()];
  try { localStorage.setItem('play.depthCal', JSON.stringify(all)); } catch (e) { /* ignore */ }
  msg('calMsg', `reset to the ${FOV_DEFAULT} deg guess`, 'ok'); depthStatus();
}

// ------------------------------------------------------------------------------------------------ wiring
// ------------------------------------------------------------------------------------------------ mobile controller
// /play-record-mobile and /play-sandbox-mobile: no camera, no tag. The phone itself is the hilt:
//   orientation  the phone's orientation sensor (gyro-fused: RelativeOrientationSensor where the browser has it, else
//                deviceorientation), relative to the pose at Neutral (= the middle guard), x rotation gain
//   pan / depth  ONE finger dragged on the 3D view: left / right = the hands sideways, up = forward (extend), down = back
//   height       the see-through slider on the left edge (left thumb; it stays where you leave it), or TWO fingers
//                dragged up / down; and an arm model: the hands rise as the blade goes up and back over
//                the shoulder (a wind-up), as real hands do (the phone has no way to know where the hands are)
// Moving the phone itself through space does nothing: its accelerometer cannot give a position (double integration
// drifts metres within seconds), so translation comes from the fingers only.
const MOBILE_M = location.pathname.match(/^\/play-(record|sandbox)-mobile\/?$/) || (/^\/play-tutorial\/?$/.test(location.pathname) ? [0, 'tutorial'] : null);
const MOBILE = !!MOBILE_M, MOBILE_MODE = MOBILE_M ? MOBILE_M[1] : null;   // 'record' | 'sandbox' | 'tutorial' (play_tutorial.js)
const MOB = { on: false, q: null, qN: null, qM: null, src: '', n: 0, tN: 0, rate: 0, tLast: 0,
              base: new THREE.Vector3(), elev: 0, elevPtr: null, ptr: new Map(), lastTap: 0, tPose: 0, tipPrev: null, speed: 0 };
const MOB_PAN = 0.40, MOB_DEPTH = 0.50, MOB_H = 0.35;      // m per drag of half the screen's short side (x scale)
const MOB_LIM = { x: [-0.45, 0.45], y: [-0.25, 0.45], z: [-0.55, 0.20] };   // hand offsets (avatar: -z = forward)
const D2R = Math.PI / 180;
const mobVal = (id, d) => { const v = parseFloat(($(id) || {}).value); return Number.isFinite(v) ? v : d; };
function clampOff(v) {
  v.x = Math.min(MOB_LIM.x[1], Math.max(MOB_LIM.x[0], v.x));
  v.y = Math.min(MOB_LIM.y[1], Math.max(MOB_LIM.y[0], v.y));
  v.z = Math.min(MOB_LIM.z[1], Math.max(MOB_LIM.z[0], v.z));
  return v;
}
function mobSample(q) {                                    // device -> earth (x east, y north, z up)
  MOB.q = q; MOB.n++; MOB.tLast = performance.now() / 1000;
  if (MOB.tLast - MOB.tN >= 1) { MOB.rate = MOB.n / (MOB.tLast - MOB.tN); MOB.n = 0; MOB.tN = MOB.tLast; }
  if (!MOB.qN) mobNeutral();
}
function mobNeutral() {                                    // this orientation = the middle guard; hands back to rest
  if (!MOB.q) { msg('mobMsg', 'no orientation yet: tap Motion first', 'err'); return false; }
  MOB.qN = MOB.q.clone();
  // forward = where the back of the phone points (screen toward you), levelled; held flat: where its top points
  const back = new THREE.Vector3(0, 0, -1).applyQuaternion(MOB.q), top = new THREE.Vector3(0, 1, 0).applyQuaternion(MOB.q);
  let f = new THREE.Vector3(back.x, back.y, 0);
  if (f.length() < 0.5) f = new THREE.Vector3(top.x, top.y, 0);
  f.normalize();
  const up = new THREE.Vector3(0, 0, 1), right = f.clone().cross(up);
  MOB.qM = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(right, up, f.clone().negate())).invert();   // earth -> avatar
  mobGuard(); MOB.glide = 'pending';
  dispatchEvent(new CustomEvent('shinai-neutral', { detail: { turn: true } }));   // the record page drops its snap offset
  S.ease = null;
  msg('mobMsg', 'neutral set: the phone as held now = the middle guard', 'ok');
  return true;
}
// the hands back to the guard: also re-anchors fingers still down (a side switch mid-drag: lifting that thumb used
// to add the whole drag back on, 55 cm forward at the next start pose - prompt 250)
function mobGuard() { MOB.base.set(0, 0, 0); mobElevSet(0); for (const p of MOB.ptr.values()) { p.x0 = p.x; p.y0 = p.y; } }
// (prompt 270) move the hands by d (avatar frame of the fencer, m) as if the fingers had dragged them: the base offset
// (x, z) and the height slider (y), within the reach limits. -> the part actually applied. The record page's snap
// uses it, so a start pose far from the guard (the end of a lunge) is reached through the finger offset and a swipe
// brings the hands back on the same scale, instead of a fixed snap offset the limits could not undo (wvm8zt tempos 3-5:
// snaps of 53-77 cm, and pulling back stopped 20 cm behind the snapped pose)
function mobShift(d) {
  const b0 = MOB.base.clone(), e0 = MOB.elev;
  MOB.base.x += d.x; MOB.base.z += d.z; clampOff(MOB.base);
  mobElevSet(MOB.elev + d.y);
  // the total offset (base + elevation) is clamped as a whole too: keep the elevation inside what is left
  return new THREE.Vector3(MOB.base.x - b0.x, MOB.elev - e0, MOB.base.z - b0.z);
}
function dragOff() {                                       // the offset of the fingers down now, since they landed
  const P = [...MOB.ptr.values()], o = new THREE.Vector3();
  if (!P.length) return o;
  const u = 0.5 * Math.min(innerWidth, innerHeight) / mobVal('mobScale', 1);
  const dx = P.reduce((s, p) => s + p.x - p.x0, 0) / P.length, dy = P.reduce((s, p) => s + p.y - p.y0, 0) / P.length;
  o.x = dx / u * MOB_PAN;
  if (P.length === 1) o.z = dy / u * MOB_DEPTH;             // finger up (dy < 0) = forward (-z)
  else o.y = -dy / u * MOB_H;                              // two fingers up = hands up
  return o;
}
function foldDrag() { MOB.base = clampOff(MOB.base.add(dragOff())); for (const p of MOB.ptr.values()) { p.x0 = p.x; p.y0 = p.y; } }
function mobPointer(e) {
  e.preventDefault();
  const now = performance.now() / 1000;
  if (e.type === 'pointerdown') {
    foldDrag();
    try { e.target.setPointerCapture(e.pointerId); } catch (err) { /* ignore */ }
    MOB.ptr.set(e.pointerId, { x0: e.clientX, y0: e.clientY, x: e.clientX, y: e.clientY, t0: now, sx: e.clientX, sy: e.clientY });
  } else if (e.type === 'pointermove') {
    const p = MOB.ptr.get(e.pointerId); if (p) { p.x = e.clientX; p.y = e.clientY; }
  } else {                                                 // up / cancel
    const p = MOB.ptr.get(e.pointerId); if (!p) return;
    p.x = e.clientX; p.y = e.clientY;
    foldDrag(); MOB.ptr.delete(e.pointerId);
    const tap = now - p.t0 < 0.25 && Math.hypot(p.x - p.sx, p.y - p.sy) < 12;
    if (tap && !MOB.ptr.size) {                            // double tap: the hands back to the guard
      if (now - MOB.lastTap < 0.35) { mobGuard(); MOB.glide = 'pending'; MOB.lastTap = 0; dispatchEvent(new CustomEvent('shinai-neutral', { detail: { turn: false } })); } else MOB.lastTap = now;
    }
  }
}
// the height slider (left thumb): drag it up / down = the hands up / down, relative (touching does not jump); it holds
// its height when you let go (also in 'glide back' mode); double-tap on the view / Neutral puts it back to 0
function mobElevSet(v) {
  MOB.elev = Math.min(MOB_LIM.y[1], Math.max(MOB_LIM.y[0], v));
  const el = $('mElev'); if (!el) return;
  const H = el.clientHeight, k = el.querySelector('.knob'), z = el.querySelector('.zero'), span = MOB_LIM.y[1] - MOB_LIM.y[0];
  const yOf = (e) => (MOB_LIM.y[1] - e) / span * (H - 36);   // top of the knob, px
  k.style.top = `${yOf(MOB.elev)}px`; z.style.top = `${yOf(0) + 18}px`;
}
function mobElevPointer(e) {
  e.preventDefault(); e.stopPropagation();
  const el = $('mElev');
  if (e.type === 'pointerdown') {
    if (MOB.elevPtr !== null) return;
    try { el.setPointerCapture(e.pointerId); } catch (err) { /* ignore */ }
    MOB.elevPtr = { id: e.pointerId, y0: e.clientY, e0: MOB.elev }; el.classList.add('on');
  } else if (MOB.elevPtr && e.pointerId === MOB.elevPtr.id) {
    const span = MOB_LIM.y[1] - MOB_LIM.y[0], px = Math.max(40, el.clientHeight - 36);
    // the full track = the full height range, x the finger distance scale
    mobElevSet(MOB.elevPtr.e0 - (e.clientY - MOB.elevPtr.y0) / px * span * mobVal('mobScale', 1));
    if (e.type !== 'pointermove') { MOB.elevPtr = null; el.classList.remove('on'); }
  }
}
function mobPose(t) {
  if (!MOB.q || !MOB.qN) return null;
  const qW = MOB.q.clone().multiply(MOB.qN.clone().invert());                        // the turn since neutral (earth)
  const qRel = scaleTurn(MOB.qM.clone().multiply(qW).multiply(MOB.qM.clone().invert()), mobVal('mobRotGain', 1.5));
  const q = qRel.multiply(Q_NEUTRAL);
  if ($('mobRelease') && $('mobRelease').value === 'return' && !MOB.ptr.size) {   // let go: the hands glide back
    const dt = Math.min(0.1, t - (MOB.tPose || t)); MOB.base.multiplyScalar(Math.exp(-dt / 0.15));
  }
  MOB.tPose = t;
  const off = clampOff(MOB.base.clone().add(dragOff()).add(new THREE.Vector3(0, MOB.elev, 0)));
  // arm model: the hands rise as the blade points up (vs the guard) and further as it goes back over the shoulder
  const d = new THREE.Vector3(0, 1, 0).applyQuaternion(q), d0 = new THREE.Vector3(0, 1, 0).applyQuaternion(Q_NEUTRAL);
  const lift = Math.min(0.45, Math.max(-0.15, mobVal('mobArm', 1) * (0.45 * (d.y - d0.y) + 0.25 * Math.max(0, d.z))));
  MOB.lift = lift; MOB.off = off;
  // (prompt 252) the blade turns about the TOP hand (the right / lead hand just below the tsuba), not the pommel: that
  // hand stays where the fingers put it and the pommel swings, as in a real cut (before, the pommel was the pivot and
  // the top hand, guard and the whole blade swept around it)
  const top = HANDLE - 0.05 - 0.06, up0 = new THREE.Vector3(0, 1, 0);
  const pivot = HAND_REST.clone().addScaledVector(up0.clone().applyQuaternion(Q_NEUTRAL), top).add(new THREE.Vector3(off.x, off.y + lift, off.z));
  return mobGlide({ hand: pivot.addScaledVector(up0.applyQuaternion(q), -top), q }, t);
}
// (prompt 254) Neutral / double-tap: the sword GLIDES back to the guard (NEUT_V m/s, NEUT_W deg/s) and the phone keeps
// steering it meanwhile. Before, the pose jumped there in one frame and the speed limiter swept the blade through
// at 12 m/s, into the other blade (session 20261209024934_r9lyaw, 11.63 s: 172 deg / 31 cm in one frame, then bound)
const NEUT_V = 1.2, NEUT_W = 240;
function mobGlide(p, t) {
  const g = MOB.glide, last = MOB.lastPose;
  MOB.lastPose = { hand: p.hand.clone(), q: p.q.clone(), t };
  if (!g) { MOB.lastPose.out = p; return p; }
  if (g === 'pending') {
    if (!last || !last.out) { MOB.glide = null; return p; }
    MOB.glide = { dh: last.out.hand.clone().sub(p.hand), dq: last.out.q.clone().multiply(p.q.clone().invert()), t };
  }
  const e = MOB.glide, dt = Math.max(0, Math.min(0.1, t - e.t)); e.t = t;
  const L = e.dh.length(); if (L > 0) e.dh.multiplyScalar(Math.max(0, L - NEUT_V * dt) / L);
  const a = 2 * Math.acos(Math.min(1, Math.abs(e.dq.w))) * 180 / Math.PI;
  if (a > 0.01) e.dq = new THREE.Quaternion().slerp(e.dq, Math.max(0, a - NEUT_W * dt) / a);
  if (e.dh.length() < 1e-4 && a < 0.05) { MOB.glide = null; MOB.lastPose.out = p; return p; }
  const out = { hand: p.hand.clone().add(e.dh), q: e.dq.clone().multiply(p.q) };
  MOB.lastPose.out = out;
  return out;
}
function mobFrame() {
  if (!MOB.on) return;
  const t = performance.now() / 1000;
  S.frameNo = (S.frameNo || 0) + 1;
  S.frameTimes.push(t); while (S.frameTimes.length > 30) S.frameTimes.shift();
  if (S.frameTimes.length > 1) S.fps = (S.frameTimes.length - 1) / (S.frameTimes[S.frameTimes.length - 1] - S.frameTimes[0]);
  const { pose, tip: tipT } = stepSword(mobPose(t), t, null);
  if (S.recording) mobRecord(t, pose, tipT);
  if (pose) {
    const tip = TIP_LOCAL.clone().applyQuaternion(pose.q).add(pose.hand);
    if (MOB.tipPrev) MOB.speed = 0.8 * MOB.speed + 0.2 * tip.distanceTo(MOB.tipPrev.p) / Math.max(1e-3, t - MOB.tipPrev.t);
    MOB.tipPrev = { p: tip, t };
  }
  mobHud(t);
  requestAnimationFrame(mobFrame);
}
function mobHud(t) {
  const o = MOB.off || new THREE.Vector3(), cm = (x) => (x * 100).toFixed(0);
  const stale = MOB.q && t - MOB.tLast > 0.5;
  $('hud').textContent = [
    MOB.q ? `motion: ${MOB.src} ${MOB.rate.toFixed(0)} Hz${stale ? '  (NO NEW READINGS)' : ''}   fps ${S.fps.toFixed(0)}` : 'tap Motion to start',
    MOB.q ? `hands: side ${cm(o.x)}  fwd ${cm(-o.z)}  up ${cm(o.y)} + arm ${cm(MOB.lift || 0)} cm   tip ${MOB.speed.toFixed(1)} m/s` : '',
    S.recording ? `REC ${(t - S.recording.t0).toFixed(1)} s` : (MOB.note && t < MOB.noteUntil ? MOB.note : ''),
    !S.modeHook && (S.hits || S.parries) ? `hits: ${S.hits}   beats: ${S.beats || 0}   bumps: ${S.bumps || 0}` +
      (S.events.length ? `   last: ${eventText(S.events[S.events.length - 1])}` : '') : '',
  ].filter(Boolean).join('\n');
}
// sandbox sessions from the phone: the same session format and upload as the camera sandbox (no camera, no feed);
// play_hits.py picks their hits up like any other session's
function mobRecord(t, pose, tip) {
  const f = { t: r6(t - S.recording.t0), fn: S.frameNo, seen: !!(MOB.q && t - MOB.tLast < 0.5), src: 'phone' };
  if (pose && tip) { f.hand = pose.hand.toArray().map(r6); f.q_sword = pose.q.toArray().map(r6); f.tip = tip.toArray().map(r6); }
  else f.no_pose = 1;
  if (pose && S.stuck) { f.stuck = 1; f.tip_shown = S.tipShown.toArray().map(r6); }
  if (MOB.q) f.dev_q = MOB.q.toArray().map(r6);
  if (MOB.off) f.fingers = { n: MOB.ptr.size, off: MOB.off.toArray().map(r6), elev: r6(MOB.elev), arm_lift: r6(MOB.lift || 0) };
  if (S.frameEvents.length) f.events = S.frameEvents.map((e) => ({ ...e, t: r6(e.t - S.recording.t0) }));
  if (opp.visible) f.opponent = 1;
  S.recording.frames.push(f);
}
function mobNote(txt, s = 5) { MOB.note = txt; MOB.noteUntil = performance.now() / 1000 + s; }
async function mobRecToggle() {
  if (S.recording) {                                      // stop: saved in this browser, then uploaded
    const id = S.recording.meta.session_id;
    $('mRec').textContent = 'Rec'; $('mRec').classList.remove('primary');
    await stopRecording();
    mobNote('uploading the session ...', 30);
    await upload(id);
    mobNote($('recMsg').textContent, 6);
    return;
  }
  if (!MOB.on) { msg('mobMsg', 'tap Motion first', 'err'); mobNote('tap Motion first'); return; }
  const id = new Date().toISOString().replace(/[-:T.]/g, '').slice(0, 14) + '_' + Math.random().toString(36).slice(2, 8);
  S.recording = {
    t0: performance.now() / 1000, frames: [],
    meta: {
      session_id: id, app_version: VERSION, created: new Date().toISOString(), player: $('player').value.trim(),
      user_agent: navigator.userAgent, synthetic_opponent: opp.visible, opponent: opp.visible ? 'mirror avatar (still)' : 'post',
      input: inputMeta(), camera: { mode: 'phone', label: 'none: phone motion + touch (/play-sandbox-mobile)' },
      tag: { dict: '', ids: '', layout: null }, phone: null, video: null,
      controller: { filter: 'phone-gyro', rot_gain: mobVal('mobRotGain', 1.5), arm_model: mobVal('mobArm', 1),
                    drag_scale: mobVal('mobScale', 1), release: $('mobRelease').value },
      opponent_mirror: { distance_m: OPP_D, pose: 'still, middle guard (mirror of the avatar)', shown_at_start: opp.visible },
      target: { type: 'post', x: POST.x, z: POST.z, radius_m: POST.r, height_m: POST.h, hit_min_tip_speed_mps: HIT_SPEED },
      events_doc: 'frames[].events: {type: hit | parry (kind beat | bump), t (s), target + part, kind, name, rating, speed_mps, at}; judged on the SHOWN sword',
      frames_doc: 'phone page (no camera): t s since start; seen = orientation readings fresh; hand / q_sword / tip = avatar frame ' +
                  '(three.js: x right, y up, -z forward, m); dev_q = the phone orientation (device -> earth, xyzw); fingers = ' +
                  '{n down, off = hand offset from the fingers (m, avatar frame), arm_lift = the arm model\'s height (m)}',
    },
  };
  $('mRec').textContent = 'Stop'; $('mRec').classList.add('primary');
  autosaveTimer = setInterval(() => saveSession(S.recording, true), 5000);
}
function startOrientationEvents() {
  if (MOB.doOn) return;
  MOB.doOn = true; MOB.src = 'deviceorientation';
  window.addEventListener('deviceorientation', (e) => {
    if (e.alpha === null || e.beta === null) return;
    // W3C: device -> earth = Rz(alpha) Rx(beta) Ry(gamma) = three.js Euler order 'ZXY'
    mobSample(new THREE.Quaternion().setFromEuler(new THREE.Euler(e.beta * D2R, e.gamma * D2R, e.alpha * D2R, 'ZXY')));
  });
}
async function mobStart() {
  if (MOB.on) {                                          // Neutral; in a record countdown it is the SNAP (prompt 255):
    const snap = window.__playAPI && window.__playAPI.snapHook;   // the pose held now becomes the start pose
    if (!(snap && snap())) mobNeutral();             // the record page folds the snap's hand offset into the fingers (mobShift)
    return;
  }
  try {                                                    // iOS: the permission must be asked from a tap
    if (typeof DeviceOrientationEvent !== 'undefined' && typeof DeviceOrientationEvent.requestPermission === 'function') {
      const r = await DeviceOrientationEvent.requestPermission();
      if (r !== 'granted') MOB.permNote = 'motion access was not granted: allow Motion & Orientation for this site (iOS: Settings > Safari)';
    }
  } catch (e) { msg('mobMsg', 'motion access failed: ' + e.message + ' (the page must be opened over https)', 'err'); return; }
  let sensor = false;
  if ('RelativeOrientationSensor' in window) {            // gyro + accelerometer only: no compass jumps near metal
    try {
      const s = new window.RelativeOrientationSensor({ frequency: 60, referenceFrame: 'device' });
      s.addEventListener('reading', () => { const [x, y, z, w] = s.quaternion; mobSample(new THREE.Quaternion(x, y, z, w)); });
      s.addEventListener('error', () => { try { s.stop(); } catch (e) { /* ignore */ } startOrientationEvents(); });
      s.start(); MOB.sensor = s; MOB.src = 'gyro sensor'; sensor = true;
    } catch (e) { sensor = false; }
  }
  if (!sensor) startOrientationEvents();
  setTimeout(() => { if (!MOB.q) { if (MOB.src !== 'deviceorientation') startOrientationEvents(); setTimeout(() => { if (!MOB.q) msg('mobMsg', MOB.permNote || 'no orientation readings: this browser / device has no gyro access (open the page over https on a phone)', 'err'); }, 1500); } }, 1000);
  try { if (document.documentElement.requestFullscreen) await document.documentElement.requestFullscreen(); } catch (e) { /* iOS: none */ }
  try { if (screen.orientation && screen.orientation.lock) await screen.orientation.lock('portrait'); } catch (e) { /* lock rotation by hand */ }
  MOB.on = true; S.running = true; MOB.tN = performance.now() / 1000;
  $('mMotion').textContent = 'Neutral'; $('mMotion').classList.remove('primary');
  msg('mobMsg', 'hold the phone in your guard (screen toward you) and tap Neutral if it is not', 'ok');
  requestAnimationFrame(mobFrame);
}
function mobInit() {
  document.body.classList.add('mobile');
  const sandbox = MOBILE_MODE === 'sandbox';
  document.title = sandbox ? 'Play Sandbox (mobile)' : 'Play Record (mobile)';
  if (MOBILE_MODE === 'tutorial') {                       // play_tutorial.js drives the page: the sandbox, then the record engine
    document.title = 'Play Tutorial (phone)';
    document.querySelector('#side h1').textContent = 'Play tutorial';
    document.querySelector('#side .sub').textContent = 'Learn to fence with the phone as the hilt, step by step.';
    for (const id of ['mStart', 'mTempo', 'mEnd', 'mPlay']) $(id).style.display = 'none';
  } else if (sandbox) {                                   // hit the post / the still mirror opponent: no exchange buttons
    document.querySelector('#side h1').textContent = 'Play sandbox (mobile)';
    document.querySelector('#side .sub').textContent = 'Practice cuts and thrusts on the post (or the still opponent) with the phone as the hilt.';
    for (const id of ['mStart', 'mTempo', 'mEnd', 'mPlay']) $(id).style.display = 'none';
    $('mOpp').style.display = '';
    const syncOpp = () => { $('mOpp').textContent = { opponent: 'Opponent', robot: 'Robot' }[S.oppMode] || 'Post'; };
    $('mOpp').onclick = () => { $('oppBtn').click(); syncOpp(); }; syncOpp();
    $('mRec').style.display = ''; $('mRec').onclick = mobRecToggle;
    const rf = $('recBtn').closest('fieldset');            // the sessions list (Upload / Download) in the drawer
    rf.style.display = ''; rf.querySelector('legend').textContent = 'Sessions (Rec on the bar; uploaded when you stop)';
    $('recBtn').closest('.row').style.display = 'none';
    for (const id of ['feedSel']) { $(id).style.display = 'none'; const l = document.querySelector(`label[for="${id}"]`); if (l) l.style.display = 'none'; }
    $('recMsg').textContent = 'Sessions stay in this browser until uploaded (Rec -> Stop uploads at once).';
    const ua = document.createElement('button'); ua.textContent = 'Upload / flush: send every saved session, then clear them here'; ua.style.width = '100%';
    ua.onclick = flushSessions;
    $('sessions').before(ua);
  }
  // the target distance belongs in the phone drawer (the controller panel is hidden here)
  const od = $('oppDist'), odl = document.querySelector('label[for="oppDist"]');
  if (od && odl) { $('mobilePanel').insertBefore(od, $('mobMsg')); $('mobilePanel').insertBefore(odl, od); }
  const keepRec = sandbox ? $('recBtn').closest('fieldset') : null;   // the sandbox's sessions list stays
  for (const fs of document.querySelectorAll('#side fieldset')) if (!['recordPanel', 'mobilePanel'].includes(fs.id) && fs !== keepRec) fs.style.display = 'none';
  $('mobilePanel').style.display = '';
  $('uiMode').style.display = 'none'; document.body.classList.remove('simple');
  const sc = $('scene');
  for (const ev of ['pointerdown', 'pointermove', 'pointerup', 'pointercancel']) sc.addEventListener(ev, mobPointer, { passive: false });
  sc.addEventListener('contextmenu', (e) => e.preventDefault());
  for (const ev of ['pointerdown', 'pointermove', 'pointerup', 'pointercancel']) $('mElev').addEventListener(ev, mobElevPointer, { passive: false });
  $('mMotion').onclick = mobStart;
  const proxy = { mStart: 'rdStart', mTempo: 'rdEndTempo', mEnd: 'rdEnd', mPlay: 'rdPlay' };
  for (const [m, r] of Object.entries(proxy)) $(m).onclick = () => $(r).click();
  if (!sandbox && MOBILE_MODE !== 'tutorial') { $('mUpload').style.display = ''; $('mUpload').onclick = () => { mobNote('uploading ...', 30); $('rdSync').click(); }; }
  $('side').prepend($('mClose'));                         // inside the drawer (#main is its own stacking layer)
  $('mMenu').onclick = () => document.body.classList.toggle('drawer');
  $('mClose').onclick = () => document.body.classList.remove('drawer');
  bindRange('mobScale', 'mobScaleVal'); bindRange('mobArm', 'mobArmVal'); bindRange('mobRotGain', 'mobRotGainVal');
  $('mobRelease').addEventListener('change', saveSettings);
  setFpv(true);
  resize(); window.addEventListener('orientationchange', () => setTimeout(() => { resize(); mobElevSet(MOB.elev); }, 300));
  window.addEventListener('resize', () => mobElevSet(MOB.elev)); mobElevSet(0);
  $('hud').textContent = 'tap Motion to start';
}
const inputMeta = () => (MOBILE
  ? { source: 'phone motion + touch', page: location.pathname, orientation: MOB.src, rot_gain: mobVal('mobRotGain', 1.5), arm_model: mobVal('mobArm', 1),
      drag_scale: mobVal('mobScale', 1), release: ($('mobRelease') || {}).value || 'stay' }
  : { source: 'aruco tag', tag: { dict: S.dictName, ids: S.tagIdsText, profile: S.profile }, phone_imu: !!S.phone });
function bindRange(id, out, fmt = (v) => v) { const f = () => { $(out).textContent = fmt($(id).value); saveSettings(); }; $(id).addEventListener('input', f); f(); }
function init() {
  for (const d of DICTS) { const o = document.createElement('option'); o.value = d; o.textContent = d.replace('DICT_', ''); $('dictSel').appendChild(o); }
  loadSettings();
  loadProfiles();
  $('swordProfile').addEventListener('change', () => { const v = $('swordProfile').value; if (v) applyProfile(v); else { applyProfile(''); resetLayout(); } });
  bindRange('fov', 'fovVal'); bindRange('gain', 'gainVal'); bindRange('rotGain', 'rotGainVal'); bindRange('smooth', 'smoothVal'); bindRange('ease', 'easeVal');
  const modeVis = () => { $('monoOpts').style.display = $('modeSel').value === 'mono' ? '' : 'none'; };
  $('modeSel').addEventListener('change', () => { modeVis(); saveSettings(); }); modeVis();
  for (const id of ['dictSel', 'tagId', 'tagMm']) $(id).addEventListener('change', () => { saveSettings(); if (S.cv) makeDetector(); });
  $('plateModel').addEventListener('change', () => { saveSettings(); resetLayout(); msg('tagMsg', 'plate model changed: the layout is learned again', 'ok'); });
  for (const id of ['procW', 'resSel', 'player', 'token', 'feedSel']) $(id).addEventListener('change', saveSettings);
  // one-time migration (the guided depth calibration): the old one-click calibration could leave a wrong field of view
  // in the settings (session 20261206115046), and processing width "auto" is the new default
  try {
    if (!localStorage.getItem('play.v4')) {
      if (!Object.keys(depthCals()).length) { $('fov').value = FOV_DEFAULT; $('fovVal').textContent = FOV_DEFAULT; }
      $('procW').value = 'auto'; saveSettings(); localStorage.setItem('play.v4', '1');
    }
    if (!localStorage.getItem('play.v6')) {             // (prompt 280) one distance: the post's (1.35 m unless changed)
      const st = JSON.parse(localStorage.getItem('play.settings') || '{}');
      $('oppDist').value = st.postDist !== undefined ? st.postDist : POST_D_DEFAULT; saveSettings(); localStorage.setItem('play.v6', '1');
    }
  } catch (e) { /* ignore */ }
  $('startCam').onclick = startCamera; $('stopCam').onclick = stopCamera;
  $('neutralMode').addEventListener('change', () => { saveSettings(); S.ease = null; });
  $('neutral').onclick = setNeutral; $('fovCal').onclick = calibrateDepth;
  $('calGo').onclick = runDepthCal; $('calReset').onclick = resetDepthCal; $('calClose').onclick = () => { $('calDlg').style.display = 'none'; };
  $('calDist').addEventListener('keydown', (e) => { if (e.key === 'Enter') runDepthCal(); });
  depthStatus();
  $('showTag').onclick = showTag;
  $('autoDetect').onclick = autoDetect;
  $('noticeUse').onclick = () => { $('useVisible').click(); $('notice').classList.remove('show'); };
  $('noticeAuto').onclick = () => { autoDetect(); $('notice').classList.remove('show'); };
  $('noticeX').onclick = () => { noticeMutedUntil = performance.now() / 1000 + 15; $('notice').classList.remove('show'); };
  $('useVisible').onclick = () => {
    if (!S.visibleIds.length) { msg('tagMsg', 'no tags of this dictionary in view', 'err'); return; }
    const ids = fillGaps(S.visibleIds);
    $('tagId').value = idsText(ids); saveSettings(); makeDetector();
    S.pendingNeutral = true;                        // this pose = the middle guard, as with Auto-detect
    msg('tagMsg', `using ${idsText(ids)}` + (ids.length > 1 ? ' as one plate: turn it slowly so every tag is learned' : '') +
        '; ' + neutralNote() + ' (N to set it again)', 'ok');
  };
  $('resetLayout').onclick = () => { resetLayout(); msg('tagMsg', 'plate layout cleared: it is learned again from the next frames', 'ok'); };
  $('resetView').onclick = resetView;
  // (prompt 298) three targets: the post, the still mirror opponent, the ROBOT (play_robot.js: the RL-SwordNet arm
  // holding a shinai, its grip point IK-following a target that circles in front of it)
  const OPP_LABEL = { post: 'Target: post', opponent: 'Target: opponent', robot: 'Target: robot' };
  const setOppMode = (mode) => {
    if (!OPP_LABEL[mode]) mode = 'post';
    // (prompt 300) the robot is the OPPONENT with another body: the same mechanics (its sword pose, blocks, binds, knocks,
    // the head target, recording); only the drawing changes: play_robot.js draws the arm holding a shinai IK-matched to
    // the opponent's (hidden) sword and a translucent sphere on the eye-level head target
    const robot = mode === 'robot';
    S.oppMode = mode; opp.visible = mode === 'opponent' || robot; post.visible = mode === 'post'; freePose = null;
    oppBody.visible = !robot; oppSword.visible = !robot; for (const h of oppHands) h.visible = !robot;
    $('oppBtn').textContent = OPP_LABEL[mode]; $('oppBtn').classList.toggle('on', mode !== 'post');
    if (S.recording && mode !== 'post') { S.recording.meta.synthetic_opponent = true; S.recording.meta.opponent = mode === 'robot' ? 'robot arm (RL-SwordNet, IK circle)' : 'mirror avatar (still)'; }
    try { localStorage.setItem('play.opp', mode); } catch (e) { /* ignore */ }
    dispatchEvent(new CustomEvent('play-opp-mode', { detail: { mode } }));
  };
  const setOpp = (on) => setOppMode(on ? 'opponent' : 'post');   // the record page's on / off
  S.setOppMode = setOppMode;
  $('oppBtn').onclick = () => setOppMode({ post: 'opponent', opponent: 'robot', robot: 'post' }[S.oppMode || 'post']);
  // Simple (default): camera, Auto-detect, Set neutral, Record / the exchange buttons; Advanced: every control
  const setUiMode = (m) => {
    document.body.classList.toggle('simple', m !== 'advanced');
    for (const b of document.querySelectorAll('#uiMode button')) b.classList.toggle('on', b.dataset.m === (m === 'advanced' ? 'advanced' : 'simple'));
    try { localStorage.setItem('play.uiMode', m); } catch (e) { /* ignore */ }
  };
  for (const b of document.querySelectorAll('#uiMode button')) b.onclick = () => setUiMode(b.dataset.m);
  try { setUiMode(localStorage.getItem('play.uiMode') || 'simple'); } catch (e) { setUiMode('simple'); }
  $('expMode').addEventListener('change', applyExposure);
  $('oppDist').addEventListener('input', () => { setOppDistance(parseFloat($('oppDist').value)); saveSettings(); });
  setOppDistance(parseFloat($('oppDist').value));
  $('expVal').addEventListener('input', () => { if ($('expMode').value === 'auto') $('expMode').value = 'manual'; applyExposure(); });
  $('filterSel').addEventListener('change', () => { S.filt = { p: null, q: null, tPrev: 0, dp: null }; S.kfRejects = 0; saveSettings(); });
  $('fpvBtn').onclick = () => setFpv(!FPV.on);
  try { setFpv(localStorage.getItem('play.fpv') !== '0'); } catch (e) { setFpv(true); }   // default: on
  try { const v = localStorage.getItem('play.opp'); setOppMode(v === '1' ? 'opponent' : v || 'post'); } catch (e) { setOppMode('post'); }
  bindRange('meyerSize', 'meyerSizeVal', (v) => parseFloat(v).toFixed(2));
  try { $('mirrorCam').checked = localStorage.getItem('play.mirror') !== '0'; } catch (e) { /* ignore */ }
  $('mirrorCam').addEventListener('change', () => { try { localStorage.setItem('play.mirror', $('mirrorCam').checked ? '1' : '0'); } catch (e) { /* ignore */ } });
  try { $('meyerOn').checked = localStorage.getItem('play.meyer') !== '0'; } catch (e) { /* ignore */ }
  $('meyerOn').addEventListener('change', () => { try { localStorage.setItem('play.meyer', $('meyerOn').checked ? '1' : '0'); } catch (e) { /* ignore */ } });
  $('armSel').addEventListener('change', () => { for (const m of ARM_MESHES) m.visible = armsMode() === 'ik'; saveSettings(); });
  for (const m of ARM_MESHES) m.visible = armsMode() === 'ik';
  const op = () => { for (const m of AVATAR_MATS) m.opacity = parseFloat($('avOpacity').value); $('avOpacityVal').textContent = $('avOpacity').value; saveSettings(); };
  $('avOpacity').addEventListener('input', op); op(); $('uploadTagBtn').onclick = () => $('tagFile').click();
  $('tagFile').onchange = () => { if ($('tagFile').files[0]) uploadTagPhoto($('tagFile').files[0]); $('tagFile').value = ''; };
  $('recBtn').onclick = () => (S.recording ? stopRecording() : startRecording());
  window.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
    if (e.key === 'n' || e.key === 'N') setNeutral();
    if (e.key === 'v' || e.key === 'V') setFpv(!FPV.on);
    if ((e.key === 'a' || e.key === 'A') && S.running) autoDetect();
    if ((e.key === 'r' || e.key === 'R') && !$('recBtn').disabled) $('recBtn').click();
  });
  navigator.mediaDevices && navigator.mediaDevices.enumerateDevices && listCameras().catch(() => {});
  $('camRescan').addEventListener('click', () => listCameras(true).catch((e) => msg('camMsg', 'rescan: ' + e.message, 'err')));
  $('camFind').addEventListener('input', () => listCameras().catch(() => {}));
  $('camSel').addEventListener('change', () => camPicked(true));
  renderSessions();
  pollPhones(); setInterval(pollPhones, 3000);
  (function loop() {
    const now = performance.now() / 1000;
    bob(now, !!(S.running && ((S.filt.p && now - S.filt.tPrev < 0.5) || MOB.on)));
    updateMeyer3d();
    updateFlash(now);
    updatePopups(now);
    if (!S.modeHook) {                                  // sandbox: the still opponent's blade, knocked by contacts
      const ok = knockAt(S.oppKnock, now);
      opp.updateMatrixWorld(true);
      oppSword.position.copy(HAND_REST); oppSword.quaternion.copy(Q_NEUTRAL);
      if (ok) oppSword.position.add(opp.worldToLocal(opp.localToWorld(new THREE.Vector3()).add(ok)));
    }
    if (FPV.on) applyFpv(); else orbit.update();
    // at most ~60 fps (a 120-144 Hz display would otherwise render 2x as often as anything changes)
    if (now - (S.lastRender || 0) >= 1 / 62) {
      const r0 = performance.now(); renderer.render(scene, camera);
      if (S.onRender) S.onRender(renderer.domElement, now);   // (prompt 401) the gallery's GIF recorder grabs the frame here
      S.renderMs = S.renderMs ? 0.9 * S.renderMs + 0.1 * (performance.now() - r0) : performance.now() - r0;
      S.renderN = (S.renderN || 0) + 1; S.lastRender = now;
    }
    requestAnimationFrame(loop);
  })();
  if (MOBILE) { mobInit(); return; }
  loadCV().then((box) => { S.cv = box.cv; S.ready = !!(box.cv && box.cv.Mat); $('hud').textContent = 'OpenCV.js ready: start the camera'; })
    .catch((e) => { $('hud').textContent = 'OpenCV.js failed to load: ' + e.message; });
}
function setNeutral() {
  if (!S.filt.p) { msg('ctlMsg', 'the tag is not seen: hold it in view first', 'err'); return; }
  S.neutral = { p: S.filt.p.slice(), q: S.filt.q.clone(), auto: false };
  S.backAvg = undefined;
  msg('ctlMsg', $('neutralMode').value === 'held' ? 'neutral set: this pose is the middle guard'
    : 'neutral position set (orientation: tag upright, facing the camera)', 'ok');
}
// what play_record.js (the /play-record-data mode) builds on
window.__playAPI = { S, THREE, scene, camera, orbit, avatar, body, sword, ghost, hands, opp, oppBody, oppSword, oppHands,
  oppMat, post, filterPose, easePose, gripHint, connectPhone, rtcState: () => (S.rtc ? S.rtc.state : null), imuCoast, learnLayout, resetLayout, layout: () => S.layout, HAND_REST, Q_NEUTRAL, HANDLE, BLADE, TIP_LOCAL, BLADE_R, get OPP_D() { return OPP_D; }, setOppDistance, setPostDistance, POST, userOppDistance: () => parseFloat($('oppDist').value), controllerPose, setNeutral: () => setNeutral(),
  vignette, msg, $, resetView, VIEW0, FPV, setFpv, MOBILE, MOBILE_MODE, MOB, mobNote, stepSword,
  kalmanPose, startRecording, stopRecording, upload, runDepthCal, camKey, saveSettings, intrinsics, saveKfTune, kfTunes, depthCals,
  setOpp: (on) => { if (S.setOppMode) S.setOppMode(on ? 'opponent' : 'post'); }, mobStart, oppMode: () => S.oppMode,
  setOppMode: (m) => { if (S.setOppMode) S.setOppMode(m); },
  SWORD_KG, KNOCK_T, effMass, bladeImpulse, blockHolds, knockOf, knockAt, bladePoint, swordFollow, SWING_MAX, NEUT_V, NEUT_W, mobPose, mobNeutral, mobElevSet, mobGuard, mobShift, inputMeta };
init();
window.dispatchEvent(new Event('play-api-ready'));

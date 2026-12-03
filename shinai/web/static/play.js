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
const SETTINGS = ['modeSel', 'resSel', 'fov', 'procW', 'dictSel', 'tagId', 'tagMm', 'gain', 'smooth', 'player', 'calDist', 'feedSel', 'avOpacity', 'armSel', 'meyerSize'];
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
  const refine = new cv.aruco_RefineParameters(10, 3, true);
  S.detector = new cv.aruco_ArucoDetector(dict, params, refine);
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
// tracked plate with the layout taken from THIS frame (then refined as the plate moves); this pose = neutral.
const dictCache = {};
function detectorFor(name) {
  if (!dictCache[name]) {
    const cv = S.cv, params = new cv.aruco_DetectorParameters();
    if (cv.CORNER_REFINE_SUBPIX !== undefined) params.cornerRefinementMethod = cv.CORNER_REFINE_SUBPIX;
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
  let best = null;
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
      } finally { [corners, ids, rej].forEach((m) => m.delete()); }
    }
  } finally { src.delete(); gray.delete(); }
  if (!best) { msg('tagMsg', 'auto-detect: no tag of any dictionary in view', 'err'); return; }
  // a tag hidden at this moment (a finger, the frame edge) is still part of the plate: fill gaps of up to 2 ids
  const got = [...new Set(best.found.map((f) => f.id))].sort((a, b) => a - b), want = fillGaps(got);
  $('dictSel').value = best.name; $('tagId').value = idsText(want); saveSettings();
  makeDetector();                                    // new ids / dictionary: the layout starts empty
  const { K, D } = intrinsics(0);
  const ms = best.found.map((f) => ({ ...f, side: sideOf(f.pts), ...(ippe(f.pts, K, D) || {}) })).filter((m) => m.R);
  seedLayout(ms);
  S.pendingNeutral = true;
  S.autoInfo = { at: new Date().toISOString(), dict: best.name, ids: idsText(want), seen: idsText(got), seeded: ms.length };
  msg('tagMsg', `auto-detect: ${best.name.replace('DICT_', '')} ${S.autoInfo.ids} (${ms.length} in view${want.length > got.length ? ', gaps filled' : ''}${ms.length > 1 ? ', one plate' : ''}); ` +
      'layout from this frame, refined as you move; this pose = neutral', 'ok');
}
function fillGaps(ids) {                           // [100,102,103] -> [100,101,102,103]: gaps of up to 2 ids
  const got = [...new Set(ids)].sort((a, b) => a - b), want = [];
  got.forEach((id, i) => { want.push(id); if (i + 1 < got.length && got[i + 1] - id <= 3) for (let j = id + 1; j < got[i + 1]; j++) want.push(j); });
  return want;
}
function seedLayout(ms) {                           // layout straight from one frame (usable at once, refined later)
  if (!ms.length) return;
  const L = S.layout, r = ms.reduce((x, y) => (x.side > y.side ? x : y));
  L.ref = r.id; L.rel = { [r.id]: { q: new THREE.Quaternion(), t: [0, 0, 0], n: LOCK, locked: true, samples: [] } };
  const qInv = matToQuat(r.R).invert();
  for (const m of ms) {
    if (m.id === r.id) continue;
    const q = qInv.clone().multiply(matToQuat(m.R)), t = new THREE.Vector3(...sub(m.t, r.t)).applyQuaternion(qInv).toArray();
    L.rel[m.id] = { q, t, n: LEARNED, seeded: true, samples: [{ q: q.clone(), t: t.slice() }] };
  }
}
function resetLayout() { for (const k in lastPlate) delete lastPlate[k]; S.layout = { ref: null, rel: {} }; S.neutral = null; S.filt = { p: null, q: null, tPrev: 0, dp: null }; }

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
    const sx = pw / cw, sy = ph / ch;
    const K0 = (eye === 0 ? c.K1 : c.K2).flat();
    return { K: [K0[0] * sx, 0, K0[2] * sx, 0, K0[4] * sy, K0[5] * sy, 0, 0, 1], D: (eye === 0 ? c.D1 : c.D2).flat() };
  }
  const fov = parseFloat($('fov').value) * Math.PI / 180;
  const f = (pw / 2) / Math.tan(fov / 2);
  return { K: [f, 0, pw / 2, 0, f, ph / 2, 0, 0, 1], D: [0, 0, 0, 0, 0] };
}

// ------------------------------------------------------------------------------------------------ detection
const work = document.createElement('canvas');
const wctx = work.getContext('2d', { willReadFrequently: true });

function ippe(pts, K, D) {            // one square tag -> {R (row-major), t} or null
  const cv = S.cv, h = S.tagM / 2;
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
const cornerLocal = () => { const h = S.tagM / 2; return [[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]]; };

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
function learnLayout(ms) {
  const L = S.layout;
  if (!ms.length) return;
  if (L.ref === null) {                 // the largest tag in the first frame becomes the plate's origin
    const r = ms.reduce((x, y) => (x.side > y.side ? x : y));
    L.ref = r.id; L.rel[r.id] = { q: new THREE.Quaternion(), t: [0, 0, 0], n: LOCK, locked: true, samples: [] };
  }
  const known = ms.filter((m) => L.rel[m.id] && L.rel[m.id].n >= LEARNED);
  if (!known.length) return;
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
const lastPlate = {};                                // per eye: the previous plate pose (rvec, tvec) for a warm start
function solvePlate(ms, K, D, eye) {   // all tags with a known layout together, else the best single tag
  const cv = S.cv, L = S.layout;
  const use = ms.filter((m) => L.rel[m.id] && L.rel[m.id].n >= LEARNED);
  if (!use.length) return null;
  if (use.length === 1) { const p = plateFrom(use[0]); return { q: p.q, t: p.t, n: 1 }; }
  const obj = [], img = [];
  for (const m of use) {
    const r = L.rel[m.id];
    cornerLocal().forEach((c, k) => { obj.push(...new THREE.Vector3(...c).applyQuaternion(r.q).add(new THREE.Vector3(...r.t)).toArray()); img.push(...m.pts[k]); });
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
  if (lastPlate[eye]) tryPnP(cv.SOLVEPNP_ITERATIVE, lastPlate[eye]);
  [om, im, Km, Dm].forEach((m) => m.delete());
  if (!cands.length) { const p = plateFrom(use.reduce((x, y) => (x.side > y.side ? x : y))); return { q: p.q, t: p.t, n: 1 }; }
  const best = cands.reduce((a, b) => (a.err <= b.err ? a : b));
  lastPlate[eye] = { r: best.r, t: best.t };
  return { q: matToQuat(best.R), t: best.t, n: use.length, err: best.err };
}

function detectEye(video, eye) {
  const cv = S.cv;
  const pw = S.procW, ph = Math.round(S.vh * S.scale);
  work.width = pw; work.height = ph;
  wctx.drawImage(video, eye * S.eyeW, 0, S.eyeW, S.vh, 0, 0, pw, ph);
  const img = wctx.getImageData(0, 0, pw, ph);
  const src = cv.matFromImageData(img), gray = new cv.Mat();
  cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);
  const corners = new cv.MatVector(), ids = new cv.Mat(), rej = new cv.MatVector();
  const { K, D } = intrinsics(eye);
  const out = { seen: false, eye, K, D, markers: [], visible: [] };
  try {
    S.detector.detectMarkers(gray, corners, ids, rej);
    for (let i = 0; i < ids.rows; i++) {
      const id = ids.data32S[i];
      out.visible.push(id);
      if (S.tagIds && !S.tagIds.has(id)) continue;
      const c = corners.get(i), d = c.data32F;
      const pts = [[d[0], d[1]], [d[2], d[3]], [d[4], d[5]], [d[6], d[7]]];
      c.delete();
      const pose = ippe(pts, K, D);
      if (pose) out.markers.push({ id, pts, side: sideOf(pts), ...pose });
    }
  } finally {
    [src, gray, corners, ids, rej].forEach((m) => m.delete());
  }
  if (!out.markers.length) return out;
  // Several printed copies of one id cannot be told apart: keep the largest copy of each id (else the copies would
  // be mixed into one plate position and corrupt the layout).
  const byId = new Map();
  for (const m of out.markers) if (!byId.has(m.id) || byId.get(m.id).side < m.side) byId.set(m.id, m);
  out.duplicates = out.markers.length - byId.size;
  out.markers = [...byId.values()];
  if (eye === 0) learnLayout(out.markers);           // the layout is learned in the left / mono eye
  const pl = solvePlate(out.markers, K, D, eye);
  if (!pl) return out;
  const m4 = new THREE.Matrix4().makeRotationFromQuaternion(pl.q).elements;
  out.seen = true; out.R = [m4[0], m4[4], m4[8], m4[1], m4[5], m4[9], m4[2], m4[6], m4[10]]; out.t = pl.t;
  out.nUsed = pl.n; out.side = Math.max(...out.markers.map((m) => m.side));
  const ref = out.markers.find((m) => m.id === S.layout.ref);
  out.pts = ref ? ref.pts : out.markers[0].pts;
  return out;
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
    return { p, R: Rm, src, pTri, eyeAngleDeg: ang * 180 / Math.PI };
  }
  if (L && L.seen) return { p: L.t, R: L.R, src: 'L' };
  if (Rr && Rr.seen && S.calib) {          // right eye only: into the left camera frame
    const R = S.calib.R.flat(), T = S.calib.T.flat(), Rt = M3.T(R);
    return { p: M3.mulv(Rt, sub(Rr.t, T)), R: M3.mul(Rt, Rr.R), src: 'R' };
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
function filterPose(meas, t) {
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
renderer.setPixelRatio(Math.min(2, window.devicePixelRatio));
$('scene').appendChild(renderer.domElement);
const camera = new THREE.PerspectiveCamera(50, 1, 0.05, 50);
const VIEW0 = { pos: new THREE.Vector3(1.15, 1.85, 1.75), target: new THREE.Vector3(0, 1.25, -0.7) };
camera.position.copy(VIEW0.pos);
const orbit = new OrbitControls(camera, renderer.domElement);   // drag = orbit, right-drag = pan, wheel = zoom
orbit.target.copy(VIEW0.target); orbit.enableDamping = true; orbit.dampingFactor = 0.08;
orbit.minDistance = 0.6; orbit.maxDistance = 12; orbit.maxPolarAngle = Math.PI * 0.495;
orbit.update();
function resetView() { camera.position.copy(VIEW0.pos); orbit.target.copy(VIEW0.target); orbit.update(); }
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
const BOB_HZ = 1.4, BOB_M = 0.025;                     // a light idle bounce (fencer's footwork rhythm)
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

function controllerPose() {
  // camera-frame filtered pose -> avatar hand position + sword orientation, relative to the neutral pose
  const f = S.filt;
  if (!f.p) return null;
  if (!S.neutral) S.neutral = { p: f.p.slice(), q: f.q.clone(), auto: true };
  const gain = parseFloat($('gain').value);
  const dp = M_CAM_TO_AV(sub(f.p, S.neutral.p)).multiplyScalar(gain);
  const hand = HAND_REST.clone().add(dp);
  const qRel = f.q.clone().multiply(S.neutral.q.clone().invert());       // rotation since neutral, camera frame
  const qAv = Q_M.clone().multiply(qRel).multiply(Q_M.clone().invert()); // the same rotation in avatar axes
  const qSword = qAv.multiply(Q_NEUTRAL);
  return { hand, q: qSword };
}

// ---- colliders, the opponent and the event system
const HIT_SPEED = 1.0, DEBOUNCE = 0.4, BLADE_R = 0.019, CONTACT_TOL = 0.012;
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
const OPP_D = 1.8;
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
    { name: 'opponent_torso', kind: 'target', owner: 'opponent', part: 'torso', a: W(new THREE.Vector3(0, 1.02, 0)), b: W(new THREE.Vector3(0, 1.34, 0)), r: 0.17 },
  ];
}
function colliders() {
  if (opp.visible) return oppColliders();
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
function detectEvents(shown, t) {
  // judged on the SHOWN sword: a strike stopped by the opponent's shinai cannot reach the body behind it
  const cols = colliders(), speed = tipSpeed(), now = {};
  for (const c of cols) {
    const ct = contactOf(shown.hand, shown.q, [c], CONTACT_TOL);
    if (!ct) continue;
    now[c.name] = true;
    if (touching[c.name] || t - (lastEvent[c.name] || -1e9) < DEBOUNCE) continue;
    lastEvent[c.name] = t;
    const at = ct.at.toArray().map((v) => Math.round(v * 1000) / 1000);
    if (c.kind === 'blade') bus.emit({ type: 'parry', t, with: c.name, speed_mps: Math.round(speed * 100) / 100, at });
    else if (speed > HIT_SPEED) bus.emit({ type: 'hit', t, target: c.owner, part: c.part, speed_mps: Math.round(speed * 100) / 100, at });
  }
  for (const k of Object.keys(touching)) touching[k] = !!now[k];
  for (const k of Object.keys(now)) touching[k] = true;
}

// feedback
let glowUntil = 0, sparkUntil = 0;
const spark = new THREE.Mesh(new THREE.SphereGeometry(0.06, 16, 12), new THREE.MeshBasicMaterial({ color: 0xffe066, transparent: true, opacity: 0, depthTest: false }));
scene.add(spark);
function vignette(cls) { const fl = $('flash'); fl.className = ''; void fl.offsetWidth; fl.className = cls; }
bus.on('hit', (ev) => { S.hits++; glowUntil = ev.t + 0.25; vignette('on hit'); });
bus.on('parry', (ev) => { S.parries++; sparkUntil = ev.t + 0.3; spark.position.fromArray(ev.at); vignette('on parry'); });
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
let clearSince = null;
function firstBlocked(from, to) {                 // the first sample along from -> to that penetrates (fraction), or null
  for (let k = 1; k <= SWEEP_N; k++) {
    const m = k / SWEEP_N;
    if (penetrates(from.hand.clone().lerp(to.hand, m), from.q.clone().slerp(to.q, m))) return m;
  }
  return null;
}
function collide(pose, t = performance.now() / 1000) {
  // Fast swings cross a thin shinai between two frames: the MOTION from the last shown pose is checked too, so a
  // blade that ends up beyond the opponent's shinai (touching nothing) is still stopped at it. Once the tracked blade
  // has been clear of everything for RELEASE_S, the held sword snaps back to it (the player has gone round).
  if (!penetrates(pose.hand, pose.q)) {
    if (clearSince === null) clearSince = t;
    const m = freePose && t - clearSince < RELEASE_S ? firstBlocked(freePose, pose) : null;
    if (m === null) { freePose = { hand: pose.hand.clone(), q: pose.q.clone() }; return { ...pose, stuck: false }; }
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
  if (!freePose || penetrates(freePose.hand, freePose.q)) {        // no free pose to come from: pull the hands back
    const ct = contactOf(pose.hand, pose.q, colliders());
    const out = pose.hand.clone().sub(ct ? ct.on : new THREE.Vector3(0, pose.hand.y, -1)); out.y = 0;
    if (out.lengthSq() < 1e-6) out.set(0, 0, 1);
    out.normalize();
    const hand = pose.hand.clone();
    for (let k = 0; k < 60 && penetrates(hand, pose.q); k++) hand.addScaledVector(out, 0.02);
    freePose = { hand, q: pose.q.clone() };
    return { hand, q: pose.q.clone(), stuck: true };
  }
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
  const pose = collide(tracked, t);
  S.stuck = pose.stuck;
  ghost.visible = pose.stuck;
  if (pose.stuck) { ghost.position.copy(tracked.hand); ghost.quaternion.copy(tracked.q); }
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
    const sh = SHOULDER[side].clone(); sh.y += body.position.y;          // the shoulders bob with the body
    const r = ik(sh, target, s);
    placeLimb(arms[side][0], sh, r.elbow);
    placeLimb(arms[side][1], r.elbow, r.hand);
    hands[side].position.copy(r.hand);
  }
  const tip = TIP_LOCAL.clone().applyQuaternion(tracked.q).add(tracked.hand);   // the real (tracked) tip
  S.tipShown = TIP_LOCAL.clone().applyQuaternion(pose.q).add(pose.hand);
  S.tipTrail.push({ t, p: tip });
  detectEvents(pose, t);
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
async function listCameras() {
  const devs = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput');
  const sel = $('camSel'), prev = sel.value || localStorage.getItem('play.cam') || '';
  sel.innerHTML = '';
  devs.forEach((d, i) => {
    const o = document.createElement('option'); o.value = d.deviceId; o.textContent = d.label || `camera ${i + 1}`;
    sel.appendChild(o);
  });
  if (devs.some((d) => d.deviceId === prev)) sel.value = prev;
  // the stereo camera reports one device with both eyes side by side; guess stereo from its name
  const lab = (sel.selectedOptions[0] || {}).textContent || '';
  if (/3D USB|stereo/i.test(lab) && !localStorage.getItem('play.settings')) $('modeSel').value = 'sbs';
  return devs;
}

async function startCamera() {
  stopCamera();
  saveSettings();
  const [w, h] = $('resSel').value.split('x').map(Number);
  const id = $('camSel').value;
  const cons = { video: { width: { ideal: w }, height: { ideal: h }, frameRate: { ideal: 60 } }, audio: false };
  if (id) cons.video.deviceId = { exact: id };
  try {
    S.stream = await navigator.mediaDevices.getUserMedia(cons);
  } catch (e) {
    msg('camMsg', `camera: ${e.name}: ${e.message}` + (location.protocol === 'http:' && location.hostname !== 'localhost'
      ? ' (browsers allow cameras only on https or localhost)' : ''), 'err');
    return;
  }
  await listCameras();
  if (id) $('camSel').value = id;
  try { localStorage.setItem('play.cam', $('camSel').value); } catch (e) { /* ignore */ }
  const v = $('video'); v.srcObject = S.stream; await v.play();
  S.mode = $('modeSel').value;
  S.vh = v.videoHeight; S.eyeW = S.mode === 'sbs' ? v.videoWidth / 2 : v.videoWidth;
  S.procW = Math.min(parseInt($('procW').value, 10), S.eyeW);
  S.scale = S.procW / S.eyeW;
  let note = '';
  if (S.mode === 'sbs') {
    try { S.calib = await (await fetch('/api/play/calibration')).json(); if (S.calib.error) throw new Error(S.calib.error); }
    catch (e) { S.calib = null; note = ' | no stereo calibration on the server: using the left eye only'; }
    if (S.calib) {
      const [cw, ch] = S.calib.size, ax = S.eyeW / cw, ay = S.vh / ch;
      if (Math.abs(ax - ay) / ax > 0.02) note = ` | ${S.eyeW}x${S.vh} per eye has another aspect than the calibration (${cw}x${ch}): a cropped mode, depth will be off`;
    }
  } else S.calib = null;
  makeDetector();
  const ov = $('overlay'); ov.width = v.videoWidth; ov.height = v.videoHeight;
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
function onFrame(mediaTime) {
  if (!S.running) return;
  const t = performance.now() / 1000;
  const v = $('video');
  const t0 = performance.now();
  const eyes = [detectEye(v, 0)];
  if (S.mode === 'sbs') eyes.push(detectEye(v, 1));
  const det = (performance.now() - t0);
  S.detMs = S.detMs ? 0.9 * S.detMs + 0.1 * det : det;
  S.visibleIds = [...new Set(eyes.flatMap((e) => e.visible || []))];
  const meas = fuse(eyes);
  if (meas) filterPose(meas, t);
  else if (S.filt.p && t - S.filt.tPrev > 0.5) S.filt.p = null;
  S.last = { t, mediaTime, eyes, meas, detMs: det };
  S.frameTimes.push(t); while (S.frameTimes.length > 30) S.frameTimes.shift();
  if (S.frameTimes.length > 1) S.fps = (S.frameTimes.length - 1) / (S.frameTimes[S.frameTimes.length - 1] - S.frameTimes[0]);
  drawOverlay(v, eyes);
  if (S.pendingNeutral && S.filt.p && meas) { S.neutral = { p: S.filt.p.slice(), q: S.filt.q.clone(), auto: false }; S.pendingNeutral = false; }
  S.frameEvents = [];
  const pose = (S.filt.p && t - S.filt.tPrev < 0.5) ? controllerPose() : null;
  const tip = S.modeHook ? S.modeHook(pose, t, meas) : updateAvatar(pose, t);
  if (S.recording && tip) record(t, mediaTime, eyes, meas, pose, tip, det);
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
  g.lineWidth = Math.max(2, g.canvas.width / 450); g.strokeStyle = 'rgba(242, 165, 22, 0.6)';
  for (const [a, b] of [[tl, tr], [tr, br], [br, bl], [bl, tl], [tl, br], [tr, bl], [top, bot], [lft, rgt]]) {
    g.beginPath(); g.moveTo(...a); g.lineTo(...b); g.stroke();
  }
  const pxcm = Math.hypot(tr[0] - tl[0], tr[1] - tl[1]) / side / 100;
  g.fillStyle = 'rgba(242, 165, 22, 0.9)'; g.font = `${Math.round(g.canvas.width / 60)}px monospace`;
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
  meyer3d.visible = $('meyerOn').checked;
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
  g.save(); g.setTransform(1, 0, 0, 1, 0, 0); g.fillText(txt, X, Y); g.restore();
}
function drawOverlay(v, eyes) {
  const ov = $('overlay'), g = ov.getContext('2d');
  g.setTransform(1, 0, 0, 1, 0, 0);
  if (mirrored()) g.setTransform(-1, 0, 0, 1, ov.width, 0);
  g.drawImage(v, 0, 0, ov.width, ov.height);
  drawMeyer(g, eyes[0]);
  const lw = Math.max(2, ov.width / 400);
  for (const e of eyes) {
    const ox = e.eye * S.eyeW, s = 1 / S.scale;
    for (const m of e.markers || []) {
      const r = S.layout.rel[m.id], learned = r && r.n >= LEARNED;
      const P = m.pts.map(([x, y]) => [ox + x * s, y * s]);
      g.lineWidth = lw; g.strokeStyle = learned ? '#4caf50' : '#f2c94c';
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
function eventText(ev) { return ev.type === 'hit' ? `HIT ${ev.target} ${ev.part} ${ev.speed_mps} m/s` : `PARRY ${ev.speed_mps} m/s`; }
function layoutLine() {
  const L = S.layout, ids = Object.keys(L.rel);
  if (ids.length < 2) return '';
  const locked = ids.filter((i) => L.rel[i].locked).length, learning = ids.filter((i) => !L.rel[i].locked);
  return `plate: ${locked}/${ids.length} tags locked (origin ${L.ref})` + (learning.length ? `, learning ${learning.join(',')}` : '');
}
function hud(meas, pose) {
  const f = S.filt;
  let speed = 0;
  const n = S.tipTrail.length;
  if (n > 2) { const a = S.tipTrail[n - 3], b = S.tipTrail[n - 1]; speed = a.p.distanceTo(b.p) / Math.max(1e-3, b.t - a.t); }
  const lines = [
    `fps ${S.fps.toFixed(0)}   detect ${S.detMs.toFixed(1)} ms   OpenCV.js ${S.cvSource === CV_URLS[0] ? 'local' : 'CDN'}`,
    `tags ${S.dictName.replace('DICT_', '')}:${S.tagIdsText || 'any'}  ${meas ? 'SEEN (' + meas.src + (S.last.eyes[0].nUsed > 1 ? `, ${S.last.eyes[0].nUsed} tags` : '') + ')' : 'not seen'}`,
    S.visibleIds.length ? `in view: ${idsText(S.visibleIds)}` + (meas ? '' : '   -> "Use visible tags"') +
      (S.last && S.last.eyes[0].duplicates ? `   (${S.last.eyes[0].duplicates} repeated-id cop${S.last.eyes[0].duplicates > 1 ? 'ies' : 'y'} ignored)` : '') : '',
    layoutLine(),
    f.p ? `hilt ${f.p.map((x) => (x * 100).toFixed(0)).join(' ')} cm (camera)` : '',
    pose ? `tip speed ${speed.toFixed(1)} m/s${S.neutral && S.neutral.auto ? '   press N to set neutral' : ''}` : '',
    (S.hits || S.parries) ? `hits: ${S.hits}   parries: ${S.parries}` + (S.events.length ? `   last: ${eventText(S.events[S.events.length - 1])}` : '') : '',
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
                track_settings: S.stream ? S.stream.getVideoTracks()[0].getSettings() : null },
      tag: { dict: S.dictName, ids: S.tagIdsText, auto_detect: S.autoInfo || null, id: S.tagIds && S.tagIds.size === 1 ? [...S.tagIds][0] : null, size_m: S.tagM,
             layout: null },
      controller: { gain: parseFloat($('gain').value), smoothing: parseFloat($('smooth').value),
                    neutral: S.neutral ? { p: S.neutral.p, q: S.neutral.q.toArray() } : null },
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
                  'avatar frame (three.js: x right, y up, -z forward, m); det_ms; n_tags = tags in the plate solve. px = per eye a list of {id, c: 4 corners}; ' +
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
              det_ms: r2(det) };
  f.px = eyes.map((e) => (e.markers && e.markers.length
    ? e.markers.map((m) => ({ id: m.id, c: m.pts.map(([x, y]) => [r2(x / S.scale), r2(y / S.scale)]) })) : null));
  f.n_tags = eyes[0].nUsed || 0;
  if (meas) { f.p_cam = meas.p.map(r6); f.q_cam = matToQuat(meas.R).toArray().map(r6); if (meas.pTri) f.p_tri = meas.pTri.map(r6); }
  if (pose) { f.hand = pose.hand.toArray().map(r6); f.q_sword = pose.q.toArray().map(r6); f.tip = tip.toArray().map(r6); }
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
function calibrateDepth() {
  // mono: the tag held at a known distance -> the field of view that makes solvePnP agree
  const e = S.last && S.last.eyes[0];
  if (!e || !e.seen) { msg('ctlMsg', 'hold the tag facing the camera, seen, then press Calibrate depth', 'err'); return; }
  if (S.mode !== 'mono') { msg('ctlMsg', 'stereo uses the calibration file; depth calibration is for mono', 'err'); return; }
  const d = parseFloat($('calDist').value) / 100, f = e.side * d / S.tagM;
  const fov = 2 * Math.atan((S.procW / 2) / f) * 180 / Math.PI;
  $('fov').value = Math.round(fov); $('fovVal').textContent = $('fov').value; saveSettings();
  msg('ctlMsg', `field of view set to ${fov.toFixed(1)} deg (tag ${(e.side / S.scale).toFixed(0)} px at ${d * 100} cm)`, 'ok');
}

// ------------------------------------------------------------------------------------------------ wiring
function bindRange(id, out, fmt = (v) => v) { const f = () => { $(out).textContent = fmt($(id).value); saveSettings(); }; $(id).addEventListener('input', f); f(); }
function init() {
  for (const d of DICTS) { const o = document.createElement('option'); o.value = d; o.textContent = d.replace('DICT_', ''); $('dictSel').appendChild(o); }
  loadSettings();
  bindRange('fov', 'fovVal'); bindRange('gain', 'gainVal'); bindRange('smooth', 'smoothVal');
  const modeVis = () => { $('monoOpts').style.display = $('modeSel').value === 'mono' ? '' : 'none'; };
  $('modeSel').addEventListener('change', () => { modeVis(); saveSettings(); }); modeVis();
  for (const id of ['dictSel', 'tagId', 'tagMm']) $(id).addEventListener('change', () => { saveSettings(); if (S.cv) makeDetector(); });
  for (const id of ['procW', 'resSel', 'player', 'calDist', 'token', 'feedSel']) $(id).addEventListener('change', saveSettings);
  $('startCam').onclick = startCamera; $('stopCam').onclick = stopCamera;
  $('neutral').onclick = setNeutral; $('fovCal').onclick = calibrateDepth;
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
        '; this pose = neutral (N to set it again)', 'ok');
  };
  $('resetLayout').onclick = () => { resetLayout(); msg('tagMsg', 'plate layout cleared: it is learned again from the next frames', 'ok'); };
  $('resetView').onclick = resetView;
  const setOpp = (on) => {
    opp.visible = on; post.visible = !on; freePose = null;
    $('oppBtn').textContent = on ? 'Opponent: ON' : 'Opponent: OFF'; $('oppBtn').classList.toggle('on', on);
    if (S.recording && on) { S.recording.meta.synthetic_opponent = true; S.recording.meta.opponent = 'mirror avatar (still)'; }
    try { localStorage.setItem('play.opp', on ? '1' : '0'); } catch (e) { /* ignore */ }
  };
  $('oppBtn').onclick = () => setOpp(!opp.visible);
  try { setOpp(localStorage.getItem('play.opp') === '1'); } catch (e) { setOpp(false); }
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
    if ((e.key === 'a' || e.key === 'A') && S.running) autoDetect();
    if ((e.key === 'r' || e.key === 'R') && !$('recBtn').disabled) $('recBtn').click();
  });
  navigator.mediaDevices && navigator.mediaDevices.enumerateDevices && listCameras().catch(() => {});
  renderSessions();
  (function loop() {
    const now = performance.now() / 1000;
    bob(now, !!(S.running && S.filt.p && now - S.filt.tPrev < 0.5));
    updateMeyer3d();
    updateFlash(now);
    orbit.update(); renderer.render(scene, camera); requestAnimationFrame(loop);
  })();
  loadCV().then((box) => { S.cv = box.cv; S.ready = !!(box.cv && box.cv.Mat); $('hud').textContent = 'OpenCV.js ready: start the camera'; })
    .catch((e) => { $('hud').textContent = 'OpenCV.js failed to load: ' + e.message; });
}
function setNeutral() {
  if (!S.filt.p) { msg('ctlMsg', 'the tag is not seen: hold it in view first', 'err'); return; }
  S.neutral = { p: S.filt.p.slice(), q: S.filt.q.clone(), auto: false };
  msg('ctlMsg', 'neutral set: this pose is the middle guard', 'ok');
}
// what play_record.js (the /play-record-data mode) builds on
window.__playAPI = { S, THREE, scene, camera, orbit, avatar, body, sword, ghost, hands, opp, oppBody, oppSword, oppHands,
  oppMat, post, HAND_REST, Q_NEUTRAL, HANDLE, BLADE, TIP_LOCAL, BLADE_R, OPP_D, controllerPose, setNeutral: () => setNeutral(),
  vignette, msg, $, resetView, VIEW0 };
init();
window.dispatchEvent(new Event('play-api-ready'));

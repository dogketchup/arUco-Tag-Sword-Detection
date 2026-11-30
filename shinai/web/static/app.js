// Shinai Tracker web UI: three.js swords driven by the /events pose stream.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const $ = (id) => document.getElementById(id);
const COLORS = { left: 0xe0a100, right: 0x2a6fd6 };

// ---------------------------------------------------------------- scene
const host = $('three');
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(window.devicePixelRatio);
host.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x202326);
const camera = new THREE.PerspectiveCamera(45, 1, 0.01, 50);
camera.up.set(0, 0, 1);                                // world z up (MuJoCo / rig convention)
camera.position.set(1.6, -1.6, 1.2);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0.3, 0.3, 0.3);
scene.add(new THREE.HemisphereLight(0xffffff, 0x444444, 1.0));
const sun = new THREE.DirectionalLight(0xffffff, 1.2);
sun.position.set(2, -1, 4);
scene.add(sun);
const grid = new THREE.GridHelper(4, 40, 0x555555, 0x333333);
grid.rotation.x = Math.PI / 2;                         // XY plane
scene.add(grid);
scene.add(new THREE.AxesHelper(0.15));

// calibration rig (world origin): the three 100 mm faces
const rigMat = new THREE.MeshStandardMaterial({ color: 0xdddddd, side: THREE.DoubleSide });
for (const [w, h, pos, rot] of [
  [0.1, 0.1, [0.05, 0.05, 0], [0, 0, 0]],
  [0.1, 0.1, [0.05, 0, 0.05], [Math.PI / 2, 0, 0]],
  [0.1, 0.1, [0, 0.05, 0.05], [0, Math.PI / 2, 0]],
]) {
  const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), rigMat);
  m.position.set(...pos);
  m.rotation.set(...rot);
  scene.add(m);
}

function resize() {
  const w = host.clientWidth, h = host.clientHeight;      // height is fixed by CSS (no feedback loop)
  renderer.setSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(host);

// ---------------------------------------------------------------- sword meshes
// Sword local frame (like the MuJoCo body): origin at p1 (base cube centre), +z toward p2, +y = spine.
function makeSword(s) {
  const g = new THREE.Group();
  const col = COLORS[s.side] ?? 0xcccccc;
  const black = new THREE.MeshStandardMaterial({ color: 0x111111, roughness: 0.6 });
  const bamboo = new THREE.MeshStandardMaterial({ color: 0xd9b56a, roughness: 0.7 });
  const white = new THREE.MeshStandardMaterial({ color: 0xf2f2f2 });
  const base = new THREE.Mesh(new THREE.BoxGeometry(s.base_cube_m, s.base_cube_m, s.base_cube_m), black);
  g.add(base);
  const tip = new THREE.Mesh(new THREE.BoxGeometry(s.tip_cube_m, s.tip_cube_m, s.tip_cube_m), black);
  g.add(tip);
  const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.014, 0.017, 1, 16), bamboo);
  shaft.rotation.x = Math.PI / 2;                      // cylinder axis y -> z
  const shaftHolder = new THREE.Group();
  shaftHolder.add(shaft);
  g.add(shaftHolder);
  const handle = new THREE.Mesh(new THREE.CylinderGeometry(0.016, 0.016, s.handle_m, 16), white);
  handle.rotation.x = Math.PI / 2;
  handle.position.z = -s.handle_m / 2 - s.base_cube_m / 2;
  g.add(handle);
  // spine stripe: the face with the smallest tag ids (false edge / mune)
  const spine = new THREE.Mesh(new THREE.BoxGeometry(0.006, 0.004, 1),
    new THREE.MeshStandardMaterial({ color: 0xd03a2a, emissive: 0x401010 }));
  const spineHolder = new THREE.Group();
  spineHolder.add(spine);
  g.add(spineHolder);
  // colour band on the base cube so left/right are obvious
  const band = new THREE.Mesh(new THREE.BoxGeometry(s.base_cube_m * 1.02, s.base_cube_m * 1.02, 0.01),
    new THREE.MeshStandardMaterial({ color: col }));
  g.add(band);
  const v1 = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(), 0.1, 0x33dd77);
  const v2 = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(), 0.1, 0xff5555);
  scene.add(v1, v2, g);
  g.visible = v1.visible = v2.visible = false;
  return { g, tip, shaftHolder, spineHolder, v1, v2, spec: s };
}

const swords = {};
fetch('/api/model').then((r) => r.json()).then((m) => {
  for (const s of m.swords) swords[s.name] = makeSword(s);
});

const tmpM = new THREE.Matrix4();
function placeSword(sw, msg) {
  const p1 = new THREE.Vector3(...msg.p1), p2 = new THREE.Vector3(...msg.p2);
  const axis = p2.clone().sub(p1);
  const L = axis.length();
  const ok = msg.head.valid && L > 0.05;
  sw.g.visible = sw.v1.visible = sw.v2.visible = ok;
  if (!ok) return;
  const z = axis.clone().normalize();
  let y = new THREE.Vector3(...msg.head.spine);
  y.sub(z.clone().multiplyScalar(y.dot(z)));           // make spine perpendicular to the blade
  if (y.lengthSq() < 1e-6) y = new THREE.Vector3(0, 0, 1).cross(z);
  y.normalize();
  const x = new THREE.Vector3().crossVectors(y, z);
  tmpM.makeBasis(x, y, z).setPosition(p1);
  sw.g.matrixAutoUpdate = false;
  sw.g.matrix.copy(tmpM);
  sw.tip.position.set(0, 0, L);
  const a = sw.spec.base_cube_m / 2, b = sw.spec.tip_cube_m / 2;
  sw.shaftHolder.position.set(0, 0, (a + (L - b)) / 2);
  sw.shaftHolder.scale.set(1, 1, Math.max(L - a - b, 0.01));
  sw.spineHolder.position.set(0, 0.016, (a + (L - b)) / 2);
  sw.spineHolder.scale.set(1, 1, Math.max(L - a - b, 0.01));
  for (const [arrow, p, v] of [[sw.v1, p1, msg.v1], [sw.v2, p2, msg.v2]]) {
    const vv = new THREE.Vector3(...v), s = vv.length();
    arrow.position.copy(p);
    if (s > 1e-3) arrow.setDirection(vv.clone().normalize());
    arrow.setLength(Math.min(0.08 + s * 0.08, 1.0), 0.04, 0.025);
  }
}

function loop() {
  controls.update();
  renderer.render(scene, camera);
  requestAnimationFrame(loop);
}
resize();
loop();

// ---------------------------------------------------------------- stream
const fmt = (v) => v.map((x) => x.toFixed(3)).join(', ');
const norm = (v) => Math.hypot(...v).toFixed(2);
function onEvent(d) {
  if (d.swords) {
    $('rows').innerHTML = d.swords.map((m) => {
      const h = m.head, c = h.side === 'left' ? '#e0a100' : '#2a6fd6';
      return `<tr><td><span class="dot" style="background:${c}"></span>${h.sword}</td><td>${h.side}</td>
        <td>${h.valid ? h.source : '<span class="muted">' + h.source + '</span>'}</td><td>${h.n_tags}</td>
        <td>${fmt(m.p1)}</td><td>${fmt(m.p2)}</td><td>${norm(m.v1)}</td><td>${norm(m.v2)}</td></tr>`;
    }).join('');
    for (const m of d.swords) if (swords[m.head.sword]) placeSword(swords[m.head.sword], m);
  }
  if (d.fps !== undefined) {
    $('fps').textContent = `${d.fps} fps`;
    $('world').textContent = `world: ${d.world}${d.world_locked ? '' : ' (searching rig)'}`;
  }
  if (d.judge) renderJudge(d.judge);
  if (d.options) {
    $('optKalman').checked = d.options.kalman;
    $('optContours').checked = d.options.contours;
    $('optLines').checked = d.options.shaft_lines;
    $('optRigid').checked = d.options.rigid;
    $('optNoise').checked = d.options.adaptive_noise;
    $('optBlur').checked = d.options.blur;
    $('optRoi').checked = d.options.roi;
    $('optBlur').disabled = !d.options.rigid;
  }
  if (d.flags) $('flags').textContent = 'flags: ' + JSON.stringify(d.flags);
  if (d.csv) renderCsv(d.csv);
  if (d.camera) renderCamera(d.camera, d.sim);
  if (d.accel) renderAccel(d.accel);
  if (d.calib) renderCalib(d.calib);
}

// ---------------------------------------------------------------- tabs
function showTab(name) {
  for (const b of document.querySelectorAll('.tab')) b.setAttribute('aria-selected', b.dataset.tab === name);
  $('tab-track').hidden = name !== 'track';
  $('tab-calib').hidden = name !== 'calib';
  // one MJPEG connection at a time: the hidden tab's image is disconnected
  $('video').src = name === 'track' ? '/video.mjpg?' + Date.now() : '';
  $('calVideo').src = name === 'calib' ? '/video.mjpg?' + Date.now() : '';
  try { localStorage.setItem('shinaiTab', name); } catch (e) { /* storage blocked */ }
}
for (const b of document.querySelectorAll('.tab')) b.onclick = () => { location.hash = b.dataset.tab; showTab(b.dataset.tab); };
let startTab = location.hash.slice(1);
if (!['track', 'calib'].includes(startTab)) { try { startTab = localStorage.getItem('shinaiTab'); } catch (e) { startTab = null; } }
showTab(['track', 'calib'].includes(startTab) ? startTab : 'track');

// ---------------------------------------------------------------- calibration
function renderCalib(c) {
  const busy = c.state === 'capturing' || c.state === 'solving';
  $('calState').textContent = c.state;
  $('calState').className = 'pill ' + (c.state === 'capturing' ? 'rec' : c.state === 'done' ? 'on' : c.state === 'failed' ? 'off' : '');
  $('calCurrent').textContent = c.current || '–';
  $('calStart').disabled = busy || !c.available;
  $('calFinish').disabled = c.state !== 'capturing' || (c.pairs || 0) < c.min_pairs;
  $('calCancel').disabled = c.state !== 'capturing';
  for (const id of ['calPairs', 'calMinTags', 'calMaxTime', 'calK3', 'calInstall']) $(id).disabled = busy;
  $('calMsg').textContent = !c.available ? `Unavailable: ${c.why}` : (c.message || '');
  const target = c.target || Number($('calPairs').value) || 25, n = c.pairs || 0;
  $('calBar').max = target; $('calBar').value = n;
  $('calCount').textContent = `${n} / ${target} pairs` + (c.state === 'capturing' && n < c.min_pairs ? ` (finish needs ${c.min_pairs})` : '');
  const g = c.grid || [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  $('calGrid').innerHTML = g.flat().map((v) => `<div class="${v >= 2 ? 'ok' : v === 1 ? 'one' : ''}">${v}</div>`).join('');
  const d = c.dist || [0, 0, 0];
  $('calDist').textContent = `near ${d[0]} · mid ${d[1]} · far ${d[2]}`;
  $('calStatus').textContent = c.state === 'capturing' ? `${c.status}${c.why_kept ? ' — ' + c.why_kept : ''}`
    : c.state === 'solving' ? 'solving the stereo calibration …' : (c.frames ? `frames: ${c.frames}` : '–');
  $('calTime').textContent = c.state === 'capturing' && c.elapsed != null ? `${Math.round(c.elapsed)} s of ${Math.round(c.max_time)} s` : '';
  const r = c.result;
  $('calResult').innerHTML = !r ? '<tr><td class="muted">no result yet</td></tr>' : !r.ok
    ? `<tr><td>failed</td><td>${r.message || ''}</td></tr>`
    : `<tr><td>baseline</td><td>${r.baseline_mm} mm</td></tr><tr><td>rotation between eyes</td><td>${r.rotation_deg}°</td></tr>
       <tr><td>epipolar error</td><td>${r.epipolar_px} px</td></tr>
       <tr><td>check</td><td>${r.sane ? '<span class="pill on">OK</span>' : '<span class="pill off">SUSPICIOUS</span>'}</td></tr>
       <tr><td>installed</td><td>${r.installed ? 'yes' : 'no'}${r.json ? ` — <code>${r.json}</code>` : ''}</td></tr>`;
  const log = $('calLog'), atEnd = log.scrollTop + log.clientHeight >= log.scrollHeight - 4;
  const text = (c.log || []).join('\n');
  if (log.textContent !== text) { log.textContent = text; if (atEnd) log.scrollTop = log.scrollHeight; }
}
$('calStart').onclick = () => post('/api/calib', {
  action: 'start', pairs: Number($('calPairs').value), min_tags: Number($('calMinTags').value),
  max_time: Number($('calMaxTime').value), k3: $('calK3').checked, install: $('calInstall').checked,
});
$('calFinish').onclick = () => post('/api/calib', { action: 'finish' });
$('calCancel').onclick = () => post('/api/calib', { action: 'cancel' });

function renderAccel(a) {
  const cb = $('optOpencl');
  cb.checked = a.opencl.on;
  cb.disabled = !a.opencl.available;
  $('accelOpencl').textContent = a.opencl.available
    ? `OpenCL: ${a.opencl.device}${a.opencl.on ? ' (in use)' : ''}` : `OpenCL unavailable: ${a.opencl.reason}`;
  $('accelCuda').textContent = a.cuda.available
    ? `CUDA: ${a.cuda.devices} device(s), ${a.cuda.reason}` : `CUDA unavailable: ${a.cuda.reason}`;
  const g = a.gpus.map((x) => `${x.name} [${x.driver}]`).join(', ') || 'none found';
  $('accelHw').textContent = `GPU: ${g}  ·  CPU: ${a.cpu.cores} threads, OpenCV uses ${a.cpu.opencv_threads}`;
}

function renderCamera(c, sim) {
  const b = $('camBtn');
  b.hidden = !c.can_switch;
  b.disabled = false;
  b.dataset.on = c.on ? '1' : '';
  b.textContent = c.on ? '■ Turn camera off' : '● Turn camera on';
  b.className = c.on ? 'stop' : 'go';
  b.title = !c.on && c.error ? c.error : '';
  const banner = $('simBanner');
  banner.hidden = !c.sim;
  if (c.sim && sim) {
    banner.textContent = `SIMULATED DEMO · ${sim.name}${sim.phase === 'hold' ? '' : ' (moving)'}`;
    $('simInfo').textContent = `Camera ${c.error ? 'not found' : 'off'}: a 3-D model of ${sim.sword} cycles through ` +
      `the guards the SVM is trained on (hold ${sim.hold_s} s, move ${sim.move_s} s, ${sim.cycle_s} s loop). ` +
      `Detection, filters and the stream run for real on the rendered images; messages carry flags.sim = true.`;
  }
  $('simInfo').hidden = !c.sim;
}

function connect() {
  const es = new EventSource('/events');
  es.onopen = () => { $('conn').textContent = 'live'; $('conn').className = 'pill on'; };
  es.onmessage = (e) => onEvent(JSON.parse(e.data));
  es.onerror = () => { $('conn').textContent = 'reconnecting'; $('conn').className = 'pill off'; };
}
connect();

// ---------------------------------------------------------------- controls
async function post(url, body) {
  const r = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  const d = await r.json();
  if (!r.ok) { alertBox(d.error || 'request failed'); return; }
  onEvent(d);
}
function alertBox(t) { $('jLast').textContent = t; $('calMsg').textContent = t; }

function renderJudge(j) {
  const st = $('jState');
  st.textContent = j.state === 'recording' ? `recording ${j.elapsed_s ?? ''}s · ${j.frames} frames · ${j.contacts} contacts`
    : j.state === 'awaiting_label' ? 'stopped – choose a decision' : 'idle';
  st.className = 'pill ' + (j.state === 'recording' ? 'rec' : '');
  $('jStart').disabled = j.state !== 'idle';
  $('jStop').disabled = j.state !== 'recording';
  $('labelBox').hidden = j.state !== 'awaiting_label';
  if (j.last_saved) $('jLast').textContent = `last episode: ${j.last_saved.episode} → ${j.last_saved.label}  (${j.last_saved.path})`;
}
function renderCsv(c) {
  $('csvBtn').textContent = c.active ? '■ Stop CSV' : '● Record CSV';
  $('csvBtn').className = c.active ? 'stop' : 'go';
  $('csvState').textContent = c.path ? `${c.active ? 'recording' : 'saved'} ${c.rows} rows → ${c.path}` : '';
  $('csvBtn').dataset.active = c.active ? '1' : '';
}

for (const [id, key] of [['optKalman', 'kalman'], ['optContours', 'contours'], ['optLines', 'shaft_lines'],
                         ['optRigid', 'rigid'], ['optNoise', 'adaptive_noise'], ['optBlur', 'blur'],
                         ['optRoi', 'roi']]) {
  $(id).onchange = () => post('/api/options', { [key]: $(id).checked });
}
$('jStart').onclick = () => post('/api/judge', { action: 'start', judge: $('judgeName').value });
$('jStop').onclick = () => post('/api/judge', { action: 'stop' });
$('jDiscard').onclick = () => post('/api/judge', { action: 'discard' });
for (const b of document.querySelectorAll('#labelBox [data-label]')) {
  b.onclick = () => { post('/api/judge', { action: 'label', label: b.dataset.label, note: $('note').value }); $('note').value = ''; };
}
$('optOpencl').onchange = () => post('/api/accel', { opencl: $('optOpencl').checked });
$('camBtn').onclick = async () => {
  const b = $('camBtn'), on = !b.dataset.on;
  b.disabled = true;
  b.textContent = on ? 'turning on ...' : 'turning off ...';
  await post('/api/camera', { on });
  if (on && !$('tab-track').hidden) $('video').src = '/video.mjpg?' + Date.now();   // reconnect to the fresh frames
};
$('csvBtn').onclick = () => post('/api/csv', $('csvBtn').dataset.active
  ? { action: 'stop' } : { action: 'start', label: $('csvLabel').value });

// /play-calibrate (prompt 270): a guided calibration of the play page for THIS camera + sword, recorded and uploaded
// so the footage can be analysed offline (analysis/play_calib.py).
//
//   1 distance   hold the tag cube still at a distance you measured with a tape: the field of view (= the distance
//                scale of every mono pose) follows from the solved depth (the same maths as "Calibrate depth")
//   2 still      hold the sword still in your guard, 4 s: the measurement noise (position mm per axis, angle deg)
//   3 turns      turn the sword slowly through every direction, 8 s: many views of the tags (offline focal-length
//                check from the tag squares) and the rotation noise in motion
//   4 cuts       cut and thrust at full speed with stops, 10 s: what the filter must follow
//   reach        from the cuts: how far forward the avatar's tip got -> a target distance the post is reachable at
//   5 tune       the recorded raw measurements are replayed through the page's OWN Kalman filter (play.js
//                kalmanPose) for a grid of process-noise scales qP (position) x qR (rotation); each is scored on
//                jitter while still + lag in the cuts (5 mm per degree); the best is offered, saved per camera and
//                used from then on (S.kfTune)
// The whole run is one recorded session (feed + every frame) with meta.purpose = 'calibration' and meta.calibration
// = the steps (times) and results; it is uploaded at the end (/api/play/sessions, like the sandbox's Upload).
const API = window.__playAPI;
if (API && /^\/play-calibrate\/?$/.test(location.pathname)) setup(API);

function setup(API) {
  const { S, $, msg } = API;
  const STEPS = [
    { id: 'distance', title: 'Distance scale', secs: 0,
      text: 'Hold the sword so the handle cube faces the camera, still. Measure from the camera lens to the cube with a tape (40-120 cm works best), type it, press Measure.' },
    { id: 'still', title: 'Hold still', secs: 4, text: 'Hold the sword still in your middle guard.' },
    { id: 'turns', title: 'Slow turns', secs: 8, text: 'Turn the sword slowly through every direction (up, down, left, right, tip toward the camera), keeping the cubes in view.' },
    { id: 'cuts', title: 'Cuts', secs: 10, text: 'Cut and thrust at full speed, with short stops between the actions.' },
  ];
  const W_DEG = 5;                                       // mm per degree in the tuning cost
  const GRID = [0.03, 0.1, 0.3, 1, 3, 10, 30];
  const C = { step: -1, buf: [], marks: [], results: {}, running: false, lastT: null };

  // ---- the panel
  const fs = document.createElement('fieldset');
  fs.id = 'calibBox';
  fs.innerHTML = `<legend>Calibrate shinai</legend>
    <div class="sub">A guided run of about a minute. It is recorded (camera feed + every frame) and uploaded, so it can
      also be analysed offline. Start the camera and load your sword profile first (or Auto-detect).</div>
    <div id="clSteps" style="font-size:13px;margin:6px 0"></div>
    <div class="row"><input id="clDist" type="number" min="15" max="300" placeholder="tape distance (cm)" style="flex:1;min-width:0">
      <button id="clMeasure">Measure</button></div>
    <div class="row"><button id="clStart" class="primary">Start calibration</button><button id="clSkip">Skip step</button></div>
    <div class="msg" id="clMsg"></div>
    <div id="clResult" style="font-size:12px"></div>
    <div class="row"><button id="clApply" style="display:none" class="primary">Use the tuned filter</button>
      <button id="clReset" title="back to the built-in filter settings for this camera">Default filter</button></div>
    <button id="clReach" style="display:none;width:100%">Move the post and opponent within your reach</button>`;
  const side = document.getElementById('side');
  side.insertBefore(fs, side.querySelector('fieldset'));
  document.title = 'Calibrate shinai';

  function renderSteps() {
    $('clSteps').innerHTML = STEPS.map((s, i) => {
      const st = i < C.step ? '&#10003;' : i === C.step ? '&#9654;' : '&#9675;';
      return `<div style="${i === C.step ? 'font-weight:600' : 'opacity:.75'}">${st} ${i + 1}. ${s.title}${i === C.step ? ': ' + s.text : ''}</div>`;
    }).join('');
    $('clMeasure').parentElement.style.display = C.step === 0 ? '' : 'none';
    $('clSkip').style.display = C.running ? '' : 'none';
  }
  renderSteps();

  // ---- frame capture: every processed frame's RAW measurement (before the filter), tagged with the step
  (function grab() {
    const L = S.last;
    if (C.running && L && L.t !== C.lastT) {
      C.lastT = L.t;
      const m = L.meas;
      C.buf.push({ t: L.t, step: STEPS[C.step] ? STEPS[C.step].id : '',
                   meas: m ? { p: m.p.slice(), R: m.R.slice(), err: m.err, ids: m.ids, src: m.src } : null });
    }
    requestAnimationFrame(grab);
  })();

  const tRec = (t) => (S.recording ? +(t - S.recording.t0).toFixed(3) : null);
  function mark(id, kind) { const t = performance.now() / 1000; C.marks.push({ step: id, [kind]: tRec(t) }); }

  async function start() {
    if (!S.running) { msg('clMsg', 'start the camera first (Camera: Start camera)', 'err'); return; }
    if (S.recording) await API.stopRecording();
    C.buf = []; C.marks = []; C.results = {}; C.running = true; C.step = 0;
    API.startRecording();
    S.recording.meta.purpose = 'calibration';
    $('clApply').style.display = 'none'; $('clResult').innerHTML = '';
    if (S.mode !== 'mono') {                              // stereo: the scale comes from the stereo calibration
      C.results.distance = { skipped: 'stereo: the scale comes from the stereo calibration file' };
      return next();
    }
    mark('distance', 'start');
    msg('clMsg', 'step 1: type the tape distance and press Measure (or Skip step to keep the current scale)', '');
    renderSteps();
  }
  async function measure() {
    if (C.step !== 0) return;
    const before = parseFloat($('fov').value);
    $('calDist').value = $('clDist').value;
    await API.runDepthCal();
    const ok = $('calMsg').className.includes('ok');
    msg('clMsg', $('calMsg').textContent, ok ? 'ok' : 'err');
    if (!ok) return;
    C.results.distance = { dist_cm: +$('clDist').value, fov_before_deg: before, fov_deg: parseFloat($('fov').value) };
    mark('distance', 'end');
    next();
  }
  function next() {
    C.step++;
    renderSteps();
    if (C.step >= STEPS.length) return finish();
    const s = STEPS[C.step];
    mark(s.id, 'start');
    let left = s.secs;
    msg('clMsg', `${s.title}: ${left} s`, '');
    clearInterval(C.timer);
    C.timer = setInterval(() => {
      left -= 1;
      if (left > 0) { msg('clMsg', `${s.title}: ${left} s`, ''); return; }
      clearInterval(C.timer); mark(s.id, 'end'); next();
    }, 1000);
  }
  function skip() {
    if (!C.running) return;
    clearInterval(C.timer);
    const s = STEPS[C.step];
    if (s) { mark(s.id, 'skipped'); if (s.id === 'distance') C.results.distance = { skipped: 'kept the current scale', fov_deg: parseFloat($('fov').value) }; }
    next();
  }

  // ---- analysis
  const qOf = (R) => new API.THREE.Quaternion().setFromRotationMatrix(new API.THREE.Matrix4().set(
    R[0], R[1], R[2], 0, R[3], R[4], R[5], 0, R[6], R[7], R[8], 0, 0, 0, 0, 1));
  const angDeg = (a, b) => 2 * Math.acos(Math.min(1, Math.abs(a.dot(b)))) * 180 / Math.PI;
  const rms = (xs) => (xs.length ? Math.sqrt(xs.reduce((s, x) => s + x * x, 0) / xs.length) : NaN);
  function meanQ(qs) {
    const m = new API.THREE.Quaternion(0, 0, 0, 0), r = qs[0];
    for (const q of qs) { const s = q.dot(r) < 0 ? -1 : 1; m.x += s * q.x; m.y += s * q.y; m.z += s * q.z; m.w += s * q.w; }
    return m.normalize();
  }
  function noise(frames) {                               // raw measurement spread while still
    const F = frames.filter((f) => f.meas);
    if (F.length < 10) return null;
    const med = [0, 1, 2].map((i) => { const v = F.map((f) => f.meas.p[i]).sort((a, b) => a - b); return v[v.length >> 1]; });
    const qs = F.map((f) => qOf(f.meas.R)), qm = meanQ(qs);
    return { frames: F.length, seen_share: +(F.length / frames.length).toFixed(2),
             pos_mm_xyz: [0, 1, 2].map((i) => +(rms(F.map((f) => f.meas.p[i] - med[i])) * 1000).toFixed(2)),
             rot_deg: +rms(qs.map((q) => angDeg(q, qm))).toFixed(2), depth_m: +med[2].toFixed(3) };
  }
  // replay the raw measurements through play.js kalmanPose with tune {qP, qR}; S.filt / S.kfTune are restored
  function replay(tune) {
    const saved = { filt: S.filt, tune: S.kfTune, rej: S.kfRejects, rel: S.kfRelocks };
    S.filt = { p: null, q: null, tPrev: 0, dp: null }; S.kfTune = tune;
    const out = C.buf.map((f) => {
      if (!f.meas) return null;
      API.kalmanPose(f.meas, f.t);
      return S.filt.p ? { p: S.filt.p.slice(), q: S.filt.q.clone() } : null;
    });
    S.filt = saved.filt; S.kfTune = saved.tune; S.kfRejects = saved.rej; S.kfRelocks = saved.rel;
    return out;
  }
  function scoreOut(out) {
    const idx = (id) => C.buf.map((f, i) => (f.step === id && f.meas && out[i] ? i : -1)).filter((i) => i >= 0);
    const still = idx('still'), cuts = idx('cuts');
    if (still.length < 10 || cuts.length < 10) return null;
    const P = still.map((i) => out[i].p), med = [0, 1, 2].map((k) => { const v = P.map((p) => p[k]).sort((a, b) => a - b); return v[v.length >> 1]; });
    const jitP = rms(P.map((p) => Math.hypot(p[0] - med[0], p[1] - med[1], p[2] - med[2]))) * 1000;
    const qm = meanQ(still.map((i) => out[i].q)), jitR = rms(still.map((i) => angDeg(out[i].q, qm)));
    // lag: the output against the raw path smoothed WITHOUT delay (centred 5-frame mean) while cutting
    const ref = (i) => { const w = []; for (let k = i - 2; k <= i + 2; k++) if (C.buf[k] && C.buf[k].meas) w.push(C.buf[k].meas.p); return w.length >= 3 ? [0, 1, 2].map((a) => w.reduce((s, p) => s + p[a], 0) / w.length) : null; };
    const lagP = rms(cuts.map((i) => { const r = ref(i); return r ? Math.hypot(...[0, 1, 2].map((a) => out[i].p[a] - r[a])) : null; }).filter((x) => x !== null)) * 1000;
    const lagR = rms(cuts.map((i) => angDeg(out[i].q, qOf(C.buf[i].meas.R))));
    return { still_jitter_mm: +jitP.toFixed(2), still_jitter_deg: +jitR.toFixed(2), cut_lag_mm: +lagP.toFixed(1), cut_lag_deg: +lagR.toFixed(1),
             cost: +(jitP + W_DEG * jitR + lagP + W_DEG * lagR).toFixed(1) };
  }
  function tune() {
    const cur = S.kfTune ? { qP: S.kfTune.qP || 1, qR: S.kfTune.qR || 1 } : { qP: 1, qR: 1 };
    const rows = [];
    for (const qP of GRID) for (const qR of GRID) { const sc = scoreOut(replay({ qP, qR })); if (sc) rows.push({ qP, qR, ...sc }); }
    if (!rows.length) return null;
    rows.sort((a, b) => a.cost - b.cost);
    const base = scoreOut(replay({ qP: 1, qR: 1 })), now = scoreOut(replay(cur));
    return { best: rows[0], builtin: base, current: { ...cur, ...now }, grid: rows.slice(0, 10), weight_mm_per_deg: W_DEG,
             smoothing: parseFloat($('smooth').value) };
  }

  // (prompt 273) how far forward the avatar's tip got in the cuts step (the recorded frames' tip, avatar frame: -z =
  // forward) -> a target distance whose post front face sits REACH_IN inside it (the post radius is POST_R)
  // (prompt 277) 10 cm inside the reach, rounded DOWN to 5 cm (was 5 cm, rounded to the nearest: 51zuc4 suggested
  // 1.45 m, leaving the tip 2-4 cm past the post's face), and never past the 1.35 m default unless the reach allows it
  const POST_R = 0.13, REACH_IN = 0.10;
  function reach() {
    const rec = S.recording; if (!rec) return null;
    const m = C.marks.find((x) => x.step === 'cuts' && x.start !== undefined), e = C.marks.find((x) => x.step === 'cuts' && x.end !== undefined);
    if (!m) return null;
    const zs = rec.frames.filter((f) => f.tip && f.t >= m.start && (!e || f.t <= e.end)).map((f) => -f.tip[2]).sort((a, b) => a - b);
    if (zs.length < 10) return null;
    const far = zs[Math.floor(zs.length * 0.98)];          // the 98th percentile: a real reach, not one glitch frame
    const now = parseFloat($('oppDist').value);
    const want = Math.min(2.2, Math.max(1.0, Math.floor((far + POST_R - REACH_IN) * 20 + 1e-6) / 20));
    return { tip_forward_m: +far.toFixed(3), target_now_m: now, post_front_now_m: +(now - POST_R).toFixed(3),
             short_by_m: +Math.max(0, now - POST_R - far).toFixed(3), suggested_target_m: want };
  }

  async function finish() {
    C.running = false; renderSteps();
    msg('clMsg', 'analysing ...', '');
    const by = (id) => C.buf.filter((f) => f.step === id);
    C.results.still = noise(by('still'));
    C.results.turns = { frames: by('turns').length, seen_share: +(by('turns').filter((f) => f.meas).length / Math.max(1, by('turns').length)).toFixed(2) };
    C.results.cuts = { frames: by('cuts').length, seen_share: +(by('cuts').filter((f) => f.meas).length / Math.max(1, by('cuts').length)).toFixed(2) };
    C.results.kalman = tune();
    C.results.reach = reach();
    const meta = S.recording ? S.recording.meta : null;
    if (meta) {
      meta.calibration = { version: 'play-calibrate-0.1', steps: C.marks, results: C.results, camera_key: API.camKey(),
                           doc: 'steps: times in s since the recording start; results.still = raw measurement noise ' +
                                '(before the filter); results.kalman = the grid replay through play.js kalmanPose ' +
                                '(qP / qR = process-noise scales, S.kfTune), cost = jitter mm + lag mm + 5 x (deg)' };
    }
    const id = meta ? meta.session_id : null;
    await API.stopRecording();
    showResults();
    if (id) {
      msg('clMsg', `uploading the calibration recording ${id} ...`, '');
      await API.upload(id);
      const bad = $('recMsg').className.includes('err');
      msg('clMsg', bad ? `recorded as session ${id}, but the upload failed: press Upload in the sessions list (${$('recMsg').textContent})`
                       : `recorded + uploaded as session ${id}: ask Claude to analyse it`, bad ? 'err' : 'ok');
    }
  }
  function showResults() {
    const r = C.results, k = r.kalman, n = r.still;
    const line = (lab, x) => (x ? `<tr><td>${lab}</td><td>${x.still_jitter_mm} mm / ${x.still_jitter_deg}&deg;</td><td>${x.cut_lag_mm} mm / ${x.cut_lag_deg}&deg;</td><td>${x.cost}</td></tr>` : '');
    $('clResult').innerHTML =
      `<p><b>Distance scale</b>: ${r.distance && r.distance.fov_deg ? `field of view ${(+r.distance.fov_deg).toFixed(1)}&deg;` : ''} ${r.distance && r.distance.skipped ? '(' + r.distance.skipped + ')' : r.distance ? `(was ${(+r.distance.fov_before_deg).toFixed(1)}&deg;, at ${r.distance.dist_cm} cm)` : ''}</p>` +
      (n ? `<p><b>Measurement noise</b> (still, raw, ${n.frames} frames at ${(n.depth_m * 100).toFixed(0)} cm): x / y / depth ${n.pos_mm_xyz.join(' / ')} mm, angle ${n.rot_deg}&deg;; tag seen ${Math.round(n.seen_share * 100)}%</p>` : '<p>Still step: too few frames with the tag.</p>') +
      `<p>Tag seen: turns ${Math.round((r.turns.seen_share || 0) * 100)}%, cuts ${Math.round((r.cuts.seen_share || 0) * 100)}%</p>` +
      (r.reach ? `<p><b>Reach</b>: your tip got ${r.reach.tip_forward_m.toFixed(2)} m forward; the post's front is at ${r.reach.post_front_now_m.toFixed(2)} m` +
                 (r.reach.short_by_m > 0 ? ` (${(r.reach.short_by_m * 100).toFixed(0)} cm out of reach)` : '') +
                 `. A post at ${r.reach.suggested_target_m.toFixed(2)} m (now ${r.reach.target_now_m.toFixed(2)} m) puts its face 10 cm inside your reach.</p>` : '') +
      (k ? `<table style="width:100%;font-size:12px"><tr><th></th><th>still jitter</th><th>cut lag</th><th>cost</th></tr>` +
           line(`tuned qP ${k.best.qP}, qR ${k.best.qR}`, k.best) + line('built-in', k.builtin) +
           (S.kfTune ? line(`current qP ${k.current.qP}, qR ${k.current.qR}`, k.current) : '') + '</table>'
         : '<p>Kalman tuning needs the still and cut steps with the tag seen.</p>');
    $('clApply').style.display = k ? '' : 'none';
    const showReach = r.reach && Math.abs(r.reach.suggested_target_m - r.reach.target_now_m) > 0.01;
    $('clReach').style.display = showReach ? '' : 'none';
    if (showReach) $('clReach').textContent = `Move the post and opponent to ${r.reach.suggested_target_m.toFixed(2)} m (within your reach)`;
  }
  $('clStart').onclick = start;
  $('clMeasure').onclick = measure;
  $('clSkip').onclick = skip;
  $('clApply').onclick = () => {
    const b = C.results.kalman && C.results.kalman.best; if (!b) return;
    API.saveKfTune({ qP: b.qP, qR: b.qR, smoothing: C.results.kalman.smoothing, cost: b.cost });
    msg('clMsg', `using the tuned filter for this camera (qP ${b.qP}, qR ${b.qR})`, 'ok');
  };
  $('clReach').onclick = () => {
    const r = C.results.reach; if (!r) return;
    $('oppDist').value = r.suggested_target_m; $('oppDist').dispatchEvent(new Event('input'));
    msg('clMsg', `post and opponent at ${r.suggested_target_m.toFixed(2)} m`, 'ok');
  };
  $('clReset').onclick = () => { API.saveKfTune(null); msg('clMsg', 'built-in filter settings for this camera', 'ok'); };
  window.__playCalib = C;                                // for tests / the console
}

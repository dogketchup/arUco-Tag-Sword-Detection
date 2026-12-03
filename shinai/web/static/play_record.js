// /play-record-data: one player records BOTH fencers of an exchange, one tempo at a time.
//
//   tempo 1  you are A (blue): match A's start pose (cyan ghost), then act (e.g. a Zornhau). The tempo ends when your
//            blade comes to rest after moving, or on a hit.
//   switch   the view turns to behind B (red); A's recorded action loops while you match B's start pose
//   tempo 2  A's action replays in sync while you control B: parry, riposte ...
//   switch   back to A: B's recording replays from where A's last tempo ended; A answers ... and so on.
// A hit by the fencer you control is PROVISIONAL (strike, stop: the tempo ends); the other fencer still answers in
// their tempo, and only if their replay fails to stop it does it land. A hit by the REPLAYED fencer is final and ends
// the exchange (both within AIUCHI s = a double). A PARRY of the replayed attack deletes the attacker's keyframes after
// the contact (the part that would go on past the blade to the target) and freezes their blade in the bind until they
// have focus again (their next tempo starts from it). A ring + arrow mark the fencer in focus.
//
// Both blades and both bodies collide (the live fencer AND the replayed one are stopped), events (blade contact,
// hit) are labelled, every tempo gets an action label (attack / parry / riposte + cut type), and the exchange is saved
// as one keyframe file (shinai-exchange-v1) for imitation learning and as auto-labelled data for RL.
const API = window.__playAPI;
const MODES = { '/play-record-data': 'record', '/play-back-gallery': 'gallery' };
const MODE = MODES[location.pathname.replace(/\/$/, '')];
if (API && MODE) setup(API, MODE);

function setup(API, MODE) {
  const { S, THREE: T, scene, camera, orbit, $ } = API;
  const VERSION = 'play-record-data-0.1';
  const HIT_SPEED = 1.0, AIUCHI = 0.15, DEBOUNCE = 0.4, CONTACT_TOL = 0.012, BLADE_R = API.BLADE_R;
  const READY_POS = 0.10, READY_DEG = 25, READY_HOLD = 0.4;
  const REST_SPEED = 0.3, REST_HOLD = 0.3, MOVED_SPEED = 0.8, MAX_TEMPO = 6.0, DT = 1 / 60;
  const SWEEP_N = 12, RELEASE_S = 0.5;

  // ------------------------------------------------------------------------------------------ fencers
  const up = new T.Vector3(0, 1, 0);
  function fencer(name, group, swordMesh, handMeshes) {
    return { name, group, sword: swordMesh, hands: handMeshes, track: [], free: null, clearSince: null, shown: null,
             tipHist: [] };
  }
  const F = { A: fencer('A', API.avatar, API.sword, [API.hands.R, API.hands.L]),
              B: fencer('B', API.opp, API.oppSword, API.oppHands) };
  const other = (n) => (n === 'A' ? 'B' : 'A');
  function gq(f) { f.group.updateMatrixWorld(true); return f.group.getWorldQuaternion(new T.Quaternion()); }
  function toWorld(f, hand, q) { f.group.updateMatrixWorld(true); return { hand: f.group.localToWorld(hand.clone()), q: gq(f).multiply(q) }; }
  function toLocal(f, hand, q) { f.group.updateMatrixWorld(true); return { hand: f.group.worldToLocal(hand.clone()), q: gq(f).invert().multiply(q) }; }
  const guardWorld = (f) => toWorld(f, API.HAND_REST.clone(), API.Q_NEUTRAL.clone());
  function bladeOf(p) {
    const along = up.clone().applyQuaternion(p.q);
    return { guard: p.hand.clone().addScaledVector(along, API.HANDLE - 0.05), tip: API.TIP_LOCAL.clone().applyQuaternion(p.q).add(p.hand) };
  }
  function bodyColliders(f) {
    f.group.updateMatrixWorld(true);
    const W = (x, y, z) => f.group.localToWorld(new T.Vector3(x, y, z));
    return [{ name: `${f.name}_head`, kind: 'target', owner: f.name, part: 'head', a: W(0, 1.62, 0), b: W(0, 1.62, 0), r: 0.17 },
            { name: `${f.name}_torso`, kind: 'target', owner: f.name, part: 'torso', a: W(0, 1.02, 0), b: W(0, 1.34, 0), r: 0.17 }];
  }
  function collidersOf(f, pose) {
    const bl = bladeOf(pose);
    return [{ name: `${f.name}_blade`, kind: 'blade', owner: f.name, a: bl.guard, b: bl.tip, r: BLADE_R }, ...bodyColliders(f)];
  }

  // ------------------------------------------------------------------------------------------ geometry
  function segSegDist(p1, p2, q1, q2) {
    const d1 = p2.clone().sub(p1), d2 = q2.clone().sub(q1), r = p1.clone().sub(q1);
    const a = d1.dot(d1), e = d2.dot(d2), f = d2.dot(r);
    let s, t;
    if (a < 1e-12 && e < 1e-12) return { d: r.length(), at: p1.clone() };
    if (a < 1e-12) { s = 0; t = Math.min(1, Math.max(0, f / e)); } else {
      const c = d1.dot(r);
      if (e < 1e-12) { t = 0; s = Math.min(1, Math.max(0, -c / a)); } else {
        const b = d1.dot(d2), den = a * e - b * b;
        s = den > 1e-12 ? Math.min(1, Math.max(0, (b * f - c * e) / den)) : 0;
        t = (b * s + f) / e;
        if (t < 0) { t = 0; s = Math.min(1, Math.max(0, -c / a)); } else if (t > 1) { t = 1; s = Math.min(1, Math.max(0, (b - c) / a)); }
      }
    }
    const cp = p1.clone().addScaledVector(d1, s), cq = q1.clone().addScaledVector(d2, t);
    return { d: cp.distanceTo(cq), at: cp, on: cq };
  }
  function contact(pose, cols, tol = 0) {
    const bl = bladeOf(pose);
    let best = null;
    for (const c of cols) {
      const d = segSegDist(bl.guard, bl.tip, c.a, c.b), gap = d.d - c.r - BLADE_R;
      if (gap < tol && (!best || gap < best.gap)) best = { c, gap, at: d.at, on: d.on };
    }
    return best;
  }
  const lerpPose = (a, b, m) => ({ hand: a.hand.clone().lerp(b.hand, m), q: a.q.clone().slerp(b.q, m) });
  const pen = (p, cols) => !!contact(p, cols);

  // The shown pose of fencer f for a wanted pose (tracked or replayed): stops at the other fencer's blade and body
  // (swept between frames, the blade binds), lets go RELEASE_S after the wanted pose is clear (as in /play-sandbox).
  function collide(f, want, cols, t) {
    const keep = (p) => { f.free = { hand: p.hand.clone(), q: p.q.clone() }; };
    if (!pen(want, cols)) {
      if (f.clearSince === null) f.clearSince = t;
      let m = null;
      if (f.free && t - f.clearSince < RELEASE_S) {
        for (let k = 1; k <= SWEEP_N && m === null; k++) if (pen(lerpPose(f.free, want, k / SWEEP_N), cols)) m = k / SWEEP_N;
      }
      if (m === null) { keep(want); return { ...want, stuck: false }; }
      let lo = m - 1 / SWEEP_N, hi = m;
      for (let k = 0; k < 10; k++) { const mid = (lo + hi) / 2; if (pen(lerpPose(f.free, want, mid), cols)) hi = mid; else lo = mid; }
      const shown = lerpPose(f.free, want, lo);
      const ct = contact(lerpPose(f.free, want, hi), cols);
      if (!(ct && ct.c.kind === 'blade')) keep(shown);
      return { ...shown, stuck: true };
    }
    f.clearSince = null;
    if (!f.free || pen(f.free, cols)) {                 // nothing free to come from: pull straight back
      const back = up.clone().applyQuaternion(want.q).multiplyScalar(-1);
      const p = { hand: want.hand.clone(), q: want.q.clone() };
      for (let k = 0; k < 60 && pen(p, cols); k++) p.hand.addScaledVector(back, 0.02);
      keep(p); return { ...p, stuck: true };
    }
    let lo = 0, hi = 1;
    for (let k = 0; k < 12; k++) { const mid = (lo + hi) / 2; if (pen(lerpPose(f.free, want, mid), cols)) hi = mid; else lo = mid; }
    const shown = lerpPose(f.free, want, lo);
    const ct = contact(want, cols);
    if (!(ct && ct.c.kind === 'blade')) keep(shown);
    return { ...shown, stuck: true };
  }

  // ------------------------------------------------------------------------------------------ tracks
  function sample(f, t) {                               // a fencer's recorded (shown) pose at exchange time t
    const tr = f.track;
    if (!tr.length) return guardWorld(f);
    if (t <= tr[0].t) return { hand: tr[0].hand.clone(), q: tr[0].q.clone() };
    if (t >= tr[tr.length - 1].t) { const k = tr[tr.length - 1]; return { hand: k.hand.clone(), q: k.q.clone() }; }
    let lo = 0, hi = tr.length - 1;
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (tr[m].t <= t) lo = m; else hi = m; }
    const a = tr[lo], b = tr[hi], u = (t - a.t) / Math.max(1e-6, b.t - a.t);
    return { hand: a.hand.clone().lerp(b.hand, u), q: a.q.clone().slerp(b.q, u) };
  }
  const trackEnd = (f) => (f.track.length ? f.track[f.track.length - 1].t : 0);

  // ------------------------------------------------------------------------------------------ drawing
  function place(f, pose) {                             // world pose -> the fencer's sword + hands meshes
    const L = toLocal(f, pose.hand, pose.q);
    f.sword.position.copy(L.hand); f.sword.quaternion.copy(L.q);
    const along = up.clone().applyQuaternion(L.q);
    f.hands[0].position.copy(L.hand).addScaledVector(along, API.HANDLE - 0.05 - 0.06);
    f.hands[1].position.copy(L.hand);
    f.hands.forEach((h) => (h.visible = true));
  }
  const startGhost = API.sword.clone(true);
  startGhost.traverse((o) => { if (o.isMesh) o.material = new T.MeshBasicMaterial({ color: 0x5fe0ff, transparent: true, opacity: 0.4, depthWrite: false }); });
  startGhost.visible = false; scene.add(startGhost);
  function showStartGhost(pose) {
    if (!pose) { startGhost.visible = false; return; }
    startGhost.visible = true; startGhost.position.copy(pose.hand); startGhost.quaternion.copy(pose.q);
  }
  const spark = new T.Mesh(new T.SphereGeometry(0.06, 16, 12), new T.MeshBasicMaterial({ color: 0xffe066, transparent: true, opacity: 0, depthTest: false }));
  scene.add(spark);
  let sparkUntil = 0;
  function feedback(ev, now) {
    if (ev.type === 'blade_contact') { spark.position.fromArray(ev.at); sparkUntil = now + 0.3; API.vignette('on parry'); }
    if (ev.type === 'hit') API.vignette('on hit');
  }
  function animateFeedback(now) {
    const k = Math.max(0, (sparkUntil - now) / 0.3);
    spark.material.opacity = k; spark.scale.setScalar(1 + 2 * (1 - k));
  }

  // the focus marker: a ring on the floor under the fencer you control + an arrow bobbing over its head
  const focusRing = new T.Mesh(new T.TorusGeometry(0.42, 0.018, 8, 64), new T.MeshBasicMaterial({ color: 0x5fe0ff, transparent: true, opacity: 0.85 }));
  focusRing.rotation.x = Math.PI / 2; focusRing.position.y = 0.02; scene.add(focusRing);
  const focusArrow = new T.Mesh(new T.ConeGeometry(0.07, 0.16, 20), new T.MeshBasicMaterial({ color: 0x5fe0ff }));
  focusArrow.rotation.x = Math.PI; scene.add(focusArrow);
  function updateFocus(now) {
    const on = ['ready', 'tempo', 'pause'].includes(X.state);
    focusRing.visible = focusArrow.visible = on;
    if (!on) return;
    const g = F[X.active].group.position;
    focusRing.position.set(g.x, 0.02, g.z);
    focusArrow.position.set(g.x, 2.05 + 0.05 * Math.sin(now * 5), g.z);
    focusRing.material.opacity = X.state === 'tempo' ? 0.95 : 0.5 + 0.35 * Math.abs(Math.sin(now * 3));
  }

  // camera: behind the active fencer (B's view = A's mirrored through the middle between them)
  function viewFor(n) {
    const p = API.VIEW0.pos.clone(), tg = API.VIEW0.target.clone();
    if (n === 'B') { p.set(-p.x, p.y, -API.OPP_D - p.z); tg.set(-tg.x, tg.y, -API.OPP_D - tg.z); }
    return { p, tg };
  }
  let camAnim = null;
  function switchView(n, now) { camAnim = { from: { p: camera.position.clone(), tg: orbit.target.clone() }, to: viewFor(n), t0: now, dur: 0.8 }; }
  function animateCamera(now) {
    if (!camAnim) return;
    const u = Math.min(1, (now - camAnim.t0) / camAnim.dur), e = u * u * (3 - 2 * u);
    camera.position.copy(camAnim.from.p).lerp(camAnim.to.p, e); orbit.target.copy(camAnim.from.tg).lerp(camAnim.to.tg, e);
    if (u >= 1) camAnim = null;
  }

  // ------------------------------------------------------------------------------------------ events + labels
  function tipSpeed(f) {
    const h = f.tipHist, n = h.length;
    return n > 2 ? h[n - 1].p.distanceTo(h[n - 3].p) / Math.max(1e-3, h[n - 1].t - h[n - 3].t) : 0;
  }
  function pushTip(f, pose, t) { f.tipHist.push({ t, p: bladeOf(pose).tip }); if (f.tipHist.length > 8) f.tipHist.shift(); }
  let touching = {}, lastEv = {};
  function initTouching(pa, pb) {
    // contacts that already exist when a tempo starts (a bind the fencer starts frozen in) are not new events
    touching = {}; lastEv = {};
    if (!pa || !pb) return;
    const d = segSegDist(bladeOf(pa).guard, bladeOf(pa).tip, bladeOf(pb).guard, bladeOf(pb).tip);
    if (d.d - 2 * BLADE_R < CONTACT_TOL * 2) touching.blades = true;
    if (contact(pa, bodyColliders(F.B), CONTACT_TOL)) touching.hit_A = true;
    if (contact(pb, bodyColliders(F.A), CONTACT_TOL)) touching.hit_B = true;
  }
  function detect(X, t, emit) {                         // contacts of both fencers' SHOWN swords at exchange time t
    const out = [];
    const pa = F.A.shown, pb = F.B.shown;
    if (!pa || !pb) return out;
    const now = {};
    const sA = tipSpeed(F.A), sB = tipSpeed(F.B);
    const blades = segSegDist(bladeOf(pa).guard, bladeOf(pa).tip, bladeOf(pb).guard, bladeOf(pb).tip);
    if (blades.d - 2 * BLADE_R < CONTACT_TOL) {
      now.blades = true;
      if (!touching.blades && t - (lastEv.blades || -1e9) > DEBOUNCE) {
        lastEv.blades = t;
        // the fencer answering a replayed action still in progress is the defender (a parry); otherwise the slower blade
        const P = other(X), replaying = F[P].track.length && trackEnd(F[P]) > t + 0.02;
        const defender = replaying ? X : (sA < sB ? 'A' : 'B');
        out.push({ type: 'blade_contact', t, defender, attacker: other(defender), speed_A: r2(sA), speed_B: r2(sB),
                   at: blades.at.toArray().map(r3), active: X });
      }
    }
    for (const [n, p, sp] of [['A', pa, sA], ['B', pb, sB]]) {
      const ct = contact(p, bodyColliders(F[other(n)]), CONTACT_TOL);
      const key = `hit_${n}`;
      if (!ct) continue;
      now[key] = true;
      if (touching[key] || t - (lastEv[key] || -1e9) < DEBOUNCE || sp < HIT_SPEED) continue;
      lastEv[key] = t;
      out.push({ type: 'hit', t, by: n, on: other(n), part: ct.c.part, speed_mps: r2(sp), at: ct.at.toArray().map(r3), active: X });
    }
    touching = now;
    out.forEach(emit);
    return out;
  }
  const r2 = (x) => Math.round(x * 100) / 100, r3 = (x) => Math.round(x * 1000) / 1000, r5 = (x) => Math.round(x * 1e5) / 1e5;

  // The cut of a tempo, from the tip path in the fencer's OWN frame (x right, y up, -z toward the opponent) around
  // its fastest moment: thrust / zornhau (descending diagonal from the right shoulder, Liechtenauer's wrath cut) /
  // oberhau_{right,left} / scheitelhau / unterhau_{right,left} / zwerchhau (high horizontal) / mittelhau / none.
  function classifyCut(f, t0, t1) {
    // the free (not held) keys: a blade held at a collider and released jumps, which is not a cut
    const pts = f.track.filter((k) => k.t >= t0 && k.t <= t1 && !k.stuck).map((k) => {
      const L = toLocal(f, k.hand, k.q);
      return { t: k.t, tip: API.TIP_LOCAL.clone().applyQuaternion(L.q).add(L.hand), dir: up.clone().applyQuaternion(L.q) };
    });
    if (pts.length < 5) return { cut: 'none', peak_mps: 0 };
    let best = 0, bi = 0;
    for (let i = 1; i < pts.length; i++) {
      const v = pts[i].tip.distanceTo(pts[i - 1].tip) / Math.max(1e-3, pts[i].t - pts[i - 1].t);
      if (v > best) { best = v; bi = i; }
    }
    const w = (t) => pts.reduce((b, p) => (Math.abs(p.t - t) < Math.abs(b.t - t) ? p : b));
    const a = w(pts[bi].t - 0.2), b = w(pts[bi].t + 0.15);
    const d = b.tip.clone().sub(a.tip), n = d.length();
    const turn = a.dir.angleTo(b.dir) * 180 / Math.PI;          // a cut swings the blade, a thrust keeps it pointing
    const fwd = -d.z, down = -d.y, side = d.x, lat = Math.hypot(side, down);
    let cut = 'none';
    if (n >= 0.15 && best >= 1.0) {
      if (turn < 25 && fwd > 0.6 * n) cut = 'thrust';
      else if (lat < 0.1) cut = 'thrust';
      else if (down > 0.4 * lat && Math.abs(side) < 0.5 * down) cut = 'scheitelhau';
      else if (down > 0.4 * lat) cut = side < 0 ? (a.tip.x > 0 && a.tip.y > 1.5 ? 'zornhau' : 'oberhau_right') : 'oberhau_left';
      else if (-down > 0.4 * lat) cut = side < 0 ? 'unterhau_right' : 'unterhau_left';
      else cut = b.tip.y > 1.45 ? 'zwerchhau' : 'mittelhau';
    }
    return { cut, peak_mps: r2(best), turn_deg: Math.round(turn), from: a.tip.toArray().map(r3), to: b.tip.toArray().map(r3) };
  }
  function labelTempo(tp) {
    const X = tp.active;
    const parries = tp.events.filter((e) => e.type === 'blade_contact' && e.defender === X);
    const c = classifyCut(F[X], parries.length ? parries[0].t : tp.t_start, tp.t_end);
    tp.cut = c;
    tp.action = parries.length ? (c.cut !== 'none' ? 'parry+riposte' : 'parry') : (c.cut !== 'none' ? 'attack' : 'hold');
    tp.reached_target = tp.events.some((e) => e.type === 'hit' && e.by === X);
    tp.was_hit = tp.events.some((e) => e.type === 'hit' && e.final && e.on === X);
    tp.label = `${tp.action}${c.cut !== 'none' ? ':' + c.cut : ''}`;
    return tp;
  }

  // ------------------------------------------------------------------------------------------ the exchange engine
  // states: idle -> ready -> tempo -> (pause -> ready -> tempo)* -> ended ; playback any time after a tempo
  const X = { state: 'idle', active: 'A', k: 0, t_s: 0, readySince: null, readyLoop0: 0, recStart: 0,
              moved: false, restSince: null, pendingEnd: null, ex: null, playT: 0, playing: false };
  window.__playRecord = { X, F, sample, classifyCut, get runScripted() { return runScripted; } };   // tests + synthetic data
  function newExchange() {
    F.A.track = []; F.B.track = []; F.A.free = F.B.free = null; F.A.clearSince = F.B.clearSince = null;
    F.A.tipHist = []; F.B.tipHist = []; touching = {}; lastEv = {};
    X.ex = { id: new Date().toISOString().replace(/[-:T.]/g, '').slice(0, 14) + '_' + Math.random().toString(36).slice(2, 8),
             created: new Date().toISOString(), tempos: [], events: [], outcome: null };
    X.active = 'A'; X.k = 0; X.t_s = 0;
  }
  function startPose(n) { return F[n].track.length ? sample(F[n], trackEnd(F[n])) : guardWorld(F[n]); }
  function enterReady(now) {
    X.state = 'ready'; X.readySince = null; X.readyLoop0 = now;
    X.t_s = trackEnd(F[X.active]);
    API.opp.visible = true; API.post.visible = false;
    showStartGhost(startPose(X.active));
    status(`${X.active === 'A' ? 'A (blue)' : 'B (red)'}: match the cyan start pose`);
  }
  function startTempo(now) {
    X.state = 'tempo'; X.recStart = now; X.moved = false; X.restSince = null; X.pendingEnd = null;
    X.tempo = { k: X.k + 1, active: X.active, t_start: r5(X.t_s), events: [] };
    showStartGhost(null);
    F[X.active].free = null; F[X.active].clearSince = null;
    initTouching(X.active === 'A' ? F.A.shown : F.B.shown, X.active === 'A' ? F.B.shown : F.A.shown);
    status(`tempo ${X.k + 1}: ${X.active} acts${X.k ? ' (the other replays)' : ''} - Space ends the tempo, E the exchange`);
  }
  // one step of a tempo at exchange time tau: the passive fencer replays, the active one follows `want` (world pose)
  function stepTempo(want, tau, now) {
    const A = X.active, Pn = other(A), fa = F[A], fp = F[Pn];
    const replay = sample(fp, tau);
    fp.shown = collide(fp, replay, collidersOf(fa, fa.shown || startPose(A)).filter((c) => c.kind === 'blade' || c.owner === A), tau);
    fa.shown = collide(fa, want, collidersOf(fp, fp.shown), tau);
    pushTip(fa, fa.shown, tau); pushTip(fp, fp.shown, tau);
    fa.track.push({ t: r5(tau), hand: fa.shown.hand.clone(), q: fa.shown.q.clone(), th: want.hand.clone(), tq: want.q.clone(),
                    stuck: !!fa.shown.stuck, live: true });
    const evs = detect(A, tau, (e) => {
      if (e.type === 'blade_contact' && e.defender === A && fp.track.length) {
        // the live fencer parried the replayed attack: drop the attacker's keyframes after the contact and freeze
        // their blade in the bind until their next tempo
        const cut = fp.track.filter((k) => k.t > tau).length;
        fp.track = fp.track.filter((k) => k.t <= tau);
        fp.track.push({ t: r5(tau), hand: fp.shown.hand.clone(), q: fp.shown.q.clone(), th: fp.shown.hand.clone(), tq: fp.shown.q.clone(),
                        stuck: true, frozen: true });
        e.parry = true; e.removed_keyframes = cut; e.frozen = Pn;
      }
      if (e.type === 'hit') { e.final = e.by === Pn; if (!e.final) e.provisional = true; }
      X.tempo.events.push(e); X.ex.events.push(e); feedback(e, now);
    });
    // end conditions: a final hit (the replayed fencer landed) -> wait AIUCHI for a double, then the exchange ends;
    // a provisional hit (the live fencer reached the target) -> the strike stops, the tempo ends shortly after
    const sp = tipSpeed(fa);
    if (sp > MOVED_SPEED) X.moved = true;
    for (const e of evs) if (e.type === 'hit' && X.pendingEnd === null) X.pendingEnd = tau + (e.final ? AIUCHI : 0.25);
    if (X.pendingEnd !== null && tau >= X.pendingEnd) return endTempo(tau, now, true);
    const minEnd = Math.max(trackEnd(fp), X.t_s + 0.4);
    if (X.moved && tau >= minEnd) {
      if (sp < REST_SPEED) { if (X.restSince === null) X.restSince = tau; if (tau - X.restSince >= REST_HOLD) return endTempo(tau, now, false); }
      else X.restSince = null;
    }
    if (tau - X.t_s > MAX_TEMPO) return endTempo(tau, now, false);
    return null;
  }
  function endTempo(tau, now, byHit) {
    const tp = X.tempo; tp.t_end = r5(tau);
    labelTempo(tp); X.ex.tempos.push(tp); X.k++;
    if (X.ex.events.some((e) => e.type === 'hit' && e.final)) { finish(now, outcomeFrom(X.ex.events)); return 'ended'; }
    X.state = 'pause'; X.pauseUntil = now + 0.9;
    X.active = other(X.active); switchView(X.active, now);
    status(`tempo ${X.k} recorded (${tp.label}) - switching to ${X.active}`);
    return 'pause';
  }
  function outcomeFrom(events) {
    // final hits end the exchange; a hit by the other fencer within AIUCHI (final or provisional) makes it a double
    const hits = events.filter((e) => e.type === 'hit'), final = hits.filter((e) => e.final);
    if (!final.length) {
      const open = hits.filter((e) => e.provisional).pop();
      return open ? { type: 'ended_by_user', unanswered_hit: { by: open.by, on: open.on, part: open.part, t: open.t } } : { type: 'ended_by_user' };
    }
    const first = final[0], second = hits.find((h) => h.by !== first.by && Math.abs(h.t - first.t) <= AIUCHI);
    if (second) return { type: 'double', t: first.t, hits: [first, second] };
    return { type: 'hit', by: first.by, on: first.on, part: first.part, t: first.t, speed_mps: first.speed_mps };
  }
  function finish(now, outcome) {
    if (X.state === 'tempo' && X.tempo && !X.tempo.t_end) {
      const tau = X.t_s + (now - X.recStart); X.tempo.t_end = r5(tau); labelTempo(X.tempo); X.ex.tempos.push(X.tempo); X.k++;
    }
    X.ex.outcome = outcome;
    X.ex.labels = labels(X.ex);
    X.state = 'ended'; showStartGhost(null);
    status(`exchange over: ${outcomeText(outcome)} - P plays it back, Start for a new one`);
    if (!X.noSave && !(MODE === 'gallery' && X.ex.meta_example)) saveExchange(exchangeJson()).then(renderList);
    X.playT = 0;
  }
  function outcomeText(o) {
    if (!o) return '';
    if (o.type === 'hit') return `${o.by} hits ${o.on}'s ${o.part} (${o.speed_mps} m/s)`;
    if (o.type === 'double') return 'double hit (aiuchi)';
    return 'ended without a hit';
  }
  function labels(ex) {
    // auto labels, NO reward values: binary flags per fencer (the RL side multiplies them by weights it chooses)
    const o = ex.outcome || {};
    const flags = (n) => ({
      win: +(o.type === 'hit' && o.by === n), loss: +(o.type === 'hit' && o.on === n), double: +(o.type === 'double'),
      hit_given: +ex.events.some((e) => e.type === 'hit' && e.final && e.by === n),
      hit_taken: +ex.events.some((e) => e.type === 'hit' && e.final && e.on === n),
      hit_given_provisional: +ex.events.some((e) => e.type === 'hit' && e.provisional && e.by === n),
      parry: +ex.events.some((e) => e.type === 'blade_contact' && e.parry && e.defender === n),
    });
    return { outcome: o.type, winner: o.type === 'hit' ? o.by : null, flags: { A: flags('A'), B: flags('B') },
             tempos: ex.tempos.map((t) => `${t.active}:${t.label}`), parries: ex.events.filter((e) => e.type === 'blade_contact' && e.parry).length };
  }

  // ------------------------------------------------------------------------------------------ live frames
  S.modeHook = (pose, t) => {
    const now = performance.now() / 1000;
    animateCamera(now); animateFeedback(now); updateFocus(now);
    if (X.state === 'playback' || X.state === 'idle' || X.state === 'ended') { if (X.state === 'playback') playbackFrame(now); else idleFrame(pose); return null; }
    const A = X.active, fa = F[A], fp = F[other(A)];
    if (X.state === 'pause') {
      place(fp, sample(fp, trackEnd(fp))); place(fa, startPose(A));
      if (now >= X.pauseUntil) enterReady(now);
      return null;
    }
    const want = pose ? toWorld(fa, pose.hand, pose.q) : null;
    if (X.state === 'ready') {
      // the other fencer's last action loops; the active one moves freely, the cyan ghost is the pose to match
      const end = trackEnd(fp), span = Math.max(0.6, end - X.t_s + 0.5);
      const loopT = end > X.t_s ? X.t_s + ((now - X.readyLoop0) % span) : end;
      place(fp, sample(fp, loopT));
      if (!want) { status(`${A}: the tag is not seen`); return null; }
      place(fa, want);
      const sp = startPose(A), dpos = want.hand.distanceTo(sp.hand), dang = 2 * Math.acos(Math.min(1, Math.abs(want.q.dot(sp.q)))) * 180 / Math.PI;
      const ok = dpos < READY_POS && dang < READY_DEG;
      if (ok) { if (X.readySince === null) X.readySince = now; if (now - X.readySince >= READY_HOLD) { fa.shown = sp; fp.shown = sample(fp, X.t_s); startTempo(now); } }
      else X.readySince = null;
      status(`${A === 'A' ? 'A (blue)' : 'B (red)'}: match the start pose - ${(dpos * 100).toFixed(0)} cm, ${dang.toFixed(0)} deg off` +
             (ok ? ' - hold ...' : ''));
      return bladeOf(want).tip;
    }
    if (X.state === 'tempo') {
      const tau = X.t_s + (now - X.recStart);
      const w = want || (fa.shown ? { hand: fa.shown.hand.clone(), q: fa.shown.q.clone() } : startPose(A));
      stepTempo(w, tau, now);
      place(fa, fa.shown); place(fp, fp.shown);
      return bladeOf(fa.shown).tip;
    }
    return null;
  };
  function idleFrame(pose) {
    // before an exchange: A follows the tag (no collisions), B stands in guard
    if (pose) place(F.A, toWorld(F.A, pose.hand, pose.q));
    if (X.state === 'idle') place(F.B, guardWorld(F.B));
  }

  // ------------------------------------------------------------------------------------------ keyframe playback
  function exchangeEnd(ex) { return Math.max(trackEnd(F.A), trackEnd(F.B)); }
  function startPlayback() {
    if (!F.A.track.length) { status('nothing recorded yet'); return; }
    X.state = 'playback'; X.playing = true; X.playT = 0; X.playLast = performance.now() / 1000; X.playEvents = new Set();
    API.opp.visible = true; API.post.visible = false; showStartGhost(null);
    $('rdSlider').max = exchangeEnd().toFixed(3);
    renderTimeline();
  }
  function playbackFrame(now) {
    const end = exchangeEnd();
    if (X.playing) { X.playT += (now - X.playLast) * parseFloat($('rdSpeed').value); if (X.playT > end + 0.6) X.playT = 0; }
    X.playLast = now;
    const t = Math.min(X.playT, end);
    place(F.A, sample(F.A, t)); place(F.B, sample(F.B, t));
    $('rdSlider').value = t.toFixed(3);
    markTimeline(t);
    const evs = (X.ex ? X.ex.events : []).filter((e) => e.t <= t && e.t > t - 0.05);
    for (const e of evs) { const key = `${e.type}${e.t}`; if (!X.playEvents.has(key)) { X.playEvents.add(key); feedback(e, now); } }
    if (t < 0.02) X.playEvents.clear();
    const tp = (X.ex ? X.ex.tempos : []).find((p) => t >= p.t_start && t <= p.t_end);
    status(`playback ${t.toFixed(2)} / ${end.toFixed(2)} s` + (tp ? `  tempo ${tp.k}: ${tp.active} ${tp.label}` : '') +
           (X.ex && X.ex.outcome && t >= end - 0.01 ? `  -> ${outcomeText(X.ex.outcome)}` : ''));
  }

  // ------------------------------------------------------------------------------------------ the Zornhau example
  // Scripted with the same engine (collisions, events, labels): tempo 1 A cuts a Zornhau from the right shoulder at B's
  // head; tempo 2 B answers with the Zornhau too, binds A's blade and thrusts (Zornhau-Ort) at A's face.
  function scripted(f, keys) {                           // keys: [t, hand local [x,y,z], blade dir local [x,y,z]]
    return (t) => {
      let i = 0; while (i < keys.length - 2 && keys[i + 1][0] <= t) i++;
      const [ta, ha, da] = keys[i], [tb, hb, db] = keys[Math.min(i + 1, keys.length - 1)];
      const u = Math.min(1, Math.max(0, (t - ta) / Math.max(1e-6, tb - ta))), e = u * u * (3 - 2 * u);
      const hand = new T.Vector3(...ha).lerp(new T.Vector3(...hb), e);
      const qa = new T.Quaternion().setFromUnitVectors(up, new T.Vector3(...da).normalize());
      const qb = new T.Quaternion().setFromUnitVectors(up, new T.Vector3(...db).normalize());
      return toWorld(f, hand, qa.slerp(qb, e));
    };
  }
  const G = API.HAND_REST.toArray(), GD = up.clone().applyQuaternion(API.Q_NEUTRAL).toArray();
  // A: up to the right shoulder (Vom Tag), then a descending diagonal from the right that ends at B's head
  const ZORN_A = [[0, G, GD], [0.2, G, GD], [0.55, [0.24, 1.45, -0.1], [0.3, 0.8, 0.5]],
                  [0.72, [0.2, 1.5, -0.38], [-0.15, 0.75, -0.65]], [0.9, [0.12, 1.48, -0.62], [-0.12, 0.04, -1]],
                  [1.4, [0.12, 1.48, -0.62], [-0.12, 0.04, -1]]];
  // B: the counter-Zornhau into A's incoming blade (the bind), then the thrust from the bind at A's face (Zornhau-Ort)
  const ZORN_B = [[0, G, GD], [0.2, G, GD], [0.5, [0.22, 1.42, -0.12], [0.25, 0.85, 0.45]],
                  [0.78, [0.1, 1.45, -0.45], [-0.3, 0.3, -1]], [1.15, [0.08, 1.45, -0.5], [-0.25, 0.25, -1]],
                  [1.45, [0.03, 1.46, -0.78], [-0.02, 0.12, -1]], [1.9, [0.03, 1.46, -0.8], [-0.02, 0.12, -1]]];
  // Run a scripted exchange through the engine (physics, events, labels): tempos = [{who, keys}], keys in the fencer's
  // own frame [[t, hand, blade dir], ...] relative to the tempo start (null = hold). With `fromStart`, the tempo's
  // start pose (the end of that fencer's track) is put in as the first key, so a script never jumps.
  function runScripted(tempos, opts = {}) {
    newExchange();
    if (opts.example) X.ex.meta_example = opts.example;
    if (opts.synthetic) X.ex.synthetic = opts.synthetic;
    X.noSave = !!opts.noSave;
    const now = performance.now() / 1000;
    for (const tp of tempos) {
      const who = tp.who;
      X.active = who; X.t_s = trackEnd(F[who]);
      F[who].free = null; F[other(who)].free = null; F[who].shown = startPose(who); F[other(who)].shown = sample(F[other(who)], X.t_s);
      X.tempo = { k: X.k + 1, active: who, t_start: X.t_s, events: [] }; X.moved = false; X.restSince = null; X.pendingEnd = null;
      initTouching(who === 'A' ? F.A.shown : F.B.shown, who === 'A' ? F.B.shown : F.A.shown);
      const hold = startPose(who);
      let keys = tp.keys;
      if (keys && opts.fromStart) {
        const L = toLocal(F[who], hold.hand, hold.q);
        keys = [[0, L.hand.toArray(), up.clone().applyQuaternion(L.q).toArray()], ...keys.map((k) => [k[0] + (tp.lead || 0.05), k[1], k[2]])];
      }
      const drive = keys ? scripted(F[who], keys) : () => ({ hand: hold.hand.clone(), q: hold.q.clone() });
      if (!keys) X.moved = true;                         // a deliberate hold: may end at rest
      let r = null;
      for (let tau = X.t_s; r === null && tau < X.t_s + MAX_TEMPO + 0.1; tau += DT) r = stepTempo(drive(tau - X.t_s), tau, now);
      if (r === 'ended') break;
      X.state = 'idle';
    }
    if (X.state !== 'ended') finish(now, outcomeFrom(X.ex.events));
    X.noSave = false;
    return exchangeJson();
  }
  function loadExample() {
    // tempo 3: A, frozen in the bind by B's parry, does not answer in time -> B's replayed thrust lands
    runScripted([{ who: 'A', keys: ZORN_A }, { who: 'B', keys: ZORN_B }, { who: 'A', keys: null }],
      { example: 'Liechtenauer Zornhau: A cuts from the right shoulder at the head (provisional); B answers with a ' +
                 'counter-Zornhau, parries into the bind (A frozen there) and thrusts (Zornhau-Ort); A holds -> the thrust lands' });
    startPlayback();
  }

  // ------------------------------------------------------------------------------------------ the file
  const v3 = (v) => v.toArray().map(r5), qv = (q) => q.toArray().map(r5);
  function exchangeJson() {
    const tr = (f) => f.track.map((k) => ({ t: k.t, hand: v3(k.hand), q: qv(k.q), tip: v3(bladeOf(k).tip),
                                            th: v3(k.th), tq: qv(k.tq), stuck: k.stuck ? 1 : 0 }));
    return {
      format: 'shinai-exchange-v1', app_version: VERSION,
      meta: { exchange_id: X.ex.id, created: X.ex.created, player: $('player').value.trim(), user_agent: navigator.userAgent,
              example: X.ex.meta_example || null, synthetic: X.ex.synthetic || !!X.ex.meta_example,
              tag: { dict: S.dictName, ids: S.tagIdsText }, gain: parseFloat($('gain').value),
              fencers: { A: { color: 'blue', origin: [0, 0, 0], facing: [0, 0, -1] },
                         B: { color: 'red', origin: [0, 0, -API.OPP_D], facing: [0, 0, 1] } },
              geometry: { handle_m: API.HANDLE, blade_m: API.BLADE, blade_radius_m: BLADE_R, head_radius_m: 0.17, torso: 'capsule y 1.02-1.34 m, r 0.17' },
              rules: { hit_min_tip_speed_mps: HIT_SPEED, aiuchi_s: AIUCHI, contact_tolerance_m: CONTACT_TOL } },
      doc: 'World frame = A\'s avatar frame (three.js: x = A\'s right, y up, -z from A toward B; metres). tracks.X[] at the ' +
           'exchange clock t (s): hand / q (xyzw) = the SHOWN sword (stopped by the other fencer\'s blade and body), tip = its ' +
           'blade tip; th / tq = the wanted pose (tracked live, or replayed), stuck = 1 when held. Each fencer is recorded in ' +
           'its own tempos and replayed in the other\'s, so each track is continuous. tempos[] = {k, active, t_start, t_end, ' +
           'events, action (attack | parry | parry+riposte | hold), cut {cut, peak_mps, from, to (own frame)}, label}. ' +
           'events: blade_contact {defender, attacker, speeds; parry, removed_keyframes, frozen: a parried replay was cut there} | ' +
           'hit {by, on, part, speed_mps, final (the replayed fencer landed) | provisional (the live fencer reached the ' +
           'target; answered next tempo)}. Track keys with frozen = 1: a blade held in the bind after a parry. outcome: hit | double | ' +
           'ended_by_user; labels.flags per fencer: binary win / loss / double / hit_given / hit_taken / hit_given_provisional / ' +
           'parry (no reward values: weights are chosen downstream).',
      tracks: { A: tr(F.A), B: tr(F.B) }, tempos: X.ex.tempos, events: X.ex.events, outcome: X.ex.outcome, labels: X.ex.labels,
    };
  }
  let dbp = null;
  function db() {
    if (!dbp) dbp = new Promise((res, rej) => { const r = indexedDB.open('play-exchanges', 1);
      r.onupgradeneeded = () => r.result.createObjectStore('exchanges', { keyPath: 'meta.exchange_id' });
      r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error); });
    return dbp;
  }
  async function idb(mode, fn) {
    const d = await db();
    return new Promise((res, rej) => { const t = d.transaction('exchanges', mode); const out = fn(t.objectStore('exchanges'));
      t.oncomplete = () => res(out && out.result !== undefined ? out.result : out); t.onerror = () => rej(t.error); });
  }
  async function saveExchange(j) {
    try { await idb('readwrite', (st) => st.put({ ...j, uploaded: false })); } catch (e) { console.warn(e); }
    if ($('rdAutoUpload').checked) await upload(j.meta.exchange_id);
  }
  async function upload(id) {
    const j = await idb('readonly', (st) => st.get(id));
    if (!j) return;
    const headers = { 'Content-Type': 'application/json' }; const tok = $('token').value.trim(); if (tok) headers['X-Play-Token'] = tok;
    try {
      const r = await fetch('/api/play/exchanges', { method: 'POST', headers, body: JSON.stringify({ ...j, uploaded: undefined }) });
      const res = await r.json(); if (!r.ok) throw new Error(res.error || r.status);
      j.uploaded = true; await idb('readwrite', (st) => st.put(j));
      API.msg('rdMsg', `uploaded exchange ${id}: ${res.saved.tempos} tempos, ${res.saved.outcome}`, 'ok');
    } catch (e) { API.msg('rdMsg', 'upload failed: ' + e.message, 'err'); }
    renderList();
  }
  async function syncUnsent() {               // runs saved here but never uploaded (offline, a failed upload) go up now
    try {
      const all = (await idb('readonly', (st) => st.getAll())) || [];
      for (const j of all) if (!j.uploaded) await upload(j.meta.exchange_id);
    } catch (e) { console.warn(e); }
  }
  async function renderList() {
    const all = ((await idb('readonly', (st) => st.getAll())) || []).sort((a, b) => b.meta.created.localeCompare(a.meta.created));
    const box = MODE === 'gallery' ? $('gLocal') : $('rdList'); box.innerHTML = '';
    for (const j of all.slice(0, 20)) {
      const d = document.createElement('div');
      d.innerHTML = `<b>${j.meta.exchange_id}</b>${j.meta.example ? ' (example)' : ''}<br>${j.tempos.length} tempos: ` +
        `${j.tempos.map((t) => t.active + ' ' + t.label).join(' / ')}<br>${outcomeText(j.outcome)} ` +
        `${j.uploaded ? '<span style="color:var(--ok)">uploaded</span>' : ''}<br>`;
      const mk = (txt, fn) => { const b = document.createElement('button'); b.textContent = txt; b.onclick = fn; d.appendChild(b); };
      mk('Upload', () => upload(j.meta.exchange_id));
      mk('Download', () => { const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([JSON.stringify(j)], { type: 'application/json' }));
        a.download = `exchange_${j.meta.exchange_id}.json`; a.click(); });
      mk('Play', () => loadIntoEngine(j));
      box.appendChild(d);
    }
    if (!all.length) box.textContent = 'No exchanges yet.';
  }
  function loadIntoEngine(j) {                           // a saved exchange back into the engine for playback
    const P = (a) => new T.Vector3(...a), Q = (a) => new T.Quaternion(...a);
    for (const n of ['A', 'B']) F[n].track = j.tracks[n].map((k) => ({ t: k.t, hand: P(k.hand), q: Q(k.q), th: P(k.th), tq: Q(k.tq), stuck: !!k.stuck }));
    X.ex = { id: j.meta.exchange_id, created: j.meta.created, tempos: j.tempos, events: j.events, outcome: j.outcome, labels: j.labels,
             meta_example: j.meta.example };
    startPlayback();
  }

  // ------------------------------------------------------------------------------------------ timeline (tempos + events)
  function renderTimeline() {
    const box = $('rdTimeline'); box.innerHTML = '';
    if (!X.ex) return;
    const items = [...(X.ex.tempos || []).map((tp) => ({ t: tp.t_start, k: tp.k, txt: `tempo ${tp.k}: ${tp.active} ${tp.label} ` +
                     `(${tp.t_start.toFixed(2)}-${(tp.t_end || 0).toFixed(2)} s)`, cls: 'tempo' })),
                   ...(X.ex.events || []).map((e) => ({ t: e.t, cls: 'event', txt: `  ${e.t.toFixed(2)} s ` +
                     (e.type === 'hit' ? `HIT ${e.by} -> ${e.on} ${e.part}${e.final ? '' : ' (provisional)'}` :
                      `${e.parry ? 'PARRY by ' + e.defender : 'blade contact'}${e.removed_keyframes ? `, ${e.removed_keyframes} keyframes removed` : ''}`) }))]
      .sort((a, b) => a.t - b.t || (a.cls === 'tempo' ? -1 : 1) - (b.cls === 'tempo' ? -1 : 1) || (a.k || 0) - (b.k || 0));
    const head = document.createElement('div');
    head.innerHTML = `<b>${X.ex.id}</b>${X.ex.meta_example ? ' (demo)' : ''}: ${outcomeText(X.ex.outcome)}`;
    box.appendChild(head);
    for (const it of items) {
      const d = document.createElement('div'); d.className = 'ti'; d.textContent = it.txt; d.dataset.t = it.t;
      d.onclick = () => { if (X.state !== 'playback') startPlayback(); X.playing = false; X.playT = it.t; };
      box.appendChild(d);
    }
  }
  function markTimeline(t) {
    for (const d of $('rdTimeline').querySelectorAll('.ti')) d.classList.toggle('now', Math.abs(parseFloat(d.dataset.t) - t) < 0.06);
  }

  // ------------------------------------------------------------------------------------------ the gallery
  async function renderGallery() {
    const demos = $('gDemos'); demos.innerHTML = '';
    const dd = document.createElement('div');
    dd.innerHTML = `<b>Liechtenauer's Zornhau</b><br>A cuts a Zornhau; B counters into the bind and thrusts; A holds.<br>`;
    const b = document.createElement('button'); b.textContent = 'Play'; b.onclick = loadExample; dd.appendChild(b);
    demos.appendChild(dd);
    const srv = $('gServer'); srv.textContent = 'loading ...';
    try {
      const list = (await (await fetch('/api/play/exchanges')).json()).exchanges || [];
      srv.innerHTML = '';
      for (const r of list.slice().reverse()) {
        const d = document.createElement('div');
        d.innerHTML = `<b>${r.exchange_id}</b>${r.example === '1' ? ' (demo)' : ''}<br>received ${r.received}` +
          `${r.player ? ', ' + r.player : ''}<br>${r.labels}<br>outcome: ${r.outcome}${r.winner ? ' (' + r.winner + ')' : ''}<br>`;
        const pb = document.createElement('button'); pb.textContent = 'Play';
        pb.onclick = async () => { const j = await (await fetch(`/api/play/exchanges/${r.exchange_id}`)).json(); loadIntoEngine(j); };
        d.appendChild(pb); srv.appendChild(d);
      }
      if (!list.length) srv.textContent = 'none uploaded yet';
    } catch (e) { srv.textContent = 'could not list: ' + e.message; }
    renderSynth();
  }
  let synthList = null;
  async function renderSynth() {
    const box = $('gSynth');
    try {
      if (!synthList) {
        synthList = (await (await fetch('/api/play/exchanges-synth')).json()).exchanges || [];
        const outs = [...new Set(synthList.map((r) => `${r.intent.attack} vs ${r.intent.defence}`))].sort();
        for (const o of outs) { const op = document.createElement('option'); op.value = o; op.textContent = o; $('gSynthFilter').appendChild(op); }
        $('gSynthFilter').onchange = renderSynth;
      }
      const f = $('gSynthFilter').value;
      const rows = synthList.filter((r) => !f || `${r.intent.attack} vs ${r.intent.defence}` === f);
      box.innerHTML = '';
      for (const r of rows.slice(0, 200)) {
        const d = document.createElement('div');
        d.innerHTML = `<b>${r.exchange_id}</b> ${r.intent.attack} vs ${r.intent.defence} (+${r.intent.riposte}, ${r.intent.third})<br>` +
          `${r.labels}<br>outcome: ${r.outcome}${r.winner ? ' (' + r.winner + ')' : ''} `;
        const b = document.createElement('button'); b.textContent = 'Play';
        b.onclick = async () => loadIntoEngine(await (await fetch(`/api/play/exchanges-synth/${r.exchange_id}`)).json());
        d.appendChild(b); box.appendChild(d);
      }
      if (!synthList.length) box.textContent = 'none (python analysis/synth_exchanges.py)';
    } catch (e) { box.textContent = 'could not list: ' + e.message; }
  }

  // ------------------------------------------------------------------------------------------ UI
  function status(txt) { $('rdStatus').textContent = txt; $('rdStatus').style.display = 'block'; }
  $('recordPanel').style.display = '';
  if (MODE === 'gallery') {
    // playback only: no camera / tag / controller / recording panels, no recording buttons
    for (const fs of document.querySelectorAll('#side fieldset')) if (!['recordPanel', 'galleryPanel'].includes(fs.id)) fs.style.display = 'none';
    $('galleryPanel').style.display = '';
    for (const id of ['rdStart', 'rdEndTempo', 'rdEnd', 'rdExample', 'rdAutoUpload']) { const el = $(id); (el.closest('label') || el).style.display = 'none'; }
    $('recordPanel').querySelector('legend').textContent = 'Playback';
    $('recordPanel').querySelector('.sub').style.display = 'none';
    $('cam').style.display = 'none'; $('hud').style.display = 'none';
    document.title = 'Play Back Gallery';
    document.querySelector('#side h1').textContent = 'Play-back gallery';
    document.querySelector('#side .sub').textContent = 'Recorded exchanges as keyframe animation.';
    $('gRefresh').onclick = renderGallery;
    renderGallery();
  } else {
    document.title = 'Play Record Data';
    document.querySelector('#side h1').textContent = 'Play record data';
    syncUnsent();
  }
  $('rdStart').onclick = () => { newExchange(); switchView('A', performance.now() / 1000); enterReady(performance.now() / 1000); };
  $('rdEndTempo').onclick = () => { if (X.state === 'tempo') { const now = performance.now() / 1000; endTempo(X.t_s + (now - X.recStart), now, false); } };
  $('rdEnd').onclick = () => { if (X.ex && X.state !== 'idle' && X.state !== 'ended' && X.state !== 'playback') finish(performance.now() / 1000, outcomeFrom(X.ex.events)); };
  $('rdPlay').onclick = () => { if (X.state === 'playback') X.playing = !X.playing; else startPlayback(); };
  $('rdExample').onclick = loadExample;
  $('rdSlider').addEventListener('input', () => { if (X.state !== 'playback') startPlayback(); X.playing = false; X.playT = parseFloat($('rdSlider').value); });
  window.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
    if (e.code === 'Space') { e.preventDefault(); $('rdEndTempo').click(); }
    if (e.key === 'e' || e.key === 'E') $('rdEnd').click();
    if (e.key === 'p' || e.key === 'P') $('rdPlay').click();
  });
  (function loop() {                                     // camera / feedback also without a camera running
    const now = performance.now() / 1000;
    if (!S.running) { animateCamera(now); animateFeedback(now); updateFocus(now); if (X.state === 'playback') playbackFrame(now); }
    requestAnimationFrame(loop);
  })();
  API.opp.visible = true; API.post.visible = false;
  $('oppBtn').style.display = 'none';
  status(MODE === 'gallery' ? 'pick a demo or a recorded exchange' : 'Start an exchange (you are A first), or load the Zornhau example');
  renderList();
}

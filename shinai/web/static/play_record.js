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
const MODES = { '/play-record-data': 'record', '/play-record-mobile': 'record', '/play-back-gallery': 'gallery',
                '/play-tutorial': 'tutorial' };       // tutorial: the engine is switched on by play_tutorial.js (its last steps)
const MODE = MODES[location.pathname.replace(/\/$/, '')];
if (API && MODE) setup(API, MODE);

function setup(API, MODE) {
  const { S, THREE: T, scene, camera, orbit, $ } = API;
  const VERSION = 'play-record-data-0.1';
  const HIT_SPEED = 1.0, AIUCHI = 0.15, DEBOUNCE = 0.4, CONTACT_TOL = 0.012, BLADE_R = API.BLADE_R;
  // a live tempo starts after the start pose has been held READY_HOLD s, counted down on screen (prompt 239: on the
  // phone the guard IS the start pose, so 0.4 s started the next tempo ~1.3 s after the last one, before the player
  // was ready)
  const READY_POS = 0.10, READY_DEG = 25, READY_HOLD = 2.0;
  // (prompt 249) the tempo starts at the exact start pose, but the player is only within READY_POS / READY_DEG of it:
  // the shown sword GLIDES from the start pose onto the player's pose at these speeds (an offset that shrinks), not a
  // one-frame snap of up to 10 cm / 25 deg; the player's own motion goes on through it
  const ENTRY_V = 0.6, ENTRY_W = 150;                   // m/s, deg/s
  // SNAP (prompt 251; since prompt 255 the phone's Neutral button in the countdown, or `Snap` / `S`; was automatic): in the
  // countdown the controller is re-anchored so that the pose held now IS the start pose (an offset on the hands + a turn
  // in the blade's own frame, so turning the phone left still turns the blade left); it holds for the whole tempo and
  // is cleared at the next countdown (Neutral / double-tap fade it out). Snap again any time in the countdown.
  const REST_SPEED = 0.3, REST_HOLD = 0.3, MOVED_SPEED = 0.8, MAX_TEMPO = 6.0, DT = 1 / 60;
  // LIVE, a tempo ends only on a hit (the live fencer reached the head: the sides switch) or End tempo; blade contact
  // (parry, beat, bump) and coming to rest do not switch (prompt 233: the loose rule, no strict two-tempo alternation).
  // LIVE_MAX_TEMPO is only a safety stop. Scripted tempos (synthetic data, the demo) still end when their moves are
  // over and the blade rests: that stands for the player pressing End tempo.
  const LIVE_MAX_TEMPO = 30.0;
  const SWEEP_N = 12, RELEASE_S = 0.5, PARRY_SETTLE = 0.25;
  // blade contacts (prompt 217): PARRY when the live blade meets a replayed attack that is really coming (the replay's
  // tip >= ATTACK_SPEED); a BEAT when the live fencer knocks a blade that is not attacking sideways (>= BEAT_SPEED,
  // >= BEAT_LATERAL of the motion sideways): it is knocked BEAT_M aside and the beater has RIGHT OF WAY for ROW_S (they
  // win a double; their hit is still provisional, so the beaten fencer gets a tempo to parry it, which takes the right
  // of way back); anything else is a BUMP: no parry, no freeze, the other blade is pushed BUMP_M aside and comes back
  // over 0.3 s, play goes on
  const BEAT_SPEED = 1.0, BEAT_M = 0.12, BUMP_M = 0.06, ROW_S = 2.0, ATTACK_SPEED = 0.5, BEAT_LATERAL = 0.6;
  // a beaten blade's own action is not deleted: it is held knocked aside, then goes on BEAT_DELAY s late (the beat
  // steals that much time); the beater's tempo lasts at least BEAT_FOLLOW s after the beat, room for the follow-up
  // (prompt 231: the beat deleted the rest of A's track, A's thrust with it, and B's tempo ended 0.5 s after the beat)
  const BEAT_DELAY = 0.4, BEAT_FOLLOW = 1.5, BROKEN_DELAY = 0.15;
  // a provisional hit switches the sides; the one hit must get REACT_S to answer it: their track is cut back to
  // REACT_S before the hit if it went on later (prompt 241: session 20261208065350_d3nmzo, B's thrust reached A's
  // head at 1.82 s, a parry then cut A's track at 1.90 s, so A's tempo started with B's blade already on their head)
  const REACT_S = 0.6;
  // the same blade as in the attacker's tempo: guard within SAME_GUARD_M and tip within SAME_TIP_M of where they were,
  // and not moving into the attack (< PARRY_MOVE m/s). A phone held "still" drifts ~12 cm at the tip (a 7 deg tilt:
  // session 20261208064242_fg14v9, where 5 cm made a held guard a parry)
  const SAME_GUARD_M = 0.06, SAME_TIP_M = 0.15, PARRY_MOVE = 0.5;
  // (prompt 256) a PARRY no longer stops the replayed cut dead (its track was cut at the contact and frozen there): the
  // cut goes on for DIVERT_FOLLOW s of its own motion, SLOWED to the share of its speed that runs along the parrying
  // blade (the part driving into it is taken by the block; at least DIVERT_SLOW_MIN) and DIVERTED: turned about its
  // hands so the contact point moves DIVERT_MIN + DIVERT_K x the parrying blade's speed into it aside (along the contact
  // normal, away from the parrying blade; at most DIVERT_MAX). It may still land if the parry was weak; the attacker
  // takes over from its end in their next tempo
  const DIVERT_FOLLOW = 0.3, DIVERT_SLOW_MIN = 0.3, DIVERT_MIN = 0.05, DIVERT_K = 0.12, DIVERT_MAX = 0.5;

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
            { name: `${f.name}_torso`, kind: 'body', owner: f.name, part: 'torso', a: W(0, 1.02, 0), b: W(0, 1.34, 0), r: 0.17 }];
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
  // (swept between frames, the blade binds); the other blade is a wall (wallTrack), the shown blade a spring (collide).
  // THE SHOWN BLADE (prompts 243-245: play.js swordFollow, shared with the sandbox): the wanted pose speed-limited
  // (SWING_MAX), then collided (collideRaw: the blade a wall, bodies swept), then sprung back after a block; the ghost
  // shows the real pose; `releasing` (after a block) scores nothing, `limited` (speed cap) scores normally.
  function collide(f, want, cols, t) { return API.swordFollow(f, want, t, (p) => collideRaw(f, p, cols, t), (p) => pen(p, cols)); }
  // THE OTHER BLADE IS A WALL (prompt 242): the wanted pose (the phone / tag, with its delay) may pass THROUGH the
  // other blade; the shown one may not. The side of the other blade the wanted blade is on is followed frame to frame:
  // it changes legitimately only AROUND the blade (past its tip or hilt: a disengage); when it changed THROUGH it (the
  // wanted blade was inside it, or its path from the last frame crossed it), f.crossed holds the shown blade on its own
  // side, against the blade, until the wanted one comes back (before, it was let go after RELEASE_S and clipped
  // through).
  function wallTrack(f, want, cols) {
    const bc = cols.find((c) => c.kind === 'blade');
    if (!bc) return;
    const wb = bladeOf(want), d = segSegDist(wb.guard, wb.tip, bc.a, bc.b), sep = d.at.clone().sub(d.on);
    const inside = d.d - 2 * BLADE_R < 0;
    if (!inside) {
      if (f.wallSep && sep.dot(f.wallSep) < 0) {
        let through = !!f.wallInside;
        if (!through && f.wallLast) for (let k = 1; k < SWEEP_N && !through; k++) through = !!contact(lerpPose(f.wallLast, want, k / SWEEP_N), [bc]);
        if (through) f.crossed = !f.crossed;
      }
      f.wallSep = sep; f.wallInside = false;
    } else f.wallInside = true;
    f.wallLast = { hand: want.hand.clone(), q: want.q.clone() };
  }
  function pushOut(p0, cols) {                         // the smallest move of the hands that clears the colliders
    const p = { hand: p0.hand.clone(), q: p0.q.clone() };
    for (let k = 0; k < 8; k++) {
      const ct = contact(p, cols); if (!ct) return p;
      const n = ct.at.clone().sub(ct.on);
      if (n.lengthSq() < 1e-10) {                       // axes crossing exactly: perpendicular to both
        const bl = bladeOf(p); n.copy(bl.tip.clone().sub(bl.guard).cross(ct.c.b.clone().sub(ct.c.a)));
        if (n.lengthSq() < 1e-10) n.set(0, 1, 0);
      }
      p.hand.addScaledVector(n.normalize(), -ct.gap + 0.003);
    }
    const back = up.clone().applyQuaternion(p.q).multiplyScalar(-1);   // last resort: straight back
    for (let k = 0; k < 60 && pen(p, cols); k++) p.hand.addScaledVector(back, 0.02);
    return p;
  }
  function collideRaw(f, want, cols, t) {
    const keep = (p) => { f.free = { hand: p.hand.clone(), q: p.q.clone() }; };
    wallTrack(f, want, cols);
    // (prompt 249) the other blade moved INTO the held pose (it is replayed / knocked): it pushes this one aside by
    // the overlap, along the contact normal. Before, the whole sword was pulled back along its own axis in 2 cm steps
    // until clear: 40-48 cm in one frame, then forward again the next (session 20261208152437_xw4krp: 4.92, 11.26 s);
    // and once the wanted pose was clear the held pose was not pushed at all, so the other blade passed through it
    if (f.free && pen(f.free, cols)) f.free = pushOut(f.free, cols);
    if (!pen(want, cols)) {
      if (f.clearSince === null) f.clearSince = t;
      let m = null;
      // the motion since the last free pose is swept every frame (a fast swing crosses a head / body or a blade between
      // two frames); a hold against a BODY lets go RELEASE_S after the wanted pose is clear (the cut went on past it),
      // a hold against the BLADE only when the wanted blade comes back to its side (the wall: f.crossed). Without the
      // sweep a fast cut passed through the head unseen (prompt 245: session 20261208070933_pxp94f, tip 12 cm from
      // the head centre, no hit)
      if (f.free && (t - f.clearSince < RELEASE_S || f.crossed)) {
        for (let k = 1; k <= SWEEP_N && m === null; k++) if (pen(lerpPose(f.free, want, k / SWEEP_N), cols)) m = k / SWEEP_N;
      }
      if (m === null) { f.crossed = false; keep(want); return { ...want, stuck: false }; }
      let lo = m - 1 / SWEEP_N, hi = m;
      for (let k = 0; k < 10; k++) { const mid = (lo + hi) / 2; if (pen(lerpPose(f.free, want, mid), cols)) hi = mid; else lo = mid; }
      const shown = lerpPose(f.free, want, lo);
      const ct = contact(lerpPose(f.free, want, hi), cols);
      if (!(ct && ct.c.kind === 'blade')) keep(shown);
      return { ...shown, stuck: true };
    }
    f.clearSince = null;
    if (!f.free) { const p = pushOut(want, cols); keep(p); return { ...p, stuck: true }; }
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
  function sampleWant(f, t) {                           // the recorded WANTED pose (th / tq) at t: the thrust rule of a replay
    const tr = f.track;
    if (!tr.length) return guardWorld(f);
    const W = (k) => ({ hand: (k.th || k.hand).clone(), q: (k.tq || k.q).clone() });
    if (t <= tr[0].t) return W(tr[0]);
    if (t >= tr[tr.length - 1].t) return W(tr[tr.length - 1]);
    let lo = 0, hi = tr.length - 1;
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (tr[m].t <= t) lo = m; else hi = m; }
    const a = W(tr[lo]), b = W(tr[hi]), u = (t - tr[lo].t) / Math.max(1e-6, tr[hi].t - tr[lo].t);
    return { hand: a.hand.lerp(b.hand, u), q: a.q.slerp(b.q, u) };
  }

  // ------------------------------------------------------------------------------------------ drawing
  function place(f, pose) {                             // world pose -> the fencer's sword + hands meshes
    const L = toLocal(f, pose.hand, pose.q);
    f.sword.position.copy(L.hand); f.sword.quaternion.copy(L.q);
    const along = up.clone().applyQuaternion(L.q);
    f.hands[0].position.copy(L.hand).addScaledVector(along, API.HANDLE - 0.05 - 0.06);
    f.hands[1].position.copy(L.hand);
    const arm = f.name === 'A' ? !!S.selfRobot : S.oppMode === 'robot';   // (prompt 401) the arm holds it: no hands
    f.hands.forEach((h) => (h.visible = !arm));
  }
  const startGhost = API.sword.clone(true);
  startGhost.traverse((o) => { if (o.isMesh) o.material = new T.MeshBasicMaterial({ color: 0x5fe0ff, transparent: true, opacity: 0.4, depthWrite: false }); });
  startGhost.visible = false; scene.add(startGhost);
  function showStartGhost(pose) {
    if (!pose) { startGhost.visible = false; return; }
    startGhost.visible = true; startGhost.position.copy(pose.hand); startGhost.quaternion.copy(pose.q);
  }
  // the real (wanted) pose while the shown blade is held by a blade or springs after it (prompt 243)
  const realGhost = API.sword.clone(true);
  realGhost.traverse((o) => { if (o.isMesh) o.material = new T.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.3, depthWrite: false }); });
  realGhost.visible = false; scene.add(realGhost);
  function showRealGhost(f, want) {
    const on = !!(want && f.shown && (f.shown.stuck || f.shown.releasing || f.shown.limited) && bladeOf(want).tip.distanceTo(bladeOf(f.shown).tip) > 0.02);
    realGhost.visible = on;
    if (on) { realGhost.position.copy(want.hand); realGhost.quaternion.copy(want.q); }
  }
  // ONION SKIN (prompt 250): the replayed fencer's coming path - its recorded track ahead of now - as ghost swords
  // where the tip has moved ONION_GAP since the last one (a held guard makes no pile of ghosts), each fainter than the one
  // before, and a tip trail fading the same way. In 'ready' it covers the whole action you are about to answer (from
  // the tempo start, up to ONION_READY s); in a tempo the next ONION_TEMPO s ahead of the replay. It is the RECORDED
  // path: a block of yours changes what really happens (the replay stops at your blade).
  const ONION_N = 7, ONION_GAP = 0.07, ONION_READY = 6, ONION_TEMPO = 1.2, TRAIL_N = 48;
  const FCOL = { A: 0x5aa0ff, B: 0xff6a5a };
  const onion = [...Array(ONION_N)].map((_, i) => {
    const g = API.sword.clone(true), op = 0.42 * Math.pow(1 - i / ONION_N, 1.5);
    g.traverse((o) => { if (o.isMesh) o.material = new T.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: op, depthWrite: false }); });
    g.visible = false; g.renderOrder = 2; scene.add(g); return g;
  });
  const trail = [...Array(TRAIL_N)].map((_, i) => {
    const l = new T.Line(new T.BufferGeometry().setFromPoints([new T.Vector3(), new T.Vector3()]),
      new T.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.9 * Math.pow(1 - i / TRAIL_N, 1.3), depthWrite: false }));
    l.visible = false; l.frustumCulled = false; scene.add(l); return l;
  });
  function hideOnion() { for (const g of onion) g.visible = false; for (const l of trail) l.visible = false; }
  function showOnion(n, t0, span) {                     // fencer n's recorded path over [t0, t0 + span]
    hideOnion();
    const f = F[n], end = Math.min(trackEnd(f), t0 + span), col = FCOL[n];
    if (!$('rdOnion') || !$('rdOnion').checked || !f.track.length || end <= t0 + 0.02) return;
    // walk the path at 60 Hz: the moving part only (from the first tip motion), ghosts every ONION_GAP of tip travel
    const pts = [];
    for (let t = t0; t <= end + 1e-6; t += 1 / 60) { const p = sample(f, t); pts.push({ p, tip: bladeOf(p).tip }); }
    let s0 = 0;
    while (s0 < pts.length - 1 && pts[s0 + 1].tip.distanceTo(pts[0].tip) < 0.01) s0++;
    const mv = pts.slice(s0);
    let k = 0, last = mv[0].tip;
    for (let i = 1; i < mv.length && k < ONION_N; i++) {
      if (mv[i].tip.distanceTo(last) < ONION_GAP && i < mv.length - 1) continue;
      if (mv[i].tip.distanceTo(last) < 0.02) break;
      const g = onion[k++]; g.visible = true; g.position.copy(mv[i].p.hand); g.quaternion.copy(mv[i].p.q);
      g.traverse((o) => { if (o.isMesh) o.material.color.setHex(col); });
      last = mv[i].tip;
    }
    const stride = Math.max(1, Math.ceil(mv.length / TRAIL_N));
    for (let j = 0; j < TRAIL_N; j++) {
      const a = mv[j * stride], b = mv[Math.min(mv.length - 1, (j + 1) * stride)];
      if (!a || !b || a === b) break;
      const l = trail[j]; l.visible = true; l.geometry.setFromPoints([a.tip, b.tip]); l.material.color.setHex(col);
    }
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
  function pushTip(f, pose, t) { f.tipHist.push({ t, p: bladeOf(pose).tip, q: pose.q.clone() }); if (f.tipHist.length > 24) f.tipHist.shift(); }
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
  const THRUST_TIP = 0.12, THRUST_PUSH = 0.04, scored = {};
  // the same naming / rating as the sandbox (play.js hitKind / hitRating): peak tip speed of the last 0.3 s on separate
  // scales for thrusts and cuts, the cut named by the tip's direction in the frontal plane over the last 0.15 s
  const RATE = { thrust: [0.6, 1.4], cut: [2.0, 4.5] };
  function hitQuality(f, isThrust, pose) {
    const h = f.tipHist || [], n = h.length;
    let peak = 0;
    for (let i = n - 1; i > 0 && h[n - 1].t - h[i].t < 0.3; i--) peak = Math.max(peak, h[i].p.distanceTo(h[i - 1].p) / Math.max(1e-3, h[i].t - h[i - 1].t));
    peak = Math.min(peak, API.SWING_MAX);                 // a swing is capped at SWING_MAX; above it = a knock / jump step
    let j = n - 1; while (j > 0 && h[n - 1].t - h[j - 1].t < 0.15) j--;
    const d = n > 1 ? h[n - 1].p.clone().sub(h[Math.min(j, n - 2)].p) : null;
    // a fast thrust lands by the speed rule too: the blade barely turning (< 20 deg in 0.15 s) while the tip goes
    // roughly along it (|cos| > 0.6) makes it a thrust; a cut swings the blade (as the cut labeller: turn + alignment)
    if (!isThrust && d && d.length() > 1e-4 && pose && h[Math.min(j, n - 2)].q) {
      const bl = bladeOf(pose), ax = bl.tip.clone().sub(bl.guard).normalize();
      const turn = 2 * Math.acos(Math.min(1, Math.abs(h[n - 1].q.dot(h[Math.min(j, n - 2)].q)))) * 180 / Math.PI;
      if (turn < 20 && Math.abs(d.clone().normalize().dot(ax)) > 0.6) isThrust = true;
    }
    let name = 'thrust';
    if (!isThrust) {
      if (!d || d.length() < 1e-4) name = 'cut';
      else {
        const th = Math.atan2(-d.y, Math.abs(d.x)) * 180 / Math.PI;
        name = th > 60 ? 'vertical cut' : th > 20 ? 'diagonal cut' : th > -20 ? 'horizontal cut' : 'rising cut';
      }
    }
    const [lo, hi] = RATE[isThrust ? 'thrust' : 'cut'];
    return { name, rating: peak >= hi ? 'strong' : peak >= lo ? 'sufficient' : 'weak', peak_mps: r2(peak) };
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
      if (p.releasing) continue;                          // a held blade gliding back to its wanted pose scores nothing
      // (prompt 286) nor does the start-pose glide (entryGlide: up to ENTRY_W 150 deg/s = ~2.7 m/s at the tip with the
      // player's hands still): exchange 4gys8c, tempo 2 'hold', B "hit" A's head at 0.05 s, 2.18 m/s, the tracked hand still
      if (F[n].entry) continue;
      // only the HEAD scores (prompt 231); the torso ('body') still stops the blade in collide()
      const ct = contact(p, bodyColliders(F[other(n)]).filter((c) => c.kind === 'target'), CONTACT_TOL);
      const key = `hit_${n}`;
      if (!ct) continue;
      now[key] = true;
      const fresh = !touching[key];
      if (fresh) scored[key] = false;
      if (scored[key] || t - (lastEv[key] || -1e9) < DEBOUNCE) continue;
      // a strike: fast at the first touch; a THRUST: tip-first and the wanted tip pushes on through (as play.js)
      // a tip "faster" than 1.5 x the speed limit is a jump (a replayed blade let go of a bind), not a swing: no strike
      const strike = fresh && sp >= HIT_SPEED && sp <= 1.5 * API.SWING_MAX;
      let push = null;
      if (!strike && F[n].want) {
        const bl = bladeOf(p), dir = bl.tip.clone().sub(bl.guard).normalize();
        if (ct.at.distanceTo(bl.tip) <= THRUST_TIP) {
          const pu = bladeOf(F[n].want).tip.sub(bl.tip).dot(dir);
          if (pu >= THRUST_PUSH) push = pu;
        }
      }
      if (!strike && push === null) continue;
      scored[key] = true; lastEv[key] = t;
      const q = hitQuality(F[n], push !== null, p);         // name (thrust / vertical / diagonal / horizontal / rising cut) + rating
      out.push({ type: 'hit', t, by: n, on: other(n), part: ct.c.part, kind: push !== null ? 'thrust' : 'strike', ...q, speed_mps: r2(Math.min(sp, API.SWING_MAX)),
                 ...(push !== null ? { push_m: r3(push) } : {}), at: ct.at.toArray().map(r3), active: X });
    }
    touching = now;
    out.forEach(emit);
    return out;
  }
  const r2 = (x) => Math.round(x * 100) / 100, r3 = (x) => Math.round(x * 1000) / 1000, r5 = (x) => Math.round(x * 1e5) / 1e5;

  // The cut of a tempo, from the tip path in the fencer's OWN frame (x right, y up, -z toward the opponent).
  // The STROKE is the stretch around the fastest moment between the speed minima before and after it (windup apex ->
  // end). thrust: the blade turns < THRUST_TURN deg and the tip moves mostly forward; else the cut's direction in the
  // frontal plane (a thrust also when the tip moves along the blade, |v . blade| > ALIGN), theta = atan2(down, side): within VERT deg of straight down = scheitelhau, within HORIZ deg of
  // horizontal = zwerchhau (tip high) / mittelhau, rising = unterhau_{right,left}, else a diagonal oberhau_{right,left};
  // a descending diagonal from the right that starts high right = zornhau (Liechtenauer's wrath cut).
  // CUT_PARAMS were tuned on synthetic exchanges with known intent (analysis/cut_classifier.py, mirrored in Python).
  const CUT_PARAMS = { THRUST_TURN: 25, THRUST_FWD: 0.6, VERT: 25, HORIZ: 25, ZORN_X: 0.0, ZORN_Y: 1.5, MIN_SPEED: 1.0, MIN_LEN: 0.15,
                       ALIGN: 0.9 };
  function classifyCut(f, t0, t1, P = CUT_PARAMS) {
    // The WANTED pose (what the fencer did; the shown one is cut short when a parry holds it), in the own frame.
    const pts = f.track.filter((k) => k.t >= t0 && k.t <= t1).map((k) => {
      const L = toLocal(f, k.th || k.hand, k.tq || k.q);
      return { t: k.t, tip: API.TIP_LOCAL.clone().applyQuaternion(L.q).add(L.hand), dir: up.clone().applyQuaternion(L.q) };
    });
    if (pts.length < 5) return { cut: 'none', peak_mps: 0 };
    const raw = pts.map((p, i) => (i ? p.tip.distanceTo(pts[i - 1].tip) / Math.max(1e-3, p.t - pts[i - 1].t) : 0));
    // The STRIKE = the phase in which the tip moves toward the opponent, around its fastest forward motion (the windup
    // goes back or up and is left out; a windup flowing into the strike is cut where the forward motion starts).
    const vf0 = pts.map((p, i) => (i ? (pts[i - 1].tip.z - p.tip.z) / Math.max(1e-3, p.t - pts[i - 1].t) : 0));
    const vf = vf0.map((_, i) => { let s = 0, n = 0; for (let j = Math.max(0, i - 2); j <= Math.min(vf0.length - 1, i + 2); j++) { s += vf0[j]; n++; } return s / n; });
    // the LAST forward peak at >= half the fastest: lowering the point before a thrust also moves the tip forward
    let top = 0; for (let i = 1; i < vf.length; i++) if (vf[i] > vf[top]) top = i;
    if (vf[top] <= 0) return { cut: 'none', peak_mps: 0 };
    let ip = top;
    for (let i = vf.length - 2; i > top; i--) if (vf[i] >= 0.5 * vf[top] && vf[i] >= vf[i - 1] && vf[i] > vf[i + 1]) { ip = i; break; }
    let i0 = ip; while (i0 > 0 && vf[i0 - 1] > 0.05 * vf[ip]) i0--;
    let i1 = ip; while (i1 < vf.length - 1 && vf[i1 + 1] > 0.05 * vf[ip]) i1++;
    const a = pts[Math.max(0, i0 - 1)], b = pts[i1];
    const best = Math.max(...raw.slice(Math.max(1, i0), i1 + 1), 0);
    // thrust vs cut at the fastest forward moment: in a thrust the tip moves ALONG the blade, in a cut across it
    const vtip = pts[ip].tip.clone().sub(pts[Math.max(0, ip - 1)].tip);
    const align = vtip.length() > 1e-6 ? Math.abs(vtip.clone().normalize().dot(pts[ip].dir)) : 0;
    const d = b.tip.clone().sub(a.tip), n = d.length();
    const turn = a.dir.angleTo(b.dir) * 180 / Math.PI;          // a cut swings the blade, a thrust keeps it pointing
    const fwd = -d.z, down = -d.y, side = d.x, lat = Math.hypot(side, down);
    const theta = Math.atan2(down, Math.abs(side)) * 180 / Math.PI;   // 90 = straight down, 0 = horizontal, < 0 = rising
    let cut = 'none';
    if (n >= P.MIN_LEN && best >= P.MIN_SPEED) {
      if (align > P.ALIGN || (turn < P.THRUST_TURN && fwd > P.THRUST_FWD * n) || lat < 0.1) cut = 'thrust';
      else if (theta > 90 - P.VERT) cut = 'scheitelhau';
      else if (Math.abs(theta) < P.HORIZ) cut = b.tip.y > 1.45 || a.tip.y > 1.45 ? 'zwerchhau' : 'mittelhau';
      else if (theta < 0) cut = side < 0 ? 'unterhau_right' : 'unterhau_left';
      else cut = side < 0 ? (a.tip.x > P.ZORN_X && a.tip.y > P.ZORN_Y ? 'zornhau' : 'oberhau_right') : 'oberhau_left';
    }
    return { cut, peak_mps: r2(best), turn_deg: Math.round(turn), theta_deg: Math.round(theta), align: r2(align),
             from: a.tip.toArray().map(r3), to: b.tip.toArray().map(r3) };
  }
  function labelTempo(tp) {
    const X = tp.active;
    const parries = tp.events.filter((e) => e.type === 'blade_contact' && e.parry && e.defender === X);
    const beats = tp.events.filter((e) => e.type === 'blade_contact' && e.kind === 'beat' && e.attacker === X);
    // after a parry, the riposte is looked for once the parrying stroke has finished (contact + PARRY_SETTLE)
    const c = classifyCut(F[X], parries.length ? parries[0].t + PARRY_SETTLE : tp.t_start, tp.t_end);
    tp.cut = c;
    tp.action = parries.length ? (c.cut !== 'none' ? 'parry+riposte' : 'parry') : beats.length ? (c.cut !== 'none' ? 'beat+attack' : 'beat')
      : (c.cut !== 'none' ? 'attack' : 'hold');
    tp.reached_target = tp.events.some((e) => e.type === 'hit' && e.by === X);
    tp.was_hit = tp.events.some((e) => e.type === 'hit' && e.final && e.on === X);
    tp.label = `${tp.action}${c.cut !== 'none' ? ':' + c.cut : ''}`;
    return tp;
  }

  // ------------------------------------------------------------------------------------------ the exchange engine
  // states: idle -> ready -> tempo -> (pause -> ready -> tempo)* -> ended ; playback any time after a tempo.
  // Recording live, a hit on the live fencer goes to 'hit_choice' first: re-record that tempo (back to its start) or
  // accept the hit and end the exchange.
  const X = { state: 'idle', active: 'A', k: 0, t_s: 0, readySince: null, readyLoop0: 0, recStart: 0,
              moved: false, restSince: null, pendingEnd: null, ex: null, playT: 0, playing: false };
  window.__playRecord = { X, F, sample, classifyCut, CUT_PARAMS, get runScripted() { return runScripted; },
    load: (j) => loadIntoEngine(j),                     // an exchange JSON into playback (analysis/exchange_web_render.py)
    get engine() { return { startTempo, stepTempo, redoTempo, acceptHit, ZORN_A, ZORN_B, collideRaw, collidersOf, guardWorld, F }; } };   // tests + synthetic data
  function newExchange() {
    X.resume = null; if (typeof showResume === 'function') showResume();
    F.A.track = []; F.B.track = []; F.A.free = F.B.free = null; F.A.clearSince = F.B.clearSince = null;
    F.A.knock = F.B.knock = null; F.A.lastWant = F.B.lastWant = null;
    F.A.tipHist = []; F.B.tipHist = []; touching = {}; lastEv = {}; F.A.want = F.B.want = null;
    F.A.lastOut = F.B.lastOut = null; F.A.springOn = F.B.springOn = false; F.A.limLast = F.B.limLast = null;
    for (const x of [F.A, F.B]) Object.assign(x, { crossed: false, wallSep: null, wallInside: false, wallLast: null });
    for (const k in scored) delete scored[k];
    X.ex = { id: new Date().toISOString().replace(/[-:T.]/g, '').slice(0, 14) + '_' + Math.random().toString(36).slice(2, 8),
             created: new Date().toISOString(), tempos: [], events: [], outcome: null, redos: 0 };
    X.active = 'A'; X.k = 0; X.t_s = 0; X.snap = null; X.pendingTempo = null; showChoice(null);
  }
  function startPose(n) { return F[n].track.length ? sample(F[n], trackEnd(F[n])) : guardWorld(F[n]); }
  function applySnap(p) {                               // the re-anchored pose: hands offset, the turn in the blade's frame
    return { hand: p.hand.clone().add(X.snapOff.dh), q: p.q.clone().multiply(X.snapOff.dq) };
  }
  // (prompt 255) Neutral must bring the sword back to the guard: the snap offset (kept through the tempo) fades out at
  // the Neutral glide speed (NEUT_V / NEUT_W). Before, Neutral reset the phone but the snapped turn stayed on top, so the
  // sword did not come back to the guard. Double-tap (hands to the guard) fades only the hand offset
  addEventListener('shinai-neutral', (e) => {
    if (!X.snapOff) return;
    X.snapOff.fadeH = true; if (e.detail && e.detail.turn) X.snapOff.fadeQ = true;
    X.snapOff.ft = null; X.readySince = null;
  });
  function fadeSnap(now) {
    const o = X.snapOff; if (!o || !(o.fadeH || o.fadeQ)) return;
    const dt = o.ft === null || o.ft === undefined ? 0 : Math.max(0, Math.min(0.1, now - o.ft)); o.ft = now;
    if (o.fadeH) { const L = o.dh.length(); if (L > 0) o.dh.multiplyScalar(Math.max(0, L - API.NEUT_V * dt) / L); }
    if (o.fadeQ) { const a = 2 * Math.acos(Math.min(1, Math.abs(o.dq.w))) * 180 / Math.PI;
      if (a > 0.01) o.dq = new T.Quaternion().slerp(o.dq, Math.max(0, a - API.NEUT_W * dt) / a); }
    const a = 2 * Math.acos(Math.min(1, Math.abs(o.dq.w))) * 180 / Math.PI;
    if (o.dh.length() < 1e-4 && a < 0.05) X.snapOff = null;
  }
  function enterReady(now) {
    showChoice(null);
    X.state = 'ready'; X.readySince = null; X.readyLoop0 = now; X.snapOff = null; X.snapReq = false; X.snapShift = null;
    X.t_s = trackEnd(F[X.active]);
    API.opp.visible = true; API.post.visible = false;
    showStartGhost(startPose(X.active));
    status(`${X.active === 'A' ? 'A (blue)' : 'B (red)'}: match the cyan start pose`);
  }
  function startTempo(now) {
    X.state = 'tempo'; X.recStart = now; X.moved = false; X.restSince = null; X.pendingEnd = null; X.beatT = null;
    F.A.knock = F.B.knock = null; F.A.lastWant = F.B.lastWant = null;
    F.A.lastOut = F.B.lastOut = null; F.A.springOn = F.B.springOn = false; F.A.limLast = F.B.limLast = null;
    for (const x of [F.A, F.B]) Object.assign(x, { crossed: false, wallSep: null, wallInside: false, wallLast: null });
    F.A.tipHist = []; F.B.tipHist = [];                   // tempos jump in time: no speed across the jump (prompt 241)
    X.tempo = { k: X.k + 1, active: X.active, t_start: r5(X.t_s), events: [] };
    if (X.snapOff) X.tempo.snapped = { cm: r2(X.snapOff.dh.length() * 100), deg: r2(2 * Math.acos(Math.min(1, Math.abs(X.snapOff.dq.w))) * 180 / Math.PI),
                                       ...(X.snapShift ? { finger_shift_m: X.snapShift } : {}) };   // cm = what stayed a fixed offset
    showStartGhost(null);
    F[X.active].free = null; F[X.active].clearSince = null; F[X.active].wantHist = [];
    F[X.active].entry = 'pending'; F[other(X.active)].entry = null;
    initTouching(X.active === 'A' ? F.A.shown : F.B.shown, X.active === 'A' ? F.B.shown : F.A.shown);
    X.snap = snapshot();
    status(`tempo ${X.k + 1}: ${X.active} acts${X.k ? ' (the other replays)' : ''} - a hit on the head switches sides; ` +
           (API.MOBILE ? 'End tempo switches without one' : 'Space switches without one, E ends the exchange'));
  }
  function entryGlide(f, want, tau) {
    if (f.entry === 'pending') {                        // the first frame: the offset start pose - player's pose
      const sp = startPose(X.active);                  // = the active track's end (live: within READY_POS of it)
      f.entry = { dh: sp.hand.clone().sub(want.hand), dq: sp.q.clone().multiply(want.q.clone().invert()), t: tau };
    }
    const e = f.entry; if (!e) return want;
    const dt = Math.max(0, tau - e.t); e.t = tau;
    const L = e.dh.length(); if (L > 0) e.dh.multiplyScalar(Math.max(0, L - ENTRY_V * dt) / L);
    const a = 2 * Math.acos(Math.min(1, Math.abs(e.dq.w))) * 180 / Math.PI;
    if (a > 0.01) e.dq = new T.Quaternion().slerp(e.dq, Math.max(0, a - ENTRY_W * dt) / a);
    if (e.dh.length() < 1e-4 && a < 0.05) { f.entry = null; return want; }
    return { hand: want.hand.clone().add(e.dh), q: e.dq.clone().multiply(want.q) };
  }
  // (prompt 256) the parried replay goes on slowed and diverted for DIVERT_FOLLOW s of its motion, then ends there
  function divertParry(fp, tau, nn, vL, vO, rO) {
    const n = nn ? nn.clone() : new T.Vector3(1, 0, 0);
    vL = vL || new T.Vector3(); vO = vO || new T.Vector3();
    const aN = Math.max(0, -vO.dot(n)), vt = vO.clone().addScaledVector(n, vO.dot(n) > 0 ? 0 : aN);   // along the parrying blade
    const slow = vO.length() > 1e-3 ? Math.min(1, Math.max(DIVERT_SLOW_MIN, vt.length() / vO.length())) : 1;
    const push = Math.max(0, vL.dot(n));                  // the parrying blade moving into the attack
    const D = Math.min(DIVERT_MAX, DIVERT_MIN + DIVERT_K * push), lever = Math.max(0.2, rO || 0.5);
    const after = fp.track.filter((k) => k.t > tau), win = after.filter((k) => k.t <= tau + DIVERT_FOLLOW);
    const k0 = { t: r5(tau), hand: fp.shown.hand.clone(), q: fp.shown.q.clone(), th: fp.shown.hand.clone(), tq: fp.shown.q.clone() };
    const src = win.length ? win : [{ ...k0, t: tau + 0.15 }];   // nothing left to replay: it is still pushed aside
    const turn = (hand, q, r) => {                        // about the hands: the contact point moves D x r along n
      const along = up.clone().applyQuaternion(q), ax = along.clone().cross(n);
      if (ax.lengthSq() < 1e-8) return { hand: hand.clone().addScaledVector(n, D * r), q: q.clone() };
      return { hand: hand.clone(), q: new T.Quaternion().setFromAxisAngle(ax.normalize(), D * r / lever).multiply(q) };
    };
    const ramp = (u) => { const x = Math.min(1, u / (DIVERT_FOLLOW * 0.6)); return x * x * (3 - 2 * x); };
    const keys = src.map((k) => {
      const u = k.t - tau, r = ramp(u), p = turn(k.hand, k.q, r), w = turn(k.th || k.hand, k.tq || k.q, r);
      return { ...k, t: r5(tau + u / slow), hand: p.hand, q: p.q, th: w.hand, tq: w.q, stuck: false, diverted: true };
    });
    fp.track = fp.track.filter((k) => k.t < tau).concat([k0], keys);
    return { removed: after.length - win.length,
             info: { cm: r2(D * 100), slow: r2(slow), follow_s: r2((keys[keys.length - 1].t - tau)), push_mps: r2(push), attack_mps: r2(vO.length()) } };
  }
  // one step of a tempo at exchange time tau: the passive fencer replays, the active one follows `want` (world pose)
  function stepTempo(want, tau, now) {
    const A = X.active, Pn = other(A), fa = F[A], fp = F[Pn];
    const replay = sample(fp, tau);
    fa.want = want; fp.want = sampleWant(fp, tau);       // the wanted (tracked / recorded) poses: the thrust rule
    const prevWant = fa.lastWant; fa.lastWant = { hand: want.hand.clone(), q: want.q.clone(), t: tau };
    const wantShown = entryGlide(fa, want, tau);        // the start pose gliding onto the player's (prompt 249)
    fp.shown = collideRaw(fp, replay, collidersOf(fa, fa.shown || startPose(A)).filter((c) => c.kind === 'blade' || c.owner === A), tau);
    const kP = API.knockAt(fp.knock, tau);              // momentum (prompt 238): a knock from a blade contact
    if (kP) fp.shown = { ...fp.shown, hand: fp.shown.hand.clone().add(kP) };
    fa.shown = collide(fa, wantShown, collidersOf(fp, fp.shown), tau);
    const kA = API.knockAt(fa.knock, tau);
    if (kA) fa.shown = { ...fa.shown, hand: fa.shown.hand.clone().add(kA) };
    pushTip(fa, fa.shown, tau); pushTip(fp, fp.shown, tau);
    // what the fencer is doing (the wanted pose): a blade held in a bind is still, but pressing / disengaging is not rest
    fa.wantHist = (fa.wantHist || []).concat([{ t: tau, p: bladeOf(want).tip }]).slice(-8);
    fa.track.push({ t: r5(tau), hand: fa.shown.hand.clone(), q: fa.shown.q.clone(), th: want.hand.clone(), tq: want.q.clone(),
                    stuck: !!fa.shown.stuck, live: true });
    let imp = null, blk = null, nn = null, cvL = null, cvO = null, crO = 0.5;   // impulse, block, normal (live -> other), contact velocities, attack lever
    const evs = detect(A, tau, (e) => {
      if (e.type === 'blade_contact') {
        // MOMENTUM (prompt 238, SWORD_KG each): the contact points' velocities - the live blade's from its wanted pose
        // (it is being stopped, the shown one reads ~0), the replayed one's from its track - along the contact normal
        {
          const blL = bladeOf(fa.shown), blO = bladeOf(fp.shown);
          const dd = segSegDist(blL.guard, blL.tip, blO.guard, blO.tip);
          nn = dd.on.clone().sub(dd.at); if (nn.lengthSq() < 1e-10) nn.set(1, 0, 0); nn.normalize();
          const frac = (bl, p) => Math.min(1, Math.max(0, p.distanceTo(bl.guard) / Math.max(1e-3, bl.tip.distanceTo(bl.guard))));
          const sL = frac(blL, dd.at), sO = frac(blO, dd.on);
          const vL = prevWant && tau > prevWant.t ? API.bladePoint(want.hand, want.q, sL).sub(API.bladePoint(prevWant.hand, prevWant.q, sL)).divideScalar(tau - prevWant.t) : new T.Vector3();
          const r0 = sample(fp, tau - 0.033), r1 = sample(fp, tau);
          const vO = fp.track.length && trackEnd(fp) > tau ? API.bladePoint(r1.hand, r1.q, sO).sub(API.bladePoint(r0.hand, r0.q, sO)).divideScalar(0.033) : new T.Vector3();
          const rL = fa.shown.hand.distanceTo(dd.at), rO = fp.shown.hand.distanceTo(dd.on);
          imp = API.bladeImpulse(vL, rL, vO, rO, nn);
          cvL = vL; cvO = vO; crO = rO;
          // a block of the replayed attack: does the live blade hold against its momentum?
          blk = API.blockHolds(-vO.dot(nn), rO, vL.dot(nn), rL);
          if (imp) {
            fa.knock = API.knockOf(imp.dv1, tau);           // the live blade bounces off
            e.knock = { impulse_Ns: r2(imp.J), closing_mps: r2(imp.vrel), live_cm: r2(imp.dv1.length() * API.KNOCK_T * 100),
                        other_cm: r2(imp.dv2.length() * API.KNOCK_T * 100), m_eff_kg: [r2(imp.m1), r2(imp.m2)] };
          }
        }
        // the live blade's speed and direction come from its WANTED tip (the swing the player made): the shown blade
        // is being stopped by the other one (a wall since prompt 242), so it reads slow at the contact
        const wh = fa.wantHist || [], nw = wh.length;
        const wantSpeed = nw > 2 ? wh[nw - 1].p.distanceTo(wh[nw - 3].p) / Math.max(1e-3, wh[nw - 1].t - wh[nw - 3].t) : 0;
        // (prompt 249) the WANTED speed only: the shown blade also moves when the other blade pushes it aside (pushOut),
        // which is not this fencer moving into the attack
        const sLive = nw > 2 ? wantSpeed : tipSpeed(fa), replaying = fp.track.length && trackEnd(fp) > tau + 0.02;
        // the replayed blade is actually coming (not a hold): the REPLAY's own tip speed around now (its shown blade is
        // already being stopped by the contact, so the shown speed reads ~0 even in a real attack)
        const rTip = (tt) => bladeOf(sample(fp, tt)).tip;
        const replaySpeed = replaying ? Math.max(rTip(tau).distanceTo(rTip(tau - 0.05)), rTip(tau + 0.05).distanceTo(rTip(tau))) / 0.05 : 0;
        const attacking = replaying && replaySpeed >= ATTACK_SPEED;
        // a blade left exactly where the attack already went past it (when the attacker recorded their tempo, this
        // fencer's blade was here too and the attack slid past it to the target) cannot parry it now: the replay goes
        // on and lands (prompt 235: session 20261208063840_wt57nz, B's still guard "parried" A's head cut 0.08 s before
        // the head; the same contact had let the cut through in A's tempo)
        let passed = false;
        if (attacking && X.snap && X.snap[A]) {
          const ref = bladeOf(sample({ track: X.snap[A].track, group: fa.group, name: A }, tau)), cur = bladeOf(fa.shown);
          const dTip = ref.tip.distanceTo(cur.tip), dGuard = ref.guard.distanceTo(cur.guard);
          passed = dTip < SAME_TIP_M && dGuard < SAME_GUARD_M && sLive < PARRY_MOVE;
          e.same_blade_cm = [r2(dGuard * 100), r2(dTip * 100)];   // guard, tip: how far from that place (for tuning)
        }
        // a BEAT is a SIDEWAYS knock: the live tip's last motion mostly lateral in the fencer's own frame (a wind-up going
        // up / back through the crossed guard blades is not one: in the synthetic set those made 26 / 40 "beats")
        const h = nw > 2 ? wh : fa.tipHist, nh = h.length;
        let lateral = 0;
        if (nh > 2) {
          const loc = (p) => fa.group.worldToLocal(p.clone()), dv = loc(h[nh - 1].p).sub(loc(h[nh - 3].p));
          lateral = dv.length() > 1e-6 ? Math.abs(dv.x) / dv.length() : 0;
        }
        // PARRY: any contact with a replayed attack that is really coming (a still, blocking blade stops it too);
        // BEAT: a fast sideways knock on a blade that is not attacking; BUMP: every other touch (a slow touch on a
        // resting / holding blade: it no longer cuts and freezes that fencer's action)
        const broken = attacking && !passed && blk && !blk.holds;   // the attack's momentum breaks through the block
        const kind = broken ? 'broken' : attacking && !passed ? 'parry' : (!passed && sLive >= BEAT_SPEED && lateral >= BEAT_LATERAL ? 'beat' : 'bump');
        if (blk && attacking) e.block = { attack_Ns: r2(blk.pAtt), block_Ns: r2(blk.cap), m_eff_kg: [r2(blk.mA), r2(blk.mD)] };
        if (broken) {
          // the block gives: the live blade is knocked aside by the excess momentum, the attack goes on slowed (its keys
          // after the contact BROKEN_DELAY x the share of its momentum the block took, later)
          const ex = (blk.pAtt - blk.cap) / blk.mD;
          fa.knock = API.knockOf(nn.clone().multiplyScalar(-ex), tau);
          const delay = r5(BROKEN_DELAY * blk.cap / Math.max(1e-6, blk.pAtt));
          fp.track = fp.track.map((k) => (k.t > tau ? { ...k, t: r5(k.t + delay) } : k));
          e.delay_s = delay; e.defender = A; e.attacker = Pn;
        }
        if (passed) e.passed_through = true;
        e.lateral = r2(lateral);
        e.kind = kind;
        if (kind !== 'parry' && kind !== 'broken') {
          // push the other blade away from the live one (contact normal), decaying (bump) or held (beat)
          const bl = bladeOf(fa.shown), bo = bladeOf(fp.shown);
          const d = segSegDist(bl.guard, bl.tip, bo.guard, bo.tip), n = d.on.clone().sub(d.at); n.y *= 0.3;
          if (n.lengthSq() < 1e-8) n.set(1, 0, 0);
          n.normalize();
          if (kind === 'beat') {
            const k0 = { t: r5(tau), hand: fp.shown.hand.clone(), q: fp.shown.q.clone(), th: fp.shown.hand.clone(), tq: fp.shown.q.clone() };
            // knocked aside by the beat's momentum (at least half of BEAT_M along the normal), held there
            const kd = imp ? imp.dv2.clone().multiplyScalar(API.KNOCK_T) : n.clone().multiplyScalar(BEAT_M);
            if (kd.length() < BEAT_M / 2) kd.setLength(BEAT_M / 2);
            const h1 = fp.shown.hand.clone().add(kd);
            // its action still to come is kept (BEAT_DELAY s late) only if it really moves (an attack / a cut on its way);
            // a HELD blade has nothing to delay: keeping its rest keys would push that fencer's next tempo start (= its
            // track end) past the beater's hit, which would then never be replayed
            const after = fp.track.filter((k) => k.t > tau);
            const moves = after.some((k, i) => i > 0 && bladeOf(k).tip.distanceTo(bladeOf(after[i - 1]).tip) / Math.max(1e-3, k.t - after[i - 1].t) >= ATTACK_SPEED);
            const rest = moves ? after.map((k) => ({ ...k, t: r5(k.t + BEAT_DELAY) })).filter((k) => k.t > tau + 0.15) : [];
            fp.track = fp.track.filter((k) => k.t <= tau).concat([k0, { t: r5(tau + 0.15), hand: h1, q: fp.shown.q.clone(), th: h1.clone(), tq: fp.shown.q.clone(), beaten: true }], rest);
            e.delayed_keyframes = rest.length;
            X.beatT = tau;
            X.ex.row = { by: A, t: tau }; e.right_of_way = A; e.defender = Pn; e.attacker = A;
          } else if (replaying && !passed && imp) {
            // a moving replayed blade: its track is knocked by the momentum and comes back (stored: playback shows it)
            const kn = API.knockOf(imp.dv2, tau);
            for (const k of fp.track) if (k.t >= tau && k.t <= tau + 6 * kn.rec) {
              const w = API.knockAt(kn, k.t); if (w) { k.hand = k.hand.clone().add(w); k.th = (k.th || k.hand).clone().add(w); }
            }
          } else if (!passed && imp) fp.knock = API.knockOf(imp.dv2, tau);   // a resting blade: knocked on screen only (its track end stays)
          // a bump on a RESTING blade changes nothing in its track: keyframes added there would move that fencer's next
          // tempo start (= its track end) later and leave them less time (the synthetic defences started 0.3-0.4 s late)
          e.speed_live = r2(sLive); e.speed_replay = r2(replaySpeed);
        }
      }
      if (e.type === 'blade_contact' && e.kind === 'parry' && fp.track.length) {
        e.defender = A; e.attacker = Pn;
        // the live fencer parried the replayed attack: it is SLOWED and DIVERTED (prompt 256), see DIVERT_*
        const dv = divertParry(fp, tau, nn, cvL, cvO, crO);
        e.parry = true; e.removed_keyframes = dv.removed; e.diverted = dv.info;
        if (X.ex.row && X.ex.row.by === Pn) X.ex.row = null;   // a parry takes the right of way back
      }
      if (e.type === 'hit') {
        // the live fencer's hit is ALWAYS provisional: the sides switch and the one hit gets a tempo to defend (parry
        // the replayed attack) and answer; only the replayed fencer's hit is final (prompt 230: a hit within 2 s of a
        // beat used to land at once, so the beaten fencer never got to defend, session 20261208062307_3b9fby)
        e.final = e.by === Pn;
        if (!e.final) e.provisional = true;
        // right of way (after a beat, until the other fencer parries): it only decides a DOUBLE in the beater's favour
        if (X.ex.row && X.ex.row.by === e.by && tau - X.ex.row.t <= ROW_S) e.right_of_way = true;
      }
      X.tempo.events.push(e); X.ex.events.push(e); feedback(e, now);
    });
    // end conditions: a final hit (the replayed fencer landed) -> wait AIUCHI for a double, then the exchange ends;
    // a provisional hit (the live fencer reached the target) -> the strike stops, the tempo ends shortly after
    const wh = fa.wantHist, nw = wh.length;
    const sp = nw > 2 ? wh[nw - 1].p.distanceTo(wh[nw - 3].p) / Math.max(1e-3, wh[nw - 1].t - wh[nw - 3].t) : 0;
    if (sp > MOVED_SPEED) X.moved = true;
    for (const e of evs) if (e.type === 'hit' && X.pendingEnd === null) X.pendingEnd = tau + (e.final ? AIUCHI : 0.25);
    if (X.pendingEnd !== null && tau >= X.pendingEnd) return endTempo(tau, now, true);
    const minEnd = Math.max(trackEnd(fp), X.t_s + 0.4, X.beatT != null ? X.beatT + BEAT_FOLLOW : 0);
    if (X.scripting && X.moved && tau >= minEnd) {
      if (sp < REST_SPEED) { if (X.restSince === null) X.restSince = tau; if (tau - X.restSince >= REST_HOLD) return endTempo(tau, now, false); }
      else X.restSince = null;
    }
    if (tau - X.t_s > (X.scripting ? MAX_TEMPO : LIVE_MAX_TEMPO)) return endTempo(tau, now, false);
    return null;
  }
  function endTempo(tau, now, byHit) {
    const tp = X.tempo; tp.t_end = r5(tau);
    const hit = X.ex.events.some((e) => e.type === 'hit' && e.final);
    if (hit && !X.scripting && X.snap) {                // live: let the player redo the tempo or take the hit
      X.state = 'hit_choice'; X.pendingTempo = tp;
      const o = outcomeFrom(X.ex.events);
      showChoice(o);
      status(`${outcomeText(o)} - R re-records tempo ${tp.k}, E ends the exchange`);
      return 'hit_choice';
    }
    labelTempo(tp); X.ex.tempos.push(tp); X.k++;
    if (hit) { finish(now, outcomeFrom(X.ex.events)); return 'ended'; }
    const prov = tp.events.filter((e) => e.type === 'hit' && e.provisional && e.by === X.active);
    if (prov.length) {
      const P = F[other(X.active)], to = r5(Math.max(0, prov[0].t - REACT_S));
      if (trackEnd(P) > to) {
        const cut = P.track.filter((k) => k.t > to).length;
        if (P.track.length && P.track[0].t <= to) {
          const end = sample(P, to); P.track = P.track.filter((k) => k.t <= to);
          if (!P.track.length || P.track[P.track.length - 1].t < to) P.track.push({ t: to, hand: end.hand, q: end.q, th: end.hand.clone(), tq: end.q.clone() });
        } else P.track = [];
        prov[0].rewound = { fencer: other(X.active), to, removed_keyframes: cut };
      }
    }
    X.state = 'pause'; X.pauseUntil = now + 0.9;
    X.active = other(X.active); switchView(X.active, now);
    if (API.MOBILE && API.MOB) API.mobGuard();  // phone: the finger offset belongs to the other fencer's tempo: hands back to the guard
    status(`tempo ${X.k} recorded (${tp.label}) - switching to ${X.active}`);
    return 'pause';
  }
  // the state at a tempo's start, so a tempo that ended in a hit can be recorded again
  function snapshot() {
    const f = (n) => ({ track: F[n].track.slice(), free: F[n].free, clearSince: F[n].clearSince, tipHist: F[n].tipHist.slice() });
    return { A: f('A'), B: f('B'), events: X.ex.events.length, touching: { ...touching }, lastEv: { ...lastEv },
             k: X.k, t_s: X.t_s, active: X.active };
  }
  function redoTempo(now) {
    const sn = X.snap; if (X.state !== 'hit_choice' || !sn) return;
    for (const n of ['A', 'B']) Object.assign(F[n], { track: sn[n].track.slice(), free: sn[n].free, clearSince: sn[n].clearSince, tipHist: sn[n].tipHist.slice() });
    X.ex.events.length = sn.events; touching = { ...sn.touching }; lastEv = { ...sn.lastEv };
    X.k = sn.k; X.active = sn.active; X.pendingTempo = null; X.ex.redos = (X.ex.redos || 0) + 1;
    enterReady(now);                                   // t_s = the active fencer's track end = the tempo's start again
    status(`re-recording tempo ${X.k + 1}: ${X.active === 'A' ? 'A (blue)' : 'B (red)'}, match the cyan start pose`);
  }
  function acceptHit(now) {
    if (X.state !== 'hit_choice') return;
    const tp = X.pendingTempo; X.pendingTempo = null; showChoice(null);
    labelTempo(tp); X.ex.tempos.push(tp); X.k++;
    finish(now, outcomeFrom(X.ex.events));
  }
  function showChoice(o) {
    const box = $('rdChoice'); if (!box) return;
    box.style.display = o ? 'block' : 'none';
    if (o) {
      $('rdChoiceH').textContent = o.type === 'double' ? 'Double hit'
        : o.on === X.active ? `You were hit (${o.on === 'A' ? 'A, blue' : 'B, red'})` : `${o.by} hit ${o.on}`;
      $('rdChoiceTxt').textContent = `${outcomeText(o)}. Re-record this tempo from its start, or keep it and end the exchange.`;
    }
  }
  function outcomeFrom(events) {
    // final hits end the exchange; a hit by the other fencer within AIUCHI (final or provisional) makes it a double
    const hits = events.filter((e) => e.type === 'hit'), final = hits.filter((e) => e.final);
    if (!final.length) {
      const open = hits.filter((e) => e.provisional).pop();
      return open ? { type: 'ended_by_user', unanswered_hit: { by: open.by, on: open.on, part: open.part, t: open.t } } : { type: 'ended_by_user' };
    }
    const first = final[0], second = hits.find((h) => h.by !== first.by && Math.abs(h.t - first.t) <= AIUCHI);
    if (second) {
      const row = [first, second].find((h) => h.right_of_way);       // right of way decides a double
      if (row) return { type: 'hit', by: row.by, on: row.on, part: row.part, t: row.t, speed_mps: row.speed_mps, rule: 'right_of_way' };
      return { type: 'double', t: first.t, hits: [first, second] };
    }
    return { type: 'hit', by: first.by, on: first.on, part: first.part, t: first.t, speed_mps: first.speed_mps };
  }
  function finish(now, outcome) {
    if (X.state === 'tempo' && X.tempo && !X.tempo.t_end) {
      const tau = X.t_s + (now - X.recStart); X.tempo.t_end = r5(tau); labelTempo(X.tempo); X.ex.tempos.push(X.tempo); X.k++;
    }
    showChoice(null);
    X.ex.outcome = outcome;
    X.ex.labels = labels(X.ex);
    X.state = 'ended'; showStartGhost(null);
    status(`exchange over: ${outcomeText(outcome)} - P plays it back, Start for a new one`);
    if (!X.noSave && MODE !== 'tutorial' && !(MODE === 'gallery' && X.ex.meta_example)) saveExchange(exchangeJson()).then(renderList);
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
      beat: +ex.events.some((e) => e.type === 'blade_contact' && e.kind === 'beat' && e.attacker === n),
      bump: +ex.events.some((e) => e.type === 'blade_contact' && e.kind === 'bump'),
      right_of_way: +ex.events.some((e) => e.type === 'hit' && e.right_of_way && e.by === n),
    });
    return { outcome: o.type, winner: o.type === 'hit' ? o.by : null, flags: { A: flags('A'), B: flags('B') },
             tempos: ex.tempos.map((t) => `${t.active}:${t.label}`), parries: ex.events.filter((e) => e.type === 'blade_contact' && e.parry).length };
  }

  // ------------------------------------------------------------------------------------------ live frames
  const recordHook = (pose, t) => {
    const now = performance.now() / 1000;
    realGhost.visible = false;                            // shown again by the tempo step while a blade is held
    hideOnion();                                          // shown again in 'ready' / 'tempo' (prompt 250)
    animateCamera(now); animateFeedback(now); updateFocus(now);
    if (X.state === 'playback' || X.state === 'idle' || X.state === 'ended') { if (X.state === 'playback') playbackFrame(now); else idleFrame(pose); return null; }
    const A = X.active, fa = F[A], fp = F[other(A)];
    if (X.state === 'hit_choice') { place(fa, fa.shown); place(fp, fp.shown); return null; }   // frozen at the hit
    if (X.state === 'pause') {
      place(fp, sample(fp, trackEnd(fp))); place(fa, startPose(A));
      if (now >= X.pauseUntil) enterReady(now);
      return null;
    }
    const raw = pose ? toWorld(fa, pose.hand, pose.q) : null;
    fadeSnap(now);
    const want = raw && X.snapOff ? applySnap(raw) : raw;
    if (X.state === 'ready') {
      // the other fencer's last action loops; the active one moves freely, the cyan ghost is the pose to match
      const end = trackEnd(fp), span = Math.max(0.6, end - X.t_s + 0.5);
      const loopT = end > X.t_s ? X.t_s + ((now - X.readyLoop0) % span) : end;
      place(fp, sample(fp, loopT));
      if (!want) { status(API.MOBILE ? `${A}: tap Motion to start the phone's gyro` : `${A}: the tag is not seen`); return null; }
      place(fa, want); showOnion(other(A), X.t_s, ONION_READY);
      const sp = startPose(A), dpos = want.hand.distanceTo(sp.hand), dang = 2 * Math.acos(Math.min(1, Math.abs(want.q.dot(sp.q)))) * 180 / Math.PI;
      let ok = dpos < READY_POS && dang < READY_DEG;
      if (X.snapReq) {                                   // the Snap button: this pose becomes the start pose
        X.snapReq = false;
        let rawH = raw.hand;
        if (API.MOBILE && API.mobShift) {             // phone: the hands get there through the finger offset (prompt 270)
          const dl = toLocal(fa, sp.hand, sp.q).hand.sub(toLocal(fa, raw.hand, raw.q).hand);
          const got = API.mobShift(dl);
          rawH = toWorld(fa, toLocal(fa, raw.hand, raw.q).hand.add(got), raw.q).hand;   // the raw hand next frame
          X.snapShift = got.toArray().map((v) => +v.toFixed(3));
        }
        X.snapOff = { dh: sp.hand.clone().sub(rawH), dq: raw.q.clone().invert().multiply(sp.q) };
        X.snapCount = (X.snapCount || 0) + 1; ok = true; X.readySince = null;
        place(fa, { hand: sp.hand.clone(), q: sp.q.clone() });
      }
      if (ok) { if (X.readySince === null) X.readySince = now; if (now - X.readySince >= READY_HOLD) { fa.shown = sp; fp.shown = sample(fp, X.t_s); startTempo(now); return bladeOf(want).tip; } }
      else X.readySince = null;
      const left = ok && X.readySince !== null ? Math.max(0, READY_HOLD - (now - X.readySince)) : null;
      status(left !== null ? `${A === 'A' ? 'A (blue)' : 'B (red)'}: ready - your tempo starts in ${Math.ceil(left)} ... (hold the guard)`
        : `${A === 'A' ? 'A (blue)' : 'B (red)'}: ` + `match the start pose or press ${API.MOBILE ? 'Neutral' : 'Snap'} - ${(dpos * 100).toFixed(0)} cm, ${dang.toFixed(0)} deg off`);
      return bladeOf(want).tip;
    }
    if (X.state === 'tempo') {
      const tau = X.t_s + (now - X.recStart);
      const w = want || (fa.shown ? { hand: fa.shown.hand.clone(), q: fa.shown.q.clone() } : startPose(A));
      stepTempo(w, tau, now);
      place(fa, fa.shown); place(fp, fp.shown); showRealGhost(fa, w); showOnion(other(A), tau, ONION_TEMPO);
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
  if (MODE !== 'tutorial') S.modeHook = recordHook;
  // (prompt 266) Play back in the middle of an exchange keeps it open: Resume (C) goes back to the countdown of the
  // fencer whose turn it was, exactly where the recording stopped (playback only moves the blades for display)
  function startPlayback() {
    if (!F.A.track.length) { status('nothing recorded yet'); return; }
    if (X.state === 'tempo') { status('end the tempo first (Space), then Play back'); return; }
    const open = X.ex && (X.state === 'ready' || X.state === 'pause');
    X.resume = open ? { active: X.active } : null;
    showResume();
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
    X.placedT = X.playT;                                   // (prompt 401) the GIF recorder waits for this
    $('rdSlider').value = t.toFixed(3);
    markTimeline(t);
    const evs = (X.ex ? X.ex.events : []).filter((e) => e.t <= t && e.t > t - 0.05);
    for (const e of evs) { const key = `${e.type}${e.t}`; if (!X.playEvents.has(key)) { X.playEvents.add(key); feedback(e, now); } }
    if (t < 0.02) X.playEvents.clear();
    const tp = (X.ex ? X.ex.tempos : []).find((p) => t >= p.t_start && t <= p.t_end);
    if (tp) X.playActive = tp.active;
    status(`playback ${t.toFixed(2)} / ${end.toFixed(2)} s` + (tp ? `  tempo ${tp.k}: ${tp.active} ${tp.label}` : '') +
           (X.ex && X.ex.outcome && t >= end - 0.01 ? `  -> ${outcomeText(X.ex.outcome)}` : ''));
  }

  function showResume() {
    const b = $('rdResume'); if (!b) return;
    b.style.display = X.resume ? '' : 'none';
    if (X.resume) b.textContent = `Resume recording: ${X.resume.active === 'A' ? 'A (blue)' : 'B (red)'}'s turn (C)`;
  }
  function resumeRecording() {
    if (X.state !== 'playback' || !X.resume) return;
    const now = performance.now() / 1000;
    X.playing = false; X.active = X.resume.active; X.resume = null; showResume();
    F.A.shown = sample(F.A, trackEnd(F.A)); F.B.shown = sample(F.B, trackEnd(F.B));
    switchView(X.active, now);
    enterReady(now);
    status(`resumed: ${X.active === 'A' ? 'A (blue)' : 'B (red)'} - match the cyan start pose (or Snap)`);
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
  const SCRIPT_D = 1.8;                                   // the demo / synthetic techniques were made at this distance
  function runScripted(tempos, opts = {}) {
    API.setOppDistance(opts.distance || SCRIPT_D);
    newExchange();
    if (opts.example) X.ex.meta_example = opts.example;
    if (opts.synthetic) X.ex.synthetic = opts.synthetic;
    X.noSave = !!opts.noSave; X.scripting = true;
    const now = performance.now() / 1000;
    for (const tp of tempos) {
      const who = tp.who;
      X.active = who; X.t_s = trackEnd(F[who]);
      F[who].free = null; F[other(who)].free = null; F[who].shown = startPose(who); F[other(who)].shown = sample(F[other(who)], X.t_s);
      X.tempo = { k: X.k + 1, active: who, t_start: X.t_s, events: [] }; X.moved = false; X.restSince = null; X.pendingEnd = null;
      F[who].wantHist = []; F.A.entry = F.B.entry = null;   // no start-pose glide: a script's poses are exact (live only)
      initTouching(who === 'A' ? F.A.shown : F.B.shown, who === 'A' ? F.B.shown : F.A.shown);
      X.snap = snapshot(); X.beatT = null;
      F.A.knock = F.B.knock = null; F.A.lastWant = F.B.lastWant = null; F.A.tipHist = []; F.B.tipHist = [];
      F.A.lastOut = F.B.lastOut = null; F.A.springOn = F.B.springOn = false; F.A.limLast = F.B.limLast = null;
    for (const x of [F.A, F.B]) Object.assign(x, { crossed: false, wallSep: null, wallInside: false, wallLast: null });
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
    X.noSave = false; X.scripting = false;
    return exchangeJson();
  }
  function loadExample() {
    // tempo 3: A, slowed and pushed aside by B's parry, does not answer in time -> B's replayed thrust lands
    runScripted([{ who: 'A', keys: ZORN_A }, { who: 'B', keys: ZORN_B }, { who: 'A', keys: null }],
      { example: 'Liechtenauer Zornhau: A cuts from the right shoulder at the head (provisional); B answers with a ' +
                 'counter-Zornhau, parries (A slowed and pushed aside) and thrusts (Zornhau-Ort); A holds -> the thrust lands' });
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
              example: X.ex.meta_example || null, redos: X.ex.redos || 0, synthetic: X.ex.synthetic || !!X.ex.meta_example,
              tag: API.MOBILE ? null : { dict: S.dictName, ids: S.tagIdsText }, gain: API.MOBILE ? null : parseFloat($('gain').value),
              input: API.inputMeta ? API.inputMeta() : null,
              fencers: { A: { color: 'blue', origin: [0, 0, 0], facing: [0, 0, -1] },
                         B: { color: 'red', origin: [0, 0, -API.OPP_D], facing: [0, 0, 1] } },
              geometry: { handle_m: API.HANDLE, blade_m: API.BLADE, blade_radius_m: BLADE_R, head_radius_m: 0.17, torso: 'capsule y 1.02-1.34 m, r 0.17 (blocks the blade, not a target)' },
              targets: ['head'],
              rules: { hit_min_tip_speed_mps: HIT_SPEED, aiuchi_s: AIUCHI, contact_tolerance_m: CONTACT_TOL } },
      doc: 'World frame = A\'s avatar frame (three.js: x = A\'s right, y up, -z from A toward B; metres). tracks.X[] at the ' +
           'exchange clock t (s): hand / q (xyzw) = the SHOWN sword (stopped by the other fencer\'s blade and body), tip = its ' +
           'blade tip; th / tq = the wanted pose (tracked live, or replayed), stuck = 1 when held. Each fencer is recorded in ' +
           'its own tempos and replayed in the other\'s, so each track is continuous. tempos[] = {k, active, t_start, t_end, ' +
           'events, action (attack | parry | parry+riposte | hold), cut {cut, peak_mps, from, to (own frame)}, label}. ' +
           'events: blade_contact {defender, attacker, speeds; parry, removed_keyframes, diverted {cm, slow, follow_s}: a parried replay goes on slowed and turned aside, then ends} | ' +
           'hit {by, on, part, speed_mps, final (the replayed fencer landed) | provisional (the live fencer reached the ' +
           'target; answered next tempo)}. Track keys with diverted = 1: the slowed, turned-aside follow-through of a parried blade. outcome: hit | double | ' +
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
      if (API.MOBILE) API.mobNote(`uploaded exchange ${id}`, 5);
    } catch (e) { API.msg('rdMsg', 'upload failed: ' + e.message, 'err'); if (API.MOBILE) API.mobNote('upload failed: ' + e.message, 8); }
    renderList();
  }
  async function syncUnsent() {               // runs saved here but never uploaded (offline, a failed upload) go up now
    try {
      const all = (await idb('readonly', (st) => st.getAll())) || [];
      const todo = all.filter((j) => !j.uploaded && !j.meta.example);   // the demo example is not a recording
      if (API.MOBILE && !todo.length) API.mobNote('everything is uploaded', 4);
      for (const j of todo) await upload(j.meta.exchange_id);
    } catch (e) { console.warn(e); }
  }
  // Upload / flush (prompt 234): every run saved in this browser goes to the server, then the ones the server confirmed
  // are removed from the browser (a failed one stays for the next try). The Zornhau demo (meta.example) is not a run.
  async function flushAll() {
    let all;
    try { all = (await idb('readonly', (st) => st.getAll())) || []; } catch (e) { API.msg('rdMsg', 'could not read the saved runs: ' + e.message, 'err'); return; }
    const runs = all.filter((j) => !j.meta.example);
    if (!runs.length) { API.msg('rdMsg', 'nothing saved in this browser', 'ok'); if (API.MOBILE) API.mobNote('nothing to upload: this browser holds no runs', 4); return; }
    if (API.MOBILE) API.mobNote(`uploading ${runs.length} run${runs.length > 1 ? 's' : ''} ...`, 30);
    for (const j of runs) if (!j.uploaded) await upload(j.meta.exchange_id);
    const after = (await idb('readonly', (st) => st.getAll())) || [];
    const done = after.filter((j) => !j.meta.example && j.uploaded), left = after.filter((j) => !j.meta.example && !j.uploaded);
    for (const j of done) await idb('readwrite', (st) => st.delete(j.meta.exchange_id));
    const txt = `uploaded + cleared ${done.length} run${done.length === 1 ? '' : 's'} from this browser` + (left.length ? `; ${left.length} failed, kept here (try again)` : '');
    API.msg('rdMsg', txt, left.length ? 'err' : 'ok');
    if (API.MOBILE) API.mobNote(txt, 6);
    renderList();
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
    if ($('mUpload')) {                                  // the phone bar: how many recorded exchanges are not uploaded yet
      const n = all.filter((j) => !j.uploaded && !j.meta.example).length;
      const kept = all.filter((j) => !j.meta.example).length;
      $('mUpload').textContent = n ? `Upload/\nflush ${n}` : kept ? `Flush\n${kept}` : 'Upload/\nflush'; $('mUpload').classList.toggle('pending', n > 0);
    }
  }
  function loadIntoEngine(j) {                           // a saved exchange back into the engine for playback
    const P = (a) => new T.Vector3(...a), Q = (a) => new T.Quaternion(...a);
    const d = Math.abs(((j.meta.fencers || {}).B || {}).origin ? j.meta.fencers.B.origin[2] : SCRIPT_D);
    API.setOppDistance(d || SCRIPT_D);                   // play it back at the distance it was recorded at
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
  $('rdSnap').onclick = () => { if (X.state === 'ready') X.snapReq = true; };
  API.snapHook = () => { if (X.state !== 'ready') return false; X.snapReq = true; return true; };   // phone: Neutral = Snap
  try { const v = localStorage.getItem('rdOnion'); if (v !== null) $('rdOnion').checked = v === '1'; } catch (err) { /* no storage */ }
  $('rdOnion').addEventListener('change', () => { try { localStorage.setItem('rdOnion', $('rdOnion').checked ? '1' : '0'); } catch (err) { /* no storage */ } });
  if (MODE === 'tutorial') {
    document.querySelector('#side h1').textContent = 'Play tutorial';
  } else if (MODE === 'gallery') {
    // playback only: no camera / tag / controller / recording panels, no recording buttons
    for (const fs of document.querySelectorAll('#side fieldset')) if (!['recordPanel', 'galleryPanel'].includes(fs.id)) fs.style.display = 'none';
    $('galleryPanel').style.display = '';
    $('uiMode').style.display = 'none'; document.body.classList.remove('simple');
    for (const id of ['rdStart', 'rdEndTempo', 'rdEnd', 'rdExample', 'rdAutoUpload', 'rdSync']) { const el = $(id); (el.closest('label') || el).style.display = 'none'; }
    $('recordPanel').querySelector('legend').textContent = 'Playback';
    $('recordPanel').querySelector('.sub').style.display = 'none';
    $('cam').style.display = 'none'; $('hud').style.display = 'none';
    document.title = 'Play Back Gallery';
    document.querySelector('#side h1').textContent = 'Play-back gallery';
    document.querySelector('#side .sub').textContent = 'Recorded exchanges as keyframe animation.';
    $('gRefresh').onclick = renderGallery;
    renderGallery();
    // (prompt 401) the fencers as people or as the RL-SwordNet arm (play_robot.js; same swords, collisions, events)
    const setBodies = (m) => {
      for (const b of document.querySelectorAll('#gBodies button')) b.classList.toggle('on', b.dataset.b === m);
      let keep = null; try { keep = localStorage.getItem('play.opp'); } catch (e) { /* no storage */ }
      API.setOppMode(m === 'robot' ? 'robot' : 'opponent');
      try { if (keep === null) localStorage.removeItem('play.opp'); else localStorage.setItem('play.opp', keep); } catch (e) { /* no storage */ }
      dispatchEvent(new CustomEvent('play-self-mode', { detail: { mode: m } }));
    };
    for (const b of document.querySelectorAll('#gBodies button')) b.onclick = () => setBodies(b.dataset.b);
    $('gGif').onclick = recordGif;
  }

  // (prompt 401) Download GIF: play the loaded exchange from 0 and grab the rendered frames (play.js S.onRender, right
  // after renderer.render, so no preserveDrawingBuffer is needed) every 0.1 s of exchange time; gifenc encodes them in
  // the page. 480 px wide, 10 fps (real time whatever the playback speed), stopped early at 4 MB.
  const GIF_W = 480, GIF_DT = 0.1, GIF_MAX = 4 * 1024 * 1024;
  async function recordGif() {
    const m = (t) => { $('gGifMsg').textContent = t; };
    if (!F.A.track.length) { m('load an exchange first'); return; }
    if (S.onRender) return;
    let G;
    try { G = await import('https://cdn.jsdelivr.net/npm/gifenc@1.0.3/dist/gifenc.esm.js'); } catch (e) { m('GIF encoder failed to load'); return; }
    const end = exchangeEnd();
    if (X.state !== 'playback') startPlayback();
    // stepped, not real time: the engine places the swords at X.playT, the frame is grabbed after the render that shows
    // it, then the clock moves on by GIF_DT - every frame is in, however slow the device renders
    X.playing = false; X.playT = 0; X.placedT = null; X.playEvents = new Set();
    const enc = G.GIFEncoder(), cv = document.createElement('canvas'), ctx = cv.getContext('2d', { willReadFrequently: true });
    let n = 0, cut = false, settle = 0;
    $('gGif').disabled = true;
    const finish = () => {
      S.onRender = null; $('gGif').disabled = false;
      if (!n) { m('nothing recorded'); return; }
      enc.finish();
      const blob = new Blob([enc.bytes()], { type: 'image/gif' });
      const a = document.createElement('a'), url = URL.createObjectURL(blob);
      const bodies = document.querySelector('#gBodies button.on');
      a.href = url; a.download = `${(X.ex && X.ex.id) || 'exchange'}_${bodies ? bodies.dataset.b : 'person'}_${API.FPV.on ? 'fpv' : 'orbit'}.gif`;
      document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(url), 10000);
      m(`saved ${(blob.size / 1048576).toFixed(1)} MB, ${(n * GIF_DT).toFixed(1)} s${cut ? ' (cut at 4 MB)' : ''}`);
    };
    S.onRender = (canvas) => {
      if (X.state !== 'playback') return finish();
      if (X.placedT !== X.playT) return;                  // this render is not at the step's time yet
      if (settle++ < 1) return;                           // one more frame: the camera / arm IK catch up with the step
      settle = 0;
      cv.width = GIF_W; cv.height = Math.round(canvas.height * GIF_W / canvas.width);
      ctx.drawImage(canvas, 0, 0, cv.width, cv.height);
      const px = ctx.getImageData(0, 0, cv.width, cv.height).data;
      const pal = G.quantize(px, 128), idx = G.applyPalette(px, pal);
      enc.writeFrame(idx, cv.width, cv.height, { palette: pal, delay: GIF_DT * 1000 });
      n++; m(`recording ${X.playT.toFixed(1)} / ${end.toFixed(1)} s`);
      if (enc.bytesView().length > GIF_MAX * 0.97) { cut = true; return finish(); }
      if (X.playT >= end) return finish();
      X.playT = Math.min(end, X.playT + GIF_DT);
    };
    m('recording ...');
  }
  if (MODE === 'gallery' || MODE === 'tutorial') {        // (the record pages' titles below are not for these)
  } else {
    document.title = API.MOBILE ? 'Play Record (mobile)' : 'Play Record Data';
    document.querySelector('#side h1').textContent = API.MOBILE ? 'Play record (mobile)' : 'Play record data';
    if (API.MOBILE) document.querySelector('#side .sub').textContent = 'Record an exchange with the phone as the hilt: its gyro turns the sword, your fingers move the hands.';
    syncUnsent();
  }
  $('rdStart').onclick = () => { API.setOppDistance(API.userOppDistance()); newExchange(); switchView('A', performance.now() / 1000); enterReady(performance.now() / 1000); };
  $('rdEndTempo').onclick = () => { if (X.state === 'tempo') { const now = performance.now() / 1000; endTempo(X.t_s + (now - X.recStart), now, false); } };
  $('rdRedo').onclick = () => redoTempo(performance.now() / 1000);
  $('rdAccept').onclick = () => acceptHit(performance.now() / 1000);
  $('rdEnd').onclick = () => {
    if (X.state === 'hit_choice') return acceptHit(performance.now() / 1000);
    if (X.state === 'playback' && X.resume) { X.resume = null; showResume(); return finish(performance.now() / 1000, outcomeFrom(X.ex.events)); }
    if (X.ex && X.state !== 'idle' && X.state !== 'ended' && X.state !== 'playback') finish(performance.now() / 1000, outcomeFrom(X.ex.events));
  };
  $('rdResume').onclick = resumeRecording;
  $('rdPlay').onclick = () => { if (X.state === 'hit_choice') return; if (X.state === 'playback') X.playing = !X.playing; else startPlayback(); };
  $('rdExample').onclick = loadExample;
  $('rdSync').onclick = () => flushAll();
  $('rdSlider').addEventListener('input', () => { if (X.state !== 'playback') startPlayback(); if (X.state !== 'playback') return; X.playing = false; X.playT = parseFloat($('rdSlider').value); });
  window.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
    if (e.code === 'Space') { e.preventDefault(); $('rdEndTempo').click(); }
    if (e.key === 'e' || e.key === 'E') $('rdEnd').click();
    if (e.key === 's' || e.key === 'S') $('rdSnap').click();
    if ((e.key === 'r' || e.key === 'R') && X.state === 'hit_choice') $('rdRedo').click();
    if (e.key === 'p' || e.key === 'P') $('rdPlay').click();
    if (e.key === 'c' || e.key === 'C') resumeRecording();
  });
  (function loop() {                                     // camera / feedback also without a camera running
    const now = performance.now() / 1000;
    if (MODE === 'tutorial' && S.modeHook !== recordHook) { requestAnimationFrame(loop); return; }
    if (!S.running) { animateCamera(now); animateFeedback(now); updateFocus(now); if (X.state === 'playback') playbackFrame(now); }
    requestAnimationFrame(loop);
  })();
  // FPV follows the fencer in focus (the active one; in playback the one whose tempo is playing)
  const fpvOwner = () => { const n = (X.state === 'playback' && X.playActive) || X.active || 'A'; return { group: F[n].group, body: n === 'A' ? API.body : API.oppBody }; };
  const fpvExit = () => switchView(X.active || 'A', performance.now() / 1000);
  const engineOn = () => {
    API.opp.visible = true; API.post.visible = false; $('oppBtn').style.display = 'none';
    API.FPV.owner = fpvOwner; API.FPV.exit = fpvExit; S.modeHook = recordHook;
  };
  if (MODE === 'tutorial') {
    // the tutorial (play_tutorial.js) runs the sandbox first, then switches the engine on for the demo and the guided
    // exchange; nothing recorded here is saved or uploaded
    const FPV0 = { owner: API.FPV.owner, exit: API.FPV.exit };
    window.__playRecord.tutorial = {
      on: () => { engineOn(); $('rdStatus').style.display = 'block'; },
      off: () => {
        S.modeHook = null; X.state = 'idle'; showChoice(null); showStartGhost(null); realGhost.visible = false; hideOnion();
        $('rdStatus').style.display = 'none'; API.FPV.owner = FPV0.owner; API.FPV.exit = FPV0.exit;
        for (const f of [F.A, F.B]) place(f, guardWorld(f));
        camera.position.copy(API.VIEW0.pos); orbit.target.copy(API.VIEW0.target);
      },
      demo: () => { loadExample(); },
      start: () => { $('rdStart').click(); },
      X, outcomeText,
    };
    $('recordPanel').style.display = 'none';
  } else {
    engineOn();
    status(MODE === 'gallery' ? 'pick a demo or a recorded exchange' : 'Start an exchange (you are A first), or load the Zornhau example');
    renderList();
  }
}

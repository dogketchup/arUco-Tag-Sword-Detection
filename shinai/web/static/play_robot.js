// (prompt 298 -> 300) The ROBOT: another BODY for the opponent. The RL-SwordNet 7-joint arm (external/RL-SwordNet,
// exported by analysis/robot_export.py) stands on the floor in the opponent's place, scaled to ROBOT_LENGTH m
// outstretched (J1 to the grip), holding the game's shinai on its end effector the way RL-SwordNet mounts it
// (config/assembly.json: mount + fixture). Damped-least-squares IK on all 7 joints puts its shinai where the opponent's
// (hidden) sword is: the top-hand point and the blade direction. Everything else is the opponent's (play.js): blocks,
// binds, knocks (the robot follows its knocked sword), the head target (a translucent sphere at eye level), recording.
const API = window.__playAPI;
if (API) setup(API);

function setup(API) {
  const { S, THREE: T, scene, sword } = API;
  const ROBOT_LENGTH = 1.3, HEAD_Y = 1.62, HEAD_R = 0.17;   // the opponent's head target (play.js oppColliders)
  const W_DIR = 1.0, LAMBDA = 0.05, QDOT_MAX = 6.0, IK_ITERS = 4;   // W_DIR: the blade direction weighs like 1 m
  const TOP_HAND = API.HANDLE - 0.05 - 0.06;           // the top (lead) hand on the handle, from the sword's origin
  let MODEL = null;                                    // the exported arm (fetched once, shared by both robots)
  const getModel = () => MODEL || (MODEL = Promise.all([
    fetch('/api/play/robot/model.json').then((r) => { if (!r.ok) throw new Error('no robot export'); return r.json(); }),
    fetch('/api/play/robot/meshes.bin').then((r) => r.arrayBuffer())]));

  // (prompt 401) one robot per fencer: `group` = where the fencer stands, `follow` = its (hidden) sword: the IK goal and
  // the model of the sword the arm holds (red for the opponent)
  function makeRobot(group, follow) {
  const R = { loading: null, ready: false, root: null, joints: [], q: null, ee: null, grip: null, axis: null, scale: 1 };

  // the MuJoCo frame is z-up; the scene is y-up: the robot's root turns -90 deg about x
  const root = new T.Group(); root.visible = false; scene.add(root);
  // the target to hit: a translucent sphere on the opponent's head target (eye level)
  const target = new T.Mesh(new T.SphereGeometry(HEAD_R, 32, 20),
    new T.MeshStandardMaterial({ color: 0x4fd0ff, transparent: true, opacity: 0.28, depthWrite: false, emissive: 0x103040 }));
  target.visible = false; scene.add(target);

  async function load() {
    const [mj, bin] = await getModel();
    R.scale = ROBOT_LENGTH / mj.outstretched_m;
    const base = new T.Group(); base.rotation.x = -Math.PI / 2; base.scale.setScalar(R.scale); root.add(base);
    const content = { 0: base };                       // body id -> the group its children and meshes hang in
    for (const b of mj.bodies) {
      const B = new T.Group(); B.position.fromArray(b.pos); B.quaternion.set(b.quat[1], b.quat[2], b.quat[3], b.quat[0]);
      (content[b.parent] || base).add(B);
      const P = new T.Group(), C = new T.Group();
      if (b.joint) { P.position.fromArray(b.joint.pos); C.position.fromArray(b.joint.pos).multiplyScalar(-1); }
      B.add(P); P.add(C); content[b.id] = C;
      if (b.joint) R.joints.push({ name: b.joint.name, pivot: P, axis: new T.Vector3().fromArray(b.joint.axis).normalize() });
      for (const g of mj.draw[String(b.id)] || []) {
        const geo = new T.BufferGeometry();
        geo.setAttribute('position', new T.BufferAttribute(new Float32Array(bin, g.pos_off, g.pos_n), 3));
        geo.setIndex(new T.BufferAttribute(new Uint32Array(bin, g.idx_off, g.idx_n), 1));
        geo.computeVertexNormals();
        C.add(new T.Mesh(geo, new T.MeshStandardMaterial({ color: new T.Color(g.rgba[0], g.rgba[1], g.rgba[2]), roughness: 0.6, metalness: 0.2 })));
      }
    }
    // MOUNTED ON THE FLOOR: the model's origin is not its base plate (the CAD sits 9 cm up): lower it onto y = 0
    root.updateMatrixWorld(true);
    R.floor = -new T.Box3().setFromObject(base).min.y;
    R.ee = content[mj.end_effector.body];
    R.grip = new T.Vector3().fromArray(mj.end_effector.grip_point);
    R.axis = new T.Vector3().fromArray(mj.end_effector.blade_axis).normalize();
    // the shinai: real size (the wrapper undoes the robot's scale), its top-hand point on the grip, blade along the axis
    const wrap = new T.Group(); wrap.position.copy(R.grip); wrap.scale.setScalar(1 / R.scale);
    wrap.quaternion.setFromUnitVectors(new T.Vector3(0, 1, 0), R.axis);
    const sw = follow.clone(true); sw.visible = true;      // (the fencer's own sword may be hidden by now)
    sw.position.set(0, -TOP_HAND, 0); sw.quaternion.identity(); wrap.add(sw); R.ee.add(wrap);
    R.sword = sw;
    R.q = new Float64Array(R.joints.length);
    // a reasonable start: the arm half raised (IK refines it on the first frames)
    if (R.joints.length >= 4) { R.q[1] = 0.6; R.q[3] = -0.9; }
    R.ready = true;
    S.robotInfo = { scale: R.scale, outstretched_m: mj.outstretched_m, joints: R.joints.length, source: mj.source };
  }

  function setQ(q) { R.joints.forEach((j, i) => j.pivot.quaternion.setFromAxisAngle(j.axis, q[i])); root.updateMatrixWorld(true); }
  function gripWorld() { return R.ee.localToWorld(R.grip.clone()); }
  function axisWorld() { return R.axis.clone().transformDirection(R.ee.matrixWorld).normalize(); }
  function feat(q) { setQ(q); const p = gripWorld(), a = axisWorld(); return [p.x, p.y, p.z, W_DIR * a.x, W_DIR * a.y, W_DIR * a.z]; }

  function solve6(A, b) {                               // Gaussian elimination with partial pivoting (6 x 6)
    const n = 6, M = A.map((r, i) => r.concat([b[i]]));
    for (let c = 0; c < n; c++) {
      let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      [M[c], M[p]] = [M[p], M[c]];
      for (let r = c + 1; r < n; r++) { const f = M[r][c] / M[c][c]; for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]; }
    }
    const x = new Array(n).fill(0);
    for (let r = n - 1; r >= 0; r--) { let s = M[r][n]; for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k]; x[r] = s / M[r][r]; }
    return x;
  }
  function ikStep(goalP, goalD, dt) {
    const n = R.q.length, h = 1e-4;
    for (let it = 0; it < IK_ITERS; it++) {
      const f0 = feat(R.q);
      const r = [goalP.x - f0[0], goalP.y - f0[1], goalP.z - f0[2], W_DIR * goalD.x - f0[3], W_DIR * goalD.y - f0[4], W_DIR * goalD.z - f0[5]];
      const J = [...Array(6)].map(() => new Array(n).fill(0));
      for (let i = 0; i < n; i++) {
        const q = Float64Array.from(R.q); q[i] += h; const f = feat(q);
        for (let k = 0; k < 6; k++) J[k][i] = (f[k] - f0[k]) / h;
      }
      const JJ = [...Array(6)].map((_, a) => [...Array(6)].map((__, b) => J[a].reduce((s, v, i) => s + v * J[b][i], 0) + (a === b ? LAMBDA * LAMBDA : 0)));
      const y = solve6(JJ, r);
      const dq = [...Array(n)].map((_, i) => J.reduce((s, row, k) => s + row[i] * y[k], 0));
      const m = Math.max(...dq.map(Math.abs)), cap = QDOT_MAX * dt / IK_ITERS;
      const k = m > cap ? cap / m : 1;
      for (let i = 0; i < n; i++) R.q[i] += dq[i] * k;
    }
    setQ(R.q);
  }

  function show(on) {
    root.visible = target.visible = on;
    if (on && !R.ready && !R.loading) {
      R.loading = load().catch((e) => { console.warn('robot:', e); R.loading = null; if (API.msg) API.msg('ctlMsg', 'robot: ' + e.message, 'err'); });
    }
  }
  R.show = show;
  R.step = (dt) => {
    if (!(root.visible && R.ready)) return;
    group.updateMatrixWorld(true);
    root.position.set(group.position.x, R.floor || 0, group.position.z);     // on the floor where the fencer stands
    target.position.copy(group.localToWorld(new T.Vector3(0, HEAD_Y, 0)));
    // the fencer's sword (hidden; knocks move it): its top-hand point and blade direction are the IK goal
    const goal = follow.localToWorld(new T.Vector3(0, TOP_HAND, 0));
    const dir = new T.Vector3(0, 1, 0).applyQuaternion(follow.getWorldQuaternion(new T.Quaternion())).normalize();
    ikStep(goal, dir, dt);
    R.err = gripWorld().distanceTo(goal);
    R.angErr = Math.acos(Math.min(1, axisWorld().dot(dir))) * 180 / Math.PI;
  };
  return R;
  }

  // the opponent's robot (the sandbox's "Target: robot", prompt 300) and, for playback, the fencer's own (prompt 401)
  const opp = makeRobot(API.opp, API.oppSword), self = makeRobot(API.avatar, API.sword);
  addEventListener('play-opp-mode', (e) => opp.show(e.detail.mode === 'robot'));
  opp.show(API.oppMode && API.oppMode() === 'robot');
  // (prompt 401) A (blue) as the arm too: its body, sword and hands are hidden, the arm holds the sword where A's is
  addEventListener('play-self-mode', (e) => {
    const robot = e.detail.mode === 'robot';
    S.selfRobot = robot;
    API.body.visible = !robot; API.sword.visible = !robot;
    for (const h of Object.values(API.hands)) h.visible = !robot;
    self.show(robot);
  });

  let tPrev = performance.now() / 1000;
  (function loop() {
    const t = performance.now() / 1000, dt = Math.min(0.05, t - tPrev); tPrev = t;
    opp.step(dt); self.step(dt);
    S.robotErr = opp.err; S.robotAngErr = opp.angErr;
    requestAnimationFrame(loop);
  })();
  window.__playRobot = opp; window.__playRobotSelf = self;
}

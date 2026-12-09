// /play-tutorial: learn the phone controls step by step (prompt 246). The page is the phone sandbox (play.js MOBILE,
// mode 'tutorial'); the last two steps switch the exchange engine on (play_record.js, mode 'tutorial': nothing is saved
// or uploaded). Each step watches the game and moves on by itself once it is done; Next skips, Back goes back.
const API = window.__playAPI;
if (API && API.MOBILE_MODE === 'tutorial') setup();

function setup() {
  const { $, S, THREE: T } = API;
  const R = () => window.__playRecord && window.__playRecord.tutorial;
  const card = $('tutCard');
  card.style.display = 'block';
  const angleTo = (a, b) => 2 * Math.acos(Math.min(1, Math.abs(a.dot(b)))) * 180 / Math.PI;
  let mark = 0;                                         // S.events index at the step start: only new events count
  const newEvents = () => S.events.slice(mark);

  const STEPS = [
    { title: 'Hold the phone like a hilt',
      text: 'Hold the phone upright in front of you, screen toward you, like the grip of a sword in the middle guard. ' +
            'Tap <b>Motion</b> (allow motion access if asked). The way you hold it then is your guard; tap ' +
            '<b>Neutral</b> any time to set it again.',
      enter: () => API.setOpp(false),
      done: () => API.MOB.on && !!API.MOB.q },
    { title: 'Turn the sword',
      text: '<b>Turning the phone turns the sword</b> (1.5x, so you can see the screen during a wind-up). Tilt the top ' +
            'back: the blade rises over your head. Tilt it forward: the blade comes down. Turn it left / right: the ' +
            'blade swings sideways. Twist it like a steering wheel to turn the edge. Try a big wind-up (45 deg or more).',
      enter: () => { API.setOpp(false); },
      done: () => angleTo(API.sword.quaternion, API.Q_NEUTRAL) > 45 },
    { title: 'Move your hands',
      text: '<b>One finger</b> dragged on the view moves your hands: <b>up = forward</b> (extend, thrust), down = back, ' +
            'left / right = sideways. The see-through <b>height slider</b> on the left edge (left thumb) raises or lowers them ' +
            'and stays where you leave it (two fingers up / down work too); they also rise by themselves as the ' +
            'blade goes up and back. Push your hands forward 20 cm, then <b>double-tap</b> to bring them back to the guard.',
      enter: () => { stepMem.maxOff = 0; },
      done: () => {
        const o = API.MOB.off ? API.MOB.off.length() : 0;
        stepMem.maxOff = Math.max(stepMem.maxOff || 0, o);
        return stepMem.maxOff >= 0.2 && o < 0.03;
      } },
    { title: 'Tune it to you',
      text: 'These are saved and are also in the <b>&#9776;</b> menu. Try a setting, then move to feel it.' +
        tune('mobRotGain', 'Turn multiplier', 'The phone must stay readable, so you cannot turn it 100 deg for a wind-up. ' +
          'At 1.5x a 60 deg turn gives 90 deg of sword. Higher: bigger cuts from small wrist turns, but less precise; 1.0: one to one.') +
        tune('mobScale', 'Finger distance scale', 'Half the screen width moves the hands about 40 cm (forward 50 cm) x this. ' +
          'Raise it if your thumb runs off the screen before you reach (thrusts fall short); lower it for finer control.') +
        tune('mobArm', 'Hands follow the blade', 'Nothing measures how high your hands are, so they rise with the blade ' +
          '(a wind-up lifts the arms, up to 45 cm). 0 = off (height only from the slider); higher = bigger arm swings.') +
        tune('oppDist', 'Target distance (m)', '1.55 m: you hit by extending the arms (drag forward a little). 1.8 m: lunge ' +
          'distance, you must drag well forward to reach. Shorter feels easier, longer is closer to real distance.') +
        tune('mobRelease', 'When you lift your finger', 'Stay: the hands stay where you left them (double-tap = back to ' +
          'the guard), good for holding a position. Glide back: they return to the guard, good for quick thrusts.'),
      enter: () => wireTunes(), manual: true,
      done: () => false },
    { title: 'Hit the post',
      text: 'Cut the training post: wind up (top back), then tilt the phone <b>forward quickly</b>. A cut needs speed ' +
            '(1 m/s at the tip); a <b>thrust</b> is a finger push forward with the point on the post. Too short? Drag ' +
            'forward first. Too fast for a real sword (over 12 m/s)? A ghost shows your real hand while the sword ' +
            'catches up.',
      enter: () => API.setOpp(false),
      done: () => newEvents().some((e) => e.type === 'hit' && e.target === 'post') },
    { title: 'Meet the blade',
      text: 'The opponent stands still in guard. Touch <b>its blade</b> with yours. A fast <b>sideways</b> knock is a ' +
            '<b>beat</b> (it knocks the blade aside); a slow touch is a bump. Blades are a <b>wall</b>: yours cannot pass ' +
            'through, go around the tip. Heavier, faster blades knock harder (1.4 kg swords).',
      enter: () => API.setOpp(true),
      done: () => newEvents().some((e) => e.type === 'parry') },
    { title: 'Hit the head',
      text: 'Only the <b>head</b> scores (the body blocks but does not count). Get past its blade (around it, or beat it ' +
            'aside first) and cut or thrust at the head.',
      enter: () => API.setOpp(true),
      done: () => newEvents().some((e) => e.type === 'hit' && e.target === 'opponent' && e.part === 'head') },
    { title: 'How an exchange is recorded',
      text: 'In <b>Record</b> you play <b>both</b> fencers, one <b>tempo</b> at a time. Watch this example (it plays by ' +
            'itself): ',
      enter: () => { R().on(); R().demo(); stepMem.seenEnd = false; },
      leave: () => R().off(),
      live: () => {
        const X = R().X, tp = (X.ex && X.ex.tempos || []).find((p) => X.playT >= p.t_start && X.playT <= p.t_end);
        const end = X.ex && X.ex.tempos.length ? Math.max(...X.ex.tempos.map((p) => p.t_end)) : 0;
        if (X.playT >= end - 0.05) stepMem.seenEnd = true;
        const k = tp ? tp.k : 0;
        return ['the exchange starts ...',
          '<b>Tempo 1 - you are blue (A).</b> Blue cuts at red\'s head (a Zornhau). Reaching the head is only a ' +
            '<b>provisional</b> hit: the other fencer still gets to answer.',
          '<b>Tempo 2 - the sides switch: you are red (B).</b> Blue\'s cut replays exactly as you recorded it. Red ' +
            'cuts into it (a <b>parry</b>: blue\'s cut is slowed and pushed aside) and thrusts at blue\'s face.',
          '<b>Tempo 3 - blue again.</b> Pushed aside, blue does not answer in time: red\'s thrust, replayed, ' +
            'lands - a <b>final</b> hit ends the exchange.'][Math.min(k, 3)];
      },
      done: () => stepMem.seenEnd },
    { title: 'Your turn: two tempos',
      text: 'Record one yourself (practice: nothing is saved). ',
      enter: () => {
        API.mobGuard();                                   // hands back in the guard: the start pose of tempo 1
        R().on(); R().start(); for (const id of ['mTempo', 'mEnd']) $(id).style.display = '';
      },
      leave: () => { R().off(); for (const id of ['mTempo', 'mEnd']) $(id).style.display = 'none'; },
      live: () => {
        const X = R().X, A = X.active === 'A' ? 'blue (A)' : 'red (B)';
        if (X.state === 'ready') {
          const st = $('rdStatus').textContent, m = st.match(/(\d+) cm, (\d+) deg off/);
          return `You are <b>${A}</b>. ` + (m ? `Match the cyan ghost (start pose): <b>${m[1]} cm, ${m[2]} deg off</b> - or ` +
            'press <b>Neutral</b>: the pose you hold now becomes the start pose and the countdown begins.' : 'Hold still: your tempo starts after the countdown.');
        }
        if (X.state === 'tempo' && X.k === 0) return 'You are <b>blue (A)</b>: <b>attack red\'s head</b>. Reaching it switches the sides.';
        if (X.state === 'tempo') return `You are <b>${A}</b>: the other fencer's action replays - <b>block it</b> (move your blade ` +
          'into it) and <b>hit back</b>. Or press End tempo to switch without a hit.';
        if (X.state === 'pause') return 'Switching sides ...';
        if (X.state === 'hit_choice') return 'You were hit by the replay: <b>Re-record</b> tries your defence again; End accepts it.';
        if (X.state === 'ended') return `Done: ${R().outcomeText(X.ex.outcome)}. That is the whole flow.`;
        return '';
      },
      done: () => { const X = R().X; return X.state === 'ended' && X.ex && X.ex.tempos.length >= 2; } },
    { title: 'You are ready',
      text: 'Now fence for real: <a href="/play-record-mobile">Record on the phone</a> (exchanges upload for training) ' +
            'or practise in the <a href="/play-sandbox-mobile">phone sandbox</a>. All play modes: <a href="/play">/play</a>.',
      done: () => false },
  ];
  // a copy of a phone-drawer control inside the card: it sets the real control (and fires its event: saved, applied)
  function tune(id, label, why) {
    const src = $(id);
    if (!src) return '';
    const ctl = src.tagName === 'SELECT'
      ? `<select data-for="${id}">${[...src.options].map((o) => `<option value="${o.value}">${o.textContent}</option>`).join('')}</select>`
      : `<input type="range" data-for="${id}" min="${src.min}" max="${src.max}" step="${src.step}">`;
    return `<div class="tune"><label>${label}: <b data-val="${id}"></b></label>${ctl}<div class="why">${why}</div></div>`;
  }
  function wireTunes() {
    for (const el of card.querySelectorAll('[data-for]')) {
      const src = $(el.dataset.for), out = card.querySelector(`[data-val="${el.dataset.for}"]`);
      const sync = () => { if (out) out.textContent = src.tagName === 'SELECT' ? '' : src.value; };
      el.value = src.value; sync();
      el.oninput = el.onchange = () => {
        src.value = el.value; src.dispatchEvent(new Event(src.tagName === 'SELECT' ? 'change' : 'input')); sync();
      };
    }
  }
  let i = 0, stepMem = {}, doneAt = null;
  function show() {
    const st = STEPS[i];
    $('tutStep').textContent = `${i + 1} / ${STEPS.length}`;
    $('tutTitle').textContent = st.title;
    $('tutText').innerHTML = st.text;
    $('tutLive').innerHTML = '';
    $('tutBack').disabled = i === 0;
    $('tutNext').textContent = i === STEPS.length - 1 ? 'Restart' : st.manual ? 'Next' : 'Skip';
    $('tutDots').innerHTML = STEPS.map((_, k) => `<span class="${k < i ? 'done' : k === i ? 'now' : ''}"></span>`).join('');
    card.classList.remove('ok');
  }
  function go(k) {
    const old = STEPS[i]; if (old && old.leave) old.leave();
    i = Math.max(0, Math.min(STEPS.length - 1, k)); stepMem = {}; doneAt = null; mark = S.events.length;
    show();                                             // first the card (its controls), then the step's setup
    if (STEPS[i].enter) STEPS[i].enter();
  }
  $('tutNext').onclick = () => go(i === STEPS.length - 1 ? 0 : i + 1);
  $('tutBack').onclick = () => go(i - 1);
  $('tutHide').onclick = () => card.classList.toggle('min');
  (function loop() {
    const st = STEPS[i], now = performance.now() / 1000;
    if (st.live) { const h = st.live(); if (h !== $('tutLive').dataset.h) { $('tutLive').innerHTML = h; $('tutLive').dataset.h = h; } }
    if (doneAt === null && st.done()) { doneAt = now; card.classList.add('ok'); $('tutNext').textContent = 'Next'; }
    if (doneAt !== null && now - doneAt > 1.6 && i < STEPS.length - 1) go(i + 1);   // a moment to see the tick
    requestAnimationFrame(loop);
  })();
  window.__playTutorial = { go, step: () => i, STEPS };
  go(0);
}

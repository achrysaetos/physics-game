// Life on the floor over minutes: does a downed zombie keep coming for the player like a hurt
// person would, or loop? Knocks zombies down (shotgun to the trunk, a light shove knockdown, pistol
// rounds to the thighs) and follows each for kMinutes on the floor, the player standing where it
// shot from. Per run it prints the activity timeline, and per minute:
//   still   share of time the body is still (mean body-point speed under kStill over 0.5 s)
//   move    mean body-point speed, cm/s: the effort it puts out
//   acts    activities started (floor activities, get-up attempts, crawls)
//   top     the most repeated activity and how often it started
// and over the run: how far it closed on the player in 60 s and in all, the share of seconds it
// closed by kProgress or more, the heading error of its travel, and the strongest peak of the
// autocorrelation of its effort (motion averaged over kEnvelope, so single strokes do not count) at
// lags of 6 to 60 s: a struggle on a fixed cycle shows as a peak.
// A hurt person writhes in the first seconds, tries to rise a few times further apart, and
// otherwise crawls at the player, resting as blood and strength run out, until it is there.
// usage: node test/floorlife.mjs [--timeline] [--trace] [runs per kind] [minutes]
//   --trace prints each second: activity, body yaw off the player (deg), tone, facing, gap (m)
import { makeWorld } from './world.mjs';
import { DT, EYE_HEIGHT, PISTOL_IMPULSE, SHOTGUN_IMPULSE } from '../src/core.js';
import { knockdownPlan, lightKnockdown, STAGES } from './getup.mjs';
import { loadCoreEnums } from './state.mjs';
import { tuneOverrides } from './tune.mjs';

const argv = process.argv.slice(2);
const flag = (name) => argv.includes(name) && argv.splice(argv.indexOf(name), 1);
const showTimeline = flag('--timeline'), showTrace = flag('--trace');
const [perKind = 8, kMinutes = 3] = argv.map(Number);
const kEvery = 4, kStill = 0.02, kProgress = 0.01, kEnvelope = 2, kThere = 1.3, kEarly = 20;
const { fields: SF, down: DOWN } = await loadCoreEnums();
const BODIES = ['torso', 'head', 'waist_lower', 'pelvis', 'shin_right', 'foot_right', 'shin_left', 'foot_left', 'lower_arm_right', 'hand_right', 'lower_arm_left', 'hand_left'];
const steps = (s) => Math.round(s / DT);
const fmt = (x, d = 0) => Number(x).toFixed(d);

// A fresh world per run, so a run is the same whatever ran before it (and test/scenefilm.mjs can film it).
let core, ids;
const aimAt = (name) => {
  const o = [0, 0, EYE_HEIGHT], t = core.bodyPos(core.bodyId(`z0_${name}`));
  return [o, t.map((v, k) => v - o[k])];
};

function activity() {
  const z = core.zombie(0), s = core.zombieState();
  if (z.brain === 'Fallen') return DOWN[s[SF.down]];
  if (z.brain === 'GettingUp') return STAGES[s[SF.stage]];
  return z.brain;
}

// Knock it down; returns false if it did not go down.
const KINDS = {
  shotgun(seed) {
    const p = knockdownPlan(seed);
    core.setPlayer(0, 0, 0);
    core.respawn(0, p.x, p.y, p.yaw);
    core.step(steps(p.walk));
    core.shoot(...aimAt(p.body), SHOTGUN_IMPULSE);
  },
  light(seed) {
    lightKnockdown(core, seed, 0);
  },
  legs(seed) {
    core.setPlayer(0, 0, 0);
    core.respawn(0, 4 + seed % 3, 0.3 * (seed % 2 ? 1 : -1), Math.PI);
    core.step(steps(1.5 + 0.13 * seed));
    for (let n = 0; n < 2; n++) {
      core.shoot(...aimAt((seed + n) % 2 ? 'thigh_left' : 'thigh_right'), PISTOL_IMPULSE);
      core.step(steps(0.5));
    }
    for (let i = 0; i < steps(3) && core.zombie(0).brain === 'Walk'; i++) core.step(1);
  },
};

async function follow(kind, seed) {
  core = await makeWorld(1);
  for (const { i, v } of tuneOverrides()) core.tune(i, v);
  ids = BODIES.map((n) => core.bodyId(`z0_${n}`));
  KINDS[kind](seed);
  if (core.zombie(0).brain === 'Walk') return null;
  const n = steps(60 * kMinutes) / kEvery;
  const speed = new Float64Array(n), acts = [];
  let prev = ids.map((id) => core.bodyPos(id)), last = null, getUps = 0;
  const gap = () => Math.hypot(core.zombie(0).x, core.zombie(0).y);
  const gaps = [gap()], where = [], free = [], dragging = [], held = [], trace = [];
  for (let i = 0; i < n; i++) {
    core.step(kEvery);
    const p = ids.map((id) => core.bodyPos(id));
    speed[i] = p.reduce((sum, q, b) => sum + Math.hypot(q[0] - prev[b][0], q[1] - prev[b][1], q[2] - prev[b][2]), 0) / p.length / (kEvery * DT);
    prev = p;
    const a = activity();
    if (a !== last) {
      acts.push({ a, t: i * kEvery * DT });
      last = a;
    }
    getUps = core.zombie(0).getUps;
    if ((i + 1) % Math.round(1 / (kEvery * DT)) === 0) {
      // A hand on the player's leg is at the player, however far its body lies behind the arm.
      held.push(core.zombieState()[SF.grip] > 0);
      free.push(gaps.at(-1) > kThere && !held.at(-1) && !['Agonal', 'Dead', ...STAGES].includes(a));
      dragging.push(a === 'Drag');
      const hd = core.bodyPos(core.bodyId('z0_head')), pv = core.bodyPos(core.bodyId('z0_pelvis'));
      const yawErr = Math.atan2(Math.sin(Math.atan2(hd[1] - pv[1], hd[0] - pv[0]) - Math.atan2(-pv[1], -pv[0])), Math.cos(Math.atan2(hd[1] - pv[1], hd[0] - pv[0]) - Math.atan2(-pv[1], -pv[0])));
      if (showTrace) trace.push(`${gaps.length} ${a} y${fmt((180 / Math.PI) * yawErr)} t${fmt(core.zombieState()[SF.tone], 2)} f${fmt(core.zombieState()[SF.facing], 1)} d${fmt(gap(), 2)}`);
      gaps.push(gap()), where.push([core.zombie(0).x, core.zombie(0).y]);
    }
  }
  // Each second it is short of the player, alive and not trying to stand (a get-up is judged by
  // test/getup.mjs): closing on it by kProgress or more; and each second it drags itself and moves
  // 2 cm or more, the heading error of that travel.
  let progress = 0, freeN = 0, headSum = 0, headN = 0;
  for (let k = 1; k < gaps.length; k++) {
    if (!free[k - 1]) continue;
    freeN++;
    if (gaps[k - 1] - gaps[k] >= kProgress) progress++;
    if (k >= 2 && dragging[k - 1]) {
      const [a, b] = [where[k - 2], where[k - 1]], dx = b[0] - a[0], dy = b[1] - a[1];
      if (Math.hypot(dx, dy) >= 0.02) {
        const want = Math.atan2(-a[1], -a[0]), got = Math.atan2(dy, dx);
        headSum += Math.abs(Math.atan2(Math.sin(got - want), Math.cos(got - want)));
        headN++;
      }
    }
  }
  const closed = (s) => gaps[0] - gaps[Math.min(s, gaps.length - 1)];
  const perMin = steps(60) / kEvery, win = Math.round(0.5 / (kEvery * DT));
  const minutes = [];
  for (let m = 0; m < kMinutes; m++) {
    const sl = speed.subarray(m * perMin, (m + 1) * perMin);
    let still = 0, wins = 0;
    for (let k = 0; k + win <= sl.length; k += win) {
      wins++;
      if (sl.subarray(k, k + win).reduce((a, b) => a + b, 0) / win < kStill) still++;
    }
    const started = acts.filter((e) => e.t >= 60 * m && e.t < 60 * (m + 1) && e.a !== 'Walk');
    const counts = {};
    for (const e of started) counts[e.a] = (counts[e.a] ?? 0) + 1;
    const top = Object.entries(counts).sort((x, y) => y[1] - x[1])[0] ?? ['-', 0];
    const g0 = gaps[Math.min(60 * m, gaps.length - 1)], g1 = gaps[Math.min(60 * (m + 1), gaps.length - 1)];
    const going = g0 - g1 >= 0.3 || g1 <= kThere || held.slice(60 * m, 60 * (m + 1)).some(Boolean);
    minutes.push({ still: still / wins, move: (100 * sl.reduce((a, b) => a + b, 0)) / sl.length, acts: started.length, top, going });
  }
  // Effort over kEnvelope s windows at 10 Hz, after the first kEarly s, its autocorrelation at 6 to 60 s.
  const ds = Math.round(kEnvelope / (kEvery * DT)), hop = Math.round(0.1 / (kEvery * DT)), from = Math.round(kEarly / (kEvery * DT));
  const x = [];
  for (let k = from; k + ds <= n; k += hop) x.push(speed.subarray(k, k + ds).reduce((a, b) => a + b, 0) / ds);
  const mean = x.reduce((a, b) => a + b, 0) / x.length, v = x.map((y) => y - mean), var0 = v.reduce((a, b) => a + b * b, 0);
  let peak = 0, peakLag = 0;
  for (let lag = 60; lag <= 600 && lag < v.length / 2; lag++) {
    let c = 0;
    for (let k = 0; k + lag < v.length; k++) c += v[k] * v[k + lag];
    c /= var0 || 1;
    if (c > peak) peak = c, peakLag = lag / 10;
  }
  const there = gaps.findIndex((g) => g <= kThere);
  return { trace, kind, seed, acts, minutes, peak, peakLag, getUps, end: activity(), start: gaps[0], there: there < 0 ? Infinity : there, closed60: closed(60), closedAll: closed(gaps.length - 1), progress: freeN ? progress / freeN : 1, freeN, heading: headN ? (180 / Math.PI) * headSum / headN : 0 };
}

const runs = [];
for (const kind of Object.keys(KINDS)) {
  for (let seed = 1; runs.filter((r) => r.kind === kind).length < perKind && seed < 50; seed++) {
    const r = await follow(kind, seed);
    if (r) runs.push(r);
  }
}

for (const r of runs) {
  const tries = r.acts.filter((e) => e.a === 'Track' || e.a === 'Kneel').length;
  console.log(`${r.kind} ${r.seed}: ${r.minutes.map((m, k) => `min ${k + 1} still ${fmt(100 * m.still)}% move ${fmt(m.move, 1)} cm/s acts ${m.acts} top ${m.top[0]} x${m.top[1]}`).join(' | ')} | get-up tries ${tries}, stood ${r.getUps} | motion period peak ${fmt(r.peak, 2)} at ${fmt(r.peakLag, 1)} s | ends ${r.end}`);
  console.log(`  from ${fmt(r.start, 1)} m: closed ${fmt(100 * r.closed60)} cm in 60 s, ${fmt(100 * r.closedAll)} cm in ${kMinutes} min${r.there < Infinity ? `, at the player at ${r.there} s` : ''}; closing in ${fmt(100 * r.progress)}% of ${r.freeN} s on the way; heading error ${fmt(r.heading)} deg`);
  if (showTrace) console.log(`  ${r.trace.join(', ')}`);
  if (showTimeline) console.log(`  ${r.acts.map((e) => `${fmt(e.t)} ${e.a}`).join(', ')}`);
}

const results = [];
const check = (name, ok, detail) => {
  results.push(ok);
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}  ${detail}`);
};
const lateShare = (r, names) => {
  let t = 0;
  r.acts.forEach((e, k) => {
    const end = r.acts[k + 1]?.t ?? 60 * kMinutes;
    if (names.includes(e.a)) t += Math.max(0, end - Math.max(e.t, kEarly));
  });
  return t / (60 * kMinutes - kEarly);
};
const pace = (r) => Math.min(r.start - kThere, 1);
check('it crawls at the player', runs.every((r) => r.closed60 >= 0.5 * pace(r) || r.there <= 60),
  `closed in 60 s ${runs.map((r) => `${r.kind[0]}${r.seed} ${fmt(100 * r.closed60)}`).join(', ')} cm (need half of min(1 m, the way there))`);
// Where a run ends up turns on chaotic contact (a roll that goes over or not, a get-up that throws it
// clear), so this one is a share of the runs: 4 of 19 at the base commit, 14 of 19 after r14.
const arrived = runs.filter((r) => r.there < Infinity || r.closedAll >= Math.min(r.start - kThere, 2));
check('it gets there or keeps closing', arrived.length >= (2 / 3) * runs.length,
  `${arrived.length} of ${runs.length} reached the player or closed 2 m in ${kMinutes} min (need 2 in 3): ${runs.map((r) => `${r.kind[0]}${r.seed} ${r.there < Infinity ? `there at ${r.there} s` : `${fmt(100 * r.closedAll)} cm`}`).join(', ')}`);
check('it is getting closer most of the time', runs.every((r) => r.freeN < 20 || r.progress >= 0.5),
  `seconds closing ${runs.map((r) => `${fmt(100 * r.progress)}%`).join('/')} (need >= 50%)`);
check('it heads for the player', runs.every((r) => r.heading <= 45), `heading error ${runs.map((r) => fmt(r.heading)).join('/')} deg (need <= 45)`);
check('writhing belongs to the first seconds', runs.every((r) => lateShare(r, ['Writhe', 'Curl', 'Strain']) <= 0.1),
  `share of time writhing, curled or straining after ${kEarly} s ${runs.map((r) => `${fmt(100 * lateShare(r, ['Writhe', 'Curl', 'Strain']))}%`).join('/')} (need <= 10%)`);
check('no loop going nowhere', runs.every((r) => r.minutes.slice(1).every((m) => m.going || m.top[1] <= 3)),
  `most starts of one activity in a minute after the first that neither closed 30 cm nor was at the player (or on its leg): ${runs.map((r) => Math.max(0, ...r.minutes.slice(1).map((m) => (m.going ? 0 : m.top[1])))).join('/')} (need <= 3)`);
check('get-up tries are few', runs.every((r) => r.acts.filter((e) => e.a === 'Track' || e.a === 'Kneel').length <= 3),
  `tries per run ${runs.map((r) => r.acts.filter((e) => e.a === 'Track' || e.a === 'Kneel').length).join('/')} (need <= 3)`);
check('no fixed cycle', runs.every((r) => r.peak < 0.3), `strongest effort autocorrelation at 6-60 s lag per run ${runs.map((r) => fmt(r.peak, 2)).join('/')} (need < 0.3)`);
process.exit(results.every(Boolean) ? 0 : 1);

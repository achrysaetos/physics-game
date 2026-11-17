// Measures each pain reflex against an unshot twin in the same deterministic world, so every number
// is the reaction alone. Prints one line per check; exits nonzero if any fails.
import { makeWorld } from './world.mjs';
import { DT, EYE_HEIGHT, PISTOL_IMPULSE, SHOTGUN_IMPULSE } from '../src/core.js';
import { knockdownPlan, lightKnockdown } from './getup.mjs';
import { loadCoreEnums } from './state.mjs';
import { tuneOverrides } from './tune.mjs';

const fmt = (x, d = 0) => Number(x).toFixed(d);
const steps = (s) => Math.round(s / DT);
const results = [];
const check = (name, ok, detail) => {
  results.push(ok);
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}  ${detail}`);
};
const sub = (a, b) => a.map((v, k) => v - b[k]);
const dist = (a, b) => Math.hypot(...sub(a, b));

async function world(n) {
  const core = await makeWorld(n);
  for (const { i, v } of tuneOverrides()) core.tune(i, v);
  return core;
}

async function scene(x = 5) {
  const core = await world(1);
  core.respawn(0, x, 0.3, Math.PI);
  core.step(steps(1.5));
  return core;
}

function body(core, name) {
  const id = core.bodyId(`z0_${name}`);
  const info = core.geomInfo(), stride = info.length / core.ngeom;
  let g = 0;
  while (info[stride * g + 8] !== id) g++;
  return { id, g };
}

// World pose of a body, read through one of its geoms (rigidly attached, so a fixed offset).
function frame(core, g) {
  const p = core.pose().slice(7 * g, 7 * g + 7);
  const [w, x, y, z] = [p[3], p[4], p[5], p[6]];
  const R = [
    [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
  ];
  return { o: [p[0], p[1], p[2]], R };
}
const toLocal = (f, p) => { const r = sub(p, f.o); return [0, 1, 2].map((j) => f.R[0][j] * r[0] + f.R[1][j] * r[1] + f.R[2][j] * r[2]); };
const toWorld = (f, l) => [0, 1, 2].map((i) => f.o[i] + f.R[i][0] * l[0] + f.R[i][1] * l[1] + f.R[i][2] * l[2]);

function shoot(core, name, child, impulse) {
  const pos = (n) => core.bodyPos(core.bodyId(`z0_${n}`));
  const a = pos(name), b = child ? pos(child) : a;
  const o = [0, 0, EYE_HEIGHT];
  core.shoot(o, sub(a.map((v, k) => (v + b[k]) / 2), o), impulse);
  const h = core.lastHit();
  const { g } = body(core, name);
  return { hitBody: h.body === core.bodyId(`z0_${name}`), local: toLocal(frame(core, g), h.point), g, flags: h.flags };
}

const part = (core, n) => core.bodyPos(core.bodyId(`z0_${n}`));
const trunkFlexDeg = (core) => {
  const v = sub(part(core, 'head'), part(core, 'pelvis'));
  return (Math.atan2(Math.hypot(v[0], v[1]), v[2]) * 180) / Math.PI;
};
const handGap = (core, w) => {
  const p = toWorld(frame(core, w.g), w.local);
  return Math.min(dist(part(core, 'hand_right'), p), dist(part(core, 'hand_left'), p));
};
// The chest's axes from its joints: across the shoulders, up the spine, and forward.
const norm = (v) => v.map((x) => x / Math.hypot(...v));
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
function chest(core) {
  const left = norm(sub(part(core, 'upper_arm_left'), part(core, 'upper_arm_right')));
  const up = norm(sub(part(core, 'torso'), part(core, 'waist_lower')));
  return { left, up, fwd: norm(cross(left, up)) };
}
// Head pitched down on the neck, deg: the head's forward axis (its sphere's frame is the body's)
// against the chest's, whatever the trunk does.
const neckFlexDeg = (core) => {
  const R = frame(core, body(core, 'head').g).R, c = chest(core);
  const hx = [R[0][0], R[1][0], R[2][0]];
  return (Math.atan2(-dot(hx, c.up), dot(hx, c.fwd)) * 180) / Math.PI;
};
const chestYawDeg = (core) => {
  const f = chest(core).fwd;
  return (Math.atan2(f[1], f[0]) * 180) / Math.PI;
};
const range = (core) => Math.hypot(core.zombie(0).x, core.zombie(0).y);

// Twin worlds, one shot; calls probe(shot, base, t) every step for `seconds`.
async function twin(name, child, impulse, seconds, probe, x) {
  const [base, shot] = [await scene(x), await scene(x)];
  const w = shoot(shot, name, child, impulse);
  for (let i = 1; i <= steps(seconds); i++) {
    base.step(1);
    shot.step(1);
    probe(shot, base, i * DT, w);
  }
  return w;
}

// Twin worlds respawned and shot at n points 50 ms apart through the gait cycle, since what one
// stride does after a hit is chaotic; returns run(shot, base) for each.
async function phases(n, x, run) {
  const [base, shot] = [await world(1), await world(1)];
  const out = [];
  for (let k = 0; k < n; k++) {
    for (const core of [base, shot]) {
      core.respawn(0, x, 0.3, Math.PI);
      core.step(steps(1.5 + 0.05 * k));
    }
    out.push(run(shot, base));
  }
  return out;
}
const median = (v) => [...v].sort((a, b) => a - b)[v.length >> 1];
const HAND_RADIUS = 0.04;
const at = (t, s) => Math.abs(t - s) < DT / 2;

console.log('reflex                                    measured');

{
  let duck = 0, gap0 = 0, guard = 1, nod = 0;
  await twin('torso', 'waist_lower', PISTOL_IMPULSE, 0.12, (s, b, t) => {
    if (at(t, 0.1)) {
      nod = neckFlexDeg(s) - neckFlexDeg(b);
      duck = 100 * (part(b, 'head')[2] - part(s, 'head')[2]);
      guard = Math.min(dist(part(s, 'hand_right'), part(s, 'head')), dist(part(s, 'hand_left'), part(s, 'head')));
      gap0 = Math.min(dist(part(b, 'hand_right'), part(b, 'head')), dist(part(b, 'hand_left'), part(b, 'head')));
    }
  });
  check('startle within 100 ms', duck >= 3 && guard < gap0 - 0.05, `head ${fmt(duck, 1)} cm lower than the unshot twin at 0.1 s; nearest hand ${fmt(100 * guard)} cm from the head (unshot ${fmt(100 * gap0)} cm)`);
  check('startle: the neck ducks the head', nod >= 10, `head pitched ${fmt(nod)} deg further down on the neck than the unshot twin at 0.1 s`);
}

for (const [label, name, child] of [['gut', 'waist_lower', null], ['chest', 'torso', 'waist_lower']]) {
  let gap4 = 0, gap5 = 0, gap15 = 0, flex = 0, back = 0, baseGap = 0;
  const lifts = { s: 0, b: 0 };
  const w = await twin(name, child, PISTOL_IMPULSE, 1.5, (s, b, t, w) => {
    if (at(t, 0.4)) { gap4 = handGap(s, w); baseGap = handGap(b, w); }
    if (at(t, 0.5)) gap5 = handGap(s, w);
    if (at(t, 1.5)) gap15 = handGap(s, w);
    if (t > 0.3) flex = Math.max(flex, trunkFlexDeg(s) - trunkFlexDeg(b));
    if (at(t, 1.0)) back = 100 * (range(s) - range(b));
  });
  // A hand center sits 4 cm off the skin, and the humanoid's shoulders stop the hands about 8 cm
  // either side of the midline, so 11 cm from a midline entry point is a hand on the wound.
  check(`pistol ${label}: hand on the wound`, w.hitBody && gap4 < 0.13 && gap15 < 0.13, `nearest hand ${fmt(100 * gap4)} cm from the wound at 0.4 s, ${fmt(100 * gap15)} cm at 1.5 s (unshot twin ${fmt(100 * baseGap)} cm)`);
  check(`pistol ${label}: palm grips the wound`, w.hitBody && gap5 - HAND_RADIUS <= 0.04, `palm ${fmt(100 * (gap5 - HAND_RADIUS), 1)} cm from the entry point at 0.5 s (need <= 4)`);
  check(`pistol ${label}: doubles over`, flex >= 10, `trunk up to ${fmt(flex)} deg further from vertical than the unshot twin`);
  check(`pistol ${label}: stumbles back`, back >= 10, `${fmt(back)} cm further from the shooter than the unshot twin at 1.0 s`);
}

{
  let dip = 0;
  const w = await twin('thigh_left', 'shin_left', PISTOL_IMPULSE, 0.5, (s, b) => {
    dip = Math.max(dip, 100 * (part(b, 'pelvis')[2] - part(s, 'pelvis')[2]));
  }, 8);
  const runs = await phases(24, 8, (shot, base) => {
    shoot(shot, 'thigh_left', 'shin_left', PISTOL_IMPULSE);
    const r0 = [range(base), range(shot)];
    let fell = false;
    for (let i = 0; i < steps(6); i++) {
      base.step(1);
      shot.step(1);
      fell ||= shot.zombie(0).brain !== 'Walk';
    }
    return { fell, ratio: (r0[1] - range(shot)) / (r0[0] - range(base)) };
  });
  const falls = runs.filter((r) => r.fell).length, ratio = median(runs.map((r) => r.ratio));
  check('pistol thigh: knee buckles', w.hitBody && dip >= 3, `pelvis up to ${fmt(dip, 1)} cm lower than the unshot twin in 0.5 s`);
  // Over 48 phases on r13 it closed 0.26 to 0.40 of the twin's distance, and 0.84 with the hurt leg
  // not spared; a single round to the thigh fell 0 to 3% of the time on r11 to r13.
  check('pistol thigh: limps slower', falls <= runs.length / 6 && ratio < 0.6,
    `closed a median ${fmt(ratio, 2)} of the unshot twin's distance in 6 s (need < 0.6), fell in ${falls} of ${runs.length} gait phases (need <= 1 in 6)`);
}

{
  const core = await scene(6);
  let downAt = -1;
  for (let n = 0; n < 2; n++) {
    shoot(core, 'thigh_left', 'shin_left', PISTOL_IMPULSE);
    core.step(steps(0.5));
  }
  for (let i = 1; i <= steps(2.5) && downAt < 0; i++) {
    core.step(1);
    if (core.zombie(0).brain !== 'Walk') downAt = 0.5 + i * DT;
  }
  check('two rounds in one thigh put it down', downAt > 0, `leg strength ${fmt(core.zombie(0).strength.legL, 2)}, down ${fmt(downAt, 2)} s after the second round`);
}

{
  let hang = 0;
  const w = await twin('upper_arm_right', 'lower_arm_right', PISTOL_IMPULSE, 1.0, (s, b, t) => {
    if (at(t, 1.0)) hang = 100 * (part(b, 'hand_right')[2] - part(s, 'hand_right')[2]);
  });
  let gap = 0;
  await twin('upper_arm_right', 'lower_arm_right', PISTOL_IMPULSE, 1.0, (s, b, t, w) => { if (at(t, 1.0)) gap = dist(part(s, 'hand_left'), toWorld(frame(s, w.g), w.local)); });
  check('pistol arm: arm hangs', w.hitBody && hang >= 25, `right hand ${fmt(hang)} cm lower than the unshot twin at 1 s`);
  check('pistol arm: the other hand covers it', gap <= 0.06, `left hand ${fmt(100 * gap)} cm from the wound at 1 s (need <= 6)`);
}

{
  const core = await scene(3);
  const w = shoot(core, 'torso', 'waist_lower', SHOTGUN_IMPULSE);
  let fellAt = -1, moved = 0, gapDown = 1, prev = null;
  const brains = [];
  for (let i = 1; i <= steps(10); i++) {
    core.step(1);
    const t = i * DT, z = core.zombie(0);
    if (fellAt < 0 && z.brain === 'Fallen') fellAt = t;
    if (t > 0.8 && t < 3 && z.brain === 'Fallen') {
      const k = [...part(core, 'shin_left'), ...part(core, 'shin_right')];
      if (prev) moved += Math.hypot(...sub(k, prev));
      prev = k;
    } else {
      prev = null;
      gapDown = Math.min(gapDown, handGap(core, w));
    }
    if ([1, 3, 6, 10].some((s) => at(t, s))) brains.push(`${fmt(t)}s ${z.brain}`);
  }
  check('shotgun chest: legs give out', fellAt >= 0 && fellAt < 0.1, `down at ${fmt(fellAt, 3)} s`);
  check('shotgun chest: writhes and clutches on the ground', moved > 0.5 && gapDown < 0.12, `shins travelled ${fmt(100 * moved)} cm lying down from 0.8 to 3 s, nearest hand ${fmt(100 * gapDown)} cm from the wound; ${brains.join(', ')}`);
}

{
  const core = await scene(5);
  const pz = [];
  core.shoot([0, 0, EYE_HEIGHT], sub(part(core, 'head'), [0, 0, EYE_HEIGHT]), PISTOL_IMPULSE);
  for (let i = 1; i <= steps(2.5); i++) {
    core.step(1);
    if ([0.1, 0.25, 0.6, 1.2, 2.5].some((s) => at(i * DT, s))) pz.push(part(core, 'pelvis')[2]);
  }
  const ok = core.zombie(0).brain === 'Dead' && pz[1] > 0.7 && pz[4] < 0.35;
  check('death: agonal, then limp', ok, `pelvis height ${pz.map((v) => fmt(v, 2)).join(' / ')} m at 0.1 / 0.25 / 0.6 / 1.2 / 2.5 s`);
}

{
  const runs = await phases(12, 9, (shot, base) => {
    const r0 = [range(base), range(shot)];
    for (let n = 0; n < 3; n++) {
      shoot(shot, 'waist_lower', null, PISTOL_IMPULSE);
      base.step(steps(0.8));
      shot.step(steps(0.8));
    }
    base.step(steps(5));
    shot.step(steps(5));
    const z = shot.zombie(0);
    return { down: z.brain !== 'Walk', ratio: z.brain !== 'Walk' ? 0 : (r0[1] - range(shot)) / (r0[0] - range(base)), tone: z.tone };
  });
  // 0.54 to 0.57 over 12 phases on r13; 0.78 when pain takes nothing from it (kDrain 0).
  const ratio = median(runs.map((r) => r.ratio));
  check('wounds accumulate', ratio < 0.6, `three gut shots: closed a median ${fmt(ratio, 2)} of the unshot twin's distance in 7.4 s over ${runs.length} gait phases (need < 0.6; down counts 0), down in ${runs.filter((r) => r.down).length}, tone ${fmt(runs[0].tone, 2)}`);
}

{
  // The game fires a shotgun as nine pellets; the Node tests fire it as one ray of the same momentum.
  const [one, nine] = [await scene(3), await scene(3)];
  shoot(one, 'torso', 'waist_lower', SHOTGUN_IMPULSE);
  for (let k = 0; k < 9; k++) shoot(nine, 'torso', 'waist_lower', SHOTGUN_IMPULSE / 9);
  const s0 = [one.zombie(0).strength.torso, nine.zombie(0).strength.torso];
  one.step(steps(4));
  nine.step(steps(4));
  const z = [one.zombie(0), nine.zombie(0)];
  check('nine pellets hurt like one blast', Math.abs(s0[0] - s0[1]) < 1e-3 && z[0].brain === z[1].brain && Math.abs(z[0].tone - z[1].tone) < 0.01,
    `torso strength ${fmt(s0[0], 3)} vs ${fmt(s0[1], 3)}, after 4 s ${z[0].brain} vs ${z[1].brain}, tone ${fmt(z[0].tone, 2)} vs ${fmt(z[1].tone, 2)}`);
}

{
  // A round off the midline turns the chest, struck side back. Whatever turn any chest hit brings
  // (a hand crossing to the wound) is the same for both sides, so the left and right hits are
  // compared with each other: half their difference is the turn that follows the side struck.
  const yaws = [];
  for (const side of [1, -1]) {
    const [base, shot] = [await scene(5), await scene(5)];
    const { left, up } = chest(shot);
    const c = part(shot, 'torso');
    const target = [0, 1, 2].map((i) => c[i] + 0.08 * side * left[i] - 0.08 * up[i]);
    const o = [0, 0, EYE_HEIGHT];
    shot.shoot(o, sub(target, o), PISTOL_IMPULSE);
    const yaw = [];
    for (let i = 1; i <= steps(0.6); i++) {
      base.step(1);
      shot.step(1);
      yaw.push(((chestYawDeg(shot) - chestYawDeg(base) + 540) % 360) - 180);
    }
    yaws.push(yaw);
  }
  const turn = yaws[0].map((l, i) => (l - yaws[1][i]) / 2);
  const most = Math.max(...turn), when = (turn.indexOf(most) + 1) * DT;
  check('stumble twists toward the hit side', most >= 8, `chest turned up to ${fmt(most)} deg further, struck side back, than for a hit on the other side, at ${fmt(when, 2)} s (need >= 8)`);
}

{
  // Lying hurt, the legs thrash without a beat. The foot-to-hip distance's autocorrelation is
  // averaged over both legs of eight knockdowns: a rhythm adds up at its period, chance peaks cancel.
  const lags = [steps(0.3), steps(1.2)];
  const sum = new Array(lags[1] + 1).fill(0);
  let count = 0, lying = 0;
  for (const x0 of [3, 3.2, 3.4, 3.6, 3.8, 4, 4.2, 4.4]) {
    const core = await scene(x0);
    shoot(core, 'torso', 'waist_lower', SHOTGUN_IMPULSE);
    const legs = [[], []];
    for (let i = 1; i <= steps(3.2); i++) {
      core.step(1);
      if (i * DT < 0.5 || core.zombie(0).brain !== 'Fallen') continue;
      const p = part(core, 'pelvis');
      legs.forEach((sig, k) => sig.push(dist(part(core, ['foot_left', 'foot_right'][k]), p)));
    }
    lying += legs[0].length * DT;
    for (const sig of legs) {
      if (sig.length < lags[1] + steps(0.6)) continue;
      // Rates over 50 ms, so the slow settling as the pain fades is not mistaken for a rhythm.
      const rate = sig.slice(steps(0.05)).map((v, i) => v - sig[i]);
      const mean = rate.reduce((a, b) => a + b, 0) / rate.length;
      const x = rate.map((v) => v - mean);
      for (let lag = 0; lag <= lags[1]; lag++) {
        let num = 0, a = 0, b = 0;
        for (let i = 0; i + lag < x.length; i++) { num += x[i] * x[i + lag]; a += x[i] * x[i]; b += x[i + lag] * x[i + lag]; }
        sum[lag] += num / Math.sqrt(a * b);
      }
      count++;
    }
  }
  // A beat shows as a peak after the correlation has first died away; before that it is only the
  // limbs' own sluggishness.
  let start = 1;
  while (start < lags[1] && sum[start] > 0) start++;
  let peak = -1, at = 0;
  for (let lag = Math.max(start, lags[0]); lag < lags[1]; lag++) {
    const r = sum[lag] / count;
    if (r > peak && sum[lag] >= sum[lag - 1] && sum[lag] >= sum[lag + 1]) { peak = r; at = lag * DT; }
  }
  check('writhing has no steady beat', count >= 6 && peak < 0.2, `strongest peak of the mean autocorrelation of foot-to-hip speed ${fmt(peak, 2)} at ${fmt(at, 2)} s lag (0.3 to 1.2 s), ${count} legs, ${fmt(lying / 8, 1)} s lying each (need < 0.2)`);
}

{
  // Two rounds or more to one leg: it goes down onto that knee and stays there a while, or hops.
  const cases = [];
  for (const [leg, child, n, impulse] of [['thigh_left', 'shin_left', 2, 1], ['thigh_right', 'shin_right', 2, 1], ['shin_left', null, 2, 1.5],
    ['shin_right', null, 2, 1.5], ['thigh_left', 'shin_left', 1, 2], ['thigh_right', 'shin_right', 1, 2], ['thigh_left', 'shin_left', 3, 1], ['shin_left', null, 1, 2]]) {
    cases.push(...await phases(6, 6, (core) => {
      for (let k = 0; k < n; k++) {
        shoot(core, leg, child, impulse * PISTOL_IMPULSE);
        core.step(steps(0.3));
      }
      let kneel = 0, best = 0;
      for (let i = 1; i <= steps(5); i++) {
        core.step(1);
        const knees = ['shin_left', 'shin_right'].map((b) => part(core, b)[2]);
        const pelvis = part(core, 'pelvis')[2];
        const down = Math.min(...knees) < 0.15 && Math.max(...knees) > 0.3 && pelvis > 0.45;
        kneel = down ? kneel + DT : 0;
        best = Math.max(best, kneel);
      }
      return best;
    }));
  }
  const held = cases.filter((t) => t >= 1).length;
  // r12's one pass in 8 was a lucky phase: dwopt legshot over 6 phases holds 0 of 48 on r12 and r13.
  check('a leg shot drops it to one knee', held >= cases.length / 8,
    `on one knee for >= 1 s in ${held} of ${cases.length} leg-shot cases, 8 shots from 6 gait phases (need 1 in 8); longest ${fmt(Math.max(...cases), 1)} s, >= 0.5 s in ${cases.filter((t) => t >= 0.5).length}`);
}

// Wounds bleed, and the blood lost takes the muscles, then the mind, then the life.
const { fields: SFX, down: DOWN } = await loadCoreEnums();
const state = (core) => {
  const s = core.zombieState();
  return { blood: s[SFX.blood], bleed: s[SFX.bleed], aware: s[SFX.aware], down: s[SFX.down] >= 0 ? DOWN[s[SFX.down]] : null, grip: s[SFX.grip], severe: s[SFX.severe], facing: s[SFX.facing], tone: s[SFX.tone] };
};
// Height of the shoulders off the floor: the chest body's frame sits at the shoulder line.
const chestZ = (core) => part(core, 'torso')[2];
// Head turned left on the neck, deg, against the chest.
const neckTurnDeg = (core) => {
  const R = frame(core, body(core, 'head').g).R, c = chest(core);
  const hx = [R[0][0], R[1][0], R[2][0]];
  return (Math.atan2(dot(hx, c.left), dot(hx, c.fwd)) * 180) / Math.PI;
};
// Every body of the zombie, for how much it moves.
const BODIES = ['torso', 'head', 'waist_lower', 'pelvis', 'thigh_right', 'shin_right', 'foot_right', 'thigh_left', 'shin_left', 'foot_left',
  'upper_arm_right', 'lower_arm_right', 'hand_right', 'upper_arm_left', 'lower_arm_left', 'hand_left'];
const bodies = (core) => BODIES.map((n) => part(core, n));
const motion = (a, b) => a.reduce((sum, p, k) => sum + dist(p, b[k]), 0) / a.length;

{
  // An untreated shotgun blast to the chest, the player standing off.
  const core = await scene(3);
  shoot(core, 'torso', 'waist_lower', SHOTGUN_IMPULSE);
  let outAt = -1, deadAt = -1, bloodAtDeath = 0, tone20 = 0, toneLate = 1, prev = null, prevT = 0;
  const agonal = { pitch: [], move: [], turn: [] };
  let stillAfter = 0;
  for (let i = 1; i <= steps(320); i++) {
    core.step(1);
    const t = i * DT, z = core.zombie(0), st = state(core);
    if (at(t, 20)) tone20 = st.tone;
    if (at(t, 100)) toneLate = st.tone;
    if (outAt < 0 && st.aware <= 0) outAt = t;
    if (deadAt < 0 && z.brain === 'Dead') { deadAt = t; bloodAtDeath = st.blood; }
    if (st.down === 'Agonal' && i % 4 === 0) {
      agonal.pitch.push([t, neckFlexDeg(core)]);
      agonal.turn.push([t, neckTurnDeg(core)]);
    }
    if (i % steps(1) === 0) {
      const b = bodies(core);
      if (prev && st.down === 'Agonal') agonal.move.push([t, motion(b, prev)]);
      if (prev && deadAt > 0 && t > deadAt + 3) stillAfter = Math.max(stillAfter, motion(b, prev));
      prev = b;
      prevT = t;
    }
    if (deadAt > 0 && t > deadAt + 8) break;
  }
  check('chest blast bleeds out in minutes', deadAt >= 120 && deadAt <= 300 && Math.abs(bloodAtDeath - 0.5) < 0.01,
    `unconscious at ${fmt(outAt)} s, dead at ${fmt(deadAt)} s having lost ${fmt(100 * bloodAtDeath)}% of its blood (need death in 120 to 300 s)`);
  check('blood loss takes the strength, then the mind', toneLate < 0.8 * tone20 && outAt > 0 && outAt < deadAt,
    `muscle tone ${fmt(tone20, 2)} at 20 s, ${fmt(toneLate, 2)} at 100 s; out at ${fmt(outAt)} s, before death at ${fmt(deadAt)} s`);
  // Gasps: the head jerking back on the neck, 10 deg or more below its pitch of the half second
  // before, during the agony.
  const gasps = [];
  const P = agonal.pitch, back = Math.round(0.5 / (4 * DT));
  for (let k = back; k < P.length; k++) {
    const base = Math.max(...P.slice(k - back, k).map((l) => l[1]));
    if (base - P[k][1] >= 10 && (!gasps.length || P[k][0] - gasps[gasps.length - 1] > 1)) gasps.push(P[k][0]);
  }
  const gaps = gasps.slice(1).map((t, k) => t - gasps[k]);
  const half = Math.floor(gaps.length / 2);
  const mean = (a) => a.reduce((x, y) => x + y, 0) / Math.max(1, a.length);
  const early = mean(gaps.slice(0, half)), late = mean(gaps.slice(half));
  const M = agonal.move, third = Math.floor(M.length / 3);
  const moveEarly = mean(M.slice(0, third).map((m) => m[1])), moveLate = mean(M.slice(-third).map((m) => m[1]));
  // A fixed gaze: the head lolls once as the neck goes slack (the first second), then it does not
  // turn to look; no later second of the agony turns it more than a few degrees.
  const T = agonal.turn, win = Math.round(1 / (4 * DT));
  let turnSpread = 0;
  for (let k = win; k + win < T.length; k += win) {
    const w = T.slice(k, k + win).map((v) => v[1]);
    turnSpread = Math.max(turnSpread, Math.max(...w) - Math.min(...w));
  }
  console.log(`INFO  head turn on the neck through the agony: ${T.filter((_, k) => k % (10 * win) === 0).map((v) => `${fmt(v[0])}s ${fmt(v[1])}`).join(', ')} deg`);
  check('dying: the gasps slow and the body weakens', gaps.length >= 4 && late > 1.4 * early && moveLate < 0.6 * moveEarly,
    `${gasps.length} gasps in the agony, ${fmt(early, 1)} s apart early and ${fmt(late, 1)} s apart late; bodies moved ${fmt(100 * moveEarly, 1)} cm/s early, ${fmt(100 * moveLate, 1)} cm/s late`);
  check('dying: the gaze stays fixed, then all is still', turnSpread < 10 && stillAfter < 0.005,
    `after the first second the head turns at most ${fmt(turnSpread)} deg on the neck in any second of the agony (need < 10); after death bodies move at most ${fmt(1000 * stillAfter, 1)} mm/s (need < 5)`);
}

// Dead, a body drains by its own weight: a round fired down through the chest of a corpse on the
// floor opens it below the heart as well as on top, and it drains, slower by the minute; buckshot
// that stops in the chest opens it only on top, above the heart, and adds nothing. Each against the
// same corpse with only the head wound that killed it.
{
  const corpse = async (shot) => {
    const core = await scene(4);
    shoot(core, 'head', null, PISTOL_IMPULSE);
    core.step(steps(6));
    const p = part(core, 'torso');
    let hitTorso = true;
    for (const [impulse, n] of shot) {
      for (let k = 0; k < n; k++) {
        core.shoot([p[0], p[1], p[2] + 1.5], [0, 0, -1], impulse);
        hitTorso &&= core.lastHit().body === core.bodyId('z0_torso');
      }
    }
    const before = state(core).blood;
    core.step(steps(5));
    const early = state(core).bleed;
    core.step(steps(110));
    const late = state(core).bleed;
    core.step(steps(5));
    return { ml: (state(core).blood - before) * 5000, early, late, hitTorso, dead: core.zombie(0).brain === 'Dead' };
  };
  const head = await corpse([]);
  const through = await corpse([[PISTOL_IMPULSE, 1]]);
  const pellets = await corpse([[SHOTGUN_IMPULSE / 9, 9]]);
  const gain = through.ml - head.ml, stopped = pellets.ml - head.ml;
  check('a corpse drains through its lowest wound', head.dead && through.hitTorso && pellets.hitTorso && gain >= 5 && Math.abs(stopped) < 1 && through.late < 0.8 * through.early,
    `over 2 min after a round down through the chest ${fmt(gain, 1)} ml more than the head wound alone (${fmt(head.ml, 1)} ml; need >= 5), draining ${fmt(through.early, 2)} ml/s at 5 s and ${fmt(through.late, 2)} ml/s at 115 s; nine pellets stopped in the top of the chest ${fmt(stopped, 1)} ml (need < 1)`);
}

{
  const core = await scene(8);
  shoot(core, 'thigh_left', 'shin_left', PISTOL_IMPULSE);
  let peak = 0;
  for (let i = 1; i <= steps(600); i++) {
    core.step(1);
    if (i % 200 === 0) peak = Math.max(peak, state(core).bleed);
  }
  const st = state(core), z = core.zombie(0);
  check('a limb wound clots', z.brain !== 'Dead' && st.blood < 0.15 && st.bleed < 0.15 * peak,
    `pistol round through the thigh: after 10 min it is alive (${z.brain}), lost ${fmt(100 * st.blood)}% of its blood, bleeding ${fmt(st.bleed, 2)} ml/s (peak ${fmt(peak, 2)})`);
}

{
  const core = await scene(8);
  shoot(core, 'torso', 'waist_lower', PISTOL_IMPULSE);
  let downAt = -1, deadAt = -1;
  for (let i = 1; i <= steps(1500) && deadAt < 0; i++) {
    core.step(1);
    const b = core.zombie(0).brain;
    if (downAt < 0 && b !== 'Walk') downAt = i * DT;
    if (b === 'Dead') deadAt = i * DT;
  }
  check('a pistol round to the chest kills slowly', downAt > 300 && deadAt > downAt && deadAt < 1500,
    `walks on until it collapses at ${fmt(downAt / 60, 1)} min, dead at ${fmt(deadAt / 60, 1)} min (need collapse after 5 min, death before 25)`);
}

// Badly hurt on the floor: shotgun knockdowns, the player where it was shot from.
{
  const runs = [];
  const core = await world(1);
  for (let seed = 1; seed <= 32; seed++) {
    const p = knockdownPlan(seed);
    core.setPlayer(0, 0, 0);
    core.respawn(0, p.x, p.y, p.yaw);
    core.step(steps(p.walk));
    const t0 = part(core, p.body);
    core.shoot([0, 0, EYE_HEIGHT], sub(t0, [0, 0, EYE_HEIGHT]), SHOTGUN_IMPULSE);
    const seq = [];
    let stood = false, rise = 0, floor = 1, side = false, reach = 0, prev = null, still = 0, last = null, closed = 0;
    let dragFrom = null, dragT = 0;
    const toPlayer = () => Math.hypot(core.zombie(0).x, core.zombie(0).y);
    for (let i = 1; i <= steps(60); i++) {
      core.step(1);
      const t = i * DT, z = core.zombie(0), st = state(core);
      stood ||= z.brain === 'Walk' && z.height > 1.0;
      if (st.down !== last) {
        if (last === 'Drag' && dragFrom !== null) closed += dragFrom - toPlayer();
        if (st.down) seq.push(st.down);
        dragFrom = st.down === 'Drag' ? toPlayer() : null;
        if (st.down === 'Strain') floor = chestZ(core);
        last = st.down;
      }
      if (st.down === 'Strain') rise = Math.max(rise, chestZ(core) - floor);
      if (st.down === 'Drag') dragT += DT;
      if (st.down === 'Side' && Math.abs(st.facing) < 0.35) side = true;
      if (st.down === 'Reach') {
        const h = [part(core, 'hand_right'), part(core, 'hand_left')], sh = [part(core, 'upper_arm_right'), part(core, 'upper_arm_left')];
        const gain = Math.max(...[0, 1].map((k) => Math.hypot(...sh[k].slice(0, 2)) - Math.hypot(...h[k].slice(0, 2))));
        reach = Math.max(reach, gain);
      }
      if (t > 3 && i % steps(10) === 0) {
        const b = bodies(core);
        if (prev && motion(b, prev) < 0.02) still++;
        prev = b;
      }
    }
    if (last === 'Drag' && dragFrom !== null) closed += dragFrom - toPlayer();
    runs.push({ seed, seq, stood, rise, side, reach, still, closed, dragT });
  }
  const n = runs.length;
  check('shotgun knockdown: stays down and struggles', runs.every((r) => !r.stood && r.still === 0),
    `${runs.filter((r) => !r.stood).length} of ${n} stayed down for 60 s; 10 s spans in which the body moved < 2 cm on average: ${runs.map((r) => r.still).join('/')} (need 0)`);
  check('on the floor: tries to rise and fails', runs.filter((r) => r.rise >= 0.06).length >= n / 2 && runs.every((r) => !r.stood),
    `chest lifted ${runs.map((r) => fmt(100 * r.rise)).join('/')} cm off its resting height in its attempts (need >= 6 cm in half), none stood`);
  // Each seed rolls onto its side or not by chance: 44 of 96 seeds did on r13, so 1 in 8 is far
  // below any batch of 32 and far above a body that cannot roll.
  check('on the floor: rolls onto its side', runs.filter((r) => r.side).length >= n / 8, `on its side while rolling in ${runs.filter((r) => r.side).length} of ${n} (need 1 in 8)`);
  check('on the floor: reaches toward the player', runs.filter((r) => r.reach >= 0.3).length >= n / 2,
    `a hand got ${runs.map((r) => fmt(100 * r.reach)).join('/')} cm nearer the player than its shoulder (need >= 30 in half)`);
  // Rests between spells of the same effort are a person catching their breath, not a loop: a drag,
  // a rest and the drag again is one drag.
  const effort = (s) => s.filter((a) => a !== 'Rest' && a !== 'Side').filter((a, k, f) => a !== f[k - 1]);
  const looped = (s) => [1, 2, 3].some((p) => effort(s).some((_, k, e) => k + 3 * p <= e.length && e.slice(k, k + 3 * p).every((a, j) => a === e[k + (j % p)])));
  const distinct = new Set(runs.map((r) => r.seq.join(' '))).size;
  check('on the floor: no two alike, no loop', distinct === n && runs.every((r) => !looped(r.seq) && new Set(r.seq).size >= 4),
    `${distinct} distinct sequences of ${n}; looping ${runs.filter((r) => looped(r.seq)).length}; kinds per run ${runs.map((r) => new Set(r.seq).size).join('/')} (need >= 4); e.g. ${runs[0].seq.slice(0, 9).join(' ')}`);
  if (process.env.VERBOSE) for (const r of runs) console.log(`  seed ${r.seed}: side ${r.side} closed ${fmt(100 * r.closed)} cm in ${fmt(r.dragT, 1)} s dragging; ${r.seq.join(' ')}`);
  // Dragging itself toward the player on its forearms: how fast that closes the gap, over all the
  // time spent at it (rolling face down first included).
  const dragged = runs.reduce((a, r) => a + r.closed, 0), dragT = runs.reduce((a, r) => a + r.dragT, 0);
  // A seed's drag closes 20 cm or more a third of the time, and the rate pooled over a batch of 32
  // seeds fell below 3.7 cm/s in 1% of bootstrap draws from 96 seeds on r13 (median 9.2 cm/s).
  const toward = runs.filter((r) => r.closed >= 0.2).length;
  check('on the floor: drags itself toward the player', toward >= n / 8 && dragged / dragT >= 0.03,
    `closed >= 20 cm on the player while dragging in ${toward} of ${n} (need 1 in 8), ${fmt(100 * dragged / dragT, 1)} cm/s over ${fmt(dragT)} s of dragging (need >= 3), ${fmt(100 * dragged / n)} cm per minute on the floor`);
}

{
  // The player steps up beside a downed one: it grabs for the ankle.
  const core = await scene(4);
  shoot(core, 'torso', 'waist_lower', SHOTGUN_IMPULSE);
  core.step(steps(4));
  const sh = part(core, 'upper_arm_right'), c = part(core, 'torso');
  const away = norm([sh[0] - c[0], sh[1] - c[1], 0]);
  core.setPlayer(sh[0] + 0.65 * away[0], sh[1] + 0.65 * away[1], 0);
  let gripAt = -1, gap = 1, gripping = 0;
  for (let i = 1; i <= steps(3); i++) {
    core.step(1);
    const st = state(core);
    if (st.grip > 0) gripping += DT;
    if (gripAt < 0 && st.grip > 0) gripAt = i * DT;
    // The player is a capsule of radius 0.3 m whose axis runs from 0.3 to 1.5 m up.
    const p = [sh[0] + 0.65 * away[0], sh[1] + 0.65 * away[1]];
    for (const hn of ['hand_right', 'hand_left']) {
      const h = part(core, hn);
      const zc = Math.min(1.5, Math.max(0.3, h[2]));
      gap = Math.min(gap, Math.hypot(h[0] - p[0], h[1] - p[1], h[2] - zc) - 0.3 - HAND_RADIUS);
    }
  }
  check('player within reach: it grabs the ankle', gripAt > 0 && gripAt < 1.5 && gap < 0.03,
    `a hand on the leg ${fmt(gripAt, 2)} s after the player stepped in (need < 1.5), palm ${fmt(100 * gap, 1)} cm from the leg at its closest, on it ${fmt(100 * gripping / 3)}% of 3 s`);
}

{
  let stood = 0, n = 0;
  const times = [];
  const core = await world(1);
  for (let seed = 1; seed <= 20; seed++) {
    const r = lightKnockdown(core, seed);
    if (r.fellAt < 0) continue;
    n++;
    if (r.stood <= 8) stood++, times.push(r.stood);
  }
  check('lightly hurt: back on its feet', stood >= 0.7 * n,
    `stood within 8 s in ${stood} of ${n} shove and trip knockdowns at full or nearly full strength (need 70%)${times.length ? `, in ${times.map((t) => fmt(t, 1)).join('/')} s` : ''}`);
}

{
  // Every zombie hurt at once, so all the pain reflexes run.
  const many = await world(20);
  many.step(steps(1));
  for (let i = 0; i < 20; i++) {
    const c = many.bodyPos(many.bodyId(`z${i}_waist_lower`));
    const o = [c[0] + 3, c[1], EYE_HEIGHT];
    many.shoot(o, sub(c, o), PISTOL_IMPULSE);
  }
  many.step(steps(0.5));
  const t0 = performance.now();
  many.step(steps(2));
  const us = ((performance.now() - t0) * 1000) / steps(2);
  check('20 hurt zombies affordable', us < 1500, `${fmt(us, 0)} us per 5 ms step with every zombie shot (need < 1500)`);
}

const failed = results.filter((ok) => !ok).length;
console.log(failed ? `${failed} of ${results.length} checks failed` : `all ${results.length} checks passed`);
process.exit(failed ? 1 : 0);

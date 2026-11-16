// Measures each pain reflex against an unshot twin in the same deterministic world, so every number
// is the reaction alone. Prints one line per check; exits nonzero if any fails.
import { makeWorld } from './world.mjs';
import { DT, EYE_HEIGHT, PISTOL_IMPULSE, SHOTGUN_IMPULSE } from '../src/core.js';

const fmt = (x, d = 0) => Number(x).toFixed(d);
const steps = (s) => Math.round(s / DT);
const results = [];
const check = (name, ok, detail) => {
  results.push(ok);
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}  ${detail}`);
};
const sub = (a, b) => a.map((v, k) => v - b[k]);
const dist = (a, b) => Math.hypot(...sub(a, b));

async function scene(x = 5) {
  const core = await makeWorld(1);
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
const at = (t, s) => Math.abs(t - s) < DT / 2;

console.log('reflex                                    measured');

{
  let duck = 0, gap0 = 0, guard = 1;
  await twin('torso', 'waist_lower', PISTOL_IMPULSE, 0.12, (s, b, t) => {
    if (at(t, 0.1)) {
      duck = 100 * (part(b, 'head')[2] - part(s, 'head')[2]);
      guard = Math.min(dist(part(s, 'hand_right'), part(s, 'head')), dist(part(s, 'hand_left'), part(s, 'head')));
      gap0 = Math.min(dist(part(b, 'hand_right'), part(b, 'head')), dist(part(b, 'hand_left'), part(b, 'head')));
    }
  });
  check('startle within 100 ms', duck >= 3 && guard < gap0 - 0.05, `head ${fmt(duck, 1)} cm lower than the unshot twin at 0.1 s; nearest hand ${fmt(100 * guard)} cm from the head (unshot ${fmt(100 * gap0)} cm)`);
}

for (const [label, name, child] of [['gut', 'waist_lower', null], ['chest', 'torso', 'waist_lower']]) {
  let gap4 = 0, gap15 = 0, flex = 0, back = 0, baseGap = 0;
  const lifts = { s: 0, b: 0 };
  const w = await twin(name, child, PISTOL_IMPULSE, 1.5, (s, b, t, w) => {
    if (at(t, 0.4)) { gap4 = handGap(s, w); baseGap = handGap(b, w); }
    if (at(t, 1.5)) gap15 = handGap(s, w);
    if (t > 0.3) flex = Math.max(flex, trunkFlexDeg(s) - trunkFlexDeg(b));
    if (at(t, 1.0)) back = 100 * (range(s) - range(b));
  });
  // A hand center sits 4 cm off the skin, and the humanoid's shoulders stop the hands about 8 cm
  // either side of the midline, so 11 cm from a midline entry point is a hand on the wound.
  check(`pistol ${label}: hand on the wound`, w.hitBody && gap4 < 0.13 && gap15 < 0.13, `nearest hand ${fmt(100 * gap4)} cm from the wound at 0.4 s, ${fmt(100 * gap15)} cm at 1.5 s (unshot twin ${fmt(100 * baseGap)} cm)`);
  check(`pistol ${label}: doubles over`, flex >= 10, `trunk up to ${fmt(flex)} deg further from vertical than the unshot twin`);
  check(`pistol ${label}: stumbles back`, back >= 10, `${fmt(back)} cm further from the shooter than the unshot twin at 1.0 s`);
}

{
  let dip = 0, fell = false;
  const w = await twin('thigh_left', 'shin_left', PISTOL_IMPULSE, 6, (s, b, t) => {
    if (t < 0.5) dip = Math.max(dip, 100 * (part(b, 'pelvis')[2] - part(s, 'pelvis')[2]));
    fell ||= s.zombie(0).brain !== 'Walk';
  }, 8);
  const [base, shot] = [await scene(8), await scene(8)];
  shoot(shot, 'thigh_left', 'shin_left', PISTOL_IMPULSE);
  const r0 = [range(base), range(shot)];
  base.step(steps(6));
  shot.step(steps(6));
  const closed = [r0[0] - range(base), r0[1] - range(shot)];
  check('pistol thigh: knee buckles', w.hitBody && dip >= 3, `pelvis up to ${fmt(dip, 1)} cm lower than the unshot twin in 0.5 s`);
  check('pistol thigh: limps slower', !fell && closed[1] < 0.85 * closed[0], `closed ${fmt(closed[1], 2)} m in 6 s against ${fmt(closed[0], 2)} m unshot, fell=${fell}`);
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
  console.log(`INFO  pistol arm: other hand  left hand ${fmt(100 * gap)} cm from the wound at 1 s (the shoulders cannot cross the midline that far)`);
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
  const [base, shot] = [await scene(9), await scene(9)];
  const r0 = [range(base), range(shot)];
  for (let n = 0; n < 3; n++) {
    shoot(shot, 'waist_lower', null, PISTOL_IMPULSE);
    base.step(steps(0.8));
    shot.step(steps(0.8));
  }
  base.step(steps(5));
  shot.step(steps(5));
  const closed = [r0[0] - range(base), r0[1] - range(shot)];
  check('wounds accumulate', shot.zombie(0).brain !== 'Walk' || closed[1] < 0.6 * closed[0], `three gut shots: closed ${fmt(closed[1], 2)} m in 7.4 s against ${fmt(closed[0], 2)} m unshot, state ${shot.zombie(0).brain}, tone ${fmt(shot.zombie(0).tone, 2)}`);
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

const failed = results.filter((ok) => !ok).length;
console.log(failed ? `${failed} of ${results.length} checks failed` : `all ${results.length} checks passed`);
process.exit(failed ? 1 : 0);

// The realism judge: every zombie motion must come from its own joint torques. Prints one line per
// check; exits nonzero if any hard check fails.
import { makeWorld } from './world.mjs';
import { DT, EYE_HEIGHT, PISTOL_IMPULSE, SHOTGUN_IMPULSE, SHOVE_IMPULSE, SHOVE_RANGE } from '../src/core.js';

const core = await makeWorld(1);
const fmt = (x, d = 2) => Number(x).toFixed(d);
const results = [];
const check = (name, ok, detail) => {
  results.push(ok);
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}  ${detail}`);
};
let worstWrench = 0;
const steps = (s) => Math.round(s / DT);

function run(seconds, onStep) {
  for (let i = 0; i < steps(seconds); i++) {
    core.step(1);
    worstWrench = Math.max(worstWrench, core.externalWrench());
    onStep?.(core.zombie(0), i * DT);
  }
  return core.zombie(0);
}
function reset(x, y) {
  core.setPlayer(0, 0, 0);
  core.respawn(0, x, y, Math.atan2(-y, -x));
}
const pos = (n) => core.bodyPos(core.bodyId(`z0_${n}`));
function shootAt(name, child, impulse, origin = [0, 0, EYE_HEIGHT]) {
  const a = pos(name), b = child ? pos(child) : a;
  const t = a.map((v, k) => (v + b[k]) / 2);
  return core.shoot(origin, t.map((v, k) => v - origin[k]), impulse) === core.bodyId(`z0_${name}`);
}
const mulberry32 = (a) => () => {
  a |= 0; a = (a + 0x6d2b79f5) | 0;
  let t = Math.imul(a ^ (a >>> 15), 1 | a);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};

check('human body', Math.abs(core.zombieMass(0) - 75) < 0.5, `zombie mass ${fmt(core.zombieMass(0), 1)} kg (de Leva segments, 75 kg adult)`);

{
  reset(8, 0);
  let fell = false;
  const z = run(10, (s) => { fell ||= s.brain !== 'Walk'; });
  const covered = 8 - Math.hypot(z.x, z.y);
  check('walks on its own', !fell && covered >= 3, `covered ${fmt(covered)} m in 10 s (${fmt(covered / 10)} m/s, need >= 0.3), fell=${fell}`);
}

{
  let standing = 0, hits = 0;
  const N = 20;
  for (let i = 0; i < N; i++) {
    const rnd = mulberry32(100 + i);
    reset(5 + rnd() * 3, -1 + 2 * rnd());
    run(1 + rnd());
    hits += shootAt('torso', 'waist_lower', PISTOL_IMPULSE);
    const z = run(2);
    if (z.brain === 'Walk' && z.falls === 0) standing++;
  }
  check('pistol torso shot does not floor it', standing >= 0.9 * N, `${standing}/${N} still on their feet 2 s later (a 2.9 N*s round cannot knock a 75 kg body over), hit ${hits}/${N}`);
}

for (const [label, name, child] of [['arm', 'upper_arm_right', 'lower_arm_right'], ['thigh', 'thigh_left', 'shin_left'], ['torso', 'torso', 'waist_lower']]) {
  reset(5, 0.3);
  run(1.5);
  const base = pos(name);
  const hit = shootAt(name, child, PISTOL_IMPULSE);
  let peak = 0;
  run(0.4, () => { const p = pos(name); peak = Math.max(peak, Math.hypot(p[0] - base[0], p[1] - base[1], p[2] - base[2])); });
  console.log(`INFO  pistol ${label} reaction  hit=${hit}, ${name} moved up to ${fmt(100 * peak, 0)} cm in 0.4 s (includes gait motion)`);
}

{
  reset(3, 0);
  run(1);
  const hit = shootAt('torso', 'waist_lower', SHOTGUN_IMPULSE);
  const z = run(3);
  console.log(`INFO  shotgun torso at 3 m  hit=${hit}, ${fmt(SHOTGUN_IMPULSE, 1)} N*s, state after 3 s ${z.brain}, falls ${z.falls}`);
}

{
  reset(5, 0);
  run(1.5);
  const d0 = Math.hypot(core.zombie(0).x, core.zombie(0).y);
  const hit = shootAt('shin_left', 'foot_left', PISTOL_IMPULSE) || shootAt('shin_left', 'foot_left', PISTOL_IMPULSE);
  const z = run(6);
  console.log(`INFO  knee shot  hit=${hit}, left leg strength ${fmt(z.strength.legL)}, state ${z.brain}, falls ${z.falls}, closed ${fmt(d0 - Math.hypot(z.x, z.y))} m in 6 s`);
}

{
  let recovered = 0, stood = 0, crawled = 0;
  const N = 20;
  for (let i = 0; i < N; i++) {
    const rnd = mulberry32(200 + i);
    reset(1.2, 0);
    run(0.3 + rnd());
    core.shove(SHOVE_IMPULSE, SHOVE_RANGE);
    run(1.5);
    const z0 = core.zombie(0);
    const d0 = Math.hypot(z0.x, z0.y);
    let wasUp = false;
    const z = run(10, (s) => { wasUp ||= s.brain === 'Walk' && s.height > 1.0; });
    const closed = d0 - Math.hypot(z.x, z.y);
    if (wasUp) stood++;
    else if (closed >= 0.5) crawled++;
    if (wasUp || closed >= 0.5) recovered++;
  }
  check('shoved down, it keeps coming', recovered >= 0.8 * N, `${recovered}/${N} got going again within 10 s (${stood} stood up, ${crawled} crawled >= 0.5 m)`);
}

{
  reset(5, 0);
  run(1);
  const hit = shootAt('head', null, PISTOL_IMPULSE);
  let alwaysDead = true;
  run(3, (s) => { alwaysDead &&= s.brain === 'Dead'; });
  check('headshot kills', hit && alwaysDead, `hit=${hit}, stayed Dead=${alwaysDead}`);
}

{
  const warn0 = core.warnings();
  let unstable = 0;
  const targets = ['torso', 'pelvis', 'thigh_right', 'shin_left', 'upper_arm_left', 'lower_arm_right'];
  for (let seed = 1; seed <= 150; seed++) {
    const rnd = mulberry32(seed);
    const a = rnd() * 2 * Math.PI, r = 2 + rnd() * 5;
    reset(r * Math.cos(a), r * Math.sin(a));
    run(0.5 + rnd());
    for (let e = 0; e < 1 + Math.floor(rnd() * 5); e++) {
      const z = core.zombie(0);
      if (rnd() < 0.7) {
        const name = targets[Math.floor(rnd() * targets.length)];
        const ang = rnd() * 2 * Math.PI, dist = 2 + rnd() * 3;
        const t = pos(name);
        const origin = [t[0] + dist * Math.cos(ang), t[1] + dist * Math.sin(ang), 0.8 + rnd() * 1.2];
        core.shoot(origin, t.map((v, k) => v - origin[k]), rnd() < 0.3 ? SHOTGUN_IMPULSE : PISTOL_IMPULSE);
      } else {
        const ang = rnd() * 2 * Math.PI;
        core.setPlayer(z.x + Math.cos(ang), z.y + Math.sin(ang), ang + Math.PI);
        core.shove(SHOVE_IMPULSE, SHOVE_RANGE);
        core.setPlayer(0, 0, 0);
      }
      run(rnd() * 2);
    }
    run(4);
    if (core.nonfinite()) unstable++;
  }
  check('stable under abuse', unstable === 0 && core.warnings() === warn0, `150 brawls, non-finite ${unstable}, new MuJoCo warnings ${core.warnings() - warn0}`);
}

{
  const many = await makeWorld(20);
  many.step(steps(1));
  const t0 = performance.now();
  many.step(steps(2));
  const us = ((performance.now() - t0) * 1000) / steps(2);
  check('20 zombies affordable', us < 1500, `${fmt(us, 0)} us per 5 ms step in Node WASM (need < 1500)`);
}

check('no hidden hand', worstWrench === 0, `largest external force/torque on any zombie body: ${fmt(worstWrench, 1)} (must be exactly 0)`);

const failed = results.filter((ok) => !ok).length;
console.log(failed ? `${failed} of ${results.length} checks failed` : `all ${results.length} checks passed`);
process.exit(failed ? 1 : 0);

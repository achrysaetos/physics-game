import { makeWorld } from './world.mjs';
import { DT, EYE_HEIGHT, GUN_IMPULSE } from '../src/core.js';

// Aim at the midpoint between a body's frame and its child's, which lies on the limb's capsule.
const TARGETS = [
  ['torso'], ['waist_lower'], ['pelvis'], ['upper_arm_right', 'lower_arm_right'],
  ['lower_arm_left', 'hand_left'], ['thigh_right', 'shin_right'], ['shin_left', 'foot_left'], ['head'],
];
const fmt = (x, d = 0) => Number(x).toFixed(d);
const steps = (s) => Math.round(s / DT);

async function scene() {
  const core = await makeWorld(1);
  core.respawn(0, 5, 0.3, Math.PI);
  core.step(steps(1));
  return core;
}

function aim(core, name, child) {
  const pos = (n) => core.bodyPos(core.bodyId(`z0_${n}`));
  const a = pos(name), b = child ? pos(child) : a;
  return a.map((v, k) => (v + b[k]) / 2 - [0, 0, EYE_HEIGHT][k]);
}

// Same deterministic world with and without the shot; the difference is the hit reaction alone.
async function reaction(name, child) {
  const [base, shot] = [await scene(), await scene()];
  const hit = shot.shoot([0, 0, EYE_HEIGHT], aim(shot, name, child), GUN_IMPULSE);
  const ids = ['torso', 'head', name].map((n) => shot.bodyId(`z0_${n}`));
  const peak = [0, 0, 0];
  let fell = false;
  for (let i = 0; i < steps(1.5); i++) {
    base.step(1);
    shot.step(1);
    if (i < steps(0.5)) {
      ids.forEach((id, k) => {
        const a = base.bodyPos(id), b = shot.bodyPos(id);
        peak[k] = Math.max(peak[k], Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]));
      });
    }
    fell ||= shot.zombie(0).brain !== 'Walk';
  }
  return { hit: hit === ids[2], torso: 100 * peak[0], head: 100 * peak[1], part: 100 * peak[2], state: shot.zombie(0).brain, fell };
}

async function shotsToKnockdown() {
  const core = await scene();
  for (let n = 1; n <= 12; n++) {
    core.shoot([0, 0, EYE_HEIGHT], aim(core, 'torso'), GUN_IMPULSE);
    for (let i = 0; i < steps(0.25); i++) {
      core.step(1);
      if (core.zombie(0).brain === 'Fallen') return n;
    }
  }
  return Infinity;
}

console.log('target            hit  part cm  torso cm  head cm  fell  state@1.5s');
for (const [name, child] of TARGETS) {
  const r = await reaction(name, child);
  console.log(`${name.padEnd(17)} ${r.hit ? 'yes' : 'NO '}  ${fmt(r.part).padStart(7)}  ${fmt(r.torso).padStart(8)}  ${fmt(r.head).padStart(7)}  ${(r.fell ? 'yes' : 'no').padEnd(4)}  ${r.state}`);
}
console.log(`torso shots at 4/s until knockdown: ${await shotsToKnockdown()}`);

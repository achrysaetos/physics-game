// Runs the scene of `dwopt parity` on the wasm core and compares the torso track line by line.
// usage: node optimize/parity.mjs   (expects optimize/dwopt built)
import { execFileSync } from 'child_process';
import { makeWorld } from '../test/world.mjs';
import { EYE_HEIGHT, SHOTGUN_IMPULSE } from '../src/core.js';

const root = new URL('..', import.meta.url).pathname;
const native = execFileSync(`${root}optimize/dwopt`, ['parity'], { env: { ...process.env, DW_ROOT: root } })
  .toString().trim().split('\n').map((l) => l.split(' ').map(Number));

const core = await makeWorld(1);
core.respawn(0, 4, 0, Math.PI);
core.step(300);
const t = core.bodyPos(core.bodyId('z0_torso'));
const o = [0, 0, EYE_HEIGHT];
core.shoot(o, t.map((v, k) => v - o[k]), SHOTGUN_IMPULSE);
let worst = 0;
for (const [time, x, y, z, brain] of native) {
  const p = core.bodyPos(core.bodyId('z0_torso'));
  const err = Math.hypot(p[0] - x, p[1] - y, p[2] - z);
  worst = Math.max(worst, err);
  const b = core.zombie(0).brain;
  if (Math.round(time * 100) % 50 === 0) console.log(`t ${time.toFixed(2)} native ${[x, y, z].map((v) => v.toFixed(3))} brain ${brain}  wasm ${p.map((v) => v.toFixed(3))} ${b}  err ${(100 * err).toFixed(2)} cm`);
  core.step(10);
}
console.log(`worst torso divergence over 4 s: ${(100 * worst).toFixed(2)} cm`);

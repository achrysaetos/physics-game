// Cost of 20 zombies while several run the tracked get-up (a whole-body QP each step): shoves
// `down` of them over at once, then times every step and buckets it by how many are tracking.
// usage: [TUNE=kTrackEvery=4] node test/trackcost.mjs [down] [seconds]
import { makeWorld } from './world.mjs';
import { DT, SHOVE_RANGE } from '../src/core.js';
import { STAGES } from './getup.mjs';
import { tuneOverrides } from './tune.mjs';

const STAGE_FIELD = 16;
const down = Number(process.argv[2] ?? 8), seconds = Number(process.argv[3] ?? 10);
const core = await makeWorld(20);
for (const { i, v } of tuneOverrides()) core.tune(i, v);
core.step(Math.round(1 / DT));
const stride = core.stateStride;
for (let i = 0; i < down; i++) {
  const z = core.zombie(i);
  core.setPlayer(z.x + 0.6, z.y, Math.PI);
  core.shove(90, SHOVE_RANGE);
}
core.setPlayer(0, 0, 0);
const track = STAGES.indexOf('Track');
const byCount = new Map();
let most = 0;
for (let i = 0; i < Math.round(seconds / DT); i++) {
  const s = core.zombieState();
  let n = 0;
  for (let k = 0; k < 20; k++) if (core.zombie(k).brain === 'GettingUp' && s[k * stride + STAGE_FIELD] === track) n++;
  const t0 = performance.now();
  core.step(1);
  const us = (performance.now() - t0) * 1000;
  most = Math.max(most, n);
  const b = byCount.get(n) ?? [];
  b.push(us);
  byCount.set(n, b);
}
for (const [n, xs] of [...byCount].sort((a, b) => a[0] - b[0])) {
  const mean = xs.reduce((a, b) => a + b, 0) / xs.length;
  console.log(`${n} tracking: ${mean.toFixed(0)} us per 5 ms step over ${xs.length} steps`);
}
console.log(`most tracking at once: ${most}`);

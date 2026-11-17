// Get-up lab: knocks the zombie down with a shotgun blast to the trunk from varied ranges and angles,
// then follows its staged get-up for 12 s. Prints each run's stage timeline and how many got back
// to their feet on muscle alone.
// usage: node test/getup.mjs [runs] [seed] [verbose]
import { makeWorld } from './world.mjs';
import { DT, EYE_HEIGHT, SHOTGUN_IMPULSE } from '../src/core.js';
import { tuneOverrides } from './tune.mjs';

export const STAGES = ['Roll', 'AllFours', 'Lunge', 'HalfKneel', 'Rise', 'Kneel', 'Bear'];
const STAGE_FIELD = 16;

const mulberry32 = (a) => () => {
  a |= 0; a = (a + 0x6d2b79f5) | 0;
  let t = Math.imul(a ^ (a >>> 15), 1 | a);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};

// Where the zombie starts, how long it walks, and which trunk segment takes the blast, by seed.
export function knockdownPlan(seed) {
  const rnd = mulberry32(seed);
  const a = rnd() * 2 * Math.PI, r = 3 + rnd() * 3;
  return { x: r * Math.cos(a), y: r * Math.sin(a), yaw: a + Math.PI, walk: 1 + rnd(), body: ['torso', 'waist_lower', 'torso'][Math.floor(rnd() * 3)] };
}

// One shotgun knockdown; returns the time from the fall until it stood, or Infinity, and the trace.
export function knockdown(core, seed, seconds = 12) {
  const { x, y, yaw, walk, body } = knockdownPlan(seed);
  core.setPlayer(0, 0, 0);
  core.respawn(0, x, y, yaw);
  core.step(Math.round(walk / DT));
  const t = core.bodyPos(core.bodyId(`z0_${body}`));
  const o = [0, 0, EYE_HEIGHT];
  core.shoot(o, t.map((v, k) => v - o[k]), SHOTGUN_IMPULSE);
  const events = [];
  let fellAt = -1, stoodAt = Infinity, last = '', chest = 0, hips = 0;
  for (let i = 1; i <= Math.round((seconds + 0.5) / DT); i++) {
    core.step(1);
    const z = core.zombie(0);
    const stage = core.zombieState()[STAGE_FIELD];
    const label = z.brain === 'GettingUp' ? STAGES[stage] : z.brain;
    const time = i * DT;
    if (fellAt < 0 && z.brain !== 'Walk') fellAt = time;
    if (z.brain === 'GettingUp') {
      chest = Math.max(chest, z.height);
      hips = Math.max(hips, core.bodyPos(core.bodyId('z0_pelvis'))[2]);
    }
    if (label !== last) {
      events.push(`${time.toFixed(2)} ${label}`);
      last = label;
    }
    if (fellAt >= 0 && stoodAt === Infinity && z.brain === 'Walk' && z.height > 1.1) stoodAt = time;
    if (fellAt >= 0 && time > fellAt + seconds) break;
  }
  return { body, fellAt, stood: stoodAt - fellAt, events, chest, hips };
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const [runs = 20, seed0 = 1, verbose = 1] = process.argv.slice(2).map(Number);
  const core = await makeWorld(1);
  for (const { i, v } of tuneOverrides()) core.tune(i, v);
  let stood = 0, fell = 0;
  const reached = STAGES.map(() => 0);
  for (let k = 0; k < runs; k++) {
    const res = knockdown(core, seed0 + k);
    if (res.fellAt < 0) continue;
    fell++;
    if (res.stood <= 12) stood++;
    STAGES.forEach((s, i) => { if (res.events.some((e) => e.endsWith(` ${s}`))) reached[i]++; });
    if (verbose) console.log(`seed ${seed0 + k} ${res.body}: ${res.stood <= 12 ? `stood after ${res.stood.toFixed(1)} s` : 'did not stand'} | peak chest ${res.chest.toFixed(2)} hips ${res.hips.toFixed(2)} | ${res.events.join(', ')}`);
  }
  console.log(`stood within 12 s: ${stood}/${fell} knockdowns; reached ${STAGES.map((s, i) => `${s} ${reached[i]}`).join(', ')}`);
}

// Tuning bench for the walking controller. Runs fixed scenarios and prints one line each.
// usage: node test/gaitlab.mjs [Name=value ...]   (names from the Tune enum in core/deadweight.cc)
import fs from 'fs';
import { makeWorld } from './world.mjs';
import { DT, EYE_HEIGHT, PISTOL_IMPULSE, SHOTGUN_IMPULSE, SHOVE_IMPULSE, SHOVE_RANGE } from '../src/core.js';

const src = fs.readFileSync(new URL('../core/deadweight.cc', import.meta.url), 'utf8');
const tuneNames = src.match(/enum Tune : int \{([^}]*)\}/)[1].match(/\bk[A-Z]\w*/g).filter((n) => n !== 'kTuneCount');
const core = await makeWorld(1);
for (const arg of process.argv.slice(2)) {
  const [k, v] = arg.split('=');
  const i = tuneNames.indexOf(`k${k}`);
  if (i < 0) throw new Error(`unknown tune ${k}; known: ${tuneNames.join(' ')}`);
  core.tune(i, Number(v));
}
const fmt = (x, d = 2) => Number(x).toFixed(d);
const pos = (n) => core.bodyPos(core.bodyId(`z0_${n}`));

function reset(x, y) {
  core.setPlayer(0, 0, 0);
  core.respawn(0, x, y, Math.atan2(-y, -x));
}
function run(seconds) {
  let minH = Infinity, maxTilt = 0, fellAt = null;
  for (let i = 0; i < Math.round(seconds / DT); i++) {
    core.step(1);
    const z = core.zombie(0);
    minH = Math.min(minH, z.height);
    maxTilt = Math.max(maxTilt, z.tiltDeg);
    if (fellAt === null && z.brain !== 'Walk') fellAt = i * DT;
  }
  return { z: core.zombie(0), minH, maxTilt, fellAt };
}
const report = (label, r, extra = '') => console.log(`${label.padEnd(22)} ${r.fellAt === null ? 'up  ' : `FELL@${fmt(r.fellAt, 1)}`} minH ${fmt(r.minH)} maxTilt ${fmt(r.maxTilt, 0)} ${extra}`);

{
  reset(0.95, 0);
  const r = run(10);
  report('stand 10 s', r, `drifted ${fmt(Math.hypot(r.z.x - 0.95, r.z.y))} m`);
}
for (const [label, ang] of [['stand shove front', 0], ['stand shove side', Math.PI / 2]]) {
  let up = 0;
  for (let k = 0; k < 4; k++) {
    reset(0.95, 0);
    run(1 + 0.2 * k);
    const z = core.zombie(0);
    const a = Math.PI + ang;
    core.setPlayer(z.x + Math.cos(a), z.y + Math.sin(a), a + Math.PI);
    core.shove(SHOVE_IMPULSE * (0.4 + 0.2 * k), SHOVE_RANGE);
    core.setPlayer(0, 0, 0);
    const r = run(3);
    if (r.fellAt === null) up++;
  }
  console.log(`${label.padEnd(22)} ${up}/4 stayed up (impulse 40..100%)`);
}
{
  reset(8, 0);
  const r = run(10);
  report('walk 10 s', r, `covered ${fmt(8 - Math.hypot(r.z.x, r.z.y))} m, final ${r.z.brain}`);
}
{
  reset(8, 3);
  const r = run(10);
  report('walk turning', r, `dist left ${fmt(Math.hypot(r.z.x, r.z.y))} m`);
}
for (const [label, name, child, j] of [['pistol torso', 'torso', 'waist_lower', PISTOL_IMPULSE], ['pistol thigh', 'thigh_left', 'shin_left', PISTOL_IMPULSE], ['shotgun torso', 'torso', 'waist_lower', SHOTGUN_IMPULSE]]) {
  let up = 0;
  for (let k = 0; k < 6; k++) {
    reset(5 + k * 0.3, 0.2 * k - 0.5);
    run(1 + 0.17 * k);
    const a = pos(name), b = pos(child);
    const t = a.map((v, i) => (v + b[i]) / 2);
    const o = [0, 0, EYE_HEIGHT];
    core.shoot(o, t.map((v, i) => v - o[i]), j);
    const r = run(3);
    if (r.fellAt === null) up++;
  }
  console.log(`${label.padEnd(22)} ${up}/6 stayed up`);
}
for (const [label, ang] of [['shove front', 0], ['shove back', Math.PI], ['shove side', Math.PI / 2]]) {
  let up = 0;
  for (let k = 0; k < 6; k++) {
    reset(4, 0);
    run(1 + 0.13 * k);
    const z = core.zombie(0);
    const a = Math.PI + ang;
    core.setPlayer(z.x + Math.cos(a), z.y + Math.sin(a), a + Math.PI);
    core.shove(SHOVE_IMPULSE, SHOVE_RANGE);
    core.setPlayer(0, 0, 0);
    const r = run(3);
    if (r.fellAt === null) up++;
  }
  console.log(`${label.padEnd(22)} ${up}/6 stayed up`);
}

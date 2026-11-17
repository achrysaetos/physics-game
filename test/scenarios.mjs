import { makeWorld } from './world.mjs';
import { loadCoreEnums } from './state.mjs';
import { DT, EYE_HEIGHT, GUN_IMPULSE, SHOTGUN_IMPULSE, SHOVE_IMPULSE, SHOVE_RANGE } from '../src/core.js';

const core = await makeWorld(1);
const results = [];
const check = (name, ok, detail) => {
  results.push(ok);
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}  ${detail}`);
};
const fmt = (x, d = 2) => Number(x).toFixed(d);
const { fields: SF } = await loadCoreEnums();
// Too hurt to stand: the core's own judgment (dead, or not fit to rise).
const severe = () => core.zombieState()[SF.severe] === 1;

function reset(x = 6, y = 0) {
  core.setPlayer(0, 0, 0);
  core.respawn(0, x, y, Math.atan2(-y, -x));
}

// The head's turn on the chest, read from the head's and chest's geoms against their pose at rest
// (neck straight): the whole angle, and its flexion (+) or extension, side bend and turn, in the
// order the neck's hinges compose them. An adult's cervical spine reaches about 60 deg of flexion,
// 70 of extension, 45 of side bend and 80 of turn, one at a time; together the head turns on the
// chest no further than the turn alone.
const NECK_LIMITS = { flex: 60, ext: 70, side: 45, turn: 80, whole: 80 };
const geomOf = (name) => {
  const info = core.geomInfo(), stride = info.length / core.ngeom, id = core.bodyId(`z0_${name}`);
  let g = 0;
  while (info[stride * g + 8] !== id) g++;
  return g;
};
const HEAD = geomOf('head'), CHEST = geomOf('torso');
const rot = (g) => {
  const [w, x, y, z] = core.pose().slice(7 * g + 3, 7 * g + 7);
  return [
    [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
  ];
};
const mulT = (A, B) => [0, 1, 2].map((i) => [0, 1, 2].map((j) => A[0][i] * B[0][j] + A[1][i] * B[1][j] + A[2][i] * B[2][j]));
const headOnChest = () => mulT(rot(CHEST), rot(HEAD));
reset();
const NECK_REST = headOnChest();
const neck = { flex: 0, ext: 0, side: 0, turn: 0, whole: 0, where: '' };
let neckWhere = null;
function watchNeck() {
  const N = mulT(NECK_REST, headOnChest()), deg = 180 / Math.PI;
  const flex = Math.atan2(N[0][2], N[2][2]) * deg, side = Math.asin(Math.max(-1, Math.min(1, -N[1][2]))) * deg;
  const turn = Math.atan2(N[1][0], N[1][1]) * deg;
  const whole = Math.acos(Math.max(-1, Math.min(1, (N[0][0] + N[1][1] + N[2][2] - 1) / 2))) * deg;
  neck.flex = Math.max(neck.flex, flex);
  neck.ext = Math.max(neck.ext, -flex);
  neck.side = Math.max(neck.side, Math.abs(side));
  neck.turn = Math.max(neck.turn, Math.abs(turn));
  if (whole > neck.whole) {
    neck.whole = whole;
    neck.where = `${neckWhere}: flexion ${fmt(flex, 0)}, side ${fmt(side, 0)}, turn ${fmt(turn, 0)}`;
  }
}

// Steps for `seconds`, calling onStep(t) every step with the zombie snapshot; returns the trace.
function run(seconds, onStep) {
  const trace = [];
  const n = Math.round(seconds / DT);
  for (let i = 0; i < n; i++) {
    core.step(1);
    const z = core.zombie(0);
    trace.push(z);
    onStep?.(z, i * DT);
    if (neckWhere && i % 4 === 0) watchNeck();
  }
  return trace;
}

// Body frames sit at the proximal joint, so `drop` aims further down the limb.
function shootBody(name, drop = 0, impulse = GUN_IMPULSE) {
  const target = core.bodyPos(core.bodyId(`z0_${name}`));
  target[2] -= drop;
  const origin = [0, 0, EYE_HEIGHT];
  const dir = target.map((v, k) => v - origin[k]);
  return core.shoot(origin, dir, impulse);
}

function timeUntil(trace, pred) {
  const i = trace.findIndex(pred);
  return i < 0 ? Infinity : (i + 1) * DT;
}

function meanSpeed(trace) {
  const a = trace[0], b = trace[trace.length - 1];
  return Math.hypot(b.x - a.x, b.y - a.y) / (trace.length * DT);
}

{
  reset(6, 0);
  const d0 = Math.hypot(core.zombie(0).x, core.zombie(0).y);
  const trace = run(6);
  const z = trace[trace.length - 1];
  const shrink = d0 - Math.hypot(z.x, z.y);
  const minH = Math.min(...trace.map((s) => s.height));
  const maxTilt = Math.max(...trace.map((s) => s.tiltDeg));
  const allWalk = trace.every((s) => s.brain === 'Walk');
  check('walk toward player', shrink >= 2 && allWalk && minH > 1.0,
    `distance shrank ${fmt(shrink)} m in 6 s (need >= 2), min torso height ${fmt(minH)} m, max tilt ${fmt(maxTilt, 1)} deg, always Walk=${allWalk}`);
}

// A pistol round or a shove is far too little impulse to floor a 75 kg body: it staggers and
// steps, and stays up.
for (const kind of ['pistol torso shot', 'shove']) {
  reset(kind === 'shove' ? 3 : 5, 0);
  run(1.5);
  const before = core.zombie(0);
  let hit;
  if (kind === 'pistol torso shot') {
    hit = shootBody('torso') === core.bodyId('z0_torso');
  } else {
    core.setPlayer(before.x - 1.0, before.y, 0);
    hit = core.shove(SHOVE_IMPULSE, SHOVE_RANGE) === 0;
    core.setPlayer(0, 0, 0);
  }
  const trace = run(4);
  const minH = Math.min(...trace.map((s) => s.height));
  const maxTilt = Math.max(...trace.map((s) => s.tiltDeg));
  const allWalk = trace.every((s) => s.brain === 'Walk');
  check(`${kind} staggers but stays up`, hit && allWalk && minH > 1.0,
    `hit=${hit}, always Walk=${allWalk}, min torso height ${fmt(minH)} m, max tilt ${fmt(maxTilt, 1)} deg`);
}

// A shotgun blast to the chest floors it and it stays down like a badly hurt person: alive, never
// back on its feet, still moving on the floor.
{
  reset(4, 0);
  run(1.5);
  const hit = shootBody('torso', 0, SHOTGUN_IMPULSE) === core.bodyId('z0_torso');
  neckWhere = 'shotgun knockdown';
  const trace = run(12);
  neckWhere = null;
  const tFall = timeUntil(trace, (s) => s.brain === 'Fallen');
  const minH = Math.min(...trace.map((s) => s.height));
  const after = trace.slice(Math.round(2 / DT));
  const stood = after.some((s) => s.brain === 'Walk');
  const moved = after.slice(1).reduce((a, s, k) => a + Math.hypot(s.x - after[k].x, s.y - after[k].y, s.height - after[k].height), 0);
  const z = trace[trace.length - 1];
  check('shotgun knockdown: stays down', hit && tFall < 0.5 && minH < 0.5 && !stood && z.brain !== 'Dead' && severe() && moved >= 0.3,
    `hit=${hit}, Fallen after ${fmt(tFall)} s, min torso height ${fmt(minH)} m, then ${z.brain} (stood=${stood}, too hurt to rise=${severe()}), the trunk travelled ${fmt(moved)} m on the floor in the last 10 s (need >= 0.3)`);
}

{
  reset(12, 0);
  run(1.5);
  const base = meanSpeed(run(4));
  reset(12, 0);
  run(1.5);
  const hitOk = shootBody('shin_left', 0.1) === core.bodyId('z0_shin_left');
  const after = run(8);
  const settle = after.findLastIndex((s) => s.brain !== 'Walk') + 1;
  const walking = after.slice(settle + Math.round(1 / DT));
  const limp = walking.length > 0 ? meanSpeed(walking) : 0;
  const z = after[after.length - 1];
  const drop = 1 - limp / base;
  check('knee shot limp', hitOk && z.strength.legL < 1 && drop >= 0.15 && z.brain === 'Walk',
    `hit shin=${hitOk}, left leg strength ${fmt(z.strength.legL)}, right ${fmt(z.strength.legR)}, speed undamaged ${fmt(base)} m/s vs damaged ${fmt(limp)} m/s (drop ${fmt(100 * drop, 0)}%, need >= 15%), final state ${z.brain}`);
}

{
  reset(5, 0);
  run(1.5);
  const hitOk = shootBody('head') === core.bodyId('z0_head');
  const trace = run(4);
  const z = trace[trace.length - 1];
  const strengths = Object.values(z.strength);
  check('headshot kills', hitOk && trace.every((s) => s.brain === 'Dead') && strengths.every((s) => s === 0),
    `hit head=${hitOk}, state ${z.brain} for all 4 s=${trace.every((s) => s.brain === 'Dead')}, torso height ${fmt(z.height)} m, strengths ${strengths.map((s) => fmt(s)).join('/')}`);
}

{
  const mulberry32 = (a) => () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const targets = ['torso', 'waist_lower', 'pelvis', 'thigh_right', 'thigh_left', 'shin_right', 'shin_left',
    'foot_right', 'upper_arm_left', 'upper_arm_right', 'lower_arm_left'];
  const SEQUENCES = 300;
  let unstable = 0, fellSeqs = 0, recovered = 0, deaths = 0, falls = 0, getUps = 0, events = 0, hurt = 0;
  const failures = [];
  const warn0 = core.warnings();
  const t0 = performance.now();
  for (let seed = 1; seed <= SEQUENCES; seed++) {
    neckWhere = `gauntlet seed ${seed}`;
    const rnd = mulberry32(seed);
    const a = rnd() * 2 * Math.PI, r = 3 + rnd() * 5;
    reset(r * Math.cos(a), r * Math.sin(a));
    run(0.5 + rnd());
    const nev = 1 + Math.floor(rnd() * 4);
    for (let e = 0; e < nev; e++) {
      const z = core.zombie(0);
      if (rnd() < 0.6) {
        const target = core.bodyPos(core.bodyId(`z0_${targets[Math.floor(rnd() * targets.length)]}`));
        const ang = rnd() * 2 * Math.PI, dist = 2 + rnd() * 3;
        const origin = [target[0] + dist * Math.cos(ang), target[1] + dist * Math.sin(ang), 0.8 + rnd() * 1.2];
        core.setPlayer(origin[0], origin[1], ang + Math.PI);
        core.shoot(origin, target.map((v, k) => v - origin[k]), GUN_IMPULSE * (0.5 + rnd()));
      } else {
        const ang = rnd() * 2 * Math.PI;
        core.setPlayer(z.x + Math.cos(ang), z.y + Math.sin(ang), ang + Math.PI);
        core.shove(SHOVE_IMPULSE * (0.5 + rnd()), SHOVE_RANGE);
      }
      events++;
      core.setPlayer(0, 0, 0);
      run(rnd() * 2.5);
    }
    const before = core.zombie(0);
    run(9);
    const z = core.zombie(0);
    const closed = Math.hypot(before.x, before.y) - Math.hypot(z.x, z.y);
    if (core.nonfinite()) unstable++;
    falls += z.falls;
    getUps += z.getUps;
    if (z.brain === 'Dead') deaths++;
    else if (z.falls > 0) {
      fellSeqs++;
      // Too hurt to rise, staying down is the right outcome; fit, it must be coming again.
      const down = severe();
      hurt += down;
      if (down ? z.brain !== 'Walk' : z.brain === 'Walk' || closed >= 0.5) recovered++;
      else failures.push(`seed ${seed}: ${z.brain} h=${fmt(z.height)} tilt=${fmt(z.tiltDeg, 0)} closed ${fmt(closed)} legs ${fmt(z.strength.legR)}/${fmt(z.strength.legL)}`);
    }
  }
  const warnings = core.warnings() - warn0;
  const rate = fellSeqs ? recovered / fellSeqs : 1;
  const secs = (performance.now() - t0) / 1000;
  console.log(`      gauntlet: ${SEQUENCES} sequences, ${events} events, ${falls} falls, ${getUps} get-ups, ${deaths} deaths, ${hurt} fallen too hurt to rise, ${fmt(secs, 1)} s wall`);
  if (failures.length) console.log(`      not recovered: ${failures.slice(0, 8).join('; ')}${failures.length > 8 ? ' ...' : ''}`);
  check('brawl gauntlet', unstable === 0 && warnings === 0 && rate >= 0.9,
    `non-finite states ${unstable}, MuJoCo warnings ${warnings}, fit ones back to Walk or crawled >= 0.5 m closer in the last 9 s, too hurt ones still down: ${recovered}/${fellSeqs} sequences that fell = ${fmt(100 * rate, 1)}% (target >= 90%)`);
}

// Shotgun falls: one to three blasts to the chest or belly from where test/getup.mjs knocks bodies
// down, and the body on the floor for 12 s after.
{
  const mulberry32 = (a) => () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  for (let seed = 1; seed <= 12; seed++) {
    const rnd = mulberry32(seed);
    const a = rnd() * 2 * Math.PI, r = 3 + rnd() * 3, walk = 1 + rnd(), body = ['torso', 'waist_lower'][Math.floor(rnd() * 2)];
    reset(r * Math.cos(a), r * Math.sin(a));
    run(walk);
    neckWhere = `shotgun fall seed ${seed}`;
    for (let k = 0; k < 1 + (seed % 3); k++) {
      shootBody(body, 0, SHOTGUN_IMPULSE);
      run(0.4);
    }
    run(12);
  }
  neckWhere = null;
  const L = NECK_LIMITS;
  check('neck stays within an adult\'s range', neck.flex <= L.flex && neck.ext <= L.ext && neck.side <= L.side && neck.turn <= L.turn && neck.whole <= L.whole,
    `over the shotgun knockdown, the brawl gauntlet and 12 shotgun falls the head reached ${fmt(neck.flex, 0)} deg of flexion, ${fmt(neck.ext, 0)} of extension, ${fmt(neck.side, 0)} of side bend and ${fmt(neck.turn, 0)} of turn (adult ${L.flex}/${L.ext}/${L.side}/${L.turn}); its whole turn on the chest reached ${fmt(neck.whole, 0)} deg (need <= ${L.whole}), at ${neck.where}`);
}

const failed = results.filter((ok) => !ok).length;
console.log(failed ? `${failed} of ${results.length} checks failed` : `all ${results.length} checks passed`);
process.exit(failed ? 1 : 0);

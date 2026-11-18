import { loadCore, DT, Weapons, SHOVE_IMPULSE, SHOVE_RANGE } from './core.js';

const MAX_STEPS_PER_TICK = 40;
const STAT_WINDOW = 400;

const core = await loadCore();
const fetchText = async (name) => (await fetch(new URL(`../assets/${name}`, import.meta.url))).text();
let simStart = 0, stepsDone = 0, droppedSteps = 0;
// Set by test filmstrips: the wall clock stops driving the sim and each 'film' message steps it.
let filming = false;
const samples = [];
const actions = [];

function stats() {
  if (!samples.length) return { meanUs: 0, p95Us: 0, samples: 0 };
  const sorted = samples.map((s) => s.us).sort((a, b) => a - b);
  let total = 0, n = 0;
  for (const s of samples) { total += s.us * s.n; n += s.n; }
  return { meanUs: total / n, p95Us: sorted[Math.floor(0.95 * (sorted.length - 1))], samples: n };
}

const gaussian = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
const normalize = (v) => {
  const l = Math.hypot(v[0], v[1], v[2]);
  return [v[0] / l, v[1] / l, v[2] / l];
};

// Fires every pellet as soon as the message arrives, between ticks, and replies with each pellet's
// hit plus the pose the rays were cast against, so wounds land where the ray struck the segment.
function fire(a) {
  applyActions();
  const weapon = Weapons[a.weapon];
  const offset = a.target?.offset ?? [0, 0, 0];
  const aim = normalize(a.target
    ? core.bodyPos(core.bodyId(`z${a.target.zombie ?? 0}_${a.target.name}`)).map((v, k) => v + offset[k] - a.origin[k])
    : a.dir);
  const side = normalize(Math.abs(aim[2]) < 0.9 ? [-aim[1], aim[0], 0] : [1, 0, 0]);
  const up = [aim[1] * side[2] - aim[2] * side[1], aim[2] * side[0] - aim[0] * side[2], aim[0] * side[1] - aim[1] * side[0]];
  const shots = [];
  for (let p = 0; p < weapon.pellets; p++) {
    const s = weapon.spread * gaussian(), u = weapon.spread * gaussian();
    const dir = normalize(aim.map((v, k) => v + s * side[k] + u * up[k]));
    core.shoot(a.origin, dir, weapon.impulse);
    shots.push({ dir, ...core.lastHit() });
  }
  const pose = core.pose().slice();
  postMessage({ type: 'hit', weapon: a.weapon, origin: a.origin, shots, pose }, [pose.buffer]);
}

function applyAction(a) {
  switch (a.type) {
    case 'player': core.setPlayer(a.x, a.y, a.yaw); break;
    case 'shove': return { type: 'shoved', zombie: core.shove(SHOVE_IMPULSE, SHOVE_RANGE) };
    case 'respawn': core.respawn(a.zombie, a.x, a.y, a.yaw); break;
  }
}

function applyActions() {
  for (const a of actions.splice(0)) {
    const reply = applyAction(a);
    if (reply) postMessage(reply);
  }
}

function postFrame(n, filmed = false) {
  const pose = core.pose().slice();
  const zombies = core.zombieState().slice();
  postMessage({ type: 'frame', pose, zombies, simTime: core.time(), steps: n, droppedSteps, stats: stats(), filmed },
    [pose.buffer, zombies.buffer]);
}

function tick() {
  if (filming) return;
  applyActions();
  const due = Math.floor((performance.now() - simStart) / 1000 / DT) - stepsDone;
  const n = Math.min(due, MAX_STEPS_PER_TICK);
  if (due > n) {
    droppedSteps += due - n;
    simStart += (due - n) * DT * 1000;
  }
  if (n > 0) {
    const t0 = performance.now();
    core.step(n);
    const us = ((performance.now() - t0) * 1000) / n;
    samples.push({ us, n });
    if (samples.length > STAT_WINDOW) samples.shift();
    stepsDone += n;
  }
  postFrame(n);
}

onmessage = async ({ data }) => {
  if (data.type === 'init') {
    const [arena, humanoid] = await Promise.all([fetchText('arena.xml'), fetchText('humanoid.xml')]);
    const ngeom = core.init(arena, humanoid, data.nzombies);
    const boneBodyIds = Int32Array.from({ length: core.nzombie * data.bodies.length },
      (_, k) => core.bodyId(`z${Math.floor(k / data.bodies.length)}_${data.bodies[k % data.bodies.length]}`));
    postMessage({ type: 'ready', ngeom, nzombie: core.nzombie, stateStride: core.stateStride, geomInfo: core.geomInfo().slice(), boneBodyIds });
    simStart = performance.now();
    setInterval(tick, 1000 / 60);
  } else if (data.type === 'shoot') {
    fire(data);
  } else if (data.type === 'film') {
    filming = true;
    applyActions();
    core.step(data.steps);
    postFrame(data.steps, true);
  } else if (data.type === 'resetStats') {
    samples.length = 0;
    droppedSteps = 0;
  } else {
    actions.push(data);
  }
};
postMessage({ type: 'loaded' });

import { loadCore, DT, GUN_IMPULSE, SHOVE_IMPULSE, SHOVE_RANGE } from './core.js';

const MAX_STEPS_PER_TICK = 40;
const STAT_WINDOW = 400;

const core = await loadCore();
const fetchText = async (name) => (await fetch(new URL(`../assets/${name}`, import.meta.url))).text();
let simStart = 0, stepsDone = 0, droppedSteps = 0;
const samples = [];
const actions = [];

function stats() {
  if (!samples.length) return { meanUs: 0, p95Us: 0, samples: 0 };
  const sorted = samples.map((s) => s.us).sort((a, b) => a - b);
  let total = 0, n = 0;
  for (const s of samples) { total += s.us * s.n; n += s.n; }
  return { meanUs: total / n, p95Us: sorted[Math.floor(0.95 * (sorted.length - 1))], samples: n };
}

function applyAction(a) {
  switch (a.type) {
    case 'player': core.setPlayer(a.x, a.y, a.yaw); break;
    case 'shoot': return { type: 'hit', body: core.shoot(a.origin, a.dir, a.impulse ?? GUN_IMPULSE) };
    case 'shootBody': {
      const t = core.bodyPos(core.bodyId(`z${a.zombie ?? 0}_${a.name}`));
      return { type: 'hit', body: core.shoot(a.origin, t.map((v, k) => v - a.origin[k]), a.impulse ?? GUN_IMPULSE) };
    }
    case 'shove': return { type: 'shoved', zombie: core.shove(SHOVE_IMPULSE, SHOVE_RANGE) };
    case 'respawn': core.respawn(a.zombie, a.x, a.y, a.yaw); break;
  }
}

function tick() {
  for (const a of actions.splice(0)) {
    const reply = applyAction(a);
    if (reply) postMessage(reply);
  }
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
  const pose = core.pose().slice();
  const zombies = core.zombieState().slice();
  postMessage({ type: 'frame', pose, zombies, simTime: core.time(), steps: n, droppedSteps, stats: stats() },
    [pose.buffer, zombies.buffer]);
}

onmessage = async ({ data }) => {
  if (data.type === 'init') {
    const [arena, humanoid] = await Promise.all([fetchText('arena.xml'), fetchText('humanoid.xml')]);
    const ngeom = core.init(arena, humanoid, data.nzombies);
    postMessage({ type: 'ready', ngeom, nzombie: core.nzombie, geomInfo: core.geomInfo().slice() });
    simStart = performance.now();
    setInterval(tick, 1000 / 60);
  } else if (data.type === 'resetStats') {
    samples.length = 0;
    droppedSteps = 0;
  } else {
    actions.push(data);
  }
};
postMessage({ type: 'loaded' });

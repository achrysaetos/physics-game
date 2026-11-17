// Twitch meter: how much a body on the floor buzzes. Knocks zombies down (shotgun to the trunk,
// light shove knockdowns, a head shot corpse, a chest blast left to bleed out, the player standing
// over one in reach) and records every joint angle and every body's position each 5 ms step,
// labelled by what the brain is doing (Fallen:<activity>, GettingUp:<stage>, Crawl, Dead).
// For each label it reports:
//   hf    RMS of body-point displacement above 4 Hz, mm (what stays after a zero-phase 4 Hz low pass)
//   rev   direction reversals per second per body point, summed over x, y and z, each reversal a
//         retreat of at least kRevMm from the last extreme (a visible back-and-forth)
//   fast  the reversals that come within kFastS of the one before on that axis: a visible
//         back-and-forth quicker than 1 / (2 kFastS) = 3.3 Hz, which is a twitch
//   v>4   share of joint-velocity power above 4 Hz
//   jerk  mean point jerk after a 15 Hz low pass, m/s^3
// The first kFallS after the body goes down is labelled Falling and not checked: hitting the floor
// is sudden. A person on the floor moves smoothly and slowly, below about 3 Hz, with pauses, and
// nothing buzzes: physiological tremor moves a hand about 0.1 mm, and one pixel at 3 m is about 3 mm.
// --table, --bands and --joints print the measures, the joint-velocity spectrum and the joints and
// bodies that move most above 4 Hz per label; --trace <label> dumps the worst run of that label.
// usage: node test/twitch.mjs [--table] [--bands] [--joints] [--trace <label>] [shotgun seeds] [light seeds]
import { makeWorld } from './world.mjs';
import { DT, EYE_HEIGHT, PISTOL_IMPULSE, SHOTGUN_IMPULSE } from '../src/core.js';
import { knockdownPlan, lightKnockdown, STAGES } from './getup.mjs';
import { loadCoreEnums } from './state.mjs';
import { tuneOverrides } from './tune.mjs';
import fs from 'fs';

const argv = process.argv.slice(2);
const flag = (f) => argv.includes(f) && argv.splice(argv.indexOf(f), 1);
const showTable = flag('--table'), showBands = flag('--bands'), showJoints = flag('--joints');
const traceAt = argv.indexOf('--trace');
const traceLabel = traceAt >= 0 ? argv.splice(traceAt, 2)[1] : null;
const [shotgunSeeds = 8, lightSeeds = 8] = argv.map(Number);

const FS = 1 / DT, kHfHz = 4, kRevMm = 4, kFastS = 0.15, kFallS = 2;
const { fields: SF, down: DOWN } = await loadCoreEnums();
const JOINTS = [...fs.readFileSync(new URL('../core/deadweight.cc', import.meta.url), 'utf8')
  .split('constexpr ActuatorSpec kActuators[kActCount] = {')[1].split('};')[0].matchAll(/\{"(\w+)"/g)].map((m) => m[1]);
const BODIES = ['torso', 'head', 'waist_lower', 'pelvis', 'thigh_right', 'shin_right', 'foot_right', 'thigh_left', 'shin_left', 'foot_left',
  'upper_arm_right', 'lower_arm_right', 'hand_right', 'upper_arm_left', 'lower_arm_left', 'hand_left'];

async function world() {
  const core = await makeWorld(1);
  for (const { i, v } of tuneOverrides()) core.tune(i, v);
  core.ids = BODIES.map((n) => core.bodyId(`z0_${n}`));
  return core;
}

function label(core) {
  const z = core.zombie(0), s = core.zombieState();
  // Not yet face down, the drag rolls over onto its front first (downDrag in the core).
  if (z.brain === 'Fallen') return `Fallen:${DOWN[s[SF.down]]}${DOWN[s[SF.down]] === 'Drag' && s[SF.facing] > -0.2 ? '(roll)' : ''}`;
  if (z.brain === 'GettingUp') return `GettingUp:${STAGES[s[SF.stage]]}`;
  return z.brain;
}

// Steps n times, appending each step's label, joint angles and body positions to the trace.
function record(core, trace, n, each) {
  for (let i = 0; i < n; i++) {
    core.step(1);
    if (each) each(i);
    trace.label.push(label(core));
    trace.q.push(core.joints(0, JOINTS.length));
    trace.p.push(core.ids.map((id) => core.bodyPos(id)));
  }
}
const newTrace = (name) => ({ name, label: [], q: [], p: [] });
const onFloor = (l) => l.startsWith('Fallen') || l === 'Dead';
function markFalls(tr) {
  let upAt = 0;
  for (let i = 0; i < tr.label.length; i++) {
    if (!onFloor(tr.label[i])) upAt = i + 1;
    else if ((i - upAt) * DT < kFallS) tr.label[i] = 'Falling';
  }
}
const steps = (s) => Math.round(s / DT);
const aim = (core, name) => {
  const o = [0, 0, EYE_HEIGHT], t = core.bodyPos(core.bodyId(`z0_${name}`));
  return [o, t.map((v, k) => v - o[k])];
};

async function scenarios() {
  const core = await world();
  const out = [];
  for (let seed = 1; seed <= shotgunSeeds; seed++) {
    const { x, y, yaw, walk, body } = knockdownPlan(seed);
    core.setPlayer(0, 0, 0);
    core.respawn(0, x, y, yaw);
    core.step(steps(walk));
    core.shoot(...aim(core, body), SHOTGUN_IMPULSE);
    const tr = newTrace(`shotgun ${seed}`);
    record(core, tr, steps(20));
    out.push(tr);
  }
  for (let seed = 1; seed <= lightSeeds; seed++) {
    // Runs the knockdown up to the fall; the trace takes it from there.
    lightKnockdown(core, seed, 0);
    const tr = newTrace(`light ${seed}`);
    record(core, tr, steps(10));
    out.push(tr);
  }
  {
    // Down within reach of the player's legs: the grab.
    const { x, y, yaw, walk, body } = knockdownPlan(3);
    core.setPlayer(0, 0, 0);
    core.respawn(0, x, y, yaw);
    core.step(steps(walk));
    core.shoot(...aim(core, body), SHOTGUN_IMPULSE);
    core.step(steps(1.5));
    const z = core.zombie(0);
    const tr = newTrace('grab');
    core.setPlayer(z.x + 0.7, z.y, Math.PI);
    record(core, tr, steps(12));
    out.push(tr);
  }
  {
    core.setPlayer(0, 0, 0);
    core.respawn(0, 4, 0.3, Math.PI);
    core.step(steps(1.5));
    core.shoot(...aim(core, 'head'), PISTOL_IMPULSE);
    const tr = newTrace('corpse');
    record(core, tr, steps(8));
    out.push(tr);
  }
  {
    // A chest blast with the player standing off: down, the floor activities as the blood runs
    // out, the agony and death. Recorded from the fall to 5 s after death.
    core.setPlayer(0, 0, 0);
    core.respawn(0, 3, 0.3, Math.PI);
    core.step(steps(1.5));
    const [o] = aim(core, 'torso'), a = core.bodyPos(core.bodyId('z0_torso')), b = core.bodyPos(core.bodyId('z0_waist_lower'));
    core.shoot(o, a.map((v, k) => (v + b[k]) / 2 - o[k]), SHOTGUN_IMPULSE);
    const tr = newTrace('bleed out');
    let deadAt = -1;
    for (let i = 0; i < steps(330) && (deadAt < 0 || i < deadAt + steps(5)); i++) {
      record(core, tr, 1);
      if (deadAt < 0 && tr.label.at(-1) === 'Dead') deadAt = i;
    }
    out.push(tr);
  }
  return out;
}

// Zero-phase low pass: a second-order Butterworth run forward and back.
function lowpass(x, hz) {
  const w = Math.tan((Math.PI * hz) / FS), q = Math.SQRT1_2, n = 1 / (1 + w / q + w * w);
  const b0 = w * w * n, b1 = 2 * b0, a1 = 2 * (w * w - 1) * n, a2 = (1 - w / q + w * w) * n;
  const run = (src) => {
    const y = new Float64Array(src.length);
    let x1 = src[0], x2 = src[0], y1 = src[0], y2 = src[0];
    for (let i = 0; i < src.length; i++) {
      const v = b0 * src[i] + b1 * x1 + b0 * x2 - a1 * y1 - a2 * y2;
      x2 = x1; x1 = src[i]; y2 = y1; y1 = v; y[i] = v;
    }
    return y;
  };
  return run(run(x).reverse()).reverse();
}

function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) [re[i], re[j], im[i], im[j]] = [re[j], re[i], im[j], im[i]];
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    for (let i = 0; i < n; i += len) {
      for (let k = 0; k < len / 2; k++) {
        const c = Math.cos(ang * k), s = Math.sin(ang * k), a = i + k, b = a + len / 2;
        const tr = re[b] * c - im[b] * s, ti = re[b] * s + im[b] * c;
        re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
      }
    }
  }
}

const BANDS = [0, 1, 2, 3, 4, 6, 8, 12, 20, 50, 100];
const SEG = 256;

const stats = new Map();
const statFor = (l) => {
  if (!stats.has(l)) stats.set(l, { n: 0, hf2: 0, hfN: 0, rev: 0, fast: 0, vHi: 0, vAll: 0, jerk: 0, jerkN: 0, joint: new Float64Array(JOINTS.length), body: new Float64Array(BODIES.length), bands: new Float64Array(BANDS.length - 1) });
  return stats.get(l);
};

function analyse(tr) {
  const n = tr.label.length;
  for (let i = 0; i < n; i++) statFor(tr.label[i]).n++;
  for (let b = 0; b < BODIES.length; b++) {
    for (let k = 0; k < 3; k++) {
      const x = Float64Array.from(tr.p, (row) => row[b][k]);
      const lo = lowpass(x, kHfHz), smooth = lowpass(x, 15);
      for (let i = 0; i < n; i++) {
        const s = statFor(tr.label[i]), h = 1000 * (x[i] - lo[i]);
        s.hf2 += h * h; s.hfN++;
        s.body[b] += h * h;
        if (i >= 2 && i < n - 1) {
          s.jerk += Math.abs(smooth[i + 1] - 3 * smooth[i] + 3 * smooth[i - 1] - smooth[i - 2]) * FS * FS * FS;
          s.jerkN++;
        }
      }
      // Reversals: the point turns back once it has gone kRevMm back from its furthest reach.
      let dir = 1, ext = x[0], extAt = 0, last = -1e9;
      const turn = (i) => {
        const s = statFor(tr.label[i]);
        s.rev++;
        if ((extAt - last) * DT < kFastS) s.fast++;
        last = extAt;
      };
      for (let i = 1; i < n; i++) {
        if (dir * (x[i] - ext) > 0) ext = x[i], extAt = i;
        const mm = 1000 * (x[i] - ext);
        if (-dir * mm > kRevMm) {
          turn(i);
          dir = -dir;
          ext = x[i];
          extAt = i;
        }
      }
    }
  }
  for (let j = 0; j < JOINTS.length; j++) {
    const x = Float64Array.from(tr.q, (row) => row[j]);
    const lo = lowpass(x, kHfHz);
    for (let i = 1; i < n; i++) {
      const s = statFor(tr.label[i]);
      const v = (x[i] - x[i - 1]) * FS, vl = (lo[i] - lo[i - 1]) * FS, hd = (180 / Math.PI) * (x[i] - lo[i]);
      s.vAll += v * v; s.vHi += (v - vl) * (v - vl);
      s.joint[j] += hd * hd;
    }
    // Power spectra of the joint velocity over runs of one label, Hann-windowed 1.28 s segments.
    let start = 0;
    for (let i = 1; i <= n; i++) {
      if (i < n && tr.label[i] === tr.label[start]) continue;
      const s = statFor(tr.label[start]);
      for (let a = start + 1; a + SEG <= i; a += SEG / 2) {
        const re = new Float64Array(SEG), im = new Float64Array(SEG);
        for (let k = 0; k < SEG; k++) re[k] = (x[a + k] - x[a + k - 1]) * FS * (0.5 - 0.5 * Math.cos((2 * Math.PI * k) / (SEG - 1)));
        fft(re, im);
        for (let k = 1; k < SEG / 2; k++) {
          const f = (k * FS) / SEG, p = re[k] * re[k] + im[k] * im[k];
          const band = BANDS.findIndex((edge, e) => e > 0 && f < edge) - 1;
          if (band >= 0) s.bands[band] += p;
        }
      }
      start = i;
    }
  }
}

const fmt = (x, d = 1) => Number(x).toFixed(d);
const traces = await scenarios();
for (const tr of traces) markFalls(tr), analyse(tr);
if (traceLabel) {
  // Per-step dump, for plotting, of the run of that label with the most motion above kHfHz: time,
  // each body's position, each joint's angle.
  let worst = null;
  for (const tr of traces) {
    const hf = new Float64Array(tr.label.length);
    for (let b = 0; b < BODIES.length; b++) {
      for (let k = 0; k < 3; k++) {
        const x = Float64Array.from(tr.p, (row) => row[b][k]), lo = lowpass(x, kHfHz);
        for (let i = 0; i < x.length; i++) hf[i] += (x[i] - lo[i]) ** 2;
      }
    }
    for (let i0 = 0; i0 < tr.label.length; i0++) {
      if (tr.label[i0] !== traceLabel || tr.label[i0 - 1] === traceLabel) continue;
      let i1 = i0, sum = 0;
      while (i1 < tr.label.length && tr.label[i1] === traceLabel) sum += hf[i1++];
      if (i1 - i0 >= 100 && (!worst || sum / (i1 - i0) > worst.score)) worst = { tr, i0, i1, score: sum / (i1 - i0) };
    }
  }
  const { tr, i0, i1 } = worst;
  console.log(`# ${tr.name} steps ${i0}..${i1}`);
  for (let i = i0; i < i1; i++) console.log([fmt(i * DT, 3), ...tr.p[i].flat().map((v) => fmt(v, 5)), ...tr.q[i].map((v) => fmt(v, 5))].join('\t'));
  process.exit(0);
}

const rows = [...stats.entries()].filter(([l]) => l !== 'Walk').sort(([a], [b]) => a.localeCompare(b)).map(([l, s]) => {
  const secs = s.n * DT;
  const worstBody = s.body.reduce((best, v, b) => (v > s.body[best] ? b : best), 0);
  const worstJoint = s.joint.reduce((best, v, j) => (v > s.joint[best] ? j : best), 0);
  return {
    label: l, secs, hf: Math.sqrt(s.hf2 / s.hfN), rev: s.rev / secs / BODIES.length, fast: s.fast / secs / BODIES.length, vhi: s.vHi / s.vAll, jerk: s.jerk / s.jerkN,
    worstBody: `${BODIES[worstBody]} ${fmt(Math.sqrt(s.body[worstBody] / (s.hfN / BODIES.length / 3)))}`,
    worstJoint: `${JOINTS[worstJoint]} ${fmt(Math.sqrt(s.joint[worstJoint] / s.n))}`, bands: s.bands,
  };
});

if (showTable) {
  console.log(`label                 secs    hf mm   rev/s  fast/s   v>4Hz    jerk   worst body (hf mm)        worst joint (hf deg)`);
  for (const r of rows) {
    console.log(`${r.label.padEnd(20)} ${fmt(r.secs).padStart(6)} ${fmt(r.hf, 2).padStart(8)} ${fmt(r.rev, 2).padStart(7)} ${fmt(r.fast, 2).padStart(7)} ${fmt(100 * r.vhi, 0).padStart(6)}% ${fmt(r.jerk, 0).padStart(7)}   ${r.worstBody.padEnd(24)}  ${r.worstJoint}`);
  }
}
if (showJoints) {
  console.log('joints with the most motion above 4 Hz (deg RMS), and bodies (mm RMS)');
  for (const [l, s] of [...stats.entries()].sort(([a], [b]) => a.localeCompare(b))) {
    const top = [...s.joint].map((v, j) => [JOINTS[j], Math.sqrt(v / s.n)]).sort((a, b) => b[1] - a[1]).slice(0, 5);
    const topB = [...s.body].map((v, j) => [BODIES[j], Math.sqrt(v / (s.hfN / BODIES.length / 3))]).sort((a, b) => b[1] - a[1]).slice(0, 4);
    console.log(`${l.padEnd(20)} ${top.map(([n, v]) => `${n} ${fmt(v)}`).join(', ')} | ${topB.map(([n, v]) => `${n} ${fmt(v)}`).join(', ')}`);
  }
}
if (showBands) {
  console.log(`joint-velocity power share by band (Hz): ${BANDS.slice(0, -1).map((b, k) => `${b}-${BANDS[k + 1]}`).join(' ')}`);
  for (const r of rows) {
    const tot = r.bands.reduce((a, b) => a + b, 0);
    if (tot > 0) console.log(`${r.label.padEnd(20)} ${[...r.bands].map((p) => fmt((100 * p) / tot, 0).padStart(4)).join(' ')}`);
  }
}

let fails = 0;
const check = (name, ok, detail) => {
  if (!ok) fails++;
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}  ${detail}`);
};
const floor = rows.filter((r) => r.secs >= 1 && r.label !== 'Falling');
const worst = (key) => floor.reduce((a, b) => (b[key] > a[key] ? b : a));
const hfBar = 1.5, fastBar = 0.3, vhiBar = 0.15;
check('no buzz on the floor', worst('hf').hf < hfBar, `worst ${worst('hf').label}: ${fmt(worst('hf').hf, 2)} mm RMS above ${kHfHz} Hz (need < ${hfBar})`);
check('no back-and-forth twitching', worst('fast').fast < fastBar, `worst ${worst('fast').label}: ${fmt(worst('fast').fast, 2)} reversals/s per body point within ${kFastS} s of the last (need < ${fastBar})`);
check('joint motion is slow', worst('vhi').vhi < vhiBar, `worst ${worst('vhi').label}: ${fmt(100 * worst('vhi').vhi, 0)}% of joint-velocity power above ${kHfHz} Hz (need < ${100 * vhiBar}%)`);
process.exit(fails ? 1 : 0);

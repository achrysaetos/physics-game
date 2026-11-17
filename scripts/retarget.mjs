// Retargets CMU motion-capture clips onto the humanoid's hinge joints and writes core/clips.h, and
// the get-up clips as whole-body poses to optimize/data/getup-<trial>.tsv for `dwopt bake`.
// usage: node scripts/retarget.mjs
// Downloads each BVH (CMU Graphics Lab Motion Capture Database, BVH conversion by una-dinosauria)
// into .build/cmu/, then per frame: segment orientations from the BVH, corrected for the two
// skeletons' different rest poses, then the humanoid joint angles that best reproduce each
// segment's orientation relative to its parent (arms: the upper and lower arm directions),
// fitted by damped Gauss-Newton over the joint's own axes and clamped to its range.
import fs from 'fs';
import path from 'path';
import { execFileSync } from 'child_process';

const root = path.dirname(path.dirname(new URL(import.meta.url).pathname));
const MIRROR = 'https://raw.githubusercontent.com/una-dinosauria/cmu-mocap/master/data';
const RATE = 30;

// name: C++ identifier suffix. trial: CMU subject_trial. from/to: seconds in the source.
// cycle: cut one gait cycle, from a right heel strike (right hip at its most flexed) to the next.
const CLIPS = [
  { name: 'Walk', trial: '02_01', from: 0.2, to: 2.9, cycle: true },
];
// Getting up from the floor (subject 140): 01 starts face down, 08 face up.
const GETUPS = [
  { trial: '140_01', from: 0.3, to: 4.6 },
  { trial: '140_08', from: 0.3, to: 6.0 },
];

function cycle(frames) {
  const hip = frames.map((f) => f[5]), w = 8;
  const strikes = hip.map((_, i) => i).filter((i) => i >= w && i < hip.length - w && hip.slice(i - w, i + w + 1).every((v) => v >= hip[i]));
  if (strikes.length < 2) throw new Error('no full gait cycle');
  return frames.slice(strikes[0], strikes[1]);
}

const deg = Math.PI / 180;
const mat = {
  mul: (a, b) => [0, 1, 2].flatMap((i) => [0, 1, 2].map((j) => a[3 * i] * b[j] + a[3 * i + 1] * b[3 + j] + a[3 * i + 2] * b[6 + j])),
  T: (a) => [a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]],
  vec: (a, v) => [0, 1, 2].map((i) => a[3 * i] * v[0] + a[3 * i + 1] * v[1] + a[3 * i + 2] * v[2]),
  axis(ax, t) {
    const [x, y, z] = norm(ax), c = Math.cos(t), s = Math.sin(t), k = 1 - c;
    return [c + x * x * k, x * y * k - z * s, x * z * k + y * s, y * x * k + z * s, c + y * y * k, y * z * k - x * s, z * x * k - y * s, z * y * k + x * s, c + z * z * k];
  },
};
const I3 = [1, 0, 0, 0, 1, 0, 0, 0, 1];
function norm(v) {
  const n = Math.hypot(...v);
  return v.map((x) => x / n);
}
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
// Smallest rotation taking unit vector a onto unit vector b.
function between(a, b) {
  const c = cross(a, b), s = Math.hypot(...c);
  return s < 1e-9 ? I3 : mat.axis(c, Math.atan2(s, dot(a, b)));
}

// BVH axes are x left, y up, z forward; the humanoid's are x forward, y left, z up.
const C = [0, 0, 1, 1, 0, 0, 0, 1, 0];
const toH = (R) => mat.mul(mat.mul(C, R), mat.T(C));
const vecH = (v) => mat.vec(C, v);

function parseBVH(text) {
  const joints = [], stack = [];
  const lines = text.split('\n');
  let i = 0;
  for (; !lines[i].startsWith('MOTION'); i++) {
    const t = lines[i].trim().split(/\s+/);
    if (t[0] === 'ROOT' || t[0] === 'JOINT' || t[0] === 'End') {
      joints.push({ name: t[0] === 'End' ? `${stack.at(-1).name}_end` : t[1], parent: stack.at(-1) ?? null, channels: [], children: [] });
      stack.at(-1)?.children.push(joints.at(-1));
    } else if (t[0] === '{') stack.push(joints.at(-1));
    else if (t[0] === '}') stack.pop();
    else if (t[0] === 'OFFSET') joints.at(-1).offset = t.slice(1, 4).map(Number);
    else if (t[0] === 'CHANNELS') joints.at(-1).channels = t.slice(2);
  }
  const frameTime = Number(lines[i + 2].split(':')[1]);
  const frames = lines.slice(i + 3).filter((l) => l.trim()).map((l) => l.trim().split(/\s+/).map(Number));
  return { joints: Object.fromEntries(joints.map((j) => [j.name, j])), list: joints, frameTime, frames };
}

// World orientation (humanoid axes) of every BVH joint, and the root position, for one frame.
function pose(bvh, values) {
  const G = {};
  let k = 0, rootPos = null;
  for (const j of bvh.list) {
    let R = I3;
    for (const ch of j.channels) {
      const v = values[k++];
      if (ch.endsWith('position')) continue;
      R = mat.mul(R, mat.axis(ch[0] === 'X' ? [1, 0, 0] : ch[0] === 'Y' ? [0, 1, 0] : [0, 0, 1], v * deg));
    }
    if (!j.parent) rootPos = vecH(values.slice(0, 3));
    G[j.name] = j.parent ? mat.mul(G[j.parent.name], R) : R;
  }
  for (const n in G) G[n] = toH(G[n]);
  return { G, rootPos };
}

// The humanoid, from assets/humanoid.xml: joint axes per body, in actuator order.
const xml = fs.readFileSync(path.join(root, 'assets/humanoid.xml'), 'utf8');
const classRange = { hip_x: [-30, 10], hip_z: [-60, 35], hip_y: [-150, 20], knee: [-160, 2], ankle_y: [-50, 50], ankle_x: [-50, 50], shoulder: [-85, 60], elbow: [-100, 50] };
const classAxis = { hip_y: [0, 1, 0], knee: [0, -1, 0], ankle_y: [0, 1, 0] };
function joint(name) {
  const tag = xml.match(new RegExp(`<joint name="${name}"[^>]*>`))[0];
  const attr = (a) => tag.match(new RegExp(`${a}="([^"]*)"`))?.[1];
  const cls = attr('class');
  return {
    axis: attr('axis') ? attr('axis').split(/\s+/).map(Number) : classAxis[cls],
    range: (attr('range') ? attr('range').split(/\s+/).map(Number) : classRange[cls]).map((x) => x * deg),
  };
}
const ACT = ['abdomen_z', 'abdomen_y', 'abdomen_x', 'hip_x_right', 'hip_z_right', 'hip_y_right', 'knee_right', 'ankle_y_right', 'ankle_x_right',
  'hip_x_left', 'hip_z_left', 'hip_y_left', 'knee_left', 'ankle_y_left', 'ankle_x_left', 'shoulder1_right', 'shoulder2_right', 'elbow_right',
  'shoulder1_left', 'shoulder2_left', 'elbow_left'];
const J = ACT.map(joint);
const chain = (q, idx) => idx.reduce((R, a) => mat.mul(R, mat.axis(J[a].axis, q[a])), I3);

// Damped Gauss-Newton on q[idx] for residual r(q), warm-started in q.
function fit(q, idx, residual) {
  for (let it = 0; it < 8; it++) {
    const r0 = residual(q);
    const Jm = idx.map((a) => {
      const qh = q.slice();
      qh[a] += 1e-5;
      return residual(qh).map((v, i) => (v - r0[i]) / 1e-5);
    });
    const n = idx.length, A = [], g = [];
    for (let i = 0; i < n; i++) {
      g.push(-dot3n(Jm[i], r0));
      A.push(idx.map((_, j) => dot3n(Jm[i], Jm[j]) + (i === j ? 1e-4 : 0)));
    }
    const dq = solve(A, g);
    idx.forEach((a, i) => (q[a] = Math.min(J[a].range[1], Math.max(J[a].range[0], q[a] + dq[i]))));
  }
  return q;
}
const dot3n = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
function solve(A, b) {
  const n = b.length, M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = M[r][c] / M[c][c];
      for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  return M.map((r, i) => r[n] / r[i]);
}
const orientResidual = (idx, target) => (q) => {
  const R = chain(q, idx);
  return R.map((v, i) => v - target[i]);
};

// Rest-pose bone directions: BVH (child offset, humanoid axes) and humanoid (child body position).
const humanoidBone = { thigh: [0, 0.01, -0.4], shin: [0, 0, -0.39], foot: [1, 0, 0] };
const upperArm = { right: norm([1, -1, -1]), left: norm([1, 1, -1]) };
const lowerArm = { right: norm([1, 1, 1]), left: norm([1, -1, 1]) };

// Humanoid body tree from assets/humanoid.xml: parent, position in parent, joints (actuator index).
const BODIES = {
  torso: [null, [0, 0, 0], []],
  head: ['torso', [0, 0, 0.19], []],
  waist_lower: ['torso', [-0.01, 0, -0.26], [0, 1]],
  pelvis: ['waist_lower', [0, 0, -0.165], [2]],
  thigh_right: ['pelvis', [0, -0.1, -0.04], [3, 4, 5]],
  shin_right: ['thigh_right', [0, 0.01, -0.4], [6]],
  foot_right: ['shin_right', [0, 0, -0.39], [7, 8]],
  toe_right: ['foot_right', [0.14, -0.03, 0], []],
  thigh_left: ['pelvis', [0, 0.1, -0.04], [9, 10, 11]],
  shin_left: ['thigh_left', [0, -0.01, -0.4], [12]],
  foot_left: ['shin_left', [0, 0, -0.39], [13, 14]],
  toe_left: ['foot_left', [0.14, 0.03, 0], []],
  upper_arm_right: ['torso', [0, -0.17, 0.06], [15, 16]],
  lower_arm_right: ['upper_arm_right', [0.18, -0.18, -0.18], [17]],
  hand_right: ['lower_arm_right', [0.18, 0.18, 0.18], []],
  upper_arm_left: ['torso', [0, 0.17, 0.06], [18, 19]],
  lower_arm_left: ['upper_arm_left', [0.18, 0.18, -0.18], [20]],
  hand_left: ['lower_arm_left', [0.18, -0.18, 0.18], []],
};
// World body positions for joint angles q, torso orientation R at the origin.
function fk(q, R) {
  const X = {};
  for (const [name, [parent, p, joints]] of Object.entries(BODIES)) {
    const P = parent ? X[parent] : { pos: [0, 0, 0], R };
    const pos = mat.vec(P.R, p).map((v, i) => v + P.pos[i]);
    X[name] = { pos, R: mat.mul(P.R, chain(q, joints)) };
  }
  return Object.fromEntries(Object.entries(X).map(([n, x]) => [n, x.pos]));
}

// Source joint positions relative to the hips, scaled to the humanoid, humanoid axes.
function sourcePoints(bvh, G, scale) {
  const P = { Hips: [0, 0, 0] };
  for (const j of bvh.list) {
    if (!j.parent) continue;
    P[j.name] = mat.vec(G[j.parent.name], vecH(j.offset)).map((v, i) => v * scale + P[j.parent.name][i]);
  }
  return P;
}
const SOURCE_BONES = [['Hips', 'LowerBack'], ['LowerBack', 'Spine'], ['Spine', 'Spine1'], ['Spine1', 'Neck1'], ['Neck1', 'Head'],
  ...['Left', 'Right'].flatMap((S) => [['Hips', `${S}UpLeg`], [`${S}UpLeg`, `${S}Leg`], [`${S}Leg`, `${S}Foot`], [`${S}Foot`, `${S}ToeBase`],
    ['Spine1', `${S}Arm`], [`${S}Arm`, `${S}ForeArm`], [`${S}ForeArm`, `${S}Hand`]])];
const HUMANOID_BONES = Object.entries(BODIES).filter(([, [p]]) => p).map(([n, [p]]) => [p, n]);
// Pairs whose relative position must agree after retargeting: [source joint, humanoid body].
const CHECKS = [['RightFoot', 'foot_right'], ['LeftFoot', 'foot_left'], ['RightHand', 'hand_right'], ['LeftHand', 'hand_left']];

function retarget(bvh) {
  const bone = (n) => norm(vecH(bvh.joints[n].children[0].offset));
  const legSeg = (side) => {
    const S = side === 'right' ? 'Right' : 'Left';
    const foot = vecH(bvh.joints[`${S}ToeBase`].offset);
    return {
      thigh: [`${S}UpLeg`, between(norm(humanoidBone.thigh), bone(`${S}UpLeg`))],
      shin: [`${S}Leg`, between(norm(humanoidBone.shin), bone(`${S}Leg`))],
      foot: [`${S}Foot`, between(humanoidBone.foot, norm([foot[0], foot[1], 0]))],
    };
  };
  const legs = { right: legSeg('right'), left: legSeg('left') };
  const legScale = 0.79 / (Math.hypot(...bvh.joints.LeftLeg.offset) + Math.hypot(...bvh.joints.LeftFoot.offset));
  const step = Math.max(1, Math.round(1 / RATE / bvh.frameTime));
  const out = [], views = [], poses = [];
  const toHips2 = (P, o) => Object.fromEntries(Object.entries(P).map(([n, p]) => [n, p.map((v, i) => v - o[i])]));
  const q = new Array(ACT.length).fill(0);
  for (let f = 0; f < bvh.frames.length; f += step) {
    const { G, rootPos } = pose(bvh, bvh.frames[f]);
    const seg = (n, A) => mat.mul(G[n], A);
    const pelvis = G.Hips, torso = G.Spine1;
    fit(q, [0, 1, 2], orientResidual([0, 1, 2], mat.mul(mat.T(torso), pelvis)));
    for (const [side, o] of [['right', 3], ['left', 9]]) {
      const L = legs[side];
      const thigh = seg(...L.thigh), shin = seg(...L.shin), foot = seg(...L.foot);
      fit(q, [o, o + 1, o + 2], orientResidual([o, o + 1, o + 2], mat.mul(mat.T(pelvis), thigh)));
      fit(q, [o + 3], orientResidual([o + 3], mat.mul(mat.T(thigh), shin)));
      fit(q, [o + 4, o + 5], orientResidual([o + 4, o + 5], mat.mul(mat.T(shin), foot)));
    }
    for (const [side, o, S] of [['right', 15, 'Right'], ['left', 18, 'Left']]) {
      const u = mat.vec(mat.T(torso), mat.vec(G[`${S}Arm`], bone(`${S}Arm`)));
      const l = mat.vec(mat.T(torso), mat.vec(G[`${S}ForeArm`], bone(`${S}ForeArm`)));
      fit(q, [o, o + 1, o + 2], (qq) => {
        const R = chain(qq, [o, o + 1]);
        const uh = mat.vec(R, upperArm[side]), lh = mat.vec(mat.mul(R, mat.axis(J[o + 2].axis, qq[o + 2])), lowerArm[side]);
        return [...uh.map((v, i) => v - u[i]), ...lh.map((v, i) => v - l[i])];
      });
    }
    // Torso world "up" and "forward" z components describe lying, kneeling and standing.
    const hum = fk(q, torso), src = sourcePoints(bvh, G, legScale);
    const toHips = (p, o) => p.map((v, i) => v - o[i]);
    const err = CHECKS.map(([a, b]) => Math.hypot(...toHips(toHips(hum[b], hum.pelvis), src[a]).map((v, i) => v + src.Hips[i])));
    views.push({ hum: toHips2(hum, hum.pelvis), src, err, height: rootPos[2] * legScale });
    out.push([...q, rootPos[2] * legScale, torso[8], torso[6]]);
    poses.push({ q: q.slice(), torso, root: rootPos.map((v) => v * legScale) });
  }
  return { out, views, poses };
}

const views = {};
const cache = path.join(root, '.build/cmu');
fs.mkdirSync(cache, { recursive: true });
function loadBVH(trial) {
  const file = path.join(cache, `${trial}.bvh`);
  if (!fs.existsSync(file)) {
    const [s] = trial.split('_');
    // curl, unlike Node's fetch, honors HTTPS_PROXY.
    execFileSync('curl', ['-sSf', '-o', file, `${MIRROR}/${s.padStart(3, '0')}/${trial}.bvh`]);
  }
  return parseBVH(fs.readFileSync(file, 'utf8'));
}
// Rotation matrix to unit quaternion (w, x, y, z).
function quat(R) {
  const [a, b, c, d, e, f, g, h, i] = R, t = a + e + i;
  let q;
  if (t > 0) { const s = 2 * Math.sqrt(1 + t); q = [s / 4, (h - f) / s, (c - g) / s, (d - b) / s]; }
  else if (a > e && a > i) { const s = 2 * Math.sqrt(1 + a - e - i); q = [(h - f) / s, s / 4, (b + d) / s, (c + g) / s]; }
  else if (e > i) { const s = 2 * Math.sqrt(1 + e - a - i); q = [(c - g) / s, (b + d) / s, s / 4, (f + h) / s]; }
  else { const s = 2 * Math.sqrt(1 + i - a - e); q = [(d - b) / s, (c + g) / s, (f + h) / s, s / 4]; }
  return q[0] < 0 ? q.map((v) => -v) : q;
}
// One line per frame: time, the 21 fitted joints in actuator order, the torso's world quaternion,
// the hips' world position (m).
for (const clip of GETUPS) {
  const { poses } = retarget(loadBVH(clip.trial));
  const a = Math.round(clip.from * RATE), b = Math.round(clip.to * RATE);
  const lines = poses.slice(a, b).map((p, k) => [(k / RATE).toFixed(4), ...p.q.map((v) => v.toFixed(4)), ...quat(p.torso).map((v) => v.toFixed(5)), ...p.root.map((v) => v.toFixed(4))].join(' '));
  fs.mkdirSync(path.join(root, 'optimize/data'), { recursive: true });
  fs.writeFileSync(path.join(root, `optimize/data/getup-${clip.trial}.tsv`), `${lines.join('\n')}\n`);
  console.log(`getup ${clip.trial}: ${lines.length} frames to optimize/data/getup-${clip.trial}.tsv`);
}
let header = `// Generated by scripts/retarget.mjs from the CMU Graphics Lab Motion Capture Database
// (mocap.cs.cmu.edu, free for all uses). Do not edit by hand.
// Each frame: ${ACT.length} joint angles in actuator order (rad), then pelvis height (m), and the
// z components of the torso's up and forward axes. ${RATE} frames per second.
#pragma once

constexpr int kClipRate = ${RATE};
constexpr int kClipWidth = ${ACT.length + 3};
`;
for (const clip of CLIPS) {
  const r = retarget(loadBVH(clip.trial)), a = Math.round(clip.from * RATE), b = Math.round(clip.to * RATE);
  let frames = r.out.slice(a, b);
  views[clip.name] = r.views.slice(a, b);
  if (clip.cycle) frames = cycle(frames);
  header += `\n// CMU trial ${clip.trial}, ${clip.cycle ? 'one gait cycle from a right heel strike within ' : ''}${clip.from}-${clip.to} s.\nconstexpr float kClip${clip.name}[${frames.length}][kClipWidth] = {\n`;
  header += frames.map((f) => `    {${f.map((v) => v.toFixed(4)).join(', ')}},`).join('\n');
  header += '\n};\n';
  const errs = CHECKS.map((_, k) => views[clip.name].map((v) => v.err[k]));
  const stat = (e) => `${(100 * e.reduce((s, x) => s + x, 0) / e.length).toFixed(1)}/${(100 * Math.max(...e)).toFixed(1)}`;
  console.log(`${clip.name.padEnd(6)} ${clip.trial} ${frames.length} frames; feet and hands vs source, relative to pelvis, mean/max cm: ${CHECKS.map(([n], k) => `${n} ${stat(errs[k])}`).join(', ')}`);
}
fs.writeFileSync(path.join(root, 'core/clips.h'), header);
console.log('wrote core/clips.h');

// --view <clip> <out.png>: source (grey) beside retarget (green), side and front views.
const viewAt = process.argv.indexOf('--view');
if (viewAt > 0) {
  const [name, out] = process.argv.slice(viewAt + 1);
  const { createRequire } = await import('module');
  const { chromium } = createRequire(import.meta.url)('playwright');
  const vs = views[name], n = 16, S = 90;
  const line = (P, bones, ax, ox, oy, color) => bones.filter(([a, b]) => P[a] && P[b]).map(([a, b]) =>
    `<line x1="${ox + S * P[a][ax]}" y1="${oy - S * P[a][2]}" x2="${ox + S * P[b][ax]}" y2="${oy - S * P[b][2]}" stroke="${color}" stroke-width="3" stroke-linecap="round"/>`).join('');
  const cells = Array.from({ length: n }, (_, i) => {
    const k = Math.round((i * (vs.length - 1)) / (n - 1)), v = vs[k], oy = 30 + S * (v.height + 0.1);
    return `<figure><svg width="300" height="${S * 2.1}">${[0, 1].map((ax) =>
      line(v.src, SOURCE_BONES, ax, 75 + 150 * ax, oy, '#999') + line(v.hum, HUMANOID_BONES, ax, 75 + 150 * ax, oy, '#6c6')).join('')}
      <line x1="0" x2="300" y1="${oy + S * 0}" y2="${oy}" stroke="#444" stroke-dasharray="4"/></svg>
      <figcaption>${(k / RATE).toFixed(2)} s</figcaption></figure>`;
  }).join('');
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1200, height: 100 } });
  await page.setContent(`<style>body{margin:0;background:#111;color:#ddd;font:12px monospace}main{display:grid;grid-template-columns:repeat(4,300px)}figure{margin:0}</style>
    <h3>${name}: source grey, humanoid green; left side view, right front view; pelvis at the hip height</h3><main>${cells}</main>`);
  await page.screenshot({ path: out, fullPage: true });
  await browser.close();
  console.log(`view ${out}`);
}

// Fits the shoulders' skin weights. Linear blend skinning stretches the armpit and crushes the
// top of the shoulder once the arm turns far from the modelled pose, because the skin between
// chest and arm can only travel on the straight chord between where the two bones carry it. Each
// shoulder gets a helper bone that turns half way between chest and arm about the shoulder joint
// (src/zombies.js), so blended skin follows an arc, and the weights of the skin around the joint
// over chest, helper and arm are fitted by gradient descent to keep every triangle's edges near
// their modelled length over poses recorded in play, while skin that rode one bone alone stays
// within a few millimeters of it.
// usage: node scripts/fit-shoulders.mjs frames-a.json [frames-c.json ...] [--check frames-b.json]
//   frames files come from: NODE_PATH=$(npm root -g) SCENE=a node test/stretch.mjs '' frames-a.json
import fs from 'fs';
import path from 'path';

const VISUAL = path.join(path.dirname(new URL(import.meta.url).pathname), '..', 'assets', 'visual');
// Skin within REACH m of a shoulder joint may change weights; FIDELITY weighs keeping skin that
// rode one bone on it against evening out stretch; ITERATIONS of gradient descent.
const REACH = 0.2, FIDELITY = 100, ITERATIONS = 2500, SMOOTH = 0.02, MAX_FRAMES = 220;
const args = process.argv.slice(2), at = args.indexOf('--check');
const fitFiles = at < 0 ? args : args.slice(0, at), checkFiles = at < 0 ? [] : args.slice(at + 1);
const load = (f) => JSON.parse(fs.readFileSync(f, 'utf8'));
const scenes = fitFiles.map(load), checks = checkFiles.map(load);
const { pos, idx, segments, joints } = scenes[0];
const nv = pos.length / 3, nt = idx.length / 3;
// Frames recorded with the helpers in place list them after the segments; only the segments count here.
const firstHelper = segments.findIndex((n) => n.startsWith('shoulder_')), nseg = firstHelper < 0 ? segments.length : firstHelper;

// The modelled weights, from body.bin: the fit starts from them every run, so it is repeatable.
const bin = fs.readFileSync(path.join(VISUAL, 'body.bin'));
const skinIndex = new Uint8Array(bin.buffer, bin.byteOffset + 32 * nv, 4 * nv), skinWeight = new Uint8Array(bin.buffer, bin.byteOffset + 36 * nv, 4 * nv);
const chest = segments.indexOf('torso');
const arms = [segments.indexOf('upper_arm_right'), segments.indexOf('upper_arm_left')];
const J = arms.map((a) => joints[a]);
const BASIS = 3; // chest, helper, arm

const mul = (a, b) => {
  const o = new Float64Array(16);
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) { let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k]; o[c * 4 + r] = s; }
  return o;
};
const app = (m, x, y, z) => [m[0] * x + m[4] * y + m[8] * z + m[12], m[1] * x + m[5] * y + m[9] * z + m[13], m[2] * x + m[6] * y + m[10] * z + m[14]];
function quat(m) {
  const m00 = m[0], m01 = m[4], m02 = m[8], m10 = m[1], m11 = m[5], m12 = m[9], m20 = m[2], m21 = m[6], m22 = m[10], tr = m00 + m11 + m22;
  if (tr > 0) { const s = 0.5 / Math.sqrt(tr + 1); return [(m21 - m12) * s, (m02 - m20) * s, (m10 - m01) * s, 0.25 / s]; }
  if (m00 > m11 && m00 > m22) { const s = 2 * Math.sqrt(1 + m00 - m11 - m22); return [0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s]; }
  if (m11 > m22) { const s = 2 * Math.sqrt(1 + m11 - m00 - m22); return [(m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s]; }
  const s = 2 * Math.sqrt(1 + m22 - m00 - m11);
  return [(m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s];
}
function rotation([x, y, z, w]) {
  const m = new Float64Array(16);
  m[0] = 1 - 2 * (y * y + z * z); m[1] = 2 * (x * y + z * w); m[2] = 2 * (x * z - y * w);
  m[4] = 2 * (x * y - z * w); m[5] = 1 - 2 * (x * x + z * z); m[6] = 2 * (y * z + x * w);
  m[8] = 2 * (x * z + y * w); m[9] = 2 * (y * z - x * w); m[10] = 1 - 2 * (x * x + y * y); m[15] = 1;
  return m;
}
// The helper's skinning matrix, as src/zombies.js builds it: the chest's and the arm's rotations
// halved, and the shoulder joint where the two carry it on average.
function helper(Kc, Ka, j) {
  let a = quat(Kc), b = quat(Ka);
  if (a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] < 0) b = b.map((x) => -x);
  const q = a.map((x, k) => x + b[k]), n = Math.hypot(...q), R = rotation(q.map((x) => x / n));
  const pc = app(Kc, ...j), pa = app(Ka, ...j), rj = app(R, ...j);
  for (let k = 0; k < 3; k++) R[12 + k] = (pc[k] + pa[k]) / 2 - rj[k];
  return R;
}

const posKey = new Map(), pid = new Int32Array(nv);
for (let v = 0; v < nv; v++) {
  const k = `${Math.round(pos[3 * v] * 1e5)},${Math.round(pos[3 * v + 1] * 1e5)},${Math.round(pos[3 * v + 2] * 1e5)}`;
  if (!posKey.has(k)) posKey.set(k, posKey.size);
  pid[v] = posKey.get(k);
}
const dist = (v, j) => Math.hypot(pos[3 * v] - j[0], pos[3 * v + 1] - j[1], pos[3 * v + 2] - j[2]);
const dense = new Float64Array(nv * nseg);
for (let v = 0; v < nv; v++) for (let j = 0; j < 4; j++) dense[v * nseg + skinIndex[4 * v + j]] += skinWeight[4 * v + j] / 255;

// The skin that is measured: every triangle within 15 cm of a shoulder joint.
const measured = [];
for (let t = 0; t < nt; t++) if ([0, 1, 2].some((c) => J.some((j) => dist(idx[3 * t + c], j) < 0.15))) measured.push(t);
const used = new Set(measured.flatMap((t) => [idx[3 * t], idx[3 * t + 1], idx[3 * t + 2]]));
// The skin that may change: on one side, carried by its chest and arm.
const side = new Int8Array(nv).fill(-1), share = new Float64Array(nv), vars = [];
for (let v = 0; v < nv; v++) {
  for (let s = 0; s < 2; s++) {
    const sh = dense[v * nseg + chest] + dense[v * nseg + arms[s]];
    if (dist(v, J[s]) > REACH || sh < 0.05 || dense[v * nseg + arms[1 - s]] > 0) continue;
    if ((s === 0 && pos[3 * v + 1] > 0.02) || (s === 1 && pos[3 * v + 1] < -0.02)) continue;
    side[v] = s;
    share[v] = sh;
    vars.push(v);
  }
}
// Weights over [chest, helper, arm] as fractions of the vertex's share, from the modelled split.
const W = new Float64Array(BASIS * nv);
for (const v of vars) {
  W[3 * v] = dense[v * nseg + chest] / share[v];
  W[3 * v + 2] = dense[v * nseg + arms[side[v]]] / share[v];
}
// Skin that rode one bone alone in the model is held to it: 0 chest, 2 arm, -1 free.
const home = new Map(vars.map((v) => { const a = W[3 * v + 2]; return [v, a >= 0.9 ? 2 : a <= 0.1 ? 0 : -1]; }));

// Per frame, where each measured vertex is carried by the bones it keeps, and by each basis bone.
function prepare(list) {
  const frames = list.flatMap((sc) => sc.frames.map((fr) => fr.map((m, b) => mul(m, sc.boneInverses[b]))));
  const step = Math.max(1, Math.ceil(frames.length / MAX_FRAMES)), poses = frames.filter((_, k) => k % step === 0), nf = poses.length;
  const fixed = new Map(), carry = new Map();
  for (const v of used) {
    fixed.set(v, new Float64Array(3 * nf));
    if (side[v] >= 0) carry.set(v, new Float64Array(9 * nf));
  }
  poses.forEach((K, f) => {
    const H = arms.map((a, s) => helper(K[chest], K[a], J[s]));
    for (const v of used) {
      const x = pos[3 * v], y = pos[3 * v + 1], z = pos[3 * v + 2], F = fixed.get(v), s = side[v];
      for (let b = 0; b < nseg; b++) {
        const w = dense[v * nseg + b];
        if (!w || (s >= 0 && (b === chest || b === arms[s]))) continue;
        const p = app(K[b], x, y, z);
        for (let c = 0; c < 3; c++) F[3 * f + c] += w * p[c];
      }
      if (s >= 0) [K[chest], H[s], K[arms[s]]].forEach((m, k) => carry.get(v).set(app(m, x, y, z), 9 * f + 3 * k));
    }
  });
  return { nf, fixed, carry };
}
function placed(ctx, v, f, out) {
  const F = ctx.fixed.get(v);
  out[0] = F[3 * f]; out[1] = F[3 * f + 1]; out[2] = F[3 * f + 2];
  if (side[v] < 0) return out;
  const C = ctx.carry.get(v);
  for (let k = 0; k < BASIS; k++) {
    const w = share[v] * W[3 * v + k];
    if (w) for (let c = 0; c < 3; c++) out[c] += w * C[9 * f + 3 * k + c];
  }
  return out;
}

// Edges of the measured skin, merged across UV seams, with their modelled lengths.
const edges = [];
{
  const seen = new Set();
  for (const t of measured) {
    for (let e = 0; e < 3; e++) {
      const a = idx[3 * t + e], b = idx[3 * t + (e + 1) % 3], k = Math.min(pid[a], pid[b]) * 1e6 + Math.max(pid[a], pid[b]);
      if (seen.has(k)) continue;
      seen.add(k);
      edges.push([a, b, Math.hypot(pos[3 * a] - pos[3 * b], pos[3 * a + 1] - pos[3 * b + 1], pos[3 * a + 2] - pos[3 * b + 2])]);
    }
  }
}
const nbr = new Map(vars.map((v) => [v, new Set()]));
for (let t = 0; t < nt; t++) for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) {
  const u = idx[3 * t + a], w = idx[3 * t + b];
  if (u !== w && nbr.has(u) && side[w] === side[u]) nbr.get(u).add(w);
}
const groups = new Map();
for (const v of vars) { if (!groups.has(pid[v])) groups.set(pid[v], []); groups.get(pid[v]).push(v); }

// Energy: each edge's log stretch squared times its length, over frames; fidelity of one-bone
// skin to its bone; smoothness of weights between neighbors. With its gradient in W.
const grad = new Float64Array(BASIS * nv);
const xa = [0, 0, 0], xb = [0, 0, 0];
function energy(ctx, withGrad) {
  if (withGrad) grad.fill(0);
  let E = 0;
  for (let f = 0; f < ctx.nf; f++) {
    for (const [a, b, L] of edges) {
      placed(ctx, a, f, xa);
      placed(ctx, b, f, xb);
      const d = [xa[0] - xb[0], xa[1] - xb[1], xa[2] - xb[2]], l = Math.hypot(...d), r = Math.log(l / L);
      E += r * r * L;
      if (!withGrad) continue;
      const g = (2 * r * L) / (l * l);
      for (const [v, sign] of [[a, 1], [b, -1]]) {
        if (side[v] < 0) continue;
        const C = ctx.carry.get(v);
        for (let k = 0; k < BASIS; k++) grad[3 * v + k] += sign * g * share[v] * (d[0] * C[9 * f + 3 * k] + d[1] * C[9 * f + 3 * k + 1] + d[2] * C[9 * f + 3 * k + 2]);
      }
    }
    for (const v of vars) {
      const h = home.get(v);
      if (h < 0 || !ctx.carry.has(v)) continue;
      placed(ctx, v, f, xa);
      const C = ctx.carry.get(v), F = ctx.fixed.get(v), d = [0, 1, 2].map((c) => xa[c] - (F[3 * f + c] + share[v] * C[9 * f + 3 * h + c]));
      E += FIDELITY * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
      if (withGrad) for (let k = 0; k < BASIS; k++) grad[3 * v + k] += 2 * FIDELITY * share[v] * (d[0] * C[9 * f + 3 * k] + d[1] * C[9 * f + 3 * k + 1] + d[2] * C[9 * f + 3 * k + 2]);
    }
  }
  E /= ctx.nf;
  if (withGrad) for (let i = 0; i < grad.length; i++) grad[i] /= ctx.nf;
  for (const v of vars) {
    for (const u of nbr.get(v)) {
      for (let k = 0; k < BASIS; k++) {
        const dd = W[3 * v + k] - W[3 * u + k];
        E += SMOOTH * dd * dd;
        if (withGrad) grad[3 * v + k] += 4 * SMOOTH * dd;
      }
    }
  }
  return E;
}
// Onto the simplex: weights non-negative, summing to one.
function project(w) {
  const u = [...w].sort((a, b) => b - a);
  let c = 0, th = 0;
  for (let k = 0; k < BASIS; k++) { c += u[k]; const t = (c - 1) / (k + 1); if (u[k] - t > 0) th = t; }
  for (let k = 0; k < BASIS; k++) w[k] = Math.max(0, w[k] - th);
}

// The measure test/stretch.mjs reports: the share of the measured skin's area stretched past
// 1.3 or squeezed below 0.7, averaged over frames.
function badShare(ctx) {
  let sum = 0;
  const pa = [0, 0, 0], pb = [0, 0, 0], pc = [0, 0, 0];
  for (let f = 0; f < ctx.nf; f++) {
    let bad = 0, total = 0;
    for (const t of measured) {
      const [a, b, c] = [0, 1, 2].map((k) => idx[3 * t + k]);
      placed(ctx, a, f, pa); placed(ctx, b, f, pb); placed(ctx, c, f, pc);
      const dot = (u, w) => u[0] * w[0] + u[1] * w[1] + u[2] * w[2];
      const e1 = [0, 1, 2].map((k) => pos[3 * b + k] - pos[3 * a + k]), e2 = [0, 1, 2].map((k) => pos[3 * c + k] - pos[3 * a + k]);
      const f1 = [0, 1, 2].map((k) => pb[k] - pa[k]), f2 = [0, 1, 2].map((k) => pc[k] - pa[k]);
      const l = Math.sqrt(dot(e1, e1)), u = e1.map((x) => x / l), w0 = e2.map((x, k) => x - dot(e2, u) * u[k]), lw = Math.sqrt(dot(w0, w0)), w = w0.map((x) => x / lw);
      const m00 = dot(e1, u), m01 = dot(e2, u), m10 = dot(e1, w), m11 = dot(e2, w), det = m00 * m11 - m01 * m10;
      const g0 = f1.map((x, k) => (x * m11 - f2[k] * m10) / det), g1 = f1.map((x, k) => (-x * m01 + f2[k] * m00) / det);
      const p = dot(g0, g0), q = dot(g0, g1), r = dot(g1, g1), h = Math.sqrt(((p - r) / 2) ** 2 + q * q);
      total += Math.abs(det) / 2;
      if (Math.sqrt((p + r) / 2 + h) > 1.3 || Math.sqrt(Math.max(0, (p + r) / 2 - h)) < 0.7) bad += Math.abs(det) / 2;
    }
    sum += bad / total;
  }
  return sum / ctx.nf;
}
function drift(ctx) {
  let worst = 0;
  for (let f = 0; f < ctx.nf; f++) for (const v of vars) {
    const h = home.get(v);
    if (h < 0 || !ctx.carry.has(v)) continue;
    placed(ctx, v, f, xa);
    const C = ctx.carry.get(v), F = ctx.fixed.get(v);
    worst = Math.max(worst, Math.hypot(...[0, 1, 2].map((c) => xa[c] - F[3 * f + c] - share[v] * C[9 * f + 3 * h + c])));
  }
  return worst;
}

const fit = prepare(scenes), check = checks.length ? prepare(checks) : null;
const before = { fit: badShare(fit), check: check && badShare(check) };
let lr = 1, E0 = energy(fit, true);
for (let it = 1; it <= ITERATIONS; it++) {
  const old = Float64Array.from(W);
  for (const group of groups.values()) {
    const g = [0, 0, 0];
    for (const v of group) for (let k = 0; k < BASIS; k++) g[k] += grad[3 * v + k];
    const mean = (g[0] + g[1] + g[2]) / 3;
    for (const v of group) {
      const w = [0, 1, 2].map((k) => W[3 * v + k] - lr * (g[k] - mean));
      project(w);
      for (let k = 0; k < BASIS; k++) W[3 * v + k] = w[k];
    }
  }
  const E = energy(fit, false);
  if (E > E0) { W.set(old); lr *= 0.5; } else { E0 = energy(fit, true); lr *= 1.2; }
  if (it % 250 === 0) console.log(`iteration ${it}: energy ${E0.toFixed(4)}`);
}
console.log(`fitted on ${fitFiles.length} scenes (${fit.nf} frames): ${(100 * before.fit).toFixed(1)}% of shoulder skin over-stretched or squeezed with the modelled weights, ${(100 * badShare(fit)).toFixed(1)}% fitted; one-bone skin at most ${(100 * drift(fit)).toFixed(2)} cm off its bone`);
if (check) console.log(`held out ${checkFiles.length} scenes (${check.nf} frames): ${(100 * before.check).toFixed(1)}% with the modelled weights, ${(100 * badShare(check)).toFixed(1)}% fitted`);

// Each changed vertex's four strongest influences, helpers numbered after the segments.
const out = [];
for (const v of vars) {
  const s = side[v], wts = new Map();
  for (let b = 0; b < nseg; b++) if (dense[v * nseg + b] && b !== chest && b !== arms[s]) wts.set(b, dense[v * nseg + b]);
  [chest, nseg + s, arms[s]].forEach((b, k) => { if (W[3 * v + k] > 1e-3) wts.set(b, (wts.get(b) ?? 0) + share[v] * W[3 * v + k]); });
  const top = [...wts].sort((a, b) => b[1] - a[1]).slice(0, 4), total = top.reduce((a, [, w]) => a + w, 0);
  let left = 255;
  const q = top.map(([b, w], k) => { const x = k === top.length - 1 ? left : Math.min(left, Math.round((255 * w) / total)); left -= x; return [b, x]; });
  while (q.length < 4) q.push([0, 0]);
  out.push([v, ...q.flat()]);
}
fs.writeFileSync(path.join(VISUAL, 'shoulders.json'), JSON.stringify({
  helpers: [{ name: 'shoulder_right', between: ['torso', 'upper_arm_right'] }, { name: 'shoulder_left', between: ['torso', 'upper_arm_left'] }],
  // [vertex, bone, weight (of 255), bone, weight, ...]
  weights: out,
}));
console.log(`shoulders: ${out.length} vertices reweighted`);

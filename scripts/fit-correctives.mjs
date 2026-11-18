// Fits pose-space correctives for the shoulders. Skinning with the shoulder helpers still
// stretches the armpit and crushes the top of the shoulder once the arm turns far from the
// modelled pose. Each shoulder vertex gets a displacement in the bind pose that is a linear
// function of how the arm is turned against the chest (the turn's rotation vector, and its
// squares), added before skinning (src/zombies.js). The displacements are fitted by gradient
// descent to keep every edge of the shoulder skin near its modelled length over poses recorded
// in play, kept small and smooth, and fading to nothing at the edge of the shoulder.
// usage: node scripts/fit-correctives.mjs frames-a.json [frames-c.json ...] [--check frames-b.json] [--basis lin|quad]
//   frames files come from: NODE_PATH=$(npm root -g) SCENE=a node test/stretch.mjs '' frames-a.json
import fs from 'fs';
import path from 'path';
import { BASES, turn } from '../src/correctives.js';

const VISUAL = path.join(path.dirname(new URL(import.meta.url).pathname), '..', 'assets', 'visual');
// Skin within REACH m of a shoulder joint may move, fading out from FADE m. SIZE weighs keeping
// displacements small, SMOOTH keeping neighbors' alike.
const REACH = 0.2, FADE = 0.13, SIZE = Number(process.env.SIZE ?? 0.5), SMOOTH = Number(process.env.SMOOTH ?? 300), ITERATIONS = Number(process.env.ITERATIONS ?? 500), MAX_FRAMES = 240;
const args = process.argv.slice(2);
const flag = (name, def) => { const k = args.indexOf(name); if (k < 0) return def; const v = args[k + 1]; args.splice(k, 2); return v; };
const basisName = flag('--basis', 'hinge');
const at = args.indexOf('--check');
const fitFiles = at < 0 ? args : args.slice(0, at), checkFiles = at < 0 ? [] : args.slice(at + 1);
const load = (f) => JSON.parse(fs.readFileSync(f, 'utf8'));
const scenes = fitFiles.map(load), checks = checkFiles.map(load);
const { pos, idx, segments, joints, skinIndex, skinWeight } = scenes[0];
const nv = pos.length / 3, nt = idx.length / 3, nb = scenes[0].boneInverses.length;
const chest = segments.indexOf('torso');
const arms = [segments.indexOf('upper_arm_right'), segments.indexOf('upper_arm_left')];
const head = segments.indexOf('head'), neck = segments.indexOf('neck');
const J = arms.map((a) => joints[a]);

const basis = BASES[basisName];
const NF = basis([0, 0, 0]).length;

const mul = (a, b) => {
  const o = new Float64Array(16);
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) { let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k]; o[c * 4 + r] = s; }
  return o;
};
const dist = (v, j) => Math.hypot(pos[3 * v] - j[0], pos[3 * v + 1] - j[1], pos[3 * v + 2] - j[2]);
const side = new Int8Array(nv).fill(-1), fade = new Float64Array(nv);
for (let v = 0; v < nv; v++) {
  for (let s = 0; s < 2; s++) {
    if (dist(v, J[s]) > REACH) continue;
    let mine = 0, other = 0;
    for (let k = 0; k < 4; k++) {
      const b = skinIndex[4 * v + k], w = skinWeight[4 * v + k] / 255;
      if (b === chest || b === arms[s] || segments[b] === `shoulder_${s ? 'left' : 'right'}`) mine += w;
      // The neck and head are the neck's own (scripts/fit-neck.mjs): moved with an arm, the
      // floor of the mouth sank through the skin under the chin.
      if (b === arms[1 - s] || b === head || b === neck) other += w;
    }
    if (mine < 0.05 || other > 0) continue;
    if ((s === 0 && pos[3 * v + 1] > 0.02) || (s === 1 && pos[3 * v + 1] < -0.02)) continue;
    side[v] = s;
    const d = dist(v, J[s]);
    fade[v] = d < FADE ? 0 : ((d - FADE) / (REACH - FADE)) ** 2 * 400;
  }
}
const vars = [...side.keys()].filter((v) => side[v] >= 0);
const slot = new Int32Array(nv).fill(-1);
vars.forEach((v, k) => { slot[v] = k; });

// Vertices that share a position across UV seams move together.
const posKey = new Map(), pid = new Int32Array(nv);
for (let v = 0; v < nv; v++) {
  const k = `${Math.round(pos[3 * v] * 1e5)},${Math.round(pos[3 * v + 1] * 1e5)},${Math.round(pos[3 * v + 2] * 1e5)}`;
  if (!posKey.has(k)) posKey.set(k, posKey.size);
  pid[v] = posKey.get(k);
}
const groups = new Map();
for (const v of vars) { if (!groups.has(pid[v])) groups.set(pid[v], []); groups.get(pid[v]).push(v); }

// The measured skin, as test/stretch.mjs measures it, and every edge touching skin that moves.
const measured = [];
for (let t = 0; t < nt; t++) if ([0, 1, 2].some((c) => J.some((j) => dist(idx[3 * t + c], j) < 0.15))) measured.push(t);
const edges = [];
{
  const seen = new Set();
  for (let t = 0; t < nt; t++) {
    const tri = [idx[3 * t], idx[3 * t + 1], idx[3 * t + 2]];
    if (!tri.some((v) => side[v] >= 0)) continue;
    for (let e = 0; e < 3; e++) {
      const a = tri[e], b = tri[(e + 1) % 3], k = Math.min(pid[a], pid[b]) * 1e6 + Math.max(pid[a], pid[b]);
      if (seen.has(k)) continue;
      seen.add(k);
      edges.push([a, b, Math.hypot(pos[3 * a] - pos[3 * b], pos[3 * a + 1] - pos[3 * b + 1], pos[3 * a + 2] - pos[3 * b + 2])]);
    }
  }
}
const used = new Set([...measured.flatMap((t) => [idx[3 * t], idx[3 * t + 1], idx[3 * t + 2]]), ...edges.flatMap(([a, b]) => [a, b]), ...vars]);

// Per frame: each used vertex's skinned position, the blended 3x3 that carries a bind-space
// displacement of a moving vertex into the world, and each side's features.
function prepare(list) {
  const frames = list.flatMap((sc) => sc.frames.map((fr) => fr.map((m, b) => mul(m, sc.boneInverses[b]))));
  const step = Math.max(1, Math.ceil(frames.length / MAX_FRAMES)), poses = frames.filter((_, k) => k % step === 0), nf = poses.length;
  const X = new Map(), A = new Map(), F = new Float64Array(2 * NF * nf);
  for (const v of used) X.set(v, new Float64Array(3 * nf));
  for (const v of vars) A.set(v, new Float64Array(9 * nf));
  poses.forEach((K, f) => {
    arms.forEach((a, s) => F.set(basis(turn(K[chest], K[a])), (2 * f + s) * NF));
    for (const v of used) {
      const x = pos[3 * v], y = pos[3 * v + 1], z = pos[3 * v + 2], out = X.get(v), M = A.get(v);
      for (let k = 0; k < 4; k++) {
        const w = skinWeight[4 * v + k] / 255;
        if (!w) continue;
        const m = K[skinIndex[4 * v + k]];
        out[3 * f] += w * (m[0] * x + m[4] * y + m[8] * z + m[12]);
        out[3 * f + 1] += w * (m[1] * x + m[5] * y + m[9] * z + m[13]);
        out[3 * f + 2] += w * (m[2] * x + m[6] * y + m[10] * z + m[14]);
        if (M) for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) M[9 * f + 3 * c + r] += w * m[4 * c + r];
      }
      if (process.env.SKIN === 'dqs' && side[v] >= 0) dqs(K, v, out, f);
    }
  });
  return { nf, X, A, F };
}

function quatOf(m) {
  const m00 = m[0], m01 = m[4], m02 = m[8], m10 = m[1], m11 = m[5], m12 = m[9], m20 = m[2], m21 = m[6], m22 = m[10], tr = m00 + m11 + m22;
  if (tr > 0) { const s = 0.5 / Math.sqrt(tr + 1); return [(m21 - m12) * s, (m02 - m20) * s, (m10 - m01) * s, 0.25 / s]; }
  if (m00 > m11 && m00 > m22) { const s = 2 * Math.sqrt(1 + m00 - m11 - m22); return [0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s]; }
  if (m11 > m22) { const s = 2 * Math.sqrt(1 + m11 - m00 - m22); return [(m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s]; }
  const s = 2 * Math.sqrt(1 + m22 - m00 - m11);
  return [(m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s];
}
const qmul = (a, b) => [a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0], a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]];
// Dual-quaternion skinning of vertex v in pose K, for comparing with linear blending.
function dqs(K, v, out, f) {
  const r = [0, 0, 0, 0], d = [0, 0, 0, 0];
  let first = null;
  for (let k = 0; k < 4; k++) {
    const w = skinWeight[4 * v + k] / 255;
    if (!w) continue;
    const m = K[skinIndex[4 * v + k]];
    let q = quatOf(m);
    if (!first) first = q;
    else if (q[0] * first[0] + q[1] * first[1] + q[2] * first[2] + q[3] * first[3] < 0) q = q.map((x) => -x);
    const dq = qmul([m[12], m[13], m[14], 0], q).map((x) => 0.5 * x);
    for (let c = 0; c < 4; c++) { r[c] += w * q[c]; d[c] += w * dq[c]; }
  }
  const n = Math.hypot(...r), q = r.map((x) => x / n), qd = d.map((x) => x / n);
  // translation t = 2 qd conj(q)
  const t = qmul(qd, [-q[0], -q[1], -q[2], q[3]]).map((x) => 2 * x);
  const p = [pos[3 * v], pos[3 * v + 1], pos[3 * v + 2], 0];
  const rp = qmul(qmul(q, p), [-q[0], -q[1], -q[2], q[3]]);
  for (let c = 0; c < 3; c++) out[3 * f + c] = rp[c] + t[c];
}

// D[slot][feature][xyz]: each moving vertex's bind-space displacement per unit of each feature.
const D = new Float64Array(vars.length * NF * 3);
const disp = new Float64Array(3);
function placed(ctx, v, f, out) {
  const X = ctx.X.get(v);
  out[0] = X[3 * f]; out[1] = X[3 * f + 1]; out[2] = X[3 * f + 2];
  const k = slot[v];
  if (k < 0) return out;
  const o = (2 * f + side[v]) * NF, F = ctx.F;
  disp[0] = disp[1] = disp[2] = 0;
  for (let j = 0; j < NF; j++) {
    const x = F[o + j], q = (k * NF + j) * 3;
    disp[0] += x * D[q]; disp[1] += x * D[q + 1]; disp[2] += x * D[q + 2];
  }
  const M = ctx.A.get(v);
  for (let r = 0; r < 3; r++) out[r] += M[9 * f + r] * disp[0] + M[9 * f + 3 + r] * disp[1] + M[9 * f + 6 + r] * disp[2];
  return out;
}

const grad = new Float64Array(D.length);
const xa = [0, 0, 0], xb = [0, 0, 0];
function energy(ctx, withGrad) {
  if (withGrad) grad.fill(0);
  let E = 0;
  const gw = [0, 0, 0], d = [0, 0, 0];
  const visit = (v, f, sign, g) => {
    const k = slot[v];
    if (k < 0) return;
    const M = ctx.A.get(v), o = (2 * f + side[v]) * NF, F = ctx.F;
    for (let c = 0; c < 3; c++) gw[c] = sign * g * (M[9 * f + 3 * c] * d[0] + M[9 * f + 3 * c + 1] * d[1] + M[9 * f + 3 * c + 2] * d[2]);
    for (let j = 0; j < NF; j++) {
      const q = (k * NF + j) * 3, x = F[o + j];
      grad[q] += x * gw[0]; grad[q + 1] += x * gw[1]; grad[q + 2] += x * gw[2];
    }
  };
  for (let f = 0; f < ctx.nf; f++) {
    for (let e = 0; e < edges.length; e++) {
      const [a, b, L] = edges[e];
      placed(ctx, a, f, xa);
      placed(ctx, b, f, xb);
      d[0] = xa[0] - xb[0]; d[1] = xa[1] - xb[1]; d[2] = xa[2] - xb[2];
      const l = Math.hypot(d[0], d[1], d[2]), r = Math.log(l / L);
      E += (r * r * L) / ctx.nf;
      if (!withGrad) continue;
      // d(world)/d(disp) = M, so the gradient in disp is M^T (g d).
      const g = (2 * r * L) / (l * l) / ctx.nf;
      visit(a, f, 1, g);
      visit(b, f, -1, g);
    }
  }
  for (const v of vars) {
    const k = slot[v], wsize = SIZE * (1 + fade[v]);
    for (let i = 0; i < NF * 3; i++) {
      const x = D[k * NF * 3 + i];
      E += wsize * x * x * 1e-3;
      if (withGrad) grad[k * NF * 3 + i] += 2 * wsize * x * 1e-3;
    }
  }
  for (const [a, b] of edges) {
    const ka = slot[a], kb = slot[b];
    if (ka < 0 && kb < 0) continue;
    for (let i = 0; i < NF * 3; i++) {
      const dd = (ka < 0 ? 0 : D[ka * NF * 3 + i]) - (kb < 0 ? 0 : D[kb * NF * 3 + i]);
      E += SMOOTH * dd * dd * 1e-3;
      if (!withGrad) continue;
      if (ka >= 0) grad[ka * NF * 3 + i] += 2 * SMOOTH * dd * 1e-3;
      if (kb >= 0) grad[kb * NF * 3 + i] -= 2 * SMOOTH * dd * 1e-3;
    }
  }
  return E;
}

// The measure test/stretch.mjs reports: the share of the measured skin's area stretched past
// 1.3 or squeezed below 0.7, averaged over frames.
function badShare(ctx) {
  let sum = 0;
  const pa = [0, 0, 0], pb = [0, 0, 0], pc = [0, 0, 0];
  const dot = (u, w) => u[0] * w[0] + u[1] * w[1] + u[2] * w[2];
  for (let f = 0; f < ctx.nf; f++) {
    let bad = 0, total = 0;
    for (const t of measured) {
      const [a, b, c] = [0, 1, 2].map((k) => idx[3 * t + k]);
      placed(ctx, a, f, pa); placed(ctx, b, f, pb); placed(ctx, c, f, pc);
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
// The largest displacement any vertex takes over the frames, m.
function largest(ctx) {
  let worst = 0;
  const p = [0, 0, 0];
  for (let f = 0; f < ctx.nf; f++) for (const v of vars) {
    placed(ctx, v, f, p);
    const X = ctx.X.get(v);
    worst = Math.max(worst, Math.hypot(p[0] - X[3 * f], p[1] - X[3 * f + 1], p[2] - X[3 * f + 2]));
  }
  return worst;
}

const fit = prepare(scenes), check = checks.length ? prepare(checks) : null;
const before = { fit: badShare(fit), check: check && badShare(check) };
console.log(`${vars.length} vertices move, ${edges.length} edges, ${NF} features a side (${basisName}), ${fit.nf} fitting frames`);
// Adam over D, with seam copies sharing one step.
const m1 = new Float64Array(D.length), m2 = new Float64Array(D.length);
const LR = 0.0015, B1 = 0.9, B2 = 0.999;
let E = energy(fit, true);
console.log(`energy ${E.toFixed(5)} with skinning alone`);
for (let it = 1; it <= ITERATIONS; it++) {
  for (const group of groups.values()) {
    for (let i = 0; i < NF * 3; i++) {
      let g = 0;
      for (const v of group) g += grad[slot[v] * NF * 3 + i];
      g /= group.length;
      for (const v of group) {
        const o = slot[v] * NF * 3 + i;
        m1[o] = B1 * m1[o] + (1 - B1) * g;
        m2[o] = B2 * m2[o] + (1 - B2) * g * g;
        D[o] -= (LR * (m1[o] / (1 - B1 ** it))) / (Math.sqrt(m2[o] / (1 - B2 ** it)) + 1e-9);
      }
    }
  }
  E = energy(fit, true);
  if (it % 100 === 0) console.log(`iteration ${it}: energy ${E.toFixed(5)}`);
}
console.log(`fitted on ${fitFiles.length} scenes: ${(100 * before.fit).toFixed(1)}% of shoulder skin over-stretched or squeezed with skinning alone, ${(100 * badShare(fit)).toFixed(1)}% with correctives; largest displacement ${(100 * largest(fit)).toFixed(1)} cm`);
if (check) console.log(`held out ${checkFiles.length} scenes: ${(100 * before.check).toFixed(1)}% with skinning alone, ${(100 * badShare(check)).toFixed(1)}% with correctives; largest displacement ${(100 * largest(check)).toFixed(1)} cm`);

if (!process.env.DRY) {
  // [vertex, side, NF x (dx, dy, dz) in tenths of a millimeter]
  const out = vars.map((v) => [v, side[v], ...Array.from(D.subarray(slot[v] * NF * 3, (slot[v] + 1) * NF * 3), (x) => Math.round(x * 1e4))]);
  fs.writeFileSync(path.join(VISUAL, 'correctives.json'), JSON.stringify({ basis: basisName, between: [['torso', 'upper_arm_right'], ['torso', 'upper_arm_left']], unit: 1e-4, vertices: out }));
  console.log(`correctives: ${out.length} vertices`);
}

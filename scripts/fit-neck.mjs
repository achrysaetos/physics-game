// Fits pose-space correctives for the neck and measures them as test/neckclip.mjs does live: the
// frames where head and chest skin cross in cuts along the chest's midline, by how far the head
// is turned on the chest. Skin weights are built from the asset as the game builds them (the
// neck through its helper bone, src/body.js), so frames recorded under other weights measure
// the same. Each neck vertex moves in the bind pose, before skinning, by a sum of fitted
// displacements weighted by features of how the head is turned on the chest
// (src/correctives.js). They are fitted by gradient descent to keep every edge of the neck's skin
// near its modelled length and every pair of nearby skin points on the side of each other they
// started on, so the throat cannot fold through itself or the chin, kept small and smooth.
// usage: node scripts/fit-neck.mjs [--band m] [--no-helper] frames-c.json [...] [--check frames-a.json ...]
//   frames files come from test/stretch.mjs or test/neckclip.mjs. With --check it fits on the
//   files before it, measures all, and writes assets/visual/neck.json (unless DRY is set);
//   without, it measures with the neck correctives in place (or none, with NONE set).
import fs from 'fs';
import path from 'path';
import { neckRegion, clip, headTurn } from '../test/neckcut.mjs';
import { BASES, parseCorrectives, turn, normalDeltas, tangents } from '../src/correctives.js';
import { neckWeights, NECK_BAND } from '../src/body.js';

const VISUAL = path.join(path.dirname(new URL(import.meta.url).pathname), '..', 'assets', 'visual');
const BINS = [[0, 30], [30, 45], [45, 60], [60, 180]];
// Skin within REACH m of the neck's blend may move. SIZE weighs keeping displacements small,
// SMOOTH keeping neighbors' alike, SIDE keeping nearby skin points on their side of each other:
// pairs closer than PAIR m whose normals meet at more than acos(FACING) and whose gap across one's
// surface starts above GAP m must keep KEEP of it.
const REACH = 0.03, SIZE = Number(process.env.SIZE ?? 0.5), SMOOTH = Number(process.env.SMOOTH ?? 300), SIDE = Number(process.env.SIDE ?? 3000);
const PAIR = 0.025, GAP = 0.002, KEEP = 0.3, FACING = 0.3, ITERATIONS = Number(process.env.ITERATIONS ?? 400), MAX_FRAMES = 300, LR = 0.0015;
const args = process.argv.slice(2);
const flag = (name, def) => { const k = args.indexOf(name); if (k < 0) return def; const v = args[k + 1]; args.splice(k, 2); return v; };
const band = Number(flag('--band', NECK_BAND));
const helperOn = !args.includes('--no-helper');
const files = args.filter((a) => a !== '--no-helper');
const at = files.indexOf('--check');
const fitting = at >= 0;
const fitFiles = fitting ? files.slice(0, at) : [], checkFiles = fitting ? files.slice(at + 1) : files;
const basis = BASES.hinge, NF = basis([0, 0, 0]).length;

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
// A helper's skinning matrix, as src/zombies.js builds it: the two rotations halved, and the joint
// where the two carry it on average.
function helper(Ka, Kb, j) {
  const a = quat(Ka);
  let b = quat(Kb);
  if (a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] < 0) b = b.map((x) => -x);
  const q = a.map((x, k) => x + b[k]), n = Math.hypot(...q), R = rotation(q.map((x) => x / n));
  const pa = app(Ka, ...j), pb = app(Kb, ...j), rj = app(R, ...j);
  for (let k = 0; k < 3; k++) R[12 + k] = (pa[k] + pb[k]) / 2 - rj[k];
  return R;
}

// The game's skin weights: the modelled ones, the shoulders' fitted ones, then the neck's.
const meta = JSON.parse(fs.readFileSync(path.join(VISUAL, 'body.json'), 'utf8'));
const bin = fs.readFileSync(path.join(VISUAL, 'body.bin'));
const shoulders = JSON.parse(fs.readFileSync(path.join(VISUAL, 'shoulders.json'), 'utf8'));
const shoulderCorrectives = JSON.parse(fs.readFileSync(path.join(VISUAL, 'correctives.json'), 'utf8'));
const nv = meta.vertices;
const segments = [...meta.segments.map((s) => s.name), ...shoulders.helpers.map((h) => h.name), 'neck'];
const bones = { head: segments.indexOf('head'), chest: segments.indexOf('torso'), neck: segments.indexOf('neck') };
const skinIndex = Uint8Array.from(new Uint8Array(bin.buffer, bin.byteOffset + 32 * nv, 4 * nv));
const skinWeight = Uint8Array.from(new Uint8Array(bin.buffer, bin.byteOffset + 36 * nv, 4 * nv));
for (const [v, ...iw] of shoulders.weights) {
  const order = [0, 1, 2, 3].sort((a, b) => iw[2 * b + 1] - iw[2 * a + 1]);
  order.forEach((j, k) => { skinIndex[4 * v + k] = iw[2 * j]; skinWeight[4 * v + k] = iw[2 * j + 1]; });
}
neckWeights({ position: new Float32Array(bin.buffer.slice(bin.byteOffset, bin.byteOffset + 12 * nv)), skinIndex, skinWeight }, meta.joints, bones, band);
if (!helperOn) {
  // Two bones only: the helper's share split between chest and head, as before it existed.
  for (let v = 0; v < nv; v++) for (let k = 0; k < 4; k++) {
    if (skinIndex[4 * v + k] !== bones.neck) continue;
    const half = skinWeight[4 * v + k] / 2;
    skinWeight[4 * v + k] = 0;
    for (let j = 0; j < 4; j++) if (skinIndex[4 * v + j] === bones.head || skinIndex[4 * v + j] === bones.chest) skinWeight[4 * v + j] += half;
  }
}
const C = parseCorrectives([shoulderCorrectives], nv);
const neckFile = path.join(VISUAL, 'neck.json');

// The bind pose is the same in every recording; older ones lack its normals.
const load = (f) => JSON.parse(fs.readFileSync(f, 'utf8'));
const fitScenes = fitFiles.map(load), checkScenes = checkFiles.map(load);
const first = fitScenes[0] ?? checkScenes[0];
const pos = first.pos, idx = first.idx, nt = idx.length / 3;
const nrm = [...fitScenes, ...checkScenes].find((sc) => sc.nrm).nrm;
const headJoint = first.joints[first.segments.indexOf('head')];
const region = neckRegion({ pos, nrm, idx, skinIndex, skinWeight }, segments);

// The skin that may move: blended between head and chest, and what lies within REACH of it, away
// from the shoulders' own correctives. Displacements cost more toward the edge of that reach.
const has = (v, b) => { for (let k = 0; k < 4; k++) if (skinIndex[4 * v + k] === b && skinWeight[4 * v + k]) return true; return false; };
const core = [];
for (let v = 0; v < nv; v++) if (has(v, bones.neck)) core.push(v);
const fade = new Float64Array(nv).fill(-1);
for (let v = 0; v < nv; v++) {
  if (C.pair[v] >= 0 || !(has(v, bones.head) || has(v, bones.chest) || has(v, bones.neck))) continue;
  let d = Infinity;
  for (const u of core) d = Math.min(d, Math.hypot(pos[3 * v] - pos[3 * u], pos[3 * v + 1] - pos[3 * u + 1], pos[3 * v + 2] - pos[3 * u + 2]));
  if (d <= REACH) fade[v] = (d / REACH) ** 2 * 400;
}
const vars = [...fade.keys()].filter((v) => fade[v] >= 0);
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

const edges = [], ring = new Map();
{
  const seen = new Set();
  for (let t = 0; t < nt; t++) {
    const tri = [idx[3 * t], idx[3 * t + 1], idx[3 * t + 2]];
    for (const v of tri) for (const u of tri) { if (!ring.has(pid[v])) ring.set(pid[v], new Set()); ring.get(pid[v]).add(pid[u]); }
    if (!tri.some((v) => slot[v] >= 0)) continue;
    for (let e = 0; e < 3; e++) {
      const a = tri[e], b = tri[(e + 1) % 3], k = Math.min(pid[a], pid[b]) * 1e6 + Math.max(pid[a], pid[b]);
      if (seen.has(k)) continue;
      seen.add(k);
      edges.push([a, b, Math.hypot(pos[3 * a] - pos[3 * b], pos[3 * a + 1] - pos[3 * b + 1], pos[3 * a + 2] - pos[3 * b + 2])]);
    }
  }
}
// Pairs of nearby skin points facing apart or toward each other (across a crease, or the two
// sides of a thin layer), not on a shared triangle, each with the gap across the second's surface
// it starts with.
const pairs = [];
{
  const reps = [...groups.values()].map((g) => g[0]);
  const seenPair = new Set();
  for (const a of reps) for (const b of reps) {
    if (pid[a] === pid[b] || ring.get(pid[a])?.has(pid[b])) continue;
    if (nrm[3 * a] * nrm[3 * b] + nrm[3 * a + 1] * nrm[3 * b + 1] + nrm[3 * a + 2] * nrm[3 * b + 2] > FACING) continue;
    const dx = pos[3 * a] - pos[3 * b], dy = pos[3 * a + 1] - pos[3 * b + 1], dz = pos[3 * a + 2] - pos[3 * b + 2];
    if (dx * dx + dy * dy + dz * dz > PAIR * PAIR) continue;
    for (const [p, q] of [[a, b], [b, a]]) {
      const s = (pos[3 * p] - pos[3 * q]) * nrm[3 * q] + (pos[3 * p + 1] - pos[3 * q + 1]) * nrm[3 * q + 1] + (pos[3 * p + 2] - pos[3 * q + 2]) * nrm[3 * q + 2];
      const key = `${pid[p]},${pid[q]}`;
      if (Math.abs(s) > GAP && !seenPair.has(key)) { seenPair.add(key); pairs.push([p, q, s]); }
    }
  }
}
const used = new Set([...vars, ...edges.flatMap(([a, b]) => [a, b]), ...pairs.flatMap(([a, b]) => [a, b])]);

// D[slot][feature][xyz]: each moving vertex's bind-space displacement per unit of each feature.
const D = new Float64Array(vars.length * NF * 3);
if (!fitting && !process.env.NONE && fs.existsSync(neckFile)) {
  const json = JSON.parse(fs.readFileSync(neckFile, 'utf8'));
  for (const [v, , ...d] of json.vertices) if (slot[v] >= 0) for (let i = 0; i < NF * 3; i++) D[slot[v] * NF * 3 + i] = d[i] * json.unit;
}

// Each frame's skinning matrices by bone, with the neck's helper.
function skinning(sc, frame) {
  const K = segments.map((name) => {
    if (name === 'neck') return null;
    const k = sc.segments.indexOf(name);
    return mul(frame[k], sc.boneInverses[k]);
  });
  K[bones.neck] = helper(K[bones.chest], K[bones.head], headJoint);
  return K;
}
const shoulderPairs = C.between.map(([a, b]) => [segments.indexOf(a), segments.indexOf(b)]);
// Bind-space position of v with the shoulders' correctives (features sf) and the neck's (nfe).
function bindAt(v, sf, nfe, out) {
  out[0] = pos[3 * v]; out[1] = pos[3 * v + 1]; out[2] = pos[3 * v + 2];
  const s = C.pair[v];
  if (s >= 0) for (let j = 0; j < C.nf; j++) { const q = (v * C.nf + j) * 3, w = sf[s][j]; out[0] += w * C.D[q]; out[1] += w * C.D[q + 1]; out[2] += w * C.D[q + 2]; }
  const k = slot[v];
  if (k >= 0) for (let j = 0; j < NF; j++) { const q = (k * NF + j) * 3, w = nfe[j]; out[0] += w * D[q]; out[1] += w * D[q + 1]; out[2] += w * D[q + 2]; }
  return out;
}
function skin(K, v, b, out) {
  out[0] = out[1] = out[2] = 0;
  for (let k = 0; k < 4; k++) {
    const w = skinWeight[4 * v + k] / 255;
    if (!w) continue;
    const m = K[skinIndex[4 * v + k]];
    out[0] += w * (m[0] * b[0] + m[4] * b[1] + m[8] * b[2] + m[12]);
    out[1] += w * (m[1] * b[0] + m[5] * b[1] + m[9] * b[2] + m[13]);
    out[2] += w * (m[2] * b[0] + m[6] * b[1] + m[10] * b[2] + m[14]);
  }
  return out;
}

// For fitting, per frame: each used vertex's skinned position without the neck's correctives,
// the blended 3x3 carrying a bind-space displacement of a moving vertex into the world, the
// skinned normal of each pair's second vertex, and the neck's features.
function prepare(list) {
  const all = list.flatMap((sc) => sc.frames.map((fr) => skinning(sc, fr)));
  const step = Math.max(1, Math.ceil(all.length / MAX_FRAMES)), poses = all.filter((_, k) => k % step === 0), n = poses.length;
  const X = new Map(), A = new Map(), Nq = new Float64Array(3 * pairs.length * n), F = new Float64Array(NF * n);
  for (const v of used) X.set(v, new Float64Array(3 * n));
  for (const v of vars) A.set(v, new Float64Array(9 * n));
  const zero = new Array(NF).fill(0), b = [0, 0, 0], o = [0, 0, 0];
  poses.forEach((K, f) => {
    F.set(basis(turn(K[bones.chest], K[bones.head])), f * NF);
    const sf = shoulderPairs.map(([a, c]) => C.features(turn(K[a], K[c])));
    for (const v of used) {
      skin(K, v, bindAt(v, sf, zero, b), o);
      X.get(v).set(o, 3 * f);
      const M = A.get(v);
      if (M) for (let k = 0; k < 4; k++) {
        const w = skinWeight[4 * v + k] / 255;
        if (!w) continue;
        const m = K[skinIndex[4 * v + k]];
        for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) M[9 * f + 3 * c + r] += w * m[4 * c + r];
      }
    }
    pairs.forEach(([, q], p) => {
      const n0 = [nrm[3 * q], nrm[3 * q + 1], nrm[3 * q + 2]], out = [0, 0, 0];
      for (let k = 0; k < 4; k++) {
        const w = skinWeight[4 * q + k] / 255;
        if (!w) continue;
        const m = K[skinIndex[4 * q + k]];
        for (let r = 0; r < 3; r++) out[r] += w * (m[r] * n0[0] + m[4 + r] * n0[1] + m[8 + r] * n0[2]);
      }
      const l = Math.hypot(...out);
      Nq.set(out.map((x) => x / l), 3 * (p * n + f));
    });
  });
  return { n, X, A, F, Nq };
}

const disp = new Float64Array(3);
function placed(ctx, v, f, out) {
  const X = ctx.X.get(v);
  out[0] = X[3 * f]; out[1] = X[3 * f + 1]; out[2] = X[3 * f + 2];
  const k = slot[v];
  if (k < 0) return out;
  disp[0] = disp[1] = disp[2] = 0;
  for (let j = 0; j < NF; j++) {
    const x = ctx.F[f * NF + j], q = (k * NF + j) * 3;
    disp[0] += x * D[q]; disp[1] += x * D[q + 1]; disp[2] += x * D[q + 2];
  }
  const M = ctx.A.get(v);
  for (let r = 0; r < 3; r++) out[r] += M[9 * f + r] * disp[0] + M[9 * f + 3 + r] * disp[1] + M[9 * f + 6 + r] * disp[2];
  return out;
}

const grad = new Float64Array(D.length);
const xa = [0, 0, 0], xb = [0, 0, 0], gw = [0, 0, 0];
// Adds g times the gradient of (world position of v . d) in D into grad.
function push(ctx, v, f, g, d) {
  const k = slot[v];
  if (k < 0) return;
  const M = ctx.A.get(v);
  for (let c = 0; c < 3; c++) gw[c] = g * (M[9 * f + 3 * c] * d[0] + M[9 * f + 3 * c + 1] * d[1] + M[9 * f + 3 * c + 2] * d[2]);
  for (let j = 0; j < NF; j++) {
    const q = (k * NF + j) * 3, x = ctx.F[f * NF + j];
    grad[q] += x * gw[0]; grad[q + 1] += x * gw[1]; grad[q + 2] += x * gw[2];
  }
}
function energy(ctx, withGrad) {
  if (withGrad) grad.fill(0);
  let E = 0;
  const d = [0, 0, 0], nq = [0, 0, 0];
  for (let f = 0; f < ctx.n; f++) {
    for (const [a, b, L] of edges) {
      placed(ctx, a, f, xa);
      placed(ctx, b, f, xb);
      d[0] = xa[0] - xb[0]; d[1] = xa[1] - xb[1]; d[2] = xa[2] - xb[2];
      const l = Math.hypot(d[0], d[1], d[2]), r = Math.log(l / L);
      E += (r * r * L) / ctx.n;
      if (!withGrad) continue;
      const g = (2 * r * L) / (l * l) / ctx.n;
      push(ctx, a, f, g, d);
      push(ctx, b, f, -g, d);
    }
    for (let p = 0; p < pairs.length; p++) {
      const [a, b, s0] = pairs[p];
      placed(ctx, a, f, xa);
      placed(ctx, b, f, xb);
      const o = 3 * (p * ctx.n + f);
      nq[0] = ctx.Nq[o]; nq[1] = ctx.Nq[o + 1]; nq[2] = ctx.Nq[o + 2];
      const sign = Math.sign(s0), s = sign * ((xa[0] - xb[0]) * nq[0] + (xa[1] - xb[1]) * nq[1] + (xa[2] - xb[2]) * nq[2]);
      const short = KEEP * Math.abs(s0) - s;
      if (short <= 0) continue;
      E += (SIDE * short * short) / ctx.n;
      if (!withGrad) continue;
      const g = (-2 * SIDE * short * sign) / ctx.n;
      push(ctx, a, f, g, nq);
      push(ctx, b, f, -g, nq);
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

// The live measure on a scene, with the correctives as they stand.
function evaluate(sc) {
  const bins = BINS.map(([lo, hi]) => ({ lo, hi, frames: 0, crossed: 0 }));
  let K0 = null, worst = { crossings: -1 }, agree = 0, compared = 0, moved = 0;
  const b = [0, 0, 0];
  sc.frames.forEach((frame, f) => {
    const K = skinning(sc, frame);
    K0 ??= K;
    const sf = shoulderPairs.map(([a, c]) => C.features(turn(K[a], K[c]))), nfe = basis(turn(K[bones.chest], K[bones.head]));
    const at = new Map();
    const world = (v) => at.get(v) ?? at.set(v, skin(K, v, bindAt(v, sf, nfe, b), [0, 0, 0])).get(v);
    for (const v of vars) {
      bindAt(v, sf, nfe, b);
      moved = Math.max(moved, Math.hypot(b[0] - pos[3 * v], b[1] - pos[3 * v + 1], b[2] - pos[3 * v + 2]));
    }
    const c = clip(region, world, K), bend = (180 / Math.PI) * headTurn(region, K0, K);
    if (process.env.CROSS && c.crossings && f % 15 === 0) {
      const tri = (t) => [0, 1, 2].map((k) => idx[3 * t + k]);
      const desc = (v) => `${v}${slot[v] >= 0 ? '*' : ''}[${[0, 1, 2].map((k) => (100 * pos[3 * v + k]).toFixed(1))} n${[0, 1, 2].map((k) => nrm[3 * v + k].toFixed(1))}]`;
      for (const cut of c.cuts) for (const [h, q] of cut.pairs) console.log(f, bend.toFixed(0), 'head', tri(h).map(desc).join(' '), '| chest', tri(q).map(desc).join(' '));
    }
    const bin = bins.find((r) => bend < r.hi);
    bin.frames++;
    if (c.crossings) bin.crossed++;
    if (bend < 60 && c.crossings > worst.crossings) worst = { crossings: c.crossings, bend, depth: c.depth, frame: f };
    if (sc.measured) {
      compared++;
      if (sc.measured[f].crossings === c.crossings && Math.abs(sc.measured[f].bend - bend) < 0.5) agree++;
    }
  });
  return { bins, worst, agree, compared, moved };
}
function report(name, sc) {
  const r = evaluate(sc);
  const within = r.bins.slice(0, 3).reduce((a, b) => ({ frames: a.frames + b.frames, crossed: a.crossed + b.crossed }), { frames: 0, crossed: 0 });
  console.log(`  ${name}: ${r.bins.map((b) => `${b.lo}-${b.hi} deg ${b.crossed} of ${b.frames}`).join(', ')}; within 60 deg ${within.crossed} of ${within.frames} (${((100 * within.crossed) / Math.max(1, within.frames)).toFixed(0)}%); worst ${r.worst.crossings} crossings at ${r.worst.bend?.toFixed(0)} deg; largest displacement ${(100 * r.moved).toFixed(1)} cm${r.compared ? `; matches the live measure on ${r.agree} of ${r.compared} frames` : ''}`);
  return within;
}

console.log(`neck blends over ${band} m ${helperOn ? 'through the helper' : 'chest to head directly'}; ${vars.length} vertices may move, ${edges.length} edges, ${pairs.length} pairs kept apart`);
if (fitting) {
  const ctx = prepare(fitScenes);
  console.log(`fitting on ${fitFiles.map((f) => path.basename(f)).join(', ')}: ${ctx.n} frames; energy ${energy(ctx, false).toFixed(5)} with skinning alone`);
  const m1 = new Float64Array(D.length), m2 = new Float64Array(D.length);
  const B1 = 0.9, B2 = 0.999;
  energy(ctx, true);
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
    const E = energy(ctx, true);
    if (it % 100 === 0) console.log(`iteration ${it}: energy ${E.toFixed(5)}`);
  }
  console.log('fitted scenes:');
  fitFiles.forEach((f, k) => report(path.basename(f), fitScenes[k]));
}
console.log(fitting ? 'held-out scenes:' : `measured ${!process.env.NONE && fs.existsSync(neckFile) ? 'with' : 'without'} the neck correctives:`);
const total = { frames: 0, crossed: 0 };
checkFiles.forEach((f, k) => { const w = report(path.basename(f), checkScenes[k]); total.frames += w.frames; total.crossed += w.crossed; });
console.log(`  all: within 60 deg ${total.crossed} of ${total.frames} frames crossed (${((100 * total.crossed) / Math.max(1, total.frames)).toFixed(1)}%)`);
if (!fitting) normals();

// How well the shading follows the correctives: per corrected vertex and frame, the angle between
// the shading normal and the skinned normal turned as far as the triangles round the vertex turn
// when the correctives move them, with and without the normal turns (src/correctives.js).
function normals() {
  const files = [shoulderCorrectives, ...(fs.existsSync(neckFile) && !process.env.NONE ? [JSON.parse(fs.readFileSync(neckFile, 'utf8'))] : [])];
  const A = parseCorrectives(files, nv), N = normalDeltas(A, pos, nrm, idx), nf = A.nf;
  const pairBones = A.between.map(([a, b]) => [segments.indexOf(a), segments.indexOf(b)]);
  const roundOf = new Map();
  for (let t = 0; t < nt; t++) for (let c = 0; c < 3; c++) { const p = pid[idx[3 * t + c]]; if (!roundOf.has(p)) roundOf.set(p, []); roundOf.get(p).push(t); }
  const verts = [];
  for (let v = 0; v < nv; v++) if (A.pair[v] >= 0 && A.D.subarray(v * nf * 3, (v + 1) * nf * 3).some((x) => x)) verts.push(v);
  const before = [], after = [], b = [0, 0, 0];
  const angle = (u, w) => Math.acos(Math.max(-1, Math.min(1, u[0] * w[0] + u[1] * w[1] + u[2] * w[2])));
  const unit = (u) => { const l = Math.hypot(...u); return u.map((x) => x / l); };
  for (const sc of checkScenes) sc.frames.forEach((frame, f) => {
    if (f % 5) return;
    const K = skinning(sc, frame), F = pairBones.map(([a, c]) => A.features(turn(K[a], K[c])));
    const placed = (v, on) => {
      b[0] = pos[3 * v]; b[1] = pos[3 * v + 1]; b[2] = pos[3 * v + 2];
      const p = A.pair[v];
      if (on && p >= 0) for (let j = 0; j < nf; j++) for (let c = 0; c < 3; c++) b[c] += F[p][j] * A.D[(v * nf + j) * 3 + c];
      return skin(K, v, b, [0, 0, 0]);
    };
    const faceNormal = (v, on) => {
      const sum = [0, 0, 0];
      for (const t of roundOf.get(pid[v])) {
        const [a, c, d] = [0, 1, 2].map((k) => placed(idx[3 * t + k], on));
        const u = [c[0] - a[0], c[1] - a[1], c[2] - a[2]], w = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
        sum[0] += u[1] * w[2] - u[2] * w[1]; sum[1] += u[2] * w[0] - u[0] * w[2]; sum[2] += u[0] * w[1] - u[1] * w[0];
      }
      return unit(sum);
    };
    for (const v of verts) {
      const R = [0, 0, 0, 0, 0, 0, 0, 0, 0];
      for (let k = 0; k < 4; k++) {
        const w = skinWeight[4 * v + k] / 255;
        if (!w) continue;
        const m = K[skinIndex[4 * v + k]];
        for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) R[3 * c + r] += w * m[4 * c + r];
      }
      const rot = (n) => unit([0, 1, 2].map((r) => R[r] * n[0] + R[3 + r] * n[1] + R[6 + r] * n[2]));
      const n0 = [nrm[3 * v], nrm[3 * v + 1], nrm[3 * v + 2]], [t1, t2] = tangents(n0), p = A.pair[v];
      const n1 = [...n0];
      for (let j = 0; j < nf; j++) for (let c = 0; c < 3; c++) n1[c] += F[p][j] * (N[(v * nf + j) * 2] * t1[c] + N[(v * nf + j) * 2 + 1] * t2[c]);
      const g0 = faceNormal(v, false), g1 = faceNormal(v, true), s0 = rot(n0);
      const target = unit([0, 1, 2].map((c) => s0[c] + g1[c] - g0[c]));
      before.push(angle(s0, target));
      after.push(angle(rot(unit(n1)), target));
    }
  });
  const stat = (xs) => { const s = [...xs].sort((x, y) => x - y), deg = (x) => ((180 / Math.PI) * x).toFixed(1); return `mean ${deg(xs.reduce((x, y) => x + y, 0) / xs.length)} deg, p95 ${deg(s[Math.floor(0.95 * (s.length - 1))])} deg, max ${deg(s.at(-1))} deg`; };
  console.log(`normals of ${verts.length} corrected vertices over every 5th frame: shading off the corrected surface by ${stat(before)} with positions corrected alone, ${stat(after)} with the normals turned too`);
}
if (fitting && !process.env.DRY) {
  // [vertex, pair 0, NF x (dx, dy, dz) in tenths of a millimeter]
  const out = vars.map((v) => [v, 0, ...Array.from(D.subarray(slot[v] * NF * 3, (slot[v] + 1) * NF * 3), (x) => Math.round(x * 1e4))]).filter((r) => r.slice(2).some((x) => x));
  fs.writeFileSync(neckFile, JSON.stringify({ basis: 'hinge', between: [['torso', 'head']], unit: 1e-4, band, vertices: out }));
  console.log(`neck correctives: ${out.length} vertices`);
}

// Builds the zombie's visible body from the MakeHuman base mesh (hm08, CC0): triangulated skin and
// eyeballs, skin weights over the MuJoCo humanoid's segments, the segments' anchor joints, and the
// baked skin and clothes textures. src/body.js fits it to whatever MuJoCo model is loaded.
// usage: node scripts/build-body.mjs [base.obj]   (downloads the mesh when no path is given)
import fs from 'fs';
import path from 'path';
import { bakeTextures, makeShader, makeRelief, makeHair } from './bake-skin.mjs';
import { lodIndex } from './body-lod.mjs';

const OUT = path.join(path.dirname(new URL(import.meta.url).pathname), '..', 'assets', 'visual');
const SOURCE = 'https://raw.githubusercontent.com/makehumancommunity/makehuman/master/makehuman/data/3dobjs/base.obj';

async function loadObj(file) {
  if (file) return fs.readFileSync(file, 'utf8');
  const res = await fetch(SOURCE);
  if (!res.ok) throw new Error(`${SOURCE}: HTTP ${res.status}`);
  return res.text();
}

function parseObj(text) {
  const v = [], vt = [], groups = {};
  let g = null;
  for (const line of text.split('\n')) {
    const p = line.trim().split(/\s+/);
    if (p[0] === 'v') v.push(p.slice(1, 4).map(Number));
    else if (p[0] === 'vt') vt.push(p.slice(1, 3).map(Number));
    else if (p[0] === 'g') groups[(g = p[1])] ??= [];
    else if (p[0] === 'f') groups[g].push(p.slice(1).map((s) => s.split('/').map((x) => Number(x) - 1)));
  }
  return { v, vt, groups };
}

// MakeHuman is y-up, facing +z, in decimeters with the ground at y = -8.183. The game is z-up,
// facing +x, in meters, ground at z = 0.
const GROUND = 8.183;
const toGame = ([x, y, z]) => [0.1 * z, 0.1 * x, 0.1 * (y + GROUND)];

const sub = (a, b) => a.map((x, k) => x - b[k]);
const add = (a, b) => a.map((x, k) => x + b[k]);
const scale = (a, s) => a.map((x) => x * s);
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const mid = (a, b) => scale(add(a, b), 0.5);

function distToSegment(p, a, b) {
  const ab = sub(b, a), t = Math.max(0, Math.min(1, dot(sub(p, a), ab) / dot(ab, ab)));
  const d = sub(p, add(a, scale(ab, t)));
  return Math.sqrt(dot(d, d));
}

// Named MakeHuman joints (centers of the joint helper cubes) in game coordinates.
function jointsOf(obj) {
  const out = {};
  for (const [name, faces] of Object.entries(obj.groups)) {
    if (!name.startsWith('joint-')) continue;
    const ids = new Set(faces.flatMap((f) => f.map((c) => c[0])));
    let c = [0, 0, 0];
    for (const i of ids) c = add(c, obj.v[i]);
    out[name.slice(6)] = toGame(scale(c, 1 / ids.size));
  }
  return out;
}

// Each segment is a MuJoCo body name with the MakeHuman joints its bone runs between, the radius
// that normalizes distance when assigning skin to it, and how its roll is fixed when it is aligned
// to the MuJoCo bone (see src/body.js).
function segmentsOf(J) {
  // The MuJoCo waist is longer than MakeHuman's lumbar segment, so the waist/chest split sits a
  // little above MakeHuman's spine-2 joint to keep both segments' stretch near equal.
  const waistTop = add(J['spine-2'], scale(sub(J['spine-1'], J['spine-2']), 0.19));
  const S = [
    { name: 'pelvis', from: mid(J['r-upper-leg'], J['l-upper-leg']), to: J['spine-3'], radius: 0.13, roll: 'forward' },
    { name: 'waist_lower', from: J['spine-3'], to: waistTop, radius: 0.13, roll: 'forward' },
    { name: 'torso', from: waistTop, to: mid(J['r-shoulder'], J['l-shoulder']), radius: 0.14, roll: 'forward' },
    { name: 'head', from: J.neck, to: J['head-2'], radius: 0.1, roll: 'forward' },
  ];
  for (const [s, side] of [['r', 'right'], ['l', 'left']]) {
    const toes = mid(J[`${s}-toe-1-1`], J[`${s}-toe-3-1`]);
    S.push(
      { name: `thigh_${side}`, from: J[`${s}-upper-leg`], to: J[`${s}-knee`], radius: 0.075, roll: 'forward' },
      { name: `shin_${side}`, from: J[`${s}-knee`], to: J[`${s}-ankle`], radius: 0.055, roll: 'forward' },
      { name: `foot_${side}`, from: J[`${s}-ankle`], to: toes, radius: 0.045, roll: 'up' },
      { name: `upper_arm_${side}`, from: J[`${s}-shoulder`], to: J[`${s}-elbow`], radius: 0.045, roll: 'forward' },
      { name: `lower_arm_${side}`, from: J[`${s}-elbow`], to: J[`${s}-hand`], radius: 0.038, roll: 'parent' },
      { name: `hand_${side}`, from: J[`${s}-hand`], to: J[`${s}-finger-3-1`], radius: 0.03, roll: 'parent' },
    );
  }
  return S;
}

// The bone lines used for skin assignment run a little past the anatomical joints so a limb's
// skin reaches its whole bone, and the torso's line runs from the hips to the neck.
function assignLines(S, J) {
  return S.map((s) => {
    switch (s.name) {
      case 'head': return [J.neck, add(J['head-2'], [0, 0, -0.02])];
      case 'torso': return [s.from, J.neck];
      default:
        if (s.name.startsWith('hand_')) {
          const tip = J[`${s.name.endsWith('right') ? 'r' : 'l'}-finger-3-4`];
          return [s.from, add(tip, scale(sub(tip, s.to), 0.6))];
        }
        if (s.name.startsWith('foot_')) return [s.from, add(s.to, scale(sub(s.to, s.from), 0.6))];
        return [s.from, s.to];
    }
  });
}

function buildGeometry(obj, groupNames) {
  const key = new Map(), pos = [], uv = [], src = [], tris = [], group = [];
  for (const gname of groupNames) {
    for (const face of obj.groups[gname]) {
      const ids = face.map(([vi, ti]) => {
        const k = `${vi}/${ti}`;
        if (!key.has(k)) {
          key.set(k, pos.length / 3);
          pos.push(...toGame(obj.v[vi]));
          uv.push(...obj.vt[ti]);
          src.push(vi);
          group.push(gname);
        }
        return key.get(k);
      });
      for (let k = 1; k + 1 < ids.length; k++) tris.push(ids[0], ids[k], ids[k + 1]);
    }
  }
  return { pos: Float32Array.from(pos), uv: Float32Array.from(uv), src, tris: Uint32Array.from(tris), group };
}

function vertexNormals(pos, tris, src) {
  const acc = new Map();
  for (let t = 0; t < tris.length; t += 3) {
    const [a, b, c] = [tris[t], tris[t + 1], tris[t + 2]].map((i) => [pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]]);
    const e1 = sub(b, a), e2 = sub(c, a);
    const n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
    for (const i of [tris[t], tris[t + 1], tris[t + 2]]) acc.set(src[i], add(acc.get(src[i]) ?? [0, 0, 0], n));
  }
  const out = new Float32Array(pos.length);
  for (let i = 0; i < src.length; i++) {
    const n = acc.get(src[i]), l = Math.hypot(...n) || 1;
    out.set(scale(n, 1 / l), 3 * i);
  }
  return out;
}

// Nearest bone line by normalized distance, then smoothed over the mesh so joints blend.
// Neighbors of each vertex over shared positions, so UV seams do not split the surface.
function adjacency(geo) {
  const n = geo.src.length;
  const bySrc = new Map();
  geo.src.forEach((s, i) => { if (!bySrc.has(s)) bySrc.set(s, []); bySrc.get(s).push(i); });
  const nbr = Array.from({ length: n }, () => new Set());
  for (let t = 0; t < geo.tris.length; t += 3) {
    for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) {
      if (a !== b) nbr[geo.tris[t + a]].add(geo.tris[t + b]);
    }
  }
  for (const ids of bySrc.values()) for (const i of ids) for (const j of ids) if (i !== j) for (const k of nbr[j]) nbr[i].add(k);
  return nbr.map((s) => [...s]);
}

function skinWeights(geo, S, lines, nb, smoothIters) {
  const n = geo.src.length, ns = S.length;
  let w = new Float32Array(n * ns);
  for (let i = 0; i < n; i++) {
    const p = [geo.pos[3 * i], geo.pos[3 * i + 1], geo.pos[3 * i + 2]];
    if (geo.group[i] !== 'body') {
      w[i * ns + S.findIndex((s) => s.name === 'head')] = 1;
      continue;
    }
    let best = 0, bestD = Infinity;
    S.forEach((s, k) => {
      // A limb never takes skin from the other side of the body's midline.
      if ((s.name.endsWith('_left') && p[1] < 0) || (s.name.endsWith('_right') && p[1] > 0)) return;
      const d = distToSegment(p, ...lines[k]) / s.radius;
      if (d < bestD) { bestD = d; best = k; }
    });
    w[i * ns + best] = 1;
  }
  for (let it = 0; it < smoothIters; it++) {
    const next = new Float32Array(w.length);
    for (let i = 0; i < n; i++) {
      const fixed = geo.group[i] !== 'body';
      const list = fixed ? [] : nb[i];
      for (let k = 0; k < ns; k++) {
        let s = w[i * ns + k];
        for (const j of list) s += w[j * ns + k];
        next[i * ns + k] = s / (1 + list.length);
      }
    }
    w = next;
  }
  const index = new Uint8Array(4 * n), weight = new Uint8Array(4 * n);
  for (let i = 0; i < n; i++) {
    const top = [...w.subarray(i * ns, i * ns + ns)].map((x, k) => [x, k]).sort((a, b) => b[0] - a[0]).slice(0, 4);
    const total = top.reduce((a, [x]) => a + x, 0);
    let left = 255;
    top.forEach(([x, k], j) => {
      const q = j === 3 ? left : Math.round((255 * x) / total);
      index[4 * i + j] = k;
      weight[4 * i + j] = Math.min(left, q);
      left -= weight[4 * i + j];
    });
  }
  return { index, weight };
}

const gauss = (d, sigma) => Math.exp(-((d / sigma) ** 2));
const norm = (a) => scale(a, 1 / (Math.hypot(...a) || 1));
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const smoothstep = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

// Rodrigues rotation of p about the line through c along unit axis a.
function rotateAbout(p, c, a, angle) {
  const v = sub(p, c), cs = Math.cos(angle), sn = Math.sin(angle), d = dot(a, v);
  return add(c, add(add(scale(v, cs), scale(cross(a, v), sn)), scale(a, d * (1 - cs))));
}

// Pushes the skin out by the relief the average mesh lacks on a wasted body (see relief in
// bake-skin.mjs), then curls the fingers into a relaxed half fist, since MakeHuman's are splayed flat.
function shapeLimbs(geo, J, skin, S) {
  const n = geo.src.length, P = geo.pos, normals = vertexNormals(P, geo.tris, geo.src);
  const hand = new Set(S.flatMap((s, k) => (s.name.startsWith('hand_') ? [k] : [])));
  const at = (i) => [P[3 * i], P[3 * i + 1], P[3 * i + 2]];
  const bump = makeRelief(J);
  const offset = new Float32Array(n);
  for (let i = 0; i < n; i++) if (geo.group[i] === 'body') offset[i] = bump(at(i));
  for (const [s, side] of [['r', 'right'], ['l', 'left']]) {
    const sign = side === 'right' ? -1 : 1, wr = J[`${s}-hand`];
    const palm = norm(cross(sub(J[`${s}-finger-2-1`], J[`${s}-finger-5-1`]), sub(J[`${s}-finger-3-1`], wr)));
    const palmN = dot(palm, [0, -sign, 0]) > 0 ? palm : scale(palm, -1);
    // Each joint bends toward the palm, most at the middle joint, blended over a few millimeters
    // so the knuckles round instead of folding.
    const CURL = [0.38, 0.62, 0.42];
    for (let f = 1; f <= 5; f++) {
      const chain = [1, 2, 3, 4].map((k) => J[`${s}-finger-${f}-${k}`]);
      const pts = [...chain, add(chain[3], scale(sub(chain[3], chain[2]), 0.7))];
      const thumb = f === 1;
      for (let i = 0; i < n; i++) {
        if (geo.group[i] !== 'body' || !hand.has(skin.index[4 * i]) || Math.sign(P[3 * i + 1]) !== sign) continue;
        const p = at(i);
        let best = Infinity, other = Infinity;
        for (let k = 0; k < 4; k++) best = Math.min(best, distToSegment(p, pts[k], pts[k + 1]));
        if (best > 0.013) continue;
        for (let g = 1; g <= 5; g++) {
          if (g === f) continue;
          for (let k = 1; k < 4; k++) other = Math.min(other, distToSegment(p, J[`${s}-finger-${g}-${k}`], J[`${s}-finger-${g}-${k + 1}`]));
        }
        if (other < best) continue;
        // Distal joints first, each about its rest position; the proximal ones then carry them.
        let q = p;
        for (let k = 2; k >= 0; k--) {
          const dir = norm(sub(pts[k + 1], pts[k]));
          const w = smoothstep(-0.004, 0.006, dot(sub(p, pts[k]), dir));
          if (w > 0) q = rotateAbout(q, pts[k], norm(cross(dir, palmN)), w * (thumb ? 0.45 : 1) * CURL[k]);
        }
        P.set(q, 3 * i);
      }
    }
  }
  // Copies of a vertex split by UV seams move together, along the shared normal.
  const shared = new Map();
  for (let i = 0; i < n; i++) shared.set(geo.src[i], [...(shared.get(geo.src[i]) ?? []), i]);
  for (const ids of shared.values()) {
    const o = ids.reduce((a, i) => a + offset[i], 0) / ids.length;
    const p = [0, 1, 2].map((c) => P[3 * ids[0] + c] + o * normals[3 * ids[0] + c]);
    for (const i of ids) P.set(p, 3 * i);
  }
}

// Wastes the average adult toward a starved one (flat chest, sunken belly and cheeks), then pushes
// clothed skin out along its normal so the clothes have thickness: loose trousers, a thin shirt.
function sculpt(geo, normals, J, skin, nb, shade) {
  const n = geo.src.length, P = geo.pos;
  const at = (i) => [P[3 * i], P[3 * i + 1], P[3 * i + 2]];
  const front = (lo, hi, lat) => {
    let best = null;
    for (let i = 0; i < n; i++) {
      const p = at(i);
      if (geo.group[i] === 'body' && p[2] > lo && p[2] < hi && lat(p[1]) && (!best || p[0] > best[0])) best = p;
    }
    return best;
  };
  const chest = [front(1.15, 1.35, (y) => y > 0.05 && y < 0.14), front(1.15, 1.35, (y) => y < -0.05 && y > -0.14)];
  const belly = front(J['spine-3'][2], J['spine-3'][2] + 0.1, (y) => Math.abs(y) < 0.03);
  const cheeks = [J['r-eye'], J['l-eye']].map((e) => [e[0] - 0.005, e[1] * 1.25, e[2] - 0.045]);
  const offset = new Float32Array(n), cloth = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (geo.group[i] !== 'body') continue;
    const p = at(i), nx = normals[3 * i];
    let back = 0;
    if (nx > 0) {
      for (const c of chest) back += 0.024 * gauss(Math.hypot(p[0] - c[0], p[1] - c[1], 1.3 * (p[2] - c[2])), 0.055);
      back += 0.016 * gauss(Math.hypot(p[1] - belly[1], p[2] - belly[2] - 0.02), 0.075);
    }
    P[3 * i] -= back * nx;
    let sink = 0;
    for (const c of cheeks) sink += 0.0045 * gauss(Math.hypot(p[0] - c[0], p[1] - c[1], p[2] - c[2]), 0.018);
    const s = shade(p, skin.index[4 * i], geo.group[i]);
    cloth[i] = s.cloth;
    offset[i] = s.cloth ? (p[2] < J['spine-3'][2] ? 0.016 : 0.006) : -sink;
  }
  for (let it = 0; it < 2; it++) {
    const next = Float32Array.from(offset);
    for (let i = 0; i < n; i++) {
      if (geo.group[i] !== 'body' || !nb[i].length) continue;
      next[i] = (offset[i] + nb[i].reduce((a, j) => a + offset[j], 0)) / (1 + nb[i].length);
    }
    offset.set(next);
  }
  // Copies of a vertex split by UV seams must move together or the seam opens.
  const shared = new Map();
  for (let i = 0; i < n; i++) shared.set(geo.src[i], [...(shared.get(geo.src[i]) ?? []), i]);
  for (const ids of shared.values()) {
    const o = ids.reduce((a, i) => a + offset[i], 0) / ids.length;
    const p = [0, 1, 2].map((c) => P[3 * ids[0] + c] + o * normals[3 * ids[0] + c]);
    for (const i of ids) P.set(p, 3 * i);
  }
  return cloth;
}

const obj = parseObj(await loadObj(process.argv[2]));
const J = jointsOf(obj);
J['head-top'] = obj.groups.body.flat().reduce((top, [vi]) => { const p = toGame(obj.v[vi]); return p[2] > top[2] ? p : top; }, [0, 0, -1]);
const S = segmentsOf(J);
const geo = buildGeometry(obj, ['body', 'helper-l-eye', 'helper-r-eye']);
const nb = adjacency(geo);
const skin = skinWeights(geo, S, assignLines(S, J), nb, 12);
const restPos = Float32Array.from(geo.pos);
shapeLimbs(geo, J, skin, S);
const cloth = sculpt(geo, vertexNormals(geo.pos, geo.tris, geo.src), J, skin, nb, makeShader(J, S));
const normals = vertexNormals(geo.pos, geo.tris, geo.src);

// Lower detail index buffers over the same vertices, for zombies further away: [share of skin kept].
const LODS = [0.45, 0.2];
const lods = LODS.map((keep) => lodIndex(geo.pos, geo.uv, geo.tris, (t) => geo.group[geo.tris[3 * t]] === 'body', keep));
// The sun's shadow of a body is a silhouette a few dozen shadow-map texels long, so it is cast by
// a much coarser skin without the eyes, stored after the drawn levels.
const SHADOW_KEEP = 0.07;
lods.push(lodIndex(geo.pos, geo.uv, geo.tris, (t) => geo.group[geo.tris[3 * t]] === 'body', SHADOW_KEEP, false));

const n = geo.src.length;
const hairAt = makeHair(J);
const hair = Uint8Array.from({ length: n }, (_, i) => (geo.group[i] === 'body' ? Math.round(255 * hairAt([restPos[3 * i], restPos[3 * i + 1], restPos[3 * i + 2]])) : 0));
const parts = [geo.pos, normals, geo.uv, skin.index, skin.weight, cloth, hair, geo.tris, ...lods];
const bytes = parts.map((a) => Buffer.from(a.buffer, a.byteOffset, a.byteLength));
bytes.splice(7, 0, Buffer.alloc((4 - ((2 * n) % 4)) % 4));
const bin = Buffer.concat(bytes);
const eyes = { right: J['r-eye'], left: J['l-eye'] };
fs.mkdirSync(OUT, { recursive: true });
fs.writeFileSync(path.join(OUT, 'body.bin'), bin);
fs.writeFileSync(path.join(OUT, 'body.json'), JSON.stringify({
  source: SOURCE,
  license: 'CC0-1.0 (MakeHuman base mesh hm08, released as CC0 in September 2020)',
  vertices: n,
  triangles: geo.tris.length / 3,
  lodTriangles: lods.map((l) => l.length / 3),
  // The last lodTriangles entry only casts the shadow.
  shadowLod: true,
  layout: ['position f32x3', 'normal f32x3', 'uv f32x2', 'skinIndex u8x4', 'skinWeight u8x4', 'cloth u8', 'hair cover u8', 'pad to 4 bytes', 'index u32x3', 'lodIndex u32x3 per lodTriangles entry'],
  segments: S.map(({ name, from, to, roll }) => ({ name, from, to, roll })),
  joints: J,
  eyes,
}, (k, v) => (typeof v === 'number' ? +v.toFixed(5) : v), 1));
console.log(`body: ${n} vertices, ${geo.tris.length / 3} triangles (${lods.map((l) => l.length / 3).join(', ')} at lower detail), ${S.length} segments, ${(bin.length / 1e6).toFixed(2)} MB`);
if (!process.env.NO_BAKE) bakeTextures({ geo: { ...geo, pos: restPos }, normals, J, skin, S, out: OUT });

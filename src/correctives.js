// Pose-space correctives for the shoulders and the neck (fitted by scripts/fit-correctives.mjs
// and scripts/fit-neck.mjs). Each such vertex moves in the bind pose, before skinning, by a sum
// of fitted displacements weighted by features of how one bone is turned against another (an arm
// or the head against the chest), and its normal turns with the surface it moved. Shared by the
// fits and the game so all compute the features the same way.

// Features of a turn given as its rotation vector r, in the chest's bind frame.
export const BASES = {
  lin: (r) => [r[0], r[1], r[2]],
  // Each component's positive and negative part, so raising and lowering an arm correct apart.
  hinge: (r) => [Math.max(0, r[0]), Math.max(0, -r[0]), Math.max(0, r[1]), Math.max(0, -r[1]), Math.max(0, r[2]), Math.max(0, -r[2])],
  quad: (r) => [r[0], r[1], r[2], r[0] * r[0], r[1] * r[1], r[2] * r[2], r[0] * r[1], r[1] * r[2], r[2] * r[0]],
};

// Rotation vector of Ra^T Rb, for the rotation parts of column-major 4x4 matrices a and b (the
// chest's and the arm's skinning matrices, so it is zero in the bind pose).
export function turn(a, b, out = [0, 0, 0]) {
  const R = (r, c) => a[r * 4] * b[c * 4] + a[r * 4 + 1] * b[c * 4 + 1] + a[r * 4 + 2] * b[c * 4 + 2];
  const cos = Math.max(-1, Math.min(1, (R(0, 0) + R(1, 1) + R(2, 2) - 1) / 2)), ang = Math.acos(cos), s = Math.sin(ang);
  if (s < 1e-6) {
    out[0] = out[1] = out[2] = 0;
    return out;
  }
  const k = ang / (2 * s);
  out[0] = (R(2, 1) - R(1, 2)) * k;
  out[1] = (R(0, 2) - R(2, 0)) * k;
  out[2] = (R(1, 0) - R(0, 1)) * k;
  return out;
}

// Parses correctives files over n vertices into one set: per vertex the pair of bones whose turn
// moves it (-1 for none) and NF x 3 displacements in meters. The files share a basis; each lists
// its pairs (between) and numbers its vertices' pairs from 0.
export function parseCorrectives(files, n) {
  const basis = files[0].basis, nf = BASES[basis]([0, 0, 0]).length;
  const pair = new Int8Array(n).fill(-1), D = new Float32Array(n * nf * 3), between = [];
  for (const json of files) {
    if (json.basis !== basis) throw new Error(`correctives: basis ${json.basis} is not ${basis}`);
    for (const [v, p, ...d] of json.vertices) {
      pair[v] = between.length + p;
      for (let i = 0; i < nf * 3; i++) D[v * nf * 3 + i] = d[i] * json.unit;
    }
    between.push(...json.between);
  }
  return { basis, features: BASES[basis], nf, pair, D, between };
}

// Two unit vectors spanning the plane normal to unit n, the same way in the shader (src/zombies.js).
export function tangents(n) {
  const a = Math.abs(n[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0], d = a[0] * n[0] + a[1] * n[1] + a[2] * n[2];
  const t = [a[0] - d * n[0], a[1] - d * n[1], a[2] - d * n[2]], l = Math.hypot(...t);
  t[0] /= l; t[1] /= l; t[2] /= l;
  return [t, [n[1] * t[2] - n[2] * t[1], n[2] * t[0] - n[0] * t[2], n[0] * t[1] - n[1] * t[0]]];
}

// How each corrected vertex's normal turns per unit of each feature, as NF x 2 components along
// tangents() of its modelled normal: the derivative of the area-weighted normal of the triangles
// round it as the displacements move them. Vertices sharing a position across UV seams share
// their triangles.
export function normalDeltas(C, position, normal, index) {
  const n = position.length / 3, nf = C.nf, N = new Float32Array(n * nf * 2), EPS = 0.01;
  const key = new Map(), pid = new Int32Array(n);
  for (let v = 0; v < n; v++) {
    const k = `${Math.round(position[3 * v] * 1e5)},${Math.round(position[3 * v + 1] * 1e5)},${Math.round(position[3 * v + 2] * 1e5)}`;
    if (!key.has(k)) key.set(k, key.size);
    pid[v] = key.get(k);
  }
  const moved = new Set();
  for (let v = 0; v < n; v++) if (C.pair[v] >= 0) moved.add(pid[v]);
  const round = new Map();
  for (let t = 0; t < index.length / 3; t++) {
    for (let c = 0; c < 3; c++) {
      const p = pid[index[3 * t + c]];
      if (!moved.has(p)) continue;
      if (!round.has(p)) round.set(p, []);
      round.get(p).push(t);
    }
  }
  // Vertex v with the displacements of pair p's feature j, e of it.
  const at = (v, p, j, e, out) => {
    out[0] = position[3 * v]; out[1] = position[3 * v + 1]; out[2] = position[3 * v + 2];
    if (C.pair[v] === p) for (let c = 0; c < 3; c++) out[c] += e * C.D[(v * nf + j) * 3 + c];
    return out;
  };
  const a = [0, 0, 0], b = [0, 0, 0], c = [0, 0, 0];
  const faceSum = (tris, p, j, e) => {
    const s = [0, 0, 0];
    for (const t of tris) {
      at(index[3 * t], p, j, e, a); at(index[3 * t + 1], p, j, e, b); at(index[3 * t + 2], p, j, e, c);
      const u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], w = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
      s[0] += u[1] * w[2] - u[2] * w[1]; s[1] += u[2] * w[0] - u[0] * w[2]; s[2] += u[0] * w[1] - u[1] * w[0];
    }
    const l = Math.hypot(...s);
    return s.map((x) => x / l);
  };
  for (let v = 0; v < n; v++) {
    if (C.pair[v] < 0) continue;
    const tris = round.get(pid[v]), [t1, t2] = tangents([normal[3 * v], normal[3 * v + 1], normal[3 * v + 2]]), p = C.pair[v], rest = faceSum(tris, p, 0, 0);
    for (let j = 0; j < nf; j++) {
      const m = faceSum(tris, p, j, EPS), d = [0, 1, 2].map((k) => (m[k] - rest[k]) / EPS);
      N[(v * nf + j) * 2] = d[0] * t1[0] + d[1] * t1[1] + d[2] * t1[2];
      N[(v * nf + j) * 2 + 1] = d[0] * t2[0] + d[1] * t2[1] + d[2] * t2[2];
    }
  }
  return N;
}

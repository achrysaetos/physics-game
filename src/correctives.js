// Pose-space correctives for the shoulders (fitted by scripts/fit-correctives.mjs). Each
// shoulder vertex moves in the bind pose, before skinning, by a sum of fitted displacements
// weighted by features of how its arm is turned against the chest. Shared by the fit and the game
// so both compute the features the same way.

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

// Parses correctives.json over n vertices: per vertex its side (-1 for none) and NF x 3
// displacements in meters.
export function parseCorrectives(json, n) {
  const nf = BASES[json.basis]([0, 0, 0]).length;
  const side = new Int8Array(n).fill(-1), D = new Float32Array(n * nf * 3);
  for (const [v, s, ...d] of json.vertices) {
    side[v] = s;
    for (let i = 0; i < nf * 3; i++) D[v * nf * 3 + i] = d[i] * json.unit;
  }
  return { basis: json.basis, features: BASES[json.basis], nf, side, D, between: json.between };
}

// Whether the head's skin passes through the chest's as the neck bends, measured on the skinned
// mesh: the chin's depth into the chest, and the skin of the neck cut by three planes along the
// chest's midline, where an outline of head skin crossing an outline of chest skin is one passing
// through the other. Plain arrays only, so test/neckclip.mjs runs it on the live page and
// scripts/fit-neck.mjs on recorded frames.
// mesh: bind-space pos, nrm, idx, skinIndex, skinWeight (0-255) as the game skins it; segments:
// bone names in skeleton order. Matrices are column-major 4x4 skinning matrices (bone world times
// inverse bind), so the identity in the bind pose.

const app = (m, x, y, z) => [m[0] * x + m[4] * y + m[8] * z + m[12], m[1] * x + m[5] * y + m[9] * z + m[13], m[2] * x + m[6] * y + m[10] * z + m[14]];

// The inverse of a rigid column-major 4x4.
export function rigidInverse(m) {
  const o = new Float64Array(16);
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) o[4 * c + r] = m[4 * r + c];
  for (let r = 0; r < 3; r++) o[12 + r] = -(o[r] * m[12] + o[4 + r] * m[13] + o[8 + r] * m[14]);
  o[15] = 1;
  return o;
}

export function neckRegion({ pos, nrm, idx, skinIndex, skinWeight }, segments) {
  const head = segments.indexOf('head'), chest = segments.indexOf('torso'), neck = segments.indexOf('neck');
  const nv = pos.length / 3, nt = idx.length / 3;
  const weight = (v, b) => { let w = 0; for (let k = 0; k < 4; k++) if (skinIndex[4 * v + k] === b) w += skinWeight[4 * v + k]; return w / 255; };
  // How much of a vertex goes with the head: the helper turns half as far.
  const headShare = (v) => weight(v, head) + 0.5 * (neck < 0 ? 0 : weight(v, neck));
  // The chin and jaw (the front of the head below the mouth) against the front of the chest
  // below the collarbones; the neck between them is left out, where head and chest skin meet.
  const all = [];
  for (let v = 0; v < nv; v++) if (headShare(v) > 200 / 255) all.push(v);
  const zs = all.map((v) => pos[3 * v + 2]).sort((a, b) => a - b), xs = all.map((v) => pos[3 * v]).sort((a, b) => a - b);
  const neckZ = zs[0], chinTop = neckZ + 0.07, front = xs[Math.floor(0.6 * xs.length)];
  const chin = all.filter((v) => pos[3 * v + 2] < chinTop && pos[3 * v] > front);
  const chestFront = [];
  for (let v = 0; v < nv; v++) if (weight(v, chest) > 128 / 255 && pos[3 * v + 2] < neckZ - 0.03 && nrm[3 * v] > 0.3) chestFront.push(v);
  // Triangles of the neck region, each tagged head or chest by its first vertex's share.
  const cut = [];
  for (let t = 0; t < nt; t++) {
    const v = idx[3 * t], z = pos[3 * v + 2];
    if (z < neckZ - 0.3 || z > neckZ + 0.15 || Math.abs(pos[3 * v + 1]) > 0.1) continue;
    let b = 0;
    for (let k = 1; k < 4; k++) if (skinWeight[4 * v + k] > skinWeight[4 * v + b]) b = k;
    b = skinIndex[4 * v + b];
    if (b === head || b === chest || b === neck) cut.push([t, headShare(v) > 0.5]);
  }
  return { head, chest, neck, neckZ, chin, chestFront, cut, idx, nrm };
}

// The cut at lateral offset y in the chest's bind frame, from each vertex's position there:
// segments in (forward, up) chest coordinates, and where head skin properly crosses chest skin.
export function section(region, local, y) {
  const { cut, idx } = region, segs = [];
  for (const [t, isHead] of cut) {
    const p = [0, 1, 2].map((c) => local(idx[3 * t + c])), pts = [];
    for (let e = 0; e < 3; e++) {
      const a = p[e], b = p[(e + 1) % 3], da = a[1] - y, db = b[1] - y;
      if (da * db >= 0 || da === db) continue;
      const f = da / (da - db);
      pts.push([-(a[0] + f * (b[0] - a[0])), a[2] + f * (b[2] - a[2])]);
    }
    if (pts.length === 2) segs.push({ a: pts[0], b: pts[1], head: isHead, t });
  }
  // Ones that only meet end to end are the seam where the neck's head skin joins its chest skin.
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const near = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1]) < 0.002;
  const hs = segs.filter((s) => s.head), cs = segs.filter((s) => !s.head), hits = [], pairs = [];
  for (const h of hs) for (const c of cs) {
    if (near(h.a, c.a) || near(h.a, c.b) || near(h.b, c.a) || near(h.b, c.b)) continue;
    const d1 = cross(c.a, c.b, h.a), d2 = cross(c.a, c.b, h.b), d3 = cross(h.a, h.b, c.a), d4 = cross(h.a, h.b, c.b);
    if (d1 * d2 < 0 && d3 * d4 < 0) {
      hits.push([(h.a[0] + h.b[0]) / 2, (h.a[1] + h.b[1]) / 2]);
      pairs.push([h.t, c.t]);
    }
  }
  return { segs, hits, pairs };
}

export const PLANES = [-0.04, 0, 0.04];

// One frame: world(v) gives vertex v skinned, K the segments' skinning matrices.
// depth: how far the chin sinks below the nearest chest vertex's tangent plane (negative when
// clear); crossings: in the three cuts; turn: the head's rotation on the chest in rad.
export function clip(region, world, K) {
  const { chest, head, chin, chestFront, nrm } = region;
  const Kc = K[chest], toChest = rigidInverse(Kc);
  const cp = chestFront.map(world), cn = chestFront.map((v) => {
    const n = [nrm[3 * v], nrm[3 * v + 1], nrm[3 * v + 2]];
    return [0, 1, 2].map((r) => Kc[r] * n[0] + Kc[4 + r] * n[1] + Kc[8 + r] * n[2]);
  });
  let gap = Infinity;
  for (const v of chin) {
    const p = world(v);
    let best = Infinity, k = -1;
    cp.forEach((c, j) => { const d = (c[0] - p[0]) ** 2 + (c[1] - p[1]) ** 2 + (c[2] - p[2]) ** 2; if (d < best) { best = d; k = j; } });
    gap = Math.min(gap, (p[0] - cp[k][0]) * cn[k][0] + (p[1] - cp[k][1]) * cn[k][1] + (p[2] - cp[k][2]) * cn[k][2]);
  }
  const at = new Map(), local = (v) => at.get(v) ?? at.set(v, app(toChest, ...world(v))).get(v);
  const cuts = PLANES.map((y) => section(region, local, y));
  return { depth: -gap, crossings: cuts.reduce((n, c) => n + c.hits.length, 0), cuts };
}

// a^-1 b for rigid column-major 4x4s.
export function relative(a, b) {
  const ai = rigidInverse(a), o = new Float64Array(16);
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) { let x = 0; for (let k = 0; k < 4; k++) x += ai[4 * k + r] * b[4 * c + k]; o[4 * c + r] = x; }
  return o;
}

// The head's turn on the chest in rad, from the one in pose K0 to the one in pose K.
export const headTurn = (region, K0, K) => angleBetween(relative(K0[region.chest], K0[region.head]), relative(K[region.chest], K[region.head]));

// Angle in rad of rotation b relative to rotation a (column-major 4x4s).
export function angleBetween(a, b) {
  let tr = 0;
  for (let r = 0; r < 3; r++) for (let k = 0; k < 3; k++) tr += a[4 * r + k] * b[4 * r + k];
  return Math.acos(Math.max(-1, Math.min(1, (tr - 1) / 2)));
}

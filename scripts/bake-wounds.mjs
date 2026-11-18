// Bakes the wound decal atlas: 4x4 tiles of 256 px, each a wound seen face-on with its color,
// coverage (alpha) and a height field turned into a tangent-space normal map. src/wounds.js maps
// a tile onto the skinned mesh around each hit.
// usage: node scripts/bake-wounds.mjs
import fs from 'fs';
import path from 'path';
import { encodePng } from './png.mjs';
import { noise } from './bake-skin.mjs';

const OUT = path.join(path.dirname(new URL(import.meta.url).pathname), '..', 'assets', 'visual');
const TILE = 256, N = 4 * TILE;
// Physical width of a tile in meters per atlas row; src/wounds.js reads the same table.
export const WOUND_TILES = {
  skin: { row: 0, size: 0.04 }, cloth: { row: 1, size: 0.04 }, exit: { row: 2, size: 0.1 }, head: { row: 3, size: 0.16 },
};

const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
const fract = (x) => x - Math.floor(x);
const mix = (a, b, t) => a.map((v, k) => v + (b[k] - v) * t);
const n2 = (x, y, f, seed) => noise(x * f + seed, y * f - seed, seed * 0.37);
const fbm2 = (x, y, f, seed, oct = 3) => {
  let a = 0, amp = 0.5;
  for (let o = 0; o < oct; o++, f *= 2.1, amp *= 0.5) a += amp * n2(x, y, f, seed + 13 * o);
  return a;
};

// Each wound returns [r, g, b] (sRGB 0-255), alpha 0-1 and height (meters-ish, negative is deep).
function skinEntry(x, y, seed) {
  const r = Math.hypot(x, y), th = Math.atan2(y, x);
  const hole = 0.0034 * (1 + 0.18 * n2(Math.cos(th), Math.sin(th), 2.5, seed));
  const collar = hole + 0.0016 * (1 + 0.5 * n2(Math.cos(th), Math.sin(th), 3, seed + 5));
  let col = [124, 84, 98], a = 0.45 * smooth(0.013, 0.006, r), h = 0;
  const smear = smooth(0.009, 0.004, r * (1 + 0.4 * fbm2(x, y, 300, seed)));
  col = mix(col, [118, 12, 10], smear);
  a = Math.max(a, 0.85 * smear);
  if (r < collar) { col = mix(col, [104, 40, 32], 0.9); a = 1; h = 0.0004 * smooth(hole, collar, r); }
  if (r < hole) { const d = smooth(hole, 0.3 * hole, r); col = mix([60, 8, 8], [12, 2, 2], d); h = -0.004 * d; }
  return [col, a, h];
}

function clothEntry(x, y, seed) {
  const r = Math.hypot(x, y), th = Math.atan2(y, x);
  const fibers = n2(Math.cos(th) * 3, Math.sin(th) * 3, 6, seed) + 0.5 * n2(th * 9, r * 400, 1, seed + 3);
  const hole = 0.0042 * (1 + 0.35 * fibers);
  let col = [72, 10, 8], a = 0.8 * smooth(0.014, 0.007, r * (1 + 0.3 * fbm2(x, y, 200, seed))), h = 0;
  if (r < hole + 0.0015) {
    const fray = smooth(hole + 0.0015, hole, r);
    col = mix(col, [52, 46, 40], 0.6 * fray * (0.5 + 0.5 * n2(th * 20, r * 900, 1, seed)));
    a = 1;
    h = 0.0003 * fray;
  }
  if (r < hole) { const d = smooth(hole, 0.4 * hole, r); col = mix([48, 6, 6], [10, 2, 2], d); h = -0.003 * d; }
  return [col, a, h];
}

// A torn exit: a stellate split with tissue pushed out through it.
function exitWound(x, y, seed, scale = 1, bone = false) {
  const r = Math.hypot(x, y) / scale, th = Math.atan2(y, x);
  // Splits run out from the hole at uneven angles and lengths, like skin torn from inside.
  let split = 0;
  for (let k = 0; k < 3 + (seed % 3); k++) {
    const at = 6.283 * fract(Math.sin(seed * 12.9898 + k * 78.233) * 43758.55);
    const len = 0.4 + 0.6 * fract(Math.sin(seed * 4.1 + k * 17.7) * 9631.3);
    split = Math.max(split, len * Math.pow(Math.max(0, Math.cos(th - at)), 18));
  }
  const edge = 0.008 * (1 + 0.7 * fbm2(Math.cos(th), Math.sin(th), 1.5, seed)) + 0.016 * split;
  const tissue = fbm2(x / scale, y / scale, 260, seed + 1, 4);
  let col = [92, 8, 6], a = 0.9 * smooth(edge * 2.1, edge * 1.1, r * (1 + 0.35 * fbm2(x, y, 120, seed + 2))), h = 0;
  if (r < edge * 1.25) {
    const flap = smooth(edge * 1.25, edge, r);
    col = mix(col, mix([150, 40, 36], [176, 92, 84], smooth(-0.1, 0.3, tissue)), flap);
    a = Math.max(a, flap);
    h = 0.0012 * flap * (0.6 + 0.4 * tissue) * scale;
  }
  if (r < edge) {
    const depth = smooth(edge, edge * 0.35, r);
    col = mix(mix([120, 22, 20], [168, 132, 96], smooth(0.25, 0.4, tissue) * 0.7), [14, 2, 2], depth);
    if (bone) {
      const chip = smooth(0.32, 0.4, n2(x / scale, y / scale, 700, seed + 9)) * smooth(edge, edge * 0.6, r);
      col = mix(col, [206, 196, 172], chip);
      col = mix(col, [170, 128, 128], 0.6 * smooth(0.1, 0.3, n2(x / scale, y / scale, 400, seed + 11)) * depth);
    }
    h = -0.006 * depth * scale + 0.0008 * tissue * (1 - depth);
  }
  return [col, a, h];
}

const WOUNDS = [
  (x, y, s) => skinEntry(x, y, s),
  (x, y, s) => clothEntry(x, y, s),
  (x, y, s) => exitWound(x, y, s),
  (x, y, s) => exitWound(x, y, s, 2.6, true),
];

const albedo = new Uint8Array(4 * N * N), heights = new Float32Array(N * N), metersPerPx = new Float32Array(N * N);
for (const tile of Object.values(WOUND_TILES)) {
  const size = tile.size;
  for (let col = 0; col < 4; col++) {
    const seed = 3 + 7 * col + 31 * tile.row;
    for (let py = 0; py < TILE; py++) for (let px = 0; px < TILE; px++) {
      const x = ((px + 0.5) / TILE - 0.5) * size, y = ((py + 0.5) / TILE - 0.5) * size;
      const [c, a, h] = WOUNDS[tile.row](x, y, seed);
      const k = (tile.row * TILE + py) * N + col * TILE + px;
      const edge = smooth(0.5, 0.42, Math.max(Math.abs(x), Math.abs(y)) / size);
      albedo.set([...c.map((v) => Math.round(v)), Math.round(255 * a * edge)], 4 * k);
      heights[k] = h;
      metersPerPx[k] = size / TILE;
    }
  }
}
const normal = new Uint8Array(3 * N * N);
for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
  const k = y * N + x;
  const at = (xx, yy) => heights[Math.min(N - 1, Math.max(0, yy)) * N + Math.min(N - 1, Math.max(0, xx))];
  const s = 2 * metersPerPx[k];
  const du = (at(x + 1, y) - at(x - 1, y)) / s, dv = -(at(x, y + 1) - at(x, y - 1)) / s;
  const l = Math.hypot(du, dv, 1);
  normal.set([127.5 - 127.5 * du / l, 127.5 - 127.5 * dv / l, 127.5 + 127.5 / l].map(Math.round), 3 * k);
}
fs.writeFileSync(path.join(OUT, 'wounds.png'), encodePng(N, N, albedo, 4));
fs.writeFileSync(path.join(OUT, 'wounds-normal.png'), encodePng(N, N, normal, 3));
fs.writeFileSync(path.join(OUT, 'wounds.json'), JSON.stringify({ tile: TILE, tiles: WOUND_TILES }));
console.log(`wound atlas ${N}x${N} written`);

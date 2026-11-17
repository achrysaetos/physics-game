// Bakes the zombie's skin and clothes into the body's UV atlas: albedo, a material map (R cloth
// mask, G roughness) and a tangent-space normal map. Every texel is shaded from where it sits on the
// MakeHuman mesh, so clothes, tears, veins and ribs line up across UV seams.
import fs from 'fs';
import path from 'path';
import { encodePng } from './png.mjs';

const N = 1024;

// Perlin's improved noise with a fixed permutation, so the bake is reproducible.
const PERM = (() => {
  const p = Array.from({ length: 256 }, (_, i) => i);
  let s = 1234567;
  for (let i = 255; i > 0; i--) {
    s = (s * 1103515245 + 12345) & 0x7fffffff;
    const j = s % (i + 1);
    [p[i], p[j]] = [p[j], p[i]];
  }
  return Uint8Array.from([...p, ...p]);
})();
const fade = (t) => t * t * t * (t * (t * 6 - 15) + 10);
const lerp = (a, b, t) => a + t * (b - a);
function grad(h, x, y, z) {
  const u = h < 8 ? x : y, v = h < 4 ? y : h === 12 || h === 14 ? x : z;
  return ((h & 1) ? -u : u) + ((h & 2) ? -v : v);
}
export function noise(x, y, z) {
  const X = Math.floor(x) & 255, Y = Math.floor(y) & 255, Z = Math.floor(z) & 255;
  x -= Math.floor(x); y -= Math.floor(y); z -= Math.floor(z);
  const u = fade(x), v = fade(y), w = fade(z);
  const A = PERM[X] + Y, AA = PERM[A] + Z, AB = PERM[A + 1] + Z, B = PERM[X + 1] + Y, BA = PERM[B] + Z, BB = PERM[B + 1] + Z;
  return lerp(
    lerp(lerp(grad(PERM[AA] & 15, x, y, z), grad(PERM[BA] & 15, x - 1, y, z), u),
      lerp(grad(PERM[AB] & 15, x, y - 1, z), grad(PERM[BB] & 15, x - 1, y - 1, z), u), v),
    lerp(lerp(grad(PERM[AA + 1] & 15, x, y, z - 1), grad(PERM[BA + 1] & 15, x - 1, y, z - 1), u),
      lerp(grad(PERM[AB + 1] & 15, x, y - 1, z - 1), grad(PERM[BB + 1] & 15, x - 1, y - 1, z - 1), u), v), w);
}
const fbm = (p, f, oct = 4) => {
  let a = 0, amp = 0.5;
  for (let o = 0; o < oct; o++, f *= 2.03, amp *= 0.5) a += amp * noise(p[0] * f + 17 * o, p[1] * f - 31 * o, p[2] * f + 7 * o);
  return a;
};
const ridge = (p, f) => 1 - Math.abs(noise(p[0] * f, p[1] * f, p[2] * f));
const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
const mix3 = (a, b, t) => [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)];

const v = {
  sub: (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
  add: (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
  scale: (a, s) => [a[0] * s, a[1] * s, a[2] * s],
  dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
  len: (a) => Math.hypot(a[0], a[1], a[2]),
};
v.cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
v.norm = (a) => v.scale(a, 1 / (v.len(a) || 1));
v.perp = (a, axis) => v.norm(v.sub(a, v.scale(axis, v.dot(a, axis))));
const gauss = (d, sigma) => Math.exp(-((d / sigma) ** 2));

// How far the skin of a wasted but sinewy body stands out from MakeHuman's average mesh at p,
// in meters along the normal: deltoid, biceps, triceps and forearm bellies over a thin wrist, a
// knobbed elbow with a crease in front, knuckles, a brow ridge and cheekbones. The build moves the
// mesh by it and the bake puts the same shape, sharpened, into the normal map.
export function makeRelief(J) {
  const arms = [['r', -1], ['l', 1]].map(([s, sign]) => {
    const sh = J[`${s}-shoulder`], el = J[`${s}-elbow`], wr = J[`${s}-hand`];
    const ua = v.norm(v.sub(el, sh)), fa = v.norm(v.sub(wr, el));
    const palm = v.norm(v.cross(v.sub(J[`${s}-finger-2-1`], J[`${s}-finger-5-1`]), v.sub(J[`${s}-finger-3-1`], wr)));
    return {
      sign, sh, el, wr,
      front: v.perp([1, 0, 0], ua), out: v.perp([0, sign, 0], ua),
      thumb: v.perp(v.sub(J[`${s}-finger-2-1`], J[`${s}-finger-5-1`]), fa),
      back: v.perp(v.sub(el, v.scale(v.add(sh, wr), 0.5)), ua),
      knuckles: [2, 3, 4, 5].map((f) => J[`${s}-finger-${f}-1`]),
      backOfHand: v.dot(palm, [0, -sign, 0]) > 0 ? v.scale(palm, -1) : palm,
    };
  });
  // Position along a bone (0 at a, 1 at b), distance from its axis and the unit direction out.
  const radial = (p, a, b) => {
    const ab = v.sub(b, a), t = v.dot(v.sub(p, a), ab) / v.dot(ab, ab);
    const d = v.sub(p, v.add(a, v.scale(ab, t)));
    return { t, d: v.len(d), r: v.norm(d) };
  };
  const step = (a, b, x) => smooth(a, b, x);
  return function relief(p) {
    return 1.35 * shape(p);
  };
  function shape(p) {
    let o = 0;
    for (const A of arms) {
      if (Math.sign(p[1]) !== A.sign) continue;
      const u = radial(p, A.sh, A.el);
      const wu = step(-0.15, 0, u.t) * (1 - step(0.95, 1.08, u.t)) * step(0.075, 0.05, u.d);
      if (wu > 0) {
        const delt = 0.008 * gauss(u.t - 0.1, 0.17) * Math.max(0, 0.35 + 0.65 * v.dot(u.r, A.out));
        const bic = 0.0075 * gauss(u.t - 0.55, 0.22) * Math.max(0, v.dot(u.r, A.front)) ** 1.5;
        const tri = 0.006 * gauss(u.t - 0.38, 0.24) * Math.max(0, -v.dot(u.r, A.front)) ** 1.5;
        // The groove between deltoid and biceps, and the flat sides above the elbow.
        const groove = -0.0018 * gauss(u.t - 0.3, 0.06) * Math.max(0, v.dot(u.r, A.out));
        const flat = -0.002 * step(0.78, 1, u.t) * Math.abs(v.dot(u.r, A.out));
        o += wu * (delt + bic + tri + groove + flat);
      }
      const f = radial(p, A.el, A.wr);
      const wf = step(-0.08, 0.06, f.t) * (1 - step(1.0, 1.1, f.t)) * step(0.06, 0.04, f.d);
      if (wf > 0) {
        const belly = 0.0085 * gauss(f.t - 0.22, 0.22) * (0.6 + 0.4 * v.dot(f.r, A.thumb));
        const wrist = -0.003 * step(0.55, 0.95, f.t);
        // Tendons on the inside of the wrist.
        const tendon = 0.0008 * step(0.6, 0.85, f.t) * Math.max(0, Math.cos(9 * Math.atan2(v.dot(f.r, A.thumb), v.dot(f.r, A.front))));
        o += wf * (belly + wrist + tendon);
      }
      o += 0.0055 * gauss(v.len(v.sub(p, v.add(A.el, v.scale(A.back, 0.024)))), 0.013);
      o -= 0.0025 * gauss(v.len(v.sub(p, v.add(A.el, v.scale(A.back, -0.028)))), 0.011);
      for (const k of A.knuckles) o += 0.0024 * gauss(v.len(v.sub(p, v.add(k, v.scale(A.backOfHand, 0.004)))), 0.0065);
    }
    if (p[2] > J.neck[2] + 0.06) {
      for (const e of [J['r-eye'], J['l-eye']]) {
        const ys = Math.sign(e[1]);
        o += 0.0035 * gauss(Math.hypot((p[0] - e[0] - 0.035) * 1.2, (p[1] - e[1] - ys * 0.004) * 0.55, p[2] - e[2] - 0.021), 0.012);
        o += 0.0028 * gauss(Math.hypot(p[0] - e[0] - 0.02, p[1] - e[1] - ys * 0.026, p[2] - e[2] + 0.03), 0.014);
      }
    }
    return o;
  };
}

// How densely hair covers the scalp at p, 0 to 1: a short crop whose hairline sits high on the
// forehead, recedes at the temples, runs above the ears and drops to the nape, thinned in patches.
export function makeHair(J) {
  const eyeZ = J['r-eye'][2], cx = J.neck[0] + 0.01, top = J['head-2'][2];
  // Hairline height above the eyes by angle from the front: [angle, height].
  const LINE = [[0, 0.068], [0.55, 0.08], [0.9, 0.06], [1.45, 0.015], [1.9, -0.01], [2.4, -0.05], [Math.PI, -0.065]];
  return function hair(p) {
    if (p[2] < J.neck[2] + 0.04) return 0;
    const phi = Math.abs(Math.atan2(p[1], p[0] - cx));
    let k = 0;
    while (k < LINE.length - 2 && phi > LINE[k + 1][0]) k++;
    const [a0, h0] = LINE[k], [a1, h1] = LINE[k + 1];
    const u = smooth(0, 1, (phi - a0) / (a1 - a0));
    // A real hairline is no line: the crop thins over a couple of centimeters into fine, sparse
    // hairs, and wanders in and out along its length.
    const line = eyeZ + h0 + (h1 - h0) * u + 0.006 * fbm(p, 40, 2) + 0.003 * noise(p[0] * 150, p[1] * 150, p[2] * 150);
    const cover = smooth(-0.012, 0.016, p[2] - line);
    const patch = smooth(0.22, 0.42, fbm(p, 13, 2)) * smooth(top - 0.09, top - 0.03, p[2]);
    return cover * (1 - 0.75 * patch);
  };
}

// Rasterizes every triangle into UV space: per texel the mesh position, normal, dominant segment
// and source group.
function rasterize(geo, normals, skin) {
  const P = new Float32Array(3 * N * N), Nm = new Float32Array(3 * N * N);
  const seg = new Int16Array(N * N).fill(-1), grp = new Uint8Array(N * N);
  const groupCode = { body: 1, 'helper-r-eye': 2, 'helper-l-eye': 3 };
  const T = geo.tris;
  for (let t = 0; t < T.length; t += 3) {
    const ids = [T[t], T[t + 1], T[t + 2]];
    const uv = ids.map((i) => [geo.uv[2 * i] * N - 0.5, (1 - geo.uv[2 * i + 1]) * N - 0.5]);
    const d = (uv[1][0] - uv[0][0]) * (uv[2][1] - uv[0][1]) - (uv[2][0] - uv[0][0]) * (uv[1][1] - uv[0][1]);
    if (Math.abs(d) < 1e-12) continue;
    const x0 = Math.max(0, Math.floor(Math.min(...uv.map((q) => q[0])))), x1 = Math.min(N - 1, Math.ceil(Math.max(...uv.map((q) => q[0]))));
    const y0 = Math.max(0, Math.floor(Math.min(...uv.map((q) => q[1])))), y1 = Math.min(N - 1, Math.ceil(Math.max(...uv.map((q) => q[1]))));
    const g = groupCode[geo.group[ids[0]]];
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
      const b1 = ((x - uv[0][0]) * (uv[2][1] - uv[0][1]) - (uv[2][0] - uv[0][0]) * (y - uv[0][1])) / d;
      const b2 = ((uv[1][0] - uv[0][0]) * (y - uv[0][1]) - (x - uv[0][0]) * (uv[1][1] - uv[0][1])) / d;
      const b0 = 1 - b1 - b2;
      if (b0 < -0.02 || b1 < -0.02 || b2 < -0.02) continue;
      const k = y * N + x, bs = [b0, b1, b2];
      for (let c = 0; c < 3; c++) {
        P[3 * k + c] = bs.reduce((a, b, j) => a + b * geo.pos[3 * ids[j] + c], 0);
        Nm[3 * k + c] = bs.reduce((a, b, j) => a + b * normals[3 * ids[j] + c], 0);
      }
      const near = ids[bs.indexOf(Math.max(...bs))];
      seg[k] = skin.index[4 * near];
      grp[k] = g;
    }
  }
  return { P, Nm, seg, grp };
}

// Pads every UV island outward until the whole atlas is filled, so filtering and mipmaps never
// pull in the background, and nor does a coarse level's triangle that spans two islands.
function dilate(img, channels, mask) {
  const m = Uint8Array.from(mask);
  for (let more = true; more;) {
    const add = [];
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
      const k = y * N + x;
      if (m[k]) continue;
      const acc = new Array(channels).fill(0);
      let n = 0;
      for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        const xx = x + dx, yy = y + dy;
        if (xx < 0 || yy < 0 || xx >= N || yy >= N || !m[yy * N + xx]) continue;
        for (let c = 0; c < channels; c++) acc[c] += img[channels * (yy * N + xx) + c];
        n++;
      }
      if (n) add.push([k, acc.map((a) => a / n)]);
    }
    for (const [k, v] of add) { m[k] = 1; for (let c = 0; c < channels; c++) img[channels * k + c] = v[c]; }
    more = add.length > 0;
  }
}

// The look of every point on the body, from its MakeHuman position and segment: albedo (sRGB
// 0-255), roughness, whether cloth covers it, and a height for the normal map. The build uses the
// same answer per vertex to give the clothes their thickness.
export function makeShader(J, S) {
  const relief = makeRelief(J), hair = makeHair(J);
  const along = (k, p) => {
    const s = S[k], a = s.from, b = s.to;
    const ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], l2 = ab[0] ** 2 + ab[1] ** 2 + ab[2] ** 2;
    return ((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1] + (p[2] - a[2]) * ab[2]) / l2;
  };
  const eyeZ = J['r-eye'][2], waistZ = J['spine-3'][2] + 0.015, mouthZ = eyeZ - 0.072;
  const shirtTop = J['r-shoulder'][2] + 0.04;

  function eye(p, c) {
    const d = [p[0] - c[0], p[1] - c[1], p[2] - c[2]], l = Math.hypot(...d);
    const ang = Math.acos(Math.max(-1, Math.min(1, d[0] / l)));
    const vein = smooth(0.55, 0.8, ridge(p, 900)) * smooth(0.3, 0.9, ang);
    let col = mix3([190, 176, 140], [150, 60, 50], 0.6 * vein);
    col = mix3(col, [150, 154, 140], smooth(0.4, 0.33, ang));
    col = mix3(col, [40, 38, 36], smooth(0.12, 0.09, ang));
    return { col, rough: 0.1, cloth: 0, hgt: 0 };
  }

  function trousers(p, name) {
    const h = p[2], side = Math.sign(p[1]) || 1;
    const hem = 0.25 + 0.05 * fbm([p[0], side, p[2]], 18, 2) + (side > 0 ? 0.07 : 0);
    const knee = Math.hypot((p[2] - J['l-knee'][2] + 0.01) / 0.055, (p[1] - J['l-knee'][1]) / 0.05) + 0.45 * fbm(p, 30, 2);
    const hole = (side > 0 && p[0] > J['l-knee'][0] && knee < 1)
      || (name.startsWith('thigh') && side < 0 && fbm([p[0] * 2, p[1], p[2] * 0.5], 7, 3) > 0.28);
    if (h < hem || hole) return null;
    let col = mix3([66, 72, 80], [96, 98, 98], smooth(-0.3, 0.3, fbm(p, 6, 3)));
    col = mix3(col, [74, 62, 48], 0.65 * smooth(0.0, 0.5, fbm(p, 3, 3) + smooth(0.5, 0.25, h) * 0.5));
    col = mix3(col, [44, 42, 40], 0.5 * smooth(0.015, 0, h - hem));
    return { col, rough: 0.95, cloth: 1, hgt: 0.45 * fbm([p[0], p[1], p[2] * 3], 22, 3) + 0.08 * noise(p[0] * 900, p[1] * 900, p[2] * 300) };
  }

  // How far along the upper arm the torn sleeve ends.
  const sleeveEnd = (p) => (Math.sign(p[1]) < 0 ? 0.16 : 0.42) + 0.07 * fbm(p, 25, 2);

  function shirt(p, name, t) {
    const h = p[2];
    let hem = 1, folds = 0;
    if (name.startsWith('upper_arm')) {
      const left = sleeveEnd(p) - t;
      if (left < 0) return null;
      // A rolled, grimy hem, and creases ringing the sleeve that bunch toward the armpit.
      hem = smooth(0, 0.05, left);
      folds = Math.max(0, Math.sin(2 * Math.PI * (t * 9 + 1.5 * fbm(p, 12, 2)))) ** 3 * (0.4 + 0.6 * smooth(0.2, -0.05, t));
    } else if (!(name === 'torso' || name === 'waist_lower' || name === 'pelvis')) {
      return null;
    }
    if (h > shirtTop + 0.02 || h < waistZ - 0.05 - 0.025 * fbm(p, 9, 2)) return null;
    const neck = Math.hypot(p[1] / 0.068, (h - shirtTop - 0.01) / 0.05) - 0.1 * fbm(p, 20, 2);
    if (neck < 1 && p[0] > J.neck[0] - 0.02) return null;
    const rip = Math.hypot((p[2] - (waistZ + 0.08)) / 0.065, (p[1] + 0.09) / 0.045) + 0.55 * fbm(p, 16, 3);
    if (rip < 1 && p[0] > J['spine-2'][0] - 0.03) return null;
    const rip2 = Math.hypot((p[2] - (waistZ + 0.22)) / 0.075, (p[1] - 0.07) / 0.03) + 0.9 * fbm(p, 23, 3) + 0.3 * fbm(p, 61, 2);
    if (rip2 < 1 && p[0] < J['spine-2'][0]) return null;
    let col = mix3([200, 196, 184], [164, 154, 132], smooth(-0.2, 0.4, fbm(p, 5, 4)));
    col = mix3(col, [128, 116, 96], 0.4 * smooth(0.1, 0.5, fbm([p[0] + 9, p[1], p[2]], 4, 3)));
    const pit = Math.min(...[J['r-shoulder'], J['l-shoulder']].map((s) => Math.hypot(p[1] - 0.75 * s[1], p[2] - s[2] + 0.1)));
    col = mix3(col, [170, 150, 96], 0.5 * smooth(0.12, 0.04, pit));
    const fray = Math.min(rip - 1, rip2 - 1);
    col = mix3(col, [96, 88, 76], 0.6 * smooth(0.12, 0, fray));
    col = mix3(col, [112, 102, 86], 0.55 * (1 - hem));
    col = col.map((c) => c * (1 - 0.18 * folds));
    return {
      col, rough: 0.9, cloth: 1,
      hgt: 0.25 * fbm([p[0] * 1.5, p[1] * 2, p[2]], 14, 3) + 0.06 * noise(p[0] * 1000, p[1] * 1000, p[2] * 1000) + 0.5 * (1 - hem) * hem * 4 - 0.6 * folds,
    };
  }

  return function shade(p, sk, group) {
    if (group === 'helper-r-eye') return eye(p, J['r-eye']);
    if (group === 'helper-l-eye') return eye(p, J['l-eye']);
    const name = S[sk]?.name ?? '';
    const h = p[2];
    const t = name.includes('arm') ? along(sk, p) : 0;
    const legs = name === 'pelvis' || name.startsWith('thigh') || name.startsWith('shin') || (name === 'waist_lower' && h < waistZ);
    const cloth = shirt(p, name, t) ?? (legs ? trousers(p, name) : null);
    if (cloth) return cloth;

    const mottle = fbm(p, 9, 4), blotch = fbm(p, 3.2, 3);
    let col = mix3([164, 156, 132], [134, 140, 114], smooth(-0.15, 0.35, blotch));
    col = mix3(col, [182, 172, 148], 0.35 * smooth(0.1, 0.4, mottle));
    const veins = smooth(0.9, 0.975, ridge(p, 26) * (0.6 + 0.4 * ridge(p, 61)));
    col = mix3(col, [92, 100, 118], 0.6 * veins * smooth(0.0, 0.3, fbm(p, 5, 2) + 0.15));
    col = mix3(col, [112, 84, 96], 0.6 * smooth(0.25, 0.5, fbm([p[0] + 3, p[1], p[2]], 4, 3)));
    const rel = relief(p);
    let rough = 0.5 + 0.1 * mottle, hgt = 0.15 * veins + 110 * rel;
    // Skin in the shadow of the sleeve's lip, and grime rubbed onto it.
    if (name.startsWith('upper_arm')) col = mix3(col, [84, 80, 66], 0.5 * smooth(0.06, 0, t - sleeveEnd(p)));
    // Bony points and bellies catch light and dirt sits in the creases.
    col = col.map((c) => c * (1 + Math.max(-0.35, Math.min(0.15, 22 * rel))));

    if (name === 'head') {
      const face = p[0] > J.neck[0] + 0.03 && h < eyeZ + 0.06;
      for (const e of [J['r-eye'], J['l-eye']]) {
        const d = Math.hypot(0.8 * (p[0] - e[0]), p[1] - e[1], 1.15 * (p[2] - e[2]));
        col = mix3(col, [84, 62, 66], 0.8 * smooth(0.036, 0.012, d));
      }
      if (face) {
        const lip = Math.hypot(p[1] / 0.025, (h - mouthZ) / 0.008);
        col = mix3(col, [112, 86, 90], smooth(1.3, 0.7, lip));
        if (h < mouthZ + 0.022 && h > mouthZ - 0.07) col = mix3(col, [104, 96, 86], 0.35 * smooth(0, 0.3, fbm(p, 60, 2) + 0.2));
      }
      // Under the hair the scalp is dark with stubble, so gaps between the strands read as hair.
      const cover = hair(p);
      col = mix3(col, mix3([62, 56, 50], [44, 40, 36], 0.5 + 0.5 * noise(p[0] * 700, p[1] * 700, p[2] * 700)), 0.85 * cover * cover);
      rough = lerp(rough, 0.85, cover);
      hgt += 0.15 * cover * noise(p[0] * 600, p[1] * 600, p[2] * 200);
      for (const e of [J['r-eye'], J['l-eye']]) {
        const ys = Math.sign(e[1]), dy = (p[1] - e[1] - ys * 0.006) / 0.021;
        const d = Math.hypot(dy, (h - e[2] - 0.023 + 0.006 * dy * dy) / 0.005);
        const brow = smooth(1.15, 0.75, d) * (p[0] > e[0] ? 1 : 0) * (0.55 + 0.45 * noise(p[0] * 300, p[1] * 1400, p[2] * 300));
        col = mix3(col, [52, 45, 40], 0.85 * brow);
        hgt += 0.1 * brow;
      }
    }
    if (name.startsWith('hand') || name.startsWith('foot')) {
      col = mix3(col, [82, 68, 54], 0.6 * smooth(-0.1, 0.4, fbm(p, 12, 3)));
      rough = 0.7;
    }
    if (name === 'torso' || name === 'waist_lower') {
      const lat = Math.abs(p[1]);
      const front = p[0] - J['spine-2'][0];
      const phase = (h + 2.2 * lat * lat - 0.12 * Math.max(0, front)) / 0.026;
      const band = smooth(1.07, 1.12, h) * smooth(1.3, 1.2, h) * smooth(0.04, 0.09, lat);
      const rib = Math.pow(0.5 + 0.5 * Math.cos(2 * Math.PI * phase), 2);
      hgt += 0.35 * rib * band;
      col = mix3(col, [120, 106, 94], 0.3 * (1 - rib) * band);
      const clav = Math.abs(h - (J['r-shoulder'][2] + 0.008 - 0.06 * (0.17 - Math.min(0.17, lat))));
      if (front > 0) hgt += 0.5 * smooth(0.012, 0, clav) * smooth(0.02, 0.05, lat);
    }
    // A scrape where the trouser knee is torn.
    const kneeD = Math.hypot(p[0] - J['l-knee'][0] - 0.05, p[1] - J['l-knee'][1], p[2] - J['l-knee'][2] + 0.01);
    col = mix3(col, [120, 60, 50], 0.7 * smooth(0.035, 0.01, kneeD) * smooth(0, 0.3, fbm(p, 40, 2) + 0.1));
    return { col, rough, cloth: 0, hgt };
  };
}

export function bakeTextures({ geo, normals, J, skin, S, out }) {
  const t0 = Date.now();
  const R = rasterize(geo, normals, skin);
  const shade = makeShader(J, S);
  const groups = [null, 'body', 'helper-r-eye', 'helper-l-eye'];
  const albedo = new Float32Array(3 * N * N), mat = new Float32Array(3 * N * N), height = new Float32Array(N * N);
  const mask = new Uint8Array(N * N);
  for (let k = 0; k < N * N; k++) {
    if (!R.grp[k]) continue;
    mask[k] = 1;
    const s = shade([R.P[3 * k], R.P[3 * k + 1], R.P[3 * k + 2]], R.seg[k], groups[R.grp[k]]);
    albedo.set(s.col, 3 * k);
    mat.set([s.cloth, s.rough, 0], 3 * k);
    height[k] = s.hgt;
  }

  // Tangent-space normals from the height field's UV gradient, tangent along +u and bitangent +v.
  const normal = new Float32Array(3 * N * N);
  const STRENGTH = 2.2;
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const k = y * N + x;
    if (!mask[k]) continue;
    const hx = (xx) => (xx >= 0 && xx < N && mask[y * N + xx] ? height[y * N + xx] : height[k]);
    const hy = (yy) => (yy >= 0 && yy < N && mask[yy * N + x] ? height[yy * N + x] : height[k]);
    const du = (hx(x + 1) - hx(x - 1)) * STRENGTH, dv = -(hy(y + 1) - hy(y - 1)) * STRENGTH;
    const l = Math.hypot(du, dv, 1);
    normal.set([-du / l, -dv / l, 1 / l], 3 * k);
  }
  dilate(albedo, 3, mask);
  dilate(mat, 3, mask);
  dilate(normal, 3, mask);
  for (let k = 0; k < N * N; k++) if (!normal[3 * k] && !normal[3 * k + 1] && !normal[3 * k + 2]) normal[3 * k + 2] = 1;

  const to8 = (src, f) => Uint8Array.from({ length: src.length }, (_, i) => Math.max(0, Math.min(255, Math.round(f(src[i], i)))));
  const write = (name, px) => fs.writeFileSync(path.join(out, name), encodePng(N, N, px, 3));
  write('skin.png', to8(albedo, (v) => v));
  write('skin-mat.png', to8(mat, (v, i) => (i % 3 === 2 ? 0 : 255 * v)));
  write('skin-normal.png', to8(normal, (v) => 127.5 + 127.5 * v));
  console.log(`baked ${N}x${N} skin, material and normal maps in ${((Date.now() - t0) / 1000).toFixed(1)} s`);
}

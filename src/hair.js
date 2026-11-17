// A short, matted crop as fur shells: copies of the scalp pushed out along the normal and leaned
// away from the crown, each cut to the cross-sections of thin strands that taper toward the tips.
// The shells reuse the body's skinning and UVs, so they ride the head; blood painted on the
// scalp shows between the strands.
import * as THREE from 'three';
import { MeshStandardNodeMaterial } from 'three/webgpu';
import { attribute, texture, vec3, float, mix, smoothstep } from 'three/tsl';

const SHELLS = 6;
const LENGTH = 0.008;
const LEAN = 0.009;
// Strands per meter across the scalp.
const DENSITY = 900;
const CELLS = 64;

// A tiling strand map: R, the distance to the nearest strand in a jittered grid of CELLS^2
// strands, in cell widths; G and B, smooth tiling noise at two coarser scales for clumping
// and tone. Sampled by texture instead of evaluated per fragment, which costs software
// renderers dearly with six shells on twenty heads.
function strandTexture() {
  const N = 256, px = new Uint8Array(4 * N * N);
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const pts = Array.from({ length: CELLS * CELLS }, (_, k) => [(k % CELLS) + rnd(), Math.floor(k / CELLS) + rnd()]);
  const lattice = (n) => Array.from({ length: n * n }, rnd);
  const smoothNoise = (grid, n, x, y) => {
    const fx = x * n, fy = y * n, x0 = Math.floor(fx), y0 = Math.floor(fy), tx = fx - x0, ty = fy - y0;
    const at = (i, j) => grid[((j % n + n) % n) * n + ((i % n + n) % n)];
    const sx = tx * tx * (3 - 2 * tx), sy = ty * ty * (3 - 2 * ty);
    return (at(x0, y0) * (1 - sx) + at(x0 + 1, y0) * sx) * (1 - sy) + (at(x0, y0 + 1) * (1 - sx) + at(x0 + 1, y0 + 1) * sx) * sy;
  };
  const clump = lattice(8), tone = lattice(3);
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const cx = (x + 0.5) / N * CELLS, cy = (y + 0.5) / N * CELLS;
    let best = 9;
    for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) {
      const gx = ((Math.floor(cx) + i) % CELLS + CELLS) % CELLS, gy = ((Math.floor(cy) + j) % CELLS + CELLS) % CELLS;
      const [p, q] = pts[gy * CELLS + gx];
      best = Math.min(best, Math.hypot(cx - (p + Math.floor(cx) + i - gx), cy - (q + Math.floor(cy) + j - gy)));
    }
    const o = 4 * (y * N + x);
    px[o] = Math.min(255, Math.round(255 * best));
    px[o + 1] = Math.round(255 * smoothNoise(clump, 8, x / N, y / N));
    px[o + 2] = Math.round(255 * smoothNoise(tone, 3, x / N, y / N));
    px[o + 3] = 255;
  }
  const t = new THREE.DataTexture(px, N, N);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.magFilter = THREE.LinearFilter;
  // No mipmaps: averaged distances would fill the gaps between strands into a smooth cap.
  t.minFilter = THREE.LinearFilter;
  t.generateMipmaps = false;
  t.needsUpdate = true;
  return t;
}
let strands = null;

export function hairGeometry(asset, fitted) {
  const { hair, index, skinIndex, skinWeight, uv: uvs } = asset;
  const P = fitted.position, N = fitted.normal;
  const tris = [];
  for (let t = 0; t < index.length; t += 3) {
    if (hair[index[t]] > 12 && hair[index[t + 1]] > 12 && hair[index[t + 2]] > 12) tris.push(index[t], index[t + 1], index[t + 2]);
  }
  const verts = [...new Set(tris)], local = new Map(verts.map((v, k) => [v, k]));
  let crown = verts[0];
  for (const v of verts) if (P[3 * v + 2] > P[3 * crown + 2]) crown = v;
  const c = new THREE.Vector3().fromArray(P, 3 * crown).add(new THREE.Vector3(-0.03, 0, 0));
  const nv = verts.length;
  // UV units per meter over the scalp, so the strand map tiles at DENSITY whatever the layout.
  let area3 = 0, areaUv = 0;
  const a = new THREE.Vector3(), b = new THREE.Vector3(), d = new THREE.Vector3();
  for (let t = 0; t < tris.length; t += 3) {
    const [i, j, k] = [tris[t], tris[t + 1], tris[t + 2]];
    a.fromArray(P, 3 * j).sub(d.fromArray(P, 3 * i));
    b.fromArray(P, 3 * k).sub(d);
    area3 += a.cross(b).length() / 2;
    areaUv += Math.abs((uvs[2 * j] - uvs[2 * i]) * (uvs[2 * k + 1] - uvs[2 * i + 1]) - (uvs[2 * k] - uvs[2 * i]) * (uvs[2 * j + 1] - uvs[2 * i + 1])) / 2;
  }
  const tile = (DENSITY / CELLS) * Math.sqrt(area3 / areaUv);
  const pos = new Float32Array(3 * nv * SHELLS), nrm = new Float32Array(3 * nv * SHELLS);
  const uv = new Float32Array(2 * nv * SHELLS), suv = new Float32Array(2 * nv * SHELLS), shell = new Float32Array(nv * SHELLS), cover = new Float32Array(nv * SHELLS);
  const si = new Uint16Array(4 * nv * SHELLS), sw = new Float32Array(4 * nv * SHELLS);
  const p = new THREE.Vector3(), n = new THREE.Vector3(), comb = new THREE.Vector3();
  for (let s = 0; s < SHELLS; s++) {
    const f = (s + 1) / SHELLS;
    verts.forEach((v, k) => {
      const o = s * nv + k;
      p.fromArray(P, 3 * v);
      n.fromArray(N, 3 * v);
      // Hair lies away from the crown along the scalp.
      comb.subVectors(p, c).addScaledVector(n, -p.clone().sub(c).dot(n));
      if (comb.lengthSq() > 1e-8) comb.normalize();
      p.addScaledVector(n, LENGTH * f).addScaledVector(comb, LEAN * f * f).toArray(pos, 3 * o);
      n.toArray(nrm, 3 * o);
      uv[2 * o] = uvs[2 * v];
      uv[2 * o + 1] = uvs[2 * v + 1];
      suv[2 * o] = uvs[2 * v] * tile;
      suv[2 * o + 1] = uvs[2 * v + 1] * tile;
      shell[o] = f;
      cover[o] = hair[v] / 255;
      for (let j = 0; j < 4; j++) {
        si[4 * o + j] = skinIndex[4 * v + j];
        sw[4 * o + j] = skinWeight[4 * v + j] / 255;
      }
    });
  }
  const idx = new Uint32Array(tris.length * SHELLS);
  for (let s = 0; s < SHELLS; s++) for (let t = 0; t < tris.length; t++) idx[s * tris.length + t] = s * nv + local.get(tris[t]);
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('normal', new THREE.BufferAttribute(nrm, 3));
  g.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  g.setAttribute('strandUv', new THREE.BufferAttribute(suv, 2));
  g.setAttribute('shell', new THREE.BufferAttribute(shell, 1));
  g.setAttribute('cover', new THREE.BufferAttribute(cover, 1));
  g.setAttribute('skinIndex', new THREE.BufferAttribute(si, 4));
  g.setAttribute('skinWeight', new THREE.BufferAttribute(sw, 4));
  g.setIndex(new THREE.BufferAttribute(idx, 1));
  g.computeBoundingSphere();
  return g;
}

export function hairMaterial() {
  const m = new MeshStandardNodeMaterial();
  strands ??= strandTexture();
  const su = attribute('strandUv', 'vec2'), f = attribute('shell', 'float'), cover = attribute('cover', 'float');
  // Strands about a millimeter apart; each cross-section shrinks toward the tip, and sparse
  // cover leaves fewer, shorter strands.
  const map = texture(strands, su);
  const cell = map.r.mul(1.4), clump = map.g;
  const reach = cover.mul(clump.mul(0.6).add(0.55));
  const radius = mix(float(0.55), float(0.12), f).mul(smoothstep(f.sub(0.15), f.add(0.15), reach));
  m.opacityNode = smoothstep(radius, radius.mul(0.7), cell);
  m.alphaTest = 0.5;
  const tone = texture(strands, su.mul(0.37)).b;
  m.colorNode = mix(vec3(0.018, 0.014, 0.011), mix(vec3(0.045, 0.036, 0.028), vec3(0.075, 0.066, 0.058), tone), f);
  m.roughness = 0.75;
  return m;
}

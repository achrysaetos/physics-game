// A short, matted crop as fur shells: copies of the scalp pushed out along the normal and leaned
// away from the crown, each cut to the cross-sections of thin strands that taper toward the tips.
// The shells reuse the body's skinning and UVs, so they ride the head and read the zombie's blood
// layer: blood on the scalp mats the strands over it dark and wet.
import * as THREE from 'three';
import { MeshStandardNodeMaterial } from 'three/webgpu';
import { attribute, texture, uv, vec3, float, mix, smoothstep, normalView, positionView, abs, max, sRGBTransferEOTF } from 'three/tsl';

const SHELLS = 7;
const LENGTH = 0.009;
const LEAN = 0.009;
// Strands per meter across the scalp.
const DENSITY = 1100;
const CELLS = 64;

// A tiling strand map: R, the distance to the nearest strand in a jittered grid of CELLS^2
// strands, in cell widths; G and B, smooth tiling noise at two coarser scales for clumping
// and tone; A, a random shade for the nearest strand. Sampled by texture instead of evaluated
// per fragment, which costs software renderers dearly with seven shells on twenty heads.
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
  const clump = lattice(8), tone = lattice(3), shade = Array.from({ length: CELLS * CELLS }, () => Math.round(255 * rnd()));
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const cx = (x + 0.5) / N * CELLS, cy = (y + 0.5) / N * CELLS;
    let best = 9, id = 0;
    for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) {
      const gx = ((Math.floor(cx) + i) % CELLS + CELLS) % CELLS, gy = ((Math.floor(cy) + j) % CELLS + CELLS) % CELLS;
      const [p, q] = pts[gy * CELLS + gx];
      const d = Math.hypot(cx - (p + Math.floor(cx) + i - gx), cy - (q + Math.floor(cy) + j - gy));
      if (d < best) { best = d; id = gy * CELLS + gx; }
    }
    const o = 4 * (y * N + x);
    px[o] = Math.min(255, Math.round(255 * best));
    px[o + 1] = Math.round(255 * smoothNoise(clump, 8, x / N, y / N));
    px[o + 2] = Math.round(255 * smoothNoise(tone, 3, x / N, y / N));
    px[o + 3] = shade[id];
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

// The shells drawn further away (from hairFarLevel in src/zombies.js), spread over the full
// length: there the crop is a few dozen pixels tall and four layers look close to seven.
const FAR_SHELLS = [1, 3, 5, 6];

// The crop's shells near and far, sharing their vertices.
export function hairGeometry(asset, fitted) {
  const { hair, index, skinIndex, skinWeight, uv: uvs } = asset;
  const P = fitted.position, N = fitted.normal;
  const tris = [];
  for (let t = 0; t < index.length; t += 3) {
    if (hair[index[t]] > 12 || hair[index[t + 1]] > 12 || hair[index[t + 2]] > 12) tris.push(index[t], index[t + 1], index[t + 2]);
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
  const shells = (list) => Uint32Array.from(list.flatMap((s) => tris.map((v) => s * nv + local.get(v))));
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('normal', new THREE.BufferAttribute(nrm, 3));
  g.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  g.setAttribute('strandUv', new THREE.BufferAttribute(suv, 2));
  g.setAttribute('shell', new THREE.BufferAttribute(shell, 1));
  g.setAttribute('cover', new THREE.BufferAttribute(cover, 1));
  g.setAttribute('skinIndex', new THREE.BufferAttribute(si, 4));
  g.setAttribute('skinWeight', new THREE.BufferAttribute(sw, 4));
  g.setIndex(new THREE.BufferAttribute(shells([...Array(SHELLS).keys()]), 1));
  g.computeBoundingSphere();
  const far = new THREE.BufferGeometry();
  for (const [name, a] of Object.entries(g.attributes)) far.setAttribute(name, a);
  far.setIndex(new THREE.BufferAttribute(shells(FAR_SHELLS), 1));
  far.boundingSphere = g.boundingSphere;
  return [g, far];
}

// The hair of one zombie, reading that zombie's blood layer.
export function hairMaterial(bloodLayer) {
  const m = new MeshStandardNodeMaterial();
  strands ??= strandTexture();
  const su = attribute('strandUv', 'vec2'), f = attribute('shell', 'float'), cover = attribute('cover', 'float');
  // Strands about a millimeter apart; each cross-section shrinks toward the tip. Toward the
  // hairline cover falls and the strands grow sparser and shorter, so the crop thins into the
  // skin instead of ending in a cap's rim; seen edge-on, the outer shells thin too, so the
  // silhouette is a fringe of tips rather than stacked sheets.
  const map = texture(strands, su);
  const cell = map.r.mul(1.4), clump = map.g;
  const thick = smoothstep(float(0.15), float(0.75), cover);
  const reach = cover.mul(cover).mul(clump.mul(0.6).add(0.55)).add(map.a.mul(0.25).mul(thick));
  const facing = abs(normalView.dot(positionView.normalize().negate()));
  const edgeOn = mix(float(1), smoothstep(float(0.05), float(0.45), facing), f);
  // Toward the hairline fewer strands grow at all, so the crop thins out in density rather than
  // ending where the inner shells stop being opaque.
  const grows = map.a.lessThan(smoothstep(float(0.02), float(0.7), cover)).toFloat();
  const radius = mix(float(0.55), float(0.12), f).mul(smoothstep(f.sub(0.15), f.add(0.15), reach)).mul(mix(float(0.4), float(1), thick)).mul(edgeOn).mul(grows);
  // The edges stay apart where a strand has no radius: smoothstep with equal edges is undefined,
  // and GPUs draw it opaque, which ended the crop in a hard rim.
  m.opacityNode = smoothstep(radius.add(0.002), radius.mul(0.7), cell);
  m.alphaTest = 0.5;
  // Each strand its own shade of dark brown going gray, lighter toward the tip.
  const tone = texture(strands, su.mul(0.37)).b, shade = map.a;
  const hair = mix(vec3(0.016, 0.013, 0.011), mix(vec3(0.05, 0.04, 0.032), vec3(0.09, 0.082, 0.074), tone), f.mul(0.7).add(shade.mul(0.5)).min(1));
  // Blood on the scalp wets the strands over it: dark red and glossy, clotting toward black.
  const layer = texture(bloodLayer, uv());
  const soaked = smoothstep(float(0.05), float(0.6), layer.a);
  const blood = sRGBTransferEOTF(layer.rgb.div(max(layer.a, float(1e-4)))).mul(0.55);
  m.colorNode = mix(hair, blood, soaked.mul(0.85));
  m.roughnessNode = mix(mix(float(0.62), float(0.5), shade), float(0.25), soaked);
  return m;
}

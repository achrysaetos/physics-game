// A short, matted crop as fur shells: copies of the scalp pushed out along the normal and leaned
// away from the crown, each cut to the cross-sections of thin strands that taper toward the tips.
// The shells reuse the body's skinning and UVs, so they ride the head and soak up the blood
// painted into the zombie's blood layer.
import * as THREE from 'three';
import { MeshStandardNodeMaterial } from 'three/webgpu';
import { attribute, texture, uv, vec3, float, mix, smoothstep, mx_worley_noise_float, mx_noise_float, sRGBTransferEOTF, max } from 'three/tsl';

const SHELLS = 6;
const LENGTH = 0.008;
const LEAN = 0.009;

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
  const pos = new Float32Array(3 * nv * SHELLS), nrm = new Float32Array(3 * nv * SHELLS), root = new Float32Array(3 * nv * SHELLS);
  const uv = new Float32Array(2 * nv * SHELLS), shell = new Float32Array(nv * SHELLS), cover = new Float32Array(nv * SHELLS);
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
      p.toArray(root, 3 * o);
      p.addScaledVector(n, LENGTH * f).addScaledVector(comb, LEAN * f * f).toArray(pos, 3 * o);
      n.toArray(nrm, 3 * o);
      uv[2 * o] = uvs[2 * v];
      uv[2 * o + 1] = uvs[2 * v + 1];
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
  g.setAttribute('root', new THREE.BufferAttribute(root, 3));
  g.setAttribute('shell', new THREE.BufferAttribute(shell, 1));
  g.setAttribute('cover', new THREE.BufferAttribute(cover, 1));
  g.setAttribute('skinIndex', new THREE.BufferAttribute(si, 4));
  g.setAttribute('skinWeight', new THREE.BufferAttribute(sw, 4));
  g.setIndex(new THREE.BufferAttribute(idx, 1));
  g.computeBoundingSphere();
  return g;
}

// blood: the zombie's blood layer (premultiplied, sRGB-encoded), or null.
export function hairMaterial(blood) {
  const m = new MeshStandardNodeMaterial();
  const root = attribute('root', 'vec3'), f = attribute('shell', 'float'), cover = attribute('cover', 'float');
  // Strands about a millimeter apart; each cross-section shrinks toward the tip, and sparse
  // cover leaves fewer, shorter strands.
  const cell = mx_worley_noise_float(root.mul(1000));
  const clump = mx_noise_float(root.mul(260)).mul(0.5).add(0.5);
  const reach = cover.mul(clump.mul(0.6).add(0.55));
  const radius = mix(float(0.55), float(0.12), f).mul(smoothstep(f.sub(0.15), f.add(0.15), reach));
  m.opacityNode = smoothstep(radius, radius.mul(0.7), cell);
  m.alphaTest = 0.5;
  const tone = mx_noise_float(root.mul(90)).mul(0.5).add(0.5);
  let col = mix(vec3(0.018, 0.014, 0.011), mix(vec3(0.045, 0.036, 0.028), vec3(0.075, 0.066, 0.058), tone), f);
  if (blood) {
    const w = texture(blood, uv());
    col = mix(col, sRGBTransferEOTF(w.rgb.div(max(w.a, float(1e-4)))).mul(0.6), w.a.mul(0.9));
  }
  m.colorNode = col;
  m.roughness = 0.75;
  return m;
}

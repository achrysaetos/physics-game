// A distant-zombie index buffer over the same vertices as the full body: the skin is simplified on
// welded positions (so UV seams do not stop collapses), and every corner of a kept triangle is
// then mapped back to one of the original vertices at that position, picking the UV copies that
// keep the triangle inside one chart. Sharing vertices means the low mesh needs no attributes,
// skin weights or textures of its own.
import * as THREE from 'three';
import { SimplifyModifier } from 'three/examples/jsm/modifiers/SimplifyModifier.js';

const keyOf = (p, i) => `${Math.round(p[3 * i] * 1e5)},${Math.round(p[3 * i + 1] * 1e5)},${Math.round(p[3 * i + 2] * 1e5)}`;

// Triangles keepTri rejects (the eyes) are kept as they are, unless withRest is false.
export function lodIndex(pos, uv, tris, keepTri, keep, withRest = true) {
  const weld = new Map(), copies = [];
  const welded = [];
  const id = (v) => {
    const k = keyOf(pos, v);
    if (!weld.has(k)) {
      weld.set(k, copies.length);
      copies.push([]);
      welded.push(pos[3 * v], pos[3 * v + 1], pos[3 * v + 2]);
    }
    const w = weld.get(k);
    if (!copies[w].includes(v)) copies[w].push(v);
    return w;
  };
  const index = [], fixed = [];
  for (let t = 0; t < tris.length / 3; t++) {
    const corners = [tris[3 * t], tris[3 * t + 1], tris[3 * t + 2]];
    if (keepTri(t)) index.push(...corners.map(id));
    else fixed.push(...corners);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(welded, 3));
  g.setIndex(index);
  const low = new SimplifyModifier().modify(g, Math.round(copies.length * (1 - keep)));

  const lp = low.attributes.position.array, li = low.index.array;
  const back = Array.from({ length: lp.length / 3 }, (_, i) => copies[weld.get(keyOf(lp, i))]);
  const out = [];
  const spread = (a, b, c) => Math.hypot(uv[2 * a] - uv[2 * b], uv[2 * a + 1] - uv[2 * b + 1])
    + Math.hypot(uv[2 * b] - uv[2 * c], uv[2 * b + 1] - uv[2 * c + 1]) + Math.hypot(uv[2 * c] - uv[2 * a], uv[2 * c + 1] - uv[2 * a + 1]);
  for (let t = 0; t < li.length; t += 3) {
    let best = null, bestS = Infinity;
    for (const a of back[li[t]]) for (const b of back[li[t + 1]]) for (const c of back[li[t + 2]]) {
      const s = spread(a, b, c);
      if (s < bestS) { bestS = s; best = [a, b, c]; }
    }
    out.push(...best);
  }
  return Uint32Array.from(withRest ? [...out, ...fixed] : out);
}

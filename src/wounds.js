// Wounds on the skinned body. Everything is anchored in bind space (a triangle and barycentric
// coordinates of the shared body mesh), so a wound rides the mesh however the bones move:
// - each zombie gets one blood layer over the whole UV atlas, painted piece by piece where the
//   UV layout is cut, each piece with its own surface-to-pixel map, so stains and runs cross
//   seams and segments;
// - each wound gets a skinned decal patch (a copy of the mesh around it) textured with a wound
//   from the baked atlas: dark cavity, normal-mapped rim, torn exits;
// - blood runs walk downhill over the mesh in the current pose, and soak outward through cloth.
import * as THREE from 'three';
import { MeshStandardNodeMaterial } from 'three/webgpu';
import { texture, uv, mix, vec4, float, max, sRGBTransferEOTF } from 'three/tsl';
import { createBloodLayers, KIND } from './bloodlayer.js';
import { hairMaterial } from './hair.js';

const WOUNDS_PER_ZOMBIE = 16;
const DECAL_TRIS = 72;
const RUNS_PER_ZOMBIE = 16;
// Main-thread milliseconds per frame for stepping runs and soak.
const PAINT_BUDGET = 0.25;
const RUN_TICK = 0.06;

const rgba = (r, g, b, a) => [r / 255, g / 255, b / 255, a];
const FRESH = rgba(96, 6, 5, 0.9);
const _v = new THREE.Vector3(), _w = new THREE.Vector3(), _t = new THREE.Vector3(), _m = new THREE.Matrix4();

// Bind-space surface: triangle adjacency across UV seams (adj) and within the UV layout (vAdj),
// and per-segment candidate triangles for ray tests.
function surfaceModel(bodies, asset) {
  const pos = bodies.geometry.attributes.position.array;
  const nrm = bodies.geometry.attributes.normal.array;
  const idx = asset.index, nt = idx.length / 3, nv = pos.length / 3;
  const key = new Map(), posId = new Int32Array(nv);
  for (let i = 0; i < nv; i++) {
    const k = `${Math.round(pos[3 * i] * 1e5)},${Math.round(pos[3 * i + 1] * 1e5)},${Math.round(pos[3 * i + 2] * 1e5)}`;
    if (!key.has(k)) key.set(k, key.size);
    posId[i] = key.get(k);
  }
  const edges = new Map();
  const edgeKey = (a, b) => (a < b ? a * 1e6 + b : b * 1e6 + a);
  for (let t = 0; t < nt; t++) {
    for (let e = 0; e < 3; e++) {
      const k = edgeKey(posId[idx[3 * t + e]], posId[idx[3 * t + (e + 1) % 3]]);
      if (!edges.has(k)) edges.set(k, []);
      edges.get(k).push(t);
    }
  }
  const adj = Array.from({ length: nt }, () => []);
  for (const ts of edges.values()) for (const a of ts) for (const b of ts) if (a !== b) adj[a].push(b);

  // UV neighbors: triangles joined by edges that share vertex indices, not just positions.
  const vEdges = new Map();
  for (let t = 0; t < nt; t++) {
    for (let e = 0; e < 3; e++) {
      const a = idx[3 * t + e], b = idx[3 * t + (e + 1) % 3], k = a < b ? a * 1e6 + b : b * 1e6 + a;
      if (!vEdges.has(k)) vEdges.set(k, []);
      vEdges.get(k).push(t);
    }
  }
  const vAdj = Array.from({ length: nt }, () => []);
  for (const ts of vEdges.values()) for (const a of ts) for (const b of ts) if (a !== b) vAdj[a].push(b);

  const nseg = bodies.segments.length;
  const segTris = Array.from({ length: nseg }, () => []);
  for (let t = 0; t < nt; t++) {
    const seen = new Set();
    for (let c = 0; c < 3; c++) {
      const v = idx[3 * t + c];
      for (let k = 0; k < 4; k++) if (asset.skinWeight[4 * v + k] > 12) seen.add(asset.skinIndex[4 * v + k]);
    }
    for (const s of seen) segTris[s].push(t);
  }
  const triNormal = new Float32Array(3 * nt), triCenter = new Float32Array(3 * nt);
  const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3();
  for (let t = 0; t < nt; t++) {
    a.fromArray(pos, 3 * idx[3 * t]);
    b.fromArray(pos, 3 * idx[3 * t + 1]).sub(a);
    c.fromArray(pos, 3 * idx[3 * t + 2]).sub(a);
    b.cross(c).normalize().toArray(triNormal, 3 * t);
    for (let k = 0; k < 3; k++) triCenter[3 * t + k] = (pos[3 * idx[3 * t] + k] + pos[3 * idx[3 * t + 1] + k] + pos[3 * idx[3 * t + 2] + k]) / 3;
  }
  return { vAdj, pos, nrm, uv: asset.uv, idx, nt, nv, adj, segTris, triNormal, triCenter, cloth: asset.cloth, skinIndex: asset.skinIndex, skinWeight: asset.skinWeight };
}

export function woundMaterial(skin, layerTex) {
  const m = new MeshStandardNodeMaterial();
  const base = texture(skin.map), mat = texture(skin.roughnessMap), w = texture(layerTex, uv());
  const blood = sRGBTransferEOTF(w.rgb.div(max(w.a, float(1e-4))));
  m.colorNode = vec4(mix(base.rgb, blood, w.a), float(1));
  // Wet blood is glossy on skin; soaked cloth stays fairly matte.
  m.roughnessNode = mix(mat.g, mix(float(0.24), float(0.6), mat.r), w.a);
  m.normalMap = skin.normalMap;
  return m;
}

export function createWounds({ renderer, scene, bodies, asset, skin, atlas }) {
  const S = surfaceModel(bodies, asset);
  const nz = bodies.zombies.length;
  const blood = createBloodLayers({ renderer, S, nz, patch: (tri, center, radius) => patch(tri, center, radius, null) });
  const materials = bodies.zombies.map((zb, z) => {
    const m = woundMaterial(skin, blood.textures[z]);
    bodies.correct(m, z);
    for (const mesh of zb.meshes) mesh.material = m;
    zb.hair.material = hairMaterial(blood.textures[z]);
    return m;
  });

  // Segments that share skin with each other, for the ray test around a struck body.
  const neighbors = bodies.segments.map(() => new Set());
  for (let v = 0; v < S.nv; v++) {
    for (let a = 0; a < 4; a++) for (let b = 0; b < 4; b++) {
      if (S.skinWeight[4 * v + a] > 12 && S.skinWeight[4 * v + b] > 12) neighbors[S.skinIndex[4 * v + a]].add(S.skinIndex[4 * v + b]);
    }
  }

  // Decal patches: one skinned mesh per zombie over its own skeleton.
  const decalMaterial = () => new MeshStandardNodeMaterial({
    map: atlas.map, normalMap: atlas.normalMap, transparent: true, depthWrite: false, roughness: 0.3,
    polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -4,
  });
  const decals = bodies.zombies.map((zb, z) => {
    const cap = WOUNDS_PER_ZOMBIE * DECAL_TRIS * 3;
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(3 * cap), 3));
    g.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(3 * cap), 3));
    g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(2 * cap), 2));
    g.setAttribute('skinIndex', new THREE.BufferAttribute(new Uint16Array(4 * cap), 4));
    g.setAttribute('skinWeight', new THREE.BufferAttribute(new Float32Array(4 * cap), 4));
    // The decal moves with the shoulder skin under it, so it carries the same correctives, and
    // each zombie's decals get a material of their own for its pose.
    const mat = decalMaterial();
    if (bodies.setCorrectives) {
      bodies.setCorrectives(g, new Array(cap).fill(-1)).setUsage(THREE.DynamicDrawUsage);
      bodies.correct(mat, z);
    }
    for (const a of Object.values(g.attributes)) if (!a.isInterleavedBufferAttribute) a.setUsage(THREE.DynamicDrawUsage);
    g.setDrawRange(0, 0);
    const mesh = new THREE.SkinnedMesh(g, mat);
    mesh.bind(zb.mesh.skeleton, new THREE.Matrix4());
    mesh.frustumCulled = false;
    mesh.renderOrder = 1;
    scene.add(mesh);
    return { mesh, used: new Int32Array(WOUNDS_PER_ZOMBIE) };
  });

  const wounds = Array.from({ length: nz * WOUNDS_PER_ZOMBIE }, () => ({
    active: false, z: 0, tri: 0, b: [0, 0, 0], bind: new THREE.Vector3(), normal: new THREE.Vector3(),
    T1: new THREE.Vector3(), T2: new THREE.Vector3(), kind: 'entry', bleed: 0, cloth: false,
    soak: 0, soakNext: 0, runNext: 0, seg: 0, age: 0, handNext: 0, handRun: 0, touched: 0,
  }));
  // Points where blood that ran over the body hangs and drips: a fingertip, an elbow.
  const DRIPS_PER_ZOMBIE = 6;
  const dripSources = Array.from({ length: nz * DRIPS_PER_ZOMBIE }, () => ({ active: false, z: 0, tri: 0, b: [0, 0, 0], rate: 0, drip: 0 }));
  const nextDrip = new Int32Array(nz);
  function addDripSource(z, tri, p) {
    const d = dripSources[z * DRIPS_PER_ZOMBIE + (nextDrip[z]++ % DRIPS_PER_ZOMBIE)];
    const at = locateBary(tri, p);
    Object.assign(d, { active: true, z, tri, b: at, rate: 1.5 + Math.random(), drip: 0 });
  }
  const nextWound = new Int32Array(nz);
  const runs = Array.from({ length: nz * RUNS_PER_ZOMBIE }, () => ({
    active: false, z: 0, tri: 0, p: new THREE.Vector3(), left: 0, width: 0, speed: 0, clock: 0, segs: new Set(),
  }));
  const nextRun = new Int32Array(nz);
  const stats = { wounds: 0, decals: 0, runSteps: 0, paintWorkMs: 0, runSegments: 0, floorHands: 0, blood: blood.stats };

  // CPU skinning of the vertices a query touches, cached per zombie until the pose changes.
  const skinned = new Float32Array(3 * S.nv), stamp = new Int32Array(S.nv).fill(-1);
  let epoch = 0;
  const skinMats = Array.from({ length: bodies.segments.length }, () => new THREE.Matrix4());
  let matsFor = -1, matsVersion = -1;
  function beginQuery(z) {
    epoch++;
    const sk = bodies.zombies[z].mesh.skeleton;
    sk.bones.forEach((bone, k) => skinMats[k].multiplyMatrices(bone.matrixWorld, sk.boneInverses[k]));
    matsFor = z;
    matsVersion = bodies.poseVersion;
  }
  function vertexWorld(v, out) {
    if (stamp[v] !== epoch) {
      _w.set(0, 0, 0);
      bodies.bindPosition(matsFor, v, _v);
      for (let k = 0; k < 4; k++) {
        const wt = S.skinWeight[4 * v + k];
        if (wt) _w.addScaledVector(_t.copy(_v).applyMatrix4(skinMats[S.skinIndex[4 * v + k]]), wt / 255);
      }
      _w.toArray(skinned, 3 * v);
      stamp[v] = epoch;
    }
    return out.fromArray(skinned, 3 * v);
  }

  const _a = new THREE.Vector3(), _b = new THREE.Vector3(), _c = new THREE.Vector3();
  const _e1 = new THREE.Vector3(), _e2 = new THREE.Vector3(), _h = new THREE.Vector3(), _s = new THREE.Vector3(), _q = new THREE.Vector3();
  // Nearest two-sided ray hit among tris; returns { tri, b1, b2, t } or null.
  function rayTris(tris, o, d, far) {
    let best = null;
    for (const t of tris) {
      vertexWorld(S.idx[3 * t], _a);
      vertexWorld(S.idx[3 * t + 1], _b);
      vertexWorld(S.idx[3 * t + 2], _c);
      _e1.subVectors(_b, _a);
      _e2.subVectors(_c, _a);
      _h.crossVectors(d, _e2);
      const det = _e1.dot(_h);
      if (Math.abs(det) < 1e-12) continue;
      const inv = 1 / det;
      _s.subVectors(o, _a);
      const b1 = inv * _s.dot(_h);
      if (b1 < 0 || b1 > 1) continue;
      _q.crossVectors(_s, _e1);
      const b2 = inv * d.dot(_q);
      if (b2 < 0 || b1 + b2 > 1) continue;
      const t2 = inv * _e2.dot(_q);
      if (t2 > 1e-4 && t2 < far && (!best || t2 < best.t)) best = { tri: t, b1, b2, t: t2 };
    }
    return best;
  }

  // Triangles skinned to the struck segments or their neighbors, built once per set of segments.
  const candidateCache = new Map();
  function candidates(z, bodyId) {
    const segs = bodies.segmentsOfBody(z, bodyId);
    const key = segs.join();
    if (!candidateCache.has(key)) {
      const near = new Set(segs);
      for (const s of segs) for (const n of neighbors[s]) near.add(n);
      const tris = new Set();
      for (const s of near) for (const t of S.segTris[s]) tris.add(t);
      candidateCache.set(key, segs.length ? Uint32Array.from(tris) : Uint32Array.from({ length: S.nt }, (_, t) => t));
    }
    return { tris: candidateCache.get(key), segs };
  }

  // The candidates whose bind-space centers lie near the shot line carried into bind space by the
  // struck segment's bone: skinning bends the mesh only a little within one segment's reach, so
  // the exact skinned ray test only needs these few hundred triangles.
  const _bo = new THREE.Vector3(), _bd = new THREE.Vector3(), _inv = new THREE.Matrix4();
  function nearLine(tris, seg, origin, dir, reach) {
    _inv.copy(skinMats[seg]).invert();
    _bo.copy(origin).applyMatrix4(_inv);
    _bd.copy(dir).transformDirection(_inv);
    const out = [], r2 = reach * reach, C = S.triCenter;
    for (const t of tris) {
      const x = C[3 * t] - _bo.x, y = C[3 * t + 1] - _bo.y, z = C[3 * t + 2] - _bo.z;
      const along = x * _bd.x + y * _bd.y + z * _bd.z;
      if (x * x + y * y + z * z - along * along < r2) out.push(t);
    }
    return out;
  }

  function bindPoint(tri, b1, b2, out) {
    const i0 = S.idx[3 * tri], i1 = S.idx[3 * tri + 1], i2 = S.idx[3 * tri + 2];
    out.set(0, 0, 0);
    for (const [v, w] of [[i0, 1 - b1 - b2], [i1, b1], [i2, b2]]) out.addScaledVector(_v.fromArray(S.pos, 3 * v), w);
    return out;
  }

  // Barycentric coordinates of bind-space point p projected onto triangle tri.
  function locateBary(tri, p) {
    const A = _a.fromArray(S.pos, 3 * S.idx[3 * tri]), E1 = _e1.fromArray(S.pos, 3 * S.idx[3 * tri + 1]).sub(A), E2 = _e2.fromArray(S.pos, 3 * S.idx[3 * tri + 2]).sub(A);
    const D = _s.subVectors(p, A);
    const g11 = E1.dot(E1), g12 = E1.dot(E2), g22 = E2.dot(E2), r1 = D.dot(E1), r2 = D.dot(E2), det = g11 * g22 - g12 * g12;
    const b1 = (g22 * r1 - g12 * r2) / det, b2 = (g11 * r2 - g12 * r1) / det;
    return [1 - b1 - b2, b1, b2];
  }

  function worldPoint(z, tri, b1, b2, out) {
    if (matsFor !== z || matsVersion !== bodies.poseVersion) beginQuery(z);
    const i0 = S.idx[3 * tri], i1 = S.idx[3 * tri + 1], i2 = S.idx[3 * tri + 2];
    vertexWorld(i0, _a); vertexWorld(i1, _b); vertexWorld(i2, _c);
    return out.set(0, 0, 0).addScaledVector(_a, 1 - b1 - b2).addScaledVector(_b, b1).addScaledVector(_c, b2);
  }

  function worldNormal(z, tri, out) {
    worldPoint(z, tri, 0, 0, out);
    return out.copy(_e1.subVectors(_b, _a)).cross(_e2.subVectors(_c, _a)).normalize();
  }

  // World gravity as a bind-space direction at triangle tri, through the bone that moves it most.
  function downInBind(z, tri, out) {
    const v = S.idx[3 * tri];
    const sk = bodies.zombies[z].mesh.skeleton, b = S.skinIndex[4 * v];
    _m.multiplyMatrices(sk.bones[b].matrixWorld, sk.boneInverses[b]);
    return out.set(_m.elements[2], _m.elements[6], _m.elements[10]).negate();
  }

  // Triangles reachable over the surface from tri whose vertices come within radius of center.
  function patch(tri, center, radius, facing) {
    const seen = new Set([tri]), out = [tri];
    for (let k = 0; k < out.length; k++) {
      for (const u of S.adj[out[k]]) {
        if (seen.has(u)) continue;
        seen.add(u);
        let near = false;
        for (let c = 0; c < 3 && !near; c++) near = _v.fromArray(S.pos, 3 * S.idx[3 * u + c]).distanceTo(center) < radius;
        if (!near) continue;
        if (facing && _v.fromArray(S.triNormal, 3 * u).dot(facing) < 0.1) continue;
        out.push(u);
      }
    }
    return out;
  }

  // A tangent frame at bind-space normal n, for stains whose orientation does not matter.
  function frameAt(n, T1, T2) {
    T1.set(1, 0, 0).cross(n);
    if (T1.lengthSq() < 1e-6) T1.set(0, 1, 0).cross(n);
    T1.normalize();
    T2.crossVectors(n, T1);
  }

  function addDecal(w, tile, size, variant) {
    const d = decals[w.z];
    const slot = (w.slot = d.next = ((d.next ?? -1) + 1) % WOUNDS_PER_ZOMBIE);
    const g = d.mesh.geometry, A = g.attributes;
    const facing = w.normal;
    const tris = patch(w.tri, w.bind, size * 0.72, facing).slice(0, DECAL_TRIS);
    const base = slot * DECAL_TRIS * 3;
    const col = variant % 4, row = tile.row;
    for (let k = 0; k < DECAL_TRIS; k++) {
      for (let c = 0; c < 3; c++) {
        const o = base + 3 * k + c;
        if (k >= tris.length) {
          A.position.setXYZ(o, 0, 0, 0);
          A.skinWeight.setXYZW(o, 0, 0, 0, 0);
          continue;
        }
        const v = S.idx[3 * tris[k] + c];
        _v.fromArray(S.pos, 3 * v);
        _w.fromArray(S.nrm, 3 * v);
        _q.copy(_v).sub(w.bind);
        const x = _q.dot(w.T1) / size, y = _q.dot(w.T2) / size;
        _v.addScaledVector(_w, 0.0012);
        A.position.setXYZ(o, _v.x, _v.y, _v.z);
        A.normal.setXYZ(o, _w.x, _w.y, _w.z);
        A.uv.setXY(o, (col + 0.5 + Math.max(-0.5, Math.min(0.5, x))) / 4, 1 - (row + 0.5 + Math.max(-0.5, Math.min(0.5, y))) / 4);
        A.skinIndex.setXYZW(o, S.skinIndex[4 * v], S.skinIndex[4 * v + 1], S.skinIndex[4 * v + 2], S.skinIndex[4 * v + 3]);
        A.skinWeight.setXYZW(o, S.skinWeight[4 * v] / 255, S.skinWeight[4 * v + 1] / 255, S.skinWeight[4 * v + 2] / 255, S.skinWeight[4 * v + 3] / 255);
        if (A.corr0) A.corr0.data.array.set(bodies.correctiveData([v]), o * A.corr0.data.stride);
      }
    }
    // The corrective attributes share one interleaved buffer, updated once.
    const updated = new Set(Object.values(A).map((a) => (a.isInterleavedBufferAttribute ? a.data : a)));
    for (const a of updated) {
      const size = a.stride ?? a.itemSize;
      a.clearUpdateRanges();
      a.addUpdateRange(base * size, DECAL_TRIS * 3 * size);
      a.needsUpdate = true;
    }
    d.used[slot] = 1;
    let top = 0;
    for (let s = 0; s < WOUNDS_PER_ZOMBIE; s++) if (d.used[s]) top = s + 1;
    g.setDrawRange(0, top * DECAL_TRIS * 3);
    stats.decals++;
  }

  function startRun(w, len) {
    const r = startRunAt(w.z, w.tri, w.bind, len, (w.kind === 'entry' ? 0.004 : 0.007) * (0.8 + 0.4 * Math.random()));
    r.p.addScaledVector(w.T1, (Math.random() - 0.5) * 0.006);
  }

  function startRunAt(z, tri, p, len, width, speed = 0.05 + 0.04 * Math.random()) {
    const r = runs[z * RUNS_PER_ZOMBIE + (nextRun[z]++ % RUNS_PER_ZOMBIE)];
    Object.assign(r, { active: true, z, tri, left: len, width, speed, clock: 0 });
    r.p.copy(p);
    r.segs.clear();
    return r;
  }

  // Moves a point by step along the surface: step in 3D, then land on the nearest point of the
  // triangles around the current one.
  const _cp = new THREE.Vector3(), _best = new THREE.Vector3(), _near = new THREE.Vector3(), _tri = new THREE.Triangle();
  const ring = new Set();
  function slide(r, dir, step) {
    _cp.copy(r.p).addScaledVector(dir, step);
    let bestT = r.tri, bestD = Infinity;
    ring.clear();
    ring.add(r.tri);
    for (const t of S.adj[r.tri]) { ring.add(t); for (const u of S.adj[t]) ring.add(u); }
    for (const t of ring) {
      _tri.a.fromArray(S.pos, 3 * S.idx[3 * t]); _tri.b.fromArray(S.pos, 3 * S.idx[3 * t + 1]); _tri.c.fromArray(S.pos, 3 * S.idx[3 * t + 2]);
      const d = _tri.closestPointToPoint(_cp, _near).distanceToSquared(_cp);
      if (d < bestD) { bestD = d; bestT = t; _best.copy(_near); }
    }
    r.tri = bestT;
    r.p.copy(_best);
  }

  const _down = new THREE.Vector3(), _n = new THREE.Vector3(), _prev = new THREE.Vector3(), _t1 = new THREE.Vector3(), _t2 = new THREE.Vector3();
  function stepRun(r, dt) {
    const n = _n.fromArray(S.triNormal, 3 * r.tri);
    const down = downInBind(r.z, r.tri, _down);
    down.addScaledVector(n, -down.dot(n));
    const slope = down.length();
    const cloth = clothAt(r.tri);
    if (slope < 0.2) {
      // Lying flat here: the blood spreads into a small pool instead of running.
      paintBlot(r.z, r.tri, r.p, n, 0.004 + 0.002 * Math.random(), cloth ? 0.18 : 0.35);
      r.left -= 0.004;
      if (r.left <= 0) r.active = false;
      return;
    }
    down.divideScalar(slope);
    const step = Math.min(r.left, r.speed * slope * dt * (cloth ? 0.6 : 1));
    _prev.copy(r.p);
    const tri0 = r.tri;
    slide(r, down, step);
    const moved = r.p.distanceTo(_prev);
    if (cloth) paintBlot(r.z, r.tri, r.p, n, 0.008 + 0.006 * Math.random(), 0.16);
    else if (moved > 1e-5) {
      _t1.subVectors(r.p, _prev).divideScalar(moved);
      _t2.crossVectors(n, _t1).normalize();
      blood.stamp(r.z, tri0, _prev, _t1, _t2, moved + r.width, { kind: KIND.stroke, radius: r.width / 2, len: moved, color: FRESH });
    }
    r.segs.add(S.skinIndex[4 * S.idx[3 * r.tri]]);
    // Blood is left behind along the way, more of it where cloth soaks it up.
    r.left -= step * (cloth ? 1.6 : 1.15);
    r.width = Math.max(0.0018, r.width * 0.995);
    r.speed *= 0.995;
    stats.runSteps++;
    if (r.left <= 0 || step < 1e-5) {
      r.active = false;
      // Blood that ran out where the surface still falls steeply gathers there and drips.
      if (slope > 0.6) addDripSource(r.z, r.tri, r.p);
    }
  }

  const clothAt = (tri) => S.cloth[S.idx[3 * tri]] + S.cloth[S.idx[3 * tri + 1]] + S.cloth[S.idx[3 * tri + 2]] >= 2;

  function paintBlot(z, tri, center, n, radius, alpha) {
    frameAt(n, _t1, _t2);
    blood.stamp(z, tri, center, _t1, _t2, radius * 1.4, { kind: KIND.blob, radius, jag: 0.4, soft: 0.2, color: rgba(70, 6, 5, alpha) });
  }

  function addWound(z, hit, kind, dir) {
    const w = wounds[z * WOUNDS_PER_ZOMBIE + (nextWound[z]++ % WOUNDS_PER_ZOMBIE)];
    w.active = true;
    w.z = z;
    w.tri = hit.tri;
    w.b = [1 - hit.b1 - hit.b2, hit.b1, hit.b2];
    bindPoint(hit.tri, hit.b1, hit.b2, w.bind);
    w.normal.fromArray(S.triNormal, 3 * hit.tri);
    w.T1.set(Math.random() - 0.5, Math.random() - 0.5, Math.random() - 0.5).cross(w.normal).normalize();
    w.T2.crossVectors(w.normal, w.T1);
    w.kind = kind;
    w.cloth = clothAt(hit.tri);
    w.seg = S.skinIndex[4 * S.idx[3 * hit.tri]];
    w.bleed = kind === 'entry' ? 0.6 : 1;
    w.soak = 0;
    w.age = 0;
    w.seed = Math.random() * 1000;
    w.soakNext = 0.15;
    w.runNext = kind === 'entry' ? 0.3 : 0.1;
    w.hit = { b1: hit.b1, b2: hit.b2 };
    w.handNext = 0.4;
    w.handRun = 0;
    w.touched = 0;
    stats.wounds++;

    // Down in this wound's tangent frame, for stains that sag.
    downInBind(z, hit.tri, _down);
    const dx = _down.dot(w.T1), dy = _down.dot(w.T2), dl = Math.hypot(dx, dy) || 1;
    const down = [dx / dl, dy / dl];
    const tile = atlas.tiles[kind === 'entry' ? (w.cloth ? 'cloth' : 'skin') : kind === 'head' ? 'head' : 'exit'];
    if (kind === 'entry') {
      const look = w.cloth ? { radius: 0.014, color: rgba(58, 6, 5, 0.85) } : { radius: 0.01, color: rgba(90, 8, 6, 0.7) };
      blood.stamp(z, hit.tri, w.bind, w.T1, w.T2, 0.03, { kind: KIND.sag, sag: 1, down, ...look });
    } else {
      const scale = kind === 'head' ? 1.8 : 1;
      blood.stamp(z, hit.tri, w.bind, w.T1, w.T2, 0.07 * scale, {
        kind: KIND.sag, sag: 1, down, radius: 0.035 * scale, spatter: 0.9, color: rgba(w.cloth ? 56 : 84, 6, 5, 0.9),
      });
    }
    addDecal(w, tile, tile.size, Math.floor(Math.random() * 4));
    void dir;
    return w;
  }

  // Bookkeeping only; the painting it calls for is done by paintWork within the frame's budget.
  function updateWounds(dt) {
    for (const w of wounds) {
      if (!w.active) continue;
      w.bleed *= Math.exp(-dt / 40);
      if (w.bleed < 0.05) { w.active = false; continue; }
      w.runNext -= dt;
      if (w.runNext <= 0) {
        startRun(w, (w.kind === 'entry' ? 0.12 : 0.22) * w.bleed + 0.05 * Math.random());
        w.runNext = (w.kind === 'entry' ? 2.5 : 1.2) / w.bleed * (0.7 + 0.6 * Math.random());
      }
      w.age += dt;
      w.soakNext -= dt;
      w.handNext -= dt;
      w.handRun -= dt;
    }
    for (const d of dripSources) {
      if (!d.active) continue;
      d.rate *= Math.exp(-dt / 6);
      if (d.rate < 0.1) d.active = false;
    }
    for (const r of runs) if (r.active) r.clock += dt;
    for (let z = 0; z < nz; z++) contactNext[z] -= dt;
  }

  // Cloth wicks blood outward: a hand-sized patch of shirt within a few seconds of a 9 mm wound,
  // then slower, further downhill than across, to a stain the size of a plate; an exit wound more.
  function soakStep(w) {
    const [fast, slow] = w.kind === 'entry' ? [0.06, 0.06] : [0.09, 0.08];
    const target = Math.min(1, 0.5 + w.bleed) * (fast * (1 - Math.exp(-w.age / 0.8)) + slow * (1 - Math.exp(-w.age / 12)));
    // Redrawn only once it has grown by a sixth, since every redraw covers the whole stain.
    if (target < w.soak * 1.16 + 0.002) return;
    w.soak = target;
    w.soakNext = 0.3;
    downInBind(w.z, w.tri, _down);
    const dx = _down.dot(w.T1), dy = _down.dot(w.T2), dl = Math.hypot(dx, dy) || 1;
    // Redrawn over itself as it grows, so the cloth is darkest where the blood came through and
    // oldest; the spreading edge is the brightest red.
    const old = Math.min(1, w.age / 10);
    // Reach covers the stain's sag downhill and its frayed edge.
    blood.stamp(w.z, w.tri, w.bind, w.T1, w.T2, target * 2.3, {
      kind: KIND.wick, sag: 1, down: [dx / dl, dy / dl], radius: target, jag: 0.5, seed: w.seed,
      color: rgba(100 - 48 * old, 8 - 3 * old, 6 - 2 * old, 0.92),
    });
  }

  // A hand pressed on a bleeding wound gets blood on the palm and between the fingers, and it
  // runs from there down the wrist and forearm wherever they point down.
  const HAND_REACH = 0.06;
  const handSegs = bodies.segments.flatMap((n, k) => (n.startsWith('hand_') ? [k] : []));
  // A few hundred of each hand's vertices, with one triangle each, to search for contact.
  const vertTri = new Int32Array(S.nv).fill(-1);
  for (let t = 0; t < S.nt; t++) for (let c = 0; c < 3; c++) if (vertTri[S.idx[3 * t + c]] < 0) vertTri[S.idx[3 * t + c]] = t;
  const handVerts = handSegs.map((k) => {
    const vs = [];
    for (let v = 0; v < S.nv; v++) if (S.skinIndex[4 * v] === k && S.skinWeight[4 * v] > 128 && vertTri[v] >= 0) vs.push(v);
    const step = Math.max(1, Math.floor(vs.length / 160));
    // Shuffled, so the first few found in reach of a wound are spread over palm, fingers and back.
    const out = vs.filter((_, i) => i % step === 0);
    for (let i = out.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [out[i], out[j]] = [out[j], out[i]]; }
    return out;
  });
  // Skin that touches a pool on the floor takes blood: the hands of a body that lies or crawls in
  // it, and wherever else it lies in it. About a thousand vertices per zombie are tested, the
  // hands' and an even sample of the rest, each touching vertex staining the skin round it.
  const bodySample = [];
  for (let v = 0; v < S.nv; v += 17) if (vertTri[v] >= 0 && !handSegs.includes(S.skinIndex[4 * v])) bodySample.push(v);
  const contactVerts = [...handVerts.flat().map((v) => [v, 1]), ...bodySample.map((v) => [v, 0])];
  const contactNext = new Float32Array(nz);
  // Seconds until each zombie's contact vertex may stain again; a touching vertex stains once and
  // then rests, and each check stains at most FLOOR_STAMPS, so a body lying in a pool queues a few
  // stamps a second and not hundreds.
  const contactRest = new Float32Array(nz * contactVerts.length), FLOOR_STAMPS = 14, FLOOR_REST = 3;
  let floorDepth = () => 0, floorNear = () => false;
  const _cv = new THREE.Vector3();
  function floorContact(z) {
    contactNext[z] = 0.3;
    // Only a body near the floor and near a pool can touch one.
    _cv.setFromMatrixPosition(bodies.zombies[z].bones[0].matrixWorld);
    if (_cv.z > 0.6 || !floorNear(_cv.x, _cv.y, 1.3)) return;
    beginQuery(z);
    let hands = 0, stamps = 0;
    // A quarter of the vertices each check, from a random start, so each is tested about once a
    // second.
    const n = contactVerts.length, base = z * n, from = Math.floor(Math.random() * n);
    for (let k = 0; k < n / 4 && stamps < FLOOR_STAMPS; k++) {
      const i = (from + k) % n;
      if ((contactRest[base + i] -= 1.2) > 0) continue;
      const [v, hand] = contactVerts[i];
      vertexWorld(v, _cv);
      if (_cv.z > 0.03 || floorDepth(_cv.x, _cv.y) < 0.0002) continue;
      contactRest[base + i] = FLOOR_REST;
      stamps++;
      const tri = vertTri[v];
      _hv.fromArray(S.pos, 3 * v);
      _n.fromArray(S.triNormal, 3 * tri);
      paintBlot(z, tri, _hv, _n, hand ? 0.02 + 0.012 * Math.random() : 0.035 + 0.025 * Math.random(), hand ? 0.6 : 0.5);
      if (hand) hands++;
    }
    stats.floorHands += hands;
  }

  const _hw = new THREE.Vector3(), _hv = new THREE.Vector3();
  function handContact(w) {
    w.handNext = 0.25;
    worldPoint(w.z, w.tri, w.b[1], w.b[2], _hw);
    const sk = bodies.zombies[w.z].mesh.skeleton;
    handSegs.forEach((k, h) => {
      if (_hv.setFromMatrixPosition(sk.bones[k].matrixWorld).distanceTo(_hw) > 0.16) return;
      let touched = 0;
      for (const v of handVerts[h]) {
        if (vertexWorld(v, _hv).distanceTo(_hw) > HAND_REACH * (0.6 + 0.8 * Math.random())) continue;
        const tri = vertTri[v];
        _hv.fromArray(S.pos, 3 * v);
        _n.fromArray(S.triNormal, 3 * tri);
        paintBlot(w.z, tri, _hv, _n, 0.006 + 0.008 * Math.random(), 0.45);
        if (++touched === 1 && w.handRun <= 0) {
          startRunAt(w.z, tri, _hv, 0.2 + 0.25 * w.bleed * Math.random(), 0.008 + 0.005 * Math.random(), 0.09 + 0.06 * Math.random());
          w.handRun = 0.5 + 0.8 * Math.random();
        }
        if (touched >= 6) break;
      }
      if (touched) w.touched++;
    });
  }

  // Soak and run steps that are due, taken round-robin until the frame's budget is spent, so a
  // slow frame or a burst of wounds delays blood a little instead of stalling the frame.
  let cursor = 0;
  function paintWork(deadline) {
    const t0 = performance.now(), nw = wounds.length, nr = runs.length, total = nw + nr + nz;
    const budget = Math.max(0.05, Math.min(PAINT_BUDGET, deadline - t0));
    let over = false;
    for (let n = 0; n < total && !over; n++) {
      const k = cursor;
      cursor = (cursor + 1) % total;
      if (k < nw) {
        const w = wounds[k];
        if (!w.active) continue;
        if (w.handNext <= 0) handContact(w);
        if (w.cloth && w.soakNext <= 0) soakStep(w);
      } else if (k < nw + nr) {
        const r = runs[k - nw];
        if (!r.active || r.clock < RUN_TICK) continue;
        stepRun(r, Math.min(r.clock, 2 * RUN_TICK));
        r.clock = 0;
      } else if (contactNext[k - nw - nr] <= 0) {
        floorContact(k - nw - nr);
      }
      over = performance.now() - t0 > budget;
    }
    stats.paintWorkMs += performance.now() - t0;
  }

  return {
    stats,
    wounds,
    runs,
    blood,
    materials,
    decals,
    surface: S,

    // Where a shot along dir from origin strikes zombie z's mesh near physics body bodyId, or
    // the mesh point nearest the physics hit when the ray misses the visible skin.
    entry(z, bodyId, origin, dir, physicsPoint) {
      beginQuery(z);
      const { tris: all, segs } = candidates(z, bodyId);
      const far = origin.distanceTo(physicsPoint) + 0.25;
      const tris = segs.length ? nearLine(all, segs[0], origin, dir, 0.08) : all;
      const hit = rayTris(tris, origin, dir, far) ?? rayTris(all, origin, dir, far);
      if (hit) return { ...hit, tris };
      let best = null, bestD = Infinity;
      for (const t of tris) {
        for (let c = 0; c < 3; c++) {
          const d = vertexWorld(S.idx[3 * t + c], _a).distanceToSquared(physicsPoint);
          if (d < bestD) { bestD = d; best = { tri: t, b1: c === 1 ? 1 : 0, b2: c === 2 ? 1 : 0, t: origin.distanceTo(_a) }; }
        }
      }
      return best && { ...best, tris };
    },

    // Where the shot leaves: the first surface met coming back along the line from beyond.
    exit(z, entry, origin, dir) {
      const from = new THREE.Vector3().copy(origin).addScaledVector(dir, entry.t + 0.7);
      const back = new THREE.Vector3().copy(dir).negate();
      const hit = rayTris(entry.tris, from, back, 0.7 - 0.01);
      return hit && hit.t < 0.69 ? hit : null;
    },

    point: (z, hit, out) => worldPoint(z, hit.tri, hit.b1, hit.b2, out),
    normal: (z, hit, out) => worldNormal(z, hit.tri, out),
    add: addWound,
    worldPoint: (w, out) => worldPoint(w.z, w.tri, w.b[1], w.b[2], out),
    // Where bind-space point p on triangle tri of zombie z is in the world and in the layer.
    locate(z, tri, p, out) {
      const [b0, b1, b2] = locateBary(tri, p), i0 = S.idx[3 * tri], i1 = S.idx[3 * tri + 1], i2 = S.idx[3 * tri + 2];
      const uv = [0, 1].map((k) => b0 * S.uv[2 * i0 + k] + b1 * S.uv[2 * i1 + k] + b2 * S.uv[2 * i2 + k]);
      return { world: worldPoint(z, tri, b1, b2, out), uv };
    },
    worldNormal: (w, out) => worldNormal(w.z, w.tri, out),
    dripSources,
    dripPoint: (d, out) => worldPoint(d.z, d.tri, d.b[1], d.b[2], out),

    clear(z) {
      for (let k = 0; k < WOUNDS_PER_ZOMBIE; k++) wounds[z * WOUNDS_PER_ZOMBIE + k].active = false;
      for (let k = 0; k < RUNS_PER_ZOMBIE; k++) runs[z * RUNS_PER_ZOMBIE + k].active = false;
      for (let k = 0; k < DRIPS_PER_ZOMBIE; k++) dripSources[z * DRIPS_PER_ZOMBIE + k].active = false;
      blood.clear(z);
      decals[z].used.fill(0);
      decals[z].mesh.geometry.setDrawRange(0, 0);
    },

    // depth(x, y): film thickness in m of blood on the floor there; near(x, y, r): whether any
    // blood on the floor comes within r of it.
    setFloor(depth, near) { floorDepth = depth; floorNear = near; },

    // deadline: the performance.now() past which work that can wait waits.
    update(dt, deadline = Infinity) {
      updateWounds(dt);
      paintWork(deadline);
      stats.runSegments = runs.reduce((m, r) => Math.max(m, r.segs.size), stats.runSegments);
      blood.flush(dt, deadline);
    },
  };
}

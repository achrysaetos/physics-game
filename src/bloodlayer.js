// Each zombie's blood layer: a render target over the body's whole UV atlas that stains are drawn
// into on the GPU. A stain is a stamp: the body triangles around a bind-space point, drawn at
// their UV positions, each corner carrying its offset from the point in meters on the tangent
// plane, so one procedural shape lands continuously across every UV seam it spans. The layer
// holds sRGB-encoded, premultiplied color, composited "over" like a 2D canvas.
import * as THREE from 'three';
import { NodeMaterial } from 'three/webgpu';
import {
  Fn, attribute, vec2, vec3, vec4, float, length, clamp, smoothstep, sin, atan, select, max, mx_worley_noise_float, mx_noise_float,
} from 'three/tsl';

export const LAYER = 1024;
const PAD_PX = 1.5;
// One interleaved vertex: clip position, offset from the stamp's center, then the stamp's look.
const LAYOUT = { position: [0, 2], local: [2, 2], shapeA: [4, 4], shapeB: [8, 4], shapeC: [12, 4], stampColor: [16, 4] };
const STRIDE = 20;
const CAP_TRIS = 6000, CHUNK = 24;
// Stamps are built on the main thread until this many milliseconds are spent in a frame.
const BUILD_BUDGET = 0.3;
const BATCH = 4, WAIT = 0.08;

export const KIND = { sag: 0, blob: 1, stroke: 2, wick: 3 };

// Where each vertex sits in the layer, nudged PAD_PX outward where the UV layout is cut so
// bilinear sampling at a seam never reads unpainted texels, and the bind-space point that
// nudged spot stands for.
export function seamPadding(S) {
  const vEdges = new Map();
  for (let t = 0; t < S.nt; t++) {
    for (let e = 0; e < 3; e++) {
      const a = S.idx[3 * t + e], b = S.idx[3 * t + (e + 1) % 3], k = a < b ? a * 1e6 + b : b * 1e6 + a;
      vEdges.set(k, vEdges.has(k) ? -1 : 3 * t + e);
    }
  }
  const out = new Float32Array(2 * S.nv), along = new Float32Array(2 * S.nv), via = new Int32Array(S.nv).fill(-1);
  for (const c of vEdges.values()) {
    if (c < 0) continue;
    const t = Math.floor(c / 3), e = c % 3;
    const a = S.idx[c], b = S.idx[3 * t + (e + 1) % 3], o = S.idx[3 * t + (e + 2) % 3];
    let nx = -(S.uv[2 * b + 1] - S.uv[2 * a + 1]), ny = S.uv[2 * b] - S.uv[2 * a];
    if (nx * (S.uv[2 * o] - S.uv[2 * a]) + ny * (S.uv[2 * o + 1] - S.uv[2 * a + 1]) > 0) { nx = -nx; ny = -ny; }
    const l = Math.hypot(nx, ny) || 1;
    for (const v of [a, b]) { along[2 * v] += nx / l; along[2 * v + 1] += ny / l; via[v] = t; }
  }
  const uv = Float32Array.from(S.uv), pos = Float32Array.from(S.pos);
  const E1 = new THREE.Vector3(), E2 = new THREE.Vector3(), A = new THREE.Vector3();
  for (let v = 0; v < S.nv; v++) {
    const t = via[v];
    if (t < 0) continue;
    const l = Math.hypot(along[2 * v], along[2 * v + 1]) || 1;
    const du = (PAD_PX / LAYER) * along[2 * v] / l, dv = (PAD_PX / LAYER) * along[2 * v + 1] / l;
    uv[2 * v] += du;
    uv[2 * v + 1] += dv;
    // The same nudge carried into bind space through triangle t's UV parameterization.
    const [i0, i1, i2] = [S.idx[3 * t], S.idx[3 * t + 1], S.idx[3 * t + 2]];
    A.fromArray(S.pos, 3 * i0);
    E1.fromArray(S.pos, 3 * i1).sub(A);
    E2.fromArray(S.pos, 3 * i2).sub(A);
    const u1 = S.uv[2 * i1] - S.uv[2 * i0], v1 = S.uv[2 * i1 + 1] - S.uv[2 * i0 + 1];
    const u2 = S.uv[2 * i2] - S.uv[2 * i0], v2 = S.uv[2 * i2 + 1] - S.uv[2 * i0 + 1];
    const det = u1 * v2 - u2 * v1;
    if (Math.abs(det) < 1e-12) continue;
    const be = (du * v2 - u2 * dv) / det, ga = (u1 * dv - du * v1) / det;
    for (let k = 0; k < 3; k++) pos[3 * v + k] += be * E1.getComponent(k) + ga * E2.getComponent(k);
  }
  return { uv, pos };
}

// The stamp's coverage at local point q (meters), by kind:
// sag: a soft gradient stretched and shifted downhill (fresh stains);
// blob: a lobed shape with an edge softness (spreading pools, soaked cloth, spatter);
// stroke: a round-capped line along +x of length len (runs);
// wick: blood soaking through woven cloth: it spreads further along the threads that run
// downhill than across them, its edge frayed finely along the weave and coarsely where the
// cloth took it up unevenly, with a darker tide line where it is drying at the front.
// Exits add procedural spatter of small droplets around the stain.
const stampFragment = Fn(() => {
  const L = attribute('local', 'vec2'), A = attribute('shapeA', 'vec4'), B = attribute('shapeB', 'vec4');
  const C = attribute('shapeC', 'vec4'), col = attribute('stampColor', 'vec4');
  const r = A.x, jag = A.y, seed = A.z, len = A.w, kind = B.z, soft = B.w, sag = C.z, spatter = C.w;
  const q = L.sub(C.xy);
  const along = q.x.mul(B.x).add(q.y.mul(B.y));
  const across = q.y.mul(B.x).sub(q.x.mul(B.y));
  const c = vec2(along.sub(r.mul(0.3).mul(sag)).div(sag.mul(0.35).add(1)), across);
  const rho = length(c).div(r);
  const th = atan(c.y, c.x);
  const wobble = sin(th.mul(5).add(seed)).mul(0.5)
    .add(sin(th.mul(8).add(seed.mul(2.1))).mul(0.3))
    .add(sin(th.mul(11).add(seed.mul(5.3))).mul(0.2));
  const rr = rho.div(jag.mul(wobble).add(1));
  const grad = clamp(rr.mul(rr).oneMinus(), 0, 1);
  const blob = smoothstep(soft.oneMinus(), float(1), rr).oneMinus();
  const sx = clamp(q.x, 0, len);
  const line = smoothstep(float(0.6), float(1), length(vec2(q.x.sub(sx), q.y)).div(r)).oneMinus();
  // Weave coordinates: warp along downhill, weft across, in stain radii.
  const wq = vec2(along.div(r), across.div(r));
  const fray = mx_noise_float(vec3(wq.x.mul(3), wq.y.mul(5), seed)).mul(0.55)
    .add(mx_noise_float(vec3(wq.x.mul(9), wq.y.mul(26), seed.add(3))).mul(0.25))
    .add(mx_noise_float(vec3(wq.x.mul(40), wq.y.mul(160), seed.add(7))).mul(0.12));
  const wr = length(vec2(wq.x.sub(sag.mul(0.35)).div(sag.mul(0.45).add(1)), wq.y.mul(1.2))).div(fray.mul(jag).add(1));
  const front = smoothstep(float(1), float(0.94), wr);
  const tide = smoothstep(float(0.72), float(0.93), wr).mul(front).mul(0.35);
  const wick = front.mul(smoothstep(float(0), float(0.6), wr).mul(0.1).add(0.62)).add(tide);
  const shape = select(kind.lessThan(0.5), grad, select(kind.lessThan(1.5), blob, select(kind.lessThan(2.5), line, wick)));
  const cell = mx_worley_noise_float(vec3(q.div(r).mul(5), seed));
  const dots = smoothstep(float(0.3), float(0.18), cell).mul(smoothstep(float(1.4), float(0.5), rho)).mul(spatter);
  const a = max(shape, dots).mul(col.a);
  return vec4(col.rgb.mul(a), a);
});

export function createBloodLayers({ renderer, S, patch, nz }) {
  const pad = seamPadding(S);
  const targets = Array.from({ length: nz }, () => {
    const rt = new THREE.RenderTarget(LAYER, LAYER, { depthBuffer: false, generateMipmaps: false });
    rt.texture.minFilter = rt.texture.magFilter = THREE.LinearFilter;
    return rt;
  });

  const geometry = new THREE.BufferGeometry();
  const verts = new THREE.InterleavedBuffer(new Float32Array(3 * CAP_TRIS * STRIDE), STRIDE).setUsage(THREE.DynamicDrawUsage);
  for (const [name, [offset, size]] of Object.entries(LAYOUT)) geometry.setAttribute(name, new THREE.InterleavedBufferAttribute(verts, size, offset));
  const material = new NodeMaterial();
  material.vertexNode = vec4(attribute('position', 'vec2'), 0, 1);
  material.fragmentNode = stampFragment();
  Object.assign(material, {
    transparent: true, depthTest: false, depthWrite: false, side: THREE.DoubleSide,
    blending: THREE.CustomBlending, blendEquation: THREE.AddEquation,
    blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor,
    blendSrcAlpha: THREE.OneFactor, blendDstAlpha: THREE.OneMinusSrcAlphaFactor,
  });
  const mesh = new THREE.Mesh(geometry, material);
  mesh.frustumCulled = false;
  const scene = new THREE.Scene();
  scene.add(mesh);
  const camera = new THREE.OrthographicCamera();

  const pending = Array.from({ length: nz }, () => []);
  const cleared = new Uint8Array(nz).fill(1);
  const stats = { stamps: 0, stampTris: 0, buildMs: 0, draws: 0 };
  const out = verts.array;

  function write(o, s, v) {
    const f = STRIDE * o, P = pad.pos;
    out[f] = 2 * pad.uv[2 * v] - 1;
    // Texel row v * LAYER from the top in clip space: three samples render targets flipped on the
    // WebGL backend and unflipped on WebGPU, whose clip y also runs the other way, so this lands
    // under uv v on both.
    out[f + 1] = 1 - 2 * pad.uv[2 * v + 1];
    const x = P[3 * v] - s.basis[0], y = P[3 * v + 1] - s.basis[1], z = P[3 * v + 2] - s.basis[2];
    out[f + 2] = x * s.basis[3] + y * s.basis[4] + z * s.basis[5];
    out[f + 3] = x * s.basis[6] + y * s.basis[7] + z * s.basis[8];
    for (let k = 0; k < 16; k++) out[f + 4 + k] = s.look[k];
  }

  function draw(rt, start, count) {
    geometry.setDrawRange(start, count);
    renderer.setRenderTarget(rt);
    renderer.render(scene, camera);
    stats.draws++;
  }

  // One invisible triangle drawn at load, so the stamp shader compiles then and not on the first hit.
  let warm = false;
  function warmUp() {
    draw(targets[0], 0, 3);
    warm = true;
  }

  const clearColor = new THREE.Color();
  let turn = 0, time = 0, late = 0;
  return {
    textures: targets.map((rt) => rt.texture),
    targets,
    stats,

    // Queues a stain on zombie z: look = { kind, radius, color: [r, g, b, a] (sRGB 0-1), jag,
    // seed, soft, down: [x, y] on (T1, T2), sag, offset: [x, y], len, spatter }. reach bounds the
    // triangles it can touch.
    stamp(z, tri, center, T1, T2, reach, look) {
      const d = look.down ?? [1, 0], off = look.offset ?? [0, 0];
      pending[z].push({
        tri, reach, center: center.clone(), tris: null, next: 0, time,
        basis: Float32Array.of(center.x, center.y, center.z, T1.x, T1.y, T1.z, T2.x, T2.y, T2.z),
        look: Float32Array.of(
          look.radius, look.jag ?? 0, look.seed ?? Math.random() * 100, look.len ?? 0,
          d[0], d[1], look.kind, look.soft ?? 0.15,
          off[0], off[1], look.sag ?? 0, look.spatter ?? 0,
          ...look.color,
        ),
      });
    },

    clear(z) {
      pending[z].length = 0;
      cleared[z] = 1;
    },

    // Clears what was asked, then builds and draws one zombie's queued stamps, oldest first and
    // within the frame's budget, taking the zombies in turn: one draw a frame at most.
    // Past deadline the draw waits a frame, two at most so stamps still land under steady load.
    flush(dt, deadline = Infinity) {
      const t0 = performance.now();
      time += dt;
      // A zombie's stamps wait to be drawn together until a few have queued or the oldest has
      // waited WAIT seconds, since each draw costs about as much as building a few stamps.
      let z = -1;
      for (let k = 0; k < nz && z < 0; k++) {
        const q = pending[(turn + k) % nz];
        if (q.length >= BATCH || (q.length && time - q[0].time >= WAIT)) z = (turn + k) % nz;
      }
      if (z >= 0 && t0 > deadline && late < 2) {
        late++;
        z = -1;
      } else if (z >= 0) late = 0;
      if (z < 0 && !cleared.includes(1)) return;
      const prevTarget = renderer.getRenderTarget(), autoClear = renderer.autoClear;
      renderer.autoClear = false;
      for (let c = 0; c < nz; c++) {
        if (!cleared[c]) continue;
        renderer.getClearColor(clearColor);
        const alpha = renderer.getClearAlpha();
        renderer.setRenderTarget(targets[c]);
        renderer.setClearColor(0x000000, 0);
        renderer.clear(true, false, false);
        renderer.setClearColor(clearColor, alpha);
        cleared[c] = 0;
      }
      if (!warm) warmUp();
      if (z >= 0) {
        turn = (z + 1) % nz;
        const queue = pending[z];
        let used = 0;
        // Big stamps go out a chunk of triangles at a time, finishing on later frames if the
        // budget runs out: their triangles do not overlap, so the result is the same.
        while (queue.length && used + 3 * CHUNK <= 3 * CAP_TRIS && (used === 0 || performance.now() - t0 < BUILD_BUDGET)) {
          const s = queue[0];
          s.tris ??= patch(s.tri, s.center, s.reach);
          const end = Math.min(s.tris.length, s.next + CHUNK);
          for (let k = s.next; k < end; k++) for (let c = 0; c < 3; c++) write(used++, s, S.idx[3 * s.tris[k] + c]);
          stats.stampTris += end - s.next;
          s.next = end;
          if (end === s.tris.length) {
            queue.shift();
            stats.stamps++;
          }
        }
        verts.clearUpdateRanges();
        verts.addUpdateRange(0, used * STRIDE);
        verts.needsUpdate = true;
        draw(targets[z], 0, used);
      }
      renderer.setRenderTarget(prevTarget);
      renderer.autoClear = autoClear;
      stats.buildMs += performance.now() - t0;
    },
  };
}

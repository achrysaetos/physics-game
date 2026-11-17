// Pools of blood on the concrete under bodies that lie still. Each pool is a thin film on a
// GRID x GRID patch of floor: blood poured in where it runs off the body spreads as a viscous
// gravity current, the flux between cells growing with the cube of the film's thickness, so a
// fresh pool spreads fast and slows as it thins. A dry cell is wetted only once the film beside it
// is thicker than the cell's roughness can pin, which leaves the edge ragged and lets it advance
// in tongues; a slight tilt and unevenness in the floor steer them. Cells under the body pass
// little blood, so the pool comes out around it. The film is drawn by one instanced quad per
// pool that reads its thickness and clotting from a texture layer: a glossy meniscus at the edge,
// darker where it is deep, clotting from the thin edges inward over minutes.
import * as THREE from 'three';
import { MeshStandardNodeMaterial } from 'three/webgpu';
import {
  texture, attribute, instanceIndex, positionWorld, cameraPosition, vec3, float, smoothstep, mix, clamp, bumpMap, mx_noise_float, varying, pow,
} from 'three/tsl';

export const GRID = 56;
// Meters across a pool's patch of floor.
export const EXTENT = 2.4;
const CELL = EXTENT / GRID, CELL_AREA = CELL * CELL;
// Floor lumps per patch side.
const LUMP = 10;
const G = 9.81;
// Kinematic viscosity of whole blood, m^2/s (3.7 mPa s over 1060 kg/m^3).
const NU = 3.5e-6;
// The film a rough concrete floor pins at its edge, m, before the cell's own roughness varies it.
const PIN = 0.0014;
// Mobility is capped at this thickness so the explicit step stays stable with a few substeps;
// only the first second of a fresh pool is thicker.
const MOBILE_MAX = 0.0035;
const MAX_STEP = (CELL * CELL) / (4.5 * (G * MOBILE_MAX ** 3) / (3 * NU));
// Thickness that maps to 255 in the texture, m.
const H_SCALE = 0.006;
// A film counts as covering the floor from here, m.
const WET = 0.00008;
// How much of the open floor's flow passes under a resting body.
const PASS_UNDER = 0.12;
// Concrete takes up this much of a cell's film the first time it is wetted, m.
const SOAK = 0.00012;

// The floor is one field over the whole arena, so every pool laid over a spot sees the same floor.
// Concrete floors are true to a few millimeters per meter, rough at the scale of a cell, with
// lumps a fraction of a millimeter high some 25 cm across. Cells are addressed by integer
// lattice coordinates and every value is a hash of them.
const TILT_X = 0.0028, TILT_Y = -0.0019;
const hash = (i, j, salt) => {
  let h = Math.imul(i, 0x27d4eb2d) ^ Math.imul(j, 0x165667b1) ^ Math.imul(salt, 0x9e3779b1);
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
};
const LUMP_CELLS = GRID / LUMP;
function floorHeight(i, j) {
  const u = (i + 0.5) / LUMP_CELLS, v = (j + 0.5) / LUMP_CELLS, a = Math.floor(u), b = Math.floor(v);
  const fu = (u - a) * (u - a) * (3 - 2 * (u - a)), fv = (v - b) * (v - b) * (3 - 2 * (v - b));
  const lump = (x, y) => (hash(x, y, 1) - 0.5) * 0.001;
  const top = lump(a, b) * (1 - fu) + lump(a + 1, b) * fu, bottom = lump(a, b + 1) * (1 - fu) + lump(a + 1, b + 1) * fu;
  return (TILT_X * i + TILT_Y * j) * CELL + (hash(i, j, 2) - 0.5) * 0.0004 + top * (1 - fv) + bottom * fv;
}
const floorPin = (i, j) => {
  const r = hash(i, j, 3);
  return PIN * (0.55 + 0.9 * r * Math.sqrt(r));
};

export function createPools(scene, cap) {
  const n = GRID * GRID;
  const texData = new Uint8Array(4 * n * cap);
  const tex = new THREE.DataArrayTexture(texData, GRID, GRID, cap);
  tex.magFilter = tex.minFilter = THREE.LinearFilter;
  tex.needsUpdate = true;

  const state = Array.from({ length: cap }, () => ({
    live: false, active: false, x0: 0, y0: 0, ci: 0, cj: 0, born: 0, idle: 0,
    h: new Float32Array(n), b: new Float32Array(n), pin: new Float32Array(n), block: new Float32Array(n).fill(1),
    clot: new Float32Array(n), wet: new Uint8Array(n), known: new Uint8Array(n), flux: new Float32Array(n), dirty: false, volume: 0, lastStep: 0, clotIn: 0, uploadIn: 0, i0: GRID, i1: -1, j0: GRID, j1: -1,
  }));

  const slot = varying(instanceIndex.toFloat());
  const p = positionWorld.xy;
  // Each pool's quad covers only its film, so the floor round it costs no shading; the texture
  // is read by where on the pool's patch of floor the pixel lies.
  const field = texture(tex, p.sub(attribute('origin', 'vec2')).div(EXTENT)).depth(slot);
  // Thickness in mm. The edge is the WET level set, broken up below the cell size by noise that
  // matters only where the film thins toward it and never raises film from bare floor.
  const mm = field.r.mul(H_SCALE * 1000);
  const rough = mx_noise_float(vec3(p.mul(23), 0)).mul(0.32).add(mx_noise_float(vec3(p.mul(71), 5)).mul(0.14))
    .add(mx_noise_float(vec3(p.mul(190), 9)).mul(0.05));
  const level = mm.add(rough.mul(smoothstep(float(1.2), float(0.2), mm)).mul(smoothstep(float(0), float(0.12), mm)));
  const edge = smoothstep(float(0.1), float(0.16), level);
  const clot = clamp(field.g, 0, 1);
  const deep = smoothstep(float(0.15), float(1.1), mm);
  // A thin film over concrete is a translucent red; from about a millimeter it is opaque, near black-red.
  const fresh = mix(vec3(0.13, 0.008, 0.006), vec3(0.032, 0.0025, 0.002), deep);
  // Clotted blood is dark maroon with a satin skin, mottled where it set unevenly, not flat brown.
  const mottle = mx_noise_float(vec3(p.mul(18), 11)).mul(0.5).add(0.5);
  const dried = mix(vec3(0.028, 0.006, 0.005), vec3(0.05, 0.009, 0.007), mottle);
  const view = cameraPosition.sub(positionWorld).normalize();
  const fresnel = pow(float(1).sub(view.z.clamp(0, 1)), 5).mul(0.96).add(0.04);
  const sheen = fresnel.mul(mix(float(1), float(0.3), clot)).mul(deep.mul(0.6).add(0.4));
  const m = new MeshStandardNodeMaterial();
  m.colorNode = mix(fresh, dried, clot);
  m.roughnessNode = mix(float(0.05), mix(float(0.22), float(0.42), mottle), clot);
  m.emissiveNode = vec3(0.11, 0.125, 0.135).mul(sheen).mul(edge);
  m.metalness = 0;
  // The meniscus: the surface rises over the outer millimeter of film and is flat inside it.
  m.normalNode = bumpMap(smoothstep(float(0.1), float(0.9), level).mul(1.6), float(1));
  m.opacityNode = edge.mul(smoothstep(float(0.1), float(0.5), mm).mul(0.3).add(0.7));
  Object.assign(m, { transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1 });

  const quad = new THREE.PlaneGeometry(1, 1);
  const origin = new THREE.InstancedBufferAttribute(new Float32Array(2 * cap), 2);
  quad.setAttribute('origin', origin);
  const mesh = new THREE.InstancedMesh(quad, m, cap);
  mesh.count = cap;
  mesh.frustumCulled = false;
  mesh.receiveShadow = true;
  mesh.renderOrder = -1;
  const hidden = new THREE.Matrix4().makeScale(0, 0, 0);
  for (let i = 0; i < cap; i++) mesh.setMatrixAt(i, hidden);
  scene.add(mesh);

  const cellOf = (s, x, y) => {
    const i = Math.floor((x - s.x0) / CELL), j = Math.floor((y - s.y0) / CELL);
    return i < 0 || j < 0 || i >= GRID || j >= GRID ? -1 : j * GRID + i;
  };

  // One explicit step of the thin-film flow. Fluxes run from the higher free surface (film plus
  // floor) to the lower with the mobility of the cell they leave; a dry cell takes blood only from
  // a neighbor whose film is thicker than the cell's pinning roughness.
  function flow(s, dt) {
    const { h, b, pin, block, flux } = s;
    let moving = 0;
    const k = (G / (3 * NU)) * dt / (CELL * CELL);
    // Only the film's bounding box and the ring of dry cells round it can change.
    const i0 = Math.max(0, s.i0 - 1), i1 = Math.min(GRID - 1, s.i1 + 1), j0 = Math.max(0, s.j0 - 1), j1 = Math.min(GRID - 1, s.j1 + 1);
    for (let j = j0; j <= j1; j++) {
      flux.fill(0, j * GRID + i0, j * GRID + i1 + 1);
      // The floor under a cell is looked up the first time the film comes near it, so starting a
      // pool costs nothing.
      for (let i = i0; i <= i1; i++) {
        const c = j * GRID + i;
        if (s.known[c]) continue;
        s.known[c] = 1;
        b[c] = floorHeight(s.ci + i, s.cj + j);
        pin[c] = floorPin(s.ci + i, s.cj + j);
      }
    }
    const face = (c, e) => {
      const dh = h[c] + b[c] - (h[e] + b[e]);
      const from = dh > 0 ? c : e, to = dh > 0 ? e : c;
      if (h[from] < WET || (h[to] < WET && h[from] < pin[to])) return;
      const hm = Math.min(h[from], MOBILE_MAX);
      const q = Math.min(k * hm * hm * hm * Math.abs(dh) * Math.min(block[c], block[e]), 0.24 * h[from]);
      flux[from] -= q;
      flux[to] += q;
      if (q > moving) moving = q;
    };
    for (let j = j0; j <= j1; j++) {
      for (let i = i0; i <= i1; i++) {
        const c = j * GRID + i;
        if (i < i1) face(c, c + 1);
        if (j < j1) face(c, c + GRID);
      }
    }
    for (let j = j0; j <= j1; j++) {
      for (let i = i0; i <= i1; i++) {
        const c = j * GRID + i;
        if (!flux[c]) continue;
        const was = h[c];
        h[c] += flux[c];
        if (was < WET && h[c] >= WET && !s.wet[c]) {
          s.wet[c] = 1;
          h[c] = Math.max(0, h[c] - SOAK);
          grow(s, i, j);
        }
      }
    }
    return moving;
  }
  // Calls f with every cell of the film's box and the ring round it, where all of its film is.
  const forFilm = (s, f) => {
    for (let j = Math.max(0, s.j0 - 1); j <= Math.min(GRID - 1, s.j1 + 1); j++) {
      for (let i = Math.max(0, s.i0 - 1); i <= Math.min(GRID - 1, s.i1 + 1); i++) f(j * GRID + i);
    }
  };
  const grow = (s, i, j) => {
    s.i0 = Math.min(s.i0, i); s.i1 = Math.max(s.i1, i);
    s.j0 = Math.min(s.j0, j); s.j1 = Math.max(s.j1, j);
  };

  let cursor = 0, time = 0;
  const _m = new THREE.Matrix4();
  return {
    mesh,

    // A new pool in slot i centered at (x, y), on the floor under that spot.
    start(i, x, y, born) {
      const s = state[i];
      s.live = s.active = true;
      // Patches snap to the floor's cell lattice, so pools that overlap read the same cells.
      s.ci = Math.round((x - EXTENT / 2) / CELL);
      s.cj = Math.round((y - EXTENT / 2) / CELL);
      s.x0 = s.ci * CELL;
      s.y0 = s.cj * CELL;
      s.born = born;
      s.idle = 0;
      s.lastStep = time;
      s.clotIn = s.uploadIn = 0;
      s.volume = 0;
      s.h.fill(0);
      s.i0 = s.j0 = GRID;
      s.i1 = s.j1 = -1;
      s.clot.fill(0);
      s.wet.fill(0);
      s.block.fill(1);
      s.known.fill(0);
      texData.fill(0, 4 * n * i, 4 * n * (i + 1));
      origin.setXY(i, s.x0, s.y0);
      origin.needsUpdate = true;
      mesh.setMatrixAt(i, hidden);
      mesh.instanceMatrix.needsUpdate = true;
      s.dirty = true;
    },

    // Pours volume m^3 of blood onto the floor at (x, y) in pool i; false if it lands off the patch.
    pour(i, x, y, volume) {
      const s = state[i], c = cellOf(s, x, y);
      if (c < 0) return false;
      s.h[c] += volume / CELL_AREA;
      s.wet[c] = 1;
      grow(s, c % GRID, Math.floor(c / GRID));
      s.volume += volume;
      s.active = true;
      s.idle = 0;
      return true;
    },

    // The body resting on the floor as capsules { a, b, r } (ends and radius, m): cells within
    // reach of one pass blood at PASS_UNDER of the open floor's rate.
    block(i, capsules, reach) {
      const s = state[i];
      s.block.fill(1);
      for (const { a, b, r } of capsules) {
        const R = r + reach, bx = b.x - a.x, by = b.y - a.y, bl = Math.max(bx * bx + by * by, 1e-9);
        const k0 = Math.max(0, Math.floor((Math.min(a.x, b.x) - R - s.x0) / CELL)), k1 = Math.min(GRID - 1, Math.floor((Math.max(a.x, b.x) + R - s.x0) / CELL));
        const j0 = Math.max(0, Math.floor((Math.min(a.y, b.y) - R - s.y0) / CELL)), j1 = Math.min(GRID - 1, Math.floor((Math.max(a.y, b.y) + R - s.y0) / CELL));
        for (let j = j0; j <= j1; j++) {
          for (let k = k0; k <= k1; k++) {
            const px = s.x0 + (k + 0.5) * CELL - a.x, py = s.y0 + (j + 0.5) * CELL - a.y;
            const t = Math.min(1, Math.max(0, (px * bx + py * by) / bl));
            if (Math.hypot(px - t * bx, py - t * by) < R) s.block[j * GRID + k] = PASS_UNDER;
          }
        }
      }
    },

    // Steps, clots and uploads the live pools round-robin until budget ms are spent; a pool
    // catches up on the time it waited, a quarter second at most.
    update(dt, budget) {
      time += dt;
      const t0 = performance.now();
      for (let k = 0; k < cap && performance.now() - t0 < budget; k++) {
        const s = state[cursor], i = cursor;
        cursor = (cursor + 1) % cap;
        if (!s.live) continue;
        const span = Math.min(0.25, time - s.lastStep);
        s.lastStep = time;
        if (s.active) {
          const steps = Math.min(8, Math.ceil(span / MAX_STEP));
          let moving = 0;
          // Steps past the budget are dropped, so under load a pool spreads more slowly.
          for (let m = 0; m < steps && (m === 0 || performance.now() - t0 < budget); m++) moving = Math.max(moving, flow(s, span / steps));
          s.dirty = true;
          // A pool that has stopped spreading and gets no more blood is left to clot.
          s.idle = moving < 2e-8 ? s.idle + span : 0;
          if (s.idle > 3) s.active = false;
        }
        s.clotIn -= span;
        if (s.clotIn <= 0) {
          s.clotIn = 1.5;
          // Thin film clots in about a minute and a half, a pool's deep middle over many minutes.
          forFilm(s, (c) => { if (s.wet[c]) s.clot[c] = Math.min(1, s.clot[c] + 1.5 / (90 * (1 + s.h[c] / 0.0008))); });
          s.dirty = true;
        }
        s.uploadIn -= span;
        if (!s.dirty || s.uploadIn > 0) continue;
        s.uploadIn = 0.15;
        const o = 4 * n * i;
        forFilm(s, (c) => {
          texData[o + 4 * c] = Math.min(255, Math.round((s.h[c] / H_SCALE) * 255));
          texData[o + 4 * c + 1] = Math.round(255 * s.clot[c]);
        });
        tex.addLayerUpdate(i);
        tex.needsUpdate = true;
        s.dirty = false;
        // The film's box and a cell round it, where the noisy edge can reach.
        if (s.i1 < s.i0) continue;
        const w = (s.i1 - s.i0 + 3) * CELL, h = (s.j1 - s.j0 + 3) * CELL;
        mesh.setMatrixAt(i, _m.makeScale(w, h, 1).setPosition(s.x0 + (s.i0 - 1) * CELL + w / 2, s.y0 + (s.j0 - 1) * CELL + h / 2, 0.003));
        mesh.instanceMatrix.needsUpdate = true;
      }
    },

    hide(i) {
      state[i].live = state[i].active = false;
      mesh.setMatrixAt(i, hidden);
      mesh.instanceMatrix.needsUpdate = true;
    },

    // Whether any live pool's film comes within r of (x, y).
    near(x, y, r) {
      for (const s of state) {
        if (!s.live || s.i1 < s.i0) continue;
        if (x > s.x0 + (s.i0 - 1) * CELL - r && x < s.x0 + (s.i1 + 2) * CELL + r && y > s.y0 + (s.j0 - 1) * CELL - r && y < s.y0 + (s.j1 + 2) * CELL + r) return true;
      }
      return false;
    },

    // Film thickness in meters at (x, y) over every live pool.
    depthAt(x, y) {
      let h = 0;
      for (const s of state) {
        if (!s.live) continue;
        const c = cellOf(s, x, y);
        if (c >= 0) h = Math.max(h, s.h[c]);
      }
      return h;
    },

    // Area covered in m^2, volume poured in m^3, whether pool i is still spreading, and how much
    // of the disc out to its farthest wet cell it covers (1 for a round pool).
    stats(i) {
      const s = state[i];
      let wet = 0, cx = 0, cy = 0;
      for (let c = 0; c < n; c++) if (s.h[c] >= WET) { wet++; cx += c % GRID; cy += Math.floor(c / GRID); }
      cx /= wet || 1; cy /= wet || 1;
      let reach = 0.5;
      for (let c = 0; c < n; c++) if (s.h[c] >= WET) reach = Math.max(reach, Math.hypot((c % GRID) - cx, Math.floor(c / GRID) - cy) + 0.5);
      return { area: wet * CELL_AREA, volume: s.volume, spreading: s.active, fill: wet / (Math.PI * reach * reach) };
    },
    center: (i) => [state[i].x0 + EXTENT / 2, state[i].y0 + EXTENT / 2],
  };
}

// Wound ballistics on the render side: wounds on the zombies' skinned bodies (src/wounds.js),
// pooled blood and debris particles, splats on the ground and walls, growing pools under bodies
// that lie still, bullet marks on props, and the gun's flash and tracers.
import * as THREE from 'three';
import { MeshStandardNodeMaterial } from 'three/webgpu';
import { texture, uv, attribute, vec3 } from 'three/tsl';
import { SF } from './core.js';
import { Mist } from './mist.js';
import { createPools } from './pools.js';

const GRAVITY = 9.81;
const DROP_CAP = 2500;
const MIST_CAP = 6000;
const SPLAT_CAP = 1500;
const HOLE_CAP = 300;
const POOLS_PER_ZOMBIE = 3;
// An adult's blood volume, m^3.
const BLOOD_VOLUME = 0.005;
// Main-thread milliseconds per frame for spreading pools.
const POOL_BUDGET = 0.2;
// Main-thread milliseconds per frame the effects aim to stay within: painting and stamping shrink
// or wait a frame once the rest has used this up. Pools keep their own budget, since a pool that
// loses steps spreads more slowly than the blood would.
const FRAME_BUDGET = 1.5;
const DEAD = 4;
// Blood in m^3 a body must have shed where it lies before it starts a pool there.
const NEW_POOL = 0.000005;
const TRACER_CAP = 12;
const MUZZLE = new THREE.Vector3(0.17, -0.17, -0.5);
const BLOOD_FLAG = 1;
// Drops let go by blood that ran over the body and gathered at a low point, not by a wound.
const HANGING_FLAG = 2;

const FRESH = new THREE.Color(0.3, 0.012, 0.01);
const DARK = new THREE.Color(0.12, 0.008, 0.006);
const MIST = new THREE.Color(0.3, 0.028, 0.024);
const DUST = new THREE.Color(0.42, 0.4, 0.37);
const CHIP = new THREE.Color(0.2, 0.19, 0.18);

const rand = (a, b) => a + Math.random() * (b - a);
const Z = new THREE.Vector3(0, 0, 1);
const _v = new THREE.Vector3(), _w = new THREE.Vector3(), _u = new THREE.Vector3();
const _s = new THREE.Vector3(), _m = new THREE.Matrix4(), _c = new THREE.Color();

function spriteTexture(size, draw) {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  draw(canvas.getContext('2d'), size / 2);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

// A lobed blob: the main body of a drop or pool, with satellite droplets when spattered.
function blobPath(g, cx, cy, r, lobes, jag) {
  g.beginPath();
  const n = 28, phase = Math.random() * 6.28;
  for (let k = 0; k <= n; k++) {
    const t = (k / n) * 2 * Math.PI;
    const rr = r * (1 + jag * Math.sin(lobes * t + phase) * 0.5 + jag * (Math.random() - 0.5) * 0.4);
    g.lineTo(cx + rr * Math.cos(t), cy + rr * Math.sin(t));
  }
  g.fill();
}

// Ground and wall spatter, 4x4 tiles of 128 px with the direction of travel along +x:
// row 0, near-vertical drops, round with a crown of satellites; row 1, oblique drops, oval with
// a tail and spines thrown ahead; row 2, grazing drops, long streaks ending in a bead; row 3,
// fine mist settling as scattered specks.
export const SPLAT_ROWS = { round: 0, oval: 1, streak: 2, specks: 3 };
const splatAtlas = () => spriteTexture(512, (g) => {
  g.fillStyle = '#fff';
  const T = 128;
  for (let col = 0; col < 4; col++) {
    for (let row = 0; row < 4; row++) {
      g.save();
      g.beginPath();
      g.rect(col * T, row * T, T, T);
      g.clip();
      const cx = col * T + T / 2, cy = row * T + T / 2;
      if (row === 0) {
        blobPath(g, cx, cy, T * rand(0.2, 0.26), 9, 0.22);
        for (let k = 0, n = 10 + Math.floor(Math.random() * 10); k < n; k++) {
          const t = Math.random() * 6.28, d = T * rand(0.3, 0.46);
          g.beginPath();
          g.arc(cx + d * Math.cos(t), cy + d * Math.sin(t), rand(0.8, 3), 0, 6.28);
          g.fill();
        }
      } else if (row === 1) {
        g.save();
        g.translate(cx - T * 0.12, cy);
        g.scale(1.7, 1);
        blobPath(g, 0, 0, T * 0.15, 7, 0.15);
        g.restore();
        // A tail of shed blood beyond the body, and spines thrown ahead.
        g.beginPath();
        g.ellipse(cx + T * 0.2, cy, T * 0.12, T * 0.05, 0, 0, 6.28);
        g.fill();
        for (let k = 0; k < 7; k++) {
          const a = rand(-0.6, 0.6), d = T * rand(0.3, 0.46);
          g.beginPath();
          g.arc(cx + d * Math.cos(a), cy + d * Math.sin(a), rand(0.8, 2.4), 0, 6.28);
          g.fill();
        }
      } else if (row === 2) {
        // A teardrop: wide where the drop struck, narrowing to a tail, with a bead thrown off it.
        g.beginPath();
        g.moveTo(cx - T * 0.3, cy);
        g.bezierCurveTo(cx - T * 0.3, cy - T * 0.13, cx, cy - T * 0.1, cx + T * 0.22, cy - T * 0.015);
        g.lineTo(cx + T * 0.22, cy + T * 0.015);
        g.bezierCurveTo(cx, cy + T * 0.1, cx - T * 0.3, cy + T * 0.13, cx - T * 0.3, cy);
        g.fill();
        g.beginPath();
        g.ellipse(cx + T * 0.32, cy, T * 0.04, T * 0.028, 0, 0, 6.28);
        g.fill();
        for (let k = 0; k < 4; k++) {
          g.beginPath();
          g.arc(cx + T * rand(0.38, 0.47), cy + T * rand(-0.07, 0.07), rand(0.8, 2), 0, 6.28);
          g.fill();
        }
      } else {
        for (let k = 0, n = 25 + Math.floor(Math.random() * 20); k < n; k++) {
          const t = Math.random() * 6.28, d = T * 0.45 * Math.sqrt(Math.random());
          g.beginPath();
          g.arc(cx + d * Math.cos(t), cy + d * Math.sin(t), rand(0.8, 2.6) * (1 - d / T), 0, 6.28);
          g.fill();
        }
      }
      g.restore();
    }
  }
});

const holeTexture = () => spriteTexture(64, (g, r) => {
  const grad = g.createRadialGradient(r, r, 0, r, r, r);
  grad.addColorStop(0, 'rgba(8,8,8,1)');
  grad.addColorStop(0.22, 'rgba(14,13,12,1)');
  grad.addColorStop(0.32, 'rgba(70,66,60,0.9)');
  grad.addColorStop(0.75, 'rgba(90,86,80,0.35)');
  grad.addColorStop(1, 'rgba(90,86,80,0)');
  g.fillStyle = grad;
  g.fillRect(0, 0, 2 * r, 2 * r);
});

const flashTexture = () => spriteTexture(128, (g, r) => {
  const grad = g.createRadialGradient(r, r, 0, r, r, r);
  grad.addColorStop(0, 'rgba(255,250,220,1)');
  grad.addColorStop(0.2, 'rgba(255,200,110,0.9)');
  grad.addColorStop(1, 'rgba(255,120,30,0)');
  g.fillStyle = grad;
  for (let k = 0; k < 5; k++) {
    g.beginPath();
    const t = (k / 5) * 6.28 + Math.random();
    g.moveTo(r + 0.15 * r * Math.cos(t + 1.57), r + 0.15 * r * Math.sin(t + 1.57));
    g.lineTo(r + r * Math.cos(t), r + r * Math.sin(t));
    g.lineTo(r + 0.15 * r * Math.cos(t - 1.57), r + 0.15 * r * Math.sin(t - 1.57));
    g.fill();
  }
  g.beginPath();
  g.arc(r, r, 0.45 * r, 0, 6.28);
  g.fill();
});

// Fixed-capacity particles kept packed in [0, n): a dead one is swapped with the last, so nothing
// is allocated per shot. A full layer recycles its oldest slots.
class Particles {
  constructor(scene, cap, geometry, material) {
    this.cap = cap;
    this.n = 0;
    this.evict = 0;
    this.p = new Float32Array(3 * cap);
    this.v = new Float32Array(3 * cap);
    this.size = new Float32Array(cap);
    this.age = new Float32Array(cap);
    this.life = new Float32Array(cap);
    this.drag = new Float32Array(cap);
    this.grav = new Float32Array(cap);
    this.grow = new Float32Array(cap);
    this.flags = new Uint8Array(cap);
    this.mesh = new THREE.InstancedMesh(geometry, material, cap);
    this.mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.mesh.setColorAt(0, _c.setRGB(1, 1, 1));
    this.mesh.instanceColor.setUsage(THREE.DynamicDrawUsage);
    this.mesh.frustumCulled = false;
    this.mesh.count = 0;
    scene.add(this.mesh);
  }

  spawn(p, v, size, life, color, drag, grav, grow, flags) {
    const i = this.n < this.cap ? this.n++ : this.evict++ % this.cap;
    p.toArray(this.p, 3 * i);
    v.toArray(this.v, 3 * i);
    this.size[i] = size;
    this.age[i] = 0;
    this.life[i] = life;
    this.drag[i] = drag;
    this.grav[i] = grav;
    this.grow[i] = grow;
    this.flags[i] = flags;
    color.toArray(this.mesh.instanceColor.array, 3 * i);
  }

  kill(i) {
    const j = --this.n;
    if (i === j) return;
    this.p.copyWithin(3 * i, 3 * j, 3 * j + 3);
    this.v.copyWithin(3 * i, 3 * j, 3 * j + 3);
    this.size[i] = this.size[j];
    this.age[i] = this.age[j];
    this.life[i] = this.life[j];
    this.drag[i] = this.drag[j];
    this.grav[i] = this.grav[j];
    this.grow[i] = this.grow[j];
    this.flags[i] = this.flags[j];
    this.mesh.instanceColor.array.copyWithin(3 * i, 3 * j, 3 * j + 3);
  }

  update(dt, land) {
    const { p, v } = this;
    for (let i = 0; i < this.n;) {
      this.age[i] += dt;
      if (this.age[i] >= this.life[i]) { this.kill(i); continue; }
      const damp = Math.exp(-this.drag[i] * dt);
      v[3 * i] *= damp;
      v[3 * i + 1] *= damp;
      v[3 * i + 2] = v[3 * i + 2] * damp - this.grav[i] * dt;
      for (let k = 0; k < 3; k++) p[3 * i + k] += v[3 * i + k] * dt;
      if (land && land(this, i)) { this.kill(i); continue; }
      // The instance matrix written directly: the drop's long axis along its velocity, any roll.
      const vx = v[3 * i], vy = v[3 * i + 1], vz = v[3 * i + 2], speed = Math.hypot(vx, vy, vz);
      let dx = 0, dy = 0, dz = 1;
      if (speed > 1e-4) { dx = vx / speed; dy = vy / speed; dz = vz / speed; }
      let ax, ay, az;
      if (Math.abs(dz) < 0.9) { const l = Math.hypot(dx, dy); ax = dy / l; ay = -dx / l; az = 0; }
      else { const l = Math.hypot(dy, dz); ax = 0; ay = dz / l; az = -dy / l; }
      const bx = dy * az - dz * ay, by = dz * ax - dx * az, bz = dx * ay - dy * ax;
      const s = this.size[i];
      // Flying blood reads as fine streaks, the distance a drop covers in a frame or so.
      const blood = this.flags[i] & BLOOD_FLAG, across = blood ? 0.6 * s : s;
      const along = blood ? s + Math.min(0.05, 0.008 * speed) : s * Math.min(4, 1 + 0.05 * speed);
      const e = this.mesh.instanceMatrix.array, o = 16 * i;
      e[o] = ax * across; e[o + 1] = ay * across; e[o + 2] = az * across; e[o + 3] = 0;
      e[o + 4] = bx * across; e[o + 5] = by * across; e[o + 6] = bz * across; e[o + 7] = 0;
      e[o + 8] = dx * along; e[o + 9] = dy * along; e[o + 10] = dz * along; e[o + 11] = 0;
      e[o + 12] = p[3 * i]; e[o + 13] = p[3 * i + 1]; e[o + 14] = p[3 * i + 2]; e[o + 15] = 1;
      i++;
    }
    this.mesh.count = this.n;
    this.mesh.instanceMatrix.needsUpdate = true;
    this.mesh.instanceColor.needsUpdate = true;
  }
}

// Flat world-space decals (splats, holes, pools) in a ring: the oldest is overwritten when full.
class Marks {
  constructor(scene, cap, material, tiled = false) {
    this.cap = cap;
    this.next = 0;
    const geometry = new THREE.PlaneGeometry(1, 1);
    if (tiled) geometry.setAttribute('tile', (this.tile = new THREE.InstancedBufferAttribute(new Float32Array(2 * cap), 2)));
    this.mesh = new THREE.InstancedMesh(geometry, material, cap);
    this.mesh.setColorAt(0, _c.setRGB(1, 1, 1));
    this.mesh.count = 0;
    this.mesh.frustumCulled = false;
    this.mesh.receiveShadow = true;
    scene.add(this.mesh);
  }

  add(pos, normal, along, sx, sy, color, row = 0) {
    const i = this.next;
    this.next = (this.next + 1) % this.cap;
    this.put(i, pos, normal, along, sx, sy, color);
    if (this.tile) {
      this.tile.setXY(i, Math.floor(Math.random() * 4), row);
      this.tile.needsUpdate = true;
    }
    return i;
  }

  put(i, pos, normal, along, sx, sy, color) {
    _u.copy(along).addScaledVector(normal, -along.dot(normal));
    if (_u.lengthSq() < 1e-8) _u.set(1, 0, 0).addScaledVector(normal, -normal.x);
    if (_u.lengthSq() < 1e-8) _u.set(0, 1, 0);
    _u.normalize();
    _w.crossVectors(normal, _u);
    _m.makeBasis(_u, _w, normal).scale(_s.set(sx, sy, 1)).setPosition(pos);
    this.mesh.setMatrixAt(i, _m);
    this.mesh.setColorAt(i, color);
    this.mesh.count = Math.max(this.mesh.count, i + 1);
    this.mesh.instanceMatrix.needsUpdate = true;
    this.mesh.instanceColor.needsUpdate = true;
  }
}

// A canvas texture over one segment's UVs. Wounds are drawn in meters on the surface: the canvas
// transform maps a tangent frame at the wound to pixels, from the UV Jacobian of the struck face.
class Skin {
  constructor(mesh, tu, tv) {
    const res = (t) => THREE.MathUtils.clamp(THREE.MathUtils.ceilPowerOfTwo(Math.ceil(t / 0.003)), 32, 256);
    this.canvas = document.createElement('canvas');
    this.canvas.width = res(tu);
    this.canvas.height = res(tv);
    this.g = this.canvas.getContext('2d');
    this.base = mesh.userData.baseColor;
    this.tex = new THREE.CanvasTexture(this.canvas);
    this.tex.colorSpace = THREE.SRGBColorSpace;
    this.tex.wrapS = THREE.RepeatWrapping;
    this.clear();
    mesh.material.map = this.tex;
    mesh.material.color.set(1, 1, 1);
    mesh.material.needsUpdate = true;
  }

  clear() {
    this.g.setTransform(1, 0, 0, 1, 0, 0);
    this.g.fillStyle = `#${this.base.getHexString(THREE.SRGBColorSpace)}`;
    this.g.fillRect(0, 0, this.canvas.width, this.canvas.height);
    this.tex.needsUpdate = true;
  }

  // Draws fn in the wound's metric frame three times so marks wrap across the U seam.
  paint(frame, fn) {
    const W = this.canvas.width;
    for (const shift of [-W, 0, W]) {
      this.g.setTransform(frame.a, frame.b, frame.c, frame.d, frame.x + shift, frame.y);
      fn(this.g);
    }
    this.tex.needsUpdate = true;
  }
}

// Tangent frame of a raycast hit in mesh-local space and its map to canvas pixels.
function surfaceFrame(hit) {
  const geo = hit.object.geometry, pos = geo.attributes.position, uv = geo.attributes.uv;
  const { a, b, c } = hit.face;
  const pa = new THREE.Vector3().fromBufferAttribute(pos, a);
  const e1 = new THREE.Vector3().fromBufferAttribute(pos, b).sub(pa);
  const e2 = new THREE.Vector3().fromBufferAttribute(pos, c).sub(pa);
  const ua = new THREE.Vector2().fromBufferAttribute(uv, a);
  const d1 = new THREE.Vector2().fromBufferAttribute(uv, b).sub(ua);
  const d2 = new THREE.Vector2().fromBufferAttribute(uv, c).sub(ua);
  const det = d1.x * d2.y - d2.x * d1.y;
  if (Math.abs(det) < 1e-10) return null;
  const tu = e1.clone().multiplyScalar(d2.y).addScaledVector(e2, -d1.y).divideScalar(det);
  const tv = e2.clone().multiplyScalar(d1.x).addScaledVector(e1, -d2.x).divideScalar(det);
  const n = hit.face.normal.clone();
  const t1 = tu.clone().addScaledVector(n, -tu.dot(n)).normalize();
  const t2 = new THREE.Vector3().crossVectors(n, t1);
  return { tu, tv, n, t1, t2, uv: hit.uv.clone() };
}

function pixelFrame(sf, skin) {
  const W = skin.canvas.width, H = skin.canvas.height;
  const { tu, tv } = sf;
  const g00 = tu.dot(tu), g01 = tu.dot(tv), g11 = tv.dot(tv), det = g00 * g11 - g01 * g01;
  const pix = (t) => {
    const ru = tu.dot(t), rv = tv.dot(t);
    return [W * (g11 * ru - g01 * rv) / det, -H * (g00 * rv - g01 * ru) / det];
  };
  const [a, b] = pix(sf.t1), [c, d] = pix(sf.t2);
  return { a, b, c, d, x: sf.uv.x * W, y: (1 - sf.uv.y) * H };
}

const holeMark = (r) => (g) => {
  g.fillStyle = 'rgba(30,22,14,0.7)';
  g.beginPath();
  g.arc(0, 0, 2 * r, 0, 6.28);
  g.fill();
  g.fillStyle = '#0a0806';
  g.beginPath();
  g.arc(0, 0, r, 0, 6.28);
  g.fill();
};

export function createGore({ scene, camera, meshes, geomInfo, infoStride, nzombie, wounds, bodies }) {
  const byBody = new Map(), radiusOfBody = new Map();
  const boxes = [];
  const white = new THREE.DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1);
  white.colorSpace = THREE.SRGBColorSpace;
  white.needsUpdate = true;
  meshes.forEach((mesh, g) => {
    if (!mesh) return;
    const o = infoStride * g, body = geomInfo[o + 8];
    if (!radiusOfBody.has(body)) radiusOfBody.set(body, geomInfo[o + 1]);
    if (geomInfo[o + 9] === 1) return;
    if (!byBody.has(body)) byBody.set(body, []);
    byBody.get(body).push(mesh);
    mesh.userData.baseColor = mesh.material.color.clone();
    mesh.userData.radius = geomInfo[o + 1];
    // Props sample a map from the start, so the first bullet mark swaps a texture instead of
    // compiling a new shader mid-fight.
    if (body !== 0) mesh.material.map = white;
    // Every flying drop is tested against every box every frame, so each box keeps its world
    // bounds and inverse turn, taken once a frame.
    if (body === 0 && geomInfo[o] === 6) {
      const half = new THREE.Vector3(geomInfo[o + 1], geomInfo[o + 2], geomInfo[o + 3]);
      boxes.push({ mesh, half, inverse: new THREE.Quaternion(), reach: new THREE.Vector3() });
    }
  });

  const drops = new Particles(scene, DROP_CAP, new THREE.IcosahedronGeometry(1, 0),
    new THREE.MeshStandardMaterial({ roughness: 0.25 }));
  const mist = new Mist(scene, MIST_CAP);
  const splatMat = new MeshStandardNodeMaterial({ roughness: 0.3, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 });
  {
    const atlas = texture(splatAtlas(), uv().add(attribute('tile', 'vec2')).mul(0.25));
    splatMat.colorNode = vec3(1);
    splatMat.opacityNode = atlas.a;
    splatMat.alphaTest = 0.5;
  }
  const splats = new Marks(scene, SPLAT_CAP, splatMat, true);
  const holes = new Marks(scene, HOLE_CAP, new THREE.MeshStandardMaterial({
    map: holeTexture(), transparent: true, depthWrite: false, roughness: 0.9, polygonOffset: true, polygonOffsetFactor: -3, polygonOffsetUnits: -3,
  }));
  const pools = createPools(scene, Math.max(1, nzombie * POOLS_PER_ZOMBIE));
  const torsoBone = bodies.segments.indexOf('torso');
  wounds.setFloor((x, y) => pools.depthAt(x, y), (x, y, r) => pools.near(x, y, r));
  let simTime = 0;

  const skins = new Map();
  const poolState = Array.from({ length: nzombie }, () => ({
    k: 0, slot: -1, center: new THREE.Vector3(), born: 0, lost: -1, blockIn: 0, held: 0, shed: 0, dead: false,
    at: new THREE.Vector3(1e9, 0, 0), wounds: 0, cover: null, outs: [], shares: [],
  }));
  // The wounds each zombie bleeds from onto the floor, with their share of the flow.
  const sources = Array.from({ length: nzombie }, () => new Map());

  const viewmodel = new THREE.Group();
  camera.add(viewmodel);
  const flash = new THREE.Mesh(new THREE.PlaneGeometry(1, 1),
    new THREE.MeshBasicMaterial({ map: flashTexture(), transparent: true, depthWrite: false, blending: THREE.AdditiveBlending }));
  flash.position.copy(MUZZLE);
  flash.visible = false;
  viewmodel.add(flash);
  const flashLight = new THREE.PointLight(0xffb060, 0, 8, 2);
  flashLight.position.copy(MUZZLE);
  viewmodel.add(flashLight);
  let flashLeft = 0;

  const tracerMat = new THREE.MeshBasicMaterial({ color: 0xffd28a, transparent: true, opacity: 0.85, depthWrite: false, blending: THREE.AdditiveBlending });
  const tracers = Array.from({ length: TRACER_CAP }, () => {
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1).translate(0, 0, -0.5), tracerMat);
    mesh.visible = false;
    scene.add(mesh);
    return { mesh, from: new THREE.Vector3(), dir: new THREE.Vector3(), dist: 0, head: 0 };
  });
  let nextTracer = 0;

  const raycaster = new THREE.Raycaster();
  // impacts: splats by impact angle, in 15 degree bins from grazing to straight down.
  const stats = { updateMs: 0, shotMs: 0, wounds: 0, splats: 0, holes: 0, parts: {}, impacts: [0, 0, 0, 0, 0, 0] };

  function skinFor(mesh, sf) {
    let skin = skins.get(mesh);
    if (!skin) {
      skin = new Skin(mesh, sf.tu.length(), sf.tv.length());
      skins.set(mesh, skin);
    }
    return skin;
  }

  function cone(out, dir, spread) {
    out.set(dir.x + spread * (Math.random() * 2 - 1), dir.y + spread * (Math.random() * 2 - 1), dir.z + spread * (Math.random() * 2 - 1));
    return out.normalize();
  }

  const _p = new THREE.Vector3(), _d = new THREE.Vector3(), _n = new THREE.Vector3();
  function spray(point, dir, { n, speed, spread, size, mistN = 0, mistSize = 0.08, mistSpeed = 2 }) {
    for (let k = 0; k < n; k++) {
      cone(_d, dir, spread).multiplyScalar(rand(speed[0], speed[1]));
      _c.copy(FRESH).lerp(DARK, Math.random());
      // Mostly fine drops and a few large ones, as a spray breaks up.
      drops.spawn(point, _d, size[0] + (size[1] - size[0]) * Math.random() ** 2, 4, _c, 0.6, GRAVITY, 0, BLOOD_FLAG);
    }
    // A fine aerosol: mostly droplets of a centimeter or so that hang dense for a moment, among a
    // few soft puffs that fill the cloud in. Strong drag keeps it near the wound however fast it
    // left, so it reads at a distance without throwing blood further than it goes.
    for (let k = 0; k < mistN; k++) {
      const fine = Math.random() < 0.75;
      cone(_d, dir, spread * 1.6).multiplyScalar(rand(0.2, 1) * mistSpeed);
      _c.copy(MIST).multiplyScalar(rand(0.6, 1.3));
      const size = (fine ? rand(0.3, 0.6) : rand(1, 2)) * mistSize;
      mist.spawn(point, _d, size, rand(0.25, 0.7), _c, fine ? 7 : 10, 0.3, fine ? 0.8 : 2.5, fine ? 0.8 : 0.3);
    }
  }

  // A round through a zombie: entry wound and back-spatter, then, unless a pellet stops in a
  // thick segment, the exit wound and the forward spray.
  const _o = new THREE.Vector3();
  function fleshHit(s, origin, dir, weapon) {
    const z = s.zombie, head = s.limb === 0, pellet = weapon === 'shotgun';
    const entry = wounds.entry(z, s.body, origin, dir, _p.set(...s.point));
    if (!entry) return null;
    const at = wounds.point(z, entry, new THREE.Vector3());
    sources[z].set(wounds.add(z, entry, 'entry', dir), 0.6);
    stats.wounds++;
    _n.copy(dir).negate();
    spray(at, _n, pellet
      ? { n: 5, speed: [0.8, 2.5], spread: 0.4, size: [0.002, 0.005], mistN: 14, mistSize: 0.035, mistSpeed: 1.2 }
      : { n: 30, speed: [1.5, 5], spread: 0.3, size: [0.002, 0.006], mistN: 160, mistSize: 0.07, mistSpeed: 2.5 });
    if (pellet && segmentRadius(s.body) >= 0.05 && !head) return at;
    const exit = wounds.exit(z, entry, origin, dir);
    if (!exit) return at;
    const out = wounds.point(z, exit, _o);
    if (out.distanceTo(at) < 0.01) return at;
    sources[z].set(wounds.add(z, exit, head ? 'head' : 'exit', dir), 1);
    stats.wounds++;
    spray(out, dir, head
      ? { n: 90, speed: [3, 11], spread: 0.45, size: [0.004, 0.014], mistN: 500, mistSize: 0.06, mistSpeed: 6 }
      : pellet ? { n: 18, speed: [3, 8], spread: 0.35, size: [0.0015, 0.007], mistN: 50, mistSize: 0.035, mistSpeed: 3.5 }
        : { n: 110, speed: [3, 10], spread: 0.3, size: [0.0015, 0.009], mistN: 280, mistSize: 0.05, mistSpeed: 5 });
    return at;
  }

  const segmentRadius = (body) => radiusOfBody.get(body) ?? 0.1;
  function surfaceHit(entry, dir, isStatic) {
    _n.copy(entry.face.normal).transformDirection(entry.object.matrixWorld);
    if (isStatic) {
      holes.add(_p.copy(entry.point).addScaledVector(_n, 0.003), _n, _w.set(Math.random() - 0.5, Math.random() - 0.5, Math.random() - 0.5),
        0.07, 0.07, _c.setRGB(1, 1, 1));
      stats.holes++;
    } else {
      const sf = surfaceFrame(entry);
      if (sf) {
        const skin = skinFor(entry.object, sf);
        skin.paint(pixelFrame(sf, skin), holeMark(0.006));
      }
    }
    _w.copy(dir).reflect(_n).lerp(_n, 0.5).normalize();
    for (let k = 0; k < 12; k++) {
      cone(_d, _w, 0.7).multiplyScalar(rand(0.6, 3));
      mist.spawn(entry.point, _d, rand(0.06, 0.13), rand(0.5, 1.1), _c.copy(DUST).multiplyScalar(rand(0.8, 1.3)), 5, -0.2, 2.5, 0.5);
    }
    for (let k = 0; k < 5; k++) {
      cone(_d, _w, 0.6).multiplyScalar(rand(1.5, 4));
      drops.spawn(entry.point, _d, rand(0.004, 0.01), 2, CHIP, 0.3, GRAVITY, 0, 0);
    }
  }

  function tracer(from, to) {
    const t = tracers[nextTracer++ % TRACER_CAP];
    t.from.copy(from);
    t.dir.subVectors(to, from);
    t.dist = t.dir.length();
    t.dir.divideScalar(t.dist);
    t.head = 0;
    t.mesh.visible = true;
  }

  const SPLAT_UP = new THREE.Vector3(0, 0, 1);
  // A drop of diameter 2 size striking a surface with normal n at velocity v: the stain's
  // length over width is 1 / sin(impact angle), plus a tail that grows with the speed along the
  // surface as the drop skids, and fast drops throw satellites. The tile's +x, where tails and
  // spines point, is laid along the drop's travel.
  function splat(p, n, v, size, color) {
    const speed = v.length(), into = Math.max(1e-3, -v.dot(n)) / Math.max(speed, 1e-3);
    const skid = speed * Math.sqrt(1 - Math.min(1, into * into));
    const elong = Math.min(6, 1 / into + 0.12 * skid);
    stats.impacts[Math.min(5, Math.floor(Math.asin(Math.min(1, into)) / (Math.PI / 12)))]++;
    // Round below a length of 1.15 (landing steeper than about 60 degrees), streaked beyond 2.
    const shape = elong < 1.15 ? SPLAT_ROWS.round : elong < 2 ? SPLAT_ROWS.oval : SPLAT_ROWS.streak;
    const row = size < 0.0016 && shape === SPLAT_ROWS.round && speed >= 3 ? SPLAT_ROWS.specks : shape;
    // Stains spread to a few times the drop and more for faster ones.
    const w = size * (4 + 0.6 * Math.min(speed, 6)) * (row === SPLAT_ROWS.round ? 1.6 : 1.4);
    splats.add(p, n, v, w * (row === SPLAT_ROWS.round ? 1 : Math.min(3.2, 0.9 * elong)), w, color, row);
    stats.splats++;
  }
  function land(layer, i) {
    if (!(layer.flags[i] & BLOOD_FLAG)) return layer.p[3 * i + 2] < 0;
    _p.fromArray(layer.p, 3 * i);
    _d.fromArray(layer.v, 3 * i);
    const size = layer.size[i], speed = _d.length();
    _c.fromArray(layer.mesh.instanceColor.array, 3 * i).multiplyScalar(0.8);
    if (_p.z <= 0.004) {
      _p.z = 0.004;
      splat(_p, SPLAT_UP, _d, size, _c);
      return true;
    }
    for (const b of boxes) {
      _v.copy(_p).sub(b.mesh.position);
      if (Math.abs(_v.x) > b.reach.x || Math.abs(_v.y) > b.reach.y || Math.abs(_v.z) > b.reach.z) continue;
      _v.applyQuaternion(b.inverse);
      if (Math.abs(_v.x) > b.half.x || Math.abs(_v.y) > b.half.y || Math.abs(_v.z) > b.half.z) continue;
      const pen = [b.half.x - Math.abs(_v.x), b.half.y - Math.abs(_v.y), b.half.z - Math.abs(_v.z)];
      const axis = pen.indexOf(Math.min(...pen));
      _n.set(0, 0, 0).setComponent(axis, Math.sign(_v.getComponent(axis)));
      _v.setComponent(axis, _n.getComponent(axis) * b.half.getComponent(axis));
      _v.applyQuaternion(b.mesh.quaternion).add(b.mesh.position);
      _n.applyQuaternion(b.mesh.quaternion);
      _v.addScaledVector(_n, 0.004);
      splat(_v, _n, _d, size, _c);
      return true;
    }
    return false;
  }

  // Drips fall from where each bleeding wound is now on the skinned body.
  function updateDrips(dt) {
    for (const w of wounds.wounds) {
      if (!w.active) continue;
      // Accumulated so the drip rate does not depend on the frame rate.
      w.drip = (w.drip ?? 0) + w.bleed * 2.5 * dt * rand(0.5, 1.5);
      for (; w.drip >= 1; w.drip--) {
        wounds.worldPoint(w, _p);
        wounds.worldNormal(w, _n).multiplyScalar(rand(0.05, 0.25));
        _c.copy(FRESH).lerp(DARK, Math.random() * 0.5);
        drops.spawn(_p, _n, rand(0.003, 0.006), 4, _c, 0.6, GRAVITY, 0, BLOOD_FLAG);
      }
    }
    for (const d of wounds.dripSources) {
      if (!d.active) continue;
      d.drip += d.rate * dt * rand(0.5, 1.5);
      for (; d.drip >= 1; d.drip--) {
        wounds.dripPoint(d, _p);
        _c.copy(FRESH).lerp(DARK, Math.random() * 0.5);
        drops.spawn(_p, _n.set(0, 0, -0.05), rand(0.0025, 0.0045), 4, _c, 0.6, GRAVITY, 0, BLOOD_FLAG | HANGING_FLAG);
      }
    }
  }

  // The parts of zombie z resting on the floor, as capsules, and how far the floor at (x, y) is
  // inside the nearest edge of the one it is deepest under (0 or less when under none).
  const UNDER = 0.015;
  function coverOf(z) {
    const capsules = [...new Set(bodies.zombies[z].boneGeom)].filter((g) => g >= 0 && meshes[g]).map((g) => {
      const m = meshes[g], o = infoStride * g, r = geomInfo[o + 1], half = geomInfo[o] === 3 ? geomInfo[o + 2] : 0;
      const a = new THREE.Vector3(0, 0, half).applyQuaternion(m.quaternion);
      return { a: m.position.clone().add(a), b: m.position.clone().sub(a), r };
    }).filter((c) => Math.min(c.a.z, c.b.z) - c.r < 0.04);
    const depth = (x, y) => capsules.reduce((m, { a, b, r }) => {
      const bx = b.x - a.x, by = b.y - a.y, px = x - a.x, py = y - a.y;
      const t = Math.min(1, Math.max(0, (px * bx + py * by) / Math.max(bx * bx + by * by, 1e-9)));
      return Math.max(m, r + UNDER - Math.hypot(px - t * bx, py - t * by));
    }, 0);
    return { capsules, depth };
  }

  // Where blood from a wound at p with outward normal n reaches the floor: straight below when
  // the wound faces sideways or down, else off the body's sides, found by walking out from under it.
  const _ro = new THREE.Vector3(), _side = new THREE.Vector3();
  function runoff(cover, p, n, out) {
    _side.set(n.x, n.y, 0);
    const dirs = _side.length() > 0.35 ? [_side.normalize().clone()] : [new THREE.Vector3(-n.y, n.x, 0).normalize(), new THREE.Vector3(n.y, -n.x, 0).normalize()];
    if (dirs[0].lengthSq() < 0.5) dirs.splice(0, dirs.length, new THREE.Vector3(1, 0, 0));
    for (const d of dirs) {
      _ro.set(p.x, p.y, 0);
      // No edge is nearer than the depth, so the walk can stride that far without passing one.
      for (let gone = 0, h = cover.depth(_ro.x, _ro.y); gone < 0.5 && h > 0; h = cover.depth(_ro.x, _ro.y)) {
        _ro.addScaledVector(d, Math.max(0.02, h));
        gone += Math.max(0.02, h);
      }
      out.push(_ro.clone());
    }
  }

  // Blood the core says zombie z has lost since the last frame reaches the floor while it lies
  // still, and is poured into its pool where it runs off the body; the pool spreads on its own.
  const _p2 = new THREE.Vector3(), _n2 = new THREE.Vector3();
  const POUR_PER_FRAME = 1;
  let pourFrom = 0;
  function updatePools(dt, zombieState, stride) {
    let pours = 0;
    for (let k = 0; k < nzombie; k++) {
      const z = (pourFrom + k) % nzombie;
      const o = stride * z, lost = zombieState[o + SF.blood], ps = poolState[z];
      const d = ps.lost < 0 || lost < ps.lost ? 0 : (lost - ps.lost) * BLOOD_VOLUME;
      ps.lost = lost;
      if (zombieState[o + SF.height] > 0.5 || zombieState[o + SF.speed] > 0.6 || !sources[z].size) continue;
      ps.held += d;
      ps.shed += d;
      const dead = zombieState[o + SF.brain] === DEAD;
      if ((ps.blockIn -= dt) > 0) continue;
      ps.blockIn = 0.5;
      // Where the blood runs off the body is worked out again only once the body has moved or
      // been wounded since, for at most POUR_PER_FRAME zombies a frame.
      _p2.set(zombieState[o + SF.x], zombieState[o + SF.y], 0);
      const moved = ps.at.distanceTo(_p2) > 0.02 || ps.wounds !== sources[z].size || ps.dead !== dead;
      if (moved || ps.slot < 0) {
        if (pours >= POUR_PER_FRAME) continue;
        pours++;
        pourFrom = (z + 1) % nzombie;
        ps.at.copy(_p2);
        ps.wounds = sources[z].size;
        ps.dead = dead;
        ps.cover = coverOf(z);
        ps.outs.length = ps.shares.length = 0;
        // A dead body drains only by the weight of the blood above a wound, as the core has it, so
        // its blood leaves by the wounds lying below the chest, the lowest most.
        const chest = meshes[bodies.zombies[z].boneGeom[torsoBone]]?.position.z ?? 0;
        let below = 0;
        for (const [w] of sources[z]) if (w.z === z) below += Math.max(0, chest - wounds.worldPoint(w, _p2).z);
        for (const [w, share] of sources[z]) {
          if (w.z !== z) { sources[z].delete(w); continue; }
          wounds.worldPoint(w, _p2);
          const weight = dead && below > 0 ? Math.max(0, chest - _p2.z) : share;
          if (weight <= 0) continue;
          const before = ps.outs.length;
          runoff(ps.cover, _p2, wounds.worldNormal(w, _n2), ps.outs);
          for (let k = before; k < ps.outs.length; k++) ps.shares.push(weight / (ps.outs.length - before));
        }
      }
      if (!ps.outs.length) continue;
      // A body that has moved off its pool starts a new one once it has bled a little there.
      if (ps.slot < 0 || ps.center.distanceTo(ps.at) > 0.5) {
        if (ps.held < NEW_POOL) continue;
        const mid = ps.outs.reduce((acc, q) => acc.add(q), new THREE.Vector3()).divideScalar(ps.outs.length);
        ps.slot = z * POOLS_PER_ZOMBIE + (ps.k++ % POOLS_PER_ZOMBIE);
        ps.shed = ps.held;
        ps.center.copy(ps.at);
        ps.born = simTime;
        pools.start(ps.slot, mid.x, mid.y, simTime);
        pools.block(ps.slot, ps.cover.capsules, UNDER);
      } else if (moved) pools.block(ps.slot, ps.cover.capsules, UNDER);
      const total = ps.shares.reduce((a, b) => a + b, 0);
      ps.outs.forEach((q, k) => pools.pour(ps.slot, q.x, q.y, (ps.held * ps.shares[k]) / total));
      ps.held = 0;
    }
    const t = performance.now();
    pools.update(dt, POOL_BUDGET);
    return t;
  }

  return {
    stats,
    viewmodel,
    drops,
    mist,
    // The ground and wall marks, for test/frameprof.mjs to hide one at a time.
    marks: { splats: splats.mesh, holes: holes.mesh, pools: pools.mesh },
    wounds: wounds.wounds,

    // The gun fires on input, before the worker answers, so the flash never waits on physics.
    muzzle(weapon) {
      const big = weapon === 'shotgun';
      flash.visible = true;
      flash.rotation.z = Math.random() * 6.28;
      flash.scale.setScalar(big ? 0.17 : 0.11);
      flashLight.intensity = big ? 0.8 : 0.5;
      flashLeft = big ? 0.04 : 0.03;
    },

    shot({ weapon, origin, shots }) {
      const o = new THREE.Vector3(...origin);
      const from = viewmodel.visible ? camera.localToWorld(_u.copy(MUZZLE)).clone() : o.clone().addScaledVector(_u.set(...shots[0].dir), 0.5);
      const t0 = performance.now();
      for (const m of meshes) m?.updateMatrixWorld();
      shots.forEach((s, k) => {
        const dir = new THREE.Vector3(...s.dir);
        if (s.body < 0) {
          if (k < 3) tracer(from, _p.copy(o).addScaledVector(dir, 60));
          return;
        }
        const point = new THREE.Vector3(...s.point);
        if (s.zombie >= 0) {
          const at = fleshHit(s, o, dir, weapon);
          if (k < 3) tracer(from, at ?? point);
          return;
        }
        raycaster.set(o, dir);
        raycaster.far = o.distanceTo(point) + 0.3;
        const entry = raycaster.intersectObjects(byBody.get(s.body) ?? [], false)[0];
        if (k < 3) tracer(from, entry?.point ?? point);
        if (entry) surfaceHit(entry, dir, s.body === 0);
      });
      stats.shotMs += performance.now() - t0;
      const flesh = shots.filter((s) => s.zombie >= 0);
      if (weapon === 'shotgun' && flesh.length > 2) {
        const c = flesh.reduce((acc, s) => acc.add(_v.set(...s.point)), new THREE.Vector3()).divideScalar(flesh.length);
        spray(c, _d.set(...flesh[0].dir).negate(), { n: 20, speed: [1.5, 5], spread: 0.6, size: [0.002, 0.006], mistN: 30, mistSize: 0.05, mistSpeed: 2 });
      }
    },

    // The pool under zombie z: where, its area in m^2, the blood in it in m^3, whether it is
    // still spreading, how old it is in seconds, the blood in m^3 the core says the body lost
    // lying where the pool is, and how much of that has yet to be poured.
    pool(z) {
      const ps = poolState[z];
      return ps.slot < 0 ? null : { center: pools.center(ps.slot), ...pools.stats(ps.slot), age: simTime - ps.born, shed: ps.shed, held: ps.held };
    },
    // Film thickness in m of whatever pool covers the floor at (x, y).
    poolDepth: (x, y) => pools.depthAt(x, y),
    // How many splats have landed, and the tile rows of those that landed after the first since.
    splatCount: () => stats.splats,
    splatRows(since) {
      const rows = [0, 0, 0, 0], n = Math.min(stats.splats - since, splats.cap);
      for (let k = 1; k <= n; k++) rows[splats.tile.getY((splats.next - k + splats.cap) % splats.cap)]++;
      return rows;
    },

    clearZombie(z) {
      wounds.clear(z);
      sources[z].clear();
      poolState[z].slot = -1;
      poolState[z].held = poolState[z].shed = 0;
      poolState[z].dead = false;
      poolState[z].at.set(1e9, 0, 0);
      for (let k = 0; k < POOLS_PER_ZOMBIE; k++) pools.hide(z * POOLS_PER_ZOMBIE + k);
    },

    update(dt, zombieState, stride) {
      const t0 = performance.now();
      simTime += dt;
      flashLeft -= dt;
      if (flashLeft <= 0 && flash.visible) {
        flash.visible = false;
        flashLight.intensity = 0;
      }
      for (const t of tracers) {
        if (!t.mesh.visible) continue;
        t.head += 300 * dt;
        const tail = Math.max(0, t.head - 2.5), head = Math.min(t.head, t.dist);
        if (tail >= t.dist) { t.mesh.visible = false; continue; }
        t.mesh.position.copy(t.from).addScaledVector(t.dir, head);
        t.mesh.quaternion.setFromUnitVectors(Z, t.dir);
        t.mesh.scale.set(0.006, 0.006, Math.max(0.05, head - tail));
      }
      const t1 = performance.now();
      for (const b of boxes) {
        b.inverse.copy(b.mesh.quaternion).invert();
        // Half the world-aligned box round it: |R| times the half extents.
        const e = _m.makeRotationFromQuaternion(b.mesh.quaternion).elements, h = b.half;
        b.reach.set(
          Math.abs(e[0]) * h.x + Math.abs(e[4]) * h.y + Math.abs(e[8]) * h.z,
          Math.abs(e[1]) * h.x + Math.abs(e[5]) * h.y + Math.abs(e[9]) * h.z,
          Math.abs(e[2]) * h.x + Math.abs(e[6]) * h.y + Math.abs(e[10]) * h.z,
        );
      }
      drops.update(dt, land);
      mist.update(dt);
      const t2 = performance.now();
      updateDrips(dt);
      const tp = performance.now();
      const ts = zombieState ? updatePools(dt, zombieState, stride) : tp;
      const t3 = performance.now();
      wounds.update(dt, t0 + FRAME_BUDGET);
      const t4 = performance.now();
      stats.updateMs = t4 - t0;
      // Where the frame's time went, for the cost check in test/gore.mjs.
      Object.assign(stats.parts, { particles: t2 - t1, drips: tp - t2, pour: ts - tp, spread: t3 - ts, wounds: t4 - t3, rest: t1 - t0 });
    },
  };
}

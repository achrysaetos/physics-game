// Wound ballistics on the render side: wounds on the zombies' skinned bodies (src/wounds.js),
// pooled blood and debris particles, splats on the ground and walls, growing pools under bodies
// that lie still, bullet marks on props, and the gun's flash and tracers.
import * as THREE from 'three';
import { SF } from './core.js';
import { Mist } from './mist.js';

const GRAVITY = 9.81;
const DROP_CAP = 2500;
const MIST_CAP = 6000;
const SPLAT_CAP = 1500;
const HOLE_CAP = 300;
const POOLS_PER_ZOMBIE = 3;
const TRACER_CAP = 12;
const MUZZLE = new THREE.Vector3(0.17, -0.17, -0.5);
const BLOOD_FLAG = 1;

const FRESH = new THREE.Color(0.3, 0.012, 0.01);
const DARK = new THREE.Color(0.12, 0.008, 0.006);
const POOL = new THREE.Color(0.045, 0.003, 0.003);
const MIST = new THREE.Color(0.3, 0.028, 0.024);
const DUST = new THREE.Color(0.42, 0.4, 0.37);
const CHIP = new THREE.Color(0.2, 0.19, 0.18);

const rand = (a, b) => a + Math.random() * (b - a);
const Z = new THREE.Vector3(0, 0, 1);
const _v = new THREE.Vector3(), _w = new THREE.Vector3(), _u = new THREE.Vector3();
const _q = new THREE.Quaternion(), _s = new THREE.Vector3(), _m = new THREE.Matrix4(), _c = new THREE.Color();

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

const splatTexture = () => spriteTexture(128, (g, r) => {
  g.fillStyle = '#fff';
  blobPath(g, r, r, r * 0.42, 7, 0.35);
  for (let k = 0; k < 14; k++) {
    const t = Math.random() * 6.28, d = rand(0.5, 0.92) * r;
    g.beginPath();
    g.arc(r + d * Math.cos(t), r + d * Math.sin(t), rand(1.5, 5), 0, 6.28);
    g.fill();
  }
});

const poolTexture = () => spriteTexture(128, (g, r) => {
  g.fillStyle = '#fff';
  blobPath(g, r, r, r * 0.8, 5, 0.22);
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
      _v.fromArray(p, 3 * i);
      _w.fromArray(v, 3 * i);
      const speed = _w.length();
      _q.setFromUnitVectors(Z, speed > 1e-4 ? _w.divideScalar(speed) : Z);
      const s = this.size[i];
      _m.compose(_v, _q, _s.set(s, s, s * Math.min(4, 1 + 0.05 * speed)));
      _m.toArray(this.mesh.instanceMatrix.array, 16 * i);
      i++;
    }
    this.mesh.count = this.n;
    this.mesh.instanceMatrix.needsUpdate = true;
    this.mesh.instanceColor.needsUpdate = true;
  }
}

// Flat world-space decals (splats, holes, pools) in a ring: the oldest is overwritten when full.
class Marks {
  constructor(scene, cap, material) {
    this.cap = cap;
    this.next = 0;
    this.mesh = new THREE.InstancedMesh(new THREE.PlaneGeometry(1, 1), material, cap);
    this.mesh.setColorAt(0, _c.setRGB(1, 1, 1));
    this.mesh.count = 0;
    this.mesh.frustumCulled = false;
    this.mesh.receiveShadow = true;
    scene.add(this.mesh);
  }

  add(pos, normal, along, sx, sy, color) {
    const i = this.next;
    this.next = (this.next + 1) % this.cap;
    this.put(i, pos, normal, along, sx, sy, color);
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

export function createGore({ scene, camera, meshes, geomInfo, infoStride, nzombie, wounds }) {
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
    if (body === 0 && geomInfo[o] === 6) boxes.push({ mesh, half: new THREE.Vector3(geomInfo[o + 1], geomInfo[o + 2], geomInfo[o + 3]) });
  });

  const drops = new Particles(scene, DROP_CAP, new THREE.IcosahedronGeometry(1, 0),
    new THREE.MeshStandardMaterial({ roughness: 0.25 }));
  const mist = new Mist(scene, MIST_CAP);
  const decal = (map, roughness, offset) => new THREE.MeshStandardMaterial({
    map, alphaTest: 0.5, roughness, transparent: false, polygonOffset: true, polygonOffsetFactor: offset, polygonOffsetUnits: offset,
  });
  const splats = new Marks(scene, SPLAT_CAP, decal(splatTexture(), 0.3, -2));
  const holes = new Marks(scene, HOLE_CAP, new THREE.MeshStandardMaterial({
    map: holeTexture(), transparent: true, depthWrite: false, roughness: 0.9, polygonOffset: true, polygonOffsetFactor: -3, polygonOffsetUnits: -3,
  }));
  const pools = new Marks(scene, Math.max(1, nzombie * POOLS_PER_ZOMBIE), decal(poolTexture(), 0.15, -1));

  const skins = new Map();
  const poolState = Array.from({ length: nzombie }, () => ({ k: 0, slot: -1, center: new THREE.Vector3(), r: 0, angle: 0 }));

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
  const stats = { updateMs: 0, shotMs: 0, wounds: 0, splats: 0, holes: 0 };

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
      drops.spawn(point, _d, rand(size[0], size[1]), 4, _c, 0.6, GRAVITY, 0, BLOOD_FLAG);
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
    wounds.add(z, entry, 'entry', dir);
    stats.wounds++;
    _n.copy(dir).negate();
    spray(at, _n, pellet
      ? { n: 6, speed: [0.8, 2.5], spread: 0.6, size: [0.003, 0.007], mistN: 60, mistSize: 0.04, mistSpeed: 1.4 }
      : { n: 30, speed: [1.5, 5], spread: 0.3, size: [0.002, 0.006], mistN: 160, mistSize: 0.07, mistSpeed: 2.5 });
    if (pellet && segmentRadius(s.body) >= 0.05 && !head) return at;
    const exit = wounds.exit(z, entry, origin, dir);
    if (!exit) return at;
    const out = wounds.point(z, exit, _o);
    if (out.distanceTo(at) < 0.01) return at;
    wounds.add(z, exit, head ? 'head' : 'exit', dir);
    stats.wounds++;
    spray(out, dir, head
      ? { n: 90, speed: [3, 11], spread: 0.45, size: [0.004, 0.014], mistN: 500, mistSize: 0.06, mistSpeed: 6 }
      : pellet ? { n: 15, speed: [3, 8], spread: 0.35, size: [0.003, 0.008], mistN: 80, mistSize: 0.04, mistSpeed: 3.5 }
        : { n: 45, speed: [3, 10], spread: 0.3, size: [0.003, 0.011], mistN: 280, mistSize: 0.05, mistSpeed: 5 });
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
  function land(layer, i) {
    if (!(layer.flags[i] & BLOOD_FLAG)) return layer.p[3 * i + 2] < 0;
    _p.fromArray(layer.p, 3 * i);
    _d.fromArray(layer.v, 3 * i);
    const size = layer.size[i], speed = _d.length();
    _c.fromArray(layer.mesh.instanceColor.array, 3 * i).multiplyScalar(0.8);
    if (_p.z <= 0.004) {
      const horiz = Math.hypot(_d.x, _d.y);
      _p.z = 0.004;
      splats.add(_p, SPLAT_UP, _d, size * (6 + 0.5 * horiz), size * 6, _c);
      stats.splats++;
      return true;
    }
    for (const b of boxes) {
      _v.copy(_p).sub(b.mesh.position).applyQuaternion(_q.copy(b.mesh.quaternion).invert());
      if (Math.abs(_v.x) > b.half.x || Math.abs(_v.y) > b.half.y || Math.abs(_v.z) > b.half.z) continue;
      const pen = [b.half.x - Math.abs(_v.x), b.half.y - Math.abs(_v.y), b.half.z - Math.abs(_v.z)];
      const axis = pen.indexOf(Math.min(...pen));
      _n.set(0, 0, 0).setComponent(axis, Math.sign(_v.getComponent(axis)));
      _v.setComponent(axis, _n.getComponent(axis) * b.half.getComponent(axis));
      _v.applyQuaternion(b.mesh.quaternion).add(b.mesh.position);
      _n.applyQuaternion(b.mesh.quaternion);
      _v.addScaledVector(_n, 0.004);
      splats.add(_v, _n, _d, size * (6 + 0.5 * speed), size * 6, _c);
      stats.splats++;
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
        drops.spawn(_p, _n.set(0, 0, -0.05), rand(0.0025, 0.0045), 4, _c, 0.6, GRAVITY, 0, BLOOD_FLAG);
      }
    }
  }

  function updatePools(dt, zombieState, stride) {
    for (let z = 0; z < nzombie; z++) {
      const height = zombieState[stride * z + SF.height], speed = zombieState[stride * z + SF.speed];
      let bleed = 0, src = null, total = 0;
      for (const w of wounds.wounds) {
        if (!w.active || w.z !== z) continue;
        total += w.bleed;
        if (w.bleed > bleed) { bleed = w.bleed; src = w; }
      }
      const ps = poolState[z];
      if (!src || height > 0.5 || speed > 0.25) continue;
      wounds.worldPoint(src, _p);
      _p.z = 0.0025;
      if (ps.slot < 0 || ps.center.distanceTo(_p) > 0.5) {
        ps.slot = z * POOLS_PER_ZOMBIE + (ps.k++ % POOLS_PER_ZOMBIE);
        ps.center.copy(_p);
        ps.r = 0.05;
        ps.angle = Math.random() * 6.28;
      }
      ps.r = Math.min(0.9, ps.r + dt * 0.012 * total / (1 + 3 * ps.r));
      pools.put(ps.slot, ps.center, SPLAT_UP, _w.set(Math.cos(ps.angle), Math.sin(ps.angle), 0), 2 * ps.r, 1.6 * ps.r, POOL);
    }
  }

  return {
    stats,
    viewmodel,
    drops,
    mist,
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
        spray(c, _d.set(...flesh[0].dir), { n: 40, speed: [2, 8], spread: 0.8, size: [0.003, 0.01], mistN: 120, mistSize: 0.08, mistSpeed: 3 });
      }
    },

    clearZombie(z) {
      wounds.clear(z);
      poolState[z].slot = -1;
    },

    update(dt, zombieState, stride) {
      const t0 = performance.now();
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
      drops.update(dt, land);
      mist.update(dt);
      updateDrips(dt);
      wounds.update(dt);
      if (zombieState) updatePools(dt, zombieState, stride);
      stats.updateMs = performance.now() - t0;
    },
  };
}

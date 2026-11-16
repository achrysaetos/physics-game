// Wound ballistics on the render side: wounds painted into each body segment's own texture (so
// they ride the segment exactly), pooled blood and debris particles, splats on the ground and
// walls, growing pools under bodies that lie still, and the gun's flash and tracers.
import * as THREE from 'three';
import { SF } from './core.js';

const GRAVITY = 9.81;
const DROP_CAP = 2500;
const MIST_CAP = 800;
const SPLAT_CAP = 1500;
const HOLE_CAP = 300;
const POOLS_PER_ZOMBIE = 3;
const WOUNDS_PER_ZOMBIE = 12;
const TRACER_CAP = 12;
const MUZZLE = new THREE.Vector3(0.17, -0.17, -0.5);
const BLOOD_FLAG = 1;

const FRESH = new THREE.Color(0.3, 0.012, 0.01);
const DARK = new THREE.Color(0.12, 0.008, 0.006);
const POOL = new THREE.Color(0.045, 0.003, 0.003);
const MIST = new THREE.Color(0.11, 0.008, 0.008);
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

const softTexture = () => spriteTexture(64, (g, r) => {
  const grad = g.createRadialGradient(r, r, 0, r, r, r);
  grad.addColorStop(0, 'rgba(255,255,255,1)');
  grad.addColorStop(0.45, 'rgba(255,255,255,0.5)');
  grad.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = grad;
  g.fillRect(0, 0, 2 * r, 2 * r);
});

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
  constructor(scene, cap, geometry, material, billboard) {
    this.cap = cap;
    this.n = 0;
    this.evict = 0;
    this.billboard = billboard;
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

  update(dt, camera, land) {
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
      if (this.billboard) {
        const fade = Math.min(1, (this.life[i] - this.age[i]) / (0.4 * this.life[i]));
        const s = this.size[i] * (1 + this.grow[i] * this.age[i]) * fade;
        _m.compose(_v, camera.quaternion, _s.set(s, s, s));
      } else {
        _w.fromArray(v, 3 * i);
        const speed = _w.length();
        _q.setFromUnitVectors(Z, speed > 1e-4 ? _w.divideScalar(speed) : Z);
        const s = this.size[i];
        _m.compose(_v, _q, _s.set(s, s, s * Math.min(4, 1 + 0.05 * speed)));
      }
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

// Soaked skin around a wound, sagging downhill; overlapping stains from repeat hits darken the
// segment further.
function stain(g, R, down, alpha) {
  g.save();
  g.rotate(Math.atan2(down[1], down[0]));
  g.translate(0.35 * R, 0);
  g.scale(1.4, 1);
  const grad = g.createRadialGradient(0, 0, 0, 0, 0, R);
  grad.addColorStop(0, `rgba(58,5,5,${alpha})`);
  grad.addColorStop(0.6, `rgba(52,5,5,${0.5 * alpha})`);
  grad.addColorStop(1, 'rgba(50,5,5,0)');
  g.fillStyle = grad;
  g.beginPath();
  g.arc(0, 0, R, 0, 6.28);
  g.fill();
  g.restore();
}

function entryWound(r, down) {
  return (g) => {
    stain(g, 0.05, down, 0.55);
    runLine(g, down, 0, 3.5 * r, 1.3 * r);
    g.fillStyle = '#5c1611';
    g.beginPath();
    g.arc(0, 0, 1.7 * r, 0, 6.28);
    g.fill();
    g.fillStyle = '#0c0101';
    g.beginPath();
    g.arc(0, 0, r, 0, 6.28);
    g.fill();
  };
}

function exitWound(r, down) {
  return (g) => {
    stain(g, 3 * r, down, 0.8);
    runLine(g, down, 0, 2 * r, 0.7 * r);
    g.fillStyle = '#3a0705';
    blobPath(g, 0, 0, 1.1 * r, 6, 0.9);
    for (const color of ['#7a1a12', '#962d22', '#5a0d09']) {
      g.fillStyle = color;
      for (let k = 0; k < 3; k++) blobPath(g, rand(-0.6, 0.6) * r, rand(-0.6, 0.6) * r, rand(0.15, 0.35) * r, 4, 0.8);
    }
    g.fillStyle = '#100101';
    blobPath(g, 0, 0, 0.45 * r, 5, 0.7);
  };
}

function runLine(g, down, from, to, width) {
  g.strokeStyle = 'rgba(78,5,5,0.85)';
  g.lineCap = 'round';
  g.lineWidth = width;
  g.beginPath();
  g.moveTo(from * down[0], from * down[1]);
  g.lineTo(to * down[0], to * down[1]);
  g.stroke();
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

export function createGore({ scene, camera, meshes, geomInfo, infoStride, nzombie }) {
  const byBody = new Map();
  const boxes = [];
  const white = new THREE.DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1);
  white.colorSpace = THREE.SRGBColorSpace;
  white.needsUpdate = true;
  meshes.forEach((mesh, g) => {
    if (!mesh) return;
    const o = infoStride * g, body = geomInfo[o + 8];
    if (!byBody.has(body)) byBody.set(body, []);
    byBody.get(body).push(mesh);
    mesh.userData.baseColor = mesh.material.color.clone();
    mesh.userData.radius = geomInfo[o + 1];
    // Every segment samples a map from the start, so painting the first wound swaps a texture
    // instead of compiling a new shader mid-fight.
    if (geomInfo[o + 9] === 1) mesh.material.map = white;
    if (body === 0 && geomInfo[o] === 6) boxes.push({ mesh, half: new THREE.Vector3(geomInfo[o + 1], geomInfo[o + 2], geomInfo[o + 3]) });
  });

  const drops = new Particles(scene, DROP_CAP, new THREE.IcosahedronGeometry(1, 0),
    new THREE.MeshStandardMaterial({ roughness: 0.25 }), false);
  const mist = new Particles(scene, MIST_CAP, new THREE.PlaneGeometry(1, 1),
    new THREE.MeshBasicMaterial({ map: softTexture(), transparent: true, depthWrite: false, opacity: 0.5 }), true);
  const decal = (map, roughness, offset) => new THREE.MeshStandardMaterial({
    map, alphaTest: 0.5, roughness, transparent: false, polygonOffset: true, polygonOffsetFactor: offset, polygonOffsetUnits: offset,
  });
  const splats = new Marks(scene, SPLAT_CAP, decal(splatTexture(), 0.3, -2));
  const holes = new Marks(scene, HOLE_CAP, new THREE.MeshStandardMaterial({
    map: holeTexture(), transparent: true, depthWrite: false, roughness: 0.9, polygonOffset: true, polygonOffsetFactor: -3, polygonOffsetUnits: -3,
  }));
  const pools = new Marks(scene, Math.max(1, nzombie * POOLS_PER_ZOMBIE), decal(poolTexture(), 0.15, -1));

  const skins = new Map();
  const zombieSkins = Array.from({ length: nzombie }, () => new Set());
  const wounds = Array.from({ length: nzombie * WOUNDS_PER_ZOMBIE }, () => ({
    active: false, mesh: null, local: new THREE.Vector3(), normal: new THREE.Vector3(), bleed: 0,
    skin: null, frame: null, down: [0, 1], run: 0, runMax: 0, width: 0, nextRun: 0, drip: 0,
  }));
  const nextWound = new Int32Array(nzombie);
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
  const stats = { updateMs: 0, wounds: 0, splats: 0, holes: 0 };

  function skinFor(mesh, sf) {
    let skin = skins.get(mesh);
    if (!skin) {
      skin = new Skin(mesh, sf.tu.length(), sf.tv.length());
      skins.set(mesh, skin);
    }
    return skin;
  }

  // World down, as a unit direction in the wound's tangent frame, so blood runs downhill.
  function downIn(mesh, sf) {
    _v.set(0, 0, -1).applyQuaternion(_q.copy(mesh.quaternion).invert());
    const x = _v.dot(sf.t1), y = _v.dot(sf.t2), l = Math.hypot(x, y);
    return l < 0.2 ? [0, 0] : [x / l, y / l];
  }

  function addWound(zombie, hit, kind) {
    const sf = surfaceFrame(hit);
    if (!sf) return;
    const mesh = hit.object, skin = skinFor(mesh, sf), frame = pixelFrame(sf, skin), down = downIn(mesh, sf);
    const r = kind === 'exit' ? rand(0.022, 0.034) : kind === 'head' ? rand(0.04, 0.055) : rand(0.0055, 0.0075);
    skin.paint(frame, kind === 'entry' ? entryWound(r, down) : exitWound(r, down));
    zombieSkins[zombie].add(mesh);
    const w = wounds[zombie * WOUNDS_PER_ZOMBIE + (nextWound[zombie]++ % WOUNDS_PER_ZOMBIE)];
    Object.assign(w, { active: true, mesh, skin, frame, down, bleed: kind === 'entry' ? 0.6 : 1, nextRun: 0.25, drip: 0 });
    w.run = kind === 'entry' ? 3.5 * r : 2 * r;
    w.runMax = w.run + rand(0.04, 0.09);
    w.width = kind === 'entry' ? 1.3 * r : 0.6 * r;
    w.local.copy(sf.n).multiplyScalar(0.004).add(mesh.worldToLocal(_v.copy(hit.point)));
    w.normal.copy(sf.n);
    stats.wounds++;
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
    for (let k = 0; k < mistN; k++) {
      cone(_d, dir, spread * 1.6).multiplyScalar(rand(0.3, 1) * mistSpeed);
      _c.copy(MIST).multiplyScalar(rand(0.7, 1.2));
      mist.spawn(point, _d, rand(0.6, 1) * mistSize, rand(0.4, 0.8), _c, 7, 0.4, 4, 0);
    }
  }

  function fleshHit(s, entry, dir, weapon) {
    const head = s.limb === 0;
    const mesh = entry.object;
    addWound(s.zombie, entry, 'entry');
    _n.copy(dir).negate();
    const pellet = weapon === 'shotgun';
    spray(entry.point, _n, pellet
      ? { n: 6, speed: [0.8, 2.5], spread: 0.6, size: [0.003, 0.007], mistN: 3, mistSize: 0.06, mistSpeed: 1.2 }
      : { n: 10, speed: [1, 3], spread: 0.5, size: [0.003, 0.008], mistN: 4, mistSize: 0.08, mistSpeed: 1.5 });
    if (pellet && mesh.userData.radius >= 0.05 && !head) return;
    raycaster.set(_v.copy(entry.point).addScaledVector(dir, 0.8), _w.copy(dir).negate());
    raycaster.far = 0.8;
    const exit = raycaster.intersectObject(mesh, false)[0];
    if (!exit || exit.point.distanceTo(entry.point) < 0.01) return;
    addWound(s.zombie, exit, head ? 'head' : 'exit');
    spray(exit.point, dir, head
      ? { n: 90, speed: [3, 11], spread: 0.45, size: [0.004, 0.014], mistN: 24, mistSize: 0.13, mistSpeed: 6 }
      : pellet ? { n: 15, speed: [3, 8], spread: 0.35, size: [0.003, 0.008], mistN: 5, mistSize: 0.1, mistSpeed: 4 }
        : { n: 40, speed: [3, 10], spread: 0.3, size: [0.003, 0.011], mistN: 14, mistSize: 0.14, mistSpeed: 5 });
  }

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
      mist.spawn(entry.point, _d, rand(0.06, 0.13), rand(0.5, 1.1), _c.copy(DUST).multiplyScalar(rand(0.8, 1.3)), 5, -0.2, 2.5, 0);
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

  function updateWounds(dt) {
    for (const w of wounds) {
      if (!w.active) continue;
      w.bleed *= Math.exp(-dt / 30);
      if (w.bleed < 0.05) { w.active = false; continue; }
      // Accumulated so the drip rate does not depend on the frame rate.
      w.drip += w.bleed * 2.5 * dt * rand(0.5, 1.5);
      for (; w.drip >= 1; w.drip--) {
        w.mesh.localToWorld(_p.copy(w.local));
        _n.copy(w.normal).transformDirection(w.mesh.matrixWorld).multiplyScalar(rand(0.05, 0.25));
        _c.copy(FRESH).lerp(DARK, Math.random() * 0.5);
        drops.spawn(_p, _n, rand(0.003, 0.006), 4, _c, 0.6, GRAVITY, 0, BLOOD_FLAG);
      }
      w.nextRun -= dt;
      if (w.nextRun <= 0 && w.run < w.runMax && (w.down[0] || w.down[1])) {
        const step = rand(0.006, 0.015);
        w.skin.paint(w.frame, (g) => runLine(g, w.down, w.run, w.run + step, w.width * Math.max(0.35, 1 - w.run / (w.runMax + 0.05))));
        w.run += step;
        w.nextRun = rand(0.15, 0.4);
      }
    }
  }

  function updatePools(dt, zombieState, stride) {
    for (let z = 0; z < nzombie; z++) {
      const height = zombieState[stride * z + SF.height], speed = zombieState[stride * z + SF.speed];
      let bleed = 0, src = null;
      for (let k = 0; k < WOUNDS_PER_ZOMBIE; k++) {
        const w = wounds[z * WOUNDS_PER_ZOMBIE + k];
        if (w.active && w.bleed > bleed) { bleed = w.bleed; src = w; }
      }
      const ps = poolState[z];
      if (!src || height > 0.5 || speed > 0.25) continue;
      src.mesh.localToWorld(_p.copy(src.local));
      _p.z = 0.0025;
      if (ps.slot < 0 || ps.center.distanceTo(_p) > 0.5) {
        ps.slot = z * POOLS_PER_ZOMBIE + (ps.k++ % POOLS_PER_ZOMBIE);
        ps.center.copy(_p);
        ps.r = 0.05;
        ps.angle = Math.random() * 6.28;
      }
      let total = 0;
      for (let k = 0; k < WOUNDS_PER_ZOMBIE; k++) {
        const w = wounds[z * WOUNDS_PER_ZOMBIE + k];
        if (w.active) total += w.bleed;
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
    wounds,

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
      for (const m of meshes) m?.updateMatrixWorld();
      shots.forEach((s, k) => {
        const dir = new THREE.Vector3(...s.dir);
        if (s.body < 0) {
          if (k < 3) tracer(from, _p.copy(o).addScaledVector(dir, 60));
          return;
        }
        const point = new THREE.Vector3(...s.point);
        raycaster.set(o, dir);
        raycaster.far = o.distanceTo(point) + 0.3;
        const entry = raycaster.intersectObjects(byBody.get(s.body) ?? [], false)[0];
        if (k < 3) tracer(from, entry?.point ?? point);
        if (!entry) return;
        if (s.zombie >= 0) fleshHit(s, entry, dir, weapon);
        else surfaceHit(entry, dir, s.body === 0);
      });
      const flesh = shots.filter((s) => s.zombie >= 0);
      if (weapon === 'shotgun' && flesh.length > 2) {
        const c = flesh.reduce((acc, s) => acc.add(_v.set(...s.point)), new THREE.Vector3()).divideScalar(flesh.length);
        spray(c, _d.set(...flesh[0].dir), { n: 40, speed: [2, 8], spread: 0.8, size: [0.003, 0.01], mistN: 16, mistSize: 0.16, mistSpeed: 4 });
      }
    },

    clearZombie(z) {
      for (const mesh of zombieSkins[z]) skins.get(mesh).clear();
      zombieSkins[z].clear();
      for (let k = 0; k < WOUNDS_PER_ZOMBIE; k++) wounds[z * WOUNDS_PER_ZOMBIE + k].active = false;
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
      drops.update(dt, camera, land);
      mist.update(dt, camera, null);
      updateWounds(dt);
      if (zombieState) updatePools(dt, zombieState, stride);
      stats.updateMs = performance.now() - t0;
    },
  };
}

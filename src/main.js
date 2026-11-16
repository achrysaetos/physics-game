import * as THREE from 'three';
import { Brain, Limbs, SF, EYE_HEIGHT } from './core.js';

const params = new URLSearchParams(location.search);
const bench = params.has('bench') ? Math.max(1, Number(params.get('bench')) || 1) : 0;
const nzombies = bench || 1;
const WALK_SPEED = 4;
const ARENA_LIMIT = 15.3;
const GEOM = { plane: 0, sphere: 2, capsule: 3, ellipsoid: 4, cylinder: 5, box: 6 };

THREE.Object3D.DEFAULT_UP.set(0, 0, 1);

async function makeRenderer() {
  try {
    const { WebGPURenderer } = await import('three/webgpu');
    const r = new WebGPURenderer({ antialias: true });
    await r.init();
    return { renderer: r, backend: r.backend.isWebGPUBackend ? 'WebGPU' : 'WebGPU renderer (WebGL2 backend)' };
  } catch (err) {
    console.warn('WebGPURenderer unavailable, using WebGLRenderer', err);
    return { renderer: new THREE.WebGLRenderer({ antialias: true }), backend: 'WebGL2' };
  }
}

const { renderer, backend } = await makeRenderer();
renderer.setPixelRatio(devicePixelRatio);
renderer.setSize(innerWidth, innerHeight);
renderer.shadowMap.enabled = true;
document.body.prepend(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x1d2226);
scene.fog = new THREE.Fog(0x1d2226, 14, 34);
const camera = new THREE.PerspectiveCamera(75, innerWidth / innerHeight, 0.05, 100);
scene.add(new THREE.HemisphereLight(0xb8c4c8, 0x2a2620, 1.4));
const sun = new THREE.DirectionalLight(0xfff1dc, 2.2);
sun.position.set(-6, -8, 14);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
sun.shadow.bias = -0.0005;
sun.shadow.normalBias = 0.03;
Object.assign(sun.shadow.camera, { left: -18, right: 18, top: 18, bottom: -18, near: 1, far: 40 });
scene.add(sun);

function geomMesh(info, o) {
  const [type, s0, s1, s2] = [info[o], info[o + 1], info[o + 2], info[o + 3]];
  let g;
  switch (type) {
    case GEOM.plane: g = new THREE.PlaneGeometry(2 * (s0 || 20), 2 * (s1 || 20)); break;
    case GEOM.sphere: g = new THREE.SphereGeometry(s0, 20, 14); break;
    case GEOM.capsule: g = new THREE.CapsuleGeometry(s0, 2 * s1, 6, 14).rotateX(Math.PI / 2); break;
    case GEOM.ellipsoid: g = new THREE.SphereGeometry(1, 20, 14).scale(s0, s1, s2); break;
    case GEOM.cylinder: g = new THREE.CylinderGeometry(s0, s0, 2 * s1, 18).rotateX(Math.PI / 2); break;
    case GEOM.box: g = new THREE.BoxGeometry(2 * s0, 2 * s1, 2 * s2); break;
    default: return null;
  }
  const color = new THREE.Color(info[o + 4], info[o + 5], info[o + 6]);
  const mesh = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ color, roughness: 0.85 }));
  mesh.castShadow = type !== GEOM.plane;
  mesh.receiveShadow = true;
  return mesh;
}

const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
const meshes = [];
let poseStride = 7, infoStride = 10, latest = null, nzombie = 0;
const player = { x: 0, y: 0, yaw: 0, pitch: -0.05 };
const keys = new Set();
const hud = document.getElementById('hud');
const fps = { frames: 0, last: performance.now(), value: 0 };
let lastEvent = '';

window.__dw = { ready: false, backend, bench, player, stats: null, zombies: [], resetStats: () => worker.postMessage({ type: 'resetStats' }),
  shootBody: (name, impulse) => worker.postMessage({ type: 'shootBody', name, impulse, origin: [player.x, player.y, EYE_HEIGHT] }),
  shove: () => worker.postMessage({ type: 'shove' }),
  respawn: (x, y, yaw) => worker.postMessage({ type: 'respawn', zombie: 0, x, y, yaw }) };

worker.onmessage = ({ data }) => {
  switch (data.type) {
    case 'loaded': worker.postMessage({ type: 'init', nzombies }); break;
    case 'ready':
      nzombie = data.nzombie;
      for (let g = 0; g < data.ngeom; g++) {
        const o = infoStride * g;
        const mesh = data.geomInfo[o + 9] === 3 ? null : geomMesh(data.geomInfo, o);
        if (mesh) scene.add(mesh);
        meshes.push(mesh);
      }
      window.__dw.ready = true;
      break;
    case 'frame': latest = data; break;
    case 'hit': lastEvent = data.body >= 0 ? `hit body ${data.body}` : 'miss'; break;
    case 'shoved': lastEvent = data.zombie >= 0 ? `shoved zombie ${data.zombie}` : 'shove: nobody in reach'; break;
  }
};

const forward = () => [
  Math.cos(player.yaw) * Math.cos(player.pitch),
  Math.sin(player.yaw) * Math.cos(player.pitch),
  Math.sin(player.pitch),
];

addEventListener('keydown', (e) => {
  keys.add(e.code);
  if (e.code === 'KeyE') worker.postMessage({ type: 'shove' });
  if (e.code === 'KeyR') {
    const x = THREE.MathUtils.clamp(player.x + 7 * Math.cos(player.yaw), -ARENA_LIMIT, ARENA_LIMIT);
    const y = THREE.MathUtils.clamp(player.y + 7 * Math.sin(player.yaw), -ARENA_LIMIT, ARENA_LIMIT);
    worker.postMessage({ type: 'respawn', zombie: 0, x, y, yaw: player.yaw + Math.PI });
  }
});
addEventListener('keyup', (e) => keys.delete(e.code));
addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
});
renderer.domElement.addEventListener('mousedown', () => {
  if (document.pointerLockElement !== renderer.domElement) {
    renderer.domElement.requestPointerLock();
    return;
  }
  worker.postMessage({ type: 'shoot', origin: [player.x, player.y, EYE_HEIGHT], dir: forward() });
});
addEventListener('mousemove', (e) => {
  if (document.pointerLockElement !== renderer.domElement) return;
  player.yaw -= e.movementX * 0.0025;
  player.pitch = THREE.MathUtils.clamp(player.pitch - e.movementY * 0.0025, -1.4, 1.4);
});

function movePlayer(dt) {
  const f = (keys.has('KeyW') ? 1 : 0) - (keys.has('KeyS') ? 1 : 0);
  const s = (keys.has('KeyD') ? 1 : 0) - (keys.has('KeyA') ? 1 : 0);
  if (!f && !s) return;
  const c = Math.cos(player.yaw), sn = Math.sin(player.yaw);
  const len = Math.hypot(f, s);
  player.x = THREE.MathUtils.clamp(player.x + (WALK_SPEED * dt * (f * c + s * sn)) / len, -ARENA_LIMIT, ARENA_LIMIT);
  player.y = THREE.MathUtils.clamp(player.y + (WALK_SPEED * dt * (f * sn - s * c)) / len, -ARENA_LIMIT, ARENA_LIMIT);
}

function applyPose(pose) {
  for (let g = 0; g < meshes.length; g++) {
    const mesh = meshes[g];
    if (!mesh) continue;
    const o = poseStride * g;
    mesh.position.set(pose[o], pose[o + 1], pose[o + 2]);
    mesh.quaternion.set(pose[o + 4], pose[o + 5], pose[o + 6], pose[o + 3]);
  }
}

function renderHud(frame) {
  const zs = [];
  for (let i = 0; i < nzombie; i++) zs.push(frame.zombies.subarray(16 * i, 16 * i + 16));
  const nearest = zs.reduce((best, z) =>
    !best || Math.hypot(z[SF.x] - player.x, z[SF.y] - player.y) < Math.hypot(best[SF.x] - player.x, best[SF.y] - player.y) ? z : best, null);
  const counts = Object.fromEntries(Brain.map((b) => [b, 0]));
  for (const z of zs) counts[Brain[z[SF.brain]]]++;
  const bar = (v) => `<div class="bar"><div style="width:${(100 * v).toFixed(0)}%"></div></div>`;
  const row = (k, v) => `<div class="row"><span>${k}</span><span>${v}</span></div>`;
  hud.innerHTML = [
    row('renderer', backend),
    row('fps', fps.value.toFixed(0)),
    row('physics', `${frame.stats.meanUs.toFixed(0)} us/step (p95 ${frame.stats.p95Us.toFixed(0)})`),
    row('zombies', bench ? `${nzombie} (bench)` : nzombie),
    bench ? row('states', Brain.map((b) => `${b[0]}${counts[b]}`).join(' ')) : '',
    nearest ? row('nearest', `${Brain[nearest[SF.brain]]} ${nearest[SF.speed].toFixed(2)} m/s`) : '',
    nearest ? Limbs.map((l, k) => row(l, nearest[SF.limbStrength + k].toFixed(2)) + bar(nearest[SF.limbStrength + k])).join('') : '',
    lastEvent ? row('last', lastEvent) : '',
  ].join('');
  window.__dw.stats = frame.stats;
  window.__dw.zombies = zs.map((z) => ({ brain: Brain[z[SF.brain]], x: z[SF.x], y: z[SF.y], height: z[SF.height] }));
  window.__dw.simTime = frame.simTime;
  window.__dw.droppedSteps = frame.droppedSteps;
  window.__dw.fps = fps.value;
}

let last = performance.now();
renderer.setAnimationLoop(() => {
  const now = performance.now();
  const dt = Math.min(0.05, (now - last) / 1000);
  last = now;
  movePlayer(dt);
  worker.postMessage({ type: 'player', x: player.x, y: player.y, yaw: player.yaw });

  const eye = new THREE.Vector3(player.x, player.y, EYE_HEIGHT);
  const [fx, fy, fz] = forward();
  camera.position.copy(eye);
  camera.lookAt(eye.x + fx, eye.y + fy, eye.z + fz);

  if (latest) {
    applyPose(latest.pose);
    renderHud(latest);
  }
  fps.frames++;
  if (now - fps.last > 500) {
    fps.value = (1000 * fps.frames) / (now - fps.last);
    fps.frames = 0;
    fps.last = now;
  }
  renderer.render(scene, camera);
});

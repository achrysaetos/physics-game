import * as THREE from 'three';
import { WebGPURenderer } from 'three/webgpu';
import { Brain, Limbs, SF, EYE_HEIGHT, DT, Weapons } from './core.js';
import { createGore } from './gore.js';
import { restSkeleton, loadBodyAsset, fitBody } from './body.js';
import { createZombieBodies, loadSkin, loadWoundAtlas, SHADOW_LAYER } from './zombies.js';
import { createWounds } from './wounds.js';
import { createSfx } from './sfx.js';

const params = new URLSearchParams(location.search);
const bench = params.has('bench') ? Math.max(1, Number(params.get('bench')) || 1) : 0;
const nzombies = bench || 1;
const WALK_SPEED = 4;
const ARENA_LIMIT = 15.3;
const GEOM = { plane: 0, sphere: 2, capsule: 3, ellipsoid: 4, cylinder: 5, box: 6 };

THREE.Object3D.DEFAULT_UP.set(0, 0, 1);

// WebGPURenderer runs on WebGPU where it can and on WebGL2 otherwise; the skin and wound
// materials are node materials, so there is no WebGLRenderer path.
const renderer = new WebGPURenderer({ antialias: true });
await renderer.init();
const backend = renderer.backend.isWebGPUBackend ? 'WebGPU' : 'WebGPU renderer (WebGL2 backend)';
renderer.setPixelRatio(devicePixelRatio);
renderer.setSize(innerWidth, innerHeight);
renderer.shadowMap.enabled = true;
document.body.prepend(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x1d2226);
scene.fog = new THREE.Fog(0x1d2226, 14, 34);
const camera = new THREE.PerspectiveCamera(75, innerWidth / innerHeight, 0.05, 100);
scene.add(camera);
scene.add(new THREE.HemisphereLight(0xb8c4c8, 0x2a2620, 1.4));
const sun = new THREE.DirectionalLight(0xfff1dc, 2.2);
sun.position.set(-6, -8, 14);
sun.castShadow = true;
sun.shadow.camera.layers.enable(SHADOW_LAYER);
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

const showCapsules = params.has('capsules');
const visual = new URL('../assets/visual/', import.meta.url);
const [rest, bodyAsset, woundAtlas] = await Promise.all([
  fetch(new URL('../assets/humanoid.xml', import.meta.url)).then((r) => r.text()).then(restSkeleton),
  loadBodyAsset(visual),
  loadWoundAtlas(visual),
]);
const skin = loadSkin(visual);
const bodyFit = fitBody(bodyAsset, rest);
let zombieBodies = null, wounds = null;

const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
const meshes = [];
let poseStride = 7, infoStride = 10, latest = null, nzombie = 0, stateStride = 0;
const player = { x: 0, y: 0, yaw: 0, pitch: -0.05 };
const keys = new Set();
const hud = document.getElementById('hud');
const fps = { frames: 0, last: performance.now(), value: 0 };
let lastEvent = '';
let gore = null, weapon = 'pistol';
const sfx = createSfx();
const ready = { pistol: 0, shotgun: 0 };
const shotAt = [];

// Test filmstrips stop the clock: each film(ms) steps physics and effects by exactly ms, then renders.
let film = null, filming = false;

function fire(w, aim, scripted = false) {
  const now = performance.now();
  if (!scripted && now < ready[w]) return;
  ready[w] = now + 1000 * Weapons[w].cooldown;
  worker.postMessage({ type: 'shoot', weapon: w, origin: [player.x, player.y, EYE_HEIGHT], ...aim });
  shotAt.push(now);
  gore?.muzzle(w);
  sfx.gun(w);
}

function respawn(zombie, x, y, yaw) {
  worker.postMessage({ type: 'respawn', zombie, x, y, yaw });
  gore?.clearZombie(zombie);
}

window.__dw = { ready: false, backend, bench, player, stats: null, zombies: [], resetStats: () => worker.postMessage({ type: 'resetStats' }),
  shootBody: (name, w = 'pistol', zombie = 0, offset) => fire(w, { target: { name, zombie, offset } }, true),
  shoot: (w, dir) => fire(w, { dir }, true),
  film: (ms) => new Promise((resolve) => {
    filming = true;
    film = { dt: ms / 1000, frame: false, resolve };
    worker.postMessage({ type: 'film', steps: Math.round(ms / 1000 / DT) });
  }),
  shove: () => worker.postMessage({ type: 'shove' }),
  respawn: (x, y, yaw, zombie = 0) => respawn(zombie, x, y, yaw),
  gore: () => gore, bodies: () => zombieBodies, wounds: () => wounds, rest: () => rest, fit: () => bodyFit, pose: () => latest?.pose, renderer };

worker.onmessage = ({ data }) => {
  switch (data.type) {
    case 'loaded': worker.postMessage({ type: 'init', nzombies, bodies: bodyFit.boneBody }); break;
    case 'ready':
      nzombie = data.nzombie;
      stateStride = data.stateStride;
      zombieBodies = createZombieBodies({ scene, asset: bodyAsset, fit: bodyFit, nzombie, boneBodyIds: data.boneBodyIds, geomInfo: data.geomInfo, infoStride });
      wounds = createWounds({ renderer, scene, bodies: zombieBodies, asset: bodyAsset, skin, atlas: woundAtlas });
      for (let g = 0; g < data.ngeom; g++) {
        const o = infoStride * g;
        const mesh = data.geomInfo[o + 9] === 3 ? null : geomMesh(data.geomInfo, o);
        if (mesh) {
          scene.add(mesh);
          if (zombieBodies.isZombieGeom(g)) mesh.visible = showCapsules;
        }
        meshes.push(mesh);
      }
      gore = createGore({ scene, camera, meshes, geomInfo: data.geomInfo, infoStride, nzombie, wounds, bodies: zombieBodies });
      window.__dw.ready = true;
      break;
    case 'frame':
      latest = data;
      if (film && data.filmed) film.frame = true;
      break;
    case 'hit': {
      applyPose(data.pose);
      gore.shot(data);
      window.__dw.hitLatencyMs = performance.now() - shotAt.shift();
      const flesh = data.shots.filter((s) => s.zombie >= 0);
      const hard = data.shots.filter((s) => s.body >= 0 && s.zombie < 0);
      const dist = (s) => Math.hypot(s.point[0] - player.x, s.point[1] - player.y, s.point[2] - EYE_HEIGHT);
      if (flesh.length) sfx.impact('flesh', dist(flesh[0]));
      if (hard.length) sfx.impact('hard', dist(hard[0]));
      lastEvent = flesh.length
        ? `${data.weapon}: ${flesh.length}/${data.shots.length} into zombie ${flesh[0].zombie} ${Limbs[flesh[0].limb]}`
        : `${data.weapon}: ${hard.length ? 'missed, hit the world' : 'missed'}`;
      break;
    }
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
  if (e.code === 'Digit1') weapon = 'pistol';
  if (e.code === 'Digit2') weapon = 'shotgun';
  if (e.code === 'KeyR') {
    const x = THREE.MathUtils.clamp(player.x + 7 * Math.cos(player.yaw), -ARENA_LIMIT, ARENA_LIMIT);
    const y = THREE.MathUtils.clamp(player.y + 7 * Math.sin(player.yaw), -ARENA_LIMIT, ARENA_LIMIT);
    respawn(0, x, y, player.yaw + Math.PI);
  }
});
addEventListener('keyup', (e) => keys.delete(e.code));
addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
});
renderer.domElement.addEventListener('contextmenu', (e) => e.preventDefault());
renderer.domElement.addEventListener('mousedown', (e) => {
  sfx.unlock();
  if (document.pointerLockElement !== renderer.domElement) {
    renderer.domElement.requestPointerLock();
    return;
  }
  fire(e.button === 2 ? 'shotgun' : weapon, { dir: forward() });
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
  zombieBodies?.update(pose, camera);
  for (let g = 0; g < meshes.length; g++) {
    const mesh = meshes[g];
    if (!mesh) continue;
    const o = poseStride * g;
    mesh.position.set(pose[o], pose[o + 1], pose[o + 2]);
    mesh.quaternion.set(pose[o + 4], pose[o + 5], pose[o + 6], pose[o + 3]);
    mesh.updateMatrixWorld();
  }
}

function renderHud(frame) {
  const zs = [];
  for (let i = 0; i < nzombie; i++) zs.push(frame.zombies.subarray(stateStride * i, stateStride * (i + 1)));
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
    row('weapon', weapon),
    row('zombies', bench ? `${nzombie} (bench)` : nzombie),
    bench ? row('states', Brain.map((b) => `${b[0]}${counts[b]}`).join(' ')) : '',
    nearest ? row('nearest', `${Brain[nearest[SF.brain]]} ${nearest[SF.speed].toFixed(2)} m/s`) : '',
    nearest ? Limbs.map((l, k) => row(l, nearest[SF.limbStrength + k].toFixed(2)) + bar(nearest[SF.limbStrength + k])).join('') : '',
    lastEvent ? row('last', lastEvent) : '',
  ].join('');
  window.__dw.stats = frame.stats;
  window.__dw.zombies = zs.map((z) => ({ brain: Brain[z[SF.brain]], x: z[SF.x], y: z[SF.y], height: z[SF.height], blood: z[SF.blood], bleed: z[SF.bleed] }));
  window.__dw.simTime = frame.simTime;
  window.__dw.droppedSteps = frame.droppedSteps;
  window.__dw.fps = fps.value;
}

let last = performance.now();
renderer.setAnimationLoop(() => {
  const now = performance.now();
  let dt = Math.min(0.05, (now - last) / 1000);
  last = now;
  const filmed = film?.frame ? film : null;
  if (filming) dt = 0;
  movePlayer(dt);
  worker.postMessage({ type: 'player', x: player.x, y: player.y, yaw: player.yaw });

  const eye = new THREE.Vector3(player.x, player.y, EYE_HEIGHT);
  const [fx, fy, fz] = forward();
  camera.position.copy(eye);
  camera.lookAt(eye.x + fx, eye.y + fy, eye.z + fz);
  const view = window.__dw.view;
  if (gore) gore.viewmodel.visible = !view;
  if (view) {
    const z = view.follow && latest ? [latest.zombies[SF.x], latest.zombies[SF.y], 0] : [0, 0, 0];
    camera.position.set(...view.eye.map((v, k) => v + z[k]));
    camera.lookAt(...view.look.map((v, k) => v + z[k]));
  }

  if (latest) {
    applyPose(latest.pose);
    renderHud(latest);
  }
  if (filmed) {
    for (let left = filmed.dt; left > 1e-6; left -= 1 / 60) gore?.update(Math.min(1 / 60, left), latest.zombies, stateStride);
  } else {
    gore?.update(dt, latest?.zombies, stateStride);
  }
  fps.frames++;
  if (now - fps.last > 500) {
    fps.value = (1000 * fps.frames) / (now - fps.last);
    fps.frames = 0;
    fps.last = now;
  }
  renderer.render(scene, camera);
  if (filmed) {
    film = null;
    filmed.resolve();
  }
});

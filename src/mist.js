// Aerosol: many small soft particles whose whole flight is computed on the GPU from how each was
// launched, so the main thread only writes a launch and never touches a live particle. Each one
// moves under linear drag and gravity, grows, and fades out by its own age.
import * as THREE from 'three';
import { MeshBasicNodeMaterial } from 'three/webgpu';
import {
  attribute, uniform, vec3, vec4, float, exp, length, smoothstep, select, uv, cameraViewMatrix, cameraProjectionMatrix,
} from 'three/tsl';

export class Mist {
  constructor(scene, cap) {
    this.cap = cap;
    this.next = 0;
    this.time = 0;
    this.birth = new Float32Array(cap).fill(-1e9);
    this.life = new Float32Array(cap);
    const quad = new THREE.PlaneGeometry(1, 1);
    const g = new THREE.InstancedBufferGeometry();
    g.index = quad.index;
    g.setAttribute('position', quad.attributes.position);
    g.setAttribute('uv', quad.attributes.uv);
    // launch: origin xyz, birth time; motion: velocity xyz, drag; look: size, life, gravity, growth.
    for (const name of ['launch', 'motion', 'look', 'tint']) {
      g.setAttribute(name, new THREE.InstancedBufferAttribute(new Float32Array(4 * cap), 4).setUsage(THREE.DynamicDrawUsage));
    }
    g.instanceCount = cap;
    this.geometry = g;
    this.dirty = null;

    this.clock = uniform(0);
    const launch = attribute('launch', 'vec4'), motion = attribute('motion', 'vec4');
    const look = attribute('look', 'vec4'), tint = attribute('tint', 'vec4');
    const age = this.clock.sub(launch.w), k = motion.w, grav = look.z;
    // x(t) = x0 + (v + g/k)(1 - e^-kt)/k - (g/k) t, with g pointing down.
    const settle = exp(age.mul(k).negate()).oneMinus().div(k);
    const fall = grav.div(k);
    const center = launch.xyz.add(motion.xyz.mul(settle)).add(vec3(0, 0, fall.mul(settle).sub(fall.mul(age))));
    const alive = age.greaterThanEqual(0).and(age.lessThan(look.y));
    const size = select(alive, look.x.mul(age.mul(look.w).add(1)), float(0));
    const view = cameraViewMatrix.mul(vec4(center, 1));
    const corner = attribute('position', 'vec3').xy.mul(size);
    const m = new MeshBasicNodeMaterial();
    m.vertexNode = cameraProjectionMatrix.mul(vec4(view.xy.add(corner), view.z, view.w));
    const r = length(uv().sub(0.5).mul(2));
    const t = age.div(look.y);
    // Dense at first, thinning as it spreads: opacity falls with age, edges stay soft.
    const fade = smoothstep(float(0), float(0.02), t).mul(t.oneMinus().mul(t.oneMinus()));
    const a = smoothstep(float(0), float(1), r).oneMinus().mul(fade).mul(tint.w);
    m.colorNode = tint.rgb;
    m.opacityNode = a;
    Object.assign(m, { transparent: true, depthWrite: false });
    this.mesh = new THREE.Mesh(g, m);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 2;
    scene.add(this.mesh);
  }

  // Live particles, for pool accounting.
  get n() {
    let n = 0;
    for (let i = 0; i < this.cap; i++) if (this.time - this.birth[i] < this.life[i]) n++;
    return n;
  }

  spawn(p, v, size, life, color, drag, grav, grow, opacity = 0.6) {
    const i = this.next;
    this.next = (i + 1) % this.cap;
    const A = this.geometry.attributes;
    A.launch.setXYZW(i, p.x, p.y, p.z, this.time);
    A.motion.setXYZW(i, v.x, v.y, v.z, Math.max(drag, 1e-3));
    A.look.setXYZW(i, size, life, grav, grow);
    A.tint.setXYZW(i, color.r, color.g, color.b, opacity);
    this.birth[i] = this.time;
    this.life[i] = life;
    this.dirty = this.dirty ? [Math.min(this.dirty[0], i), Math.max(this.dirty[1], i)] : [i, i];
  }

  update(dt) {
    this.time += dt;
    this.clock.value = this.time;
    if (!this.dirty) return;
    const [a, b] = this.dirty;
    for (const attr of Object.values(this.geometry.attributes)) {
      if (!attr.isInstancedBufferAttribute) continue;
      attr.clearUpdateRanges();
      attr.addUpdateRange(4 * a, 4 * (b - a + 1));
      attr.needsUpdate = true;
    }
    this.dirty = null;
  }
}

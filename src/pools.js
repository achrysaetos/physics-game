// Pools of blood on the ground under bodies that lie still. Each pool is a few lobes that bud off
// one another as the volume grows, so the edge creeps outward along the ground in tongues and
// comes out around the body lying in it. One instanced quad per pool; the fragment shader sums
// the lobes into a field whose level set is the edge, bends the normal over the rim so the pool
// has a meniscus and a highlight, darkens toward the deep center, and lets a matte, brown,
// coagulated band creep inward from the edge as the pool ages.
import * as THREE from 'three';
import { MeshStandardNodeMaterial } from 'three/webgpu';
import {
  textureLoad, ivec2, instanceIndex, positionWorld, cameraPosition, vec3, float, int, uniform, smoothstep, mix, clamp, bumpMap, mx_noise_float, varying, pow,
} from 'three/tsl';

export const LOBES = 8;
// Blood standing on concrete settles about 2 mm deep.
export const DEPTH = 0.002;

export function createPools(scene, cap) {
  const data = new Float32Array(4 * (LOBES + 1) * cap);
  const tex = new THREE.DataTexture(data, LOBES + 1, cap, THREE.RGBAFormat, THREE.FloatType);
  tex.needsUpdate = true;
  const clock = uniform(0);

  const slot = varying(instanceIndex.toFloat());
  const row = int(slot);
  const p = positionWorld.xy;
  const meta = textureLoad(tex, ivec2(int(LOBES), row));
  let field = float(0);
  for (let k = 0; k < LOBES; k++) {
    const lobe = textureLoad(tex, ivec2(int(k), row));
    const d = p.sub(meta.xy.add(lobe.xy));
    field = field.add(lobe.z.mul(lobe.z).div(d.dot(d).add(1e-6)));
  }
  // Ragged edge: the field is roughened at two scales before its level set is taken.
  const rough = mx_noise_float(vec3(p.mul(7), slot)).mul(0.25).add(mx_noise_float(vec3(p.mul(24), slot.add(7))).mul(0.1))
    .add(mx_noise_float(vec3(p.mul(90), slot.add(3))).mul(0.025));
  const f = field.mul(rough.add(1));
  const age = clock.sub(meta.z);
  const height = smoothstep(float(1), float(1.9), f);
  // Coagulation starts at the edge within a minute and creeps inward.
  const rim = clamp(age.div(80), 0, 1).mul(0.9);
  const clot = smoothstep(float(1).add(rim), float(1).add(rim.mul(0.5)), f).mul(clamp(age.div(20), 0, 1));
  const fresh = mix(vec3(0.16, 0.006, 0.004), vec3(0.05, 0.002, 0.002), smoothstep(float(1.2), float(4), f));
  const dried = vec3(0.03, 0.009, 0.006);
  // The scene has no environment map, so the wet sheen a pool shows at a glancing angle is
  // added as a Fresnel reflection of the sky, which the coagulated rim does not have.
  const view = cameraPosition.sub(positionWorld).normalize();
  const sheen = pow(float(1).sub(view.z.clamp(0, 1)), 5).mul(0.96).add(0.04).mul(clot.oneMinus()).mul(height.mul(0.6).add(0.4));

  const m = new MeshStandardNodeMaterial();
  m.colorNode = mix(fresh, dried, clot);
  m.roughnessNode = mix(float(0.08), float(0.8), clot);
  m.emissiveNode = vec3(0.11, 0.125, 0.135).mul(sheen);
  m.metalness = 0;
  m.normalNode = bumpMap(height.mul(DEPTH * 1500), float(1));
  m.opacityNode = smoothstep(float(0.96), float(1.04), f);
  Object.assign(m, { transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1 });

  const mesh = new THREE.InstancedMesh(new THREE.PlaneGeometry(1, 1), m, cap);
  mesh.count = cap;
  mesh.frustumCulled = false;
  mesh.receiveShadow = true;
  mesh.renderOrder = -1;
  const hidden = new THREE.Matrix4().makeScale(0, 0, 0);
  for (let i = 0; i < cap; i++) mesh.setMatrixAt(i, hidden);
  scene.add(mesh);

  const _m = new THREE.Matrix4();
  return {
    mesh,
    // lobes: [{ x, y, r }] relative to center (meters); born: sim time the pool started.
    put(i, center, lobes, born) {
      const o = 4 * (LOBES + 1) * i;
      let extent = 0.05;
      for (let k = 0; k < LOBES; k++) {
        const l = lobes[k];
        data.set(l ? [l.x, l.y, l.r, 0] : [0, 0, 0, 0], o + 4 * k);
        // The field of a lobe falls to the edge level at about 1.3 r once the others add in.
        if (l) extent = Math.max(extent, Math.hypot(l.x, l.y) + 2 * l.r);
      }
      data.set([center.x, center.y, born, extent], o + 4 * LOBES);
      tex.needsUpdate = true;
      mesh.setMatrixAt(i, _m.makeScale(2 * extent, 2 * extent, 1).setPosition(center.x, center.y, 0.003));
      mesh.instanceMatrix.needsUpdate = true;
    },
    hide(i) {
      mesh.setMatrixAt(i, hidden);
      mesh.instanceMatrix.needsUpdate = true;
    },
    setTime(t) { clock.value = t; },
  };
}

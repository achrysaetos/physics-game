// One skinned body per zombie. Each bone's world matrix is its MuJoCo body's first geom pose,
// copied straight from the physics pose every frame; three.js skins on the GPU. Further away a
// zombie draws fewer triangles over the same vertices, skeleton and material (LEVELS), and a
// much coarser skin always casts its shadow: in SHADOW_LAYER it is seen only by the sun's camera.
import * as THREE from 'three';
import { bodyGeometry } from './body.js';
import { hairGeometry } from './hair.js';
import { turn, normalDeltas } from './correctives.js';
import { attribute, uniform, positionLocal, normalLocal, vec3, float, select, abs, cross, max } from 'three/tsl';

const ZOMBIE_GROUP = 1;
// The correctives packed per vertex into vec4 attributes corr0, corr1, ...: nf displacements of
// three components, nf normal turns of two (src/correctives.js), then the pair of bones that
// drives them (-1 for none). They share one interleaved buffer: WebGPU on Apple GPUs allows only
// 8 vertex buffers per pipeline, and a buffer each would take the skinned body past it.
export const correctiveStride = (C) => 4 * Math.ceil((5 * C.nf + 1) / 4);
export function correctiveData(C, verts) {
  const nf = C.nf, stride = correctiveStride(C), data = new Float32Array(stride * verts.length);
  verts.forEach((v, i) => {
    const o = stride * i;
    data[o + 5 * nf] = v >= 0 ? C.pair[v] : -1;
    if (!(C.pair[v] >= 0)) return;
    for (let c = 0; c < 3 * nf; c++) data[o + c] = C.D[v * 3 * nf + c];
    for (let c = 0; c < 2 * nf; c++) data[o + 3 * nf + c] = C.N[v * 2 * nf + c];
  });
  return data;
}
export function setCorrectives(geometry, C, data) {
  const buffer = new THREE.InterleavedBuffer(data, correctiveStride(C));
  for (let k = 0; k < buffer.stride / 4; k++) geometry.setAttribute(`corr${k}`, new THREE.InterleavedBufferAttribute(buffer, 4, 4 * k));
  return buffer;
}

// Distance in meters at which each detail level takes over: full, then the asset's lods in order.
const LEVELS = [0, 1, 3.5], HYSTERESIS = 0.3;
// Beyond this the crop is a few pixels and the scalp's own texture stands in for it.
const HAIR_REACH = 6;
export const SHADOW_LAYER = 2;

const loadTexture = (base, name, srgb) => {
  const t = new THREE.TextureLoader().load(new URL(name, base).href);
  if (srgb) t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 4;
  return t;
};

export function loadSkin(base) {
  return { map: loadTexture(base, 'skin.png', true), normalMap: loadTexture(base, 'skin-normal.png'), roughnessMap: loadTexture(base, 'skin-mat.png') };
}

export async function loadWoundAtlas(base) {
  const meta = await (await fetch(new URL('wounds.json', base))).json();
  return { map: loadTexture(base, 'wounds.png', true), normalMap: loadTexture(base, 'wounds-normal.png'), tiles: meta.tiles };
}

export function createZombieBodies({ scene, asset, fit, nzombie, boneBodyIds, geomInfo, infoStride, material }) {
  const ngeom = geomInfo.length / infoStride;
  const firstGeom = new Map();
  for (let g = ngeom - 1; g >= 0; g--) firstGeom.set(geomInfo[infoStride * g + 8], g);
  const nb = fit.boneBody.length;
  const geometry = bodyGeometry(asset, fit);
  const C = asset.correctives;
  if (C) C.N = normalDeltas(C, fit.position, fit.normal, asset.index);
  if (C) setCorrectives(geometry, C, correctiveData(C, Array.from({ length: asset.meta.vertices }, (_, v) => v)));
  // Each zombie's corrective features, pair by pair, as uniforms for its materials and as numbers
  // for skinning on the CPU.
  const turnBones = C ? C.between.map(([a, b]) => [fit.segments.indexOf(a), fit.segments.indexOf(b)]) : [];
  const np = turnBones.length;
  const features = new Float32Array(nzombie * np * (C?.nf ?? 0));
  const featureUniforms = Array.from({ length: nzombie }, () => (C ? turnBones.map(() => Array.from({ length: C.nf }, () => uniform(0))) : null));
  const over = (index) => {
    const g = new THREE.BufferGeometry();
    for (const [name, a] of Object.entries(geometry.attributes)) g.setAttribute(name, a);
    return g.setIndex(new THREE.BufferAttribute(index, 1));
  };
  // The drawn levels, then the shadow's skin.
  const geometries = [geometry, ...asset.lods.map(over), over(asset.shadowIndex)];
  const lowest = geometries.length - 2, shadow = lowest + 1;
  const [hairNear, hairFar] = hairGeometry(asset, fit);
  const bodySegments = [];

  const zombies = [];
  for (let z = 0; z < nzombie; z++) {
    const bones = [], boneGeom = new Int32Array(nb);
    for (let b = 0; b < nb; b++) {
      const bone = new THREE.Bone();
      bone.matrixAutoUpdate = false;
      bone.matrixWorldAutoUpdate = false;
      bones.push(bone);
      boneGeom[b] = firstGeom.get(boneBodyIds[z * nb + b]) ?? -1;
    }
    for (const h of fit.helpers) boneGeom[h.bone] = -1;
    const skeleton = new THREE.Skeleton(bones, fit.boneInverses.map((m) => m.clone()));
    const segs = new Map();
    for (let b = 0; b < nb; b++) segs.set(boneBodyIds[z * nb + b], [...(segs.get(boneBodyIds[z * nb + b]) ?? []), b]);
    bodySegments.push(segs);
    const meshes = geometries.map((g, level) => {
      const m = new THREE.SkinnedMesh(g, material);
      m.bind(skeleton, new THREE.Matrix4());
      m.frustumCulled = false;
      m.visible = level === 0 || level === shadow;
      m.castShadow = level === shadow;
      m.receiveShadow = level !== shadow;
      m.userData.zombie = z;
      scene.add(m);
      return m;
    });
    meshes[shadow].layers.set(SHADOW_LAYER);
    // Its material comes with the zombie's blood layer (src/wounds.js).
    const hair = new THREE.SkinnedMesh(hairNear);
    hair.bind(skeleton, new THREE.Matrix4());
    hair.frustumCulled = false;
    hair.receiveShadow = true;
    scene.add(hair);
    zombies.push({ mesh: meshes[0], meshes, hair, level: 0, bones, boneGeom });
  }

  const _q = new THREE.Quaternion(), _p = new THREE.Vector3(), _s = new THREE.Vector3(1, 1, 1);
  // A helper's skinning matrix: the two segments' rotations halved, and their shared joint where
  // the two carry it on average. Its inverse bind matrix is the identity.
  const _ka = new THREE.Matrix4(), _kb = new THREE.Matrix4(), _qa = new THREE.Quaternion(), _qb = new THREE.Quaternion();
  const _ja = new THREE.Vector3(), _jb = new THREE.Vector3();
  function helperMatrix(z, h) {
    const inv = fit.boneInverses;
    _ka.multiplyMatrices(z.bones[h.parent].matrixWorld, inv[h.parent]);
    _kb.multiplyMatrices(z.bones[h.child].matrixWorld, inv[h.child]);
    _qa.setFromRotationMatrix(_ka);
    _qb.setFromRotationMatrix(_kb);
    _qa.slerp(_qb, 0.5);
    _ja.copy(h.joint).applyMatrix4(_ka);
    _jb.copy(h.joint).applyMatrix4(_kb);
    const m = z.bones[h.bone].matrixWorld.makeRotationFromQuaternion(_qa);
    _ja.add(_jb).multiplyScalar(0.5).sub(_jb.copy(h.joint).applyMatrix4(m));
    m.setPosition(_ja);
  }
  const _turn = [0, 0, 0];
  function correctiveFeatures(zi, z, on) {
    const inv = fit.boneInverses;
    turnBones.forEach(([a, b], p) => {
      _ka.multiplyMatrices(z.bones[a].matrixWorld, inv[a]);
      _kb.multiplyMatrices(z.bones[b].matrixWorld, inv[b]);
      const f = C.features(turn(_ka.elements, _kb.elements, _turn)), o = (np * zi + p) * C.nf, u = featureUniforms[zi][p];
      for (let j = 0; j < C.nf; j++) u[j].value = features[o + j] = on ? f[j] : 0;
    });
  }
  const stats = { updateMs: 0 };
  const normalTurns = uniform(1);
  const frustum = new THREE.Frustum(), _sphere = new THREE.Sphere(new THREE.Vector3(), 1.2);
  return {
    stats,
    zombies,
    // False skins without the correctives, to compare.
    correcting: true,
    // 0 leaves the corrected skin's normals as modelled, to compare.
    normalTurns,
    levels: [...LEVELS],
    hairReach: HAIR_REACH,
    // From this level of detail on the crop draws fewer shells.
    hairFarLevel: 1,
    // Bumped with every new pose, so callers caching bone matrices know when theirs are stale.
    poseVersion: 0,
    geometry,
    segments: fit.segments,
    segmentsOfBody: (z, bodyId) => bodySegments[z].get(bodyId) ?? [],
    isZombieGeom: (g) => geomInfo[infoStride * g + 9] === ZOMBIE_GROUP,

    // Copies the pose into the bones and picks each zombie's detail level. Skinned meshes are not
    // culled by three.js (their bind-space bounds do not follow the bones), so zombies outside
    // the view are hidden here from a sphere around the pelvis.
    update(pose, camera) {
      const t0 = performance.now();
      this.poseVersion++;
      camera.updateMatrixWorld();
      frustum.setFromProjectionMatrix(_m.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse));
      zombies.forEach((z, zi) => {
        for (let b = 0; b < nb; b++) {
          const g = z.boneGeom[b];
          if (g < 0) continue;
          const o = 7 * g;
          _p.set(pose[o], pose[o + 1], pose[o + 2]);
          _q.set(pose[o + 4], pose[o + 5], pose[o + 6], pose[o + 3]);
          z.bones[b].matrixWorld.compose(_p, _q, _s);
        }
        for (const h of fit.helpers) helperMatrix(z, h);
        if (C) correctiveFeatures(zi, z, this.correcting);
        _sphere.center.setFromMatrixPosition(z.bones[0].matrixWorld);
        const d = _sphere.center.distanceTo(camera.position);
        let level = 0;
        while (level < lowest && d > this.levels[level + 1] + (level + 1 > z.level ? HYSTERESIS : -HYSTERESIS)) level++;
        z.level = level;
        const seen = frustum.intersectsSphere(_sphere);
        for (let k = 0; k <= lowest; k++) z.meshes[k].visible = seen && k === level;
        z.hair.visible = seen && d < this.hairReach;
        z.hair.geometry = level < this.hairFarLevel ? hairNear : hairFar;
      });
      stats.updateMs = performance.now() - t0;
    },

    // Makes material, drawn on zombie z's skinned meshes, move and turn the skin by its
    // correctives before skinning; its geometry must carry the corrective attributes.
    correct(material, z) {
      if (!C) return;
      const u = featureUniforms[z], nf = C.nf, per = 5 * nf + 1;
      const comps = [];
      for (let k = 0; k < Math.ceil(per / 4); k++) { const a = attribute(`corr${k}`, 'vec4'); comps.push(a.x, a.y, a.z, a.w); }
      const pair = comps[per - 1];
      // Each pair's share: 1 for the vertex's own pair, 0 for the others and for none.
      const share = u.map((_, p) => max(float(0), float(1).sub(abs(pair.sub(p)))));
      const f = Array.from({ length: nf }, (_, j) => u.reduce((acc, uj, p) => acc.add(uj[j].mul(share[p])), float(0)));
      let disp = vec3(0, 0, 0), turnT = float(0), turnB = float(0);
      for (let j = 0; j < nf; j++) {
        disp = disp.add(vec3(comps[3 * j], comps[3 * j + 1], comps[3 * j + 2]).mul(f[j]));
        turnT = turnT.add(comps[3 * nf + 2 * j].mul(f[j]));
        turnB = turnB.add(comps[3 * nf + 2 * j + 1].mul(f[j]));
      }
      const setup = material.setupPosition;
      material.setupPosition = function (builder) {
        const n = normalLocal.normalize();
        const a = select(abs(n.x).lessThan(0.9), vec3(1, 0, 0), vec3(0, 1, 0));
        const t = a.sub(n.mul(a.dot(n))).normalize(), b = cross(n, t);
        normalLocal.assign(n.add(t.mul(turnT.mul(normalTurns))).add(b.mul(turnB.mul(normalTurns))).normalize());
        positionLocal.addAssign(disp);
        return setup.call(this, builder);
      };
    },
    // Gives geometry the corrective attributes of verts (-1 for none), in an interleaved buffer
    // whose row i is correctiveData of verts[i].
    setCorrectives: C ? (g, verts) => setCorrectives(g, C, correctiveData(C, verts)) : null,
    correctiveData: C ? (verts) => correctiveData(C, verts) : null,

    // Bind-space position of vertex i of zombie z with its corrective for the pose now.
    bindPosition(z, i, out) {
      out.fromArray(geometry.attributes.position.array, 3 * i);
      const p = C ? C.pair[i] : -1;
      if (p < 0) return out;
      const o = (np * z + p) * C.nf, q = i * 3 * C.nf;
      for (let j = 0; j < C.nf; j++) {
        const f = features[o + j];
        out.x += f * C.D[q + 3 * j];
        out.y += f * C.D[q + 3 * j + 1];
        out.z += f * C.D[q + 3 * j + 2];
      }
      return out;
    },

    // Where vertex i of zombie z is now, skinned on the CPU the way the GPU does it (without the
    // correctives when corrected is false).
    vertex(z, i, out, corrected = true) {
      const { skinIndex, skinWeight } = asset;
      const sk = zombies[z].mesh.skeleton;
      if (corrected) this.bindPosition(z, i, _p);
      else _p.fromArray(geometry.attributes.position.array, 3 * i);
      out.set(0, 0, 0);
      for (let k = 0; k < 4; k++) {
        const w = skinWeight[4 * i + k];
        if (!w) continue;
        const b = skinIndex[4 * i + k];
        _m.multiplyMatrices(sk.bones[b].matrixWorld, sk.boneInverses[b]);
        out.addScaledVector(_v.copy(_p).applyMatrix4(_m), w / 255);
      }
      return out;
    },
  };
}
const _m = new THREE.Matrix4(), _v = new THREE.Vector3();

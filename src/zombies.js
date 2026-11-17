// One skinned body per zombie. Each bone's world matrix is its MuJoCo body's first geom pose,
// copied straight from the physics pose every frame; three.js skins on the GPU. Further away a
// zombie draws fewer triangles over the same vertices, skeleton and material (LEVELS), and the
// lowest level always casts the shadow: in SHADOW_LAYER it is seen only by the sun's camera.
import * as THREE from 'three';
import { bodyGeometry } from './body.js';
import { hairGeometry } from './hair.js';

const ZOMBIE_GROUP = 1;
// Distance in meters at which each detail level takes over: full, then the asset's lods in order.
const LEVELS = [0, 1.5, 6], HYSTERESIS = 0.3;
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
  const geometries = [geometry, ...asset.lods.map((index) => {
    const g = new THREE.BufferGeometry();
    for (const [name, a] of Object.entries(geometry.attributes)) g.setAttribute(name, a);
    return g.setIndex(new THREE.BufferAttribute(index, 1));
  })];
  const lowest = geometries.length - 1;
  const hairGeom = hairGeometry(asset, fit);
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
      m.visible = level === 0 || level === lowest;
      m.castShadow = level === lowest;
      m.receiveShadow = true;
      m.userData.zombie = z;
      scene.add(m);
      return m;
    });
    meshes[lowest].layers.set(SHADOW_LAYER);
    // Its material comes with the zombie's blood layer (src/wounds.js).
    const hair = new THREE.SkinnedMesh(hairGeom);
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
  const stats = { updateMs: 0 };
  const frustum = new THREE.Frustum(), _sphere = new THREE.Sphere(new THREE.Vector3(), 1.2);
  return {
    stats,
    zombies,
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
      for (const z of zombies) {
        for (let b = 0; b < nb; b++) {
          const g = z.boneGeom[b];
          if (g < 0) continue;
          const o = 7 * g;
          _p.set(pose[o], pose[o + 1], pose[o + 2]);
          _q.set(pose[o + 4], pose[o + 5], pose[o + 6], pose[o + 3]);
          z.bones[b].matrixWorld.compose(_p, _q, _s);
        }
        for (const h of fit.helpers) helperMatrix(z, h);
        _sphere.center.setFromMatrixPosition(z.bones[0].matrixWorld);
        const d = _sphere.center.distanceTo(camera.position);
        let level = 0;
        while (level < lowest && d > LEVELS[level + 1] + (level + 1 > z.level ? HYSTERESIS : -HYSTERESIS)) level++;
        z.level = level;
        const seen = frustum.intersectsSphere(_sphere);
        z.meshes.forEach((m, k) => { if (k < lowest) m.visible = seen && k === level; });
        z.hair.visible = seen && level < lowest;
        z.meshes[lowest].layers.set(seen && level === lowest ? 0 : SHADOW_LAYER);
      }
      stats.updateMs = performance.now() - t0;
    },

    // Where vertex i of zombie z is now, skinned on the CPU the way the GPU does it.
    vertex(z, i, out) {
      const { skinIndex, skinWeight } = asset;
      const sk = zombies[z].mesh.skeleton;
      out.set(0, 0, 0);
      _p.fromArray(geometry.attributes.position.array, 3 * i);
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

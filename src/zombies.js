// One skinned body per zombie. Each bone's world matrix is its MuJoCo body's first geom pose,
// copied straight from the physics pose every frame; three.js skins on the GPU.
import * as THREE from 'three';
import { bodyGeometry } from './body.js';

const ZOMBIE_GROUP = 1;

export function skinMaterial(base) {
  const load = (name, srgb) => {
    const t = new THREE.TextureLoader().load(new URL(name, base).href);
    if (srgb) t.colorSpace = THREE.SRGBColorSpace;
    t.anisotropy = 4;
    return t;
  };
  return new THREE.MeshStandardMaterial({
    map: load('skin.png', true), normalMap: load('skin-normal.png'), roughnessMap: load('skin-mat.png'), roughness: 1,
  });
}

export function createZombieBodies({ scene, asset, fit, nzombie, boneBodyIds, geomInfo, infoStride, material }) {
  const ngeom = geomInfo.length / infoStride;
  const firstGeom = new Map();
  for (let g = ngeom - 1; g >= 0; g--) firstGeom.set(geomInfo[infoStride * g + 8], g);
  const nb = fit.boneBody.length;
  const geometry = bodyGeometry(asset, fit);
  const mat = material;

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
    const skeleton = new THREE.Skeleton(bones, fit.boneInverses.map((m) => m.clone()));
    const mesh = new THREE.SkinnedMesh(geometry, mat);
    mesh.bind(skeleton, new THREE.Matrix4());
    mesh.frustumCulled = false;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    mesh.userData.zombie = z;
    scene.add(mesh);
    zombies.push({ mesh, bones, boneGeom });
  }

  const _q = new THREE.Quaternion(), _p = new THREE.Vector3(), _s = new THREE.Vector3(1, 1, 1);
  return {
    zombies,
    geometry,
    isZombieGeom: (g) => geomInfo[infoStride * g + 9] === ZOMBIE_GROUP,

    update(pose) {
      for (const z of zombies) {
        for (let b = 0; b < nb; b++) {
          const g = z.boneGeom[b];
          if (g < 0) continue;
          const o = 7 * g;
          _p.set(pose[o], pose[o + 1], pose[o + 2]);
          _q.set(pose[o + 4], pose[o + 5], pose[o + 6], pose[o + 3]);
          z.bones[b].matrixWorld.compose(_p, _q, _s);
        }
      }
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

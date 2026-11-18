// The zombie's visible body: the MakeHuman mesh built by scripts/build-body.mjs, fitted at load
// time to the MuJoCo model's rest pose and skinned to its bodies (one bone per body, driven by
// that body's first geom). Segments, bodies and fit points are matched by body name, so bodies the
// asset does not know are ignored and missing ones fall back to their parent's bone.
import * as THREE from 'three';
import { parseCorrectives } from './correctives.js';

// Where the visible shoulders and head sit relative to the collision skeleton. The humanoid's
// shoulders are 13 cm below its head center, about 9 cm less than an adult's, so the neck gets
// some length back from both ends.
const SHOULDER_DROP = 0.025;
const HEAD_RAISE = 0.035;
// Cross-section scale per segment against MakeHuman's average adult, [lateral, front-to-back].
const GIRTH = {
  pelvis: [0.92, 0.9], waist_lower: [0.86, 0.78], torso: [0.97, 0.86], head: [0.97, 0.97],
  thigh: [0.82, 0.82], shin: [0.82, 0.82], foot: [0.95, 0.95],
  upper_arm: [0.9, 0.9], lower_arm: [0.92, 0.92], hand: [0.95, 0.95],
};
const PARENT = {
  waist_lower: 'pelvis', torso: 'waist_lower', head: 'torso',
  thigh_right: 'pelvis', shin_right: 'thigh_right', foot_right: 'shin_right',
  thigh_left: 'pelvis', shin_left: 'thigh_left', foot_left: 'shin_left',
  upper_arm_right: 'torso', lower_arm_right: 'upper_arm_right', hand_right: 'lower_arm_right',
  upper_arm_left: 'torso', lower_arm_left: 'upper_arm_left', hand_left: 'lower_arm_left',
};

const v3 = (a) => new THREE.Vector3(a[0], a[1], a[2]);
const num = (s, n) => (s == null ? null : s.trim().split(/\s+/).map(Number).slice(0, n));

// mju_quatZ2Vec: the minimal rotation taking +z to vec, and a half turn about x when vec is -z.
function quatZ2Vec(vec) {
  const v = vec.clone().normalize();
  const axis = new THREE.Vector3(-v.y, v.x, 0), s = axis.length();
  if (s < 1e-14) return v.z < 0 ? new THREE.Quaternion(1, 0, 0, 0) : new THREE.Quaternion();
  return new THREE.Quaternion().setFromAxisAngle(axis.divideScalar(s), Math.atan2(s, v.z));
}

// Rest pose of an MJCF model: each body's world matrix, its joints' anchor points and its geoms'
// frames, with <default> classes resolved the way MuJoCo resolves them.
export function restSkeleton(xml) {
  const doc = new DOMParser().parseFromString(xml, 'application/xml');
  const defaults = new Map();
  const walkDefaults = (el, parent) => {
    const name = el.getAttribute('class') ?? 'main';
    const own = {};
    for (const child of el.children) if (child.tagName !== 'default') own[child.tagName] = child;
    defaults.set(name, { parent, own });
    for (const child of el.children) if (child.tagName === 'default') walkDefaults(child, name);
  };
  for (const el of doc.querySelectorAll('mujoco > default')) walkDefaults(el, null);
  const attr = (el, cls, name) => {
    if (el.hasAttribute(name)) return el.getAttribute(name);
    for (let c = cls; c; c = defaults.get(c)?.parent) {
      const d = defaults.get(c)?.own[el.tagName];
      if (d?.hasAttribute(name)) return d.getAttribute(name);
    }
    return null;
  };
  const frameOf = (el, cls) => {
    const fromto = num(attr(el, cls, 'fromto'), 6);
    if (fromto) {
      const a = v3(fromto), b = v3(fromto.slice(3));
      // MuJoCo points a fromto geom's z axis from 'to' back to 'from'.
      return new THREE.Matrix4().compose(a.clone().add(b).multiplyScalar(0.5), quatZ2Vec(a.clone().sub(b)), new THREE.Vector3(1, 1, 1));
    }
    const pos = v3(num(attr(el, cls, 'pos'), 3) ?? [0, 0, 0]);
    const q = num(attr(el, cls, 'quat'), 4), z = num(attr(el, cls, 'zaxis'), 3);
    const quat = q ? new THREE.Quaternion(q[1], q[2], q[3], q[0]).normalize() : z ? quatZ2Vec(v3(z)) : new THREE.Quaternion();
    return new THREE.Matrix4().compose(pos, quat, new THREE.Vector3(1, 1, 1));
  };

  const bodies = new Map();
  const walkBody = (el, parent, world, inherited) => {
    const cls = el.getAttribute('childclass') ?? inherited;
    const local = new THREE.Matrix4().compose(v3(num(el.getAttribute('pos'), 3) ?? [0, 0, 0]),
      (() => { const q = num(el.getAttribute('quat'), 4); return q ? new THREE.Quaternion(q[1], q[2], q[3], q[0]).normalize() : new THREE.Quaternion(); })(),
      new THREE.Vector3(1, 1, 1));
    const m = world.clone().multiply(local);
    const name = el.getAttribute('name');
    const kids = [...el.children];
    const elCls = (c) => c.getAttribute('class') ?? cls;
    bodies.set(name, {
      name, parent, world: m,
      joints: kids.filter((c) => c.tagName === 'joint').map((c) => v3(num(attr(c, elCls(c), 'pos'), 3) ?? [0, 0, 0]).applyMatrix4(m)),
      geoms: kids.filter((c) => c.tagName === 'geom').map((c) => m.clone().multiply(frameOf(c, elCls(c)))),
      radius: (() => { const g = kids.find((c) => c.tagName === 'geom'); return g ? num(attr(g, elCls(g), 'size'), 1)?.[0] ?? 0 : 0; })(),
    });
    for (const c of kids) if (c.tagName === 'body') walkBody(c, name, m, cls);
  };
  for (const el of doc.querySelectorAll('worldbody > body')) walkBody(el, null, new THREE.Matrix4(), 'main');
  return bodies;
}

// Fit points on the MuJoCo skeleton for each segment's bone, [from, to]. J holds MakeHuman's joints.
function mujocoBones(rest, J) {
  const origin = (n) => new THREE.Vector3().setFromMatrixPosition(rest.get(n).world);
  const jp = (n) => (rest.get(n).joints[0] ?? origin(n)).clone();
  const local = (n, x, y, z) => new THREE.Vector3(x, y, z).applyMatrix4(rest.get(n).world);
  const shoulders = jp('upper_arm_right').add(jp('upper_arm_left')).multiplyScalar(0.5).add(new THREE.Vector3(0, 0, -SHOULDER_DROP));
  const out = {
    pelvis: [jp('thigh_right').add(jp('thigh_left')).multiplyScalar(0.5), jp('pelvis')],
    waist_lower: [jp('pelvis'), jp('waist_lower')],
    torso: [jp('waist_lower'), shoulders],
    head: [
      shoulders.clone().add(v3(J.neck).sub(v3(J['r-shoulder']).add(v3(J['l-shoulder'])).multiplyScalar(0.5))),
      origin('head').add(new THREE.Vector3(0, 0, rest.get('head').radius + HEAD_RAISE - (J['head-top'][2] - J['head-2'][2]))),
    ],
  };
  for (const side of ['right', 'left']) {
    const hand = origin(`hand_${side}`), dir = hand.clone().sub(origin(`lower_arm_${side}`)).normalize();
    const wrist = hand.clone().addScaledVector(dir, -0.045);
    Object.assign(out, {
      [`thigh_${side}`]: [jp(`thigh_${side}`), jp(`shin_${side}`)],
      [`shin_${side}`]: [jp(`shin_${side}`), jp(`foot_${side}`)],
      [`foot_${side}`]: [jp(`foot_${side}`), local(`foot_${side}`, 0.09, 0, -0.01)],
      [`upper_arm_${side}`]: [jp(`upper_arm_${side}`), jp(`lower_arm_${side}`)],
      [`lower_arm_${side}`]: [jp(`lower_arm_${side}`), wrist],
      [`hand_${side}`]: [wrist, hand.clone().addScaledVector(dir, 0.05)],
    });
  }
  return out;
}

// An orthonormal frame [secondary, axis x secondary, axis] for a bone, by its roll rule.
function boneFrame(from, to, roll, parentFrame) {
  const axis = to.clone().sub(from).normalize();
  let ref;
  if (roll === 'parent' && parentFrame) {
    const pAxis = new THREE.Vector3().setFromMatrixColumn(parentFrame, 2);
    ref = new THREE.Vector3().setFromMatrixColumn(parentFrame, 0).applyQuaternion(new THREE.Quaternion().setFromUnitVectors(pAxis, axis));
  } else {
    ref = roll === 'up' ? new THREE.Vector3(0, 0, 1) : new THREE.Vector3(1, 0, 0);
  }
  const u = ref.addScaledVector(axis, -ref.dot(axis)).normalize();
  const w = new THREE.Vector3().crossVectors(axis, u);
  return new THREE.Matrix4().makeBasis(u, w, axis);
}

// The body asset, with the shoulders' fitted weights (scripts/fit-shoulders.mjs) and the neck's
// over the modelled ones, and the shoulders' and neck's correctives: skinIndex and skinWeight
// skin the mesh, heaviest bone first, and fitIndex and fitWeight shape the bind pose from
// MakeHuman's.
export async function loadBodyAsset(base) {
  const [meta, bin, shoulders, correctives, neck] = await Promise.all([
    fetch(new URL('body.json', base)).then((r) => r.json()),
    fetch(new URL('body.bin', base)).then((r) => r.arrayBuffer()),
    fetch(new URL('shoulders.json', base)).then((r) => (r.ok ? r.json() : null)),
    fetch(new URL('correctives.json', base)).then((r) => (r.ok ? r.json() : null)),
    fetch(new URL('neck.json', base)).then((r) => (r.ok ? r.json() : null)),
  ]);
  const n = meta.vertices, t = meta.triangles;
  let o = 0;
  const take = (Type, count) => { const a = new Type(bin, o, count); o += count * Type.BYTES_PER_ELEMENT; return a; };
  const asset = {
    meta,
    position: take(Float32Array, 3 * n), normal: take(Float32Array, 3 * n), uv: take(Float32Array, 2 * n),
    fitIndex: take(Uint8Array, 4 * n), fitWeight: take(Uint8Array, 4 * n), cloth: take(Uint8Array, n), hair: take(Uint8Array, n),
    index: (o += (4 - ((2 * n) % 4)) % 4, take(Uint32Array, 3 * t)),
    lods: meta.lodTriangles.map((n) => take(Uint32Array, 3 * n)),
    helpers: [...(shoulders?.helpers ?? []), { name: 'neck', between: ['torso', 'head'] }],
  };
  const files = [correctives, neck].filter(Boolean);
  asset.correctives = files.length ? parseCorrectives(files, n) : null;
  asset.shadowIndex = meta.shadowLod ? asset.lods.pop() : null;
  asset.skinIndex = Uint8Array.from(asset.fitIndex);
  asset.skinWeight = Uint8Array.from(asset.fitWeight);
  for (const [v, ...iw] of shoulders?.weights ?? []) {
    const order = [0, 1, 2, 3].sort((a, b) => iw[2 * b + 1] - iw[2 * a + 1]);
    order.forEach((j, k) => {
      asset.skinIndex[4 * v + k] = iw[2 * j];
      asset.skinWeight[4 * v + k] = iw[2 * j + 1];
    });
  }
  // After the shoulders: their fit started from the modelled weights and handed the lower neck,
  // which it reaches, back its modelled split between head and chest.
  const segs = meta.segments.map((s) => s.name);
  neckWeights(asset, meta.joints, { head: segs.indexOf('head'), chest: segs.indexOf('torso'), neck: segs.length + asset.helpers.length - 1 });
  return asset;
}

// The modelled weights give skin to the nearest bone line, and the chest's line ends at the neck
// joint just behind the chin, so the mouth and jaw went with the chest and folded through the
// throat when the head bowed. The head takes all the skin above the line from the chin's
// underside to the base of the skull. Below it the neck blends into the chest over band m,
// through a helper bone that turns half as far as the head (src/zombies.js): a vertex x of the
// way up goes (1-x)^2 with the chest, 2x(1-x) with the helper and x^2 with the head, so the neck
// bends along an arc instead of folding where the chest's and head's chords cross. The share
// that goes with the head (head plus half the helper) only grows, so applying it twice changes
// nothing. bones: the indices of head, chest and the neck helper.
export const NECK_BAND = 0.05;
export function neckWeights({ position: P, skinIndex: I, skinWeight: W }, J, { head, chest, neck }, band = NECK_BAND) {
  const back = J.neck[0] - 0.05, slope = (J.head[2] - J.jaw[2]) / (back - J.jaw[0]);
  for (let v = 0; v < P.length / 3; v++) {
    let h = 0, rest = 0;
    for (let k = 0; k < 4; k++) {
      const b = I[4 * v + k], w = W[4 * v + k] / 255;
      if (b === head) h += w;
      else if (b === neck) h += w / 2;
      else if (b !== chest) rest += w;
    }
    if (rest || h === 1) continue;
    const t = Math.min(1, Math.max(0, 1 + (P[3 * v + 2] - (J.jaw[2] + slope * (P[3 * v] - J.jaw[0]))) / band));
    const x = Math.max(h, t * t * (3 - 2 * t));
    if (!x) continue;
    const w = [[chest, (1 - x) ** 2], [neck, 2 * x * (1 - x)], [head, x * x]].map(([b, f]) => [b, Math.round(255 * f)]).sort((a, b) => b[1] - a[1]);
    w[0][1] += 255 - w[0][1] - w[1][1] - w[2][1];
    I.set([w[0][0], w[1][0], w[2][0], 0], 4 * v);
    W.set([w[0][1], w[1][1], w[2][1], 0], 4 * v);
  }
}

// Fits the asset to the rest skeleton. Returns the bind-space geometry (MakeHuman's pose at the
// model's proportions), the MuJoCo body each segment is skinned to, and each bone's inverse bind
// matrix relative to that body's first geom.
export function fitBody(asset, rest) {
  const segs = asset.meta.segments;
  const mj = mujocoBones(rest, asset.meta.joints);
  const present = (name) => rest.has(name) && rest.get(name).geoms.length > 0;
  const boneBody = segs.map((s) => {
    let name = s.name;
    while (name && !present(name)) name = PARENT[name] ?? null;
    return name ?? [...rest.keys()][0];
  });

  const fit = segs.map((s) => ({ seg: s, P: null, A: null, Fmh: null, Fmj: null }));
  const byName = new Map(fit.map((f) => [f.seg.name, f]));
  const order = [...fit].sort((a, b) => depth(a.seg.name) - depth(b.seg.name));
  function depth(n) { let d = 0; for (let p = PARENT[n]; p; p = PARENT[p]) d++; return d; }
  for (const f of order) {
    const s = f.seg, parent = byName.get(PARENT[s.name]);
    const p0 = v3(s.from), p1 = v3(s.to);
    const [q0, q1] = mj[s.name] ?? [p0, p1];
    f.Fmh = boneFrame(p0, p1, s.roll, parent?.Fmh);
    f.Fmj = boneFrame(q0, q1, s.roll, parent?.Fmj);
    const girth = GIRTH[s.name.replace(/_(left|right)$/, '')] ?? [1, 1];
    const D = new THREE.Matrix4().makeScale(girth[1], girth[0], q1.distanceTo(q0) / p1.distanceTo(p0));
    const linear = f.Fmh.clone().multiply(D).multiply(f.Fmh.clone().transpose());
    const c = parent ? p0.clone().applyMatrix4(parent.P) : p0.clone();
    // P: MakeHuman space to bind space (scale about the joint, keep MakeHuman's orientation).
    f.P = new THREE.Matrix4().makeTranslation(c.x, c.y, c.z).multiply(linear).multiply(new THREE.Matrix4().makeTranslation(-p0.x, -p0.y, -p0.z));
    // A: bind space to the MuJoCo rest pose, rigid.
    const R = f.Fmj.clone().multiply(f.Fmh.clone().transpose());
    f.A = new THREE.Matrix4().makeTranslation(q0.x, q0.y, q0.z).multiply(R).multiply(new THREE.Matrix4().makeTranslation(-c.x, -c.y, -c.z));
    f.normal = new THREE.Matrix3().getNormalMatrix(f.P);
  }

  const n = asset.meta.vertices;
  const position = new Float32Array(3 * n), normal = new Float32Array(3 * n);
  const p = new THREE.Vector3(), q = new THREE.Vector3(), nn = new THREE.Vector3(), acc = new THREE.Vector3(), accN = new THREE.Vector3();
  for (let i = 0; i < n; i++) {
    acc.set(0, 0, 0);
    accN.set(0, 0, 0);
    p.fromArray(asset.position, 3 * i);
    nn.fromArray(asset.normal, 3 * i);
    for (let k = 0; k < 4; k++) {
      const w = asset.fitWeight[4 * i + k] / 255;
      if (!w) continue;
      const f = fit[asset.fitIndex[4 * i + k]];
      acc.addScaledVector(q.copy(p).applyMatrix4(f.P), w);
      accN.addScaledVector(q.copy(nn).applyMatrix3(f.normal), w);
    }
    acc.toArray(position, 3 * i);
    accN.normalize().toArray(normal, 3 * i);
  }
  const boneInverses = fit.map((f, k) => new THREE.Matrix4().copy(rest.get(boneBody[k]).geoms[0]).invert().multiply(f.A));
  // Where each segment's bone starts in bind space: the joint it turns about.
  const joints = fit.map((f) => v3(f.seg.from).applyMatrix4(f.P));
  // Helper bones follow the segments: each turns half way between two of them about the joint
  // they share (src/zombies.js sets its matrix), and stands in for the second's body elsewhere.
  const names = segs.map((s) => s.name);
  const helpers = asset.helpers.map((h, k) => {
    const [parent, child] = h.between.map((name) => names.indexOf(name));
    return { bone: segs.length + k, parent, child, joint: joints[child].clone() };
  });
  for (const h of helpers) {
    boneBody.push(boneBody[h.child]);
    boneInverses.push(new THREE.Matrix4());
    joints.push(h.joint);
  }
  return { position, normal, boneBody, boneInverses, joints, helpers, segments: [...names, ...asset.helpers.map((h) => h.name)] };
}

export function bodyGeometry(asset, fitted) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(fitted.position, 3));
  g.setAttribute('normal', new THREE.BufferAttribute(fitted.normal, 3));
  g.setAttribute('uv', new THREE.BufferAttribute(asset.uv, 2));
  g.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(Uint16Array.from(asset.skinIndex), 4));
  g.setAttribute('skinWeight', new THREE.BufferAttribute(Float32Array.from(asset.skinWeight, (w) => w / 255), 4));
  g.setIndex(new THREE.BufferAttribute(asset.index, 1));
  g.computeBoundingSphere();
  return g;
}

export const fitPoints = (rest, asset) => mujocoBones(rest, asset.meta.joints);

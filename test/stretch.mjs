// How far the skin over the shoulders stretches and bunches as the zombie walks with its arms up,
// is shot, falls and lies on the floor. Each frame every triangle of the shoulder (within 15 cm of
// the shoulder joint) is compared with its shape in the modelled body: sigma1 and sigma2, the
// largest and smallest stretch of the triangle's deformation, 1 when it keeps its shape. Skin that is stretched past 1.3 or squeezed below 0.7
// reads as rubber at a glance.
// usage: NODE_PATH=$(npm root -g) [SCENE=b] node test/stretch.mjs [heat.png] [frames.json]
//   heat.png: stills of the shoulders, skin shaded by stretch (red) and squeeze (blue), without
//   and with the shoulder correctives
//   frames.json: every frame's bone matrices, for comparing skinning schemes offline
import { createRequire } from 'module';
import { spawn } from 'child_process';
import fs from 'fs';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
const [heat, dump] = process.argv.slice(2);
const port = 20000 + Math.floor(Math.random() * 20000);
const server = spawn(process.execPath, ['server.mjs'], { env: { ...process.env, PORT: String(port) }, stdio: 'ignore' });
await new Promise((r) => setTimeout(r, 400));
const browser = await chromium.launch();
try {
  const page = await browser.newPage({ viewport: { width: 640, height: 480 }, deviceScaleFactor: 1 });
  page.on('pageerror', (e) => console.log('page error:', e.message));
  await page.goto(`http://localhost:${port}/`);
  await page.waitForFunction(() => window.__dw?.ready && window.__dw.stats, null, { timeout: 60000 });
  await page.evaluate(() => { document.getElementById('hud').style.display = 'none'; document.getElementById('help').style.display = 'none'; });
  await page.evaluate(() => {
    const dw = window.__dw, B = dw.bodies(), S = dw.wounds().surface, seg = (n) => B.segments.indexOf(n);
        // Every triangle within 15 cm of either shoulder joint in the modelled body, whatever its weights.
    const J = dw.fit().joints, near = [J[seg('upper_arm_right')], J[seg('upper_arm_left')]];
    let tris = new Set();
    for (let t = 0; t < S.nt; t++) {
      for (let c = 0; c < 3; c++) {
        const v = S.idx[3 * t + c], x = S.pos[3 * v], y = S.pos[3 * v + 1], z = S.pos[3 * v + 2];
        if (near.some((j) => Math.hypot(x - j.x, y - j.y, z - j.z) < 0.15)) tris.add(t);
      }
    }
    tris = [...tris];
    // Each triangle's bind edges in a 2D frame of its own plane, inverted once.
    const V = dw.wounds().wounds[0].bind.constructor;
    const a = new V(), b = new V(), c = new V(), e1 = new V(), e2 = new V(), u = new V(), w = new V();
    const inv = new Float64Array(4 * tris.length), area = new Float64Array(tris.length);
    tris.forEach((t, k) => {
      a.fromArray(S.pos, 3 * S.idx[3 * t]);
      e1.fromArray(S.pos, 3 * S.idx[3 * t + 1]).sub(a);
      e2.fromArray(S.pos, 3 * S.idx[3 * t + 2]).sub(a);
      u.copy(e1).normalize();
      w.copy(e2).addScaledVector(u, -e2.dot(u)).normalize();
      const m00 = e1.dot(u), m01 = e2.dot(u), m10 = e1.dot(w), m11 = e2.dot(w), det = m00 * m11 - m01 * m10;
      inv.set([m11 / det, -m01 / det, -m10 / det, m00 / det], 4 * k);
      area[k] = Math.abs(det) / 2;
    });
    const sigma = new Float64Array(2 * tris.length);
    // sigma1, sigma2 of every shoulder triangle for zombie 0 as it is skinned now, with or without
    // the shoulder correctives.
    window.__stretch = (corrected = true) => {
      tris.forEach((t, k) => {
        B.vertex(0, S.idx[3 * t], a, corrected);
        B.vertex(0, S.idx[3 * t + 1], b, corrected).sub(a);
        B.vertex(0, S.idx[3 * t + 2], c, corrected).sub(a);
        const [i00, i01, i10, i11] = inv.subarray(4 * k, 4 * k + 4);
        // F = [b c] * inv, 3x2; its singular values from F^T F.
        const f0 = e1.copy(b).multiplyScalar(i00).addScaledVector(c, i10), f1 = e2.copy(b).multiplyScalar(i01).addScaledVector(c, i11);
        const p = f0.dot(f0), q = f0.dot(f1), r = f1.dot(f1), h = Math.sqrt(((p - r) / 2) ** 2 + q * q);
        sigma[2 * k] = Math.sqrt((p + r) / 2 + h);
        sigma[2 * k + 1] = Math.sqrt(Math.max(0, (p + r) / 2 - h));
      });
      let bad = 0, total = 0;
      const s1 = [], s2 = [];
      tris.forEach((_, k) => {
        total += area[k];
        if (sigma[2 * k] > 1.3 || sigma[2 * k + 1] < 0.7) bad += area[k];
        s1.push(sigma[2 * k]);
        s2.push(sigma[2 * k + 1]);
      });
      s1.sort((x, y) => x - y);
      s2.sort((x, y) => x - y);
      return { bad: bad / total, s1p99: s1[Math.floor(0.99 * (s1.length - 1))], s2p01: s2[Math.floor(0.01 * (s2.length - 1))] };
    };
    window.__stretchTris = { n: tris.length };
    // Shades zombie 0 by the stretch of the shoulder skin as it is now: red where a triangle is
    // stretched to 2x, blue where it is squeezed to half, white where it keeps its shape.
    window.__heat = async (on) => {
      const THREE = await import('three'), { MeshBasicNodeMaterial } = await import('three/webgpu'), { attribute, mix, vec3, clamp } = await import('three/tsl');
      const z = B.zombies[0];
      if (!window.__heatMesh) {
        const g = z.mesh.geometry.clone();
        g.setAttribute('heat', new THREE.BufferAttribute(new Float32Array(2 * S.nv), 2));
        const m = new MeshBasicNodeMaterial(), h = attribute('heat', 'vec2');
        m.colorNode = mix(mix(vec3(1), vec3(0.1, 0.3, 1), clamp(h.y, 0, 1)), vec3(1, 0.1, 0.05), clamp(h.x, 0, 1));
        B.correct(m, 0);
        window.__heatMesh = new THREE.SkinnedMesh(g, m);
        window.__heatMesh.bind(z.mesh.skeleton, new THREE.Matrix4());
        window.__heatMesh.frustumCulled = false;
        z.mesh.parent.add(window.__heatMesh);
      }
      window.__stretch();
      const heat = window.__heatMesh.geometry.attributes.heat;
      heat.array.fill(0);
      tris.forEach((t, k) => {
        for (let c = 0; c < 3; c++) {
          const v = S.idx[3 * t + c];
          heat.array[2 * v] = Math.max(heat.array[2 * v], sigma[2 * k] - 1);
          heat.array[2 * v + 1] = Math.max(heat.array[2 * v + 1], 2 * (1 - sigma[2 * k + 1]));
        }
      });
      heat.needsUpdate = true;
      window.__heatMesh.visible = on;
      for (const m of z.meshes) m.material.visible = !on;
      z.hair.visible = !on;
    };
    window.__bones = () => B.zombies[0].mesh.skeleton.bones.map((bone) => Array.from(bone.matrixWorld.elements));
  });
  const film = (ms) => page.evaluate((m) => window.__dw.film(m), ms);
  await page.evaluate(() => window.__dw.respawn(3, 0.2, Math.PI));
  const frames = [], all = [], plain = [];
  let worst = null;
  const watch = async (ms, label) => {
    for (let t = 0; t < ms; t += 50) {
      await film(50);
      const s = await page.evaluate(() => window.__stretch());
      all.push(s);
      plain.push(await page.evaluate(() => window.__stretch(false)));
      if (dump) frames.push(await page.evaluate(() => window.__bones()));
      if (!worst || s.bad > worst.bad) worst = { ...s, label, frame: all.length - 1 };
    }
  };
  const stills = [];
  const snap = async (label) => {
    if (!heat) return;
    for (const corrected of [false, true]) {
      await page.evaluate((c) => { window.__dw.bodies().correcting = c; }, corrected);
      await film(0);
      await page.evaluate(() => window.__heat(true));
      for (const eye of [[-0.3, -0.6, 0.15], [0.4, -0.5, 0.2]]) {
        await page.evaluate((e) => {
          const B = window.__dw.bodies(), m = B.zombies[0].bones[B.segments.indexOf('upper_arm_right')].matrixWorld.elements;
          window.__dw.view = { follow: false, eye: [m[12] + e[0], m[13] + e[1], m[14] + e[2]], look: [m[12], m[13], m[14] - 0.05] };
        }, eye);
        await film(0);
        stills.push({ label: `${label}, ${corrected ? 'with' : 'without'} correctives`, png: (await page.screenshot({ type: 'jpeg', quality: 85 })).toString('base64') });
      }
    }
    await page.evaluate(() => { window.__heat(false); window.__dw.view = null; });
  };
  // Scenes a, c to f fit the shoulder weights and correctives; scene b is held out to check them.
  const scene = process.env.SCENE ?? 'a';
  await watch(2500, 'walking');
  await snap('walking');
  if (scene === 'a') {
    await page.evaluate(() => window.__dw.shootBody('torso', 'pistol', 0, [0, 0, -0.1]));
    await watch(2000, 'after a pistol hit');
    for (let k = 0; k < 3; k++) {
      await page.evaluate(() => window.__dw.shootBody('torso', 'shotgun'));
      await watch(700, 'falling');
    }
    await watch(4000, 'on the floor');
  } else if (scene === 'c') {
    await page.evaluate(() => window.__dw.shootBody('upper_arm_right', 'pistol'));
    await watch(3000, 'after an arm hit');
    await page.evaluate(() => window.__dw.shootBody('thigh_left', 'shotgun'));
    await watch(1500, 'after a leg blast');
    await page.evaluate(() => window.__dw.shootBody('shin_right', 'shotgun'));
    await watch(9000, 'on the floor');
  } else if (scene === 'd') {
    await page.evaluate(() => window.__dw.shootBody('head', 'pistol'));
    await watch(2000, 'after a head hit');
    await page.evaluate(() => window.__dw.shootBody('torso', 'shotgun'));
    await watch(12000, 'on the floor');
  } else if (scene === 'e') {
    await page.evaluate(() => window.__dw.shootBody('upper_arm_right', 'pistol'));
    await watch(1500, 'after a right arm hit');
    await page.evaluate(() => window.__dw.shootBody('lower_arm_left', 'pistol'));
    await watch(1500, 'after a left forearm hit');
    await page.evaluate(() => window.__dw.shootBody('torso', 'shotgun'));
    await watch(1000, 'falling');
    await page.evaluate(() => window.__dw.shootBody('head', 'pistol'));
    await watch(8000, 'on the floor');
  } else if (scene === 'f') {
    await page.evaluate(() => window.__dw.shootBody('shin_left', 'shotgun'));
    await watch(2500, 'after a shin blast');
    await page.evaluate(() => window.__dw.shootBody('torso', 'pistol', 0, [0, 0, 0.1]));
    await watch(2000, 'after a chest hit');
    await page.evaluate(() => window.__dw.shootBody('thigh_right', 'shotgun'));
    await watch(9000, 'on the floor');
  } else {
    await page.evaluate(() => window.__dw.shootBody('upper_arm_left', 'pistol'));
    await watch(1500, 'after an arm hit');
    await page.evaluate(() => window.__dw.shootBody('thigh_right', 'shotgun'));
    await watch(1500, 'after a leg blast');
    for (let k = 0; k < 2; k++) {
      await page.evaluate(() => window.__dw.shootBody('waist_lower', 'shotgun'));
      await watch(800, 'falling');
    }
    await watch(6000, 'on the floor');
  }
  await snap('on the floor');
  const n = await page.evaluate(() => window.__stretchTris.n);
  const mean = (f) => all.reduce((acc, s) => acc + f(s), 0) / all.length;
  console.log(`shoulder skin, ${n} triangles over ${all.length} frames: ${(100 * mean((s) => s.bad)).toFixed(1)}% of its area stretched past 1.3 or squeezed below 0.7 on average, ` +
    `${(100 * worst.bad).toFixed(1)}% at worst (${worst.label}); worst frame's 99th percentile stretch ${worst.s1p99.toFixed(2)}, 1st percentile squeeze ${worst.s2p01.toFixed(2)}; ` +
    `over all frames stretch p99 up to ${Math.max(...all.map((s) => s.s1p99)).toFixed(2)}, squeeze p1 down to ${Math.min(...all.map((s) => s.s2p01)).toFixed(2)}; ` +
    `without the shoulder correctives on the same frames ${(100 * plain.reduce((acc, s) => acc + s.bad, 0) / plain.length).toFixed(1)}% on average`);
  if (heat) {
    const grid = await browser.newPage({ viewport: { width: 1280, height: 100 } });
    await grid.setContent(`<style>body{margin:0;background:#111;color:#ddd;font:12px monospace}main{display:grid;grid-template-columns:repeat(2,640px)}figure{margin:0}img{display:block}</style><main>${stills.map((s) => `<figure><img src="data:image/jpeg;base64,${s.png}"><figcaption>${s.label}</figcaption></figure>`).join('')}</main>`);
    await grid.screenshot({ path: heat, fullPage: true });
    console.log(`heat ${heat}`);
  }
  if (dump) {
    const meta = await page.evaluate(() => {
      const B = window.__dw.bodies(), sk = B.zombies[0].mesh.skeleton, S = window.__dw.wounds().surface;
      return { joints: window.__dw.fit().joints.map((j) => [j.x, j.y, j.z]), segments: B.segments, boneInverses: sk.boneInverses.map((m) => Array.from(m.elements)), pos: Array.from(S.pos), nrm: Array.from(S.nrm), idx: Array.from(S.idx), skinIndex: Array.from(S.skinIndex), skinWeight: Array.from(S.skinWeight) };
    });
    fs.writeFileSync(dump, JSON.stringify({ ...meta, frames, worst: worst.frame }));
    console.log(`frames ${dump}`);
  }
} finally {
  await browser.close();
  server.kill();
}

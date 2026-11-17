// How far the chin and jaw sink into the chest as the neck bends: over a pistol hit that ducks
// the head and three shotgun blasts that fold the body, each frame the head's skin vertices are
// tested against the nearest chest vertex's skinned surface.
// usage: NODE_PATH=$(npm root -g) node test/neckclip.mjs [still.png]   (a still of the worst frame)
import { createRequire } from 'module';
import { spawn } from 'child_process';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
const port = 20000 + Math.floor(Math.random() * 20000);
const server = spawn(process.execPath, ['server.mjs'], { env: { ...process.env, PORT: String(port) }, stdio: 'ignore' });
await new Promise((r) => setTimeout(r, 400));
const browser = await chromium.launch();
try {
  const page = await browser.newPage({ viewport: { width: 640, height: 480 } });
  const still = process.argv[2];
  page.on('pageerror', (e) => console.log('page error:', e.message));
  await page.goto(`http://localhost:${port}/`);
  await page.waitForFunction(() => window.__dw?.ready && window.__dw.stats, null, { timeout: 60000 });
  await page.evaluate(() => { document.getElementById('hud').style.display = 'none'; document.getElementById('help').style.display = 'none'; });
  await page.evaluate(() => {
    const dw = window.__dw, B = dw.bodies(), S = dw.wounds().surface, seg = (n) => B.segments.indexOf(n);
    const head = seg('head'), chest = seg('torso');
    // The chin and jaw (the front of the head below the mouth) against the front of the chest
    // below the collarbones; the neck between them is left out, where head and chest skin meet.
    const all = [], P = S.pos;
    for (let v = 0; v < S.nv; v++) if (S.skinIndex[4 * v] === head && S.skinWeight[4 * v] > 200) all.push(v);
    const zs = all.map((v) => P[3 * v + 2]).sort((a, b) => a - b), xs = all.map((v) => P[3 * v]).sort((a, b) => a - b);
    const chinTop = zs[0] + 0.07, front = xs[Math.floor(0.6 * xs.length)];
    const heads = all.filter((v) => P[3 * v + 2] < chinTop && P[3 * v] > front);
    const neckZ = zs[0];
    const chests = [];
    for (let v = 0; v < S.nv; v++) {
      if (S.skinIndex[4 * v] === chest && S.skinWeight[4 * v] > 128 && P[3 * v + 2] < neckZ - 0.03 && S.nrm[3 * v] > 0.3) chests.push(v);
    }
    const V = dw.wounds().wounds[0].bind.constructor;
    window.__clip = () => {
      const sk = B.zombies[0].mesh.skeleton;
      const m = sk.bones[chest].matrixWorld.clone().multiply(sk.boneInverses[chest]);
      const cp = chests.map((v) => B.vertex(0, v, new V())), cn = chests.map((v) => new V().fromArray(S.nrm, 3 * v).transformDirection(m));
      // Closest approach of the chin to the chest: the chin vertex's height over the nearest
      // chest vertex's tangent plane, negative when it is inside.
      let gap = Infinity;
      for (const v of heads) {
        const p = B.vertex(0, v, new V());
        let best = Infinity, k = -1;
        cp.forEach((c, j) => { const d = c.distanceToSquared(p); if (d < best) { best = d; k = j; } });
        gap = Math.min(gap, p.clone().sub(cp[k]).dot(cn[k]));
      }
      const rel = sk.bones[chest].matrixWorld.clone().invert().multiply(sk.bones[head].matrixWorld);
      window.__rest ??= rel.clone().invert();
      const r = window.__rest.clone().multiply(rel).elements;
      const bend = (Math.acos(Math.max(-1, Math.min(1, (r[0] + r[5] + r[10] - 1) / 2))) * 180) / Math.PI;
      return { depth: -gap, bend };
    };
  });
  const film = (ms) => page.evaluate((m) => window.__dw.film(m), ms);
  await page.evaluate(() => window.__dw.respawn(3, 0.2, Math.PI));
  await film(1000);
  let worst = { depth: -Infinity }, rest = null, most = 0;
  const watch = async (ms) => {
    for (let t = 0; t < ms; t += 50) {
      await film(50);
      const c = await page.evaluate(() => window.__clip());
      rest ??= c;
      if (c.depth > worst.depth) {
        worst = c;
        if (still) {
          await page.evaluate(() => {
            const dw = window.__dw, B = dw.bodies(), m = B.zombies[0].bones[B.segments.indexOf('head')].matrixWorld.elements;
            dw.view = { follow: false, eye: [m[12] + 0.1, m[13] - 0.8, m[14] + 0.25], look: [m[12], m[13], m[14] - 0.1] };
          });
          await film(0);
          await page.screenshot({ path: still });
          await page.evaluate(() => { window.__dw.view = null; });
        }
      }
      most = Math.max(most, c.bend);
    }
  };
  await watch(200);
  await page.evaluate(() => window.__dw.shootBody('torso', 'pistol', 0, [0, 0, -0.1]));
  await watch(1500);
  for (let k = 0; k < 3; k++) {
    await page.evaluate(() => window.__dw.shootBody('torso', 'shotgun'));
    await watch(800);
  }
  await watch(2000);
  const say = (c) => (c.depth > 0 ? `${(100 * c.depth).toFixed(1)} cm inside the chest` : `${(-100 * c.depth).toFixed(1)} cm clear of the chest`);
  console.log(`standing: chin ${say(rest)}`);
  console.log(`closest over a pistol hit, three shotgun blasts and the fall: chin ${say(worst)} with the head turned ${worst.bend.toFixed(0)} deg on the chest from standing; most turned ${most.toFixed(0)} deg`);
} finally {
  await browser.close();
  server.kill();
}

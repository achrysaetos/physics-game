// Where the software renderer's frame time goes with 20 zombies after a burst of fire: the frame
// interval with everything drawn, then with one layer hidden at a time.
// Under FIRE=1, 'paint' stops drawing stains into the blood layers. Switching shadows forces every
// shader to rebuild, so they are not measured here. 'detail' compares the bodies' levels of detail
// with round 10's: levels from 1.5 and 6 m, the shadow cast by the lowest drawn level, and all
// the hair's shells at every level.
// usage: NODE_PATH=$(npm root -g) [FIRE=1] [LAYERS=mist,paint] [ROUNDS=3] node test/frameprof.mjs
import { createRequire } from 'module';
import { spawn } from 'child_process';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
const port = 20000 + Math.floor(Math.random() * 20000);
const server = spawn(process.execPath, ['server.mjs'], { env: { ...process.env, PORT: String(port) }, stdio: 'ignore' });
await new Promise((r) => setTimeout(r, 400));
const browser = await chromium.launch();
try {
  const page = await browser.newPage({ viewport: { width: 960, height: 540 }, deviceScaleFactor: 1 });
  page.on('pageerror', (e) => console.log('page error:', e.message));
  await page.goto(`http://localhost:${port}/?bench=20`);
  await page.waitForFunction(() => window.__dw?.ready && window.__dw.stats, null, { timeout: 60000 });
  await page.waitForTimeout(3000);
  const interval = (ms) => page.evaluate((dur) => new Promise((resolve) => {
    const xs = [];
    let last = performance.now();
    const t0 = last;
    const tick = (now) => {
      xs.push(now - last);
      last = now;
      if (now - t0 < dur) requestAnimationFrame(tick);
      else { const ys = xs.slice(1).sort((a, b) => a - b); resolve(ys[Math.floor(ys.length / 2)] ?? dur); }
    };
    requestAnimationFrame(tick);
  }), ms);
  const idle = await interval(5000);
  // Fire for 8 s as test/gore.mjs does, then keep the effects that are left on screen.
  await page.evaluate(() => {
    const parts = ['torso', 'head', 'waist_lower', 'thigh_left', 'shin_right', 'upper_arm_left'];
    let k = 0;
    window.__fire = setInterval(() => {
      const z = Math.floor(Math.random() * window.__dw.zombies.length);
      window.__dw.shootBody(parts[Math.floor(Math.random() * parts.length)], k++ % 4 === 3 ? 'shotgun' : 'pistol', z);
    }, 150);
  });
  const firing = await interval(8000);
  // The scene is frozen after the burst, so every frame draws the same thing and a layer's cost
  // is the difference it makes alone. FIRE=1 keeps firing instead, for what costs only under fire.
  if (!process.env.FIRE) await page.evaluate(() => clearInterval(window.__fire));
  const after = await interval(4000);
  if (!process.env.FIRE) await page.evaluate(() => window.__dw.film(0));
  const layers = await page.evaluate((firing) => {
    const g = window.__dw.gore(), W = window.__dw.wounds(), B = window.__dw.bodies();
    window.__layers = {
      mist: [g.mist.mesh], drops: [g.drops.mesh], splats: [g.marks.splats], pools: [g.marks.pools], decals: W.decals.map((d) => d.mesh),
      hair: B.zombies.map((z) => z.hair), bodies: B.zombies.flatMap((z) => z.meshes),
    };
    return [...Object.keys(window.__layers), 'detail', ...(firing ? ['paint'] : [])];
  }, !!process.env.FIRE);
  const set = (name, on) => page.evaluate(({ n, v }) => {
    if (n === 'paint') {
      const b = window.__dw.wounds().blood;
      b.drawing ??= b.flush;
      b.flush = v ? b.drawing : () => {};
      return;
    }
    if (n === 'detail') {
      const B = window.__dw.bodies(), shadow = B.zombies[0].meshes.length - 1;
      B.saved ??= { levels: B.levels, hairFarLevel: B.hairFarLevel, shadows: B.zombies.map((z) => z.meshes[shadow].geometry) };
      B.levels = v ? B.saved.levels : [0, 1.5, 6];
      B.hairFarLevel = v ? B.saved.hairFarLevel : 9;
      B.zombies.forEach((z, k) => { z.meshes[shadow].geometry = v ? B.saved.shadows[k] : z.meshes[shadow - 1].geometry; });
      return;
    }
    for (const m of window.__layers[n]) m.material.visible = v;
  }, { n: name, v: on });
  const frozen = await interval(4000);
  console.log(`frame interval median: idle ${idle.toFixed(0)} ms, under fire ${firing.toFixed(0)} ms, after fire with its effects ${after.toFixed(0)} ms, the same scene frozen ${frozen.toFixed(0)} ms`);
  // Each layer is hidden and shown once first, so shaders recompiled by the switch are ready, then
  // three times each, alternating, taking the median of each side.
  const median = (xs) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)];
  for (const name of layers.filter((n) => !process.env.LAYERS || process.env.LAYERS.split(',').includes(n))) {
    await set(name, false);
    await page.waitForTimeout(2000);
    await set(name, true);
    await page.waitForTimeout(2000);
    const off = [], on = [];
    for (let k = 0; k < Number(process.env.ROUNDS ?? 3); k++) {
      await set(name, false);
      off.push(await interval(3000));
      await set(name, true);
      on.push(await interval(3000));
    }
    if (name === 'detail') {
      const tris = async (v) => { await set(name, v); await interval(1000); return page.evaluate(() => window.__dw.renderer.info.render.triangles); };
      const [was, now] = [await tris(false), await tris(true)];
      console.log(`  ${name.padEnd(8)} round 10's ${median(off).toFixed(0)} ms and ${was} triangles a frame, now ${median(on).toFixed(0)} ms and ${now}: costs ${(median(on) - median(off)).toFixed(0)} ms`);
      continue;
    }
    console.log(`  ${name.padEnd(8)} hidden ${median(off).toFixed(0)} ms, shown ${median(on).toFixed(0)} ms: costs ${(median(on) - median(off)).toFixed(0)} ms`);
  }
} finally {
  await browser.close();
  server.kill();
}

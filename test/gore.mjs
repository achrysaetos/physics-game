// Browser checks for wound ballistics on the live page with 20 zombies: hits come back with wound
// data, wounds bleed from where the segment is now, misses leave marks, effects stay inside their
// pools, and what the effects cost per frame while all 20 are being shot.
// usage: NODE_PATH=$(npm root -g) node test/gore.mjs
import { createRequire } from 'module';
import { spawn } from 'child_process';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
const ZOMBIES = 20;
const results = [];
const check = (name, ok, detail) => {
  results.push(ok);
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}  ${detail}`);
};
const fmt = (x, d = 2) => Number(x).toFixed(d);

const port = 20000 + Math.floor(Math.random() * 20000);
const server = spawn(process.execPath, ['server.mjs'], { env: { ...process.env, PORT: String(port) }, stdio: 'ignore' });
await new Promise((r) => setTimeout(r, 400));
const browser = await chromium.launch();
try {
  const page = await browser.newPage({ viewport: { width: 960, height: 540 }, deviceScaleFactor: 1 });
  page.on('pageerror', (e) => console.log('page error:', e.message));
  page.on('console', (m) => m.type() === 'error' && console.log('console:', m.text()));
  await page.goto(`http://localhost:${port}/?bench=${ZOMBIES}`);
  await page.waitForFunction(() => window.__dw?.ready && window.__dw.stats, null, { timeout: 60000 });
  const backend = await page.evaluate(() => window.__dw.backend);
  console.log(`INFO  renderer ${backend}, ${ZOMBIES} zombies, headless Chromium`);

  // Samples each animation frame's interval and the effects' own update time.
  const sample = (ms) => page.evaluate((dur) => new Promise((resolve) => {
    const frames = [], gore = [];
    let last = performance.now();
    const t0 = last;
    const tick = (now) => {
      frames.push(now - last);
      gore.push(window.__dw.gore().stats.updateMs);
      last = now;
      if (now - t0 < dur) requestAnimationFrame(tick);
      else resolve({ frames, gore });
    };
    requestAnimationFrame(tick);
  }), ms);
  const summary = (xs) => {
    const s = [...xs].sort((a, b) => a - b);
    return { mean: xs.reduce((a, b) => a + b, 0) / xs.length, p95: s[Math.floor(0.95 * (s.length - 1))], max: s.at(-1) };
  };

  {
    // Straight down beside the player's feet, before the horde closes in and blocks the floor.
    const before = await page.evaluate(() => window.__dw.gore().stats.holes);
    await page.evaluate(() => window.__dw.shoot('pistol', [0.25, -0.25, -1]));
    const ok = await page.waitForFunction((n) => window.__dw.gore().stats.holes > n, before, { timeout: 5000 }).then(() => true, () => false);
    check('misses leave a mark', ok, ok ? 'floor shot left a bullet hole and a dust puff' : 'no hole after a floor shot');
  }

  await page.waitForTimeout(1500);
  const children = await page.evaluate(() => window.__dw.gore().viewmodel.parent.parent.children.length);
  const idle = await sample(4000);

  {
    await page.evaluate(() => { window.__dw.respawn(3, 0.2, Math.PI, 0); window.__dw.player.yaw = 0; });
    await page.waitForTimeout(300);
    const before = await page.evaluate(() => window.__dw.gore().stats.wounds);
    await page.evaluate(() => window.__dw.shootBody('torso', 'pistol', 0));
    await page.waitForFunction((n) => window.__dw.gore().stats.wounds > n, before, { timeout: 5000 });
    const hit = await page.evaluate(() => ({ latency: window.__dw.hitLatencyMs, wounds: window.__dw.gore().stats.wounds }));
    check('pistol through-and-through', hit.wounds - before === 2, `${hit.wounds - before} wounds painted (entry and exit), hit reply after ${fmt(hit.latency, 1)} ms`);
  }

  {
    // Drips must leave the wound where the torso is now, not where it was when shot. Drops born this
    // frame with a drip's low speed are drips; their distance to the torso is checked every frame
    // from 1 s after the shot, once the zombie has walked on.
    const start = await page.evaluate(() => [window.__dw.zombies[0].x, window.__dw.zombies[0].y]);
    await page.waitForTimeout(1000);
    const drift = await page.evaluate(() => new Promise((resolve) => {
      const near = [], t0 = performance.now();
      const tick = (now) => {
        const d = window.__dw.gore().drops, z = window.__dw.zombies[0];
        for (let i = 0; i < d.n; i++) {
          const speed = Math.hypot(d.v[3 * i], d.v[3 * i + 1]);
          if (d.flags[i] & 1 && d.age[i] <= 0.051 && speed < 0.3) near.push(Math.hypot(d.p[3 * i] - z.x, d.p[3 * i + 1] - z.y));
        }
        if (now - t0 < 4000) requestAnimationFrame(tick);
        else resolve({ x: z.x, y: z.y, near });
      };
      requestAnimationFrame(tick);
    }));
    const moved = Math.hypot(drift.x - start[0], drift.y - start[1]);
    const far = drift.near.filter((r) => r > 0.35).length;
    check('wounds ride the body', moved > 0.3 && drift.near.length >= 5 && far === 0,
      `torso walked ${fmt(moved)} m; ${drift.near.length} fresh drips seen, ${far} more than 0.35 m from the torso`);
  }

  // Sustained fire: a pistol shot every 150 ms and a shotgun blast every 600 ms at random zombies.
  await page.evaluate(() => {
    const parts = ['torso', 'head', 'waist_lower', 'thigh_left', 'shin_right', 'upper_arm_left'];
    let k = 0;
    window.__fire = setInterval(() => {
      const z = Math.floor(Math.random() * window.__dw.zombies.length);
      window.__dw.shootBody(parts[Math.floor(Math.random() * parts.length)], k++ % 4 === 3 ? 'shotgun' : 'pistol', z);
    }, 150);
  });
  const firing = await sample(10000);
  await page.evaluate(() => clearInterval(window.__fire));
  const after = await page.evaluate(() => {
    const g = window.__dw.gore();
    return { children: g.viewmodel.parent.parent.children.length, drops: g.drops.n, dropCap: g.drops.cap, mist: g.mist.n, mistCap: g.mist.cap, ...g.stats };
  });
  check('pools hold', after.children === children && after.drops <= after.dropCap && after.mist <= after.mistCap,
    `scene objects ${children} -> ${after.children}; live drops ${after.drops}/${after.dropCap}, mist ${after.mist}/${after.mistCap}; ${after.wounds} wounds, ${after.splats} splats, ${after.holes} holes so far`);

  const g = summary(firing.gore), fi = summary(firing.frames), fd = summary(idle.frames);
  check('effects affordable', g.p95 < 2, `effects update ${fmt(g.mean)} ms mean, ${fmt(g.p95)} ms p95, ${fmt(g.max)} ms max per frame under fire (need p95 < 2 ms)`);
  console.log(`INFO  frame interval idle ${fmt(fd.mean, 1)} ms mean (p95 ${fmt(fd.p95, 1)}), under fire ${fmt(fi.mean, 1)} ms mean (p95 ${fmt(fi.p95, 1)}); software rendering, so these are upper bounds`);
} finally {
  await browser.close();
  server.kill();
}
const passed = results.filter(Boolean).length;
console.log(passed === results.length ? `all ${passed} checks passed` : `${results.length - passed} of ${results.length} checks failed`);
process.exit(passed === results.length ? 0 : 1);

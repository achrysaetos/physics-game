// Renders a hit reaction in headless Chromium as a grid of frames for eyeballing realism.
// usage: node test/filmstrip.mjs <body> <impulse N*s> <out.png> [zombie distance m]
import { createRequire } from 'module';
import { spawn } from 'child_process';
import fs from 'fs';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
const [name = 'torso', impulse = '2.88', out = 'docs/filmstrip.png', dist = '3.5'] = process.argv.slice(2);
const FRAMES = 12, EVERY_MS = 100;

const port = 8092;
const server = spawn(process.execPath, ['server.mjs'], { env: { ...process.env, PORT: String(port) }, stdio: 'ignore' });
await new Promise((r) => setTimeout(r, 400));
const browser = await chromium.launch();
try {
  const page = await browser.newPage({ viewport: { width: 640, height: 480 }, deviceScaleFactor: 1 });
  page.on('pageerror', (e) => console.log('page error:', e.message));
  await page.goto(`http://localhost:${port}/`);
  await page.waitForFunction(() => window.__dw?.ready && window.__dw.stats, null, { timeout: 30000 });
  await page.evaluate(() => { document.getElementById('hud').style.display = 'none'; document.getElementById('help').style.display = 'none'; });
  await page.evaluate(({ d }) => { window.__dw.player.pitch = -0.12; window.__dw.respawn(d, 0.4, Math.PI); }, { d: Number(dist) });
  await page.waitForTimeout(1500);
  const shots = [];
  await page.evaluate(({ n, j }) => window.__dw.shootBody(n, j), { n: name, j: Number(impulse) });
  for (let i = 0; i < FRAMES; i++) {
    shots.push((await page.screenshot({ type: 'jpeg', quality: 80 })).toString('base64'));
    await page.waitForTimeout(EVERY_MS);
  }
  const cells = shots.map((b, i) => `<figure><img src="data:image/jpeg;base64,${b}"><figcaption>${i * EVERY_MS} ms</figcaption></figure>`).join('');
  const grid = await browser.newPage({ viewport: { width: 4 * 320, height: 3 * 260 + 40 }, deviceScaleFactor: 1 });
  await grid.setContent(`<style>body{margin:0;background:#111;color:#ddd;font:12px monospace}h1{font-size:14px;margin:8px}
    main{display:grid;grid-template-columns:repeat(4,320px)}figure{margin:0}img{width:320px;height:240px;display:block}figcaption{height:20px}</style>
    <h1>${name} hit, ${impulse} N*s, frames every ${EVERY_MS} ms (wall clock, headless software rendering)</h1><main>${cells}</main>`);
  await grid.screenshot({ path: out, fullPage: true });
  console.log(`filmstrip ${out}`);
} finally {
  await browser.close();
  server.kill();
}

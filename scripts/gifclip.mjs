// Records a short clip of the live page as a GIF for the README. Frames are stepped by exact sim
// time through the page's film hook, so the clip plays at real speed however slowly headless
// Chromium renders. usage: NODE_PATH=$(npm root -g) node scripts/gifclip.mjs <clip> <out.gif>
import { createRequire } from 'module';
import { spawn, execFileSync } from 'child_process';
import { mkdtempSync, rmSync } from 'fs';
import { tmpdir } from 'os';
import { join } from 'path';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
const [clip = 'pistol', out = 'docs/clips/pistol.gif'] = process.argv.slice(2);

const views = { side: { eye: [0.5, -1.6, 1.3], look: [0.25, 0, 0.8] }, close: { eye: [-0.9, -1.0, 1.45], look: [0, 0, 1.05] },
  down: { eye: [1.2, -2.0, 1.6], look: [0, 0, 0.25] } };
// Each clip: zombie distance, camera, shots before recording, seconds recorded, sim ms per frame,
// playback speed-up.
const CLIPS = {
  pistol: { dist: 4.5, view: 'close', shots: [['torso', 'pistol', [0, 0, -0.1]]], secs: 3, step: 40, speed: 1 },
  shotgun: { dist: 3.5, view: 'side', shots: [['torso', 'shotgun', [0, 0, -0.1]]], secs: 4, step: 40, speed: 1 },
  crawl: { dist: 5, view: 'down', shots: [['torso', 'shotgun', [0, 0, -0.1]]], pre: 1500, secs: 24, step: 160, speed: 4 },
};
const c = CLIPS[clip];
const port = 20000 + Math.floor(Math.random() * 20000);
const server = spawn(process.execPath, ['server.mjs'], { env: { ...process.env, PORT: String(port) }, stdio: 'ignore' });
await new Promise((r) => setTimeout(r, 400));
const browser = await chromium.launch();
const dir = mkdtempSync(join(tmpdir(), 'gifclip-'));
try {
  const page = await browser.newPage({ viewport: { width: 480, height: 360 }, deviceScaleFactor: 1 });
  page.on('pageerror', (e) => console.log('page error:', e.message));
  await page.goto(`http://localhost:${port}/`);
  await page.waitForFunction(() => window.__dw?.ready && window.__dw.stats, null, { timeout: 30000 });
  await page.evaluate(() => { document.getElementById('hud').style.display = 'none'; document.getElementById('help').style.display = 'none'; });
  await page.evaluate(({ d }) => { window.__dw.player.pitch = -0.2; window.__dw.respawn(d, 0.3, Math.PI); }, { d: c.dist });
  await page.evaluate((v) => { window.__dw.view = { follow: true, ...v }; }, views[c.view]);
  const film = (ms) => page.evaluate((m) => window.__dw.film(m), ms);
  let n = 0;
  const grab = async () => page.screenshot({ path: join(dir, `f${String(n++).padStart(4, '0')}.png`) });
  await film(1000);
  for (let t = 0; t < 400; t += c.step) { await film(c.step); if (!c.pre) await grab(); }
  for (const [body, weapon, off] of c.shots) await page.evaluate(({ body, weapon, off }) => window.__dw.shootBody(body, weapon, 0, off), { body, weapon, off });
  if (c.pre) await film(c.pre);
  for (let t = 0; t < c.secs * 1000; t += c.step) { await film(c.step); await grab(); }
  const fps = Math.round((1000 / c.step) * c.speed);
  execFileSync('ffmpeg', ['-y', '-loglevel', 'error', '-framerate', String(fps), '-i', join(dir, 'f%04d.png'),
    '-vf', 'split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=4', '-loop', '0', out]);
  console.log(`${out}: ${n} frames at ${fps} fps`);
} finally {
  await browser.close();
  server.kill();
  rmSync(dir, { recursive: true, force: true });
}

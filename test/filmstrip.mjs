// Renders shots on the live page in headless Chromium as a grid of frames for eyeballing the hit
// reaction and its wound ballistics. The page's film hook steps physics and effects by exact sim
// time per frame, so frames bunch up right after the shot and then spread out to show drips and
// pooling, however slow headless rendering is.
// usage: NODE_PATH=$(npm root -g) node test/filmstrip.mjs <body> <pistol|shotgun> <out.png> [zombie distance m] [shots]
import { createRequire } from 'module';
import { spawn } from 'child_process';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
const [name = 'torso', weapon = 'pistol', out = 'docs/filmstrip.png', dist = '3.5', shots = '1', view = 'player'] = process.argv.slice(2);
const AT_MS = [10, 25, 45, 70, 100, 150, 250, 400, 700, 1500, 4000, 10000];

const port = 20000 + Math.floor(Math.random() * 20000);
const server = spawn(process.execPath, ['server.mjs'], { env: { ...process.env, PORT: String(port) }, stdio: 'ignore' });
await new Promise((r) => setTimeout(r, 400));
const browser = await chromium.launch();
try {
  const page = await browser.newPage({ viewport: { width: 640, height: 480 }, deviceScaleFactor: 1 });
  page.on('pageerror', (e) => console.log('page error:', e.message));
  page.on('console', (m) => m.type() === 'error' && console.log('console:', m.text()));
  await page.goto(`http://localhost:${port}/`);
  await page.waitForFunction(() => window.__dw?.ready && window.__dw.stats, null, { timeout: 30000 });
  await page.evaluate(() => { document.getElementById('hud').style.display = 'none'; document.getElementById('help').style.display = 'none'; });
  await page.evaluate(({ d }) => { window.__dw.player.pitch = -0.2; window.__dw.respawn(d, 0.3, Math.PI); }, { d: Number(dist) });
  // Test cameras follow the zombie: side is 1.6 m off the line of fire, a little behind it, so the
  // exit side and the ground under it stay in frame; back looks at the exit wounds.
  const views = { side: { eye: [0.5, -1.6, 1.3], look: [0.25, 0, 0.8] }, back: { eye: [1.3, -0.5, 1.5], look: [0, 0, 0.9] },
    front: { eye: [-0.9, -0.25, 1.35], look: [0, 0, 1.0] }, down: { eye: [0.9, -1.5, 1.4], look: [0, 0, 0.25] },
    close: { eye: [-0.45, -0.7, 1.4], look: [0, 0, 1.15] }, closeback: { eye: [0.55, -0.6, 1.4], look: [0, 0, 1.15] } };
  if (views[view]) await page.evaluate((v) => { window.__dw.view = { follow: true, ...v }; }, views[view]);
  const film = (ms) => page.evaluate((m) => window.__dw.film(m), ms);
  await film(1200);
  // 'floor' aims at the ground half a meter beside the zombie's feet, to show a miss.
  const shoot = () => page.evaluate(({ n, w }) => {
    const { player, zombies } = window.__dw;
    // 'chest' is mid-sternum: the torso body's origin sits at the top of the chest.
    if (n === 'chest') return window.__dw.shootBody('torso', w, 0, [0, 0, -0.1]);
    if (n !== 'floor') return window.__dw.shootBody(n, w);
    return window.__dw.shoot(w, [zombies[0].x - player.x, zombies[0].y + 0.5 - player.y, -1.6]);
  }, { n: name, w: weapon });
  for (let k = 1; k < Number(shots); k++) {
    await shoot();
    await film(weapon === 'shotgun' ? 800 : 300);
  }
  await shoot();
  const frames = [];
  let t = 0;
  for (const at of AT_MS) {
    await film(at - t);
    t = at;
    frames.push({ t, jpg: (await page.screenshot({ type: "jpeg", quality: 85 })).toString("base64") });
    if (process.env.FRAMES) require("fs").writeFileSync(`${process.env.FRAMES}/${at}.jpg`, Buffer.from(frames.at(-1).jpg, "base64"));
  }
  const info = await page.evaluate(() => ({ fps: window.__dw.fps, backend: window.__dw.backend, ...window.__dw.gore().stats }));
  const cells = frames.map((f) => `<figure><img src="data:image/jpeg;base64,${f.jpg}"><figcaption>${f.t} ms</figcaption></figure>`).join('');
  await page.close();
  const grid = await browser.newPage({ viewport: { width: 4 * 320, height: 3 * 260 + 40 }, deviceScaleFactor: 1 });
  await grid.setContent(`<style>body{margin:0;background:#111;color:#ddd;font:12px monospace}h1{font-size:14px;margin:8px}
    main{display:grid;grid-template-columns:repeat(4,320px)}figure{margin:0}img{width:320px;height:240px;display:block}figcaption{height:20px}</style>
    <h1>${weapon} x${shots} at ${name}, ${dist} m, ${view} view; sim time after the last shot; ${info.backend}</h1><main>${cells}</main>`);
  // Headless Chromium intermittently refuses a capture right after the WebGL page closes.
  for (let attempt = 0; ; attempt++) {
    try {
      await grid.screenshot({ path: out, fullPage: true });
      break;
    } catch (e) {
      if (attempt === 4) throw e;
      await grid.waitForTimeout(500);
    }
  }
  console.log(`filmstrip ${out}; wounds ${info.wounds}, splats ${info.splats}, holes ${info.holes}`);
} finally {
  await browser.close();
  server.kill();
}

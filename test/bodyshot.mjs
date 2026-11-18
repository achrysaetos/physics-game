// Stills of one zombie's skinned body from several cameras, for eyeballing the fit and the skin.
// usage: NODE_PATH=$(npm root -g) node test/bodyshot.mjs <out.png> [capsules] [sim ms before the stills]
import { createRequire } from 'module';
import { spawn } from 'child_process';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
const [out = 'bodyshot.png', capsules = '', waitMs = '1500'] = process.argv.slice(2);

// The zombie stands at x = 4 facing the player at the origin, so its front faces -x.
const VIEWS = {
  front: { eye: [-1.6, 0, 1.0], look: [0, 0, 0.85] },
  side: { eye: [-0.05, -1.7, 1.0], look: [0, 0, 0.85] },
  back: { eye: [1.6, 0.3, 1.1], look: [0, 0, 0.85] },
  face: { eye: [-0.55, -0.15, 1.45], look: [0, 0, 1.4] },
  hands: { eye: [-0.9, -0.6, 1.1], look: [-0.2, 0, 1.15] },
  feet: { eye: [-0.8, -0.6, 0.35], look: [0, 0, 0.1] },
  player: { eye: [-3.5, 0, 1.6], look: [0, 0, 1.0] },
  above: { eye: [-0.8, -1.0, 2.2], look: [0, 0, 0.9] },
};

// Headless Chromium intermittently refuses a capture of a busy WebGL page.
async function capture(page, opts = { type: 'jpeg', quality: 88 }) {
  for (let attempt = 0; ; attempt++) {
    try {
      return await page.screenshot(opts);
    } catch (e) {
      if (attempt === 6) throw e;
      await page.waitForTimeout(400);
    }
  }
}

const port = 20000 + Math.floor(Math.random() * 20000);
const server = spawn(process.execPath, ['server.mjs'], { env: { ...process.env, PORT: String(port) }, stdio: 'ignore' });
await new Promise((r) => setTimeout(r, 400));
const browser = await chromium.launch();
try {
  const page = await browser.newPage({ viewport: { width: 640, height: 480 }, deviceScaleFactor: 1 });
  page.on('pageerror', (e) => console.log('page error:', e.message));
  page.on('console', (m) => m.type() === 'error' && console.log('console:', m.text()));
  await page.goto(`http://localhost:${port}/${capsules ? '?capsules' : ''}`);
  await page.waitForFunction(() => window.__dw?.ready && window.__dw.stats, null, { timeout: 60000 });
  await page.evaluate(() => { document.getElementById('hud').style.display = 'none'; document.getElementById('help').style.display = 'none'; });
  await page.evaluate(() => window.__dw.respawn(4, 0, Math.PI));
  await page.evaluate((ms) => window.__dw.film(ms), Number(waitMs));
  const cells = [];
  for (const [name, v] of Object.entries(VIEWS)) {
    await page.evaluate((view) => { window.__dw.view = { follow: true, ...view }; }, v);
    await page.evaluate(() => window.__dw.film(5));
    cells.push(`<figure><img src="data:image/jpeg;base64,${(await capture(page)).toString('base64')}"><figcaption>${name}</figcaption></figure>`);
  }
  await page.close();
  const grid = await browser.newPage({ viewport: { width: 4 * 400, height: 100 }, deviceScaleFactor: 1 });
  await grid.setContent(`<style>body{margin:0;background:#111;color:#ddd;font:12px monospace}main{display:grid;grid-template-columns:repeat(4,400px)}
    figure{margin:0}img{width:400px;height:400px;display:block}figcaption{height:18px}</style><main>${cells.join('')}</main>`);
  await capture(grid, { path: out, fullPage: true });
  console.log(`bodyshot ${out}`);
} finally {
  await browser.close();
  server.kill();
}

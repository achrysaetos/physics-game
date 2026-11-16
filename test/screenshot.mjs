import { createRequire } from 'module';
import { spawn } from 'child_process';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright');

const port = 8091;
const query = process.argv[2] ?? '';
const out = process.argv[3] ?? 'docs/m1-screenshot.png';
const server = spawn(process.execPath, ['server.mjs'], { env: { ...process.env, PORT: String(port) }, stdio: 'ignore' });
await new Promise((r) => setTimeout(r, 400));
const browser = await chromium.launch();
try {
  const page = await browser.newPage({ viewport: { width: 1280, height: 720 }, deviceScaleFactor: 1 });
  page.on('console', (m) => m.type() === 'error' && console.log('console error:', m.text()));
  page.on('pageerror', (e) => console.log('page error:', e.message));
  await page.goto(`http://localhost:${port}/${query}`);
  await page.waitForFunction(() => window.__dw?.ready && window.__dw.stats, null, { timeout: 30000 });
  await page.waitForTimeout(2500);
  const info = await page.evaluate(() => ({ backend: window.__dw.backend, zombies: window.__dw.zombies, stats: window.__dw.stats }));
  await page.screenshot({ path: out });
  console.log(`renderer ${info.backend}; zombies ${JSON.stringify(info.zombies.map((z) => `${z.brain} (${z.x.toFixed(1)}, ${z.y.toFixed(1)}) h=${z.height.toFixed(2)}`))}`);
  console.log(`physics ${info.stats.meanUs.toFixed(0)} us/step mean, p95 ${info.stats.p95Us.toFixed(0)}; screenshot ${out}`);
} finally {
  await browser.close();
  server.kill();
}

// Renders test/bodyfit.html: MakeHuman's raw mesh, the bind-space mesh and the MuJoCo rest pose.
// usage: NODE_PATH=$(npm root -g) node test/bodyfit.mjs <out-prefix> [ghost]
import { createRequire } from 'module';
import { spawn } from 'child_process';
import fs from 'fs';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
const [prefix = 'bodyfit', ghost = ''] = process.argv.slice(2);
const port = 20000 + Math.floor(Math.random() * 20000);
const server = spawn(process.execPath, ['server.mjs'], { env: { ...process.env, PORT: String(port) }, stdio: 'ignore' });
await new Promise((r) => setTimeout(r, 400));
const browser = await chromium.launch();
try {
  const page = await browser.newPage({ viewport: { width: 1200, height: 700 } });
  page.on('pageerror', (e) => console.log('page error:', e.message));
  page.on('console', (m) => m.type() === 'error' && console.log('console:', m.text()));
  await page.goto(`http://localhost:${port}/test/bodyfit.html${ghost ? '?ghost' : ''}`);
  await page.waitForFunction(() => window.ready, null, { timeout: 30000 });
  for (const view of ['front', 'side', 'back', 'head']) {
    const url = await page.evaluate((v) => window.shoot(v), view);
    fs.writeFileSync(`${prefix}-${view}.png`, Buffer.from(url.split(',')[1], 'base64'));
  }
  console.log(`bodyfit ${prefix}-{front,side,back,head}.png`);
} finally {
  await browser.close();
  server.kill();
}

// Stills of zombie 0 from named cameras at chosen moments of a scripted scene, as one grid.
// The script is a ;-separated list of steps:
//   film:<ms>                 step physics and effects by exactly ms of sim time
//   shoot:<body>:<weapon>     fire at a body ('chest' is mid-sternum); repeatable
//   snap:<view>,<view>,...    a still from each named camera, at this sim time
//   aim:<pitch>               the player's pitch, for player-view stills
//   log                       print the live wounds
//   layer                     zombie 0's blood layer over the UV atlas, on white
//   hide:<hair|body>, show:.. hide or show zombie 0's hair or body, to see what each draws
//   correct:<on|off>          skin the shoulders and neck with or without their correctives
//   normals:<on|off>          turn the corrected skin's normals with it, or leave them as modelled
//   lod:<d0,d1,d2>            the distances at which each detail level takes over (0,99,99 keeps full detail)
//   hairfar:<level>           the detail level from which the hair draws fewer shells (9 never)
// usage: NODE_PATH=$(npm root -g) node test/stills.mjs <out.png> <script> [zombie distance m] [columns]
// e.g. node test/stills.mjs head.png 'film:1500;snap:face,top,side'
// SCREEN=1920x1080 renders at that size and keeps the middle 640x480 at one pixel per pixel, to
// judge how big things are on a real screen.
import { createRequire } from 'module';
import { spawn } from 'child_process';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
const [out = 'stills.png', script = 'film:1500;snap:face', dist = '4', columns = '4'] = process.argv.slice(2);

// Cameras follow the zombie's pelvis. It is spawned facing the player at the origin, so its
// front faces -x.
const VIEWS = {
  player: { eye: null },
  face: { eye: [-0.55, -0.12, 1.5], look: [0, 0, 1.45] },
  face3q: { eye: [-0.45, -0.38, 1.5], look: [0, 0, 1.45] },
  profile: { eye: [-0.05, -0.6, 1.5], look: [0, 0, 1.45] },
  top: { eye: [-0.35, -0.15, 2.25], look: [0, 0, 1.4] },
  chest: { eye: [-0.75, -0.3, 1.35], look: [0, 0, 1.2] },
  arm: { eye: [-0.35, -0.85, 1.25], look: [0, -0.1, 1.15] },
  armfront: { eye: [-0.8, -0.35, 1.2], look: [0, -0.15, 1.1] },
  armclose: { eye: [-0.15, -0.65, 1.3], look: [-0.15, -0.15, 1.22] },
  elbow: { eye: [0.1, -0.55, 1.15], look: [-0.15, -0.2, 1.2] },
  handclose: { eye: [-0.65, -0.35, 1.15], look: [-0.45, -0.18, 1.15] },
  hands: { eye: [-0.6, -0.2, 1.25], look: [-0.15, 0, 1.15] },
  side: { eye: [0.5, -1.6, 1.3], look: [0.25, 0, 0.8] },
  back: { eye: [1.3, -0.5, 1.5], look: [0, 0, 0.9] },
  full: { eye: [-1.8, -0.6, 1.2], look: [0, 0, 0.9] },
  down: { eye: [0.9, -1.5, 1.4], look: [0, 0, 0.25] },
  downclose: { eye: [0.3, -0.9, 0.9], look: [0, 0, 0.15] },
  // Cameras that follow a segment's bone wherever it lies, for a body on the ground.
  torsoabove: { bone: 'torso', eye: [0.25, -0.35, 0.75] },
  torsoclose: { bone: 'torso', eye: [0.15, -0.25, 0.45] },
  // Cameras fixed over where the zombie stood at the last shot, to see what landed.
  spatter: { mark: true, eye: [0.6, -1.6, 2.0], look: [1.8, 0, 0] },
  spatterclose: { mark: true, eye: [1.4, -0.45, 0.6], look: [1.8, 0, 0] },
  backspatter: { mark: true, eye: [-0.2, -1.0, 1.2], look: [-0.5, 0, 0] },
  shoulder: { eye: [-0.25, -0.55, 1.55], look: [0, -0.15, 1.3] },
  shoulderback: { eye: [0.45, -0.45, 1.6], look: [0, -0.15, 1.3] },
  neck: { bone: 'torso', eye: [0.05, -0.6, 0.2] },
  headabove: { bone: 'head', eye: [0.1, -0.25, 0.35] },
  // The head from 1 m and from half a meter, in front and a little to the side.
  head1m: { bone: 'head', eye: [-0.95, -0.3, 0.05] },
  headclose: { bone: 'head', eye: [-0.47, -0.15, 0.03] },
  bodyabove: { bone: 'waist_lower', eye: [0.6, -1.2, 1.6] },
  ground: { eye: [-0.9, -1.2, 1.1], look: [0.4, 0.3, 0] },
  // Cameras on zombie 0's pool, wherever it spread.
  pool: { pool: true, eye: [0.9, -1.5, 1.5], look: [0, 0, 0] },
  pooltop: { pool: true, eye: [0.01, -0.01, 2.2], look: [0, 0, 0] },
  poolclose: { pool: true, eye: [0.5, -0.7, 0.5], look: [0, 0, 0] },
};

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
  const [sw, sh] = (process.env.SCREEN ?? '640x480').split('x').map(Number);
  const page = await browser.newPage({ viewport: { width: sw, height: sh }, deviceScaleFactor: 1 });
  const clip = { x: (sw - 640) / 2, y: (sh - 480) / 2, width: 640, height: 480 };
  page.on('pageerror', (e) => console.log('page error:', e.message));
  page.on('console', (m) => m.type() === 'error' && console.log('console:', m.text()));
  await page.goto(`http://localhost:${port}/`);
  await page.waitForFunction(() => window.__dw?.ready && window.__dw.stats, null, { timeout: 60000 });
  await page.evaluate(() => { document.getElementById('hud').style.display = 'none'; document.getElementById('help').style.display = 'none'; });
  await page.evaluate((d) => { window.__dw.player.pitch = -0.2; window.__dw.respawn(d, 0.3, Math.PI); }, Number(dist));
  const film = (ms) => page.evaluate((m) => window.__dw.film(m), ms);
  const cells = [];
  let t = 0, shotAt = null, mark = [0, 0, 0];
  for (const step of script.split(';').map((s) => s.trim()).filter(Boolean)) {
    const [op, a, b] = step.split(':');
    if (op === 'film') {
      await film(Number(a));
      t += Number(a);
    } else if (op === 'aim') {
      await page.evaluate((p) => { window.__dw.player.pitch = p; }, Number(a));
    } else if (op === 'shoot') {
      await page.evaluate(({ n, w }) => (n === 'chest'
        ? window.__dw.shootBody('torso', w, 0, [0, 0, -0.1])
        : window.__dw.shootBody(n, w)), { n: a, w: b ?? 'pistol' });
      shotAt = t;
      mark = await page.evaluate(() => [window.__dw.zombies[0].x, window.__dw.zombies[0].y, 0]);
    } else if (op === 'lod') {
      await page.evaluate((l) => { window.__dw.bodies().levels = l; }, a.split(',').map(Number));
    } else if (op === 'hairfar') {
      await page.evaluate((l) => { window.__dw.bodies().hairFarLevel = l; }, Number(a));
    } else if (op === 'normals') {
      await page.evaluate((on) => { window.__dw.bodies().normalTurns.value = on ? 1 : 0; }, a !== 'off');
    } else if (op === 'correct') {
      await page.evaluate((on) => { window.__dw.bodies().correcting = on; }, a !== 'off');
    } else if (op === 'hide' || op === 'show') {
      await page.evaluate(({ n, on }) => { const z = window.__dw.bodies().zombies[0]; (n === 'hair' ? [z.hair] : z.meshes).forEach((m) => { m.material.visible = on; }); }, { n: a, on: op === 'show' });
    } else if (op === 'log') {
      console.log(t, JSON.stringify(await page.evaluate(() => window.__dw.wounds().wounds.filter((w) => w.active)
        .map((w) => ({ kind: w.kind, cloth: w.cloth, soak: +w.soak.toFixed(3), bleed: +w.bleed.toFixed(2), seg: window.__dw.bodies().segments[w.seg] })))),
        JSON.stringify(await page.evaluate(() => window.__dw.wounds().stats)));
    } else if (op === 'layer') {
      const url = await page.evaluate(async () => {
        const dw = window.__dw, rt = dw.wounds().blood.targets[0], N = 1024;
        const px = await dw.renderer.readRenderTargetPixelsAsync(rt, 0, 0, N, N);
        const c = document.createElement('canvas');
        c.width = c.height = N;
        const g = c.getContext('2d'), img = g.createImageData(N, N);
        const flip = dw.backend.includes('WebGL');
        for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
          const o = 4 * ((flip ? N - 1 - y : y) * N + x), q = 4 * (y * N + x), a = px[o + 3];
          img.data[q] = px[o] + 255 - a; img.data[q + 1] = px[o + 1] + 255 - a; img.data[q + 2] = px[o + 2] + 255 - a; img.data[q + 3] = 255;
        }
        g.putImageData(img, 0, 0);
        return c.toDataURL('image/jpeg', 0.9);
      });
      cells.push(`<figure><img src="${url}" style="object-fit:contain;background:#fff"><figcaption>blood layer, ${t} ms</figcaption></figure>`);
    } else if (op === 'snap') {
      for (const name of a.split(',')) {
        const v = VIEWS[name];
        if (!v) throw new Error(`unknown view ${name}`);
        await page.evaluate((view) => {
          const dw = window.__dw;
          if (view.pool) {
            const c = dw.gore().pool(0)?.center ?? [dw.zombies[0].x, dw.zombies[0].y];
            dw.view = { follow: false, eye: view.eye.map((x, k) => x + (c[k] ?? 0)), look: view.look.map((x, k) => x + (c[k] ?? 0)) };
          } else if (view.mark) {
            dw.view = { follow: false, eye: view.eye.map((x, k) => x + view.at[k]), look: view.look.map((x, k) => x + view.at[k]) };
          } else if (view.bone) {
            const B = dw.bodies(), m = B.zombies[0].bones[B.segments.indexOf(view.bone)].matrixWorld.elements;
            const at = [m[12], m[13], m[14]];
            dw.view = { follow: false, eye: at.map((x, k) => x + view.eye[k]), look: at };
          } else {
            dw.view = view.eye ? { follow: true, ...view } : null;
          }
        }, { ...v, at: mark });
        await film(0);
        const label = `${name}, ${shotAt == null ? `${t} ms` : `${t - shotAt} ms after the shot`}`;
        cells.push(`<figure><img src="data:image/jpeg;base64,${(await capture(page, { type: 'jpeg', quality: 88, clip })).toString('base64')}"><figcaption>${label}</figcaption></figure>`);
      }
    } else {
      throw new Error(`unknown step ${step}`);
    }
  }
  await page.close();
  const cols = Number(columns);
  const grid = await browser.newPage({ viewport: { width: cols * 480, height: 100 }, deviceScaleFactor: 1 });
  await grid.setContent(`<style>body{margin:0;background:#111;color:#ddd;font:12px monospace}main{display:grid;grid-template-columns:repeat(${cols},480px)}
    figure{margin:0}img{width:480px;height:360px;display:block;object-fit:cover}figcaption{height:18px}</style><main>${cells.join('')}</main>`);
  await capture(grid, { path: out, fullPage: true });
  console.log(`stills ${out}`);
} finally {
  await browser.close();
  server.kill();
}

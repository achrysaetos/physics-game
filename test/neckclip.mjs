// How far the chin and jaw sink into the chest as the neck bends: over a pistol hit that ducks
// the head and three shotgun blasts that fold the body, each frame the head's skin vertices are
// tested against the nearest chest vertex's skinned surface, and the skinned mesh is cut by three
// planes along the chest's midline: where an outline of head skin crosses an outline of chest
// skin, one passes through the other.
// usage: NODE_PATH=$(npm root -g) node test/neckclip.mjs [still.png] [frames.json]
//   still.png: the worst frame, beside its cut; frames.json: every frame's bones and what was
//   measured on it, in test/stretch.mjs's format, for scripts/fit-neck.mjs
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
  const [still, dump] = process.argv.slice(2);
  page.on('pageerror', (e) => console.log('page error:', e.message));
  await page.goto(`http://localhost:${port}/`);
  await page.waitForFunction(() => window.__dw?.ready && window.__dw.stats, null, { timeout: 60000 });
  await page.evaluate(() => { document.getElementById('hud').style.display = 'none'; document.getElementById('help').style.display = 'none'; });
  await page.evaluate(async () => {
    const dw = window.__dw, B = dw.bodies(), S = dw.wounds().surface, N = await import('/test/neckcut.mjs');
    const region = N.neckRegion(S, B.segments), { chest, neckZ } = region;
    const V = dw.wounds().wounds[0].bind.constructor, _v = new V();
    const skinning = () => {
      const sk = B.zombies[0].mesh.skeleton;
      return sk.bones.map((b, k) => b.matrixWorld.clone().multiply(sk.boneInverses[k]).elements);
    };
    const world = (v) => B.vertex(0, v, _v).toArray();
    window.__drawSection = (cuts) => {
      const c = document.createElement('canvas');
      c.width = 480; c.height = 480;
      const g = c.getContext('2d');
      g.fillStyle = '#fff'; g.fillRect(0, 0, 480, 480);
      const all = cuts.flatMap((k) => k.segs.flatMap((s) => [s.a, s.b]));
      const cx = all.reduce((a, p) => a + p[0], 0) / all.length, cy = all.reduce((a, p) => a + p[1], 0) / all.length;
      const X = (p) => 240 + (p[0] - cx) * 1200, Y = (p) => 240 - (p[1] - cy) * 1200;
      cuts.forEach((k, i) => {
        for (const s of k.segs) {
          g.strokeStyle = s.head ? ['#1f5fbf', '#3a8be0', '#7bb3f0'][i] : ['#b02a2a', '#d65c5c', '#eb9a9a'][i];
          g.lineWidth = i === 1 ? 2 : 1;
          g.beginPath(); g.moveTo(X(s.a), Y(s.a)); g.lineTo(X(s.b), Y(s.b)); g.stroke();
        }
        g.fillStyle = '#000';
        for (const h of k.hits) { g.beginPath(); g.arc(X(h), Y(h), 4, 0, 7); g.fill(); }
      });
      g.font = '13px monospace'; g.fillStyle = '#000';
      g.fillText('cut along the chest midline and 4 cm either side; 1 cm = 12 px', 8, 18);
      g.fillText('blue: head skin, red: chest skin, black: crossings', 8, 36);
      return c.toDataURL('image/png');
    };
    // A camera in front of and below the chin, fixed in the chest's frame, looking up at the throat.
    window.__throatView = () => {
      const sk = B.zombies[0].mesh.skeleton, m = sk.bones[chest].matrixWorld.clone().multiply(sk.boneInverses[chest]);
      const at = (x, y, z) => new V(x, y, z).applyMatrix4(m).toArray();
      dw.view = { follow: false, eye: at(0.42, -0.22, neckZ - 0.12), look: at(0.02, 0, neckZ - 0.02) };
    };
    // The worst frame's cuts are drawn from __cuts; the skinning matrices go to the frames dump.
    window.__clip = () => {
      const K = skinning(), c = N.clip(region, world, K);
      window.__rest ??= K;
      window.__cuts = c.cuts;
      return { depth: c.depth, crossings: c.crossings, bend: (180 / Math.PI) * N.headTurn(region, window.__rest, K), bones: B.zombies[0].mesh.skeleton.bones.map((b) => Array.from(b.matrixWorld.elements)) };
    };
  });
  const film = (ms) => page.evaluate((m) => window.__dw.film(m), ms);
  await page.evaluate(() => window.__dw.respawn(3, 0.2, Math.PI));
  await film(1000);
  let worst = { depth: -Infinity }, rest = null, most = 0;
  const byTurn = [[0, 30], [30, 45], [45, 60], [60, 180]].map(([lo, hi]) => ({ lo, hi, frames: 0, crossed: 0 }));
  const frames = [], measured = [];
  const watch = async (ms) => {
    for (let t = 0; t < ms; t += 50) {
      await film(50);
      const c = await page.evaluate(() => window.__clip());
      frames.push(c.bones);
      measured.push({ depth: c.depth, crossings: c.crossings, bend: c.bend });
      rest ??= c;
      if (c.bend < 60 && (c.crossings > (worst.crossings ?? -1) || (c.crossings === worst.crossings && c.depth > worst.depth))) {
        worst = c;
        if (still) {
          await page.evaluate(() => window.__throatView());
          await film(0);
          const shot = (await page.screenshot()).toString('base64');
          const section = await page.evaluate(() => window.__drawSection(window.__cuts));
          worst.frame = { shot, section };
          await page.evaluate(() => { window.__dw.view = null; });
        }
      }
      most = Math.max(most, c.bend);
      const b = byTurn.find((r) => c.bend < r.hi);
      b.frames++;
      if (c.crossings) b.crossed++;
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
  if (still && worst.frame) {
    const png = await page.evaluate(async ({ shot, section }) => {
      const load = async (src) => { const i = new Image(); i.src = src; await i.decode(); return i; };
      const a = await load(`data:image/png;base64,${shot}`), b = await load(section);
      const c = document.createElement('canvas');
      c.width = a.width + b.width; c.height = Math.max(a.height, b.height);
      const g = c.getContext('2d');
      g.drawImage(a, 0, 0); g.drawImage(b, a.width, 0);
      return c.toDataURL('image/png').split(',')[1];
    }, worst.frame);
    (await import('fs')).writeFileSync(still, Buffer.from(png, 'base64'));
  }
  if (dump) {
    const meta = await page.evaluate(() => {
      const B = window.__dw.bodies(), sk = B.zombies[0].mesh.skeleton, S = window.__dw.wounds().surface;
      return { joints: window.__dw.fit().joints.map((j) => [j.x, j.y, j.z]), segments: B.segments, boneInverses: sk.boneInverses.map((m) => Array.from(m.elements)), pos: Array.from(S.pos), nrm: Array.from(S.nrm), idx: Array.from(S.idx), skinIndex: Array.from(S.skinIndex), skinWeight: Array.from(S.skinWeight) };
    });
    (await import('fs')).writeFileSync(dump, JSON.stringify({ ...meta, frames, measured }));
  }
  const say = (c) => (c.depth > 0 ? `${(100 * c.depth).toFixed(1)} cm inside the chest` : `${(-100 * c.depth).toFixed(1)} cm clear of the chest`);
  console.log(`standing: chin ${say(rest)}, ${rest.crossings} crossings in the midline cuts`);
  console.log(`worst within a human neck's 60 deg over a pistol hit, three shotgun blasts and the fall (most crossings, then deepest): chin ${say(worst)} with the head turned ${worst.bend.toFixed(0)} deg on the chest from standing; most turned ${most.toFixed(0)} deg`);
  console.log(`frames where head and chest skin cross in the midline cuts, by the head's turn on the chest: ${byTurn.map((r) => `${r.lo}-${r.hi} deg ${r.crossed} of ${r.frames}`).join(', ')}; ${worst.crossings} crossings in the worst frame`);
} finally {
  await browser.close();
  server.kill();
}

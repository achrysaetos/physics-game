// How far the chin and jaw sink into the chest as the neck bends: over a pistol hit that ducks
// the head and three shotgun blasts that fold the body, each frame the head's skin vertices are
// tested against the nearest chest vertex's skinned surface, and the skinned mesh is cut by three
// planes along the chest's midline: where an outline of head skin crosses an outline of chest
// skin, one passes through the other.
// usage: NODE_PATH=$(npm root -g) node test/neckclip.mjs [still.png]   (the worst frame, beside its cut)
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
  const still = process.argv[2];
  page.on('pageerror', (e) => console.log('page error:', e.message));
  await page.goto(`http://localhost:${port}/`);
  await page.waitForFunction(() => window.__dw?.ready && window.__dw.stats, null, { timeout: 60000 });
  await page.evaluate(() => { document.getElementById('hud').style.display = 'none'; document.getElementById('help').style.display = 'none'; });
  await page.evaluate(() => {
    const dw = window.__dw, B = dw.bodies(), S = dw.wounds().surface, seg = (n) => B.segments.indexOf(n);
    const head = seg('head'), chest = seg('torso');
    // The chin and jaw (the front of the head below the mouth) against the front of the chest
    // below the collarbones; the neck between them is left out, where head and chest skin meet.
    const all = [], P = S.pos;
    for (let v = 0; v < S.nv; v++) if (S.skinIndex[4 * v] === head && S.skinWeight[4 * v] > 200) all.push(v);
    const zs = all.map((v) => P[3 * v + 2]).sort((a, b) => a - b), xs = all.map((v) => P[3 * v]).sort((a, b) => a - b);
    const chinTop = zs[0] + 0.07, front = xs[Math.floor(0.6 * xs.length)];
    const heads = all.filter((v) => P[3 * v + 2] < chinTop && P[3 * v] > front);
    const neckZ = zs[0];
    const chests = [];
    for (let v = 0; v < S.nv; v++) {
      if (S.skinIndex[4 * v] === chest && S.skinWeight[4 * v] > 128 && P[3 * v + 2] < neckZ - 0.03 && S.nrm[3 * v] > 0.3) chests.push(v);
    }
    const V = dw.wounds().wounds[0].bind.constructor;
    // Triangles of the neck region, each tagged head or chest by its first vertex's main bone.
    const cut = [];
    for (let t = 0; t < S.nt; t++) {
      const v = S.idx[3 * t], z = P[3 * v + 2];
      if (z < neckZ - 0.3 || z > neckZ + 0.15 || Math.abs(P[3 * v + 1]) > 0.1) continue;
      let b = 0;
      for (let k = 1; k < 4; k++) if (S.skinWeight[4 * v + k] > S.skinWeight[4 * v + b]) b = k;
      b = S.skinIndex[4 * v + b];
      if (b === head || b === chest) cut.push([t, b === head]);
    }
    // The cut at lateral offset y in the chest's frame: segments in (forward, up) chest coordinates.
    window.__section = (y) => {
      const sk = B.zombies[0].mesh.skeleton;
      const toChest = sk.bones[chest].matrixWorld.clone().multiply(sk.boneInverses[chest]).invert();
      const at = new Map(), local = (v) => at.get(v) ?? at.set(v, B.vertex(0, v, new V()).applyMatrix4(toChest)).get(v);
      const segs = [];
      for (const [t, isHead] of cut) {
        const p = [0, 1, 2].map((c) => local(S.idx[3 * t + c])), pts = [];
        for (let e = 0; e < 3; e++) {
          const a = p[e], b = p[(e + 1) % 3], da = a.y - y, db = b.y - y;
          if (da * db >= 0 || da === db) continue;
          const f = da / (da - db);
          pts.push([-(a.x + f * (b.x - a.x)), a.z + f * (b.z - a.z)]);
        }
        if (pts.length === 2) segs.push({ a: pts[0], b: pts[1], head: isHead });
      }
      // Proper crossings of head segments with chest segments; ones that only meet end to end are
      // the seam where the neck's head skin joins its chest skin.
      const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
      const near = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1]) < 0.002;
      const hs = segs.filter((s) => s.head), cs = segs.filter((s) => !s.head), hits = [];
      for (const h of hs) for (const c of cs) {
        if (near(h.a, c.a) || near(h.a, c.b) || near(h.b, c.a) || near(h.b, c.b)) continue;
        const d1 = cross(c.a, c.b, h.a), d2 = cross(c.a, c.b, h.b), d3 = cross(h.a, h.b, c.a), d4 = cross(h.a, h.b, c.b);
        if (d1 * d2 < 0 && d3 * d4 < 0) hits.push([(h.a[0] + h.b[0]) / 2, (h.a[1] + h.b[1]) / 2]);
      }
      return { segs, hits };
    };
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
    window.__clip = () => {
      const sk = B.zombies[0].mesh.skeleton;
      const m = sk.bones[chest].matrixWorld.clone().multiply(sk.boneInverses[chest]);
      const cp = chests.map((v) => B.vertex(0, v, new V())), cn = chests.map((v) => new V().fromArray(S.nrm, 3 * v).transformDirection(m));
      // Closest approach of the chin to the chest: the chin vertex's height over the nearest
      // chest vertex's tangent plane, negative when it is inside.
      let gap = Infinity;
      for (const v of heads) {
        const p = B.vertex(0, v, new V());
        let best = Infinity, k = -1;
        cp.forEach((c, j) => { const d = c.distanceToSquared(p); if (d < best) { best = d; k = j; } });
        gap = Math.min(gap, p.clone().sub(cp[k]).dot(cn[k]));
      }
      const rel = sk.bones[chest].matrixWorld.clone().invert().multiply(sk.bones[head].matrixWorld);
      window.__rest ??= rel.clone().invert();
      const r = window.__rest.clone().multiply(rel).elements;
      const bend = (Math.acos(Math.max(-1, Math.min(1, (r[0] + r[5] + r[10] - 1) / 2))) * 180) / Math.PI;
      const crossings = [-0.04, 0, 0.04].reduce((n, y) => n + window.__section(y).hits.length, 0);
      return { depth: -gap, bend, crossings };
    };
  });
  const film = (ms) => page.evaluate((m) => window.__dw.film(m), ms);
  await page.evaluate(() => window.__dw.respawn(3, 0.2, Math.PI));
  await film(1000);
  let worst = { depth: -Infinity }, rest = null, most = 0;
  const byTurn = [[0, 30], [30, 45], [45, 60], [60, 180]].map(([lo, hi]) => ({ lo, hi, frames: 0, crossed: 0 }));
  const watch = async (ms) => {
    for (let t = 0; t < ms; t += 50) {
      await film(50);
      const c = await page.evaluate(() => window.__clip());
      rest ??= c;
      if (c.bend < 60 && (c.crossings > (worst.crossings ?? -1) || (c.crossings === worst.crossings && c.depth > worst.depth))) {
        worst = c;
        if (still) {
          await page.evaluate(() => window.__throatView());
          await film(0);
          const shot = (await page.screenshot()).toString('base64');
          const section = await page.evaluate(() => window.__drawSection([-0.04, 0, 0.04].map((y) => window.__section(y))));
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
  const say = (c) => (c.depth > 0 ? `${(100 * c.depth).toFixed(1)} cm inside the chest` : `${(-100 * c.depth).toFixed(1)} cm clear of the chest`);
  console.log(`standing: chin ${say(rest)}, ${rest.crossings} crossings in the midline cuts`);
  console.log(`worst within a human neck's 60 deg over a pistol hit, three shotgun blasts and the fall (most crossings, then deepest): chin ${say(worst)} with the head turned ${worst.bend.toFixed(0)} deg on the chest from standing; most turned ${most.toFixed(0)} deg`);
  console.log(`frames where head and chest skin cross in the midline cuts, by the head's turn on the chest: ${byTurn.map((r) => `${r.lo}-${r.hi} deg ${r.crossed} of ${r.frames}`).join(', ')}; ${worst.crossings} crossings in the worst frame`);
} finally {
  await browser.close();
  server.kill();
}

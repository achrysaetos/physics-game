// Where the effects' main-thread CPU time goes under fire with 20 zombies, as test/gore.mjs fires:
// V8's sampling profiler over the firing, the samples inside the effects' and skinning's update
// grouped into frames, then the functions that take the time in all frames and in the worst ones.
// usage: NODE_PATH=$(npm root -g) [SECONDS=20] [WORST=3] node test/effectsprof.mjs
import { createRequire } from 'module';
import { spawn } from 'child_process';
import os from 'os';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
const port = 20000 + Math.floor(Math.random() * 20000);
const server = spawn(process.execPath, ['server.mjs'], { env: { ...process.env, PORT: String(port) }, stdio: 'ignore' });
await new Promise((r) => setTimeout(r, 400));
const browser = await chromium.launch();
try {
  const page = await browser.newPage({ viewport: { width: 960, height: 540 }, deviceScaleFactor: 1 });
  page.on('pageerror', (e) => console.log('page error:', e.message));
  await page.goto(`http://localhost:${port}/?bench=20`);
  await page.waitForFunction(() => window.__dw?.ready && window.__dw.stats, null, { timeout: 60000 });
  await page.waitForTimeout(3000);
  await page.evaluate(() => {
    const parts = ['torso', 'head', 'waist_lower', 'thigh_left', 'shin_right', 'upper_arm_left'];
    let k = 0;
    window.__fire = setInterval(() => {
      const z = Math.floor(Math.random() * window.__dw.zombies.length);
      window.__dw.shootBody(parts[Math.floor(Math.random() * parts.length)], k++ % 4 === 3 ? 'shotgun' : 'pistol', z);
    }, 150);
  });
  const cdp = await page.context().newCDPSession(page);
  await cdp.send('Profiler.enable');
  await cdp.send('Profiler.setSamplingInterval', { interval: 50 });
  await cdp.send('Profiler.start');
  await page.waitForTimeout(1000 * Number(process.env.SECONDS ?? 20));
  const { profile } = await cdp.send('Profiler.stop');
  await page.evaluate(() => clearInterval(window.__fire));

  const byId = new Map(profile.nodes.map((n) => [n.id, n])), parent = new Map();
  for (const n of profile.nodes) for (const c of n.children ?? []) parent.set(c, n.id);
  const isRoot = (n) => n.callFrame.functionName === 'update' && /\/src\/(gore|zombies)\.js/.test(n.callFrame.url);
  const rootOf = new Map();
  const root = (id) => {
    if (rootOf.has(id)) return rootOf.get(id);
    const n = byId.get(id), p = parent.get(id);
    const r = isRoot(n) ? id : p != null ? root(p) : null;
    rootOf.set(id, r);
    return r;
  };
  // A sample's name: its function, and the effects function under the root it was called from,
  // so time inside three.js or the engine says which of ours asked for it.
  const label = (id) => {
    const chain = [];
    for (let x = id; x != null && !isRoot(byId.get(x)); x = parent.get(x)) chain.push(byId.get(x).callFrame);
    const own = chain.find((f) => /\/src\//.test(f.url)) ?? chain.at(-1) ?? byId.get(id).callFrame;
    const self = byId.get(id).callFrame;
    const where = (f) => `${f.functionName || '(anon)'} ${f.url.split('/').pop()}:${f.lineNumber + 1}`;
    return self === own ? where(self) : `${where(own)} > ${where(self)}`;
  };
  // The two calls under the root a sample was made from: the effect it is the cost of.
  const phase = (id) => {
    const chain = [];
    let x = id;
    for (; x != null && !isRoot(byId.get(x)); x = parent.get(x)) chain.unshift(byId.get(x).callFrame);
    const name = (f) => `${f.functionName || '(anon)'} ${f.url.split('/').pop()}:${f.lineNumber + 1}`;
    return [byId.get(x).callFrame.url.split('/').pop(), ...chain.slice(0, Number(process.env.DEPTH ?? 2)).map(name)].join(' > ') + (chain.length ? '' : ' (self)');
  };
  const gaps = [...profile.timeDeltas].sort((a, b) => a - b), dt = gaps[Math.floor(gaps.length / 2)] / 1000;
  const frames = [];
  let t = profile.startTime, last = -Infinity;
  profile.samples.forEach((id, k) => {
    t += profile.timeDeltas[k];
    if (root(id) == null) return;
    if (t - last > 50000) frames.push(new Map());
    const f = frames[frames.length - 1], name = label(id);
    f.set(name, (f.get(name) ?? 0) + dt);
    f.phases ??= new Map();
    f.phases.set(phase(id), (f.phases.get(phase(id)) ?? 0) + dt);
    last = t;
  });
  const total = (f) => [...f.values()].reduce((a, b) => a + b, 0);
  const top = (m, n) => [...m].sort((a, b) => b[1] - a[1]).slice(0, n).map(([k, v]) => `    ${v.toFixed(2).padStart(6)} ms  ${k}`).join('\n');
  const all = new Map(), phases = new Map();
  for (const f of frames) for (const [k, v] of f) all.set(k, (all.get(k) ?? 0) + v / frames.length);
  for (const f of frames) for (const [k, v] of f.phases) phases.set(k, (phases.get(k) ?? 0) + v / frames.length);
  const costs = frames.map(total).sort((a, b) => a - b);
  console.log(`${frames.length} frames, load average ${os.loadavg()[0].toFixed(1)}; effects and skinning CPU per frame: mean ${(costs.reduce((a, b) => a + b, 0) / costs.length).toFixed(2)} ms, p50 ${costs[Math.floor(0.5 * (costs.length - 1))].toFixed(2)}, p95 ${costs[Math.floor(0.95 * (costs.length - 1))].toFixed(2)}, max ${costs.at(-1).toFixed(2)}`);
  console.log(`  mean per frame by effect:\n${top(phases, 30)}`);
  console.log(`  mean per frame by function:\n${top(all, 25)}`);
  for (const f of [...frames].sort((a, b) => total(b) - total(a)).slice(0, Number(process.env.WORST ?? 3))) {
    console.log(`  a worst frame, ${total(f).toFixed(2)} ms, by effect:\n${top(f.phases, 6)}\n  by function:\n${top(f, 10)}`);
  }
} finally {
  await browser.close();
  server.kill();
}

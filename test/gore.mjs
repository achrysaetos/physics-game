// Browser checks for wound ballistics on the live page with 20 zombies: hits come back with wound
// data, wounds bleed from where the segment is now, misses leave marks, effects stay inside their
// pools, the skinned mesh follows the physics bodies through a fall, a wound stays put on the
// moving mesh, blood runs across segments, the shirt soaks and the hands that clutch the wound
// come away bloody, a pool spreads under a downed body, spatter lands in shapes that show its
// direction, a corpse drains into its pool, and what the effects and skinning cost per frame
// while all 20 are being shot.
// usage: NODE_PATH=$(npm root -g) node test/gore.mjs
import { createRequire } from 'module';
import { spawn } from 'child_process';
import os from 'os';

const require = createRequire(import.meta.url);
const { chromium } = require('playwright');
const ZOMBIES = 20;
const results = [];
const check = (name, ok, detail) => {
  results.push(ok);
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}  ${detail}`);
};
const fmt = (x, d = 2) => Number(x).toFixed(d);

const port = 20000 + Math.floor(Math.random() * 20000);
const server = spawn(process.execPath, ['server.mjs'], { env: { ...process.env, PORT: String(port) }, stdio: 'ignore' });
await new Promise((r) => setTimeout(r, 400));
const browser = await chromium.launch();
try {
  const page = await browser.newPage({ viewport: { width: 960, height: 540 }, deviceScaleFactor: 1 });
  page.on('pageerror', (e) => console.log('page error:', e.message));
  page.on('console', (m) => m.type() === 'error' && console.log('console:', m.text()));
  await page.goto(`http://localhost:${port}/?bench=${ZOMBIES}`);
  await page.waitForFunction(() => window.__dw?.ready && window.__dw.stats, null, { timeout: 60000 });
  const backend = await page.evaluate(() => window.__dw.backend);
  console.log(`INFO  renderer ${backend}, ${ZOMBIES} zombies, headless Chromium`);

  // Samples each animation frame's interval and the effects' own update time.
  const sample = (ms) => page.evaluate((dur) => new Promise((resolve) => {
    const frames = [], gore = [], parts = [];
    let last = performance.now();
    const t0 = last;
    const tick = (now) => {
      frames.push(now - last);
      gore.push(window.__dw.gore().stats.updateMs + window.__dw.bodies().stats.updateMs);
      parts.push({ ...window.__dw.gore().stats.parts, skinning: window.__dw.bodies().stats.updateMs });
      last = now;
      if (now - t0 < dur) requestAnimationFrame(tick);
      else resolve({ frames, gore, parts });
    };
    requestAnimationFrame(tick);
  }), ms);
  const summary = (xs) => {
    const s = [...xs].sort((a, b) => a - b);
    return { mean: xs.reduce((a, b) => a + b, 0) / xs.length, p50: s[Math.floor(0.5 * (s.length - 1))], p95: s[Math.floor(0.95 * (s.length - 1))], max: s.at(-1) };
  };

  // On a slow, loaded machine the page takes long enough to start that the horde has reached the
  // player by now, and a zombie standing on the floor spot below takes the shot meant for it and
  // bleeds where the checks below expect only zombie 0 to. The horde starts again 10 to 14 m
  // behind the player, clear of the floor spot and of zombie 0 in front.
  const scatter = () => page.evaluate(() => {
    for (let z = 1; z < window.__dw.zombies.length; z++) {
      const a = Math.PI * (0.75 + 0.5 * Math.random()), r = 10 + 4 * Math.random();
      window.__dw.respawn(r * Math.cos(a), r * Math.sin(a), a + Math.PI, z);
    }
  });
  await scatter();
  await page.waitForTimeout(300);
  {
    // Straight down beside the player's feet, clear of the horde.
    // Counted in frames, not wall time: the first frames compile shaders and take seconds on a loaded machine.
    const { frames, ms } = await page.evaluate(async () => {
      const before = window.__dw.gore().stats.holes, t0 = performance.now();
      window.__dw.shoot('pistol', [0.25, -0.25, -1]);
      let n = 0;
      while (window.__dw.gore().stats.holes <= before && n < 10 && performance.now() - t0 < 60000) {
        await new Promise((r) => requestAnimationFrame(r));
        n++;
      }
      return { frames: window.__dw.gore().stats.holes > before ? n : null, ms: performance.now() - t0 };
    });
    check('misses leave a mark', frames != null && frames <= 5,
      frames != null ? `floor shot left a bullet hole and a dust puff after ${frames} frames, ${ms.toFixed(0)} ms (need <= 5 frames)` : `no hole ${ms.toFixed(0)} ms after a floor shot`);
  }

  await page.waitForTimeout(1500);
  const children = await page.evaluate(() => window.__dw.gore().viewmodel.parent.parent.children.length);
  const idle = await sample(4000);

  {
    await page.evaluate(() => { window.__dw.respawn(3, 0.2, Math.PI, 0); window.__dw.player.yaw = 0; });
    await page.waitForTimeout(300);
    const before = await page.evaluate(() => window.__dw.gore().stats.wounds);
    await page.evaluate(() => window.__dw.shootBody('torso', 'pistol', 0));
    await page.waitForFunction((n) => window.__dw.gore().stats.wounds > n, before, { timeout: 5000 });
    const hit = await page.evaluate(() => ({ latency: window.__dw.hitLatencyMs, wounds: window.__dw.gore().stats.wounds }));
    check('pistol through-and-through', hit.wounds - before === 2, `${hit.wounds - before} wounds painted (entry and exit), hit reply after ${fmt(hit.latency, 1)} ms`);
  }

  {
    // Drips must leave the wound where the torso is now, not where it was when shot or last frame.
    // Drops let go from where blood ran to (flag 2: a fingertip, an elbow) are not the wound's.
    // Drops born this frame with a drip's low speed are drips; their distance to the chest's bone is checked every
    // frame from 1 s after the shot, until a dozen have been seen and the chest has moved 40 cm.
    await page.waitForTimeout(1000);
    const drift = await page.evaluate(() => new Promise((resolve) => {
      const B = window.__dw.bodies(), chest = B.zombies[0].bones[B.segments.indexOf('torso')].matrixWorld;
      const at = () => [chest.elements[12], chest.elements[13]];
      const W = window.__dw.wounds(), V = B.zombies[0].bones[0].position.constructor, q = new V();
      // For a drip far from the chest, the nearest live wound and whose it is, so a failure says where the drip came from.
      const source = (x, y, z) => W.wounds.filter((w) => w.active)
        .map((w) => (W.worldPoint(w, q), { z: w.z, kind: w.kind, d: Math.hypot(q.x - x, q.y - y, q.z - z) }))
        .sort((a, b) => a.d - b.d)[0];
      const start = at(), near = [], strays = [], t0 = performance.now();
      let moved = 0;
      const tick = (now) => {
        const d = window.__dw.gore().drops, [x, y] = at();
        moved = Math.max(moved, Math.hypot(x - start[0], y - start[1]));
        for (let i = 0; i < d.n; i++) {
          const speed = Math.hypot(d.v[3 * i], d.v[3 * i + 1]);
          if ((d.flags[i] & 3) !== 1 || d.age[i] !== 0 || speed >= 0.3) continue;
          const r = Math.hypot(d.p[3 * i] - x, d.p[3 * i + 1] - y);
          near.push(r);
          if (r > 0.25 && strays.length < 3) strays.push(source(d.p[3 * i], d.p[3 * i + 1], d.p[3 * i + 2]));
        }
        if ((now - t0 < 4000 || near.length < 12 || moved < 0.4) && now - t0 < 45000) requestAnimationFrame(tick);
        else resolve({ moved, near, strays });
      };
      requestAnimationFrame(tick);
    }));
    const moved = drift.moved;
    const far = drift.near.filter((r) => r > 0.25).length;
    check('wounds ride the body', moved > 0.4 && drift.near.length >= 5 && far === 0,
      `chest moved ${fmt(moved)} m; ${drift.near.length} fresh drips seen, ${far} more than 0.25 m from the chest (farthest ${fmt(Math.max(...drift.near))} m)${far ? `; nearest live wounds to the first far ones ${JSON.stringify(drift.strays.map((w) => w && { ...w, d: +w.d.toFixed(2) }))}` : ''}`);
  }

  // Sustained fire for 20 s, so the slow software renderer still gives the percentiles enough frames:
  // a pistol shot every 150 ms and a shotgun blast every 600 ms at random zombies.
  await page.evaluate(() => {
    const parts = ['torso', 'head', 'waist_lower', 'thigh_left', 'shin_right', 'upper_arm_left'];
    let k = 0;
    window.__fire = setInterval(() => {
      const z = Math.floor(Math.random() * window.__dw.zombies.length);
      window.__dw.shootBody(parts[Math.floor(Math.random() * parts.length)], k++ % 4 === 3 ? 'shotgun' : 'pistol', z);
    }, 150);
  });
  // V8's sampling profiler runs alongside, so each frame's effect cost can also be read as CPU
  // time: a sample is taken only while the main thread runs, so time the thread spends
  // descheduled by other processes (or by the software renderer's own threads) is not counted,
  // as it is in the wall-clock times.
  const cdp = await page.context().newCDPSession(page);
  await cdp.send('Profiler.enable');
  await cdp.send('Profiler.setSamplingInterval', { interval: 50 });
  await cdp.send('Profiler.start');
  const firing = await sample(20000);
  const { profile } = await cdp.send('Profiler.stop');
  await page.evaluate(() => clearInterval(window.__fire));
  const cpuFrames = (() => {
    const byId = new Map(profile.nodes.map((n) => [n.id, n])), parent = new Map();
    for (const n of profile.nodes) for (const c of n.children ?? []) parent.set(c, n.id);
    const isRoot = (n) => n.callFrame.functionName === 'update' && /\/src\/(gore|zombies)\.js/.test(n.callFrame.url);
    const inside = new Map();
    const within = (id) => {
      if (inside.has(id)) return inside.get(id);
      const n = byId.get(id), p = parent.get(id);
      const v = isRoot(n) || (p != null && within(p));
      inside.set(id, v);
      return v;
    };
    // Effect samples grouped into frames: frames are hundreds of ms apart here.
    const frames = [];
    let t = profile.startTime, last = -Infinity;
    profile.samples.forEach((id, k) => {
      t += profile.timeDeltas[k];
      if (!within(id)) return;
      if (t - last > 50000) frames.push(0);
      frames[frames.length - 1] += 1;
      last = t;
    });
    // The sampling interval actually achieved, in ms: the median gap between samples.
    const gaps = [...profile.timeDeltas].sort((a, b) => a - b), dt = gaps[Math.floor(gaps.length / 2)] / 1000;
    return frames.map((n) => n * dt);
  })();
  const after = await page.evaluate(() => {
    const g = window.__dw.gore();
    return { children: g.viewmodel.parent.parent.children.length, drops: g.drops.n, dropCap: g.drops.cap, mist: g.mist.n, mistCap: g.mist.cap, ...g.stats };
  });
  check('pools hold', after.children === children && after.drops <= after.dropCap && after.mist <= after.mistCap,
    `scene objects ${children} -> ${after.children}; live drops ${after.drops}/${after.dropCap}, mist ${after.mist}/${after.mistCap}; ${after.wounds} wounds, ${after.splats} splats, ${after.holes} holes so far`);

  const g = summary(firing.gore), fi = summary(firing.frames), fd = summary(idle.frames), cpu = summary(cpuFrames);
  // Wall-clock times, so other processes taking this core inflate the tail; the load average says
  // how busy the machine was while measuring.
  const load = os.loadavg()[0];
  check('effects affordable', cpu.p95 < 3 && cpu.mean < 3 && g.p50 < 3,
    `effects and skinning ${fmt(cpu.mean)} ms mean, ${fmt(cpu.p50)} ms median, ${fmt(cpu.p95)} ms p95, ${fmt(cpu.max)} ms max of main-thread CPU per frame under fire over ${cpuFrames.length} frames (need mean and p95 < 3 ms); wall clock ${fmt(g.mean)} ms mean, ${fmt(g.p50)} ms median, ${fmt(g.p95)} ms p95, ${fmt(g.max)} ms max with load average ${fmt(load, 1)} on ${os.cpus().length} cores (need median < 3 ms)`);
  {
    const names = Object.keys(firing.parts[0] ?? {});
    console.log(`INFO  per part under fire, mean / p95 ms: ${names.map((n) => { const x = summary(firing.parts.map((p) => p[n] ?? 0)); return `${n} ${fmt(x.mean)} / ${fmt(x.p95)}`; }).join(', ')}`);
  }
  console.log(`INFO  frame interval idle ${fmt(fd.mean, 1)} ms mean (p95 ${fmt(fd.p95, 1)}), under fire ${fmt(fi.mean, 1)} ms mean (p95 ${fmt(fi.p95, 1)}); software rendering, so these are upper bounds`);

  // The rest of the checks stop the clock and step it with the page's film hook, so they see every
  // frame however slow the renderer is.
  await page.evaluate(() => {
    const dw = window.__dw, W = dw.wounds(), B = dw.bodies();
    const bone = (z, k) => B.zombies[z].mesh.skeleton.bones[k].matrixWorld;
    // Max alpha of zombie z's blood layer in a 7 px window around uv.
    window.__alphaAt = async (z, uv) => {
      const N = 1024, rt = W.blood.targets[z], x = Math.round(uv[0] * N) - 3;
      const y = Math.round((dw.backend.includes('WebGL') ? 1 - uv[1] : uv[1]) * N) - 3;
      const px = await dw.renderer.readRenderTargetPixelsAsync(rt, x, y, 7, 7);
      let a = 0;
      for (let i = 3; i < px.length; i += 4) a = Math.max(a, px[i]);
      return a / 255;
    };
    // How far wound w is from where its segment's bone carries the spot it was made at, and how far
    // the centroid of its skinned decal patch is from it.
    window.__anchor = (w) => {
      const now = W.worldPoint(w, w.bind.clone()), seg = w.seg;
      const pred = w.made.clone().applyMatrix4(w.madeInv).applyMatrix4(bone(w.z, seg));
      const d = W.decals[w.z], A = d.mesh.geometry.attributes, sk = d.mesh.skeleton;
      const c = w.bind.clone().set(0, 0, 0), v = c.clone(), m = bone(w.z, 0).clone();
      let n = 0;
      for (let o = w.slot * 72 * 3; o < (w.slot + 1) * 72 * 3; o++) {
        if (A.skinWeight.getX(o) + A.skinWeight.getY(o) + A.skinWeight.getZ(o) + A.skinWeight.getW(o) < 0.5) continue;
        const acc = v.clone().set(0, 0, 0);
        for (let k = 0; k < 4; k++) {
          const wt = A.skinWeight.getComponent(o, k);
          if (!wt) continue;
          const b = A.skinIndex.getComponent(o, k);
          m.multiplyMatrices(sk.bones[b].matrixWorld, sk.boneInverses[b]);
          acc.addScaledVector(v.fromBufferAttribute(A.position, o).applyMatrix4(m), wt);
        }
        c.add(acc);
        n++;
      }
      return { drift: now.distanceTo(pred), decal: c.divideScalar(n).distanceTo(now) };
    };
    // Each joint's ring of vertices blended between a segment and its parent: skinned now, against
    // where its weights put it with every bone's matrix rebuilt from the physics pose. Zero when
    // the mesh moves with the bodies; a stale, misassigned or wrongly composed bone moves it by
    // the body's travel.
    const rest = dw.rest(), fit = dw.fit(), S = W.surface;
    const restGeom = fit.boneBody.map((b) => rest.get(b).geoms[0]);
    const parentSeg = fit.boneBody.map((b) => fit.boneBody.indexOf(rest.get(b).parent));
    const rings = fit.boneBody.map((_, k) => {
      const p = parentSeg[k];
      if (p < 0 || fit.helpers.some((h) => h.bone === k)) return null;
      const verts = [];
      for (let v = 0; v < S.nv; v++) {
        const w = [0, 1, 2, 3].map((j) => [S.skinIndex[4 * v + j], S.skinWeight[4 * v + j] / 255]).sort((a, b) => b[1] - a[1]);
        if (w[1][1] >= 0.3 && ((w[0][0] === k && w[1][0] === p) || (w[0][0] === p && w[1][0] === k))) verts.push(v);
      }
      return { k, verts };
    }).filter((r) => r && r.verts.length);
    const geomNow = (z, k, out) => {
      const pose = dw.pose(), o = 7 * B.zombies[z].boneGeom[k];
      return out.compose({ x: pose[o], y: pose[o + 1], z: pose[o + 2] },
        { _w: pose[o + 3], _x: pose[o + 4], _y: pose[o + 5], _z: pose[o + 6] }, { x: 1, y: 1, z: 1 });
    };
    // Where bone b's skinning matrix should be, from the physics pose alone; a shoulder helper's
    // halves the turn between its two segments' and sits where the two carry their joint on average.
    const Q = B.zombies[0].mesh.quaternion.constructor;
    const skinNow = (z, b) => {
      const h = fit.helpers.find((x) => x.bone === b);
      if (!h) return geomNow(z, b, restGeom[0].clone()).multiply(fit.boneInverses[b]);
      const ka = skinNow(z, h.parent), kb = skinNow(z, h.child);
      const m = restGeom[0].clone().makeRotationFromQuaternion(new Q().setFromRotationMatrix(ka).slerp(new Q().setFromRotationMatrix(kb), 0.5));
      const j = h.joint.clone().applyMatrix4(ka).add(h.joint.clone().applyMatrix4(kb)).multiplyScalar(0.5);
      return m.setPosition(j.sub(h.joint.clone().applyMatrix4(m)));
    };
    window.__jointError = (z) => {
      let worst = { err: 0, name: '' };
      const K = new Map(), v = W.wounds[0].bind.clone(), q = v.clone();
      const skin = (b) => K.get(b) ?? K.set(b, skinNow(z, b)).get(b);
      for (const r of rings) {
        const c = v.clone().set(0, 0, 0), e = c.clone();
        for (const i of r.verts) {
          c.add(B.vertex(z, i, v));
          for (let j = 0; j < 4; j++) {
            const wt = S.skinWeight[4 * i + j] / 255;
            if (wt) e.addScaledVector(B.bindPosition(z, i, q).applyMatrix4(skin(S.skinIndex[4 * i + j])), wt);
          }
        }
        const err = c.distanceTo(e) / r.verts.length;
        if (err > worst.err) worst = { err, name: B.segments[r.k] };
      }
      return worst;
    };
    // How far the core's neck and clavicle joints have moved this pose from rest: the head's turn
    // relative to the chest, and how far each shoulder's origin has shifted in the chest's frame
    // (the shoulder's own hinges turn about that origin, so only the clavicle moves it).
    const seg = (n) => B.segments.indexOf(n), chest = seg('torso');
    const relRest = (k) => restGeom[chest].clone().invert().multiply(restGeom[k]);
    window.__girdle = (z) => {
      const m = restGeom[0].clone(), now = (k) => geomNow(z, k, m.clone());
      const rel = (k) => now(chest).invert().multiply(now(k));
      const turn = relRest(seg('head')).invert().multiply(rel(seg('head'))).elements;
      const neckDeg = (Math.acos(Math.max(-1, Math.min(1, (turn[0] + turn[5] + turn[10] - 1) / 2))) * 180) / Math.PI;
      let claviCm = 0;
      for (const n of ['upper_arm_right', 'upper_arm_left']) {
        const k = seg(n), body = rest.get(n).world;
        const o = W.wounds[0].bind.clone().setFromMatrixPosition(body);
        const local = o.clone().applyMatrix4(restGeom[k].clone().invert());
        const atRest = o.clone().applyMatrix4(restGeom[chest].clone().invert());
        const nowPt = local.clone().applyMatrix4(now(k)).applyMatrix4(now(chest).invert());
        claviCm = Math.max(claviCm, 100 * nowPt.distanceTo(atRest));
      }
      return { neckDeg, claviCm };
    };
  });
  const film = (ms) => page.evaluate((m) => window.__dw.film(m), ms);
  await film(100);
  // Zombie 0 alone in front again, so how it falls, bleeds and pools is not changed by others
  // that happen to stand round it after the firing.
  await scatter();
  await page.evaluate(() => { window.__dw.respawn(3, 0.2, Math.PI, 0); window.__dw.player.yaw = 0; });
  await film(600);
  await page.evaluate(() => window.__dw.shootBody('torso', 'pistol', 0, [0, 0, -0.1]));
  await film(50);
  const marked = await page.evaluate(() => {
    const W = window.__dw.wounds(), live = W.wounds.filter((w) => w.active && w.z === 0);
    for (const w of live) {
      w.made = W.worldPoint(w, w.bind.clone());
      w.madeInv = window.__dw.bodies().zombies[0].mesh.skeleton.bones[w.seg].matrixWorld.clone().invert();
    }
    return live.map((w) => w.kind);
  });
  let drift = 0, decal = 0;
  for (let k = 0; k < 60; k++) {
    await film(100);
    const a = await page.evaluate(() => window.__dw.wounds().wounds.filter((w) => w.active && w.z === 0 && w.made).map(window.__anchor));
    for (const x of a) { drift = Math.max(drift, x.drift); decal = Math.max(decal, x.decal); }
  }
  {
    const end = await page.evaluate(async () => {
      const W = window.__dw.wounds(), live = W.wounds.filter((w) => w.active && w.z === 0 && w.made);
      const alpha = [];
      for (const w of live) alpha.push(await window.__alphaAt(0, W.locate(0, w.tri, w.bind, w.bind.clone()).uv));
      return { alpha, moved: Math.hypot(window.__dw.zombies[0].x - 3, window.__dw.zombies[0].y - 0.2) };
    });
    const painted = end.alpha.length === 2 && end.alpha.every((a) => a > 0.5);
    check('wound stays on the skinned body', marked.length === 2 && drift < 0.02 && decal < 0.02 && painted,
      `${marked.join(' and ')} wounds over 6 s as the body moved ${fmt(end.moved)} m: ${fmt(100 * drift, 1)} cm from where their segment carried them, decal patches within ${fmt(100 * decal, 1)} cm, blood under them at alpha ${end.alpha.map((a) => fmt(a)).join(', ')} (need < 2 cm, < 2 cm, > 0.5)`);
  }
  {
    // Six seconds after the pistol hit: the shirt has soaked through well beyond the hole, and the
    // hand that went to the wound came away bloody. Both read from the rendered blood layer.
    const r = await page.evaluate(async () => {
      const W = window.__dw.wounds(), S = W.surface, segs = window.__dw.bodies().segments;
      const entry = W.wounds.find((w) => w.active && w.z === 0 && w.kind === 'entry');
      const near = (p) => {
        let best = 0, bd = Infinity;
        for (let t = 0; t < S.nt; t++) {
          const d = (S.triCenter[3 * t] - p.x) ** 2 + (S.triCenter[3 * t + 1] - p.y) ** 2 + (S.triCenter[3 * t + 2] - p.z) ** 2;
          if (d < bd) { bd = d; best = t; }
        }
        return best;
      };
      const ring = [];
      for (let k = 0; k < 8; k++) {
        const a = (k / 8) * 2 * Math.PI;
        const p = entry.bind.clone().addScaledVector(entry.T1, 0.05 * Math.cos(a)).addScaledVector(entry.T2, 0.05 * Math.sin(a));
        const t = near(p);
        ring.push(await window.__alphaAt(0, W.locate(0, t, p, p.clone()).uv));
      }
      const hands = segs.flatMap((n, k) => (n.startsWith('hand_') ? [k] : []));
      let hand = 0, sampled = 0;
      for (let v = 0; v < S.nv && sampled < 400; v += 3) {
        if (!hands.includes(S.skinIndex[4 * v]) || S.skinWeight[4 * v] < 200) continue;
        sampled++;
        hand = Math.max(hand, await window.__alphaAt(0, [S.uv[2 * v], S.uv[2 * v + 1]]));
      }
      return { ring, cloth: entry.cloth, touched: W.wounds.filter((w) => w.z === 0).reduce((n, w) => n + (w.touched ?? 0), 0), hand, sampled };
    });
    const soaked = r.ring.filter((a) => a > 0.5).length;
    check('shirt soaks and hands bleed', r.cloth && soaked >= 6 && r.touched > 0 && r.hand > 0.3,
      `${soaked} of 8 points on the shirt 5 cm from the entry hole stained at alpha > 0.5 (${r.ring.map((a) => fmt(a)).join(' ')}); a hand touched a wound on ${r.touched} checks and the bloodiest of ${r.sampled} hand points is at alpha ${fmt(r.hand)} (need >= 6, > 0, > 0.3)`);
  }
  {
    const run = await page.evaluate(async () => {
      const W = window.__dw.wounds(), S = W.surface, segs = window.__dw.bodies().segments;
      const exit = W.wounds.find((w) => w.active && w.z === 0 && w.kind === 'exit');
      const runs = W.runs.filter((r) => r.z === 0 && r.segs.size > 1);
      if (!runs.length || !exit) return { crossed: [], runs: W.runs.filter((r) => r.z === 0 && r.segs.size).length };
      // Lowest end in the standing bind pose, so how far it ran down the body does not depend on
      // how the zombie is bent when this is read.
      const best = runs.sort((a, b) => a.p.z - b.p.z)[0];
      const at = W.locate(0, best.tri, best.p, best.p.clone());
      return {
        crossed: [...best.segs].map((k) => segs[k]),
        drop: exit.bind.z - best.p.z,
        alpha: await window.__alphaAt(0, at.uv),
        runs: runs.length,
        cloth: S.cloth[S.idx[3 * best.tri]],
      };
    });
    check('blood runs across segments', run.crossed.length > 1 && run.drop > 0.03 && run.alpha > 0.2,
      run.crossed.length > 1
        ? `a run from the exit wound crossed ${run.crossed.join(' -> ')}, ending ${fmt(100 * run.drop, 1)} cm lower on the standing body, painted at alpha ${fmt(run.alpha)} where it ended (need > 1 segment, > 3 cm, > 0.2)`
        : `no run crossed a segment boundary (${run.runs} runs)`);
  }
  {
    for (let k = 0; k < 3; k++) {
      await page.evaluate(() => window.__dw.shootBody('torso', 'shotgun', 0));
      await film(400);
    }
    let worst = { err: 0, name: '' }, low = Infinity, neck = 0, clav = 0;
    for (let k = 0; k < 50; k++) {
      await film(50);
      const j = await page.evaluate(() => ({ ...window.__jointError(0), ...window.__girdle(0), height: window.__dw.zombies[0].height }));
      if (j.err > worst.err) worst = j;
      low = Math.min(low, j.height);
      neck = Math.max(neck, j.neckDeg);
      clav = Math.max(clav, j.claviCm);
    }
    check('skin follows the bodies in a fall', low < 0.5 && worst.err < 0.02 && neck > 5 && clav > 0.5,
      `three shotgun blasts dropped the pelvis to ${fmt(low)} m, turned the head ${fmt(neck, 0)} deg on the neck and moved a shoulder ${fmt(clav, 1)} cm on its clavicle; worst joint ring ${fmt(100 * worst.err, 1)} cm from where its two bodies carry it (${worst.name}) over 2.5 s (need < 2 cm, neck > 5 deg, clavicle > 0.5 cm)`);
  }
  {
    // The blasts above usually kill: the startled head ducks into the chest's line and takes a
    // pellet, and a corpse lying on its back drains little. A fresh zombie 0 with buckshot through
    // both thighs goes down alive and bleeding, and a round through each upper arm leaves it unable
    // to drag itself at the player, so it bleeds where it lies. Twenty seconds on the ground: a pool has spread
    // out from under the body as a thin film holding the blood the core says the body lost lying
    // there, no more and no less, still growing but more slowly, in a shape set by the body and
    // the floor rather than a disc, and shows from above as a red area of about its size.
    await scatter();
    await page.evaluate(() => window.__dw.respawn(3, 0.2, Math.PI, 0));
    await film(600);
    for (const n of ['thigh_right', 'thigh_left']) {
      await page.evaluate((n) => window.__dw.shootBody(n, 'shotgun', 0, [0, 0, -0.05]), n);
      await film(400);
    }
    for (const n of ['upper_arm_right', 'upper_arm_left']) {
      await page.evaluate((n) => window.__dw.shootBody(n, 'pistol', 0), n);
      await film(100);
    }
    const grow = [], mark = [];
    for (let k = 1; k <= 20; k++) {
      await film(1000);
      if (k === 5 || k === 10 || k === 20) {
        const m = await page.evaluate(() => ({ pool: window.__dw.gore().pool(0), z: window.__dw.zombies[0] }));
        grow.push(m.pool?.area ?? 0);
        mark.push({ volume: m.pool?.volume ?? 0, held: m.pool?.held ?? 0, lost: m.z.blood * 0.005 });
      }
    }
    const pool = await page.evaluate(() => window.__dw.gore().pool(0));
    const lost = await page.evaluate(() => window.__dw.zombies[0].blood * 5);
    const poured = pool ? pool.volume + pool.held : 0;
    const coreLate = mark[2].lost - mark[1].lost, poolLate = mark[2].volume + mark[2].held - mark[1].volume - mark[1].held;
    const tracks = !!pool && pool.shed > 0 && Math.abs(poured - pool.shed) <= 0.03 * pool.shed && coreLate > 0 && Math.abs(poolLate - coreLate) <= 0.05 * coreLate;
    let red = 0;
    if (pool) {
      await page.evaluate((c) => { window.__dw.view = { follow: false, eye: [c[0], c[1] + 0.01, 2.5], look: [c[0], c[1], 0] }; }, pool.center);
      await film(0);
      const shot = await page.screenshot({ type: 'png' });
      red = await page.evaluate(async (b64) => {
        const img = new Image();
        img.src = `data:image/png;base64,${b64}`;
        await img.decode();
        const c = document.createElement('canvas');
        c.width = img.width; c.height = img.height;
        const g = c.getContext('2d');
        g.drawImage(img, 0, 0);
        const d = g.getImageData(0, 0, c.width, c.height).data;
        let n = 0;
        for (let i = 0; i < d.length; i += 4) if (d[i] > 25 && d[i] > 2.2 * d[i + 1] && d[i] > 2.2 * d[i + 2]) n++;
        // The view's footprint on the ground at 2.5 m, 75 degrees vertical field of view.
        const h = 2 * 2.5 * Math.tan((37.5 * Math.PI) / 180);
        return (n / (c.width * c.height)) * h * h * (c.width / c.height);
      }, shot.toString('base64'));
      await page.evaluate(() => { window.__dw.view = null; });
    }
    const filmMm = pool ? (1000 * pool.volume) / Math.max(pool.area, 1e-6) : 0;
    // The edge's speed, from the radius of a disc of the same area.
    const radius = grow.map((a) => Math.sqrt(a / Math.PI)), early = (radius[1] - radius[0]) / 5, late = (radius[2] - radius[1]) / 10;
    check('blood pools under the body', tracks && pool.area > 0.05 && filmMm > 0.5 && filmMm < 4 && late > 0 && late < early && pool.fill < 0.7 && red > 0.5 * pool.area,
      pool ? `pool of ${fmt(pool.area, 3)} m2 holding ${fmt(1000 * pool.volume, 2)} L after ${fmt(pool.age, 0)} s (the core reports ${fmt(lost, 2)} L lost from 5 L), a ${fmt(filmMm, 1)} mm film; its edge moved ${fmt(1000 * early, 1)} mm/s over 5-10 s and ${fmt(1000 * late, 1)} mm/s over 10-20 s; covers ${fmt(100 * pool.fill, 0)}% of the disc out to its farthest edge; ${fmt(red, 3)} m2 of red seen from above, body included (need > 0.05 m2, film 0.5-4 mm, edge still moving but slower, < 70% of the disc, red > half the pool); the core reports ${fmt(1000 * pool.shed, 3)} L lost while the body lay where the pool is and the pool holds ${fmt(1000 * pool.volume, 3)} L with ${fmt(1000 * pool.held, 3)} L on its way; over 10-20 s the core lost ${fmt(1e6 * coreLate, 1)} ml and the pool took in ${fmt(1e6 * poolLate, 1)} ml (need within 3%, the core still losing blood, within 5%)` : 'no pool');
    // Skin and cloth lying in the pool, the hands among them, take up its blood. The game tests
    // each contact point about once a second while the clock runs, so the points lying in the
    // pool now are read after three more seconds. Where the floor runs away from the body the
    // pool can take a while to reach it, so the clock runs on until five points lie in it.
    const lying = () => page.evaluate(() => {
      const S = window.__dw.wounds().surface, B = window.__dw.bodies(), g = window.__dw.gore(), v3 = B.zombies[0].mesh.position.clone(), out = [];
      for (let v = 0; v < S.nv && out.length < 120; v += 7) {
        B.vertex(0, v, v3);
        if (v3.z <= 0.02 && g.poolDepth(v3.x, v3.y) >= 0.0003) out.push(v);
      }
      return out;
    });
    let inPool = await lying(), waited = 0;
    for (; inPool.length < 5 && waited < 30; waited += 2) {
      await film(2000);
      inPool = await lying();
    }
    await film(3000);
    // The blood layers draw one zombie's queued stains a frame, and the software renderer gives
    // two frames a second, so the stopped clock is left to run a few seconds of frames first.
    await page.waitForTimeout(12000);
    const wet = await page.evaluate(async (verts) => {
      const W = window.__dw.wounds(), S = W.surface, B = window.__dw.bodies(), g = window.__dw.gore();
      const hands = B.segments.flatMap((n, k) => (n.startsWith('hand_') ? [k] : []));
      const v3 = B.zombies[0].mesh.position.clone();
      const out = { touching: verts.length, stained: 0, hands: 0, handsStained: 0, floorHands: W.stats.floorHands, dry: [] };
      for (const v of verts) {
        const a = await window.__alphaAt(0, [S.uv[2 * v], S.uv[2 * v + 1]]), hand = hands.includes(S.skinIndex[4 * v]);
        B.vertex(0, v, v3);
        if (a > 0.3) out.stained++;
        else if (out.dry.length < 4) out.dry.push(`${B.segments[S.skinIndex[4 * v]]} at ${(100 * v3.z).toFixed(1)} cm in ${(1000 * g.poolDepth(v3.x, v3.y)).toFixed(1)} mm`);
        if (hand) { out.hands++; if (a > 0.3) out.handsStained++; }
      }
      return out;
    }, inPool);
    check('what lies in the pool takes up its blood', wet.touching >= 5 && wet.stained >= 0.8 * wet.touching && wet.floorHands > 0,
      `${wet.stained} of ${wet.touching} sampled body points lying in the pool${waited ? ` (after ${waited} s more for the pool to reach the body)` : ''} stained at alpha > 0.3 3 s later (${wet.handsStained} of ${wet.hands} on the hands); hands were stained by the floor ${wet.floorHands} times${wet.dry.length ? `; unstained: ${wet.dry.join(', ')}` : ''} (need >= 5 points, 80% stained, hands stained by the floor)`);
    // A fresh pistol hit on a zombie standing clear of the pool: what its spray leaves.
    await page.evaluate(() => { window.__dw.respawn(4, -2, Math.PI, 1); });
    await film(800);
    const since = await page.evaluate(() => window.__dw.gore().splatCount());
    await page.evaluate(() => window.__dw.shootBody('torso', 'pistol', 1, [0, 0, -0.1]));
    for (let k = 0; k < 4; k++) await film(250);
    const rows = await page.evaluate((n) => window.__dw.gore().splatRows(n), since);
    const total = rows.reduce((a, b) => a + b, 0), shaped = (rows[1] + rows[2]) / Math.max(1, total);
    check('spatter has direction', total > 20 && shaped > 0.25 && rows[0] > 0,
      `a pistol hit's spray left ${total} splats in a second: ${rows[0]} round, ${rows[1]} oval, ${rows[2]} streaks, ${rows[3]} specks (need > 20, a quarter or more oval or streaked, some round)`);
    // Zombie 0, shot through the head where it lies, drains by gravity alone: the core reports the
    // blood still leaving it, and its pool takes in that blood and nothing besides.
    const read = () => page.evaluate(() => ({ pool: window.__dw.gore().pool(0), z: window.__dw.zombies[0] }));
    // From where the player stands the torso or a raised arm lies across the head, so the shooter
    // steps to the far side of the head, and shoots again until it dies.
    const struck = [];
    for (let k = 0; k < 4 && (await read()).z.brain !== 'Dead'; k++) {
      struck.push(...await page.evaluate(async () => {
        const dw = window.__dw, B = dw.bodies(), pose = dw.pose(), at = (name) => 7 * B.zombies[0].boneGeom[B.segments.indexOf(name)];
        const h = at('head'), c = at('torso'), dx = pose[h] - pose[c], dy = pose[h + 1] - pose[c + 1], d = Math.hypot(dx, dy) || 1;
        dw.player.x = pose[h] + 0.8 * dx / d; dw.player.y = pose[h + 1] + 0.8 * dy / d;
        const W = dw.wounds(), before = new Set(W.wounds.filter((w) => w.active));
        dw.shootBody('head', 'pistol', 0);
        await dw.film(250);
        const S = W.surface;
        return W.wounds.filter((w) => w.active && w.z === 0 && !before.has(w)).map((w) => B.segments[S.skinIndex[4 * S.idx[3 * w.tri]]]);
      }));
    }
    await film(1000);
    const d0 = await read();
    await film(10000);
    const d1 = await read();
    const coreDrain = (d1.z.blood - d0.z.blood) * 0.005, poolDrain = d1.pool.volume + d1.pool.held - d0.pool.volume - d0.pool.held;
    check('a corpse drains into its pool', d0.z.brain === 'Dead' && d1.z.bleed > 0 && coreDrain > 0 && Math.abs(poolDrain - coreDrain) <= 0.05 * coreDrain && Math.abs(d1.pool.volume + d1.pool.held - d1.pool.shed) <= 0.03 * d1.pool.shed,
      `${d0.z.brain} after pistol rounds to the head (wounds in ${struck.join(', ') || 'nothing'}), draining ${fmt(d1.z.bleed)} ml/s: over 10 s the core lost ${fmt(1e6 * coreDrain, 2)} ml and the pool took in ${fmt(1e6 * poolDrain, 2)} ml; it holds ${fmt(1e6 * (d1.pool.volume + d1.pool.held), 1)} of the ${fmt(1e6 * d1.pool.shed, 1)} ml the core says the body lost lying there (need dead, still draining, within 5%, within 3%)`);
  }
} finally {
  await browser.close();
  server.kill();
}
const passed = results.filter(Boolean).length;
console.log(passed === results.length ? `all ${passed} checks passed` : `${results.length - passed} of ${results.length} checks failed`);
process.exit(passed === results.length ? 0 : 1);
